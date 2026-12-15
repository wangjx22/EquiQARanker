#!/usr/bin/env python3
"""Generate true zero-clash (BB30 == 0, CA36 == 0) wrong-epitope negatives via radial contact-snap.

Saves `zeroclash_wrong_{train,val}.pt` with the exact record schema of `metastable_neg_{train,val}.pt`
so `train_rc3_dynamics_qa.py` can load them seamlessly via `--n-zero-wrong`.
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
_SRC_OR_CODE = CODE_ROOT / "src" if (CODE_ROOT / "src").is_dir() else CODE_ROOT / "code"
sys.path.insert(0, str(_SRC_OR_CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import _so3_exp_batch, build_gt_interface_mask, build_virtual_cb  # noqa: E402
from eval_metrics_v2 import K_IFACE, compute_single_metrics  # noqa: E402
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import _load_mpnn, extract_gt_free_physics_and_forces_chunk  # noqa: E402
from extract_synth_neg_cache import _extract_hv_ln  # noqa: E402


@torch.no_grad()
def _radial_contact_snap(
    x_init: torch.Tensor,  # [L, 4, 3]
    ct0: torch.Tensor,     # [L]
    vd0: torch.Tensor,     # [L]
    rng: random.Random,
) -> torch.Tensor:
    """Rotate antigen 60-160 deg around its centroid, then snap radially to exact zero-clash surface contact."""
    ab_m = (ct0 == 0) & vd0
    ag_m = (ct0 == 1) & vd0
    if not ab_m.any() or not ag_m.any():
        return x_init

    x_ab = x_init[ab_m]
    x_ag0 = x_init[ag_m]
    piv_ag = x_ag0[:, 1].mean(dim=0)
    piv_ab = x_ab[:, 1].mean(dim=0)
    # Outward axis from Ab toward Ag
    u_out = F.normalize(piv_ag - piv_ab, dim=0)

    rot_rad = rng.uniform(60.0, 160.0) * math.pi / 180.0
    axis = F.normalize(torch.randn(3, device=x_init.device), dim=0)
    R = _so3_exp_batch((axis * rot_rad).unsqueeze(0))[0]
    x_ag_rot = (x_ag0 - piv_ag) @ R.T + piv_ag

    # Precompute Ab backbone [Na*4, 3] and CA [Na, 3]
    bb_ab = x_ab[:, :4].reshape(-1, 3)
    ca_ab = x_ab[:, 1]

    def _min_dists(shift: float) -> Tuple[float, float, int]:
        x_ag = x_ag_rot + shift * u_out
        bb_ag = x_ag[:, :4].reshape(-1, 3)
        ca_ag = x_ag[:, 1]
        d_bb = torch.cdist(bb_ab, bb_ag)
        d_ca = torch.cdist(ca_ab, ca_ag)
        n_8a = int((d_ca < 8.0).sum().item())
        return float(d_bb.min().item()), float(d_ca.min().item()), n_8a

    # Binary search shift s in [s_lo, s_hi] for min_bb >= 3.20 and min_ca >= 3.75 (zero clash)
    s_lo, s_hi = -15.0, 45.0
    # Ensure s_hi is clash-free
    for _ in range(6):
        dbb, dca, _ = _min_dists(s_hi)
        if dbb >= 3.25 and dca >= 3.80:
            break
        s_hi += 20.0

    for _ in range(18):
        s_mid = 0.5 * (s_lo + s_hi)
        dbb, dca, _ = _min_dists(s_mid)
        if dbb >= 3.20 and dca >= 3.75:
            s_hi = s_mid  # clash-free, can move closer
        else:
            s_lo = s_mid  # still clashing, move outward

    x_out = x_init.clone()
    x_out[ag_m] = x_ag_rot + s_hi * u_out
    return x_out


def _worker(
    rank: int,
    gpu_id: int,
    src_path: Path,
    indices: List[int],
    n_per_cpx: int,
    seed: int,
    out_shard: Path,
    prep_dir: Path,
) -> None:
    records = torch.load(src_path, map_location="cpu", weights_only=False)["records"]
    dev = torch.device(f"cuda:{gpu_id}")
    mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)
    res_list: List[Dict[str, Any]] = []
    for idx in indices:
        rec = records[idx]
        ck = rec["complex_key"]
        rng = random.Random(seed + hash(ck) % 1000000)
        L = int(rec["num_residues"])
        ct0 = rec["chain_type"].long().to(dev)
        aa0 = rec["aatype"].long().to(dev)
        vd0 = torch.ones((L,), dtype=torch.bool, device=dev)
        gm0 = rec["gt_mask"].bool().to(dev)
        gt0 = rec["gt"].float().to(dev)
        v_gt = vd0 & gm0
        gt_if = build_gt_interface_mask(gt0.unsqueeze(0), ct0.unsqueeze(0), gm0.unsqueeze(0), cutoff=K_IFACE)[0].bool() & v_gt
        cids = rec["chain_ids"]
        ce, ri = build_chain_and_res_idx(cids)
        ce_t = ce.to(dev).unsqueeze(0)
        ri_t = ri.to(dev).unsqueeze(0)

        pool_idx = list(range(len(rec["decoys"])))

        x_list: List[torch.Tensor] = []
        meta_list: List[Any] = []
        for ni in range(n_per_cpx):
            src_fi = rng.choice(pool_idx)
            x_base = rec["decoys"][src_fi].float().to(dev)
            pb0 = rec["peptide_bond_masks"][src_fi].bool().to(dev) if L > 1 else torch.zeros((0,), dtype=torch.bool, device=dev)
            x_zc = _radial_contact_snap(x_base, ct0, vd0, rng)
            with torch.no_grad():
                m_zc = compute_single_metrics(x_zc, gt0, v_gt, gt_if, pb0, ct0, cids, aatype=aa0)
            x_list.append(x_zc)
            meta_list.append((src_fi, f"zc_wrong_{ni}", m_zc, pb0.cpu()))

        x_chunk = torch.stack(x_list, dim=0)
        ff_out = extract_gt_free_physics_and_forces_chunk(x_chunk, ct0, aa0, cids, vd0, mpnn, pmu)
        packed = torch.cat([
            ff_out["scalars"], ff_out["f_cpx_loc"], ff_out["f_dlb_loc"],
            ff_out["f_clash_loc"], ff_out["clash_stats"],
        ], dim=-1).to(torch.float16).cpu()
        hv = _extract_hv_ln(
            mpnn, pmu, x_chunk,
            aa0.unsqueeze(0).expand(len(x_list), L),
            ce_t.expand(len(x_list), L),
            ri_t.expand(len(x_list), L),
            vd0.unsqueeze(0).expand(len(x_list), L),
        ).cpu()

        items = []
        for k_i, (src_fi, ntype, m_zc, pb_cpu) in enumerate(meta_list):
            items.append({
                "src_frame_idx": src_fi,
                "neg_type": ntype,
                "coords": x_list[k_i].to(torch.float16).cpu(),
                "force_feat": packed[k_i],
                "mpnn_hv": hv[k_i],
                "pb_mask": pb_cpu,
                "metrics": m_zc,
            })
        res_list.append({"complex_key": ck, "items": items})

    torch.save(res_list, out_shard)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5")
    ap.add_argument("--n-per-cpx", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--prep-dir", type=Path, default=Path("runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/rc3_dynamics_qa_20261214/cache"))
    args = ap.parse_args()

    t0 = time.time()
    src_path = args.prep_dir / ("cache_train.pt" if args.split == "train" else "cache_val.pt")
    records = torch.load(src_path, map_location="cpu", weights_only=False)["records"]
    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    n_workers = len(gpus)

    # Round-robin shard
    shards = [list(range(r, len(records), n_workers)) for r in range(n_workers)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = [args.out_dir / f"_tmp_zc_{args.split}_{r}.pt" for r in range(n_workers)]

    ctx = mp.get_context("spawn")
    procs = []
    for r, g in enumerate(gpus):
        p = ctx.Process(
            target=_worker,
            args=(r, g, src_path, shards[r], args.n_per_cpx, args.seed + r * 10000, shard_paths[r], args.prep_dir),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with {p.exitcode}")

    merged: Dict[str, List[Dict[str, Any]]] = {}
    dqs, bb30s, ca36s = [], [], []
    for sp in shard_paths:
        part = torch.load(sp, map_location="cpu", weights_only=False)
        for row in part:
            merged[row["complex_key"]] = row["items"]
            for it in row["items"]:
                dqs.append(float(it["metrics"]["dockq"]))
                bb30s.append(float(it["metrics"]["bb_clash_30"]))
                ca36s.append(float(it["metrics"]["ca_clash_36"]))
        sp.unlink(missing_ok=True)

    out_path = args.out_dir / f"zeroclash_wrong_{args.split}.pt"
    torch.save({"records": merged}, out_path)
    n_tot = len(dqs)
    print(
        f"[zeroclash_wrong_{args.split}] saved {len(merged)} complexes ({n_tot} decoys) to {out_path} "
        f"in {time.time() - t0:.1f}s | avg_Dq={sum(dqs)/n_tot:.4f} avg_BB30={sum(bb30s)/n_tot:.4f} avg_CA36={sum(ca36s)/n_tot:.4f}"
    )


if __name__ == "__main__":
    main()
