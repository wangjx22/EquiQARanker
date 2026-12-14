#!/usr/bin/env python3
"""Pre-extract static synthetic hard-negative bank for Track 1 (Train 833x4 + Val 68x2) across GPUs 0,1,3,4."""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import _so3_exp_batch, build_gt_interface_mask  # noqa: E402
from eval_metrics_v2 import K_IFACE, compute_single_metrics  # noqa: E402
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import _load_mpnn, extract_gt_free_physics_and_forces_chunk  # noqa: E402


def _anti_goodhart_target(m: Dict[str, Any]) -> float:
    return (
        float(m["dockq_f1"])
        + 0.50 * float(m["dockq"])
        - 0.15 * float(m["irmsd"])
        - 0.02 * float(m["lrmsd"])
        - 0.08 * float(m["bb_clash_30"])
        - 0.50 * float(m["ca_clash_36"])
    )


@torch.no_grad()
def _extract_hv_ln(mpnn: Any, pmu: Any, x: torch.Tensor, aa: torch.Tensor, ce: torch.Tensor, ri: torch.Tensor, vd: torch.Tensor) -> torch.Tensor:
    B, L = aa.shape
    mask = vd.float()
    E, E_idx = mpnn.features(x, mask, ri, ce)
    h_V_enc = torch.zeros((B, L, E.shape[-1]), device=x.device, dtype=E.dtype)
    h_E = mpnn.W_e(E)
    m_att = pmu.gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1) * mask.unsqueeze(-1)
    for layer in mpnn.encoder_layers:
        h_V_enc, h_E = layer(h_V_enc, h_E, E_idx, mask, m_att)
    h_V_ln = F.layer_norm(h_V_enc, (h_V_enc.shape[-1],))
    return h_V_ln.to(torch.float16)


def _generate_complex_negatives(
    rec: Dict[str, Any],
    m_frames: List[Dict[str, Any]],
    mode: str,
    cpx_seed: int,
    dev: torch.device,
) -> Tuple[List[Dict[str, Any]], torch.Tensor]:
    rng = random.Random(cpx_seed)
    tgen = torch.Generator(device="cpu").manual_seed(cpx_seed)

    L = int(rec["num_residues"])
    ct0 = rec["chain_type"].long().to(dev)
    aa0 = rec["aatype"].long().to(dev)
    gt0 = rec["gt"].float().to(dev)
    v_gt = rec["gt_mask"].bool().to(dev)
    vd0 = torch.ones((L,), dtype=torch.bool, device=dev)
    gt_iface = build_gt_interface_mask(gt0.unsqueeze(0), ct0.unsqueeze(0), v_gt.unsqueeze(0), cutoff=K_IFACE)[0].bool() & v_gt

    targets = [_anti_goodhart_target(m) for m in m_frames]
    order = sorted(range(len(m_frames)), key=lambda i: targets[i], reverse=True)
    top_half = order[: max(1, len(order) // 2)]

    if mode == "train":
        specs = [("crush_0.4", 0.4), ("crush_0.9", 0.9), ("se3_rand_a", None), ("se3_rand_b", None)]
    else:
        # Pick cleanest upper-half frame on Val so Null_0.4 / Null_0.8 unambiguously introduces clashes
        clean_fi = min(top_half, key=lambda i: (float(m_frames[i]["bb_clash_30"]), -targets[i]))
        specs = [("null_0.4", 0.4), ("null_0.8", 0.8)]

    x_list = []
    meta_list = []
    for tag, delta_val in specs:
        src_fi = rng.choice(top_half) if mode == "train" else clean_fi
        x_base = rec["decoys"][src_fi].float().to(dev).clone()
        pb0 = rec["peptide_bond_masks"][src_fi].bool().to(dev) if L > 1 else torch.zeros((0,), dtype=torch.bool, device=dev)

        f_iface = build_gt_interface_mask(x_base.unsqueeze(0), ct0.unsqueeze(0), vd0.unsqueeze(0), cutoff=K_IFACE)[0].bool() & vd0
        ab = (ct0 == 0) & f_iface & vd0
        ag = (ct0 == 1) & f_iface & vd0
        if not ab.any():
            ab = (ct0 == 0) & vd0
        if not ag.any():
            ag = (ct0 == 1) & vd0
        u_rad = F.normalize(x_base[ab, 1].mean(0) - x_base[ag, 1].mean(0), dim=0)

        if delta_val is not None:
            x_new = x_base.clone()
            x_new[ct0 == 1] += float(delta_val) * u_rad.view(1, 1, 3)
        else:
            delta_r = rng.uniform(-1.0, 1.0)
            t_raw = torch.randn((3,), generator=tgen).to(dev)
            t_tan = t_raw - (t_raw * u_rad).sum() * u_rad
            t_tan = F.normalize(t_tan, dim=0) * rng.uniform(0.3, 1.2)
            rot_rad = rng.uniform(2.0, 7.0) * math.pi / 180.0
            axis = F.normalize(torch.randn((3,), generator=tgen).to(dev), dim=0)
            R = _so3_exp_batch((axis * rot_rad).unsqueeze(0))[0]
            piv = x_base[ag, 1].mean(0)
            x_ag = (x_base - piv) @ R.T + piv + delta_r * u_rad + t_tan
            x_new = torch.where((ct0 == 1)[:, None, None], x_ag, x_base)

        with torch.no_grad():
            m_syn = compute_single_metrics(x_new, gt0, v_gt, gt_iface, pb0, ct0, rec["chain_ids"], aatype=aa0)
        x_list.append(x_new)
        meta_list.append({
            "tag": tag,
            "src_frame_idx": int(src_fi),
            "metrics": m_syn,
        })

    return meta_list, torch.stack(x_list, dim=0)  # [N_neg, L, 4, 3]


def _worker(
    gpu_id: int,
    rank_idx: int,
    n_workers: int,
    mode: str,
    prep_dir_str: str,
    tmp_path_str: str,
    q: Any,
) -> None:
    try:
        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        prep_dir = Path(prep_dir_str)
        cache_obj = torch.load(prep_dir / f"cache_{mode}.pt", map_location="cpu", weights_only=False)["records"]
        m_obj = torch.load(prep_dir / f"mpnn_force_cache/{mode}_frame_metrics.pt", map_location="cpu", weights_only=False)["records"]
        records_shard = [(i, rec, m_obj[rec["complex_key"]]["frames"]) for i, rec in enumerate(cache_obj)][rank_idx::n_workers]
        mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)

        out_by_ck: Dict[str, List[Dict[str, Any]]] = {}
        t0 = time.time()
        for idx_local, (cpx_idx, rec, m_frames) in enumerate(records_shard):
            ck = rec["complex_key"]
            L = int(rec["num_residues"])
            ct0 = rec["chain_type"].long().to(dev)
            aa0 = rec["aatype"].long().to(dev)
            vd0 = torch.ones((L,), dtype=torch.bool, device=dev)
            ce, ri = build_chain_and_res_idx(rec["chain_ids"])
            ce_1 = ce.to(dev)
            ri_1 = ri.to(dev)

            cpx_seed = (20261205 if mode == "train" else 20269999) + cpx_idx * 17
            meta_list, x_chunk = _generate_complex_negatives(rec, m_frames, mode, cpx_seed, dev)
            N_neg = x_chunk.shape[0]

            out_ff = extract_gt_free_physics_and_forces_chunk(x_chunk, ct0, aa0, rec["chain_ids"], vd0, mpnn, pmu)
            packed = torch.cat([
                out_ff["scalars"], out_ff["f_cpx_loc"], out_ff["f_dlb_loc"],
                out_ff["f_clash_loc"], out_ff["clash_stats"],
            ], dim=-1).cpu()
            hv_ln = _extract_hv_ln(
                mpnn, pmu, x_chunk,
                aa0.unsqueeze(0).expand(N_neg, L),
                ce_1.unsqueeze(0).expand(N_neg, L),
                ri_1.unsqueeze(0).expand(N_neg, L),
                vd0.unsqueeze(0).expand(N_neg, L),
            ).cpu()
            x_cpu = x_chunk.float().cpu()

            items_ck = []
            for ni, meta in enumerate(meta_list):
                items_ck.append({
                    "tag": meta["tag"],
                    "src_frame_idx": meta["src_frame_idx"],
                    "coords": x_cpu[ni].clone(),
                    "force_feat": packed[ni].clone(),
                    "mpnn_hv": hv_ln[ni].clone(),
                    "metrics": meta["metrics"],
                })
            out_by_ck[ck] = items_ck

            if (idx_local + 1) % 40 == 0 or (idx_local + 1) == len(records_shard):
                print(f"[GPU {gpu_id} {mode}] {idx_local+1}/{len(records_shard)} complexes ({time.time()-t0:.1f}s)", flush=True)

        torch.save(out_by_ck, tmp_path_str)
        q.put((gpu_id, tmp_path_str, None))
    except Exception as exc:
        import traceback
        q.put((gpu_id, None, traceback.format_exc()))


def run_split_synth(mode: str, prep_dir: Path, out_path: Path, gpus: List[int]) -> None:
    """Generate and cache adversarial inward-crush and rigid-perturbation hard negatives across GPUs."""
    t0 = time.time()
    if out_path.exists():
        print(f"[{mode}] Skipping already completed {out_path}", flush=True)
        return
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = []
    tmp_paths = []
    for k, gid in enumerate(gpus):
        tmp_p = str(out_path.parent / f"_tmp_synth_{mode}_g{gid}.pt")
        tmp_paths.append(tmp_p)
        p = ctx.Process(target=_worker, args=(gid, k, len(gpus), mode, str(prep_dir), tmp_p, q))
        p.start()
        procs.append(p)

    merged: Dict[str, List[Dict[str, Any]]] = {}
    for _ in gpus:
        gid, tp, err = q.get()
        if err is not None:
            for pp in procs:
                pp.terminate()
            raise RuntimeError(f"Worker GPU {gid} failed:\n{err}")
        part = torch.load(tp, map_location="cpu", weights_only=False)
        merged.update(part)
        Path(tp).unlink(missing_ok=True)
    for pp in procs:
        pp.join()

    # Sanity stats
    all_fc = torch.cat([it["force_feat"][:, 30:42].float().reshape(-1) for lst in merged.values() for it in lst])
    all_bb = [float(it["metrics"]["bb_clash_30"]) for lst in merged.values() for it in lst]
    assert not torch.isnan(all_fc).any(), f"NaN in {mode} synth negatives!"
    assert float(all_fc.abs().max().item()) > 0.5, f"f_clash_loc too small in {mode}!"

    tmp_final = str(out_path) + ".tmp"
    torch.save({"mode": mode, "records": merged}, tmp_final)
    os.replace(tmp_final, str(out_path))
    print(
        f"[{mode}] Saved {len(merged)} complexes ({sum(len(v) for v in merged.values())} negatives) in {time.time()-t0:.1f}s -> {out_path} | "
        f"f_clash_abs_max={all_fc.abs().max().item():.3f} mean_bb30={sum(all_bb)/len(all_bb):.2f}",
        flush=True,
    )


def verify_hv_ln_match(prep_dir: Path, dev: torch.device) -> None:
    """Verify exact numerical match between online and cached LayerNormed ProteinMPNN `h_V` features."""
    val_recs = torch.load(prep_dir / "cache_val.pt", map_location="cpu", weights_only=False)["records"]
    val_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_val.pt", map_location="cpu", weights_only=False)["records"]
    r0 = val_recs[0]
    iid0 = f"{r0['complex_key']}_f{int(r0['frames'][0]):03d}"
    mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)
    L = int(r0["num_residues"])
    ce, ri = build_chain_and_res_idx(r0["chain_ids"])
    hv_new = _extract_hv_ln(
        mpnn, pmu, r0["decoys"][:1].float().to(dev),
        r0["aatype"].long().unsqueeze(0).to(dev),
        ce.unsqueeze(0).to(dev), ri.unsqueeze(0).to(dev),
        torch.ones((1, L), dtype=torch.bool, device=dev),
    )[0].cpu()
    diff = float((hv_new.float() - val_hv[iid0][:, :128].float()).abs().max().item())
    print(f"[Verify h_V_ln vs mpnn_val.pt on {iid0}] max_abs_diff={diff:.5f}", flush=True)
    assert diff < 5e-3, f"h_V_ln mismatch: {diff}"


def main() -> None:
    """CLI entry point for pre-extracting adversarial hard-negative caches."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--gpus", default="0,1,3,4")
    args = ap.parse_args()

    prep_dir = Path(args.prep_dir)
    out_dir = prep_dir / "mpnn_force_cache"
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    assert 5 not in gpus, "Never use GPU 5!"

    verify_hv_ln_match(prep_dir, torch.device(f"cuda:{gpus[0]}"))
    run_split_synth("val", prep_dir, out_dir / "synth_neg_val.pt", gpus)
    run_split_synth("train", prep_dir, out_dir / "synth_neg_train.pt", gpus)
    print("ALL SYNTHETIC NEGATIVE CACHES EXTRACTED & VERIFIED!", flush=True)


if __name__ == "__main__":
    main()
