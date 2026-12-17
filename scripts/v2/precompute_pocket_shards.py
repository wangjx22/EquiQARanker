#!/usr/bin/env python3
"""Precompute compact pocket geometry/physics tensors & dense geometric supervision shards (.pt)
for fast EquiPair-QA training across any GPU cluster.
"""
from __future__ import annotations

import argparse
import multiprocessing
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.models.equipair_qa import EquiPairQARanker
from common_metrics import compute_dense_targets


def _process_one_complex(
    rec: dict,
    model: EquiPairQARanker,
    include_dense_targets: bool,
    include_conf: bool,
) -> dict:
    """Compute pocket tensors + dense targets for all K decoys of one complex on CPU."""
    dec_c14 = rec["decoy_coords14"].float()   # [K, N, 14, 3]
    dec_m14 = rec["decoy_atom14_mask"].bool() # [K, N, 14]
    K, N, _, _ = dec_c14.shape

    aa = rec["aatype"].long().unsqueeze(0).expand(K, N)
    ct = rec["chain_type"].long().unsqueeze(0).expand(K, N)
    sub = rec["subchain_type"].long().unsqueeze(0).expand(K, N)
    cdr = rec["cdr_mask"].bool().unsqueeze(0).expand(K, N)
    cdrc = rec["cdr_code"].long().unsqueeze(0).expand(K, N)
    val = torch.ones((K, N), dtype=torch.bool)
    pb = rec["peptide_bond_mask"].bool().unsqueeze(0).expand(K, max(1, N - 1))

    conf_in = None
    if include_conf and "conf" in rec and rec["conf"] is not None:
        confs = rec["conf"]
        plddt = torch.stack([c["plddt_f16"].float() for c in confs], dim=0)  # [K, N]
        pae = torch.stack([c["pae_u8"].float() / 8.0 for c in confs], dim=0)  # [K, N, N]
        cp = torch.stack([c["cp_u8"].float() / 255.0 for c in confs], dim=0)  # [K, N, N]
        iptm = torch.tensor([float(c.get("abag_pair_iptm_mean", c.get("iptm", 0.0))) for c in confs], dtype=torch.float32)
        ptm = torch.tensor([float(c.get("ptm", 0.0)) for c in confs], dtype=torch.float32)
        has_conf = torch.ones((K,), dtype=torch.bool)
        conf_in = {"plddt": plddt, "pae": pae, "contact_prob": cp, "iptm": iptm, "ptm": ptm, "has_conf": has_conf}

    with torch.no_grad():
        pkt = model.precompute_pocket_tensors(
            coords14=dec_c14,
            atom14_mask=dec_m14,
            aatype=aa,
            chain_type=ct,
            cdr_mask=cdr,
            valid_mask=val,
            peptide_bond_mask=pb,
            subchain_type=sub,
            cdr_code=cdrc,
            cofold_conf=conf_in,
        )

    # Compact dtypes for storage (~4x smaller than float32)
    out: Dict[str, object] = {
        "complex_key": rec["complex_key"],
        "pdb_id": rec["pdb_id"],
        "ab_modality": rec.get("ab_modality", "VH_VL"),
        "ab_seq": rec["ab_seq"],
        "ag_seqs": rec["ag_seqs"],
        "chain_seqs": rec["chain_seqs"],  # [(cid, seq, role)]
        "is_novel_ag": bool(rec.get("is_novel_ag", False)),
        "in_val68": bool(rec.get("in_val68", False)),
        "dockq": rec["dockq"].float(),
        "dockq_f1": rec["dockq_f1"].float(),
        "irmsd": rec["irmsd"].float(),
        "lrmsd": rec["lrmsd"].float(),
        "fnat": rec["fnat"].float(),
        "n_bb_clash_30": rec["n_bb_clash_30"].float(),
        "idx_pkt": pkt["idx_pkt"].to(torch.int16),
        "val_pkt": pkt["val_pkt"].bool(),
        "ct_pkt": pkt["ct_pkt"].to(torch.uint8),
        "aa_pkt": pkt["aa_pkt"].to(torch.uint8),
        "cdr_pkt": pkt["cdr_pkt"].bool(),
        "iface_pkt": pkt["iface_pkt"].bool(),
        "sub_pkt": pkt["sub_pkt"].to(torch.uint8),
        "cdrc_pkt": pkt["cdrc_pkt"].to(torch.uint8),
        "R_bb": pkt["R_bb"].to(torch.float16),
        "t_bb": pkt["t_bb"].to(torch.float16),
        "R_tip": pkt["R_tip"].to(torch.float16),
        "t_tip": pkt["t_tip"].to(torch.float16),
        "node_geom": pkt["node_geom"].to(torch.float16),
        "pair_inv": pkt["pair_inv"].to(torch.float16),
        "surf_n_world": pkt["surf_n_world"].to(torch.float16),
        "quad_world": pkt["quad_world"].to(torch.float16),
        "voro_pair_weight": pkt["voro_pair_weight"].to(torch.float16),
        "global_phys": pkt["global_phys"].to(torch.float16),
    }

    if "conf_has" in pkt:
        out["conf_has"] = pkt["conf_has"]
        out["conf_iptm"] = pkt["conf_iptm"].float()
        out["conf_ptm"] = pkt["conf_ptm"].float()
        out["conf_plddt_pkt"] = pkt["conf_plddt_pkt"].to(torch.float16)
        out["conf_pae_pkt"] = pkt["conf_pae_pkt"].to(torch.float16)
        out["conf_cp_pkt"] = pkt["conf_cp_pkt"].to(torch.float16)
        if "conf" in rec and rec["conf"]:
            out["af3_ranking_score"] = torch.tensor([float(c.get("ranking_score", 0.0)) for c in rec["conf"]], dtype=torch.float32)

    if include_dense_targets:
        gt_c14 = rec["gt_coords14"].float()
        gt_m14 = rec["gt_atom14_mask"].bool()
        gt_rm = rec["gt_res_mask"].bool()
        dist_bins = []
        nat_contacts = []
        ilddt_bins = []
        for k in range(K):
            dt = compute_dense_targets(
                decoy_c14=dec_c14[k],
                decoy_m14=dec_m14[k],
                gt_c14=gt_c14,
                gt_m14=gt_m14,
                gt_res_mask=gt_rm,
                idx_pkt=pkt["idx_pkt"][k].long(),
                val_pkt=pkt["val_pkt"][k],
                ct_pkt=pkt["ct_pkt"][k].long(),
            )
            dist_bins.append(dt["gt_dist_err_bin"])
            nat_contacts.append(dt["gt_nat_contact"])
            ilddt_bins.append(dt["gt_ilddt_bin"])
        out["gt_dist_err_bin"] = torch.stack(dist_bins, dim=0)
        out["gt_nat_contact"] = torch.stack(nat_contacts, dim=0)
        out["gt_ilddt_bin"] = torch.stack(ilddt_bins, dim=0)

    return out


def _shard_worker(task: Tuple[str, int, int, bool, bool, bool, int, int, str]) -> str:
    in_pt_s, s0, s1, include_dense, include_conf, all_atom, max_ab, max_ag, tmp_out_s = task
    torch.set_num_threads(1)
    recs = torch.load(in_pt_s, weights_only=False)
    model = EquiPairQARanker(
        d_single=128, d_pair=64, depth=1, num_heads=4, d_tri=16,
        max_ab=max_ab, max_ag=max_ag, k_voro=36,
        use_all_atom_voronoi=all_atom,
        use_cofold_conf=include_conf,
    ).eval()
    shard_out = [_process_one_complex(recs[i], model, include_dense, include_conf) for i in range(s0, s1)]
    torch.save(shard_out, tmp_out_s)
    return tmp_out_s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_pt", type=str, required=True)
    ap.add_argument("--out_pt", type=str, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max_ab", type=int, default=96)
    ap.add_argument("--max_ag", type=int, default=128)
    ap.add_argument("--no_dense_targets", action="store_true")
    ap.add_argument("--include_conf", action="store_true")
    ap.add_argument("--backbone_only", action="store_true")
    args = ap.parse_args()

    recs = torch.load(args.in_pt, weights_only=False)
    n_tot = len(recs)
    del recs
    out_p = Path(args.out_pt)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    nw = max(1, min(args.workers, n_tot))
    chunk_sz = (n_tot + nw - 1) // nw
    tasks = []
    for wid, s0 in enumerate(range(0, n_tot, chunk_sz)):
        s1 = min(n_tot, s0 + chunk_sz)
        tmp_p = out_p.with_suffix(f".shard_{wid}.tmp.pt")
        tasks.append((args.in_pt, s0, s1, not args.no_dense_targets, args.include_conf, not args.backbone_only, args.max_ab, args.max_ag, str(tmp_p)))

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=nw) as pool:
        shard_paths = pool.map(_shard_worker, tasks)

    out: List[dict] = []
    for sp_s in shard_paths:
        sp = Path(sp_s)
        out.extend(torch.load(sp, weights_only=False))
        sp.unlink(missing_ok=True)
        print(f"[PocketShard] merged {len(out)}/{n_tot}", flush=True)

    out.sort(key=lambda x: x["complex_key"])
    torch.save(out, out_p)
    mb = out_p.stat().st_size / 1e6
    print(f"Saved {len(out)} pocket complexes ({mb:.1f} MB) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
