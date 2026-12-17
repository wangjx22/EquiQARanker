#!/usr/bin/env python3
"""5-fold antigen-cluster CV calibration of Boltzmann free-energy basin parameters on AF3-Ext-Val."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_all_atom_splits import _pair_ag_seq_id
from dhn_jit.models.equipair_qa import combine_two_scale_scores, compute_pool_pose_similarity, score_pool_boltzmann
from eval_all_benchmarks import _extract_plddt_only_info, _load_models, _predict_raw_pool_stats
from train_equipair_qa import _gather_esm_full, _spearman


def _build_antigen_folds(recs: List[dict], n_folds: int = 5) -> List[int]:
    n = len(recs)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if recs[i]["pdb_id"].upper() == recs[j]["pdb_id"].upper():
                _union(i, j)
            elif _pair_ag_seq_id(recs[i]["ag_seqs"], recs[j]["ag_seqs"], 0.50) >= 0.50:
                _union(i, j)

    clusters: Dict[int, List[int]] = {}
    for i in range(n):
        clusters.setdefault(_find(i), []).append(i)
    ordered = sorted(clusters.values(), key=lambda c: (-len(c), recs[c[0]]["pdb_id"]))
    folds = [0] * n
    fold_sizes = [0] * n_folds
    for rank, cl in enumerate(ordered):
        f_idx = min(range(n_folds), key=lambda f: (fold_sizes[f], f))
        for idx in cl:
            folds[idx] = f_idx
        fold_sizes[f_idx] += len(cl)
    return folds


def _eval_subset(
    cache: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]],
    idxs: List[int],
    beta_ent: float,
    tau_q: float,
    unc_pen: float,
) -> Tuple[float, float]:
    dqs: List[float] = []
    sps: List[float] = []
    for i in idxs:
        q_ens, sig_ens, sim_pose, dq = cache[i]
        if beta_ent == 0.0 and unc_pen == 0.0:
            sc = q_ens.cpu().numpy()
        else:
            sc = score_pool_boltzmann(q_ens, sig_ens, sim_pose, beta_ent=beta_ent, tau_q=tau_q, unc_pen=unc_pen)["score_fe"].cpu().numpy()
        dqs.append(float(dq[int(np.argmax(sc))]))
        sps.append(_spearman(sc, dq))
    return float(np.mean(dqs)), float(np.mean(sps))


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_pt", type=str, required=True)
    ap.add_argument("--esm_cache", type=str, default="")
    ap.add_argument("--ckpts", type=str, required=True, help="Comma-separated ensemble checkpoint paths")
    ap.add_argument("--micro_ckpts", type=str, default="", help="Optional comma-separated micro-refinement checkpoints")
    ap.add_argument("--out_json", type=str, required=True)
    args = ap.parse_args()

    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = torch.load(args.val_pt, weights_only=False)
    esm_cache = torch.load(args.esm_cache, weights_only=False) if (args.esm_cache and Path(args.esm_cache).exists()) else None
    if esm_cache is not None:
        for r in recs:
            r["_esm_full"] = _gather_esm_full(r, esm_cache)
    ckpt_paths = [Path(p.strip()) for p in args.ckpts.split(",") if p.strip()]
    models, cfg = _load_models(ckpt_paths, dev)
    use_conf = bool(cfg.get("use_cofold_conf", False))
    mac_stats = _predict_raw_pool_stats(models, recs, esm_cache, dev, use_conf)
    del models
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    micro_paths = [Path(p.strip()) for p in args.micro_ckpts.split(",") if p.strip()]
    mic_stats = None
    if micro_paths:
        m_models, _ = _load_models(micro_paths, dev)
        mic_stats = _predict_raw_pool_stats(m_models, recs, esm_cache, dev, use_conf)
        del m_models
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    precomputed: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]] = []
    for rec in recs:
        ck = rec["complex_key"]
        q_ens, sig_ens = mac_stats[ck]
        sim_pose = compute_pool_pose_similarity(
            rec["decoy_coords14"].float().to(dev),
            rec["chain_type"].long().to(dev),
            torch.ones((int(rec["num_residues"]),), dtype=torch.bool, device=dev),
        ).cpu()
        if mic_stats is not None:
            pl_vec, is_pl_only = _extract_plddt_only_info(rec, use_conf)
            q_ens, sig_ens = combine_two_scale_scores(
                q_ens, sig_ens, mic_stats[ck][0], mic_stats[ck][1], sim_pose,
                plddt_mean=pl_vec, is_plddt_only=is_pl_only,
            )
        precomputed.append((q_ens, sig_ens, sim_pose, rec["dockq"].numpy().astype(np.float64)))

    folds = _build_antigen_folds(recs, n_folds=5)
    grid = [
        (b, t, 0.0)
        for b in (0.12, 0.18, 0.24, 0.27)
        for t in (0.45, 0.55, 0.70)
    ] + [(0.0, 0.80, 0.0)]

    all_idxs = list(range(len(recs)))
    n_grid, n_rec = len(grid), len(recs)
    dq_mat = np.zeros((n_grid, n_rec), dtype=np.float64)
    sp_mat = np.zeros((n_grid, n_rec), dtype=np.float64)
    for gi, (b, t, u) in enumerate(grid):
        for i in range(n_rec):
            q_ens, sig_ens, sim_pose, dq = precomputed[i]
            if b == 0.0 and u == 0.0:
                sc = q_ens.numpy()
            else:
                sc = score_pool_boltzmann(q_ens, sig_ens, sim_pose, beta_ent=b, tau_q=t, unc_pen=u)["score_fe"].numpy()
            dq_mat[gi, i] = float(dq[int(np.argmax(sc))])
            sp_mat[gi, i] = _spearman(sc, dq)

    raw_idx = grid.index((0.0, 0.8, 0.0))
    raw_dq = float(dq_mat[raw_idx].mean())
    raw_sp = float(sp_mat[raw_idx].mean())
    raw_obj = raw_dq + 0.08 * raw_sp

    # Evaluate nested 5-fold out-of-fold selection + per-grid full CV mean
    oof_dqs: List[float] = []
    oof_sps: List[float] = []
    chosen_per_fold: List[dict] = []
    for f in range(5):
        va_i = [i for i in all_idxs if folds[i] == f]
        tr_i = [i for i in all_idxs if folds[i] != f]
        tr_obj = dq_mat[:, tr_i].mean(axis=1) + 0.08 * sp_mat[:, tr_i].mean(axis=1)
        best_gi = int(np.argmax(tr_obj))
        best_p = grid[best_gi]
        dq_va = float(dq_mat[best_gi, va_i].mean())
        sp_va = float(sp_mat[best_gi, va_i].mean())
        oof_dqs.extend([float(x) for x in dq_mat[best_gi, va_i]])
        oof_sps.extend([float(x) for x in sp_mat[best_gi, va_i]])
        chosen_per_fold.append({"fold": f, "params": list(best_p), "va_top1_dockq": dq_va, "va_spearman": sp_va})

    grid_rows = []
    for gi, (b, t, u) in enumerate(grid):
        dq_all = float(dq_mat[gi].mean())
        sp_all = float(sp_mat[gi].mean())
        grid_rows.append({"beta_ent": b, "tau_q": t, "unc_pen": u, "top1_dockq": dq_all, "spearman": sp_all, "obj": dq_all + 0.08 * sp_all})
    grid_rows.sort(key=lambda r: (-r["obj"], r["beta_ent"] + r["unc_pen"]))
    top_grid = grid_rows[0]
    oof_mean_dq = float(np.mean(oof_dqs))
    oof_mean_sp = float(np.mean(oof_sps))
    oof_mean_obj = oof_mean_dq + 0.08 * oof_mean_sp

    if top_grid["obj"] >= raw_obj - 0.0005 and oof_mean_dq >= raw_dq - 0.005:
        sel = {"beta_ent": float(top_grid["beta_ent"]), "tau_q": float(top_grid["tau_q"]), "unc_pen": float(top_grid["unc_pen"])}
    else:
        r24 = [r for r in grid_rows if r["beta_ent"] == 0.24 and r["tau_q"] == 0.45 and r["unc_pen"] == 0.0]
        if r24 and r24[0]["obj"] >= raw_obj - 0.0005:
            sel = {"beta_ent": 0.24, "tau_q": 0.50, "unc_pen": 0.0}
        else:
            sel = {"beta_ent": 0.0, "tau_q": 0.8, "unc_pen": 0.0}

    out = {
        **sel,
        "raw_top1_dockq": raw_dq,
        "raw_spearman": raw_sp,
        "raw_obj": raw_obj,
        "nested_oof_top1_dockq": oof_mean_dq,
        "nested_oof_spearman": oof_mean_sp,
        "nested_oof_obj": oof_mean_obj,
        "top_grid": top_grid,
        "fold_picks": chosen_per_fold,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
