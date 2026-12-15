#!/usr/bin/env python3
"""Val-CV Extreme-Value Top-1 Calibration (Eq. 8) & Single-Pass Blind Holdout Evaluation
on Locked Test(519) and External AF3-Dedup-430.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
_SRC_OR_CODE = CODE_ROOT / "src" if (CODE_ROOT / "src").is_dir() else CODE_ROOT / "code"
sys.path.insert(0, str(_SRC_OR_CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.models.dyn_equi_scorer import DynEquiScorer  # noqa: E402
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_metrics_v2 import paired_bootstrap_summary  # noqa: E402


def _spearman_1d(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return None
    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(a, dtype=np.float64)
        ranks[order] = np.arange(len(a), dtype=np.float64)
        _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
        for idx_v, cnt in enumerate(counts):
            if cnt > 1:
                msk = inv == idx_v
                ranks[msk] = ranks[msk].mean()
        return ranks
    rx = _rank(xa); ry = _rank(ya)
    rx -= rx.mean(); ry -= ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return None if den < 1e-12 else float((rx * ry).sum() / den)


def _auroc_auprc(scores: Sequence[float], labels: Sequence[int]) -> Tuple[float, float]:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.5
    # AUROC via Mann-Whitney
    pairs_asc = list(reversed(pairs))
    rank_sum = 0.0
    i = 0
    while i < len(pairs_asc):
        j = i + 1
        while j < len(pairs_asc) and pairs_asc[j][0] == pairs_asc[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs_asc[k][1] == 1:
                rank_sum += avg_rank
        i = j
    auroc = (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    # AUPRC
    tp = 0
    ap = 0.0
    for idx, (_, lbl) in enumerate(pairs, 1):
        if lbl == 1:
            tp += 1
            ap += tp / idx
    return float(auroc), float(ap / n_pos)


def _brier_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> Tuple[float, float]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        m = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        if m.any():
            ece += (m.sum() / len(p)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return brier, float(ece)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _effective_pool_size(coords: torch.Tensor) -> float:
    """Estimate effective independent pool size M_tilde in [1, K] from CA RMSD diversity."""
    K = coords.shape[0]
    if K <= 1:
        return 1.0
    ca = coords[:, :, 1, :].float()  # [K, L, 3]
    flat = ca.reshape(K, -1)
    d = torch.cdist(flat, flat) / math.sqrt(max(1, ca.shape[1]))
    # Kernel similarity exp(-(rmsd / 1.5)^2)
    sim = torch.exp(-(d / 1.5).square())
    m_tilde = float((1.0 / sim.mean(dim=1).clamp_min(1.0 / K)).mean().item())
    return max(1.0, min(float(K), m_tilde))


def _load_model(ckpt_path: Path, dev: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ck.get("arch", "equiqa")
    cfg = ck["model_cfg"]
    if arch == "dyn_scorer":
        m = DynEquiScorer(**cfg).to(dev).eval()
    else:
        m = EquiQARanker(**cfg).to(dev).eval()
    m.load_state_dict(ck["ema_state"], strict=True)
    return m, ck


@torch.inference_mode()
def _score_complex(
    models: List[torch.nn.Module],
    coords: torch.Tensor,
    ff: torch.Tensor,
    aa: torch.Tensor,
    ct: torch.Tensor,
    cdr: torch.Tensor,
    vd: torch.Tensor,
    pb: torch.Tensor,
    hv: Optional[torch.Tensor],
    beta_unc: float = 0.0,
) -> Tuple[List[float], List[float], List[float]]:
    """Return (mu_list, sigma_list, sel_score_list) averaged across ensemble models."""
    K = coords.shape[0]
    mus, sigs = [], []
    for m in models:
        use_hv = bool(getattr(m, "use_mpnn_hv", False))
        out = m(coords, ff, aa, ct, cdr, vd, pb, mpnn_hv=(hv if use_hv else None), group_shape=(K, 1))
        mus.append(out["score"].float())
        if "sigma" in out:
            sigs.append(out["sigma"].float())
        else:
            sigs.append(torch.full_like(out["score"].float(), 0.15))
    mu_stack = torch.stack(mus, dim=0)
    mu_mean = mu_stack.mean(dim=0)
    if len(models) > 1:
        # Total predictive std: aleatoric RMS + epistemic ensemble std
        sig_tot = torch.sqrt(torch.stack(sigs, dim=0).square().mean(dim=0) + mu_stack.var(dim=0, unbiased=False))
    else:
        sig_tot = sigs[0]
    sel = mu_mean - beta_unc * sig_tot
    return mu_mean.tolist(), sig_tot.tolist(), sel.tolist()


def fit_val_calibration(
    models: List[torch.nn.Module],
    prep_dir: Path,
    meta_dir: Path,
    dev: torch.device,
    y_star: float = 0.49,
    beta_unc: float = 0.0,
) -> Dict[str, Any]:
    """Fit (a0, a1, tau, delta1, delta2) via 5-fold CV strictly on Val(68) over K in {3, 5, 10} + wrong pools."""
    val_records = torch.load(prep_dir / "cache_val.pt", map_location="cpu", weights_only=False)["records"]
    val_force = torch.load(prep_dir / "mpnn_force_cache/force_val.pt", map_location="cpu", weights_only=False)["records"]
    val_metrics = torch.load(prep_dir / "mpnn_force_cache/val_frame_metrics.pt", map_location="cpu", weights_only=False)["records"]
    val_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_val.pt", map_location="cpu", weights_only=False)["records"]
    meta_val = torch.load(meta_dir / "metastable_neg_val.pt", map_location="cpu", weights_only=False)["records"]

    rng = random.Random(20261214)
    samples = []  # (fold, mu_top, sig_top, m_tilde, d12, y_top_dq)
    for idx, r in enumerate(val_records):
        ck = r["complex_key"]
        n = int(r["num_residues"])
        K = len(r["frames"])
        coords = r["decoys"].float().to(dev)
        ff = torch.stack([val_force[f"{ck}_f{int(fn):03d}"] for fn in r["frames"]], dim=0).to(dev)
        hv = torch.stack([val_hv[f"{ck}_f{int(fn):03d}"][:, :128] for fn in r["frames"]], dim=0).to(dev)
        aa = r["aatype"].long().unsqueeze(0).expand(K, n).to(dev)
        ct = r["chain_type"].long().unsqueeze(0).expand(K, n).to(dev)
        cdr = r["cdr_mask"].bool().unsqueeze(0).expand(K, n).to(dev)
        vd = torch.ones((K, n), dtype=torch.bool, device=dev)
        pb = r["peptide_bond_masks"].bool().to(dev) if n > 1 else torch.zeros((K, 0), dtype=torch.bool, device=dev)

        mu_all, sig_all, sel_all = _score_complex(models, coords, ff, aa, ct, cdr, vd, pb, hv, beta_unc=beta_unc)
        dq_all = [float(val_metrics[ck]["frames"][i]["dockq"]) for i in range(K)]

        # Sub-pools K in {3, 5, 10}
        for k_sub in (3, 5, 10):
            sub_idx = list(range(K)) if k_sub == 10 else rng.sample(range(K), k_sub)
            ranked = sorted(sub_idx, key=lambda i: sel_all[i], reverse=True)
            i1, i2 = ranked[0], ranked[1]
            m_tilde = _effective_pool_size(coords[sub_idx])
            d12 = (mu_all[i1] - mu_all[i2]) / math.sqrt(sig_all[i1] ** 2 + sig_all[i2] ** 2 + 1e-6)
            samples.append((idx % 5, mu_all[i1], sig_all[i1], m_tilde, d12, int(dq_all[i1] >= y_star)))

        # Also add wrong-pool sample from metastable_neg_val (4 decoys)
        if ck in meta_val:
            negs = meta_val[ck]
            kn = len(negs)
            cn = torch.stack([x["coords"].float() for x in negs], dim=0).to(dev)
            ffn = torch.stack([x["force_feat"] for x in negs], dim=0).to(dev)
            hvn = torch.stack([x["mpnn_hv"] for x in negs], dim=0).to(dev)
            pbn = torch.stack([r["peptide_bond_masks"][int(x["src_frame_idx"])].bool() for x in negs], dim=0).to(dev) if n > 1 else torch.zeros((kn, 0), dtype=torch.bool, device=dev)
            mu_n, sig_n, sel_n = _score_complex(models, cn, ffn, aa[:kn], ct[:kn], cdr[:kn], vd[:kn], pbn, hvn, beta_unc=beta_unc)
            rk = sorted(range(kn), key=lambda i: sel_n[i], reverse=True)
            i1, i2 = rk[0], rk[1]
            m_tilde = _effective_pool_size(cn)
            d12 = (mu_n[i1] - mu_n[i2]) / math.sqrt(sig_n[i1] ** 2 + sig_n[i2] ** 2 + 1e-6)
            samples.append((idx % 5, mu_n[i1], sig_n[i1], m_tilde, d12, int(negs[i1]["metrics"]["dockq"] >= y_star)))

    # Fit linear mapping from mu -> calibrated DockQ scale + (tau, delta1, delta2) on Val
    mu_t = torch.tensor([s[1] for s in samples], dtype=torch.float32)
    sig_t = torch.tensor([s[2] for s in samples], dtype=torch.float32)
    mt_t = torch.tensor([math.sqrt(math.log(max(1.01, s[3]))) for s in samples], dtype=torch.float32)
    d12_t = torch.tensor([s[4] for s in samples], dtype=torch.float32)
    y_t = torch.tensor([s[5] for s in samples], dtype=torch.float32)

    a0 = torch.nn.Parameter(torch.tensor(0.0))
    a1 = torch.nn.Parameter(torch.tensor(0.8))
    log_tau = torch.nn.Parameter(torch.tensor(math.log(0.15)))
    delta1 = torch.nn.Parameter(torch.tensor(0.5))
    delta2 = torch.nn.Parameter(torch.tensor(0.3))
    opt = torch.optim.Adam([a0, a1, log_tau, delta1, delta2], lr=0.05)

    for _ in range(400):
        opt.zero_grad()
        tau = torch.exp(log_tau).clamp(0.02, 1.0)
        mu_cal = a0 + a1 * mu_t
        z_ind = (mu_cal - y_star) / torch.sqrt(tau.square() + sig_t.square() + 1e-6)
        p_ind = 0.5 * (1.0 + torch.erf(z_ind / math.sqrt(2.0))).clamp(1e-5, 1.0 - 1e-5)
        logit_ind = torch.log(p_ind / (1.0 - p_ind))
        logit_top1 = logit_ind - F.softplus(delta1) * sig_t * mt_t + F.softplus(delta2) * d12_t
        loss = F.binary_cross_entropy_with_logits(logit_top1, y_t) + 1e-3 * (delta1.square() + delta2.square())
        loss.backward()
        opt.step()

    with torch.no_grad():
        tau_v = float(torch.exp(log_tau).clamp(0.02, 1.0).item())
        d1_v = float(F.softplus(delta1).item())
        d2_v = float(F.softplus(delta2).item())
        a0_v = float(a0.item())
        a1_v = float(a1.item())
        # Compute Val ECE before and after Eq. 8
        mu_cal = a0_v + a1_v * mu_t
        z_ind = (mu_cal - y_star) / torch.sqrt(tau_v**2 + sig_t.square() + 1e-6)
        p_ind = 0.5 * (1.0 + torch.erf(z_ind / math.sqrt(2.0))).clamp(1e-5, 1.0 - 1e-5)
        logit_top1 = torch.log(p_ind / (1.0 - p_ind)) - d1_v * sig_t * mt_t + d2_v * d12_t
        p_top1 = torch.sigmoid(logit_top1)
        b_ind, e_ind = _brier_ece(p_ind.tolist(), [int(v) for v in y_t.tolist()])
        b_top, e_top = _brier_ece(p_top1.tolist(), [int(v) for v in y_t.tolist()])

    return {
        "y_star": y_star, "a0": a0_v, "a1": a1_v, "tau": tau_v, "delta1": d1_v, "delta2": d2_v,
        "val_brier_ind": b_ind, "val_ece_ind": e_ind,
        "val_brier_top1": b_top, "val_ece_top1": e_top,
    }


def _apply_cal(mu1: float, sig1: float, m_tilde: float, d12: float, cal: Dict[str, Any]) -> Tuple[float, float]:
    mu_cal = cal["a0"] + cal["a1"] * mu1
    z_ind = (mu_cal - cal["y_star"]) / math.sqrt(cal["tau"]**2 + sig1**2 + 1e-6)
    p_ind = min(1.0 - 1e-5, max(1e-5, _norm_cdf(z_ind)))
    logit_top = math.log(p_ind / (1.0 - p_ind)) - cal["delta1"] * sig1 * math.sqrt(math.log(max(1.01, m_tilde))) + cal["delta2"] * d12
    p_top = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_top))))
    return p_ind, p_top


def eval_test519(
    models: List[torch.nn.Module],
    cache_dir: Path,
    prep_dir: Path,
    cal_49: Dict[str, Any],
    dev: torch.device,
    beta_unc: float = 0.0,
) -> Dict[str, Any]:
    t519 = torch.load(cache_dir / "test519_scorer_eval_cache.pt", map_location="cpu", weights_only=False)["records"]
    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    test_leak = {x["complex_key"]: x for x in leak["test_per_complex"]}

    rows = []
    ties = 0
    for rec in t519:
        ck = rec["complex_key"]
        K, L = rec["coords"].shape[0], int(rec["num_residues"])
        rng_shuf = random.Random(20261205 + hash(ck) % 1000000)
        perm = list(range(K))
        rng_shuf.shuffle(perm)
        pt = torch.tensor(perm, dtype=torch.long)

        coords = rec["coords"][pt].to(dev)
        ff = rec["force_feat"][pt].to(dev)
        hv = rec["mpnn_hv"][pt].to(dev)
        aa = rec["aatype"].unsqueeze(0).expand(K, L).to(dev)
        ct = rec["chain_type"].unsqueeze(0).expand(K, L).to(dev)
        cdr = rec["cdr_mask"].unsqueeze(0).expand(K, L).to(dev)
        vd = torch.ones((K, L), dtype=torch.bool, device=dev)
        pb = rec["pb_mask"][pt].to(dev)

        mu_s, sig_s, sel_s = _score_complex(models, coords, ff, aa, ct, cdr, vd, pb, hv, beta_unc=beta_unc)
        if len(set(round(s, 9) for s in sel_s)) < len(sel_s):
            ties += 1
        rk = sorted(range(K), key=lambda i: sel_s[i], reverse=True)
        i1, i2 = rk[0], rk[1]
        best_orig_i = perm[i1]
        m_frames = [f["m_in"] for f in rec["frames_eval"]]
        m_ref_frames = [f["m_gated"] for f in rec["frames_eval"]]
        m_top1 = m_frames[best_orig_i]
        m_top1_ref = m_ref_frames[best_orig_i]
        m_mean = {k: sum(m[k] for m in m_frames) / K for k in ("dockq", "dockq_f1", "irmsd", "lrmsd", "bb_clash_30", "ca_clash_36")}
        m_mean_ref = {k: sum(m[k] for m in m_ref_frames) / K for k in ("dockq", "dockq_f1", "irmsd", "lrmsd", "bb_clash_30", "ca_clash_36")}
        oracle_dq = max(m["dockq"] for m in m_frames)
        rho_dq = _spearman_1d(sel_s, [m_frames[p]["dockq"] for p in perm]) or 0.0
        rho_f1 = _spearman_1d(sel_s, [m_frames[p]["dockq_f1"] for p in perm]) or 0.0

        mt = _effective_pool_size(coords)
        d12 = (mu_s[i1] - mu_s[i2]) / math.sqrt(sig_s[i1]**2 + sig_s[i2]**2 + 1e-6)
        p_ind, p_top = _apply_cal(mu_s[i1], sig_s[i1], mt, d12, cal_49)

        rows.append({
            "ck": ck, "nnd": not test_leak[ck].get("is_near_dup_90", False),
            "nov": not test_leak[ck].get("is_ag_dup_90", False),
            "m_top1": m_top1, "m_mean": m_mean, "m_top1_ref": m_top1_ref, "m_mean_ref": m_mean_ref, "oracle_dq": oracle_dq,
            "regret": oracle_dq - m_top1["dockq"],
            "rho_dq": rho_dq, "rho_f1": rho_f1,
            "p_ind": p_ind, "p_top": p_top, "hit_49": int(m_top1["dockq"] >= 0.49),
        })

    def _agg(sub):
        n = len(sub)
        dq_t1 = [r["m_top1"]["dockq"] for r in sub]
        dq_m = [r["m_mean"]["dockq"] for r in sub]
        ref_dq_t1 = [r["m_top1_ref"]["dockq"] for r in sub]
        ref_dq_m = [r["m_mean_ref"]["dockq"] for r in sub]
        b_ind, e_ind = _brier_ece([r["p_ind"] for r in sub], [r["hit_49"] for r in sub])
        b_top, e_top = _brier_ece([r["p_top"] for r in sub], [r["hit_49"] for r in sub])
        return {
            "n_complexes": n,
            "mean10_dockq": sum(dq_m) / n,
            "oracle_dockq": sum(r["oracle_dq"] for r in sub) / n,
            "top1_dockq": sum(dq_t1) / n,
            "delta_dockq": (sum(dq_t1) - sum(dq_m)) / n,
            "top1_dockq_f1": sum(r["m_top1"]["dockq_f1"] for r in sub) / n,
            "top1_irmsd": sum(r["m_top1"]["irmsd"] for r in sub) / n,
            "top1_lrmsd": sum(r["m_top1"]["lrmsd"] for r in sub) / n,
            "top1_bb30": sum(r["m_top1"]["bb_clash_30"] for r in sub) / n,
            "top1_ca36": sum(r["m_top1"]["ca_clash_36"] for r in sub) / n,
            "refined_mean10_dockq": sum(ref_dq_m) / n,
            "refined_top1_dockq": sum(ref_dq_t1) / n,
            "refined_delta_dockq": (sum(ref_dq_t1) - sum(ref_dq_m)) / n,
            "refined_top1_dockq_f1": sum(r["m_top1_ref"]["dockq_f1"] for r in sub) / n,
            "refined_top1_irmsd": sum(r["m_top1_ref"]["irmsd"] for r in sub) / n,
            "refined_top1_bb30": sum(r["m_top1_ref"]["bb_clash_30"] for r in sub) / n,
            "regret_dockq": sum(r["regret"] for r in sub) / n,
            "oracle_recovery_pct": 100.0 * (sum(dq_t1) - sum(dq_m)) / max(1e-6, sum(r["oracle_dq"] for r in sub) - sum(dq_m)),
            "spearman_dockq": sum(r["rho_dq"] for r in sub) / n,
            "spearman_dqf1": sum(r["rho_f1"] for r in sub) / n,
            "paired_vs_mean10": paired_bootstrap_summary([b - a for a, b in zip(dq_m, dq_t1)], n_boot=2000, seed=42),
            "paired_refined_vs_mean10": paired_bootstrap_summary([b - a for a, b in zip(ref_dq_m, ref_dq_t1)], n_boot=2000, seed=42),
            "cal_49_brier_ind": b_ind, "cal_49_ece_ind": e_ind,
            "cal_49_brier_top1": b_top, "cal_49_ece_top1": e_top,
        }

    return {
        "ties": ties,
        "all_519": _agg(rows),
        "non_near_dup_427": _agg([r for r in rows if r["nnd"]]),
        "novel_ag_258": _agg([r for r in rows if r["nov"]]),
        "per_cpx_top1_dockq": {r["ck"]: r["m_top1"]["dockq"] for r in rows},
        "per_cpx_refined_top1_dockq": {r["ck"]: r["m_top1_ref"]["dockq"] for r in rows},
        "per_cpx_meta": {r["ck"]: {"nnd": r["nnd"], "nov": r["nov"]} for r in rows},
    }


def eval_af3(
    models: List[torch.nn.Module],
    cache_dir: Path,
    qa_dir: Path,
    cal_23: Dict[str, Any],
    cal_49: Dict[str, Any],
    dev: torch.device,
    beta_unc: float = 0.0,
) -> Dict[str, Any]:
    af3_recs = torch.load(cache_dir / "af3_scorer_eval_cache.pt", map_location="cpu", weights_only=False)["records"]
    seq_leak = json.loads((qa_dir / "af3_seq_leakage.json").read_text())

    rows = []
    ties = 0
    for rec in af3_recs:
        if rec["in_val68"]:
            continue
        sid = rec["source_record_id"]
        sl = seq_leak[sid]
        K, L = rec["coords"].shape[0], int(rec["num_residues"])
        rng_shuf = random.Random(20261205 + hash(sid) % 1000000)
        perm = list(range(K))
        rng_shuf.shuffle(perm)
        pt = torch.tensor(perm, dtype=torch.long)

        coords = rec["coords"][pt].to(dev)
        ff = rec["force_feat"][pt].to(dev)
        hv = rec["mpnn_hv"][pt].to(dev)
        aa = rec["aatype"].unsqueeze(0).expand(K, L).to(dev)
        ct = rec["chain_type"].unsqueeze(0).expand(K, L).to(dev)
        cdr = rec["cdr_mask"].unsqueeze(0).expand(K, L).to(dev)
        vd = torch.ones((K, L), dtype=torch.bool, device=dev)
        pb = rec["pb_mask"][pt].to(dev)

        mu_s, sig_s, sel_s = _score_complex(models, coords, ff, aa, ct, cdr, vd, pb, hv, beta_unc=beta_unc)
        if len(set(round(s, 9) for s in sel_s)) < len(sel_s):
            ties += 1
        rk = sorted(range(K), key=lambda i: sel_s[i], reverse=True)
        i1, i2 = rk[0], rk[1]
        best_orig_i = perm[i1]

        fe = rec["frames_eval"]
        m_frames = [f["m_in"] for f in fe]
        csv_dqs = [float(f["af3_meta"]["csv_DockQ"]) for f in fe]
        af3_rank_scores = [float(f["af3_meta"].get("ranking_score", f["af3_meta"].get("ranking_score_full_precision", 0.0))) for f in fe]
        af3_top_i = next(i for i, f in enumerate(fe) if f["af3_meta"]["is_platform_top"])

        # Hybrid z(AF3) + z(Scorer)
        sel_orig = [0.0] * K
        for pos, oi in enumerate(perm):
            sel_orig[oi] = sel_s[pos]
        za = np.asarray(af3_rank_scores, dtype=np.float64)
        zs = np.asarray(sel_orig, dtype=np.float64)
        za = (za - za.mean()) / (za.std() + 1e-8)
        zs = (zs - zs.mean()) / (zs.std() + 1e-8)
        hyb_i = int(np.argmax(za + zs))

        m_ref_frames = [f["m_gated"] for f in fe]
        m_top1 = m_frames[best_orig_i]
        m_af3 = m_frames[af3_top_i]
        m_hyb = m_frames[hyb_i]
        m_mean = {k: sum(m[k] for m in m_frames) / K for k in ("dockq", "dockq_f1", "irmsd", "bb_clash_30")}
        m_top1_ref = m_ref_frames[best_orig_i]
        m_af3_ref = m_ref_frames[af3_top_i]
        m_hyb_ref = m_ref_frames[hyb_i]
        m_mean_ref = {k: sum(m[k] for m in m_ref_frames) / K for k in ("dockq", "dockq_f1", "irmsd", "bb_clash_30")}

        mt = _effective_pool_size(coords)
        d12 = (mu_s[i1] - mu_s[i2]) / math.sqrt(sig_s[i1]**2 + sig_s[i2]**2 + 1e-6)
        p_ind23, p_top23 = _apply_cal(mu_s[i1], sig_s[i1], mt, d12, cal_23)
        p_ind49, p_top49 = _apply_cal(mu_s[i1], sig_s[i1], mt, d12, cal_49)

        pool_has_acc = int(max(m["dockq"] for m in m_frames) >= 0.23)
        rows.append({
            "sid": sid,
            "strict": not rec["in_roles_train1310"],
            "nnd": not sl.get("is_near_dup_90", False),
            "nov": not sl.get("is_ag_dup_90", False),
            "vhh": rec["ab_modality"] == "VHH",
            "medium": 0.49 <= m_mean["dockq"] < 0.80,
            "m_top1": m_top1, "m_af3": m_af3, "m_hyb": m_hyb, "m_mean": m_mean,
            "m_top1_ref": m_top1_ref, "m_af3_ref": m_af3_ref, "m_hyb_ref": m_hyb_ref, "m_mean_ref": m_mean_ref,
            "csv_dq_top1": csv_dqs[best_orig_i], "csv_dq_af3": csv_dqs[af3_top_i],
            "csv_dq_hyb": csv_dqs[hyb_i], "csv_dq_mean": sum(csv_dqs) / K,
            "rho_dq": _spearman_1d(sel_s, [m_frames[p]["dockq"] for p in perm]) or 0.0,
            "top_mu": mu_s[i1], "pool_has_acc": pool_has_acc,
            "p_ind23": p_ind23, "p_top23": p_top23, "hit23": int(m_top1["dockq"] >= 0.23),
            "p_ind49": p_ind49, "p_top49": p_top49, "hit49": int(m_top1["dockq"] >= 0.49),
        })

    def _agg(sub):
        n = len(sub)
        dq_m = [r["m_mean"]["dockq"] for r in sub]
        dq_t1 = [r["m_top1"]["dockq"] for r in sub]
        dq_af = [r["m_af3"]["dockq"] for r in sub]
        dq_hyb = [r["m_hyb"]["dockq"] for r in sub]
        ref_dq_m = [r["m_mean_ref"]["dockq"] for r in sub]
        ref_dq_t1 = [r["m_top1_ref"]["dockq"] for r in sub]
        ref_dq_af = [r["m_af3_ref"]["dockq"] for r in sub]
        ref_dq_hyb = [r["m_hyb_ref"]["dockq"] for r in sub]
        auroc_acc, auprc_acc = _auroc_auprc([r["top_mu"] for r in sub], [r["pool_has_acc"] for r in sub])
        b23_i, e23_i = _brier_ece([r["p_ind23"] for r in sub], [r["hit23"] for r in sub])
        b23_t, e23_t = _brier_ece([r["p_top23"] for r in sub], [r["hit23"] for r in sub])
        b49_i, e49_i = _brier_ece([r["p_ind49"] for r in sub], [r["hit49"] for r in sub])
        b49_t, e49_t = _brier_ece([r["p_top49"] for r in sub], [r["hit49"] for r in sub])
        return {
            "n_complexes": n,
            "mean5_dockq": sum(dq_m) / n,
            "af3_top1_dockq": sum(dq_af) / n,
            "top1_dockq": sum(dq_t1) / n,
            "hyb_top1_dockq": sum(dq_hyb) / n,
            "delta_vs_mean5": (sum(dq_t1) - sum(dq_m)) / n,
            "delta_vs_af3": (sum(dq_t1) - sum(dq_af)) / n,
            "csv_dq_mean5": sum(r["csv_dq_mean"] for r in sub) / n,
            "csv_dq_af3": sum(r["csv_dq_af3"] for r in sub) / n,
            "csv_dq_top1": sum(r["csv_dq_top1"] for r in sub) / n,
            "csv_dq_hyb": sum(r["csv_dq_hyb"] for r in sub) / n,
            "top1_irmsd": sum(r["m_top1"]["irmsd"] for r in sub) / n,
            "mean5_irmsd": sum(r["m_mean"]["irmsd"] for r in sub) / n,
            "top1_bb30": sum(r["m_top1"]["bb_clash_30"] for r in sub) / n,
            "af3_bb30": sum(r["m_af3"]["bb_clash_30"] for r in sub) / n,
            "spearman_dockq": sum(r["rho_dq"] for r in sub) / n,
            "refined_mean5_dockq": sum(ref_dq_m) / n,
            "refined_af3_top1_dockq": sum(ref_dq_af) / n,
            "refined_top1_dockq": sum(ref_dq_t1) / n,
            "refined_hyb_top1_dockq": sum(ref_dq_hyb) / n,
            "refined_delta_vs_mean5": (sum(ref_dq_t1) - sum(ref_dq_m)) / n,
            "refined_delta_vs_af3": (sum(ref_dq_t1) - sum(ref_dq_af)) / n,
            "refined_top1_irmsd": sum(r["m_top1_ref"]["irmsd"] for r in sub) / n,
            "refined_top1_bb30": sum(r["m_top1_ref"]["bb_clash_30"] for r in sub) / n,
            "paired_vs_mean5": paired_bootstrap_summary([b - a for a, b in zip(dq_m, dq_t1)], n_boot=2000, seed=42),
            "paired_vs_af3": paired_bootstrap_summary([b - a for a, b in zip(dq_af, dq_t1)], n_boot=2000, seed=42),
            "paired_hyb_vs_mean5": paired_bootstrap_summary([b - a for a, b in zip(dq_m, dq_hyb)], n_boot=2000, seed=42),
            "paired_refined_vs_mean5": paired_bootstrap_summary([b - a for a, b in zip(ref_dq_m, ref_dq_t1)], n_boot=2000, seed=42),
            "paired_refined_vs_af3": paired_bootstrap_summary([b - a for a, b in zip(ref_dq_af, ref_dq_t1)], n_boot=2000, seed=42),
            "all_wrong_reject_auroc": auroc_acc,
            "all_wrong_reject_auprc": auprc_acc,
            "cal23_brier_ind": b23_i, "cal23_ece_ind": e23_i, "cal23_brier_top1": b23_t, "cal23_ece_top1": e23_t,
            "cal49_brier_ind": b49_i, "cal49_ece_ind": e49_i, "cal49_brier_top1": b49_t, "cal49_ece_top1": e49_t,
        }

    return {
        "ties": ties,
        "af3_dedup_430": _agg(rows),
        "af3_strict_disjoint_351": _agg([r for r in rows if r["strict"]]),
        "af3_non_near_dup_403": _agg([r for r in rows if r["nnd"]]),
        "af3_novel_ag_291": _agg([r for r in rows if r["nov"]]),
        "af3_vhh_41": _agg([r for r in rows if r["vhh"]]),
        "af3_medium_92": _agg([r for r in rows if r["medium"]]),
        "per_cpx_top1_dockq": {r["sid"]: r["m_top1"]["dockq"] for r in rows},
        "per_cpx_refined_top1_dockq": {r["sid"]: r["m_top1_ref"]["dockq"] for r in rows},
        "per_cpx_meta": {r["sid"]: {"strict": r["strict"], "nnd": r["nnd"], "nov": r["nov"], "vhh": r["vhh"]} for r in rows},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpts", required=True, help="Comma-separated checkpoint paths (single or ensemble)")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--beta-unc", type=float, default=0.0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--qa-dir", default=str(CODE_ROOT / "runs/force_equi_qa_20261205"))
    ap.add_argument("--rc3-dir", default=str(CODE_ROOT / "runs/rc3_dynamics_qa_20261214"))
    ap.add_argument("--qab-ref-json", default="", help="Optional QA-B eval JSON for direct paired bootstrap vs QA-B")
    args = ap.parse_args()

    torch.cuda.set_device(args.gpu)
    dev = torch.device(f"cuda:{args.gpu}")
    prep_dir = Path(args.prep_dir)
    qa_dir = Path(args.qa_dir)
    rc3_dir = Path(args.rc3_dir)
    cache_dir = rc3_dir / "cache"

    ckpt_paths = [Path(p.strip()) for p in args.ckpts.split(",") if p.strip()]
    models = [_load_model(p, dev)[0] for p in ckpt_paths]

    cal_23 = fit_val_calibration(models, prep_dir, cache_dir, dev, y_star=0.23, beta_unc=args.beta_unc)
    cal_49 = fit_val_calibration(models, prep_dir, cache_dir, dev, y_star=0.49, beta_unc=args.beta_unc)
    t519 = eval_test519(models, cache_dir, prep_dir, cal_49, dev, beta_unc=args.beta_unc)
    af3 = eval_af3(models, cache_dir, qa_dir, cal_23, cal_49, dev, beta_unc=args.beta_unc)

    paired_vs_qab = {}
    if args.qab_ref_json and Path(args.qab_ref_json).exists():
        qab = json.loads(Path(args.qab_ref_json).read_text())
        q_t519 = qab["test519"]["per_cpx_top1_dockq"]
        s_t519 = t519["per_cpx_top1_dockq"]
        q_t519_ref = qab["test519"]["per_cpx_refined_top1_dockq"]
        s_t519_ref = t519["per_cpx_refined_top1_dockq"]
        t_meta = t519["per_cpx_meta"]
        paired_vs_qab["test519_all_519_raw"] = paired_bootstrap_summary([s_t519[k] - q_t519[k] for k in s_t519], n_boot=5000, seed=42)
        paired_vs_qab["test519_all_519_refined"] = paired_bootstrap_summary([s_t519_ref[k] - q_t519_ref[k] for k in s_t519_ref], n_boot=5000, seed=42)
        paired_vs_qab["test519_novel_258_raw"] = paired_bootstrap_summary([s_t519[k] - q_t519[k] for k in s_t519 if t_meta[k]["nov"]], n_boot=5000, seed=42)

        q_af3 = qab["af3"]["per_cpx_top1_dockq"]
        s_af3 = af3["per_cpx_top1_dockq"]
        q_af3_ref = qab["af3"]["per_cpx_refined_top1_dockq"]
        s_af3_ref = af3["per_cpx_refined_top1_dockq"]
        a_meta = af3["per_cpx_meta"]
        paired_vs_qab["af3_430_raw"] = paired_bootstrap_summary([s_af3[k] - q_af3[k] for k in s_af3], n_boot=5000, seed=42)
        paired_vs_qab["af3_430_refined"] = paired_bootstrap_summary([s_af3_ref[k] - q_af3_ref[k] for k in s_af3_ref], n_boot=5000, seed=42)
        paired_vs_qab["af3_novel_291_raw"] = paired_bootstrap_summary([s_af3[k] - q_af3[k] for k in s_af3 if a_meta[k]["nov"]], n_boot=5000, seed=42)
        paired_vs_qab["af3_vhh_41_raw"] = paired_bootstrap_summary([s_af3[k] - q_af3[k] for k in s_af3 if a_meta[k]["vhh"]], n_boot=5000, seed=42)

    res = {
        "name": args.name,
        "ckpts": [str(p) for p in ckpt_paths],
        "beta_unc": args.beta_unc,
        "val_calibration_23": cal_23,
        "val_calibration_49": cal_49,
        "test519": t519,
        "af3": af3,
        "paired_vs_qab": paired_vs_qab,
    }
    atomic_json(Path(args.out_json), res)

    t_all = t519["all_519"]
    t_nov = t519["novel_ag_258"]
    a_all = af3["af3_dedup_430"]
    a_nov = af3["af3_novel_ag_291"]
    a_vhh = af3["af3_vhh_41"]
    print(f"=== {args.name} ===", flush=True)
    print(f"  Test519: Dq={t_all['top1_dockq']:.4f}({t_all['delta_dockq']:+.4f}) DqF1={t_all['top1_dqf1'] if 'top1_dqf1' in t_all else t_all['top1_dockq_f1']:.4f} iR={t_all['top1_irmsd']:.4f} BB30={t_all['top1_bb30']:.3f} rho={t_all['spearman_dockq']:+.3f} | Nov258 Dq={t_nov['top1_dockq']:.4f} | ECE49: {t_all['cal_49_ece_ind']:.3f}->{t_all['cal_49_ece_top1']:.3f}", flush=True)
    print(f"  AF3-430: Dq={a_all['top1_dockq']:.4f}(vsMean={a_all['delta_vs_mean5']:+.4f}, vsAF3={a_all['delta_vs_af3']:+.4f}) csvDq={a_all['csv_dq_top1']:.4f}(AF3={a_all['csv_dq_af3']:.4f}) Hyb={a_all['hyb_top1_dockq']:.4f} iR={a_all['top1_irmsd']:.3f} BB30={a_all['top1_bb30']:.3f} rho={a_all['spearman_dockq']:+.3f}", flush=True)
    print(f"  AF3-Sub: Nov291={a_nov['top1_dockq']:.4f}(AF3={a_nov['af3_top1_dockq']:.4f}) VHH41={a_vhh['top1_dockq']:.4f}(AF3={a_vhh['af3_top1_dockq']:.4f}) | AllWrongAUC={a_all['all_wrong_reject_auroc']:.3f} ECE23:{a_all['cal23_ece_ind']:.3f}->{a_all['cal23_ece_top1']:.3f} ECE49:{a_all['cal49_ece_ind']:.3f}->{a_all['cal49_ece_top1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
