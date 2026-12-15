#!/usr/bin/env python3
"""Train & Evaluate RC3 Dynamics-Guided Antibody-Antigen Interface Scorers strictly on Train(833) & Val(68)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
_SRC_OR_CODE = CODE_ROOT / "src" if (CODE_ROOT / "src").is_dir() else CODE_ROOT / "code"
sys.path.insert(0, str(_SRC_OR_CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import _so3_exp_batch, apply_se3  # noqa: E402
from dhn_jit.models.dyn_equi_scorer import DynEquiScorer  # noqa: E402
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_metrics_v2 import eval_anti_goodhart_gates  # noqa: E402


def _compute_target(m: Dict[str, Any], target_mode: str) -> float:
    if target_mode == "dq_bal":
        dq_f1 = float(m["dockq_f1"])
        dq = float(m["dockq"])
        ir = float(m["irmsd"])
        ir_score = 1.0 / (1.0 + (ir / 1.5) ** 2)
        lr_score = 1.0 / (1.0 + (float(m["lrmsd"]) / 8.5) ** 2)
        clash_pen = 0.08 * min(3.0, float(m["bb_clash_30"])) + 0.35 * min(2.0, float(m["ca_clash_36"]))
        return 0.50 * dq_f1 + 0.30 * dq + 0.15 * ir_score + 0.05 * lr_score - clash_pen
    # Default anti_goodhart
    return (
        float(m["dockq_f1"])
        + 0.50 * float(m["dockq"])
        - 0.15 * float(m["irmsd"])
        - 0.02 * float(m["lrmsd"])
        - 0.08 * float(m["bb_clash_30"])
        - 0.50 * float(m["ca_clash_36"])
    )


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


def _auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _collate_complex_frames(
    complex_records: List[Dict[str, Any]],
    force_dict: Dict[str, torch.Tensor],
    hv_dict: Optional[Dict[str, torch.Tensor]],
    metrics_dict: Dict[str, Dict[str, Any]],
    k_real: int,
    target_mode: str,
    rng: random.Random,
) -> Dict[str, Any]:
    G = len(complex_records)
    N_max = max(int(r["num_residues"]) for r in complex_records)
    B = G * k_real

    coords = torch.zeros((B, N_max, 4, 3), dtype=torch.float32)
    force_feat = torch.zeros((B, N_max, 46), dtype=torch.float16)
    aatype = torch.full((B, N_max), 21, dtype=torch.long)
    chain_type = torch.zeros((B, N_max), dtype=torch.long)
    cdr_mask = torch.zeros((B, N_max), dtype=torch.bool)
    valid_mask = torch.zeros((B, N_max), dtype=torch.bool)
    pb_mask = torch.zeros((B, max(N_max - 1, 0)), dtype=torch.bool)
    hv_tensor = torch.zeros((B, N_max, 128), dtype=torch.float16) if hv_dict is not None else None

    y_target = torch.zeros((G, k_real), dtype=torch.float32)
    y_dqf1 = torch.zeros((G, k_real), dtype=torch.float32)
    y_dq = torch.zeros((G, k_real), dtype=torch.float32)
    y_ir = torch.zeros((G, k_real), dtype=torch.float32)

    for gi, r in enumerate(complex_records):
        ck = r["complex_key"]
        n = int(r["num_residues"])
        m_rows = metrics_dict[ck]["frames"]
        n_avail = len(r["frames"])
        f_idxs = list(range(n_avail)) if k_real >= n_avail else rng.sample(range(n_avail), k_real)

        for ki, fi in enumerate(f_idxs):
            bi = gi * k_real + ki
            fnum = int(r["frames"][fi])
            iid = f"{ck}_f{fnum:03d}"
            coords[bi, :n] = r["decoys"][fi].float()
            force_feat[bi, :n] = force_dict[iid]
            aatype[bi, :n] = r["aatype"].long()
            chain_type[bi, :n] = r["chain_type"].long()
            cdr_mask[bi, :n] = r["cdr_mask"].bool()
            valid_mask[bi, :n] = True
            if n > 1:
                pb_mask[bi, : n - 1] = r["peptide_bond_masks"][fi].bool()
            if hv_tensor is not None and hv_dict is not None:
                hv_tensor[bi, :n] = hv_dict[iid][:, :128]
            mr = m_rows[fi]
            y_target[gi, ki] = _compute_target(mr, target_mode)
            y_dqf1[gi, ki] = float(mr["dockq_f1"])
            y_dq[gi, ki] = float(mr["dockq"])
            y_ir[gi, ki] = float(mr["irmsd"])

    return {
        "coords": coords, "force_feat": force_feat, "aatype": aatype,
        "chain_type": chain_type, "cdr_mask": cdr_mask, "valid_mask": valid_mask,
        "pb_mask": pb_mask, "mpnn_hv": hv_tensor,
        "y_target": y_target, "y_dqf1": y_dqf1, "y_dq": y_dq, "y_ir": y_ir,
        "G": G, "K": k_real,
    }


def _append_negatives(
    batch: Dict[str, Any],
    recs: List[Dict[str, Any]],
    synth_clash: Optional[Dict[str, List[Dict[str, Any]]]],
    n_clash: int,
    synth_meta: Optional[Dict[str, List[Dict[str, Any]]]],
    n_meta: int,
    target_mode: str,
    dev: torch.device,
    rng: random.Random,
    synth_zero: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    n_zero: int = 0,
) -> Dict[str, Any]:
    G, K = batch["G"], batch["K"]
    N_max = batch["coords"].shape[1]
    coords_gk = batch["coords"].view(G, K, N_max, 4, 3).to(dev)
    ff_gk = batch["force_feat"].view(G, K, N_max, 46).to(dev)
    aa_gk = batch["aatype"].view(G, K, N_max).to(dev)
    ct_gk = batch["chain_type"].view(G, K, N_max).to(dev)
    cdr_gk = batch["cdr_mask"].view(G, K, N_max).to(dev)
    vd_gk = batch["valid_mask"].view(G, K, N_max).to(dev)
    pb_gk = batch["pb_mask"].view(G, K, max(N_max - 1, 0)).to(dev)
    hv_gk = batch["mpnn_hv"].view(G, K, N_max, 128).to(dev) if batch["mpnn_hv"] is not None else None
    yt_gk = batch["y_target"].to(dev)
    ydq_f1_gk = batch["y_dqf1"].to(dev)
    ydq_gk = batch["y_dq"].to(dev)
    yir_gk = batch["y_ir"].to(dev)

    neg_sources = []
    if synth_clash is not None and n_clash > 0:
        neg_sources.append((synth_clash, n_clash))
    if synth_meta is not None and n_meta > 0:
        neg_sources.append((synth_meta, n_meta))
    if synth_zero is not None and n_zero > 0:
        neg_sources.append((synth_zero, n_zero))

    if not neg_sources:
        return {
            "coords": coords_gk.reshape(G * K, N_max, 4, 3),
            "force_feat": ff_gk.reshape(G * K, N_max, 46),
            "aatype": aa_gk.reshape(G * K, N_max),
            "chain_type": ct_gk.reshape(G * K, N_max),
            "cdr_mask": cdr_gk.reshape(G * K, N_max),
            "valid_mask": vd_gk.reshape(G * K, N_max),
            "pb_mask": pb_gk.reshape(G * K, max(N_max - 1, 0)),
            "mpnn_hv": hv_gk.reshape(G * K, N_max, 128) if hv_gk is not None else None,
            "y_target": yt_gk, "y_dqf1": ydq_f1_gk, "y_dq": ydq_gk, "y_ir": yir_gk,
            "G": G, "K": K,
        }

    n_tot_neg = sum(n for _, n in neg_sources)
    syn_coords = torch.zeros((G, n_tot_neg, N_max, 4, 3), dtype=torch.float32)
    syn_ff = torch.zeros((G, n_tot_neg, N_max, 46), dtype=torch.float16)
    syn_hv = torch.zeros((G, n_tot_neg, N_max, 128), dtype=torch.float16) if hv_gk is not None else None
    syn_pb = pb_gk[:, :1].expand(G, n_tot_neg, max(N_max - 1, 0)).cpu().clone()
    syn_yt = torch.zeros((G, n_tot_neg), dtype=torch.float32)
    syn_dqf1 = torch.zeros((G, n_tot_neg), dtype=torch.float32)
    syn_dq = torch.zeros((G, n_tot_neg), dtype=torch.float32)
    syn_ir = torch.zeros((G, n_tot_neg), dtype=torch.float32)

    for gi, r in enumerate(recs):
        n = int(r["num_residues"])
        ck = r["complex_key"]
        si = 0
        for s_dict, n_take in neg_sources:
            pool = s_dict[ck]
            if n_take <= len(pool):
                chosen = rng.sample(pool, n_take)
            else:
                chosen = [rng.choice(pool) for _ in range(n_take)]
            for item in chosen:
                syn_coords[gi, si, :n] = item["coords"]
                syn_ff[gi, si, :n] = item["force_feat"]
                if syn_hv is not None:
                    syn_hv[gi, si, :n] = item["mpnn_hv"]
                if n > 1:
                    src_fi = int(item["src_frame_idx"])
                    syn_pb[gi, si, : n - 1] = r["peptide_bond_masks"][src_fi].bool()
                m_syn = item["metrics"]
                syn_yt[gi, si] = _compute_target(m_syn, target_mode)
                syn_dqf1[gi, si] = float(m_syn["dockq_f1"])
                syn_dq[gi, si] = float(m_syn["dockq"])
                syn_ir[gi, si] = float(m_syn["irmsd"])
                si += 1

    K_tot = K + n_tot_neg
    return {
        "coords": torch.cat([coords_gk, syn_coords.to(dev)], dim=1).reshape(G * K_tot, N_max, 4, 3),
        "force_feat": torch.cat([ff_gk, syn_ff.to(dev)], dim=1).reshape(G * K_tot, N_max, 46),
        "aatype": torch.cat([aa_gk, aa_gk[:, :1].expand(G, n_tot_neg, N_max)], dim=1).reshape(G * K_tot, N_max),
        "chain_type": torch.cat([ct_gk, ct_gk[:, :1].expand(G, n_tot_neg, N_max)], dim=1).reshape(G * K_tot, N_max),
        "cdr_mask": torch.cat([cdr_gk, cdr_gk[:, :1].expand(G, n_tot_neg, N_max)], dim=1).reshape(G * K_tot, N_max),
        "valid_mask": torch.cat([vd_gk, vd_gk[:, :1].expand(G, n_tot_neg, N_max)], dim=1).reshape(G * K_tot, N_max),
        "pb_mask": torch.cat([pb_gk, syn_pb.to(dev)], dim=1).reshape(G * K_tot, max(N_max - 1, 0)),
        "mpnn_hv": torch.cat([hv_gk, syn_hv.to(dev)], dim=1).reshape(G * K_tot, N_max, 128) if hv_gk is not None else None,
        "y_target": torch.cat([yt_gk, syn_yt.to(dev)], dim=1),
        "y_dqf1": torch.cat([ydq_f1_gk, syn_dqf1.to(dev)], dim=1),
        "y_dq": torch.cat([ydq_gk, syn_dq.to(dev)], dim=1),
        "y_ir": torch.cat([yir_gk, syn_ir.to(dev)], dim=1),
        "G": G, "K": K_tot,
    }


def run_se3_invariance_check(
    model: nn.Module,
    val_records: List[Dict[str, Any]],
    val_force: Dict[str, torch.Tensor],
    val_hv: Optional[Dict[str, torch.Tensor]],
    val_metrics: Dict[str, Dict[str, Any]],
    target_mode: str,
    dev: torch.device,
) -> float:
    model.eval()
    rng_chk = random.Random(77)
    batch = _collate_complex_frames(val_records[:2], val_force, val_hv, val_metrics, k_real=4, target_mode=target_mode, rng=rng_chk)
    coords = batch["coords"].to(dev)
    ff = batch["force_feat"].to(dev)
    aa = batch["aatype"].to(dev)
    ct = batch["chain_type"].to(dev)
    cdr = batch["cdr_mask"].to(dev)
    vd = batch["valid_mask"].to(dev)
    pb = batch["pb_mask"].to(dev)
    hv = batch["mpnn_hv"].to(dev) if batch["mpnn_hv"] is not None else None

    gen = torch.Generator(device="cpu").manual_seed(2026)
    Q, _ = torch.linalg.qr(torch.randn((3, 3), generator=gen))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    R = Q.unsqueeze(0).expand(coords.shape[0], 3, 3).to(dev)
    t = (torch.randn((coords.shape[0], 3), generator=gen) * 25.0).to(dev)
    coords_rot = apply_se3(coords, R, t)

    with torch.no_grad():
        s0 = model(coords, ff, aa, ct, cdr, vd, pb, mpnn_hv=hv, group_shape=(batch["G"], batch["K"]))["score"]
        s1 = model(coords_rot, ff, aa, ct, cdr, vd, pb, mpnn_hv=hv, group_shape=(batch["G"], batch["K"]))["score"]
    err = float((s0 - s1).abs().max().item())
    print(f"[Gate 2 SE(3) Invariance] max |score(RX+t) - score(X)| = {err:.3e}", flush=True)
    assert err < 1e-4, f"SE(3) invariance failed: {err}"
    return err


def _normal_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))


def compute_loss(
    out: Dict[str, torch.Tensor],
    y_target: torch.Tensor,
    y_dqf1: torch.Tensor,
    y_dq: torch.Tensor,
    y_ir: torch.Tensor,
    G: int,
    K: int,
    loss_mode: str,
    edcl_weight: float = 0.15,
    persist_weight: float = 0.25,
    cap_diff_y: float = 0.55,
    cross_cpx_weight: float = 0.35,
    listnet_tau: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    scores = out["score"].view(G, K)
    pred_dqf1 = out["pred_dockq_f1"].view(G, K)
    pred_ir = out["pred_irmsd"].view(G, K)

    loss_cal = F.smooth_l1_loss(pred_dqf1, y_dqf1, beta=0.05) + 0.25 * F.smooth_l1_loss(pred_ir, y_ir, beta=0.20)

    # Edge persistence supervision (if DynEquiScorer)
    loss_persist = scores.new_zeros(())
    if "edge_w_ij" in out and persist_weight > 0:
        w_ij = out["edge_w_ij"]                     # [B, M, K_nbr]
        nbr_inter = out["edge_nbr_inter"].float()   # [B, M, K_nbr]
        probe_p = out["edge_persist_target"]        # [B, M, K_nbr]
        qual_gate = y_dq.reshape(G * K, 1, 1).clamp(0.0, 1.0)
        target_p = (probe_p * qual_gate).detach()
        loss_persist = (F.smooth_l1_loss(w_ij, target_p, beta=0.1, reduction="none") * nbr_inter).sum() / nbr_inter.sum().clamp_min(1.0)

    if loss_mode == "qab_baseline":
        p_true = torch.softmax(y_target / 0.05, dim=1)
        loss_list = -(p_true * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
        diff_s = scores.unsqueeze(2) - scores.unsqueeze(1)
        diff_y = y_target.unsqueeze(2) - y_target.unsqueeze(1)
        vp = (diff_y > 0.01).float()
        loss_pair = (F.softplus(-diff_s) * diff_y.clamp_min(0.0) * vp).sum() / vp.sum().clamp_min(1.0)
        total = loss_list + 2.0 * loss_pair + 0.25 * loss_cal + persist_weight * loss_persist
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_main": float(loss_list.detach().item()),
            "loss_pair": float(loss_pair.detach().item()),
            "loss_cal": float(loss_cal.detach().item()),
            "loss_persist": float(loss_persist.detach().item()),
        }

    # Hierarchical probabilistic + Top-1 regret terms (Eq. 6-7)
    sigma = out["sigma"].view(G, K)
    e = scores - y_target
    e_bar = e.mean(dim=1, keepdim=True)
    loss_mean = e_bar.square().mean()

    diff_s = scores.unsqueeze(2) - scores.unsqueeze(1)
    diff_y = y_target.unsqueeze(2) - y_target.unsqueeze(1)
    vp = (diff_y > 0.01).float()

    if loss_mode == "rc3_sharp_v2":
        p_true = torch.softmax(y_target / listnet_tau, dim=1)
        loss_list = -(p_true * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
        w_pair = diff_y.clamp(0.0, cap_diff_y)
        loss_pair = (F.softplus(-diff_s) * w_pair * vp).sum() / vp.sum().clamp_min(1.0)

        m_star = y_target.argmax(dim=1, keepdim=True)
        y_star = y_target.gather(1, m_star)
        s_star = scores.gather(1, m_star)
        gap_c = (y_star - y_target).clamp(0.0, cap_diff_y)
        loss_top = (gap_c * F.relu(scores - s_star + 0.25 * gap_c).square()).mean()

        r_cent = (e - e_bar).detach()
        var = sigma.square() + 1e-4
        loss_unc = 0.5 * (torch.log(var) + r_cent.square() / var).mean()

        loss_edcl = scores.new_zeros(())
        if "z_proj" in out and edcl_weight > 0:
            z = out["z_proj"].view(G, K, -1)
            sim = torch.bmm(z, z.transpose(1, 2))
            y_hi = y_target >= y_target.quantile(0.75, dim=1, keepdim=True)
            y_lo = y_target <= y_target.quantile(0.50, dim=1, keepdim=True)
            pm = (y_hi.unsqueeze(2) & y_hi.unsqueeze(1)).float() * (1.0 - torch.eye(K, device=scores.device).unsqueeze(0))
            nm = (y_hi.unsqueeze(2) & y_lo.unsqueeze(1)).float()
            loss_edcl = ((1.0 - sim) * pm).sum() / pm.sum().clamp_min(1.0) + 2.0 * (F.relu(sim - 0.15).square() * nm * w_pair).sum() / nm.sum().clamp_min(1.0)

        loss_cross = scores.new_zeros(())
        if cross_cpx_weight > 0:
            y_glob = y_target.clamp(-0.5, 1.0).reshape(-1)
            s_glob = scores.reshape(-1)
            dy_g = y_glob.unsqueeze(1) - y_glob.unsqueeze(0)
            ds_g = s_glob.unsqueeze(1) - s_glob.unsqueeze(0)
            vp_g = (dy_g > 0.05).float()
            loss_cross_pair = (F.softplus(-ds_g) * dy_g.clamp(0.0, cap_diff_y) * vp_g).sum() / vp_g.sum().clamp_min(1.0)
            loss_anchor = F.smooth_l1_loss(s_glob, y_glob, beta=0.10)
            loss_cross = cross_cpx_weight * loss_cross_pair + 0.35 * loss_anchor

        total = 1.0 * loss_list + 2.0 * loss_pair + 0.5 * loss_top + 0.15 * loss_unc + 0.25 * loss_cal + persist_weight * loss_persist + edcl_weight * loss_edcl + loss_cross
        return total, {
            "loss_total": float(total.detach().item()), "loss_pair": float(loss_pair.detach().item()),
            "loss_top": float(loss_top.detach().item()), "loss_unc": float(loss_unc.detach().item()),
            "loss_persist": float(loss_persist.detach().item()), "loss_edcl": float(loss_edcl.detach().item()),
            "loss_cross": float(loss_cross.detach().item()),
        }

    if loss_mode == "rc3_sharp_hier":
        p_true = torch.softmax(y_target / 0.05, dim=1)
        loss_list = -(p_true * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
        loss_pair = (F.softplus(-diff_s) * diff_y.clamp_min(0.0) * vp).sum() / vp.sum().clamp_min(1.0)
        m_star = y_target.argmax(dim=1, keepdim=True)
        y_star = y_target.gather(1, m_star)
        s_star = scores.gather(1, m_star)
        gap = (y_star - y_target).clamp_min(0.0)
        loss_top = (gap * F.relu(scores - s_star + 0.25 * gap).square()).mean()
        r_cent = (e - e_bar).detach()
        var = sigma.square() + 1e-4
        loss_unc = 0.5 * (torch.log(var) + r_cent.square() / var).mean()
        loss_edcl = scores.new_zeros(())
        if "z_proj" in out and edcl_weight > 0:
            z = out["z_proj"].view(G, K, -1)
            sim = torch.bmm(z, z.transpose(1, 2))
            y_hi = y_target >= y_target.quantile(0.75, dim=1, keepdim=True)
            y_lo = y_target <= y_target.quantile(0.50, dim=1, keepdim=True)
            pm = (y_hi.unsqueeze(2) & y_hi.unsqueeze(1)).float() * (1.0 - torch.eye(K, device=scores.device).unsqueeze(0))
            nm = (y_hi.unsqueeze(2) & y_lo.unsqueeze(1)).float()
            loss_edcl = ((1.0 - sim) * pm).sum() / pm.sum().clamp_min(1.0) + 2.0 * (F.relu(sim - 0.15).square() * nm * diff_y.clamp_min(0.0)).sum() / nm.sum().clamp_min(1.0)
        total = 1.0 * loss_list + 2.0 * loss_pair + 0.5 * loss_mean + 0.5 * loss_top + 0.15 * loss_unc + 0.25 * loss_cal + persist_weight * loss_persist + edcl_weight * loss_edcl
        return total, {
            "loss_total": float(total.detach().item()), "loss_mean": float(loss_mean.detach().item()),
            "loss_pair": float(loss_pair.detach().item()), "loss_top": float(loss_top.detach().item()),
            "loss_unc": float(loss_unc.detach().item()), "loss_persist": float(loss_persist.detach().item()),
            "loss_edcl": float(loss_edcl.detach().item()),
        }

    if loss_mode == "plackett_luce_dcg":
        # Top-weighted DCG gain & ListNet
        y_shift = (y_target - y_target.min(dim=1, keepdim=True).values).clamp(0.0, 2.0)
        dcg_w = (torch.exp(y_shift * 2.5) - 1.0).unsqueeze(2)
        pair_l = F.softplus(-diff_s) * diff_y.clamp_min(0.0) * (1.0 + 0.5 * dcg_w)
        loss_pair = (pair_l * vp).sum() / vp.sum().clamp_min(1.0)
        p_true = torch.softmax(y_target / 0.05, dim=1)
        loss_list = -(p_true * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
    else:
        # Gaussian pairwise preference P_ml = Phi((mu_m - mu_l) / sqrt(sigma_m^2 + sigma_l^2))
        var_pair = sigma.unsqueeze(2).square() + sigma.unsqueeze(1).square() + 1e-4
        z_ml = diff_s / torch.sqrt(var_pair)
        p_ml = _normal_cdf(z_ml).clamp(1e-6, 1.0 - 1e-6)
        loss_pair = (-torch.log(p_ml) * diff_y.clamp_min(0.0) * vp).sum() / vp.sum().clamp_min(1.0)
        p_true = torch.softmax(y_target / 0.05, dim=1)
        loss_list = -(p_true * F.log_softmax(scores, dim=1)).sum(dim=1).mean()

    # Asymmetric Top-1 Oracle-Violation Regret
    m_star = y_target.argmax(dim=1, keepdim=True)
    y_star = y_target.gather(1, m_star)
    s_star = scores.gather(1, m_star)
    gap = (y_star - y_target).clamp_min(0.0)
    viol = F.relu(scores - s_star + 0.35 * gap)
    loss_top = (gap * viol.square()).mean()

    # Heteroscedastic centered-residual Gaussian NLL for sigma
    r_cent = (e - e_bar).detach()
    var = sigma.square() + 1e-4
    loss_unc = 0.5 * (torch.log(var) + r_cent.square() / var).mean()

    # Optional EDCL energy-guided contrastive loss on z_proj
    loss_edcl = scores.new_zeros(())
    if loss_mode == "edcl_hier_regret" and "z_proj" in out:
        z = out["z_proj"].view(G, K, -1)
        sim = torch.bmm(z, z.transpose(1, 2))  # [-1, 1]
        # Top-quarter near-native anchors vs lower-half negatives
        y_rank_hi = y_target >= y_target.quantile(0.75, dim=1, keepdim=True)
        y_rank_lo = y_target <= y_target.quantile(0.50, dim=1, keepdim=True)
        pos_mask = (y_rank_hi.unsqueeze(2) & y_rank_hi.unsqueeze(1)).float() * (1.0 - torch.eye(K, device=scores.device).unsqueeze(0))
        neg_mask = (y_rank_hi.unsqueeze(2) & y_rank_lo.unsqueeze(1)).float()
        pos_loss = ((1.0 - sim) * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)
        neg_margin = F.relu(sim - 0.15)
        neg_loss = (neg_margin.square() * neg_mask * (y_target.unsqueeze(2) - y_target.unsqueeze(1)).clamp_min(0.0)).sum() / neg_mask.sum().clamp_min(1.0)
        loss_edcl = pos_loss + 2.0 * neg_loss

    total = (
        1.0 * loss_mean
        + 0.5 * loss_list
        + 2.0 * loss_pair
        + 2.0 * loss_top
        + 0.15 * loss_unc
        + 0.25 * loss_cal
        + persist_weight * loss_persist
        + edcl_weight * loss_edcl
    )
    return total, {
        "loss_total": float(total.detach().item()),
        "loss_mean": float(loss_mean.detach().item()),
        "loss_pair": float(loss_pair.detach().item()),
        "loss_top": float(loss_top.detach().item()),
        "loss_unc": float(loss_unc.detach().item()),
        "loss_persist": float(loss_persist.detach().item()),
        "loss_edcl": float(loss_edcl.detach().item()),
    }


@torch.inference_mode()
def evaluate_val(
    model: nn.Module,
    val_records: List[Dict[str, Any]],
    val_force: Dict[str, torch.Tensor],
    val_hv: Optional[Dict[str, torch.Tensor]],
    val_metrics: Dict[str, Dict[str, Any]],
    nov_keys: set,
    target_mode: str,
    dev: torch.device,
    synth_clash: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    synth_meta: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    model.eval()
    rng_shuf = random.Random(999123)
    per_c_rows: List[Tuple[str, Dict[str, Any], Dict[str, Any], float, float]] = []
    ties = 0
    pool_top_scores: List[float] = []
    pool_labels: List[int] = []  # 1 if pool has DockQ >= 0.23 else 0

    for r in val_records:
        ck = r["complex_key"]
        batch = _collate_complex_frames([r], val_force, val_hv, val_metrics, k_real=len(r["frames"]), target_mode=target_mode, rng=rng_shuf)
        perm = list(range(batch["K"]))
        rng_shuf.shuffle(perm)
        pt = torch.tensor(perm, dtype=torch.long)
        out = model(
            batch["coords"][pt].to(dev), batch["force_feat"][pt].to(dev),
            batch["aatype"][pt].to(dev), batch["chain_type"][pt].to(dev),
            batch["cdr_mask"][pt].to(dev), batch["valid_mask"][pt].to(dev),
            batch["pb_mask"][pt].to(dev),
            mpnn_hv=(batch["mpnn_hv"][pt].to(dev) if batch["mpnn_hv"] is not None else None),
            group_shape=(1, len(perm)),
        )
        sc = out["score"].detach().cpu().tolist()
        if len(set(round(s, 9) for s in sc)) < len(sc):
            ties += 1

        best_shuf_i = max(range(len(perm)), key=lambda i: sc[i])
        best_orig_i = perm[best_shuf_i]
        m_frames = val_metrics[ck]["frames"]
        m_top1 = m_frames[best_orig_i]
        keys_avg = ("dockq", "dockq_f1", "irmsd", "lrmsd", "fnat", "fnat_precision", "cb_precision", "cb_f1", "bb_clash_30", "ca_clash_36", "cn_rmse_gt")
        m_mean = {k: sum(m[k] for m in m_frames) / len(m_frames) for k in keys_avg}

        shuf_dqf1 = [m_frames[p]["dockq_f1"] for p in perm]
        shuf_nir = [-m_frames[p]["irmsd"] for p in perm]
        rho_f1 = _spearman_1d(sc, shuf_dqf1) or 0.0
        rho_ir = _spearman_1d(sc, shuf_nir) or 0.0
        per_c_rows.append((ck, m_mean, m_top1, rho_f1, rho_ir))

        has_acc = int(max(m["dockq"] for m in m_frames) >= 0.23)
        pool_top_scores.append(max(sc))
        pool_labels.append(has_acc)

    def _agg(sub):
        nc = max(1, len(sub))
        keys_avg = ("dockq", "dockq_f1", "irmsd", "lrmsd", "fnat", "fnat_precision", "cb_precision", "cb_f1", "bb_clash_30", "ca_clash_36", "cn_rmse_gt")
        inp = {k: sum(x[1][k] for x in sub) / nc for k in keys_avg}
        out_m = {k: sum(x[2][k] for x in sub) / nc for k in keys_avg}
        gates = eval_anti_goodhart_gates({"complex_macro": {"input": inp, "out": out_m}})
        return {
            "n_complexes": len(sub), "input": inp, "out": out_m,
            "delta": {k: out_m[k] - inp[k] for k in keys_avg},
            "rho_dqf1": sum(x[3] for x in sub) / nc,
            "rho_neg_irmsd": sum(x[4] for x in sub) / nc,
            "gates": gates,
        }

    def _eval_neg_reject(neg_dict):
        if neg_dict is None:
            return None, None
        r0, r1, n_tot = 0, 0, 0
        wrong_pool_tops = []
        for r in val_records:
            ck = r["complex_key"]
            if ck not in neg_dict:
                continue
            negs = neg_dict[ck]
            # Pick first two or (near, wrong)
            src_fi = int(negs[0]["src_frame_idx"])
            src_fnum = int(r["frames"][src_fi])
            src_iid = f"{ck}_f{src_fnum:03d}"
            n = int(r["num_residues"])
            items = [negs[0], negs[-1]]
            c_p = torch.stack([r["decoys"][src_fi].float(), items[0]["coords"].float(), items[1]["coords"].float()], dim=0).to(dev)
            ff_p = torch.stack([val_force[src_iid], items[0]["force_feat"], items[1]["force_feat"]], dim=0).to(dev)
            aa_p = r["aatype"].long().unsqueeze(0).expand(3, n).to(dev)
            ct_p = r["chain_type"].long().unsqueeze(0).expand(3, n).to(dev)
            cdr_p = r["cdr_mask"].bool().unsqueeze(0).expand(3, n).to(dev)
            vd_p = torch.ones((3, n), dtype=torch.bool, device=dev)
            pb_p = r["peptide_bond_masks"][src_fi].bool().unsqueeze(0).expand(3, max(n - 1, 0)).to(dev) if n > 1 else torch.zeros((3, 0), dtype=torch.bool, device=dev)
            hv_p = torch.stack([val_hv[src_iid][:, :128], items[0]["mpnn_hv"], items[1]["mpnn_hv"]], dim=0).to(dev) if val_hv is not None else None
            sc = model(c_p, ff_p, aa_p, ct_p, cdr_p, vd_p, pb_p, mpnn_hv=hv_p, group_shape=(3, 1))["score"].tolist()
            if sc[1] < sc[0]:
                r0 += 1
            if sc[2] < sc[0]:
                r1 += 1
            wrong_pool_tops.append(max(sc[1], sc[2]))
            n_tot += 1
        return float(r0 / max(1, n_tot)), float(r1 / max(1, n_tot)), wrong_pool_tops

    rej_04, rej_08, _ = _eval_neg_reject(synth_clash) if synth_clash is not None else (None, None, [])
    rej_near, rej_wrong, wrong_tops = _eval_neg_reject(synth_meta) if synth_meta is not None else (None, None, [])

    mix_auroc = None
    if wrong_tops:
        pos_only = [s for s, l in zip(pool_top_scores, pool_labels) if l == 1]
        mix_scores = pos_only + wrong_tops
        mix_labels = [1] * len(pos_only) + [0] * len(wrong_tops)
        mix_auroc = _auroc(mix_scores, mix_labels)

    return {
        "ties": ties,
        "all_68": _agg(per_c_rows),
        "novel_ag_18": _agg([x for x in per_c_rows if x[0] in nov_keys]),
        "clash_reject_04": rej_04,
        "clash_reject_08": rej_08,
        "meta_near_reject": rej_near,
        "meta_wrong_reject": rej_wrong,
        "mixed_pool_reject_auroc": mix_auroc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--meta-dir", default=str(CODE_ROOT / "runs/rc3_dynamics_qa_20261214/cache"))
    ap.add_argument("--arch", default="dyn_scorer", choices=["equiqa", "dyn_scorer"])
    ap.add_argument("--loss-mode", default="edcl_hier_regret", choices=["qab_baseline", "rc3_hier_regret", "plackett_luce_dcg", "edcl_hier_regret", "rc3_sharp_hier", "rc3_sharp_v2"])
    ap.add_argument("--target-mode", default="anti_goodhart", choices=["anti_goodhart", "dq_bal"])
    ap.add_argument("--hidden-size", type=int, default=96)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--edge-dim", type=int, default=32)
    ap.add_argument("--use-mpnn-hv", type=int, default=1)
    ap.add_argument("--use-biophys", type=int, default=1)
    ap.add_argument("--use-thermal-probe", type=int, default=1)
    ap.add_argument("--use-edge-pool", type=int, default=1)
    ap.add_argument("--use-sparse-ipa", type=int, default=0)
    ap.add_argument("--use-residual-dyn", type=int, default=0)
    ap.add_argument("--n-synth-clash", type=int, default=2)
    ap.add_argument("--n-synth-meta", type=int, default=0)
    ap.add_argument("--n-zero-wrong", type=int, default=0)
    ap.add_argument("--cap-diff-y", type=float, default=0.55)
    ap.add_argument("--cross-cpx-weight", type=float, default=0.35)
    ap.add_argument("--listnet-tau", type=float, default=0.05)
    ap.add_argument("--edcl-weight", type=float, default=0.15)
    ap.add_argument("--persist-weight", type=float, default=0.25)
    ap.add_argument("--total-updates", type=int, default=1600)
    ap.add_argument("--warmup-updates", type=int, default=120)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--micro-batch-cpx", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--k-real", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--swa-start", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    dev = torch.device("cuda:0")
    prep_dir = Path(args.prep_dir)
    meta_dir = Path(args.meta_dir)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    use_hv = bool(args.use_mpnn_hv)
    print(f"[{args.arm_name}] arch={args.arch} loss={args.loss_mode} target={args.target_mode} hv={use_hv} probe={args.use_thermal_probe} edge_pool={args.use_edge_pool} ipa={args.use_sparse_ipa}", flush=True)

    tr_records = torch.load(prep_dir / "cache_train.pt", map_location="cpu", weights_only=False)["records"]
    val_records = torch.load(prep_dir / "cache_val.pt", map_location="cpu", weights_only=False)["records"]
    tr_force = torch.load(prep_dir / "mpnn_force_cache/force_train.pt", map_location="cpu", weights_only=False)["records"]
    val_force = torch.load(prep_dir / "mpnn_force_cache/force_val.pt", map_location="cpu", weights_only=False)["records"]
    tr_metrics = torch.load(prep_dir / "mpnn_force_cache/train_frame_metrics.pt", map_location="cpu", weights_only=False)["records"]
    val_metrics = torch.load(prep_dir / "mpnn_force_cache/val_frame_metrics.pt", map_location="cpu", weights_only=False)["records"]

    tr_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_train.pt", map_location="cpu", weights_only=False)["records"] if use_hv else None
    val_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_val.pt", map_location="cpu", weights_only=False)["records"] if use_hv else None

    synth_clash_tr = torch.load(prep_dir / "mpnn_force_cache/synth_neg_train.pt", map_location="cpu", weights_only=False)["records"]
    synth_clash_val = torch.load(prep_dir / "mpnn_force_cache/synth_neg_val.pt", map_location="cpu", weights_only=False)["records"]
    meta_tr_p = meta_dir / "metastable_neg_train.pt"
    meta_val_p = meta_dir / "metastable_neg_val.pt"
    synth_meta_tr = torch.load(meta_tr_p, map_location="cpu", weights_only=False)["records"] if meta_tr_p.exists() else None
    synth_meta_val = torch.load(meta_val_p, map_location="cpu", weights_only=False)["records"] if meta_val_p.exists() else None
    zc_tr_p = meta_dir / "zeroclash_wrong_train.pt"
    zc_val_p = meta_dir / "zeroclash_wrong_val.pt"
    zc_wrong_tr = torch.load(zc_tr_p, map_location="cpu", weights_only=False)["records"] if (args.n_zero_wrong > 0 and zc_tr_p.exists()) else None
    zc_wrong_val = torch.load(zc_val_p, map_location="cpu", weights_only=False)["records"] if (args.n_zero_wrong > 0 and zc_val_p.exists()) else None

    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    nov_keys = {x["complex_key"] for x in (leak.get("validation_per_complex") or leak.get("val_per_complex") or []) if not x.get("is_ag_dup_90", False)}

    if args.arch == "equiqa":
        model_cfg = {
            "hidden_size": args.hidden_size, "depth": args.depth, "num_heads": 4, "edge_dim": args.edge_dim,
            "mlp_ratio": 2.0, "k_intra": 16, "k_inter": 20, "pocket_cutoff": 16.0, "pocket_max_nodes": 256,
            "iface_cutoff": 10.0, "attn_drop": 0.10, "drop": 0.20, "drop_path": 0.10,
            "use_mpnn_hv": use_hv, "mpnn_hv_dim": 128, "mpnn_hv_bottleneck": 16, "mpnn_hv_drop": 0.35,
            "use_set_rank": False,
        }
        model = EquiQARanker(**model_cfg).to(dev)
    else:
        model_cfg = {
            "hidden_size": args.hidden_size, "depth": args.depth, "num_heads": 4, "edge_dim": args.edge_dim,
            "mlp_ratio": 2.0, "k_intra": 16, "k_inter": 20, "pocket_cutoff": 16.0, "pocket_max_nodes": 256,
            "iface_cutoff": 10.0, "attn_drop": 0.10, "drop": 0.20, "drop_path": 0.10,
            "use_mpnn_hv": use_hv, "mpnn_hv_dim": 128, "mpnn_hv_bottleneck": 16, "mpnn_hv_drop": 0.35,
            "use_biophys": bool(args.use_biophys),
            "use_thermal_probe": bool(args.use_thermal_probe),
            "use_edge_persistence_pool": bool(args.use_edge_pool),
            "use_sparse_ipa": bool(args.use_sparse_ipa),
            "use_residual_dyn": bool(args.use_residual_dyn),
        }
        model = DynEquiScorer(**model_cfg).to(dev)

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    swa_state = None
    swa_count = 0
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.arm_name}] Trainable params={n_params/1e3:.1f}K on {torch.cuda.get_device_name(0)}", flush=True)
    run_se3_invariance_check(model, val_records, val_force, val_hv, val_metrics, args.target_mode, dev)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.05)

    def _lr_scale(u: int) -> float:
        if u <= args.warmup_updates:
            return max(0.05, float(u) / max(1, args.warmup_updates))
        prog = float(u - args.warmup_updates) / max(1, args.total_updates - args.warmup_updates)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    order = list(range(len(tr_records)))
    rng.shuffle(order)
    cursor = 0
    best_key = None
    best_summary: Optional[Dict[str, Any]] = None
    val_history: List[Dict[str, Any]] = []
    t_start = time.time()

    for upd in range(1, args.total_updates + 1):
        for pg in opt.param_groups:
            pg["lr"] = args.lr * _lr_scale(upd)

        model.train()
        opt.zero_grad()
        acc_metrics: Dict[str, float] = {}

        for _ in range(args.grad_accum):
            if cursor + args.micro_batch_cpx > len(order):
                rng.shuffle(order)
                cursor = 0
            idxs = order[cursor : cursor + args.micro_batch_cpx]
            cursor += args.micro_batch_cpx
            recs = [tr_records[i] for i in idxs]
            raw_b = _collate_complex_frames(recs, tr_force, tr_hv, tr_metrics, k_real=args.k_real, target_mode=args.target_mode, rng=rng)
            b = _append_negatives(
                raw_b, recs,
                synth_clash_tr, args.n_synth_clash,
                synth_meta_tr, args.n_synth_meta,
                args.target_mode, dev, rng,
                synth_zero=zc_wrong_tr, n_zero=args.n_zero_wrong,
            )
            out = model(
                b["coords"], b["force_feat"], b["aatype"], b["chain_type"],
                b["cdr_mask"], b["valid_mask"], b["pb_mask"],
                mpnn_hv=b["mpnn_hv"], group_shape=(b["G"], b["K"]),
            )
            loss, m_step = compute_loss(
                out, b["y_target"], b["y_dqf1"], b["y_dq"], b["y_ir"],
                b["G"], b["K"], args.loss_mode, args.edcl_weight, args.persist_weight,
                cap_diff_y=args.cap_diff_y, cross_cpx_weight=args.cross_cpx_weight, listnet_tau=args.listnet_tau,
            )
            (loss / float(args.grad_accum)).backward()
            for km, vm in m_step.items():
                acc_metrics[km] = acc_metrics.get(km, 0.0) + vm / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for kp, vp in model.state_dict().items():
                if vp.is_floating_point():
                    ema_state[kp].mul_(0.99).add_(vp.detach(), alpha=0.01)
                else:
                    ema_state[kp].copy_(vp)
            if args.swa_start > 0 and upd >= args.swa_start and upd % 25 == 0:
                if swa_state is None:
                    swa_state = {k: v.detach().clone() for k, v in ema_state.items()}
                    swa_count = 1
                else:
                    for k in swa_state:
                        if swa_state[k].is_floating_point():
                            swa_state[k].mul_(swa_count / (swa_count + 1.0)).add_(ema_state[k], alpha=1.0 / (swa_count + 1.0))
                    swa_count += 1

        if upd % 100 == 0 or upd == 1:
            print(f"[{args.arm_name} u={upd:04d}] loss={acc_metrics['loss_total']:.4f} elapsed={time.time()-t_start:.1f}s", flush=True)

        if upd % args.val_every == 0 or upd == args.total_updates:
            bak = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema_state, strict=True)
            v_res = evaluate_val(
                model, val_records, val_force, val_hv, val_metrics, nov_keys,
                args.target_mode, dev, synth_clash=synth_clash_val, synth_meta=synth_meta_val,
            )
            model.load_state_dict(bak, strict=True)

            a68, n18 = v_res["all_68"], v_res["novel_ag_18"]
            oa, da, ga = a68["out"], a68["delta"], a68["gates"]
            on, dn, gn = n18["out"], n18["delta"], n18["gates"]
            assert v_res["ties"] == 0, f"Detected ties on Val: {v_res['ties']}"
            rmw = v_res["mixed_pool_reject_auroc"] or 0.0
            print(
                f"  [VAL u={upd:04d}] All68: Dq={oa['dockq']:.4f}({da['dockq']:+.4f}) DqF1={oa['dockq_f1']:.4f}({da['dockq_f1']:+.4f}) iR={oa['irmsd']:.3f} rhoF1={a68['rho_dqf1']:+.3f} g={ga['n_gates']}/4 | "
                f"Nov18: Dq={on['dockq']:.4f} DqF1={on['dockq_f1']:.4f} g={gn['n_gates']}/4 | rej08={v_res['clash_reject_08'] or 0:.2f} metaW={v_res['meta_wrong_reject'] or 0:.2f} mixAUC={rmw:.3f}",
                flush=True,
            )
            row = {"update": upd, "train": acc_metrics, "val": v_res}
            val_history.append(row)

            sel_key = (
                int(upd >= 300),
                int(ga["gate_pass"]),
                int(gn["n_gates"] >= 3),
                round(float(oa["dockq_f1"]) + 0.35 * float(on["dockq_f1"]) + 0.08 * float(a68["rho_dqf1"]) + 0.015 * int(gn["gate_pass"]), 6),
                -round(float(oa["irmsd"]), 6),
                -upd,
            )
            if best_key is None or sel_key > best_key:
                best_key = sel_key
                best_summary = row
                torch.save({
                    "arm_name": args.arm_name, "arch": args.arch, "loss_mode": args.loss_mode,
                    "target_mode": args.target_mode, "update": upd,
                    "model_cfg": model_cfg, "ema_state": ema_state, "val_summary": v_res,
                }, ckpt_dir / "best.pt")

    if swa_state is not None:
        model.load_state_dict(swa_state, strict=True)
        v_swa = evaluate_val(
            model, val_records, val_force, val_hv, val_metrics, nov_keys,
            args.target_mode, dev, synth_clash=synth_clash_val, synth_meta=synth_meta_val,
        )
        torch.save({
            "arm_name": args.arm_name + "_swa", "arch": args.arch, "loss_mode": args.loss_mode,
            "target_mode": args.target_mode, "update": args.total_updates,
            "model_cfg": model_cfg, "ema_state": swa_state, "val_summary": v_swa,
        }, ckpt_dir / "swa.pt")
        print(f"  [SWA] All68: Dq={v_swa['all_68']['out']['dockq']:.4f} DqF1={v_swa['all_68']['out']['dockq_f1']:.4f} rhoF1={v_swa['all_68']['rho_dqf1']:+.3f}", flush=True)

    atomic_json(run_dir / "val_history.json", {"arm_name": args.arm_name, "args": vars(args), "best": best_summary, "history": val_history})
    print(f"[{args.arm_name}] Done in {time.time()-t_start:.1f}s! Best u={best_summary['update']} Val68 Dq={best_summary['val']['all_68']['out']['dockq']:.4f} DqF1={best_summary['val']['all_68']['out']['dockq_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
