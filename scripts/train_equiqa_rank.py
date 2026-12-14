#!/usr/bin/env python3
"""Train Track 1: EquiQA-Rank (SE(3)-invariant equilibrium physics + force-norm interface ranker).

Supports 3 clean ablation arms:
  - QA-A: pure physics + force norms + pocket graph (use_mpnn_hv=False, use_set_rank=False)
  - QA-B: QA-A + bottlenecked MPNN h_V_enc (use_mpnn_hv=True, use_set_rank=False)
  - QA-C: QA-A + permutation-equivariant cross-decoy set attention (use_mpnn_hv=False, use_set_rank=True)
"""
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

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import (  # noqa: E402
    _so3_exp_batch,
    apply_se3,
    build_gt_interface_mask,
)
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_metrics_v2 import K_IFACE, compute_single_metrics, eval_anti_goodhart_gates  # noqa: E402
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import extract_gt_free_physics_and_forces_chunk, _load_mpnn  # noqa: E402


def _anti_goodhart_target(m: Dict[str, Any]) -> float:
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


def _collate_complex_frames(
    complex_records: List[Dict[str, Any]],
    force_dict: Dict[str, torch.Tensor],
    hv_dict: Optional[Dict[str, torch.Tensor]],
    metrics_dict: Dict[str, Dict[str, Any]],
    k_real: int,
    rng: random.Random,
) -> Dict[str, Any]:
    """Pack G complexes x k_real frames each into padded tensors [G*k_real, N_max, ...]."""
    G = len(complex_records)
    N_max = max(int(r["num_residues"]) for r in complex_records)
    B = G * k_real

    coords = torch.zeros((B, N_max, 4, 3), dtype=torch.float32)
    force_feat = torch.zeros((B, N_max, 46), dtype=torch.float16)
    aatype = torch.full((B, N_max), 21, dtype=torch.long)
    chain_type = torch.zeros((B, N_max), dtype=torch.long)
    cdr_mask = torch.zeros((B, N_max), dtype=torch.bool)
    valid_mask = torch.zeros((B, N_max), dtype=torch.bool)
    gt_mask = torch.zeros((B, N_max), dtype=torch.bool)
    gt = torch.zeros((B, N_max, 4, 3), dtype=torch.float32)
    pb_mask = torch.zeros((B, max(N_max - 1, 0)), dtype=torch.bool)
    hv_tensor = torch.zeros((B, N_max, 128), dtype=torch.float16) if hv_dict is not None else None

    y_target = torch.zeros((G, k_real), dtype=torch.float32)
    y_dqf1 = torch.zeros((G, k_real), dtype=torch.float32)
    y_ir = torch.zeros((G, k_real), dtype=torch.float32)
    cids_list: List[List[str]] = []
    n_res_list: List[int] = []
    chosen_frame_idx: List[List[int]] = []

    for gi, r in enumerate(complex_records):
        ck = r["complex_key"]
        n = int(r["num_residues"])
        n_res_list.append(n)
        cids_list.append(r["chain_ids"])
        m_rows = metrics_dict[ck]["frames"]
        n_avail = len(r["frames"])
        if k_real >= n_avail:
            f_idxs = list(range(n_avail))
        else:
            f_idxs = rng.sample(range(n_avail), k_real)
        chosen_frame_idx.append(f_idxs)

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
            gt_mask[bi, :n] = r["gt_mask"].bool()
            gt[bi, :n] = r["gt"].float()
            if n > 1:
                pb_mask[bi, : n - 1] = r["peptide_bond_masks"][fi].bool()
            if hv_tensor is not None and hv_dict is not None:
                hv_tensor[bi, :n] = hv_dict[iid][:, :128]
            mr = m_rows[fi]
            y_target[gi, ki] = _anti_goodhart_target(mr)
            y_dqf1[gi, ki] = float(mr["dockq_f1"])
            y_ir[gi, ki] = float(mr["irmsd"])

    return {
        "coords": coords,
        "force_feat": force_feat,
        "aatype": aatype,
        "chain_type": chain_type,
        "cdr_mask": cdr_mask,
        "valid_mask": valid_mask,
        "gt_mask": gt_mask,
        "gt": gt,
        "pb_mask": pb_mask,
        "mpnn_hv": hv_tensor,
        "y_target": y_target,
        "y_dqf1": y_dqf1,
        "y_ir": y_ir,
        "cids_list": cids_list,
        "n_res_list": n_res_list,
        "G": G,
        "K": k_real,
    }


@torch.no_grad()
def _extract_hv_only(mpnn: Any, pmu: Any, x: torch.Tensor, aa: torch.Tensor, ce: torch.Tensor, ri: torch.Tensor, vd: torch.Tensor) -> torch.Tensor:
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


def _append_online_synth_negatives(
    batch: Dict[str, Any],
    mpnn: Any,
    pmu: Any,
    dev: torch.device,
    n_synth: int,
    rng: random.Random,
) -> Dict[str, Any]:
    """Generate `n_synth` online clash-crush & SE(3) rigid-perturbation negatives per complex."""
    G, K = batch["G"], batch["K"]
    N_max = batch["coords"].shape[1]
    coords_gk = batch["coords"].view(G, K, N_max, 4, 3).to(dev)
    ff_gk = batch["force_feat"].view(G, K, N_max, 46).to(dev)
    aa_gk = batch["aatype"].view(G, K, N_max).to(dev)
    ct_gk = batch["chain_type"].view(G, K, N_max).to(dev)
    cdr_gk = batch["cdr_mask"].view(G, K, N_max).to(dev)
    vd_gk = batch["valid_mask"].view(G, K, N_max).to(dev)
    gm_gk = batch["gt_mask"].view(G, K, N_max).to(dev)
    gt_gk = batch["gt"].view(G, K, N_max, 4, 3).to(dev)
    pb_gk = batch["pb_mask"].view(G, K, max(N_max - 1, 0)).to(dev)
    hv_gk = batch["mpnn_hv"].view(G, K, N_max, 128).to(dev) if batch["mpnn_hv"] is not None else None

    yt_gk = batch["y_target"].to(dev)
    ydq_gk = batch["y_dqf1"].to(dev)
    yir_gk = batch["y_ir"].to(dev)

    if n_synth <= 0:
        return {
            "coords": coords_gk.reshape(G * K, N_max, 4, 3),
            "force_feat": ff_gk.reshape(G * K, N_max, 46),
            "aatype": aa_gk.reshape(G * K, N_max),
            "chain_type": ct_gk.reshape(G * K, N_max),
            "cdr_mask": cdr_gk.reshape(G * K, N_max),
            "valid_mask": vd_gk.reshape(G * K, N_max),
            "pb_mask": pb_gk.reshape(G * K, max(N_max - 1, 0)),
            "mpnn_hv": hv_gk.reshape(G * K, N_max, 128) if hv_gk is not None else None,
            "y_target": yt_gk,
            "y_dqf1": ydq_gk,
            "y_ir": yir_gk,
            "G": G,
            "K": K,
        }

    syn_coords = torch.zeros((G, n_synth, N_max, 4, 3), device=dev, dtype=torch.float32)
    syn_ff = torch.zeros((G, n_synth, N_max, 46), device=dev, dtype=torch.float16)
    syn_hv = torch.zeros((G, n_synth, N_max, 128), device=dev, dtype=torch.float16) if hv_gk is not None else None
    syn_yt = torch.zeros((G, n_synth), device=dev, dtype=torch.float32)
    syn_dq = torch.zeros((G, n_synth), device=dev, dtype=torch.float32)
    syn_ir = torch.zeros((G, n_synth), device=dev, dtype=torch.float32)

    syn_aa = aa_gk[:, :n_synth]
    syn_ct = ct_gk[:, :n_synth]
    syn_cdr = cdr_gk[:, :n_synth]
    syn_vd = vd_gk[:, :n_synth]
    syn_pb = pb_gk[:, :n_synth]

    for gi in range(G):
        n = batch["n_res_list"][gi]
        cids = batch["cids_list"][gi]
        ct0 = ct_gk[gi, 0, :n]
        aa0 = aa_gk[gi, 0, :n]
        vd0 = vd_gk[gi, 0, :n]
        gm0 = gm_gk[gi, 0, :n]
        gt0 = gt_gk[gi, 0, :n]
        v_gt = vd0 & gm0
        gt_iface = build_gt_interface_mask(gt0.unsqueeze(0), ct0.unsqueeze(0), gm0.unsqueeze(0), cutoff=K_IFACE)[0].bool() & v_gt

        # Pick among upper-half frames so inward crush turns clean decoys into clashed negatives
        order = torch.argsort(yt_gk[gi], descending=True).tolist()
        src_pool = order[: max(1, K // 2)]

        x_syn_list = []
        for si in range(n_synth):
            src_k = rng.choice(src_pool)
            x_base = coords_gk[gi, src_k, :n].clone()
            pb0 = pb_gk[gi, src_k, : max(n - 1, 0)]
            syn_pb[gi, si, : max(n - 1, 0)] = pb0

            f_iface = build_gt_interface_mask(x_base.unsqueeze(0), ct0.unsqueeze(0), vd0.unsqueeze(0), cutoff=K_IFACE)[0].bool() & vd0
            ab = (ct0 == 0) & f_iface & vd0
            ag = (ct0 == 1) & f_iface & vd0
            if not ab.any(): ab = (ct0 == 0) & vd0
            if not ag.any(): ag = (ct0 == 1) & vd0
            u_rad = F.normalize(x_base[ab, 1].mean(0) - x_base[ag, 1].mean(0), dim=0)

            if si % 2 == 0:
                # Synthetic inward-crush negative (Null_0.4 / 0.8 / 1.1)
                delta = rng.choice([0.4, 0.7, 1.0])
                x_new = x_base.clone()
                x_new[ct0 == 1] += delta * u_rad.view(1, 1, 3)
            else:
                # Random SE(3) rigid displacement + rotation on Ag
                delta_r = rng.uniform(-1.0, 1.0)
                t_tan = torch.randn(3, device=dev)
                t_tan = t_tan - (t_tan * u_rad).sum() * u_rad
                t_tan = F.normalize(t_tan, dim=0) * rng.uniform(0.3, 1.2)
                rot_rad = rng.uniform(2.0, 7.0) * math.pi / 180.0
                axis = F.normalize(torch.randn(3, device=dev), dim=0)
                R = _so3_exp_batch((axis * rot_rad).unsqueeze(0))[0]
                piv = x_base[ag, 1].mean(0)
                x_ag = (x_base - piv) @ R.T + piv + delta_r * u_rad + t_tan
                x_new = torch.where((ct0 == 1)[:, None, None], x_ag, x_base)

            syn_coords[gi, si, :n] = x_new
            x_syn_list.append(x_new)
            with torch.no_grad():
                m_syn = compute_single_metrics(x_new, gt0, v_gt, gt_iface, pb0, ct0, cids, aatype=aa0)
            syn_yt[gi, si] = _anti_goodhart_target(m_syn)
            syn_dq[gi, si] = float(m_syn["dockq_f1"])
            syn_ir[gi, si] = float(m_syn["irmsd"])

        x_chunk = torch.stack(x_syn_list, dim=0)
        out_ff = extract_gt_free_physics_and_forces_chunk(x_chunk, ct0, aa0, cids, vd0, mpnn, pmu)
        packed = torch.cat([
            out_ff["scalars"], out_ff["f_cpx_loc"], out_ff["f_dlb_loc"],
            out_ff["f_clash_loc"], out_ff["clash_stats"],
        ], dim=-1)
        syn_ff[gi, :, :n] = packed
        if syn_hv is not None:
            ce, ri = build_chain_and_res_idx(cids)
            ce_b = ce.to(dev).unsqueeze(0).expand(n_synth, n)
            ri_b = ri.to(dev).unsqueeze(0).expand(n_synth, n)
            aa_b = aa0.unsqueeze(0).expand(n_synth, n)
            vd_b = vd0.unsqueeze(0).expand(n_synth, n)
            syn_hv[gi, :, :n] = _extract_hv_only(mpnn, pmu, x_chunk, aa_b, ce_b, ri_b, vd_b)

    K_tot = K + n_synth
    return {
        "coords": torch.cat([coords_gk, syn_coords], dim=1).reshape(G * K_tot, N_max, 4, 3),
        "force_feat": torch.cat([ff_gk, syn_ff], dim=1).reshape(G * K_tot, N_max, 46),
        "aatype": torch.cat([aa_gk, syn_aa], dim=1).reshape(G * K_tot, N_max),
        "chain_type": torch.cat([ct_gk, syn_ct], dim=1).reshape(G * K_tot, N_max),
        "cdr_mask": torch.cat([cdr_gk, syn_cdr], dim=1).reshape(G * K_tot, N_max),
        "valid_mask": torch.cat([vd_gk, syn_vd], dim=1).reshape(G * K_tot, N_max),
        "pb_mask": torch.cat([pb_gk, syn_pb], dim=1).reshape(G * K_tot, max(N_max - 1, 0)),
        "mpnn_hv": torch.cat([hv_gk, syn_hv], dim=1).reshape(G * K_tot, N_max, 128) if hv_gk is not None else None,
        "y_target": torch.cat([yt_gk, syn_yt], dim=1),
        "y_dqf1": torch.cat([ydq_gk, syn_dq], dim=1),
        "y_ir": torch.cat([yir_gk, syn_ir], dim=1),
        "G": G,
        "K": K_tot,
    }


def _append_cached_synth_negatives(
    batch: Dict[str, Any],
    recs: List[Dict[str, Any]],
    synth_dict: Dict[str, List[Dict[str, Any]]],
    dev: torch.device,
    n_synth: int,
    rng: random.Random,
) -> Dict[str, Any]:
    """Append pre-extracted hard negatives from synth_neg_train.pt with zero online MPNN calls."""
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
    ydq_gk = batch["y_dqf1"].to(dev)
    yir_gk = batch["y_ir"].to(dev)

    if n_synth <= 0:
        return {
            "coords": coords_gk.reshape(G * K, N_max, 4, 3),
            "force_feat": ff_gk.reshape(G * K, N_max, 46),
            "aatype": aa_gk.reshape(G * K, N_max),
            "chain_type": ct_gk.reshape(G * K, N_max),
            "cdr_mask": cdr_gk.reshape(G * K, N_max),
            "valid_mask": vd_gk.reshape(G * K, N_max),
            "pb_mask": pb_gk.reshape(G * K, max(N_max - 1, 0)),
            "mpnn_hv": hv_gk.reshape(G * K, N_max, 128) if hv_gk is not None else None,
            "y_target": yt_gk,
            "y_dqf1": ydq_gk,
            "y_ir": yir_gk,
            "G": G,
            "K": K,
        }

    syn_coords = torch.zeros((G, n_synth, N_max, 4, 3), dtype=torch.float32)
    syn_ff = torch.zeros((G, n_synth, N_max, 46), dtype=torch.float16)
    syn_hv = torch.zeros((G, n_synth, N_max, 128), dtype=torch.float16) if hv_gk is not None else None
    syn_pb = pb_gk[:, :n_synth].cpu().clone()
    syn_yt = torch.zeros((G, n_synth), dtype=torch.float32)
    syn_dq = torch.zeros((G, n_synth), dtype=torch.float32)
    syn_ir = torch.zeros((G, n_synth), dtype=torch.float32)

    for gi, r in enumerate(recs):
        n = int(r["num_residues"])
        pool = synth_dict[r["complex_key"]]
        chosen = pool[:n_synth] if n_synth <= len(pool) else [rng.choice(pool) for _ in range(n_synth)]
        for si, item in enumerate(chosen):
            syn_coords[gi, si, :n] = item["coords"]
            syn_ff[gi, si, :n] = item["force_feat"]
            if syn_hv is not None:
                syn_hv[gi, si, :n] = item["mpnn_hv"]
            if n > 1:
                src_fi = int(item["src_frame_idx"])
                syn_pb[gi, si, : n - 1] = r["peptide_bond_masks"][src_fi].bool()
            m_syn = item["metrics"]
            syn_yt[gi, si] = _anti_goodhart_target(m_syn)
            syn_dq[gi, si] = float(m_syn["dockq_f1"])
            syn_ir[gi, si] = float(m_syn["irmsd"])

    K_tot = K + n_synth
    return {
        "coords": torch.cat([coords_gk, syn_coords.to(dev)], dim=1).reshape(G * K_tot, N_max, 4, 3),
        "force_feat": torch.cat([ff_gk, syn_ff.to(dev)], dim=1).reshape(G * K_tot, N_max, 46),
        "aatype": torch.cat([aa_gk, aa_gk[:, :n_synth]], dim=1).reshape(G * K_tot, N_max),
        "chain_type": torch.cat([ct_gk, ct_gk[:, :n_synth]], dim=1).reshape(G * K_tot, N_max),
        "cdr_mask": torch.cat([cdr_gk, cdr_gk[:, :n_synth]], dim=1).reshape(G * K_tot, N_max),
        "valid_mask": torch.cat([vd_gk, vd_gk[:, :n_synth]], dim=1).reshape(G * K_tot, N_max),
        "pb_mask": torch.cat([pb_gk, syn_pb.to(dev)], dim=1).reshape(G * K_tot, max(N_max - 1, 0)),
        "mpnn_hv": torch.cat([hv_gk, syn_hv.to(dev)], dim=1).reshape(G * K_tot, N_max, 128) if hv_gk is not None else None,
        "y_target": torch.cat([yt_gk, syn_yt.to(dev)], dim=1),
        "y_dqf1": torch.cat([ydq_gk, syn_dq.to(dev)], dim=1),
        "y_ir": torch.cat([yir_gk, syn_ir.to(dev)], dim=1),
        "G": G,
        "K": K_tot,
    }


def run_se3_invariance_check(
    model: EquiQARanker,
    val_records: List[Dict[str, Any]],
    val_force: Dict[str, torch.Tensor],
    val_hv: Optional[Dict[str, torch.Tensor]],
    val_metrics: Dict[str, Dict[str, Any]],
    dev: torch.device,
) -> float:
    """Verify SE(3) score invariance on validation complexes and return maximum absolute score error."""
    model.eval()
    rng_chk = random.Random(77)
    batch = _collate_complex_frames(val_records[:2], val_force, val_hv, val_metrics, k_real=4, rng=rng_chk)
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
    print(f"[EquiQARanker SE(3) Gate] max |score(RX+t) - score(X)| = {err:.3e}", flush=True)
    assert err < 1e-4, f"SE(3) invariance failed: {err}"
    return err


def compute_rank_loss(out: Dict[str, torch.Tensor], y_target: torch.Tensor, y_dqf1: torch.Tensor, y_ir: torch.Tensor, G: int, K: int) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute composite ranking + calibration loss: ListNet (tau=0.05) + 2.0*margin-weighted pairwise + 0.25*SmoothL1."""
    scores = out["score"].view(G, K)
    pred_dqf1 = out["pred_dockq_f1"].view(G, K)
    pred_ir = out["pred_irmsd"].view(G, K)

    # 1. ListNet KL loss with temperature 0.05 on target
    p_true = torch.softmax(y_target / 0.05, dim=1)
    log_p_pred = F.log_softmax(scores, dim=1)
    loss_list = -(p_true * log_p_pred).sum(dim=1).mean()

    # 2. Margin-weighted pairwise logistic ranking loss over all pairs
    diff_s = scores.unsqueeze(2) - scores.unsqueeze(1)   # [G, K, K]
    diff_y = y_target.unsqueeze(2) - y_target.unsqueeze(1)
    valid_pair = diff_y > 0.01
    pair_loss = F.softplus(-diff_s) * diff_y.clamp_min(0.0)
    loss_pair = (pair_loss * valid_pair.float()).sum() / valid_pair.float().sum().clamp_min(1.0)

    # 3. Auxiliary calibration loss
    loss_cal = F.smooth_l1_loss(pred_dqf1, y_dqf1, beta=0.05) + 0.25 * F.smooth_l1_loss(pred_ir, y_ir, beta=0.20)

    total = loss_list + 2.0 * loss_pair + 0.25 * loss_cal
    return total, {
        "loss_total": float(total.detach().item()),
        "loss_list": float(loss_list.detach().item()),
        "loss_pair": float(loss_pair.detach().item()),
        "loss_cal": float(loss_cal.detach().item()),
    }


@torch.inference_mode()
def evaluate_val(
    model: EquiQARanker,
    val_records: List[Dict[str, Any]],
    val_force: Dict[str, torch.Tensor],
    val_hv: Optional[Dict[str, torch.Tensor]],
    val_metrics: Dict[str, Dict[str, Any]],
    nov_keys: set,
    dev: torch.device,
    synth_val: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Strictly blind evaluation on Val(68) with shuffled frame order & 0-tie audit."""
    model.eval()
    rng_shuf = random.Random(999123)
    per_c_rows: List[Tuple[str, Dict[str, Any], Dict[str, Any], float, float]] = []
    ties = 0

    for r in val_records:
        ck = r["complex_key"]
        batch = _collate_complex_frames([r], val_force, val_hv, val_metrics, k_real=len(r["frames"]), rng=rng_shuf)
        # Shuffle the 10 frames deterministically to guarantee complete frame-order blindness
        perm = list(range(batch["K"]))
        rng_shuf.shuffle(perm)
        perm_t = torch.tensor(perm, dtype=torch.long)
        coords = batch["coords"][perm_t].to(dev)
        ff = batch["force_feat"][perm_t].to(dev)
        aa = batch["aatype"][perm_t].to(dev)
        ct = batch["chain_type"][perm_t].to(dev)
        cdr = batch["cdr_mask"][perm_t].to(dev)
        vd = batch["valid_mask"][perm_t].to(dev)
        pb = batch["pb_mask"][perm_t].to(dev)
        hv = batch["mpnn_hv"][perm_t].to(dev) if batch["mpnn_hv"] is not None else None

        out = model(coords, ff, aa, ct, cdr, vd, pb, mpnn_hv=hv, group_shape=(1, len(perm)))
        sc = out["score"].detach().cpu().tolist()
        if len(set(round(s, 9) for s in sc)) < len(sc):
            ties += 1

        # Evaluate Top-1 picked frame & Mean-of-10
        best_shuf_i = max(range(len(perm)), key=lambda i: sc[i])
        best_orig_i = perm[best_shuf_i]
        m_frames = val_metrics[ck]["frames"]
        m_top1 = m_frames[best_orig_i]
        keys_avg = ("dockq", "dockq_f1", "irmsd", "lrmsd", "fnat", "fnat_precision", "cb_precision", "cb_f1", "bb_clash_30", "ca_clash_36", "cn_rmse_gt")
        m_mean = {k: sum(m[k] for m in m_frames) / len(m_frames) for k in keys_avg}

        # Within-10 Spearman rho (using shuffled order consistently)
        shuf_dqf1 = [m_frames[p]["dockq_f1"] for p in perm]
        shuf_nir = [-m_frames[p]["irmsd"] for p in perm]
        rho_f1 = _spearman_1d(sc, shuf_dqf1) or 0.0
        rho_ir = _spearman_1d(sc, shuf_nir) or 0.0
        per_c_rows.append((ck, m_mean, m_top1, rho_f1, rho_ir))

    def _agg(sub):
        nc = max(1, len(sub))
        keys_avg = ("dockq", "dockq_f1", "irmsd", "lrmsd", "fnat", "fnat_precision", "cb_precision", "cb_f1", "bb_clash_30", "ca_clash_36", "cn_rmse_gt")
        inp = {k: sum(x[1][k] for x in sub) / nc for k in keys_avg}
        out_m = {k: sum(x[2][k] for x in sub) / nc for k in keys_avg}
        gates = eval_anti_goodhart_gates({"complex_macro": {"input": inp, "out": out_m}})
        return {
            "n_complexes": len(sub),
            "input": inp,
            "out": out_m,
            "delta": {k: out_m[k] - inp[k] for k in keys_avg},
            "rho_dqf1": sum(x[3] for x in sub) / nc,
            "rho_neg_irmsd": sum(x[4] for x in sub) / nc,
            "gates": gates,
        }

    rej_04 = 0
    rej_08 = 0
    n_syn_tot = 0
    if synth_val is not None:
        for r in val_records:
            ck = r["complex_key"]
            if ck not in synth_val:
                continue
            negs = synth_val[ck]
            src_fi = int(negs[0]["src_frame_idx"])
            src_fnum = int(r["frames"][src_fi])
            src_iid = f"{ck}_f{src_fnum:03d}"
            n = int(r["num_residues"])
            c_pair = torch.stack([r["decoys"][src_fi].float(), negs[0]["coords"].float(), negs[1]["coords"].float()], dim=0).to(dev)
            ff_pair = torch.stack([val_force[src_iid], negs[0]["force_feat"], negs[1]["force_feat"]], dim=0).to(dev)
            aa_p = r["aatype"].long().unsqueeze(0).expand(3, n).to(dev)
            ct_p = r["chain_type"].long().unsqueeze(0).expand(3, n).to(dev)
            cdr_p = r["cdr_mask"].bool().unsqueeze(0).expand(3, n).to(dev)
            vd_p = torch.ones((3, n), dtype=torch.bool, device=dev)
            pb_p = torch.stack([
                r["peptide_bond_masks"][src_fi].bool(),
                r["peptide_bond_masks"][src_fi].bool(),
                r["peptide_bond_masks"][src_fi].bool(),
            ], dim=0).to(dev) if n > 1 else torch.zeros((3, 0), dtype=torch.bool, device=dev)
            hv_p = torch.stack([val_hv[src_iid][:, :128], negs[0]["mpnn_hv"], negs[1]["mpnn_hv"]], dim=0).to(dev) if val_hv is not None else None
            # Score (src vs neg0) and (src vs neg1) pairwise so group_shape works identically for QA-A/B/C
            sc04 = model(c_pair[:2], ff_pair[:2], aa_p[:2], ct_p[:2], cdr_p[:2], vd_p[:2], pb_p[:2], mpnn_hv=(hv_p[:2] if hv_p is not None else None), group_shape=(1, 2))["score"].tolist()
            sc08 = model(c_pair[[0, 2]], ff_pair[[0, 2]], aa_p[:2], ct_p[:2], cdr_p[:2], vd_p[:2], pb_p[:2], mpnn_hv=(hv_p[[0, 2]] if hv_p is not None else None), group_shape=(1, 2))["score"].tolist()
            if sc04[1] < sc04[0]:
                rej_04 += 1
            if sc08[1] < sc08[0]:
                rej_08 += 1
            n_syn_tot += 1

    all_sum = _agg(per_c_rows)
    nov_sum = _agg([x for x in per_c_rows if x[0] in nov_keys])
    return {
        "ties": ties,
        "all_68": all_sum,
        "novel_ag_18": nov_sum,
        "clash_reject_04": float(rej_04 / max(1, n_syn_tot)) if n_syn_tot > 0 else None,
        "clash_reject_08": float(rej_08 / max(1, n_syn_tot)) if n_syn_tot > 0 else None,
    }


def main() -> None:
    """CLI entry point for training EquiQARanker variants (QA-A, QA-B, QA-C)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True, choices=["QA-A", "QA-B", "QA-C", "QA-BC"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--total-updates", type=int, default=1200)
    ap.add_argument("--warmup-updates", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--micro-batch-cpx", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--k-real", type=int, default=20)
    ap.add_argument("--n-synth-neg", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--synth-train-cache", default="")
    ap.add_argument("--synth-val-cache", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    dev = torch.device("cuda:0")
    prep_dir = Path(args.prep_dir)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    use_mpnn_hv = args.arm_name in ("QA-B", "QA-BC")
    use_set_rank = args.arm_name in ("QA-C", "QA-BC")

    print(f"[{args.arm_name}] Loading caches...", flush=True)
    tr_records = torch.load(prep_dir / "cache_train.pt", map_location="cpu", weights_only=False)["records"]
    val_records = torch.load(prep_dir / "cache_val.pt", map_location="cpu", weights_only=False)["records"]
    tr_force = torch.load(prep_dir / "mpnn_force_cache/force_train.pt", map_location="cpu", weights_only=False)["records"]
    val_force = torch.load(prep_dir / "mpnn_force_cache/force_val.pt", map_location="cpu", weights_only=False)["records"]
    tr_metrics = torch.load(prep_dir / "mpnn_force_cache/train_frame_metrics.pt", map_location="cpu", weights_only=False)["records"]
    val_metrics = torch.load(prep_dir / "mpnn_force_cache/val_frame_metrics.pt", map_location="cpu", weights_only=False)["records"]

    tr_hv, val_hv = None, None
    if use_mpnn_hv:
        tr_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_train.pt", map_location="cpu", weights_only=False)["records"]
        val_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_val.pt", map_location="cpu", weights_only=False)["records"]

    st_path = Path(args.synth_train_cache) if args.synth_train_cache else (prep_dir / "mpnn_force_cache/synth_neg_train.pt")
    sv_path = Path(args.synth_val_cache) if args.synth_val_cache else (prep_dir / "mpnn_force_cache/synth_neg_val.pt")
    synth_tr = torch.load(st_path, map_location="cpu", weights_only=False)["records"] if st_path.exists() else None
    synth_val = torch.load(sv_path, map_location="cpu", weights_only=False)["records"] if sv_path.exists() else None
    print(f"[{args.arm_name}] Synth caches: train={len(synth_tr) if synth_tr else 0}, val={len(synth_val) if synth_val else 0}", flush=True)

    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    nov_keys = {x["complex_key"] for x in (leak.get("validation_per_complex") or leak.get("val_per_complex") or []) if not x.get("is_ag_dup_90", False)}
    assert len(nov_keys) == 18, f"Expected 18 val novel keys, got {len(nov_keys)}"

    mpnn, pmu = (None, None) if synth_tr is not None else _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)

    model_cfg = {
        "hidden_size": 96,
        "depth": 3,
        "num_heads": 4,
        "edge_dim": 32,
        "mlp_ratio": 2.0,
        "k_intra": 16,
        "k_inter": 20,
        "pocket_cutoff": 16.0,
        "pocket_max_nodes": 256,
        "iface_cutoff": 10.0,
        "attn_drop": 0.10,
        "drop": 0.20,
        "drop_path": 0.10,
        "use_mpnn_hv": use_mpnn_hv,
        "mpnn_hv_dim": 128,
        "mpnn_hv_bottleneck": 16,
        "mpnn_hv_drop": 0.35,
        "use_set_rank": use_set_rank,
    }
    model = EquiQARanker(**model_cfg).to(dev)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.arm_name}] Initialized EquiQARanker ({n_params/1e3:.1f}K params) on {torch.cuda.get_device_name(0)}", flush=True)
    run_se3_invariance_check(model, val_records, val_force, val_hv, val_metrics, dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)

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
            raw_b = _collate_complex_frames(recs, tr_force, tr_hv, tr_metrics, k_real=args.k_real, rng=rng)
            if synth_tr is not None:
                b = _append_cached_synth_negatives(raw_b, recs, synth_tr, dev, args.n_synth_neg, rng)
            else:
                b = _append_online_synth_negatives(raw_b, mpnn, pmu, dev, args.n_synth_neg, rng)

            out = model(
                b["coords"], b["force_feat"], b["aatype"], b["chain_type"],
                b["cdr_mask"], b["valid_mask"], b["pb_mask"],
                mpnn_hv=b["mpnn_hv"], group_shape=(b["G"], b["K"]),
            )
            loss, m_step = compute_rank_loss(out, b["y_target"], b["y_dqf1"], b["y_ir"], b["G"], b["K"])
            (loss / float(args.grad_accum)).backward()
            for k_m, v_m in m_step.items():
                acc_metrics[k_m] = acc_metrics.get(k_m, 0.0) + v_m / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for k_p, v_p in model.state_dict().items():
                if v_p.is_floating_point():
                    ema_state[k_p].mul_(0.99).add_(v_p.detach(), alpha=0.01)
                else:
                    ema_state[k_p].copy_(v_p)

        if upd % 50 == 0 or upd == 1:
            print(f"[{args.arm_name} u={upd:04d}] loss={acc_metrics['loss_total']:.4f} (list={acc_metrics['loss_list']:.3f} pair={acc_metrics['loss_pair']:.3f} cal={acc_metrics['loss_cal']:.3f}) elapsed={time.time()-t_start:.1f}s", flush=True)

        if upd % args.val_every == 0 or upd == args.total_updates:
            bak = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema_state, strict=True)
            v_res = evaluate_val(model, val_records, val_force, val_hv, val_metrics, nov_keys, dev, synth_val=synth_val)
            model.load_state_dict(bak, strict=True)

            a68 = v_res["all_68"]
            n18 = v_res["novel_ag_18"]
            oa = a68["out"]; da = a68["delta"]; ga = a68["gates"]
            on = n18["out"]; dn = n18["delta"]; gn = n18["gates"]
            assert v_res["ties"] == 0, f"Detected ties on Val: {v_res['ties']}"

            print(
                f"  [VAL u={upd:04d}] All68: Dq={oa['dockq']:.4f}({da['dockq']:+.4f}) DqF1={oa['dockq_f1']:.4f}({da['dockq_f1']:+.4f}) iR={oa['irmsd']:.3f}({da['irmsd']:+.3f}) LR={oa['lrmsd']:.3f}({da['lrmsd']:+.3f}) BB30={oa['bb_clash_30']:.2f} rhoF1={a68['rho_dqf1']:+.3f} g={ga['n_gates']}/4 | "
                f"Nov18: Dq={on['dockq']:.4f}({dn['dockq']:+.4f}) DqF1={on['dockq_f1']:.4f}({dn['dockq_f1']:+.4f}) iR={on['irmsd']:.3f}({dn['irmsd']:+.3f}) rhoF1={n18['rho_dqf1']:+.3f} g={gn['n_gates']}/4 | rej04={v_res['clash_reject_04'] if v_res['clash_reject_04'] is not None else -1:.2f} rej08={v_res['clash_reject_08'] if v_res['clash_reject_08'] is not None else -1:.2f}",
                flush=True,
            )
            row = {"update": upd, "train": acc_metrics, "val": v_res}
            val_history.append(row)

            # Selection key: anti-Goodhart gates on All68 & Nov18 + DockQ_F1 + Novel consistency
            sel_key = (
                int(ga["gate_pass"] and gn["gate_pass"]),
                int(ga["n_gates"]) + int(gn["n_gates"]),
                round(float(oa["dockq_f1"]) + 0.5 * float(on["dockq_f1"]), 6),
                -round(float(oa["irmsd"]), 6),
                -upd,
            )
            if best_key is None or sel_key > best_key:
                best_key = sel_key
                best_summary = row
                torch.save({
                    "arm_name": args.arm_name,
                    "update": upd,
                    "model_cfg": model_cfg,
                    "ema_state": ema_state,
                    "val_summary": v_res,
                }, ckpt_dir / "best.pt")

    atomic_json(run_dir / "val_history.json", {"arm_name": args.arm_name, "best": best_summary, "history": val_history})
    print(f"[{args.arm_name}] Done in {time.time()-t_start:.1f}s! Best u={best_summary['update']} Val68 Dq={best_summary['val']['all_68']['out']['dockq']:.4f} DqF1={best_summary['val']['all_68']['out']['dockq_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
