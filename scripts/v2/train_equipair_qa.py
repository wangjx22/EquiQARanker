#!/usr/bin/env python3
"""Multi-regime all-atom training script for EquiPair-QA (v2) with GPU on-the-fly Voronoi + EMA."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common_metrics import compute_dense_targets_batch
from dhn_jit.models.equipair_qa import EquiPairQARanker


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    vals = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i + 1
        while j < n and vals[j] == vals[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 1e-12 else 0.0


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    xc = x - x.mean()
    yc = y - y.mean()
    denom = math.sqrt(float((xc * xc).sum() * (yc * yc).sum()))
    return float((xc * yc).sum() / denom) if denom > 1e-12 else 0.0


def _gather_esm_full(rec: dict, esm_cache: Optional[Dict[str, torch.Tensor]]) -> Optional[torch.Tensor]:
    cached = rec.get("_esm_full")
    if cached is not None:
        return cached
    if esm_cache is None:
        return None
    parts: List[torch.Tensor] = []
    for _, seq, _ in rec["chain_seqs"]:
        t = esm_cache.get(seq)
        parts.append(t if t is not None else torch.zeros((len(seq), 1280), dtype=torch.float16))
    return torch.cat(parts, dim=0)  # [N, 1280]


def _collate_allatom(
    items: List[Tuple[dict, List[int], Optional[torch.Tensor]]],
    include_targets: bool = True,
    include_conf: bool = False,
) -> Dict[str, object]:
    """Collate `[B, N_max, 14, 3]` compact float16 coordinates + metadata from `*_allatom.pt` records."""
    flat_recs: List[dict] = []
    flat_k: List[int] = []
    flat_esm: List[Optional[torch.Tensor]] = []
    pool_slices: List[Tuple[int, int]] = []

    offset = 0
    for rec, d_idxs, esm_full in items:
        for k in d_idxs:
            flat_recs.append(rec)
            flat_k.append(k)
            flat_esm.append(esm_full)
        pool_slices.append((offset, offset + len(d_idxs)))
        offset += len(d_idxs)

    B = len(flat_recs)
    N_max = max(int(r["num_residues"]) for r in flat_recs)

    coords14 = torch.zeros((B, N_max, 14, 3), dtype=torch.float16)
    atom14_mask = torch.zeros((B, N_max, 14), dtype=torch.bool)
    aatype = torch.full((B, N_max), 21, dtype=torch.long)
    chain_type = torch.zeros((B, N_max), dtype=torch.long)
    subchain_type = torch.zeros((B, N_max), dtype=torch.long)
    cdr_mask = torch.zeros((B, N_max), dtype=torch.bool)
    cdr_code = torch.zeros((B, N_max), dtype=torch.long)
    valid_mask = torch.zeros((B, N_max), dtype=torch.bool)
    pb_mask = torch.zeros((B, max(1, N_max - 1)), dtype=torch.bool)

    gt_coords14 = torch.zeros((B, N_max, 14, 3), dtype=torch.float16) if include_targets else None
    gt_atom14_mask = torch.zeros((B, N_max, 14), dtype=torch.bool) if include_targets else None
    gt_res_mask = torch.zeros((B, N_max), dtype=torch.bool) if include_targets else None
    shared_single_pool = (len(items) == 1) and (flat_esm[0] is not None)
    if shared_single_pool:
        esm_feat = flat_esm[0].to(torch.float16).unsqueeze(0)  # [1, N_max, 1280]
    else:
        esm_feat = torch.zeros((B, N_max, 1280), dtype=torch.float16) if flat_esm[0] is not None else None

    for b, (r, k, ef) in enumerate(zip(flat_recs, flat_k, flat_esm)):
        N = int(r["num_residues"])
        coords14[b, :N] = r["decoy_coords14"][k].to(torch.float16)
        atom14_mask[b, :N] = r["decoy_atom14_mask"][k].bool()
        aatype[b, :N] = r["aatype"].long()
        chain_type[b, :N] = r["chain_type"].long()
        subchain_type[b, :N] = r["subchain_type"].long()
        cdr_mask[b, :N] = r["cdr_mask"].bool()
        cdr_code[b, :N] = r["cdr_code"].long()
        valid_mask[b, :N] = True
        if N > 1:
            pb_mask[b, :N - 1] = r["peptide_bond_mask"].bool()
        if include_targets:
            gt_coords14[b, :N] = r["gt_coords14"].to(torch.float16)  # type: ignore[index]
            gt_atom14_mask[b, :N] = r["gt_atom14_mask"].bool()     # type: ignore[index]
            gt_res_mask[b, :N] = r["gt_res_mask"].bool()           # type: ignore[index]
        if (not shared_single_pool) and (ef is not None):
            esm_feat[b, :N] = ef.to(torch.float16)                 # type: ignore[index]

    cofold_conf = None
    if include_conf:
        has_c = torch.zeros((B,), dtype=torch.bool)
        has_pl = torch.zeros((B,), dtype=torch.bool)
        has_pae = torch.zeros((B,), dtype=torch.bool)
        has_ip = torch.zeros((B,), dtype=torch.bool)
        pl = torch.zeros((B, N_max), dtype=torch.float16)
        any_pae = any(
            isinstance(r.get("conf"), (list, tuple))
            and k < len(r["conf"])
            and isinstance(r["conf"][k], dict)
            and (r["conf"][k].get("pae_u8") is not None)
            for r, k in zip(flat_recs, flat_k)
        )
        any_cp = any(
            isinstance(r.get("conf"), (list, tuple))
            and k < len(r["conf"])
            and isinstance(r["conf"][k], dict)
            and (r["conf"][k].get("cp_u8") is not None)
            for r, k in zip(flat_recs, flat_k)
        )
        pae_u8 = torch.zeros((B, N_max, N_max), dtype=torch.uint8) if any_pae else None
        cp_u8 = torch.zeros((B, N_max, N_max), dtype=torch.uint8) if any_cp else None
        iptm = torch.zeros((B,), dtype=torch.float32)
        ptm = torch.zeros((B,), dtype=torch.float32)
        for b, (r, k) in enumerate(zip(flat_recs, flat_k)):
            confs = r.get("conf")
            if isinstance(confs, (list, tuple)) and k < len(confs) and isinstance(confs[k], dict):
                c = confs[k]
                N = int(r["num_residues"])
                if c.get("plddt_f16") is not None:
                    pl[b, :N] = c["plddt_f16"].to(torch.float16)
                    has_pl[b] = True
                if pae_u8 is not None and c.get("pae_u8") is not None:
                    pae_u8[b, :N, :N] = c["pae_u8"].to(torch.uint8)
                    has_pae[b] = True
                if cp_u8 is not None and c.get("cp_u8") is not None:
                    cp_u8[b, :N, :N] = c["cp_u8"].to(torch.uint8)
                if ("abag_pair_iptm_mean" in c) or ("iptm" in c):
                    iptm[b] = float(c.get("abag_pair_iptm_mean", c.get("iptm", 0.0)))
                    ptm[b] = float(c.get("ptm", 0.0))
                    has_ip[b] = True
                has_c[b] = bool(has_pl[b] or has_pae[b] or has_ip[b])
        cofold_conf = {
            "plddt": pl,
            "pae_u8": pae_u8,
            "cp_u8": cp_u8,
            "iptm": iptm,
            "ptm": ptm,
            "has_conf": has_c,
            "has_plddt": has_pl,
            "has_pae": has_pae,
            "has_iptm": has_ip,
        }

    return {
        "coords14": coords14,
        "atom14_mask": atom14_mask,
        "aatype": aatype,
        "chain_type": chain_type,
        "subchain_type": subchain_type,
        "cdr_mask": cdr_mask,
        "cdr_code": cdr_code,
        "valid_mask": valid_mask,
        "peptide_bond_mask": pb_mask,
        "esm_feat": esm_feat,
        "gt_coords14": gt_coords14,
        "gt_atom14_mask": gt_atom14_mask,
        "gt_res_mask": gt_res_mask,
        "cofold_conf": cofold_conf,
        "pool_slices": pool_slices,
        "dockq": torch.tensor([float(r["dockq"][k]) for r, k in zip(flat_recs, flat_k)], dtype=torch.float32),
        "dockq_f1": torch.tensor([float(r["dockq_f1"][k]) for r, k in zip(flat_recs, flat_k)], dtype=torch.float32),
        "fnat": torch.tensor([float(r["fnat"][k]) if "fnat" in r else float(r["dockq_f1"][k]) for r, k in zip(flat_recs, flat_k)], dtype=torch.float32),
        "irmsd": torch.tensor([float(r["irmsd"][k]) for r, k in zip(flat_recs, flat_k)], dtype=torch.float32),
    }


def _to_device(batch: Dict[str, object], dev: torch.device) -> Dict[str, object]:
    out: Dict[str, object] = {"pool_slices": batch["pool_slices"]}
    for k in (
        "coords14", "atom14_mask", "aatype", "chain_type", "subchain_type",
        "cdr_mask", "cdr_code", "valid_mask", "peptide_bond_mask", "esm_feat",
        "gt_coords14", "gt_atom14_mask", "gt_res_mask", "dockq", "dockq_f1", "fnat", "irmsd",
    ):
        v = batch.get(k)
        out[k] = v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else None
    cc = batch.get("cofold_conf")
    out["cofold_conf"] = {ck: (cv.to(dev, non_blocking=True) if isinstance(cv, torch.Tensor) else cv) for ck, cv in cc.items()} if isinstance(cc, dict) else None
    return out


def _apply_random_se3_coords(coords14: torch.Tensor, mask14: torch.Tensor, jitter_std: float = 0.025) -> torch.Tensor:
    B = coords14.shape[0]
    dev = coords14.device
    R = EquiPairQARanker._sample_random_so3(B, dev, torch.float32)
    t = torch.randn((B, 3), device=dev, dtype=torch.float32) * 15.0
    c_rot = torch.einsum("bxy,bnay->bnax", R, coords14.float()) + t[:, None, None, :]
    if jitter_std > 0.0:
        c_rot = c_rot + jitter_std * torch.randn_like(c_rot)
    return c_rot * mask14.unsqueeze(-1).float()


def _compute_losses(
    out: Dict[str, torch.Tensor],
    b_dev: Dict[str, object],
    targets: Optional[Dict[str, torch.Tensor]],
    use_dist_heads: bool,
    loss_tau: float = 0.06,
    ranking_centric_loss: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    score = out["score"].float()
    sigma = out["sigma"].float().clamp_min(0.02)
    y = b_dev["dockq"].float()  # type: ignore[union-attr]
    y_f1 = b_dev["dockq_f1"].float()  # type: ignore[union-attr]
    y_fnat = b_dev["fnat"].float()  # type: ignore[union-attr]
    irmsd = b_dev["irmsd"].float()  # type: ignore[union-attr]
    pool_slices: List[Tuple[int, int]] = b_dev["pool_slices"]  # type: ignore[assignment]

    loss_listnet = score.new_zeros(())
    loss_pair = score.new_zeros(())
    loss_corr = score.new_zeros(())
    w_kl_sum = 0.0
    w_corr_sum = 0.0
    n_pair_pools = 0
    for s0, s1 in pool_slices:
        if s1 - s0 < 2:
            continue
        ys = y[s0:s1]
        ss = score[s0:s1]
        spread = float((ys.max() - ys.min()).item())
        if spread < 1e-3:
            continue
        w_p = min(1.5, max(0.05, spread / 0.15))
        p_t = torch.softmax(ys / loss_tau, dim=0)
        log_q = torch.log_softmax(ss / loss_tau, dim=0)
        loss_listnet = loss_listnet + w_p * F.kl_div(log_q, p_t, reduction="sum")
        w_kl_sum += w_p

        if ranking_centric_loss and (s1 - s0 >= 3) and (spread > 0.02):
            yc = ys - ys.mean()
            sc = ss - ss.mean()
            cos_sy = (sc * yc).sum() / (torch.sqrt(sc.square().sum() * yc.square().sum()) + 1e-5)
            loss_corr = loss_corr + w_p * (1.0 - cos_sy)
            w_corr_sum += w_p

        dy = ys.unsqueeze(1) - ys.unsqueeze(0)
        ds = ss.unsqueeze(1) - ss.unsqueeze(0)
        valid_p = dy > 0.02
        if valid_p.any():
            cross_23 = (ys.unsqueeze(1) >= 0.23) & (ys.unsqueeze(0) < 0.23)
            pw_pair = torch.where(cross_23, 2.0, 1.0)[valid_p]
            margin_err = F.relu(0.75 * dy[valid_p].clamp_max(0.45) - ds[valid_p])
            loss_pair = loss_pair + (pw_pair * margin_err).sum() / pw_pair.sum().clamp_min(1.0)
            n_pair_pools += 1

    if w_kl_sum > 0.0:
        loss_listnet = loss_listnet / w_kl_sum
    if w_corr_sum > 0.0:
        loss_corr = loss_corr / w_corr_sum
    if n_pair_pools > 0:
        loss_pair = loss_pair / n_pair_pools

    loss_huber = F.smooth_l1_loss(score, y, beta=0.05)
    loss_nll = (0.5 * ((score - y).square() / sigma.square() + 2.0 * torch.log(sigma))).mean()
    l_f1 = F.smooth_l1_loss(out["pred_dockq_f1"].float(), y_f1, beta=0.05)
    l_ir = F.smooth_l1_loss(out["pred_irmsd"].float(), torch.log1p(irmsd.clamp(0.0, 80.0)), beta=0.25)
    l_fnat = F.smooth_l1_loss(out["pred_fnat"].float(), y_fnat, beta=0.05)

    if use_dist_heads and ranking_centric_loss:
        total = (
            1.25 * loss_listnet
            + 1.00 * loss_pair
            + 0.45 * loss_corr
            + 0.12 * loss_huber
            + 0.06 * loss_nll
            + 0.10 * l_fnat
        )
    elif use_dist_heads:
        total = 1.25 * loss_listnet + 1.00 * loss_pair + 0.35 * loss_huber + 0.15 * loss_nll
    elif ranking_centric_loss:
        total = (
            1.25 * loss_listnet
            + 1.00 * loss_pair
            + 0.55 * loss_corr
            + 0.06 * loss_huber
            + 0.04 * loss_nll
            + 0.12 * l_f1
            + 0.10 * l_fnat
            + 0.08 * l_ir
        )
    else:
        total = (
            1.25 * loss_listnet
            + 1.00 * loss_pair
            + 0.30 * loss_huber
            + 0.12 * loss_nll
            + 0.15 * l_f1
            + 0.10 * l_ir
            + 0.10 * l_fnat
        )
    stats = {
        "listnet": float(loss_listnet.item()),
        "pair": float(loss_pair.item()),
        "corr": float(loss_corr.item()),
        "huber": float(loss_huber.item()),
        "nll": float(loss_nll.item()),
        "f1": float(l_f1.item()),
        "fnat": float(l_fnat.item()),
    }

    if use_dist_heads and targets is not None:
        val_pkt = out["val_pkt"].bool()
        ct_p = out["ct_pkt"].long()
        cross_ab_ag = (ct_p.unsqueeze(2) == 0) & (ct_p.unsqueeze(1) == 1) & val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)
        cross_pair = (ct_p.unsqueeze(2) != ct_p.unsqueeze(1)) & val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)
        intra_pair = (ct_p.unsqueeze(2) == ct_p.unsqueeze(1)) & val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)

        gt_de = targets["gt_dist_err_bin"]
        de_logits = out["dist_err_logits"].float()
        gt_de_cross = torch.where(cross_pair, gt_de, torch.full_like(gt_de, -1))
        gt_de_intra = torch.where(intra_pair, gt_de, torch.full_like(gt_de, -1))
        l_de_c = F.cross_entropy(de_logits.reshape(-1, 16), gt_de_cross.reshape(-1), ignore_index=-1) if (gt_de_cross >= 0).any() else score.new_zeros(())
        l_de_i = F.cross_entropy(de_logits.reshape(-1, 16), gt_de_intra.reshape(-1), ignore_index=-1) if (gt_de_intra >= 0).any() else score.new_zeros(())
        l_de = 0.80 * l_de_c + 0.20 * l_de_i

        gt_nc = targets["gt_nat_contact"]
        nc_logits = out["nat_contact_logits"].float()
        if cross_ab_ag.any():
            m_nc = cross_ab_ag.unsqueeze(-1).expand_as(gt_nc)
            l_bce = F.binary_cross_entropy_with_logits(nc_logits[m_nc], gt_nc[m_nc])
            p_nc = torch.sigmoid(nc_logits) * cross_ab_ag.unsqueeze(-1).float()
            g_nc = gt_nc * cross_ab_ag.unsqueeze(-1).float()
            dice = (2.0 * (p_nc * g_nc).sum(dim=(1, 2)) + 0.5) / (p_nc.sum(dim=(1, 2)) + g_nc.sum(dim=(1, 2)) + 0.5)
            l_nc = l_bce + (1.0 - dice).mean()
        else:
            l_nc = score.new_zeros(())

        gt_il = targets["gt_ilddt_bin"]
        il_logits = out["ilddt_logits"].float()
        if (gt_il >= 0).any():
            l_il = F.cross_entropy(il_logits.reshape(-1, 16), gt_il.reshape(-1), ignore_index=-1)
        else:
            l_il = score.new_zeros(())

        l_f1 = F.smooth_l1_loss(out["pred_dockq_f1"].float(), y_f1, beta=0.05)
        l_ir = F.smooth_l1_loss(out["pred_irmsd"].float(), torch.log1p(irmsd.clamp(0.0, 80.0)), beta=0.25)

        total = total + 0.35 * l_de + 0.35 * l_nc + 0.30 * l_il + 0.15 * l_f1 + 0.10 * l_ir
        stats.update({"de": float(l_de.item()), "nc": float(l_nc.item()), "il": float(l_il.item())})

    stats["total"] = float(total.item())
    return total, stats


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    recs: List[dict],
    esm_cache: Optional[Dict[str, torch.Tensor]],
    dev: torch.device,
    use_cofold_conf: bool,
) -> Dict[str, object]:
    model.eval()
    per_cpx: List[dict] = []
    chunk_k = 30
    for rec in recs:
        K = int(rec["dockq"].shape[0])
        esm_full = _gather_esm_full(rec, esm_cache)
        sc_chunks: List[np.ndarray] = []
        for s0 in range(0, K, chunk_k):
            d_idxs = list(range(s0, min(K, s0 + chunk_k)))
            batch = _collate_allatom([(rec, d_idxs, esm_full)], include_targets=False, include_conf=use_cofold_conf)
            b_dev = _to_device(batch, dev)
            out = model(
                coords14=b_dev["coords14"].float(),     # type: ignore[union-attr]
                atom14_mask=b_dev["atom14_mask"],       # type: ignore[arg-type]
                aatype=b_dev["aatype"],                 # type: ignore[arg-type]
                chain_type=b_dev["chain_type"],         # type: ignore[arg-type]
                cdr_mask=b_dev["cdr_mask"],             # type: ignore[arg-type]
                valid_mask=b_dev["valid_mask"],         # type: ignore[arg-type]
                peptide_bond_mask=b_dev["peptide_bond_mask"],  # type: ignore[arg-type]
                subchain_type=b_dev["subchain_type"],   # type: ignore[arg-type]
                cdr_code=b_dev["cdr_code"],             # type: ignore[arg-type]
                esm_feat=b_dev["esm_feat"],             # type: ignore[arg-type]
                cofold_conf=b_dev["cofold_conf"],       # type: ignore[arg-type]
                pool_slices=b_dev["pool_slices"],       # type: ignore[arg-type]
            )
            sc_chunks.append(out["score"].float().cpu().numpy())
        sc = np.concatenate(sc_chunks, axis=0)
        dq = rec["dockq"].numpy()
        ir = rec["irmsd"].numpy()
        bb = rec["n_bb_clash_30"].numpy()

        top1 = int(np.argmax(sc))
        ora = int(np.argmax(dq))
        per_cpx.append({
            "pdb_id": rec["pdb_id"],
            "ab_modality": rec.get("ab_modality", "VH_VL"),
            "is_novel_ag": bool(rec.get("is_novel_ag", False)),
            "top1_dockq": float(dq[top1]),
            "oracle_dockq": float(dq[ora]),
            "mean_dockq": float(dq.mean()),
            "top1_irmsd": float(ir[top1]),
            "top1_bb30": float(bb[top1]),
            "regret": float(dq[ora] - dq[top1]),
            "hit23": float(dq[top1] >= 0.23),
            "hit49": float(dq[top1] >= 0.49),
            "hit80": float(dq[top1] >= 0.80),
            "spearman": _spearman(sc, dq),
            "corr_sc_bb30": _pearson(sc, bb),
            "is_mixed23": bool(dq.min() < 0.23 <= dq.max()),
            "spread": float(dq.max() - dq.min()),
        })

    def _agg(sub: List[dict]) -> Dict[str, float]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "top1_dockq": float(np.mean([x["top1_dockq"] for x in sub])),
            "oracle_dockq": float(np.mean([x["oracle_dockq"] for x in sub])),
            "mean_dockq": float(np.mean([x["mean_dockq"] for x in sub])),
            "top1_irmsd": float(np.mean([x["top1_irmsd"] for x in sub])),
            "top1_bb30": float(np.mean([x["top1_bb30"] for x in sub])),
            "regret": float(np.mean([x["regret"] for x in sub])),
            "hit23": float(np.mean([x["hit23"] for x in sub])),
            "hit49": float(np.mean([x["hit49"] for x in sub])),
            "hit80": float(np.mean([x["hit80"] for x in sub])),
            "spearman": float(np.mean([x["spearman"] for x in sub])),
            "corr_sc_bb30": float(np.mean([x["corr_sc_bb30"] for x in sub])),
        }

    return {
        "All": _agg(per_cpx),
        "VHH": _agg([x for x in per_cpx if x["ab_modality"] == "VHH"]),
        "VH_VL": _agg([x for x in per_cpx if x["ab_modality"] != "VHH"]),
        "NovelAg": _agg([x for x in per_cpx if x["is_novel_ag"]]),
        "Mixed23": _agg([x for x in per_cpx if x["is_mixed23"]]),
        "Spread15": _agg([x for x in per_cpx if x["spread"] >= 0.15]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_splits", type=str, required=True, help="Comma-separated name:path:weight for *_allatom.pt")
    ap.add_argument("--esm_cache", type=str, default="")
    ap.add_argument("--val_af3", type=str, required=True)
    ap.add_argument("--val_edm", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps_per_epoch", type=int, default=550)
    ap.add_argument("--pools_per_batch", type=int, default=2)
    ap.add_argument("--decoys_per_pool", type=int, default=6)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.02)
    ap.add_argument("--d_single", type=int, default=256)
    ap.add_argument("--d_pair", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--num_heads", type=int, default=8)
    ap.add_argument("--d_tri", type=int, default=48)
    ap.add_argument("--ipa_points", type=int, default=4)
    ap.add_argument("--d_vec", type=int, default=32)
    ap.add_argument("--d_quad", type=int, default=16)
    ap.add_argument("--max_ab", type=int, default=96)
    ap.add_argument("--max_ag", type=int, default=128)
    ap.add_argument("--ag_aa_drop", type=float, default=0.40)
    ap.add_argument("--ag_esm_drop", type=float, default=0.30)
    ap.add_argument("--ab_aa_drop", type=float, default=0.10)
    ap.add_argument("--ab_esm_drop", type=float, default=0.15)
    ap.add_argument("--drop", type=float, default=0.15)
    ap.add_argument("--drop_path", type=float, default=0.10)
    ap.add_argument("--use_cofold_conf", action="store_true")
    ap.add_argument("--conf_modality_drop", type=float, default=0.50)
    ap.add_argument("--no_all_atom_voronoi", action="store_true")
    ap.add_argument("--no_dist_heads", action="store_true")
    ap.add_argument("--no_pairformer_tri", action="store_true")
    ap.add_argument("--use_atomic_iface", action="store_true")
    ap.add_argument("--use_split_conf_masks", action="store_true")
    ap.add_argument("--strip_monomer_shortcuts", action="store_true")
    ap.add_argument("--no_rel_score_head", action="store_true")
    ap.add_argument("--keep_separate_edm", action="store_true")
    ap.add_argument("--use_thermo_prior", action="store_true")
    ap.add_argument("--thermo_v23", action="store_true")
    ap.add_argument("--min_best_epoch", type=int, default=1)
    ap.add_argument("--esm_bottleneck_dim", type=int, default=0)
    ap.add_argument("--interface_only_pool", action="store_true")
    ap.add_argument("--ranking_centric_loss", action="store_true")
    ap.add_argument("--d_atom", type=int, default=128)
    ap.add_argument("--n_atom_layers", type=int, default=4)
    ap.add_argument("--loss_tau", type=float, default=0.07)
    ap.add_argument("--ema_decay", type=float, default=0.99)
    ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    _set_seed(args.seed)
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    esm_cache = torch.load(args.esm_cache, weights_only=False) if (args.esm_cache and Path(args.esm_cache).exists()) else None
    print(f"Device={dev}, ESM cache={'loaded '+str(len(esm_cache)) if esm_cache else 'NONE'}", flush=True)

    val_af3_recs = torch.load(args.val_af3, weights_only=False)
    val_edm_recs = torch.load(args.val_edm, weights_only=False)
    if esm_cache is not None:
        for r in val_af3_recs:
            r["_esm_full"] = _gather_esm_full(r, esm_cache)
        for r in val_edm_recs:
            r["_esm_full"] = _gather_esm_full(r, esm_cache)

    regimes: List[Tuple[str, List[dict], float]] = []
    for spec in args.train_splits.split(","):
        spec = spec.strip()
        if not spec:
            continue
        name, path, w_s = spec.split(":")
        recs = torch.load(path, weights_only=False)
        if esm_cache is not None:
            for r in recs:
                r["_esm_full"] = _gather_esm_full(r, esm_cache)
        regimes.append((name, recs, float(w_s)))
        print(f"Loaded regime {name}: {len(recs)} complexes (weight={w_s})", flush=True)

    # Merge matching EDM + Surface-Docked decoys into shared Mixed23 contrast pools
    reg_by_name = {nm: (rs, wr) for nm, rs, wr in regimes}
    if "edm" in reg_by_name and "surf" in reg_by_name:
        edm_recs, w_edm = reg_by_name["edm"]
        surf_recs, w_surf = reg_by_name["surf"]
        surf_by_key = {r["complex_key"]: r for r in surf_recs}
        merged_recs: List[dict] = []
        used_surf = set()
        n_merged_pairs = 0
        for er in edm_recs:
            ck = er["complex_key"]
            sr = surf_by_key.get(ck)
            if sr is not None:
                used_surf.add(ck)
                n_merged_pairs += 1
                mr = dict(er)
                for tf_k in ("decoy_coords14", "decoy_atom14_mask", "dockq", "dockq_f1", "irmsd", "lrmsd", "fnat", "n_bb_clash_30"):
                    if tf_k in er and tf_k in sr:
                        mr[tf_k] = torch.cat([er[tf_k], sr[tf_k]], dim=0)
                if "conf" in er and er["conf"] is not None:
                    mr["conf"] = list(er["conf"]) + [None] * int(sr["dockq"].shape[0])
                mr["_n_edm"] = int(er["dockq"].shape[0])
                if "src_decoy_idx" in sr:
                    mr["_surf_src"] = sr["src_decoy_idx"].numpy()
                merged_recs.append(mr)
            else:
                merged_recs.append(er)
        for sr in surf_recs:
            if sr["complex_key"] not in used_surf:
                merged_recs.append(sr)
        n_mixed_merged = sum(1 for r in merged_recs if float(r["dockq"].min()) < 0.23 <= float(r["dockq"].max()))
        if args.keep_separate_edm:
            print(f"Created separate EDM ({len(edm_recs)}, w={w_edm}) + paired EDM+Surf ({len(merged_recs)}, {n_mixed_merged} Mixed23, w={w_surf})", flush=True)
            regimes = [("edm", edm_recs, w_edm), ("edm_surf", merged_recs, w_surf)] + [it for it in regimes if it[0] not in ("edm", "surf")]
        else:
            print(f"Merged EDM+Surf into {len(merged_recs)} pools ({n_merged_pairs} paired, {n_mixed_merged} Mixed23)", flush=True)
            regimes = [("edm_surf", merged_recs, w_edm + w_surf)] + [it for it in regimes if it[0] not in ("edm", "surf")]

    all_train_recs: List[dict] = []
    all_train_weights: List[float] = []
    for r_name, recs, w_r in regimes:
        raw_iw = []
        for r in recs:
            dq = r["dockq"]
            sp = float(dq.max() - dq.min())
            is_mix = float(dq.min()) < 0.23 <= float(dq.max())
            if r_name == "af3":
                if args.ranking_centric_loss:
                    raw_iw.append(0.25 + 2.0 * min(0.50, sp) + (0.75 if is_mix else 0.0))
                else:
                    raw_iw.append(0.10 + 4.0 * min(0.50, sp) + (1.5 if is_mix else 0.0))
            else:
                raw_iw.append(0.35 + 2.5 * min(0.50, sp) + (1.0 if is_mix else 0.0))
        iw_sum = max(1e-8, float(sum(raw_iw)))
        for r, iw in zip(recs, raw_iw):
            all_train_recs.append(r)
            all_train_weights.append(w_r * (iw / iw_sum))
    prob = np.array(all_train_weights, dtype=np.float64)
    prob /= prob.sum()

    model_cfg = {
        "d_single": args.d_single,
        "d_pair": args.d_pair,
        "depth": args.depth,
        "num_heads": args.num_heads,
        "d_tri": args.d_tri,
        "ipa_points": args.ipa_points,
        "d_vec": args.d_vec,
        "d_quad": args.d_quad,
        "max_ab": args.max_ab,
        "max_ag": args.max_ag,
        "ab_aa_drop": args.ab_aa_drop,
        "ag_aa_drop": args.ag_aa_drop,
        "ab_esm_drop": args.ab_esm_drop,
        "ag_esm_drop": args.ag_esm_drop,
        "use_cofold_conf": args.use_cofold_conf,
        "conf_modality_drop": args.conf_modality_drop,
        "use_all_atom_voronoi": not args.no_all_atom_voronoi,
        "use_dist_heads": not args.no_dist_heads,
        "use_pairformer_tri": not args.no_pairformer_tri,
        "use_atomic_iface": args.use_atomic_iface,
        "use_split_conf_masks": args.use_split_conf_masks,
        "strip_monomer_shortcuts": args.strip_monomer_shortcuts,
        "use_rel_score_head": not args.no_rel_score_head,
        "use_thermo_prior": args.use_thermo_prior,
        "thermo_v23": args.thermo_v23,
        "esm_bottleneck_dim": args.esm_bottleneck_dim,
        "interface_only_pool": args.interface_only_pool,
        "d_atom": args.d_atom,
        "n_atom_layers": args.n_atom_layers,
        "drop": args.drop,
        "drop_path": args.drop_path,
    }
    model = EquiPairQARanker(**model_cfg).to(dev)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized EquiPairQARanker params={n_params:,} cfg={model_cfg}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    total_opt_steps = max(1, (args.epochs * args.steps_per_epoch) // max(1, args.grad_accum))
    warmup_steps = max(10, int(0.05 * total_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    use_bf16 = (dev.type == "cuda") and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp_enabled = (dev.type == "cuda" and not use_bf16)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=amp_enabled)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=amp_enabled)
    )

    rng = np.random.default_rng(args.seed + 99)
    best_sel_score = -1e9
    history: List[dict] = []
    start_epoch = 1
    opt_step_count = 0

    last_ckpt_p = out_dir / "checkpoints" / "last.pt"
    hist_p = out_dir / "train_history.json"
    if args.resume and last_ckpt_p.exists():
        last = torch.load(last_ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(last["raw_model_state"], strict=True)
        ema_model.load_state_dict(last["model_state"], strict=True)
        if "opt_state" in last:
            opt.load_state_dict(last["opt_state"])
        if "sched_state" in last:
            sched.load_state_dict(last["sched_state"])
        best_sel_score = float(last.get("best_sel_score", last.get("sel_score", -1e9)))
        start_epoch = int(last["epoch"]) + 1
        opt_step_count = int(last.get("opt_step_count", (start_epoch - 1) * max(1, args.steps_per_epoch // max(1, args.grad_accum))))
        if hist_p.exists():
            history = json.loads(hist_p.read_text())
        print(f"Resumed from epoch {start_epoch - 1} (best_sel={best_sel_score:.4f}, opt_steps={opt_step_count})", flush=True)
        if start_epoch > args.epochs:
            print(f"Already completed {args.epochs} epochs. Exiting cleanly.", flush=True)
            return

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        ep_losses: Dict[str, List[float]] = {}

        for step in range(1, args.steps_per_epoch + 1):
            c_idxs = rng.choice(len(all_train_recs), size=args.pools_per_batch, replace=True, p=prob)
            items = []
            for ci in c_idxs:
                rec = all_train_recs[int(ci)]
                K_tot = int(rec["dockq"].shape[0])
                if K_tot <= args.decoys_per_pool:
                    d_idxs = list(range(K_tot))
                else:
                    order = np.argsort(rec["dockq"].numpy())
                    picks = {
                        int(order[0]),
                        int(order[-1]),
                        int(order[int(rng.integers(1, max(2, K_tot // 2)))]),
                        int(order[int(rng.integers(max(1, K_tot // 2), max(2, K_tot - 1)))]),
                    }
                    while len(picks) < args.decoys_per_pool:
                        p_pick = int(rng.integers(0, K_tot))
                        picks.add(p_pick)
                        if "_surf_src" in rec and "_n_edm" in rec and p_pick >= int(rec["_n_edm"]) and len(picks) < args.decoys_per_pool:
                            s_rel = p_pick - int(rec["_n_edm"])
                            if s_rel < len(rec["_surf_src"]):
                                src_k = int(rec["_surf_src"][s_rel])
                                if 0 <= src_k < int(rec["_n_edm"]):
                                    picks.add(src_k)
                    d_idxs = sorted(picks)
                esm_full = _gather_esm_full(rec, esm_cache)
                items.append((rec, d_idxs, esm_full))

            batch = _collate_allatom(items, include_targets=True, include_conf=args.use_cofold_conf)
            b_dev = _to_device(batch, dev)
            c14_aug = _apply_random_se3_coords(b_dev["coords14"], b_dev["atom14_mask"])  # type: ignore[arg-type]

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                out = model(
                    coords14=c14_aug,
                    atom14_mask=b_dev["atom14_mask"],       # type: ignore[arg-type]
                    aatype=b_dev["aatype"],                 # type: ignore[arg-type]
                    chain_type=b_dev["chain_type"],         # type: ignore[arg-type]
                    cdr_mask=b_dev["cdr_mask"],             # type: ignore[arg-type]
                    valid_mask=b_dev["valid_mask"],         # type: ignore[arg-type]
                    peptide_bond_mask=b_dev["peptide_bond_mask"],  # type: ignore[arg-type]
                    subchain_type=b_dev["subchain_type"],   # type: ignore[arg-type]
                    cdr_code=b_dev["cdr_code"],             # type: ignore[arg-type]
                    esm_feat=b_dev["esm_feat"],             # type: ignore[arg-type]
                    cofold_conf=b_dev["cofold_conf"],       # type: ignore[arg-type]
                    pool_slices=b_dev["pool_slices"],       # type: ignore[arg-type]
                )
                targets = None
                if not args.no_dist_heads:
                    targets = compute_dense_targets_batch(
                        decoy_c14=c14_aug,
                        decoy_m14=b_dev["atom14_mask"],     # type: ignore[arg-type]
                        gt_c14=b_dev["gt_coords14"],        # type: ignore[arg-type]
                        gt_m14=b_dev["gt_atom14_mask"],     # type: ignore[arg-type]
                        gt_res_mask=b_dev["gt_res_mask"],   # type: ignore[arg-type]
                        idx_pkt=out["idx_pkt"],
                        val_pkt=out["val_pkt"],
                        ct_pkt=out["ct_pkt"],
                    )
                loss, st = _compute_losses(
                    out, b_dev, targets,
                    use_dist_heads=not args.no_dist_heads,
                    loss_tau=args.loss_tau,
                    ranking_centric_loss=args.ranking_centric_loss,
                )
                loss_scaled = loss / args.grad_accum

            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            for k, v in st.items():
                ep_losses.setdefault(k, []).append(v)

            if (step % args.grad_accum == 0) or (step == args.steps_per_epoch):
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step_count += 1

                with torch.no_grad():
                    d = min(args.ema_decay, (1.0 + opt_step_count) / (10.0 + opt_step_count))
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.data.mul_(d).add_(pm.data, alpha=1.0 - d)

        loss_mean = {k: float(np.mean(v)) for k, v in ep_losses.items()}
        dt = time.time() - t0
        row: Dict[str, object] = {"epoch": epoch, "time_s": round(dt, 1), "lr": float(opt.param_groups[0]["lr"]), "loss": loss_mean}

        if (epoch % args.eval_every == 0) or (epoch == args.epochs):
            v_af3 = evaluate_split(ema_model, val_af3_recs, esm_cache, dev, args.use_cofold_conf)
            v_edm = evaluate_split(ema_model, val_edm_recs, esm_cache, dev, args.use_cofold_conf)
            if args.thermo_v23:
                sel_score = (
                    0.60 * v_af3["All"]["top1_dockq"]
                    + 0.10 * v_af3["All"]["spearman"]
                    + 0.27 * v_edm["All"]["top1_dockq"]
                    + 0.03 * v_edm["All"]["spearman"]
                )
            else:
                sel_score = (
                    0.78 * v_af3["All"]["top1_dockq"]
                    + 0.06 * v_af3["All"]["spearman"]
                    + 0.16 * v_edm["All"]["top1_dockq"]
                )
            row["val_af3"] = v_af3
            row["val_edm"] = v_edm
            row["sel_score"] = float(sel_score)

            print(
                f"Ep {epoch:02d}/{args.epochs} ({dt:.1f}s) L={loss_mean['total']:.4f} | "
                f"AF3_Val Top1={v_af3['All']['top1_dockq']:.4f} (VHH={v_af3['VHH'].get('top1_dockq',0):.4f}, "
                f"Nov={v_af3['NovelAg'].get('top1_dockq',0):.4f}, Mix23={v_af3['Mixed23'].get('top1_dockq',0):.4f}, "
                f"rho={v_af3['All']['spearman']:.4f}, cBB={v_af3['All']['corr_sc_bb30']:.4f}) | "
                f"Val68 Top1={v_edm['All']['top1_dockq']:.4f} (sel={sel_score:.4f})",
                flush=True,
            )

            ckpt = {
                "epoch": epoch,
                "opt_step_count": int(opt_step_count),
                "model_cfg": model_cfg,
                "model_state": ema_model.state_dict(),
                "raw_model_state": model.state_dict(),
                "opt_state": opt.state_dict(),
                "sched_state": sched.state_dict(),
                "best_sel_score": float(best_sel_score),
                "val_af3": v_af3,
                "val_edm": v_edm,
                "sel_score": float(sel_score),
            }
            if epoch >= min(args.min_best_epoch, args.epochs) and sel_score > best_sel_score:
                best_sel_score = float(sel_score)
                ckpt["best_sel_score"] = float(best_sel_score)
                torch.save(ckpt, out_dir / "checkpoints" / "best.pt")
            torch.save(ckpt, out_dir / "checkpoints" / "last.pt")
        else:
            print(f"Ep {epoch:02d}/{args.epochs} ({dt:.1f}s) L={loss_mean['total']:.4f}", flush=True)
            torch.save({
                "epoch": epoch,
                "opt_step_count": int(opt_step_count),
                "model_cfg": model_cfg,
                "model_state": ema_model.state_dict(),
                "raw_model_state": model.state_dict(),
                "opt_state": opt.state_dict(),
                "sched_state": sched.state_dict(),
                "best_sel_score": float(best_sel_score),
            }, out_dir / "checkpoints" / "last.pt")

        history.append(row)
        with open(out_dir / "train_history.json", "w") as f:
            json.dump(history, f, indent=2)

    print(f"Training complete. Best sel_score={best_sel_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
