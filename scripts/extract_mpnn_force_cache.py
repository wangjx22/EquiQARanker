#!/usr/bin/env python3
"""Extract shared, strictly GT-free differentiable 46D ProteinMPNN & CrysA physics force cache + train/val metrics.

46D per-residue tensor layout (`ff32`):
  - [0:6]   4-order MPNN equilibrium scalars (`lp_cpx, lp_mono, dlb, ent_cpx, ent_mono, dent`)
  - [6:18]  `f_cpx_loc`: local-frame backbone forces of complex log-likelihood
  - [18:30] `f_dlb_loc`: local-frame binding-only differential forces (`dlb = lp_cpx - lp_mono`)
  - [30:42] `f_clash_loc`: analytical CrysA steric repulsion gradient (`with torch.enable_grad():`)
  - [42:46] `clash_stats`: per-residue (`clash5_res, bb30_res, ca36_res, cb36_res`)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import (  # noqa: E402
    apply_se3,
    backbone_frames,
    build_gt_interface_mask,
    build_virtual_cb,
)
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_locked_test import _parse_test_complex  # noqa: E402
from eval_metrics_v2 import K_IFACE, compute_single_metrics  # noqa: E402
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402


def _mpnn_forward_orders(
    model: Any,
    pmu: Any,
    coords: torch.Tensor,      # [B, L, 4, 3]
    aatype: torch.Tensor,      # [B, L]
    chain_enc: torch.Tensor,   # [B, L]
    res_idx: torch.Tensor,     # [B, L]
    valid_mask: torch.Tensor,  # [B, L]
    grad_orders: Sequence[torch.Tensor],
    nograd_orders: Sequence[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute differentiable logp (averaged over `grad_orders`) and 4-order entropy/logp (detached).

    Returns:
      lp_grad: [B, L] differentiable w.r.t. coords (mean over `grad_orders`, 0 on non-std/invalid AA)
      lp_4_ent: [B, L, 2] detached (4-order mean logp_nat, 4-order mean Shannon entropy)
    """
    B, L = aatype.shape
    dev = coords.device
    S = aatype.long().clamp(0, 20)
    mask = valid_mask.float()

    E, E_idx = model.features(coords, mask, res_idx, chain_enc)
    h_V_enc = torch.zeros((B, L, E.shape[-1]), device=dev, dtype=E.dtype)
    h_E = model.W_e(E)
    m_att = pmu.gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1) * mask.unsqueeze(-1)
    for layer in model.encoder_layers:
        h_V_enc, h_E = layer(h_V_enc, h_E, E_idx, mask, m_att)

    h_S = model.W_s(S)
    h_ES = pmu.cat_neighbors_nodes(h_S, h_E, E_idx)
    h_EX_enc = pmu.cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
    h_EXV_enc = pmu.cat_neighbors_nodes(h_V_enc, h_EX_enc, E_idx)
    mask_1D = mask.view(B, L, 1, 1)
    tri_mask = 1.0 - torch.triu(torch.ones((L, L), device=dev, dtype=torch.float32))

    def _run_dec(order_1d: torch.Tensor, h_es: torch.Tensor, h_exv: torch.Tensor, h_v: torch.Tensor) -> torch.Tensor:
        order = order_1d.unsqueeze(0).expand(B, L)
        perm = F.one_hot(order, num_classes=L).float()
        omb = torch.einsum("ij,biq,bjp->bqp", tri_mask, perm, perm)
        ma = torch.gather(omb, 2, E_idx).unsqueeze(-1)
        mbw = mask_1D * ma
        h_exv_fw = (mask_1D * (1.0 - ma)) * h_exv
        h = h_v
        for layer in model.decoder_layers:
            h_esv = mbw * pmu.cat_neighbors_nodes(h, h_es, E_idx) + h_exv_fw
            h = layer(h, h_esv, mask)
        return F.log_softmax(model.W_out(h), dim=-1)

    all_lp = []
    for o in grad_orders:
        all_lp.append(_run_dec(o, h_ES, h_EXV_enc, h_V_enc))

    lp_grad_dist = sum(all_lp) / float(len(grad_orders))
    s_idx = S.clamp(0, 19).unsqueeze(-1)
    std_valid = (S < 20) & valid_mask
    lp_grad = torch.where(std_valid, lp_grad_dist.gather(-1, s_idx).squeeze(-1), torch.zeros_like(mask))

    with torch.no_grad():
        h_ES_ng = h_ES.detach()
        h_EXV_ng = h_EXV_enc.detach()
        h_V_ng = h_V_enc.detach()
        lp_list_det = [x.detach() for x in all_lp]
        for o in nograd_orders:
            lp_list_det.append(_run_dec(o, h_ES_ng, h_EXV_ng, h_V_ng))
        lp_4 = sum(lp_list_det) / float(len(lp_list_det))
        lp_4_nat = torch.where(std_valid, lp_4.gather(-1, s_idx).squeeze(-1), torch.zeros_like(mask))
        # Shannon entropy over 20 standard amino acids (indices 0..19)
        ent_list = [-(x[..., :20].exp() * x[..., :20]).sum(dim=-1) for x in lp_list_det]
        ent_4 = torch.where(valid_mask, sum(ent_list) / float(len(ent_list)), torch.zeros_like(mask))

    return lp_grad, torch.stack([lp_4_nat, ent_4], dim=-1)


def _compute_per_res_clash_stats_and_force(
    coords: torch.Tensor,     # [B, L, 4, 3]
    chain_type: torch.Tensor, # [B, L]
    valid_mask: torch.Tensor, # [B, L]
    aatype: torch.Tensor,     # [B, L]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly GT-free CrysA clash loss per residue, counts, and world clash force `-∇_x E_clash`.

    Returns:
      stats: [B, L, 4] = (clash5_res, bb30_res, ca36_res, cb36_res)
      f_clash_world: [B, L, 4, 3]
    """
    with torch.enable_grad():
        return _compute_per_res_clash_stats_and_force_impl(coords, chain_type, valid_mask, aatype)


def _compute_per_res_clash_stats_and_force_impl(
    coords: torch.Tensor,     # [B, L, 4, 3]
    chain_type: torch.Tensor, # [B, L]
    valid_mask: torch.Tensor, # [B, L]
    aatype: torch.Tensor,     # [B, L]
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, L = coords.shape[:2]
    dev = coords.device
    x_req = coords.detach().requires_grad_(True)
    atoms5 = torch.cat([x_req, build_virtual_cb(x_req).unsqueeze(-2)], dim=-2)  # [B, L, 5, 3]
    has_cb = valid_mask & (aatype != 5) & (aatype < 20)

    T5 = coords.new_full((5, 5), 2.95)
    T5[0, 3] = 2.55
    T5[3, 0] = 2.55
    T5[1, 1] = 3.55
    T5[4, :4] = 3.00
    T5[:4, 4] = 3.00
    T5[4, 4] = 3.20

    no_mask = torch.zeros((4, 4), dtype=torch.bool, device=dev)
    no_mask[0, 3] = True
    no_mask[3, 0] = True
    bb_thresh_eval = torch.where(no_mask, coords.new_tensor(2.65), coords.new_tensor(3.05)).view(1, 1, 4, 4)

    clash5_res = coords.new_zeros((B, L))
    bb30_res = coords.new_zeros((B, L))
    ca36_res = coords.new_zeros((B, L))
    cb36_res = coords.new_zeros((B, L))
    e_total = coords.new_zeros(())

    for b in range(B):
        ab_idx = torch.nonzero((chain_type[b] == 0) & valid_mask[b], as_tuple=False).squeeze(-1)
        ag_idx = torch.nonzero((chain_type[b] == 1) & valid_mask[b], as_tuple=False).squeeze(-1)
        if ab_idx.numel() == 0 or ag_idx.numel() == 0:
            continue
        with torch.no_grad():
            d_ca_pre = torch.cdist(atoms5[b, ab_idx, 1].detach(), atoms5[b, ag_idx, 1].detach(), compute_mode="donot_use_mm_for_euclid_dist")
            near_ab = (d_ca_pre < 14.0).any(dim=1)
            near_ag = (d_ca_pre < 14.0).any(dim=0)
        if (not near_ab.any()) or (not near_ag.any()):
            continue
        sub_ab = ab_idx[near_ab]
        sub_ag = ag_idx[near_ag]
        a_ab = atoms5[b, sub_ab]  # [Na, 5, 3]
        a_ag = atoms5[b, sub_ag]  # [Nb, 5, 3]
        na, nb = a_ab.shape[0], a_ag.shape[0]
        d = torch.sqrt(
            ((a_ab[:, None, :, None, :] - a_ag[None, :, None, :, :]).square().sum(dim=-1)) + 1e-12
        )  # [Na, Nb, 5, 5]
        cb_ab = has_cb[b, sub_ab]
        cb_ag = has_cb[b, sub_ag]
        row_ok = torch.ones((na, 5), dtype=torch.bool, device=dev)
        row_ok[:, 4] = cb_ab
        col_ok = torch.ones((nb, 5), dtype=torch.bool, device=dev)
        col_ok[:, 4] = cb_ag
        pm = row_ok[:, None, :, None] & col_ok[None, :, None, :]
        viol = F.relu(T5.view(1, 1, 5, 5) - d) * pm.float()
        viol_sq = viol.square()  # [Na, Nb, 5, 5]
        e_total = e_total + 0.5 * viol_sq.sum()

        with torch.no_grad():
            clash5_res[b, sub_ab] = viol_sq.sum(dim=(1, 2, 3))
            clash5_res[b, sub_ag] = viol_sq.sum(dim=(0, 2, 3))
            d_bb = d[:, :, :4, :4].detach()
            bb_hit = d_bb < bb_thresh_eval
            bb30_res[b, sub_ab] = bb_hit.float().sum(dim=(1, 2, 3))
            bb30_res[b, sub_ag] = bb_hit.float().sum(dim=(0, 2, 3))
            ca_hit = (d[:, :, 1, 1].detach() < 3.60).float()
            ca36_res[b, sub_ab] = ca_hit.sum(dim=1)
            ca36_res[b, sub_ag] = ca_hit.sum(dim=0)
            cb_hit = ((d[:, :, 4, 4].detach() < 3.60) & (cb_ab.unsqueeze(1) & cb_ag.unsqueeze(0))).float()
            cb36_res[b, sub_ab] = cb_hit.sum(dim=1)
            cb36_res[b, sub_ag] = cb_hit.sum(dim=0)

    if e_total.requires_grad:
        g_clash = torch.autograd.grad(e_total, x_req)[0]
        f_clash_world = -g_clash.detach()
    else:
        f_clash_world = torch.zeros_like(coords)

    stats = torch.stack([clash5_res, bb30_res, ca36_res, cb36_res], dim=-1)
    return stats, f_clash_world


def extract_gt_free_physics_and_forces_chunk(
    x_chunk: torch.Tensor,      # [B, L, 4, 3]
    ct: torch.Tensor,           # [L]
    aa: torch.Tensor,           # [L]
    cids: Sequence[str],
    valid_decoy: torch.Tensor,  # [L]
    mpnn: Any,
    pmu: Any,
) -> Dict[str, torch.Tensor]:
    """Strictly GT-free physics scalars & exact local-frame MPNN/clash forces for `[B, L, 4, 3]`.

    NEVER receives `gt` or `gt_mask`.
    Returns fp16 CPU-ready dict of `[B, L, D]` tensors:
      - scalars: [B, L, 6]  (lp_cpx, lp_mono, dlb, ent_cpx, ent_mono, dent)
      - f_cpx_loc: [B, L, 12]
      - f_dlb_loc: [B, L, 12]
      - f_clash_loc: [B, L, 12]
      - clash_stats: [B, L, 4]
    """
    B, L = x_chunk.shape[:2]
    dev = x_chunk.device

    c_enc_1d, r_idx_1d = build_chain_and_res_idx(cids)
    c_enc = c_enc_1d.to(dev).unsqueeze(0).expand(B, L)
    r_idx = r_idx_1d.to(dev).unsqueeze(0).expand(B, L)
    aa_b = aa.unsqueeze(0).expand(B, L)
    ct_b = ct.unsqueeze(0).expand(B, L)
    v_b = valid_decoy.unsqueeze(0).expand(B, L)
    std_aa = (aa_b < 20) & v_b

    # Shared deterministic 4 orders per residue count L
    o_fwd = torch.arange(L, dtype=torch.long, device=dev)
    o_rev = torch.arange(L - 1, -1, -1, dtype=torch.long, device=dev)
    g0 = torch.Generator(device="cpu").manual_seed(42 + L)
    g1 = torch.Generator(device="cpu").manual_seed(142 + L)
    o_r0 = torch.randperm(L, generator=g0, dtype=torch.long).to(dev)
    o_r1 = torch.randperm(L, generator=g1, dtype=torch.long).to(dev)

    with torch.no_grad():
        frame_iface = build_gt_interface_mask(x_chunk, ct_b, v_b, cutoff=K_IFACE).bool() & v_b
        R_loc, _ = backbone_frames(x_chunk)  # [B, L, 3, 3], columns are local axes

    with torch.enable_grad():
        # Pass 1: Complex MPNN (differentiable 2-order + 4-order detached scalars)
        x_var = x_chunk.detach().requires_grad_(True)
        lp_cpx_g, cpx_4 = _mpnn_forward_orders(mpnn, pmu, x_var, aa_b, c_enc, r_idx, v_b, (o_fwd, o_rev), (o_r0, o_r1))
        g_cpx = torch.autograd.grad(lp_cpx_g[std_aa].sum(), x_var, retain_graph=True)[0].detach()
        iface_std = frame_iface & std_aa
        if iface_std.any():
            g_cpx_iface = torch.autograd.grad(lp_cpx_g[iface_std].sum(), x_var, retain_graph=False)[0].detach()
        else:
            g_cpx_iface = torch.zeros_like(x_chunk)

        # Pass 2: Ab monomer MPNN
        ab_mask = v_b & (ct_b == 0)
        x_ab = x_chunk.detach().requires_grad_(True)
        lp_ab_g, ab_4 = _mpnn_forward_orders(mpnn, pmu, x_ab, aa_b, c_enc, r_idx, ab_mask, (o_fwd, o_rev), (o_r0, o_r1))
        iface_ab = iface_std & (ct_b == 0)
        if iface_ab.any():
            g_ab_iface = torch.autograd.grad(lp_ab_g[iface_ab].sum(), x_ab)[0].detach()
        else:
            g_ab_iface = torch.zeros_like(x_chunk)

        # Pass 3: Ag monomer MPNN
        ag_mask = v_b & (ct_b == 1)
        x_ag = x_chunk.detach().requires_grad_(True)
        lp_ag_g, ag_4 = _mpnn_forward_orders(mpnn, pmu, x_ag, aa_b, c_enc, r_idx, ag_mask, (o_fwd, o_rev), (o_r0, o_r1))
        iface_ag = iface_std & (ct_b == 1)
        if iface_ag.any():
            g_ag_iface = torch.autograd.grad(lp_ag_g[iface_ag].sum(), x_ag)[0].detach()
        else:
            g_ag_iface = torch.zeros_like(x_chunk)

        clash_stats, f_clash_w = _compute_per_res_clash_stats_and_force(x_chunk, ct_b, v_b, aa_b)

    with torch.no_grad():
        g_dlb = g_cpx_iface - g_ab_iface - g_ag_iface

        # Project forces into residue local frames: F_loc = einsum("blax,blxc->blac", F_world, R_loc)
        f_cpx_loc = torch.einsum("blax,blxc->blac", g_cpx, R_loc).reshape(B, L, 12)
        f_dlb_loc = torch.einsum("blax,blxc->blac", g_dlb, R_loc).reshape(B, L, 12)
        f_clash_loc = torch.einsum("blax,blxc->blac", f_clash_w, R_loc).reshape(B, L, 12)

        lp4_cpx, ent4_cpx = cpx_4[..., 0], cpx_4[..., 1]
        lp4_mono = torch.where(ct_b == 0, ab_4[..., 0], ag_4[..., 0])
        ent4_mono = torch.where(ct_b == 0, ab_4[..., 1], ag_4[..., 1])
        scalars = torch.stack([
            lp4_cpx,
            lp4_mono,
            lp4_cpx - lp4_mono,
            ent4_cpx,
            ent4_mono,
            ent4_cpx - ent4_mono,
        ], dim=-1)

        out = {
            "scalars": scalars.to(torch.float16),
            "f_cpx_loc": f_cpx_loc.to(torch.float16),
            "f_dlb_loc": f_dlb_loc.to(torch.float16),
            "f_clash_loc": f_clash_loc.to(torch.float16),
            "clash_stats": clash_stats.to(torch.float16),
            "f_cpx_world": g_cpx,  # returned only in fp32 helper for Gate 1 unit check if needed
        }
    for k, v in out.items():
        if not torch.isfinite(v).all():
            raise RuntimeError(f"Non-finite values detected in {k}")
    return out


def _load_cache_complexes(cache_path: Path) -> List[Tuple[str, List[Dict[str, Any]]]]:
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    out: List[Tuple[str, List[Dict[str, Any]]]] = []
    for r in payload["records"]:
        n = int(r["num_residues"])
        ck = r["complex_key"]
        frames_list: List[Dict[str, Any]] = []
        for fi, fnum in enumerate(r["frames"]):
            fnum_i = int(fnum)
            frames_list.append({
                "id": f"{ck}_f{fnum_i:03d}",
                "frame": fnum_i,
                "complex_key": ck,
                "pdb_id": r["pdb_id"],
                "folder": r["folder"],
                "decoys": r["decoys"][fi : fi + 1].numpy(),
                "aatype": r["aatype"].numpy(),
                "chain_type": r["chain_type"].numpy(),
                "cdr_mask": r["cdr_mask"].numpy(),
                "anchor_mask": r["anchor_mask"].numpy(),
                "peptide_bond_mask": r["peptide_bond_masks"][fi].numpy(),
                "valid_mask": np.ones(n, dtype=bool),
                "gt": r["gt"].numpy(),
                "gt_mask": r["gt_mask"].numpy(),
                "chain_ids": r["chain_ids"],
                "num_residues": n,
            })
        frames_list.sort(key=lambda x: (x["frame"], x["id"]))
        out.append((ck, frames_list))
    out.sort(key=lambda x: x[0])
    return out


def _load_mpnn(mpnn_dir: Path, dev: torch.device):
    sys.path.insert(0, str(mpnn_dir))
    import protein_mpnn_utils as pmu  # noqa: E402
    ckpt = torch.load(mpnn_dir / "v_48_020.pt", map_location="cpu", weights_only=False)
    mpnn = pmu.ProteinMPNN(
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        vocab=21,
        k_neighbors=int(ckpt["num_edges"]),
        augment_eps=0.0,
        dropout=0.0,
    ).to(dev).eval()
    mpnn.load_state_dict(ckpt["model_state_dict"], strict=True)
    for p in mpnn.parameters():
        p.requires_grad_(False)
    return mpnn, pmu


def run_gate1_smoke_test(prep_dir: Path, mpnn_dir: Path) -> None:
    """Mandatory Gate 1 check: SE(3) invariance of local forces & exact world reconstruction."""
    dev = torch.device("cuda:0")
    mpnn, pmu = _load_mpnn(mpnn_dir, dev)
    val_cpx = _load_cache_complexes(prep_dir / "cache_val.pt")[:2]

    max_inv_err = 0.0
    max_rec_err = 0.0
    gen = torch.Generator(device="cpu").manual_seed(20261205)

    for ck, frames in val_cpx:
        x0 = torch.from_numpy(frames[0]["decoys"][0]).float().to(dev).unsqueeze(0)
        ct = torch.from_numpy(frames[0]["chain_type"]).long().to(dev)
        aa = torch.from_numpy(frames[0]["aatype"]).long().to(dev)
        vd = torch.from_numpy(frames[0]["valid_mask"]).bool().to(dev)
        cids = frames[0]["chain_ids"]

        res0 = extract_gt_free_physics_and_forces_chunk(x0, ct, aa, cids, vd, mpnn, pmu)

        # Random SE(3) rotation + 25 A translation
        M = torch.randn((3, 3), generator=gen)
        Q, _ = torch.linalg.qr(M)
        if torch.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        R_rand = Q.to(dev).unsqueeze(0)
        t_rand = (torch.randn(3, generator=gen) * 25.0).to(dev).unsqueeze(0)
        x_rot = apply_se3(x0, R_rand, t_rand)

        res1 = extract_gt_free_physics_and_forces_chunk(x_rot, ct, aa, cids, vd, mpnn, pmu)
        for key in ("scalars", "f_cpx_loc", "f_dlb_loc", "f_clash_loc", "clash_stats"):
            err = float((res0[key].float() - res1[key].float()).abs().max().item())
            max_inv_err = max(max_inv_err, err)

        # World reconstruction test: F_world_rec = einsum("blac,blxc->blax", F_loc, R_loc)
        R_loc0, _ = backbone_frames(x0)
        f_loc_4 = res0["f_cpx_loc"].float().reshape(1, -1, 4, 3)
        f_rec_w = torch.einsum("blac,blxc->blax", f_loc_4, R_loc0)
        # Note fp16 truncation error on large forces ~1e-3, test exact float32 inner precision
        f_rec_err = float((f_rec_w - res0["f_cpx_world"]).abs().max().item())
        max_rec_err = max(max_rec_err, f_rec_err)

    print(f"[Gate 1] max SE(3) invariance error (fp16) = {max_inv_err:.6f}, max world recon error = {max_rec_err:.6f}", flush=True)
    assert max_inv_err < 5e-3, f"SE(3) invariance violated: {max_inv_err}"
    assert max_rec_err < 5e-3, f"World reconstruction error too high: {max_rec_err}"

    # Verify zero GT leakage in extract_gt_free_physics_and_forces_chunk source
    import inspect
    src = inspect.getsource(extract_gt_free_physics_and_forces_chunk)
    bad = [l.strip() for l in src.splitlines() if ("gt" in l and "build_gt_interface_mask" not in l and "GT-free" not in l and "gt_free" not in l and "`gt`" not in l)]
    assert len(bad) == 0, f"Unexpected gt reference in extractor: {bad}"
    print("[Gate 1] ZERO GT leakage + SE(3) invariance PASSED!", flush=True)


def _gpu_worker(
    gpu_id: int,
    mpnn_dir_str: str,
    shard_path_str: str,
    shard: List[Tuple[str, List[Dict[str, Any]]]],
    compute_gt_metrics: bool,
    chunk_size: int,
    out_q: Any,
) -> None:
    dev = torch.device(f"cuda:{gpu_id}")
    mpnn, pmu = _load_mpnn(Path(mpnn_dir_str), dev)

    feat_records: Dict[str, torch.Tensor] = {}
    metrics_records: Dict[str, Dict[str, Any]] = {}

    for ck, frames in shard:
        lengths = [int(f["num_residues"]) for f in frames]
        assert len(set(lengths)) == 1, f"Complex {ck} has differing lengths {lengths}"
        L = lengths[0]
        ct = torch.from_numpy(frames[0]["chain_type"]).long().to(dev)
        aa = torch.from_numpy(frames[0]["aatype"]).long().to(dev)
        vd = torch.from_numpy(frames[0]["valid_mask"]).bool().to(dev)
        cids = frames[0]["chain_ids"]

        for s in range(0, len(frames), chunk_size):
            sub = frames[s : s + chunk_size]
            x_chunk = torch.from_numpy(np.concatenate([f["decoys"] for f in sub], axis=0)).float().to(dev)
            out = extract_gt_free_physics_and_forces_chunk(x_chunk, ct, aa, cids, vd, mpnn, pmu)
            # Pack compact [L, 46] fp16 tensor on CPU
            packed = torch.cat([
                out["scalars"],
                out["f_cpx_loc"],
                out["f_dlb_loc"],
                out["f_clash_loc"],
                out["clash_stats"],
            ], dim=-1).cpu()
            for idx_local, f in enumerate(sub):
                feat_records[f["id"]] = packed[idx_local].clone()

        if compute_gt_metrics:
            gt = torch.from_numpy(frames[0]["gt"]).float().to(dev)
            gm = torch.from_numpy(frames[0]["gt_mask"]).bool().to(dev)
            v_gt = vd & gm
            gt_iface = build_gt_interface_mask(gt.unsqueeze(0), ct.unsqueeze(0), gm.unsqueeze(0), cutoff=K_IFACE)[0].bool() & v_gt
            c_rows: List[Dict[str, Any]] = []
            for f in frames:
                x0 = torch.from_numpy(f["decoys"][0]).float().to(dev)
                pb = torch.from_numpy(f["peptide_bond_mask"]).bool().to(dev)
                m = compute_single_metrics(x0, gt, v_gt, gt_iface, pb, ct, cids, aatype=aa)
                m["id"] = f["id"]
                m["frame"] = int(f["frame"])
                c_rows.append(m)
            metrics_records[ck] = {
                "complex_key": ck,
                "pdb_id": frames[0]["pdb_id"],
                "n_res": L,
                "frames": c_rows,
            }

    torch.save({"feats": feat_records, "metrics": metrics_records}, shard_path_str)
    out_q.put((gpu_id, shard_path_str))


def run_split_parallel(
    complexes: List[Tuple[str, List[Dict[str, Any]]]],
    mpnn_dir: Path,
    out_dir: Path,
    compute_gt_metrics: bool,
    chunk_size: int,
    tag: str,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, Any]]]:
    """Extract 46D local-frame physical force tensors and optional metrics across complexes in parallel."""
    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 1
    sorted_c = sorted(complexes, key=lambda x: (-int(x[1][0]["num_residues"]), x[0]))
    shards = [sorted_c[i::n_gpus] for i in range(n_gpus)]
    safe_tag = "".join(ch if ch.isalnum() else "_" for ch in tag)

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_gpu_worker,
            args=(gid, str(mpnn_dir), str(out_dir / f"_tmp_{safe_tag}_g{gid}.pt"), shard, compute_gt_metrics, chunk_size, q),
        )
        for gid, shard in enumerate(shards) if shard
    ]
    for p in procs:
        p.start()
    shard_paths = []
    for _ in procs:
        _, sp = q.get()
        shard_paths.append(Path(sp))
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"Worker failed with {p.exitcode}"

    all_feats: Dict[str, torch.Tensor] = {}
    all_metrics: Dict[str, Dict[str, Any]] = {}
    for sp in shard_paths:
        part = torch.load(sp, map_location="cpu", weights_only=False)
        all_feats.update(part["feats"])
        all_metrics.update(part["metrics"])
        sp.unlink(missing_ok=True)
    print(f"[{tag}] Extracted {len(all_feats)} frames across {len(procs)} GPUs in {time.time() - t0:.1f}s", flush=True)
    return all_feats, all_metrics


def main() -> None:
    """CLI entry point for building 46D ProteinMPNN + CrysA force caches for train/val/test splits."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--chunk-size", type=int, default=5)
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--gate-only", action="store_true")
    args = ap.parse_args()

    prep_dir = Path(args.prep_dir)
    mpnn_dir = prep_dir / "proteinmpnn_v48_020"
    out_dir = Path(args.out_dir) if args.out_dir else (prep_dir / "mpnn_force_cache")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_gate:
        run_gate1_smoke_test(prep_dir, mpnn_dir)
        torch.cuda.empty_cache()
    if args.gate_only:
        return

    meta: Dict[str, Any] = {
        "feature_dim": 46,
        "layout": {
            "scalars": [0, 6],
            "f_cpx_loc": [6, 18],
            "f_dlb_loc": [18, 30],
            "f_clash_loc": [30, 42],
            "clash_stats": [42, 46],
        },
        "splits": {},
    }

    # 1. Val(68)
    val_cpx = _load_cache_complexes(prep_dir / "cache_val.pt")
    vf, vm = run_split_parallel(val_cpx, mpnn_dir, out_dir, True, args.chunk_size, "Val(68)")
    torch.save({"feature_dim": 46, "layout": meta["layout"], "records": vf}, out_dir / "force_val.pt")
    torch.save({"records": vm}, out_dir / "val_frame_metrics.pt")
    meta["splits"]["val"] = {"n_complexes": len(val_cpx), "n_frames": len(vf)}

    # 2. Train(833)
    tr_cpx = _load_cache_complexes(prep_dir / "cache_train.pt")
    tf, tm = run_split_parallel(tr_cpx, mpnn_dir, out_dir, True, args.chunk_size, "Train(833)")
    torch.save({"feature_dim": 46, "layout": meta["layout"], "records": tf}, out_dir / "force_train.pt")
    torch.save({"records": tm}, out_dir / "train_frame_metrics.pt")
    meta["splits"]["train"] = {"n_complexes": len(tr_cpx), "n_frames": len(tf)}

    # 3. Test(519) - strictly features only!
    man_rows = json.loads((prep_dir / "manifest_test_LOCKED.json").read_text())
    by_ck: Dict[str, List[Dict[str, Any]]] = {}
    for r in man_rows:
        by_ck.setdefault(r["complex_key"], []).append(r)
    test_cpx: List[Tuple[str, List[Dict[str, Any]]]] = []
    skipped = []
    with ProcessPoolExecutor(max_workers=16) as pool:
        for ck, items, err in pool.map(_parse_test_complex, sorted(by_ck.items())):
            if err is not None:
                skipped.append((ck, err))
            else:
                test_cpx.append((ck, sorted(items, key=lambda x: x["id"])))
    assert len(skipped) == 0 and len(test_cpx) == 519
    tef, _ = run_split_parallel(test_cpx, mpnn_dir, out_dir, False, args.chunk_size, "Test(519)")
    torch.save({"feature_dim": 46, "layout": meta["layout"], "records": tef}, out_dir / "force_test.pt")
    meta["splits"]["test"] = {"n_complexes": len(test_cpx), "n_frames": len(tef)}

    atomic_json(out_dir / "force_cache_meta.json", meta)
    print(f"All force caches saved under {out_dir}", flush=True)


if __name__ == "__main__":
    main()

