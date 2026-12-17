"""Self-contained GT-free ProteinMPNN + CrysA clash force feature extractor for QA-B (v1)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from dhn_jit.geometry.se3 import backbone_frames, build_gt_interface_mask, build_virtual_cb

K_IFACE = 10.0


def build_chain_and_res_idx(chain_ids: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map residue chain_ids to 1-based chain_encoding_all and +100 chain-break residue_idx."""
    seen: Dict[str, int] = {}
    c_enc: List[int] = []
    r_idx: List[int] = []
    for pos, cid in enumerate(chain_ids):
        if cid not in seen:
            seen[cid] = len(seen) + 1
        c_num = seen[cid]
        c_enc.append(c_num)
        r_idx.append(100 * (c_num - 1) + pos)
    return torch.tensor(c_enc, dtype=torch.long), torch.tensor(r_idx, dtype=torch.long)


def _load_mpnn(mpnn_dir: Path, dev: torch.device) -> Tuple[Any, Any]:
    if str(mpnn_dir) not in sys.path:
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


@torch.no_grad()
def _extract_hv_ln(
    mpnn: Any,
    pmu: Any,
    x: torch.Tensor,
    aa: torch.Tensor,
    ce: torch.Tensor,
    ri: torch.Tensor,
    vd: torch.Tensor,
) -> torch.Tensor:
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


def _mpnn_forward_orders(
    model: Any,
    pmu: Any,
    coords: torch.Tensor,
    aatype: torch.Tensor,
    chain_enc: torch.Tensor,
    res_idx: torch.Tensor,
    valid_mask: torch.Tensor,
    grad_orders: Sequence[torch.Tensor],
    nograd_orders: Sequence[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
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

    def _run_dec(order_1d: torch.Tensor, h_es: torch.Tensor, h_exv: torch.Tensor, h_v: torch.Tensor) -> torch.Tensor:
        inv_order = torch.empty_like(order_1d)
        inv_order[order_1d] = torch.arange(L, device=dev, dtype=order_1d.dtype)
        ma = (inv_order.view(1, L, 1) > inv_order[E_idx]).to(h_v.dtype).unsqueeze(-1)
        mbw = mask_1D * ma
        h_exv_fw = (mask_1D * (1.0 - ma)) * h_exv
        h = h_v
        for layer in model.decoder_layers:
            h_esv = mbw * pmu.cat_neighbors_nodes(h, h_es, E_idx) + h_exv_fw
            h = layer(h, h_esv, mask)
        return F.log_softmax(model.W_out(h), dim=-1)

    all_lp = [_run_dec(o, h_ES, h_EXV_enc, h_V_enc) for o in grad_orders]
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
        ent_list = [-(x[..., :20].exp() * x[..., :20]).sum(dim=-1) for x in lp_list_det]
        ent_4 = torch.where(valid_mask, sum(ent_list) / float(len(ent_list)), torch.zeros_like(mask))

    return lp_grad, torch.stack([lp_4_nat, ent_4], dim=-1)


def _compute_per_res_clash_stats_and_force(
    coords: torch.Tensor,
    chain_type: torch.Tensor,
    valid_mask: torch.Tensor,
    aatype: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.enable_grad():
        B, L = coords.shape[:2]
        dev = coords.device
        x_req = coords.detach().requires_grad_(True)
        atoms5 = torch.cat([x_req, build_virtual_cb(x_req).unsqueeze(-2)], dim=-2)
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
            a_ab = atoms5[b, sub_ab]
            a_ag = atoms5[b, sub_ag]
            na, nb = a_ab.shape[0], a_ag.shape[0]
            d = torch.sqrt(((a_ab[:, None, :, None, :] - a_ag[None, :, None, :, :]).square().sum(dim=-1)) + 1e-12)
            cb_ab = has_cb[b, sub_ab]
            cb_ag = has_cb[b, sub_ag]
            row_ok = torch.ones((na, 5), dtype=torch.bool, device=dev)
            row_ok[:, 4] = cb_ab
            col_ok = torch.ones((nb, 5), dtype=torch.bool, device=dev)
            col_ok[:, 4] = cb_ag
            pm = row_ok[:, None, :, None] & col_ok[None, :, None, :]
            viol = F.relu(T5.view(1, 1, 5, 5) - d) * pm.float()
            viol_sq = viol.square()
            e_total = e_total + 0.5 * viol_sq.sum()

            with torch.no_grad():
                clash5_res[b, sub_ab] = viol_sq.sum(dim=(1, 2, 3))
                clash5_res[b, sub_ag] = viol_sq.sum(dim=(0, 2, 3))
                bb_hit = d[:, :, :4, :4].detach() < bb_thresh_eval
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
    x_chunk: torch.Tensor,
    ct: torch.Tensor,
    aa: torch.Tensor,
    cids: Sequence[str],
    valid_decoy: torch.Tensor,
    mpnn: Any,
    pmu: Any,
) -> Dict[str, torch.Tensor]:
    """Strictly GT-free physics scalars & exact local-frame MPNN/clash forces for `[B, L, 4, 3]`."""
    B, L = x_chunk.shape[:2]
    dev = x_chunk.device

    c_enc_1d, r_idx_1d = build_chain_and_res_idx(cids)
    c_enc = c_enc_1d.to(dev).unsqueeze(0).expand(B, L)
    r_idx = r_idx_1d.to(dev).unsqueeze(0).expand(B, L)
    aa_b = aa.unsqueeze(0).expand(B, L)
    ct_b = ct.unsqueeze(0).expand(B, L)
    v_b = valid_decoy.unsqueeze(0).expand(B, L)
    std_aa = (aa_b < 20) & v_b

    o_fwd = torch.arange(L, dtype=torch.long, device=dev)
    o_rev = torch.arange(L - 1, -1, -1, dtype=torch.long, device=dev)
    g0 = torch.Generator(device="cpu").manual_seed(42 + L)
    g1 = torch.Generator(device="cpu").manual_seed(142 + L)
    o_r0 = torch.randperm(L, generator=g0, dtype=torch.long).to(dev)
    o_r1 = torch.randperm(L, generator=g1, dtype=torch.long).to(dev)

    with torch.no_grad():
        frame_iface = build_gt_interface_mask(x_chunk, ct_b, v_b, cutoff=K_IFACE).bool() & v_b
        R_loc, _ = backbone_frames(x_chunk)

    with torch.enable_grad():
        x_var = x_chunk.detach().requires_grad_(True)
        lp_cpx_g, cpx_4 = _mpnn_forward_orders(mpnn, pmu, x_var, aa_b, c_enc, r_idx, v_b, (o_fwd, o_rev), (o_r0, o_r1))
        g_cpx = torch.autograd.grad(lp_cpx_g[std_aa].sum(), x_var, retain_graph=True)[0].detach()
        iface_std = frame_iface & std_aa
        if iface_std.any():
            g_cpx_iface = torch.autograd.grad(lp_cpx_g[iface_std].sum(), x_var, retain_graph=False)[0].detach()
        else:
            g_cpx_iface = torch.zeros_like(x_chunk)

        ab_mask = v_b & (ct_b == 0)
        x_ab = x_chunk.detach().requires_grad_(True)
        lp_ab_g, ab_4 = _mpnn_forward_orders(mpnn, pmu, x_ab, aa_b, c_enc, r_idx, ab_mask, (o_fwd, o_rev), (o_r0, o_r1))
        iface_ab = iface_std & (ct_b == 0)
        if iface_ab.any():
            g_ab_iface = torch.autograd.grad(lp_ab_g[iface_ab].sum(), x_ab)[0].detach()
        else:
            g_ab_iface = torch.zeros_like(x_chunk)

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
        f_cpx_loc = torch.einsum("blax,blxc->blac", g_cpx, R_loc).reshape(B, L, 12)
        f_dlb_loc = torch.einsum("blax,blxc->blac", g_dlb, R_loc).reshape(B, L, 12)
        f_clash_loc = torch.einsum("blax,blxc->blac", f_clash_w, R_loc).reshape(B, L, 12)

        lp4_cpx, ent4_cpx = cpx_4[..., 0], cpx_4[..., 1]
        lp4_mono = torch.where(ct_b == 0, ab_4[..., 0], ag_4[..., 0])
        ent4_mono = torch.where(ct_b == 0, ab_4[..., 1], ag_4[..., 1])
        scalars = torch.stack([
            lp4_cpx, lp4_mono, lp4_cpx - lp4_mono,
            ent4_cpx, ent4_mono, ent4_cpx - ent4_mono,
        ], dim=-1)

        out = {
            "scalars": scalars.to(torch.float16),
            "f_cpx_loc": f_cpx_loc.to(torch.float16),
            "f_dlb_loc": f_dlb_loc.to(torch.float16),
            "f_clash_loc": f_clash_loc.to(torch.float16),
            "clash_stats": clash_stats.to(torch.float16),
        }
    return out
