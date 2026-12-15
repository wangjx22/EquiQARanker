"""DynEquiScorer: Dynamics-Guided, Strictly SE(3)-Invariant Antibody-Antigen Interface Scorer."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dhn_jit.geometry.se3 import _so3_exp_batch, build_virtual_cb
from dhn_jit.models.baker_biophys_potentials import (
    _directional_hbond_matrix,
    _quintic_switch,
    _split_lj_pair_energy,
    reconstruct_backbone_amide_h,
)
from dhn_jit.models.equiframe_refiner import EquiFrameBlock, RMSNorm
from dhn_jit.models.equiqa_ranker import EquiQARanker, _compute_local_and_global_physics


def _masked_mean_3d(pts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mf = mask.float().unsqueeze(-1)
    return (pts * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)


def _canonical_so3_frame(
    x: torch.Tensor,
    chain_type: torch.Tensor,
    cdr_mask: torch.Tensor,
    iface: torch.Tensor,
    valid_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic intrinsic SO(3) frame R_canon [B, 3, 3] and Ag interface pivot [B, 3]."""
    B, N, _, _ = x.shape
    ca = x[:, :, 1, :]
    ab_m = (chain_type == 0) & valid_mask
    ag_m = (chain_type == 1) & valid_mask
    ab_if = ab_m & iface
    ag_if = ag_m & iface
    ab_if_use = torch.where(ab_if.any(dim=1, keepdim=True), ab_if, ab_m)
    ag_if_use = torch.where(ag_if.any(dim=1, keepdim=True), ag_if, ag_m)

    c_ab_if = _masked_mean_3d(ca, ab_if_use)
    c_ag_if = _masked_mean_3d(ca, ag_if_use)
    c_ab_all = _masked_mean_3d(ca, ab_m)

    v1 = c_ab_if - c_ag_if
    n1 = torch.sqrt(v1.square().sum(dim=-1, keepdim=True) + 1e-12)
    e1 = torch.where(n1 > 1e-5, v1 / n1.clamp_min(1e-5), x.new_tensor([1.0, 0.0, 0.0]).expand(B, 3))

    ab_cdr = ab_m & cdr_mask
    ab_cdr_use = torch.where(ab_cdr.any(dim=1, keepdim=True), ab_cdr, ab_if_use)
    v2 = _masked_mean_3d(ca, ab_cdr_use) - c_ab_all
    v2_orth = v2 - (v2 * e1).sum(dim=-1, keepdim=True) * e1
    n2 = torch.sqrt(v2_orth.square().sum(dim=-1, keepdim=True) + 1e-12)

    first_ab_idx = ab_m.float().argmax(dim=1)
    ca_first = ca[torch.arange(B, device=x.device), first_ab_idx] - c_ab_all
    v2_fb = ca_first - (ca_first * e1).sum(dim=-1, keepdim=True) * e1
    n2_fb = torch.sqrt(v2_fb.square().sum(dim=-1, keepdim=True) + 1e-12)
    v2_use = torch.where(n2 > 1e-4, v2_orth, v2_fb)
    n2_use = torch.where(n2 > 1e-4, n2, n2_fb).clamp_min(1e-5)
    e2 = v2_use / n2_use
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    e3 = e3 / torch.sqrt(e3.square().sum(dim=-1, keepdim=True) + 1e-12).clamp_min(1e-5)
    R_canon = torch.stack([e1, e2, e3], dim=-1)
    return R_canon, c_ag_if


@torch.no_grad()
def _compute_biophys_and_probe_features(
    x: torch.Tensor,
    force_feat: torch.Tensor,
    aatype: torch.Tensor,
    chain_type: torch.Tensor,
    cdr_mask: torch.Tensor,
    iface: torch.Tensor,
    valid_mask: torch.Tensor,
    peptide_bond_mask: Optional[torch.Tensor],
    use_biophys: bool = True,
    use_thermal_probe: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, N, _, _ = x.shape
    dev = x.device
    ca = x[:, :, 1, :]
    cb = build_virtual_cb(x)
    d_cb = torch.cdist(cb, cb, compute_mode="donot_use_mm_for_euclid_dist")
    d_ca = torch.cdist(ca, ca, compute_mode="donot_use_mm_for_euclid_dist")

    vp = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
    inter_p = (chain_type.unsqueeze(2) != chain_type.unsqueeze(1)) & vp
    same_p = (chain_type.unsqueeze(2) == chain_type.unsqueeze(1)) & vp

    node_extra = x.new_zeros((B, N, 8))
    pair_extra = x.new_zeros((B, N, N, 7))
    global_extra = x.new_zeros((B, 16))

    if not use_biophys and not use_thermal_probe:
        return node_extra, pair_extra, global_extra, d_cb

    e_atr_cb, e_rep_cb = _split_lj_pair_energy(
        d_cb, r0=4.2, r_rep=3.15, r_on=6.0, r_cut=7.5, k_cushion=2.0, k_rep=10.0,
    )
    e_atr_cb = e_atr_cb * inter_p.float()
    e_rep_cb = e_rep_cb.clamp_max(5.0) * inter_p.float()

    h_pos, h_dir, has_h = reconstruct_backbone_amide_h(x, aatype, valid_mask, peptide_bond_mask)
    e_hb = x.new_zeros((B, N, N))
    n_at, c_at, o_at = x[:, :, 0, :], x[:, :, 2, :], x[:, :, 3, :]
    v_co = o_at - c_at
    u_co = v_co / torch.sqrt(v_co.square().sum(dim=-1, keepdim=True) + 1e-12).clamp_min(1e-6)
    hb_chunk = 8 if N <= 500 else 4
    for s_idx in range(0, B, hb_chunk):
        e_idx = min(B, s_idx + hb_chunk)
        diff_no = o_at[s_idx:e_idx].unsqueeze(1) - n_at[s_idx:e_idx].unsqueeze(2)
        d_no = torch.sqrt(diff_no.square().sum(dim=-1) + 1e-12)
        diff_ho = o_at[s_idx:e_idx].unsqueeze(1) - h_pos[s_idx:e_idx].unsqueeze(2)
        d_ho = torch.sqrt(diff_ho.square().sum(dim=-1) + 1e-12)
        u_ho = diff_ho / d_ho.clamp_min(1e-6).unsqueeze(-1)
        cos_nho = (h_dir[s_idx:e_idx].unsqueeze(2) * u_ho).sum(dim=-1)
        f_don = (F.relu(cos_nho - 0.30) / 0.70).square()
        cos_coh = (u_co[s_idx:e_idx].unsqueeze(1) * (-u_ho)).sum(dim=-1)
        f_acc = (F.relu(cos_coh - 0.15) / 0.85).square()
        g_gauss = torch.exp(-0.5 * ((d_no - 2.95) / 0.38).square())
        g_sw = _quintic_switch(d_no, 3.40, 4.20)
        g_anti = torch.sigmoid((d_no - 2.55) / 0.10)
        f_dist = g_gauss * g_sw * g_anti
        msk_hb = (has_h[s_idx:e_idx].unsqueeze(2) & valid_mask[s_idx:e_idx].unsqueeze(1) & inter_p[s_idx:e_idx] & (d_no < 4.20)).float()
        e_hb[s_idx:e_idx] = -(f_dist * f_don * f_acc) * msk_hb

    w_surf = _quintic_switch(d_ca, 8.0, 14.0) * same_p.float()
    w_surf = w_surf * (1.0 - torch.eye(N, device=dev).unsqueeze(0))
    loc_cen = torch.bmm(w_surf, ca) / w_surf.sum(dim=-1, keepdim=True).clamp_min(1.0)
    n_out = ca - loc_cen
    n_out = n_out / torch.sqrt(n_out.square().sum(dim=-1, keepdim=True) + 1e-12).clamp_min(1e-5)
    surf_comp = -(torch.bmm(n_out, n_out.transpose(1, 2))) * inter_p.float()

    persist_ij = torch.sigmoid((6.5 - d_cb) / 0.8) * inter_p.float()
    d_var_ij = x.new_zeros((B, N, N))
    de_probe_ij = x.new_zeros((B, N, N))

    if use_thermal_probe:
        R_canon, piv_ag = _canonical_so3_frame(x, chain_type, cdr_mask, iface, valid_mask)
        ag_m = (chain_type == 1) & valid_mask
        trans_canon = x.new_tensor([
            [0.35, 0.0, 0.0], [-0.35, 0.0, 0.0],
            [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
        ])
        ang = 2.5 * math.pi / 180.0
        rot_canon = x.new_tensor([
            [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            [0.0, ang, 0.0], [0.0, -ang, 0.0],
            [0.0, 0.0, ang], [0.0, 0.0, -ang],
        ])

        t_world = torch.einsum("bij,pj->bpi", R_canon, trans_canon)
        rv_world = torch.einsum("bij,pj->bpi", R_canon, rot_canon)
        R_p = _so3_exp_batch(rv_world.reshape(B * 6, 3)).view(B, 6, 3, 3)

        persist_ij = x.new_zeros((B, N, N))
        d_var_ij = x.new_zeros((B, N, N))
        de_probe_ij = x.new_zeros((B, N, N))
        e_tot_0 = (e_atr_cb + e_rep_cb) * inter_p.float()

        chunk_sz = 8
        for bs in range(0, B, chunk_sz):
            be = min(B, bs + chunk_sz)
            bc = be - bs
            cb_c = cb[bs:be]
            piv_c = piv_ag[bs:be]
            ag_c = ag_m[bs:be]
            inter_c = inter_p[bs:be].unsqueeze(1).float()
            cb_rel = cb_c.unsqueeze(1) - piv_c[:, None, None, :]
            cb_rot = torch.einsum("bpij,bpnj->bpni", R_p[bs:be], cb_rel.expand(bc, 6, N, 3)) + piv_c[:, None, None, :] + t_world[bs:be].unsqueeze(2)
            cb_probe = torch.where(ag_c[:, None, :, None], cb_rot, cb_c.unsqueeze(1).expand(bc, 6, N, 3))

            d_cb_p = torch.cdist(cb_probe.reshape(bc * 6, N, 3), cb_probe.reshape(bc * 6, N, 3), compute_mode="donot_use_mm_for_euclid_dist").view(bc, 6, N, N)
            persist_ij[bs:be] = (torch.sigmoid((6.5 - d_cb_p) / 0.8) * inter_c).mean(dim=1)
            d_var_ij[bs:be] = d_cb_p.std(dim=1).clamp_max(2.0) * inter_p[bs:be].float()

            e_atr_p, e_rep_p = _split_lj_pair_energy(
                d_cb_p, r0=4.2, r_rep=3.15, r_on=6.0, r_cut=7.5, k_cushion=2.0, k_rep=10.0,
            )
            e_tot_p = (e_atr_p + e_rep_p.clamp_max(5.0)) * inter_c
            de_probe_ij[bs:be] = (e_tot_p.max(dim=1).values - e_tot_0[bs:be]).clamp(-2.0, 5.0) * inter_p[bs:be].float()

    if use_biophys:
        pair_extra[..., 0] = e_atr_cb
        pair_extra[..., 1] = e_rep_cb
        pair_extra[..., 2] = e_hb
        pair_extra[..., 3] = surf_comp
    if use_thermal_probe:
        pair_extra[..., 4] = persist_ij
        pair_extra[..., 5] = d_var_ij
        pair_extra[..., 6] = de_probe_ij

    inter_close = inter_p & (d_cb < 8.0)
    ic_f = inter_close.float()
    ic_den = ic_f.sum(dim=-1).clamp_min(1.0)
    has_ic = (inter_close.sum(dim=-1) > 0).float()

    e_atr_res = (e_atr_cb * inter_p.float()).sum(dim=-1)
    e_rep_res = (e_rep_cb * inter_p.float()).sum(dim=-1)
    e_hb_res = (e_hb * inter_p.float()).sum(dim=-1)
    p_mean_res = (persist_ij * ic_f).sum(dim=-1) / ic_den * has_ic
    p_std_res = (d_var_ij * ic_f).sum(dim=-1) / ic_den * has_ic
    de_res = (de_probe_ij * ic_f).sum(dim=-1) / ic_den * has_ic
    sc_res = (surf_comp * ic_f).sum(dim=-1) / ic_den * has_ic

    f_dlb_ca = force_feat.float()[..., 18:30].reshape(B, N, 4, 3)[:, :, 1, :]
    f_cl_ca = force_feat.float()[..., 30:42].reshape(B, N, 4, 3)[:, :, 1, :]
    f_imb_res = torch.log1p(torch.sqrt((f_dlb_ca + f_cl_ca).square().sum(dim=-1) + 1e-12))

    node_extra = torch.stack([
        e_atr_res, e_rep_res, e_hb_res, p_mean_res, p_std_res, de_res, sc_res, f_imb_res,
    ], dim=-1) * valid_mask.unsqueeze(-1).float()

    if_m = (iface & valid_mask).float()
    if_den = if_m.sum(dim=1).clamp_min(1.0)
    ab_if_m = (iface & (chain_type == 0) & valid_mask).float()
    ag_if_m = (iface & (chain_type == 1) & valid_mask).float()
    net_dlb_ab = (f_dlb_ca * ab_if_m.unsqueeze(-1)).sum(dim=1) / ab_if_m.sum(dim=1, keepdim=True).clamp_min(1.0)
    net_dlb_ag = (f_dlb_ca * ag_if_m.unsqueeze(-1)).sum(dim=1) / ag_if_m.sum(dim=1, keepdim=True).clamp_min(1.0)
    net_cl_ab = (f_cl_ca * ab_if_m.unsqueeze(-1)).sum(dim=1) / ab_if_m.sum(dim=1, keepdim=True).clamp_min(1.0)
    net_cl_ag = (f_cl_ca * ag_if_m.unsqueeze(-1)).sum(dim=1) / ag_if_m.sum(dim=1, keepdim=True).clamp_min(1.0)

    n_ic_pairs = (inter_close.float().sum(dim=(1, 2)) * 0.5).clamp_min(1.0)
    global_extra = torch.stack([
        (e_atr_res * if_m).sum(dim=1) / if_den,
        (e_rep_res * if_m).sum(dim=1) / if_den,
        (e_hb_res * if_m).sum(dim=1) / if_den,
        (p_mean_res * if_m).sum(dim=1) / if_den,
        (p_std_res * if_m).sum(dim=1) / if_den,
        (de_res * if_m).sum(dim=1) / if_den,
        (sc_res * if_m).sum(dim=1) / if_den,
        (f_imb_res * if_m).sum(dim=1) / if_den,
        torch.log1p(torch.sqrt((net_dlb_ab + net_dlb_ag).square().sum(dim=-1) + 1e-12)),
        torch.log1p(torch.sqrt((net_cl_ab + net_cl_ag).square().sum(dim=-1) + 1e-12)),
        torch.log1p(torch.sqrt(net_dlb_ab.square().sum(dim=-1) + 1e-12)),
        torch.log1p(torch.sqrt(net_dlb_ag.square().sum(dim=-1) + 1e-12)),
        (persist_ij * inter_close.float()).sum(dim=(1, 2)) * 0.5 / n_ic_pairs,
        (de_probe_ij * inter_close.float()).sum(dim=(1, 2)) * 0.5 / n_ic_pairs,
        (e_hb * inter_p.float()).sum(dim=(1, 2)) * 0.5 / 10.0,
        (e_atr_cb * inter_p.float()).sum(dim=(1, 2)) * 0.5 / 20.0,
    ], dim=-1)

    return node_extra, pair_extra, global_extra, d_cb


class DynEquiScorer(nn.Module):
    """Dynamics-Guided SE(3)-Invariant Antibody-Antigen Interface Scorer (RC3)."""

    def __init__(
        self,
        hidden_size: int = 96,
        depth: int = 3,
        num_heads: int = 4,
        edge_dim: int = 32,
        mlp_ratio: float = 2.0,
        k_intra: int = 16,
        k_inter: int = 20,
        pocket_cutoff: float = 16.0,
        pocket_max_nodes: int = 256,
        iface_cutoff: float = 10.0,
        attn_drop: float = 0.10,
        drop: float = 0.20,
        drop_path: float = 0.10,
        use_mpnn_hv: bool = True,
        mpnn_hv_dim: int = 128,
        mpnn_hv_bottleneck: int = 16,
        mpnn_hv_drop: float = 0.35,
        use_biophys: bool = True,
        use_thermal_probe: bool = True,
        use_edge_persistence_pool: bool = True,
        use_sparse_ipa: bool = False,
        use_residual_dyn: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.k_intra = int(k_intra)
        self.k_inter = int(k_inter)
        self.pocket_cutoff = float(pocket_cutoff)
        self.pocket_max_nodes = int(pocket_max_nodes)
        self.iface_cutoff = float(iface_cutoff)
        self.use_mpnn_hv = bool(use_mpnn_hv)
        self.use_biophys = bool(use_biophys)
        self.use_thermal_probe = bool(use_thermal_probe)
        self.use_edge_persistence_pool = bool(use_edge_persistence_pool)
        self.use_residual_dyn = bool(use_residual_dyn)

        self._pocket_helper = EquiQARanker(
            hidden_size=hidden_size, depth=1, num_heads=num_heads, edge_dim=edge_dim,
            k_intra=k_intra, k_inter=k_inter, pocket_cutoff=pocket_cutoff,
            pocket_max_nodes=pocket_max_nodes, iface_cutoff=iface_cutoff,
            use_mpnn_hv=False, use_set_rank=False,
        )
        for p in self._pocket_helper.parameters():
            p.requires_grad_(False)

        self.node_in = nn.Sequential(
            nn.Linear(67 + 8, hidden_size),
            RMSNorm(hidden_size),
            nn.SiLU(),
            nn.Dropout(drop),
        )

        if self.use_mpnn_hv:
            self.hv_proj = nn.Sequential(
                nn.Linear(mpnn_hv_dim, mpnn_hv_bottleneck),
                nn.LayerNorm(mpnn_hv_bottleneck),
                nn.SiLU(),
                nn.Dropout(mpnn_hv_drop),
                nn.Linear(mpnn_hv_bottleneck, hidden_size),
            )
            nn.init.normal_(self.hv_proj[-1].weight, std=0.02)
            nn.init.zeros_(self.hv_proj[-1].bias)
        else:
            self.hv_proj = None

        self.edge_in = nn.Sequential(
            nn.Linear(129 + 7, 64),
            nn.SiLU(),
            nn.Linear(64, edge_dim),
            RMSNorm(edge_dim),
        )

        self.blocks = nn.ModuleList([
            EquiFrameBlock(
                dim=hidden_size,
                num_heads=num_heads,
                edge_dim=edge_dim,
                mlp_ratio=mlp_ratio,
                attn_drop=attn_drop,
                drop=drop,
                drop_path=drop_path * (i / max(1, depth - 1)),
                layer_scale_init=0.2,
                use_sparse_ipa=use_sparse_ipa,
            )
            for i in range(depth)
        ])

        self.norm_out = RMSNorm(hidden_size)
        self.pool_attn = nn.Linear(hidden_size, 4)
        self.g_proj = nn.Sequential(
            nn.Linear(32 + 16, hidden_size),
            RMSNorm(hidden_size),
            nn.SiLU(),
            nn.Dropout(drop),
        )

        edge_ctx_dim = 2 * hidden_size + edge_dim
        self.edge_persist_head = nn.Sequential(
            nn.Linear(edge_ctx_dim, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, 1),
        )
        self.edge_val_proj = nn.Sequential(
            nn.Linear(edge_ctx_dim, hidden_size),
            RMSNorm(hidden_size),
            nn.SiLU(),
        )
        self.edge_inc_proj = nn.Sequential(
            nn.Linear(edge_ctx_dim, hidden_size),
            RMSNorm(hidden_size),
            nn.SiLU(),
        )

        d_rep = 7 * hidden_size
        self.proj_head = nn.Sequential(
            nn.Linear(d_rep, 128),
            RMSNorm(128),
            nn.SiLU(),
        )
        self.score_head = nn.Sequential(
            nn.Linear(d_rep, hidden_size),
            RMSNorm(hidden_size),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hidden_size, 1),
        )
        self.sigma_head = nn.Sequential(
            nn.Linear(d_rep, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, 1),
        )
        self.aux_head = nn.Sequential(
            nn.Linear(d_rep, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, 2),
        )
        if self.use_residual_dyn:
            self.g_base_proj = nn.Sequential(
                nn.Linear(32, hidden_size),
                RMSNorm(hidden_size),
                nn.SiLU(),
                nn.Dropout(drop),
            )
            self.base_score_head = nn.Sequential(
                nn.Linear(5 * hidden_size, hidden_size),
                RMSNorm(hidden_size),
                nn.SiLU(),
                nn.Dropout(drop),
                nn.Linear(hidden_size, 1),
            )
            self.dyn_alpha = nn.Parameter(torch.tensor(0.20))

    def forward(
        self,
        coords: torch.Tensor,
        force_feat: torch.Tensor,
        aatype: torch.Tensor,
        chain_type: torch.Tensor,
        cdr_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        peptide_bond_mask: Optional[torch.Tensor] = None,
        mpnn_hv: Optional[torch.Tensor] = None,
        group_shape: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        per_res_inv, iface, g_phys, x = _compute_local_and_global_physics(
            coords=coords,
            force_feat=force_feat,
            aatype=aatype,
            chain_type=chain_type,
            cdr_mask=cdr_mask,
            valid_mask=valid_mask,
            peptide_bond_mask=peptide_bond_mask,
            iface_cutoff=self.iface_cutoff,
        )
        node_extra, pair_extra, global_extra, d_cb = _compute_biophys_and_probe_features(
            x=x, force_feat=force_feat, aatype=aatype, chain_type=chain_type,
            cdr_mask=cdr_mask, iface=iface, valid_mask=valid_mask,
            peptide_bond_mask=peptide_bond_mask,
            use_biophys=self.use_biophys, use_thermal_probe=self.use_thermal_probe,
        )
        idx_pkt, val_pkt, edge_raw, nbr_idx, nbr_valid, R_pkt, t_pkt = self._pocket_helper._select_pocket_and_edges(
            x=x, chain_type=chain_type, iface=iface, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
        )

        B, M = idx_pkt.shape
        K_nbr = nbr_idx.shape[-1]
        b_idx = torch.arange(B, device=x.device).unsqueeze(1)
        bi2 = b_idx.unsqueeze(2).expand(B, M, K_nbr)

        node_inv_pkt = torch.cat([per_res_inv[b_idx, idx_pkt], node_extra[b_idx, idx_pkt]], dim=-1)
        h = self.node_in(node_inv_pkt)
        if self.hv_proj is not None and mpnn_hv is not None:
            h = h + self.hv_proj(mpnn_hv[b_idx, idx_pkt].float())

        idx_j = idx_pkt[bi2, nbr_idx]
        idx_i = idx_pkt.unsqueeze(2).expand(B, M, K_nbr)
        pair_edge = pair_extra[bi2, idx_i, idx_j]
        ct_pkt = chain_type[b_idx, idx_pkt]
        nbr_inter = (ct_pkt.unsqueeze(2) != ct_pkt[bi2, nbr_idx]) & nbr_valid
        pair_edge = pair_edge * nbr_inter.unsqueeze(-1).float()

        e = self.edge_in(torch.cat([edge_raw, pair_edge], dim=-1))
        for blk in self.blocks:
            h, e = blk(h=h, e=e, nbr_idx=nbr_idx, nbr_valid=nbr_valid, val_pkt=val_pkt, R_pkt=R_pkt, t_pkt=t_pkt)

        h = self.norm_out(h)

        if_pkt = iface[b_idx, idx_pkt] & val_pkt
        region_masks = torch.stack([
            if_pkt & (ct_pkt == 0),
            if_pkt & (ct_pkt == 1),
            if_pkt,
            val_pkt,
        ], dim=-1)
        logits = self.pool_attn(h).masked_fill(~region_masks, -1e9)
        has_reg = region_masks.any(dim=1, keepdim=True)
        w_node = torch.softmax(logits, dim=1) * has_reg.float()
        pooled_node = torch.einsum("bmk,bmd->bkd", w_node, h).reshape(B, 4 * self.hidden_size)

        h_i = h.unsqueeze(2).expand(B, M, K_nbr, self.hidden_size)
        h_j = h[bi2, nbr_idx]
        edge_ctx = torch.cat([e, h_i, h_j], dim=-1)
        w_ij = torch.sigmoid(self.edge_persist_head(edge_ctx).squeeze(-1)) * nbr_inter.float()

        val_e = self.edge_val_proj(edge_ctx)
        if self.use_edge_persistence_pool:
            w_sum = w_ij.sum(dim=(1, 2)).clamp_min(1e-6).unsqueeze(-1)
            z_int = (val_e * w_ij.unsqueeze(-1)).sum(dim=(1, 2)) / w_sum
        else:
            u_sum = nbr_inter.float().sum(dim=(1, 2)).clamp_min(1e-6).unsqueeze(-1)
            z_int = (val_e * nbr_inter.float().unsqueeze(-1)).sum(dim=(1, 2)) / u_sum

        d_ij = d_cb[bi2, idx_i, idx_j]
        static_fav = (
            torch.sigmoid(-pair_edge[..., 0] * 2.0 - pair_edge[..., 2] * 2.0)
            * torch.sigmoid(0.5 - pair_edge[..., 1] * 4.0)
            * torch.exp(-d_ij / 8.0)
        ) * nbr_inter.float()
        inc_w = static_fav * (1.0 - w_ij)
        inc_sum = inc_w.sum(dim=(1, 2)).clamp_min(1e-6).unsqueeze(-1)
        z_inc = (self.edge_inc_proj(edge_ctx) * inc_w.unsqueeze(-1)).sum(dim=(1, 2)) / inc_sum

        g_emb = self.g_proj(torch.cat([g_phys, global_extra], dim=-1))
        feat_fin = torch.cat([pooled_node, z_int, z_inc, g_emb], dim=-1)

        dyn_score = self.score_head(feat_fin).squeeze(-1)
        if self.use_residual_dyn:
            base_feat = torch.cat([pooled_node, self.g_base_proj(g_phys)], dim=-1)
            base_score = self.base_score_head(base_feat).squeeze(-1)
            score = base_score + self.dyn_alpha * dyn_score
        else:
            score = dyn_score
        sigma = F.softplus(self.sigma_head(feat_fin).squeeze(-1)) + 0.01
        aux = self.aux_head(feat_fin)
        z_proj = F.normalize(self.proj_head(feat_fin), dim=-1)

        return {
            "score": score,
            "sigma": sigma,
            "pred_dockq_f1": aux[:, 0],
            "pred_irmsd": aux[:, 1],
            "z_proj": z_proj,
            "edge_w_ij": w_ij,
            "edge_nbr_inter": nbr_inter,
            "edge_persist_target": pair_edge[..., 4],
            "edge_idx_i": idx_i,
            "edge_idx_j": idx_j,
        }
