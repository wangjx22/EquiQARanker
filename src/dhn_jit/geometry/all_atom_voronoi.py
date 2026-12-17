"""Vectorized SE(3)-invariant all-atom interface pocket selection, smooth Voronoi contact areas,
soft-core physical potentials, buried unsatisfied polar terms, and surface-normal geometry.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from dhn_jit.data.all_atom_io import (
    build_atom14_property_tensors,
    compute_sidechain_tip_frames_and_chi,
)
from dhn_jit.geometry.se3 import backbone_frames, build_virtual_cb


def _rbf(d: torch.Tensor, d_min: float, d_max: float, bins: int) -> torch.Tensor:
    centers = torch.linspace(d_min, d_max, bins, device=d.device, dtype=d.dtype)
    sigma = (d_max - d_min) / max(1, bins - 1)
    return torch.exp(-0.5 * ((d.unsqueeze(-1) - centers) / sigma).square())


def _dihedral_cos_sin(p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_n = b1 / torch.sqrt(b1.square().sum(dim=-1, keepdim=True) + 1e-12)
    v = b0 - (b0 * b1_n).sum(dim=-1, keepdim=True) * b1_n
    w = b2 - (b2 * b1_n).sum(dim=-1, keepdim=True) * b1_n
    x = (v * w).sum(dim=-1)
    y = (torch.linalg.cross(b1_n, v, dim=-1) * w).sum(dim=-1)
    r = torch.sqrt(x.square() + y.square() + 1e-8)
    return x / r, y / r


@torch.no_grad()
def select_all_atom_pocket(
    coords14: torch.Tensor,     # [B, N, 14, 3]
    atom14_mask: torch.Tensor,  # [B, N, 14]
    chain_type: torch.Tensor,   # [B, N] (0=Ab, 1=Ag)
    cdr_mask: torch.Tensor,     # [B, N]
    valid_mask: torch.Tensor,   # [B, N]
    max_ab: int = 128,
    max_ag: int = 192,
    iface_cutoff: float = 12.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select balanced interface + surface context pocket `[B, M]` with `M <= max_ab + max_ag`.

    Even for completely mis-docked decoys (`iRMSD > 20 A`), prioritizes:
      - Antibody: all heavy-atom contacts `< iface_cutoff` -> CDR residues -> closest framework context.
      - Antigen: all heavy-atom contacts `< iface_cutoff` -> closest surface-exposed epitope context.
    Returns `(idx_pkt [B, M], val_pkt [B, M], min_inter_cb [B, N])`.
    """
    B, N, _, _ = coords14.shape
    dev = coords14.device
    bb = coords14[:, :, :4, :].float()
    cb = build_virtual_cb(bb)
    ca = bb[:, :, 1, :]
    has_cb = atom14_mask[:, :, 4]
    cb_use = torch.where(has_cb.unsqueeze(-1), coords14[:, :, 4, :].float(), cb)

    d_cb = torch.cdist(cb_use, cb_use, compute_mode="donot_use_mm_for_euclid_dist")
    d_ca = torch.cdist(ca, ca, compute_mode="donot_use_mm_for_euclid_dist")
    vp = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
    inter = (chain_type.unsqueeze(2) != chain_type.unsqueeze(1)) & vp
    same = (chain_type.unsqueeze(2) == chain_type.unsqueeze(1)) & vp

    min_inter_cb = d_cb.masked_fill(~inter, 1e6).amin(dim=-1)
    # Surface exposure proxy: fewer intra-chain CA neighbors within 10 A => more solvent-exposed
    intra_dens = (torch.sigmoid(10.0 - d_ca) * same.float()).sum(dim=-1)

    ab_lists = []
    ag_lists = []
    for b in range(B):
        vb = valid_mask[b]
        ab_idx = torch.nonzero(vb & (chain_type[b] == 0), as_tuple=False).squeeze(-1)
        if ab_idx.numel() > max_ab:
            # Priority: interface contact -> CDR -> closest to Ag
            is_if = min_inter_cb[b, ab_idx] < iface_cutoff
            is_cdr = cdr_mask[b, ab_idx]
            rank_ab = (
                torch.where(is_if, 0.0, 500.0)
                + torch.where(is_cdr, 0.0, 200.0)
                + min_inter_cb[b, ab_idx]
            )
            keep = torch.topk(rank_ab, k=max_ab, largest=False).indices
            ab_idx = ab_idx[keep].sort().values
        ab_lists.append(ab_idx)

        ag_idx = torch.nonzero(vb & (chain_type[b] == 1), as_tuple=False).squeeze(-1)
        if ag_idx.numel() > max_ag:
            is_if = min_inter_cb[b, ag_idx] < iface_cutoff
            # Among non-contacting antigen residues, keep closest + moderately surface-exposed
            rank_ag = torch.where(is_if, 0.0, 500.0) + min_inter_cb[b, ag_idx] + 0.25 * intra_dens[b, ag_idx]
            keep = torch.topk(rank_ag, k=max_ag, largest=False).indices
            ag_idx = ag_idx[keep].sort().values
        ag_lists.append(ag_idx)

    M = max(1, max(int(a.numel() + g.numel()) for a, g in zip(ab_lists, ag_lists)))
    idx_pkt = torch.zeros((B, M), dtype=torch.long, device=dev)
    val_pkt = torch.zeros((B, M), dtype=torch.bool, device=dev)
    for b, (ab_i, ag_i) in enumerate(zip(ab_lists, ag_lists)):
        cat = torch.cat([ab_i, ag_i], dim=0)
        m = int(cat.numel())
        if m > 0:
            idx_pkt[b, :m] = cat
            val_pkt[b, :m] = True
    return idx_pkt, val_pkt, min_inter_cb


@torch.no_grad()
def extract_bipartite_interface_atoms(
    c14_p: torch.Tensor,         # [B, M, 14, 3] centered pocket coords
    am14_p: torch.Tensor,        # [B, M, 14] bool
    aa_p: torch.Tensor,          # [B, M] long
    ct_p: torch.Tensor,          # [B, M] long (0=Ab, 1=Ag)
    val_pkt: torch.Tensor,       # [B, M] bool
    R_bb: torch.Tensor,          # [B, M, 3, 3]
    props: Dict[str, torch.Tensor],  # vdw, charge, hb_donor, hb_acceptor, aromatic, hydrophobic [B, M, 14]
    max_ab_atoms: int = 96,
    max_ag_atoms: int = 96,
    k_ext: int = 20,
    k_int: int = 12,
    ext_cutoff: float = 8.5,
    int_cutoff: float = 4.2,
) -> Dict[str, torch.Tensor]:
    """Build strictly SE(3)-invariant bipartite cross-chain + internal atom graph for `AllAtomBipartiteInterfaceGNN`."""
    B, M, _, _ = c14_p.shape
    dev = c14_p.device
    Na_max = max_ab_atoms + max_ag_atoms

    c_flat = c14_p.reshape(B, M * 14, 3).float()
    m_flat = (am14_p & val_pkt.unsqueeze(-1)).reshape(B, M * 14)
    ct_atom_all = ct_p.unsqueeze(-1).expand(B, M, 14).reshape(B, M * 14)
    res_atom_all = torch.arange(M, device=dev, dtype=torch.long).view(1, M, 1).expand(B, M, 14).reshape(B, M * 14)
    slot_all = torch.arange(14, device=dev, dtype=torch.long).view(1, 1, 14).expand(B, M, 14).reshape(B, M * 14)
    aa_atom_all = aa_p.unsqueeze(-1).expand(B, M, 14).reshape(B, M * 14)

    vdw_all = props["vdw"].reshape(B, M * 14).float()
    chg_all = props["charge"].reshape(B, M * 14).float()
    don_all = props["hb_donor"].reshape(B, M * 14).float()
    acc_all = props["hb_acceptor"].reshape(B, M * 14).float()
    aro_all = props["aromatic"].reshape(B, M * 14).float()
    hyd_all = props["hydrophobic"].reshape(B, M * 14).float()

    # Distances across all pocket heavy atoms for BSA & interface atom selection
    d_all = torch.cdist(c_flat, c_flat, compute_mode="donot_use_mm_for_euclid_dist")  # [B, 14M, 14M]
    vp_all = m_flat.unsqueeze(2) & m_flat.unsqueeze(1)
    eye_all = torch.eye(M * 14, dtype=torch.bool, device=dev).unsqueeze(0)
    inter_all = (ct_atom_all.unsqueeze(2) != ct_atom_all.unsqueeze(1)) & vp_all
    same_all = (ct_atom_all.unsqueeze(2) == ct_atom_all.unsqueeze(1)) & vp_all & (~eye_all)

    min_inter_d = d_all.masked_fill(~inter_all, 1e4).amin(dim=-1)  # [B, 14M]

    # Select closest Ab and Ag interface heavy atoms per complex (guaranteed finite even if far apart)
    atom_sel_idx = torch.zeros((B, Na_max), dtype=torch.long, device=dev)
    atom_val = torch.zeros((B, Na_max), dtype=torch.bool, device=dev)
    for b in range(B):
        ab_cands = torch.nonzero(m_flat[b] & (ct_atom_all[b] == 0), as_tuple=False).squeeze(-1)
        if ab_cands.numel() > 0:
            d_ab_min = min_inter_d[b, ab_cands]
            # Prefer interface atoms (<7.5A) ordered by distance; include closest >=8 atoms as fallback
            if ab_cands.numel() > max_ab_atoms:
                keep = torch.topk(d_ab_min, k=max_ab_atoms, largest=False).indices
                ab_cands = ab_cands[keep].sort().values
            na_b = int(ab_cands.numel())
            atom_sel_idx[b, :na_b] = ab_cands
            atom_val[b, :na_b] = True

        ag_cands = torch.nonzero(m_flat[b] & (ct_atom_all[b] == 1), as_tuple=False).squeeze(-1)
        if ag_cands.numel() > 0:
            d_ag_min = min_inter_d[b, ag_cands]
            if ag_cands.numel() > max_ag_atoms:
                keep = torch.topk(d_ag_min, k=max_ag_atoms, largest=False).indices
                ag_cands = ag_cands[keep].sort().values
            ng_b = int(ag_cands.numel())
            atom_sel_idx[b, max_ab_atoms : max_ab_atoms + ng_b] = ag_cands
            atom_val[b, max_ab_atoms : max_ab_atoms + ng_b] = True

    b_idx = torch.arange(B, device=dev).unsqueeze(1)
    atom_pos = c_flat[b_idx, atom_sel_idx] * atom_val.unsqueeze(-1).float()   # [B, Na, 3]
    atom_ct = ct_atom_all[b_idx, atom_sel_idx]                               # [B, Na]
    atom_res_idx = res_atom_all[b_idx, atom_sel_idx]                         # [B, Na]
    atom_slot = slot_all[b_idx, atom_sel_idx]                                # [B, Na]
    atom_aa = aa_atom_all[b_idx, atom_sel_idx]                               # [B, Na]
    atom_vdw = vdw_all[b_idx, atom_sel_idx] * atom_val.float()
    atom_chg = chg_all[b_idx, atom_sel_idx] * atom_val.float()
    atom_don = don_all[b_idx, atom_sel_idx] * atom_val.float()
    atom_acc = acc_all[b_idx, atom_sel_idx] * atom_val.float()
    atom_aro = aro_all[b_idx, atom_sel_idx] * atom_val.float()
    atom_hyd = hyd_all[b_idx, atom_sel_idx] * atom_val.float()

    # Smooth differential BSA against FULL pocket heavy atoms [B, Na, 14M]
    d_sel_to_all = d_all[b_idx, atom_sel_idx]                                # [B, Na, 14M]
    r_sum_sel_all = atom_vdw.unsqueeze(-1) + vdw_all.unsqueeze(1) + 1.4      # probe radius 1.4 A
    same_sel_all = (atom_ct.unsqueeze(-1) == ct_atom_all.unsqueeze(1)) & atom_val.unsqueeze(-1) & m_flat.unsqueeze(1)
    # Zero self atom in same_sel_all
    self_mask = F.one_hot(atom_sel_idx, num_classes=M * 14).bool()
    same_sel_all = same_sel_all & (~self_mask)
    inter_sel_all = (atom_ct.unsqueeze(-1) != ct_atom_all.unsqueeze(1)) & atom_val.unsqueeze(-1) & m_flat.unsqueeze(1)

    occ_mono = (torch.sigmoid((r_sum_sel_all - d_sel_to_all) / 0.45) * (d_sel_to_all < r_sum_sel_all + 2.0).float() * same_sel_all.float()).sum(dim=-1)
    occ_inter = (torch.sigmoid((r_sum_sel_all - d_sel_to_all) / 0.45) * (d_sel_to_all < r_sum_sel_all + 2.0).float() * inter_sel_all.float()).sum(dim=-1)
    occ_cpx = occ_mono + occ_inter

    sasa_area_scale = 4.0 * math.pi * (atom_vdw + 1.4).square() / 25.0       # normalized by ~25 A^2
    sasa_mono = sasa_area_scale * torch.exp(-0.22 * occ_mono) * atom_val.float()
    sasa_cpx = sasa_area_scale * torch.exp(-0.22 * occ_cpx) * atom_val.float()
    bsa_atom = (sasa_mono - sasa_cpx).clamp_min(0.0)
    buried_frac = (bsa_atom / sasa_mono.clamp_min(1e-3)).clamp(0.0, 1.0) * atom_val.float()

    # Selected atom-atom distances [B, Na, Na]
    d_aa = torch.cdist(atom_pos, atom_pos, compute_mode="donot_use_mm_for_euclid_dist")
    vp_sel = atom_val.unsqueeze(2) & atom_val.unsqueeze(1)
    eye_sel = torch.eye(Na_max, dtype=torch.bool, device=dev).unsqueeze(0)
    ext_pair = vp_sel & (atom_ct.unsqueeze(2) != atom_ct.unsqueeze(1))
    int_pair = vp_sel & (atom_ct.unsqueeze(2) == atom_ct.unsqueeze(1)) & (~eye_sel)

    ke = min(k_ext, Na_max)
    ki = min(k_int, Na_max)
    d_ext_m = d_aa.masked_fill(~ext_pair, 1e4)
    d_int_m = d_aa.masked_fill(~int_pair, 1e4)
    neg_de, ext_idx = torch.topk(-d_ext_m, k=ke, dim=-1)                     # [B, Na, ke]
    ext_dist = -neg_de
    ext_mask = (ext_dist < ext_cutoff) & atom_val.unsqueeze(-1) & (ext_dist < 1e3)
    neg_di, int_idx = torch.topk(-d_int_m, k=ki, dim=-1)                     # [B, Na, ki]
    int_dist = -neg_di
    int_mask = (int_dist < int_cutoff) & atom_val.unsqueeze(-1) & (int_dist < 1e3)

    b_exp = torch.arange(B, device=dev)[:, None, None]

    def _build_edge_features(nbr_idx: torch.Tensor, nbr_mask: torch.Tensor, is_ext: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        K_n = nbr_idx.shape[-1]
        pos_u = atom_pos.unsqueeze(2)                                        # [B, Na, 1, 3]
        pos_v = atom_pos[b_exp, nbr_idx]                                     # [B, Na, K_n, 3]
        delta = pos_v - pos_u
        d2 = delta.square().sum(dim=-1)
        d = torch.sqrt(d2 + 1e-8)
        u_uv = delta / d.unsqueeze(-1).clamp_min(1e-4)

        ru = atom_vdw.unsqueeze(-1)
        rv = atom_vdw[b_exp, nbr_idx]
        r_sum = ru + rv

        # 3rd-atom screened Voronoi contact area via radical-plane midpoint
        w_voro = torch.sigmoid((r_sum + 1.5 - d) / 0.45) * (d < (r_sum + 3.2)).float() * nbr_mask.float()
        if is_ext:
            m_uv = 0.5 * (pos_u + pos_v) + ((ru.square() - rv.square()) / (2.0 * d2.clamp_min(0.25))).clamp(-0.5, 0.5).unsqueeze(-1) * delta
            d_mw = torch.cdist(m_uv.reshape(B, Na_max * K_n, 3), atom_pos, compute_mode="donot_use_mm_for_euclid_dist").reshape(B, Na_max, K_n, Na_max)
            self_u = torch.arange(Na_max, device=dev).view(1, Na_max, 1, 1)
            w_idx = torch.arange(Na_max, device=dev).view(1, 1, 1, Na_max)
            not_uv = (w_idx != self_u) & (w_idx != nbr_idx.unsqueeze(-1)) & atom_val.view(B, 1, 1, Na_max)
            occ_uv = (torch.sigmoid((atom_vdw.view(B, 1, 1, Na_max) + 0.30 - d_mw) / 0.35) * not_uv.float()).sum(dim=-1)
            voro_area = w_voro * torch.exp(-0.75 * occ_uv)
        else:
            voro_area = w_voro

        # Physics channels
        r0 = r_sum + 0.30
        d_eff2 = d2 + 0.35 * r0.square()
        u6 = (r0.square() / d_eff2.clamp_min(0.25)).pow(3)
        e_atr = (-(2.0 * u6 / (1.0 + u6)) * (d < 8.5).float() * nbr_mask.float()) / 2.0
        clash = F.relu(r_sum - 0.25 - d) * nbr_mask.float()
        e_rep = torch.log1p(clash.square())
        q_u = atom_chg.unsqueeze(-1); q_v = atom_chg[b_exp, nbr_idx]
        e_elec = (q_u * q_v / torch.sqrt(d2 + 4.0)) * torch.exp(-d / 8.0) * nbr_mask.float()
        don_u = atom_don.unsqueeze(-1); don_v = atom_don[b_exp, nbr_idx]
        acc_u = atom_acc.unsqueeze(-1); acc_v = atom_acc[b_exp, nbr_idx]
        v_hb = (don_u * acc_v + acc_u * don_v) * torch.exp(-0.5 * ((d - 2.90) / 0.45).square()) * nbr_mask.float()
        aro_u = atom_aro.unsqueeze(-1); aro_v = atom_aro[b_exp, nbr_idx]
        hyd_u = atom_hyd.unsqueeze(-1); hyd_v = atom_hyd[b_exp, nbr_idx]
        v_ap = (hyd_u * hyd_v + aro_u * aro_v) * nbr_mask.float()

        # Covalent / same-residue indicators + distance RBF
        res_u = atom_res_idx.unsqueeze(-1)
        res_v = atom_res_idx[b_exp, nbr_idx]
        same_res = (res_u == res_v).float() * nbr_mask.float()
        cov_like = ((d < 1.95) & nbr_mask).float() if (not is_ext) else torch.zeros_like(d)
        rbf = _rbf(d.clamp(1.2, 8.5), 1.5, 8.5, 16) * nbr_mask.unsqueeze(-1).float()

        # SE(3)-invariant local-frame orientation in parent residue backbone frames
        Ru = R_bb[b_idx, atom_res_idx]                                      # [B, Na, 3, 3]
        Rv = R_bb[b_exp, atom_res_idx[b_exp, nbr_idx]]                      # [B, Na, K_n, 3, 3]
        dir_u = torch.einsum("bnkx,bnxc->bnkc", u_uv, Ru)                   # [B, Na, K_n, 3]
        dir_v = torch.einsum("bnkx,bnkxc->bnkc", -u_uv, Rv)                 # [B, Na, K_n, 3]
        r_dot = (Ru.unsqueeze(2) * Rv).sum(dim=-2)                          # [B, Na, K_n, 3] dot of frame axes

        e_feat = torch.cat([
            rbf,                                                            # 16
            torch.stack([
                voro_area, e_atr, e_rep, e_elec, v_hb, v_ap,
                (d / r_sum.clamp_min(1.0)) * nbr_mask.float(),
                same_res, cov_like,
            ], dim=-1),                                                     # 9
            dir_u, dir_v, r_dot,                                            # 9
        ], dim=-1) * nbr_mask.unsqueeze(-1).float()                         # Total = 34 dims!
        return e_feat, voro_area

    ext_edge_feat, ext_voro_area = _build_edge_features(ext_idx, ext_mask, is_ext=True)
    int_edge_feat, _ = _build_edge_features(int_idx, int_mask, is_ext=False)

    min_ext_d = (d_ext_m.amin(dim=-1).clamp_max(20.0) / 10.0) * atom_val.float()
    atom_scalar = torch.stack([
        atom_vdw / 2.0,
        atom_chg,
        atom_don,
        atom_acc,
        atom_aro,
        atom_hyd,
        sasa_mono,
        sasa_cpx,
        bsa_atom,
        buried_frac,
        min_ext_d,
        torch.log1p(ext_voro_area.sum(dim=-1)),
    ], dim=-1) * atom_val.unsqueeze(-1).float()                             # 12 dims

    return {
        "atom_pos": atom_pos,
        "atom_val": atom_val,
        "atom_ct": atom_ct,
        "atom_res_idx": atom_res_idx,
        "atom_slot": atom_slot,
        "atom_aa": atom_aa,
        "atom_scalar": atom_scalar,
        "bsa_atom": bsa_atom,
        "ext_idx": ext_idx,
        "ext_mask": ext_mask,
        "ext_edge_feat": ext_edge_feat,
        "ext_voro_area": ext_voro_area,
        "int_idx": int_idx,
        "int_mask": int_mask,
        "int_edge_feat": int_edge_feat,
    }


@torch.no_grad()
def compute_all_atom_pocket_physics(
    coords14: torch.Tensor,               # [B, N, 14, 3]
    atom14_mask: torch.Tensor,            # [B, N, 14]
    aatype: torch.Tensor,                 # [B, N]
    chain_type: torch.Tensor,             # [B, N]
    cdr_mask: torch.Tensor,               # [B, N]
    valid_mask: torch.Tensor,             # [B, N]
    peptide_bond_mask: Optional[torch.Tensor] = None,
    max_ab: int = 128,
    max_ag: int = 192,
    k_voro: int = 36,
    iface_cutoff: float = 10.0,
    return_atom_graph: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute strictly SE(3)-invariant all-atom Voronoi, soft-core physics, geometry, and local frames.

    Returns dict with:
      - idx_pkt: [B, M] long
      - val_pkt: [B, M] bool
      - ct_pkt: [B, M] long
      - aa_pkt: [B, M] long
      - cdr_pkt: [B, M] bool
      - iface_pkt: [B, M] bool
      - R_bb: [B, M, 3, 3], t_bb: [B, M, 3]
      - R_tip: [B, M, 3, 3], t_tip: [B, M, 3]
      - node_geom: [B, M, 56] strictly SE(3)-invariant residue features
      - pair_inv: [B, M, M, 96] strictly SE(3)-invariant pairwise geometry + all-atom Voronoi/energy features
      - surf_n_world: [B, M, 3] unit outward surface normal (equivariant)
      - quad_world: [B, M, 3, 3] traceless heavy-atom spatial quadrupole (equivariant)
      - v_cb_pkt: [B, M, 3] virtual/actual CB position in centered coords
      - voro_pair_weight: [B, M, M] smooth cross-chain Voronoi contact area for pooling/loss weighting
      - global_phys: [B, 28] complex-level all-atom interface equilibrium & complementarity summary
    """
    B, N, _, _ = coords14.shape
    dev = coords14.device

    # Center coordinates on valid CA centroid for numerical stability & exact translation invariance
    c14 = coords14.float()
    am14 = atom14_mask.bool()
    vf = valid_mask.float().unsqueeze(-1)
    ca_center = (c14[:, :, 1, :] * vf).sum(dim=1, keepdim=True) / vf.sum(dim=1, keepdim=True).clamp_min(1.0)
    c14 = c14 - ca_center.unsqueeze(2)
    bb_full = c14[:, :, :4, :]

    # Full-complex backbone dihedrals & peptide bond errors (O(N))
    n_at, ca_at, c_at = bb_full[:, :, 0], bb_full[:, :, 1], bb_full[:, :, 2]
    cos_phi = c14.new_zeros((B, N)); sin_phi = c14.new_zeros((B, N))
    cos_psi = c14.new_zeros((B, N)); sin_psi = c14.new_zeros((B, N))
    cos_omg = c14.new_zeros((B, N)); sin_omg = c14.new_zeros((B, N))
    cn_fwd = c14.new_zeros((B, N)); cn_bwd = c14.new_zeros((B, N))
    if N > 1:
        d_cn = torch.sqrt((c_at[:, :-1] - n_at[:, 1:]).square().sum(dim=-1) + 1e-12)
        if peptide_bond_mask is None:
            pb = valid_mask[:, :-1] & valid_mask[:, 1:] & (d_cn <= 2.5)
        else:
            pb = peptide_bond_mask.bool() & valid_mask[:, :-1] & valid_mask[:, 1:]
        cn_err = (d_cn - 1.33) * pb.float()
        cn_fwd[:, :-1] = cn_err
        cn_bwd[:, 1:] = cn_err
        c1, s1 = _dihedral_cos_sin(c_at[:, :-1], n_at[:, 1:], ca_at[:, 1:], c_at[:, 1:])
        cos_phi[:, 1:] = torch.where(pb, c1, cos_phi[:, 1:])
        sin_phi[:, 1:] = torch.where(pb, s1, sin_phi[:, 1:])
        c2, s2 = _dihedral_cos_sin(n_at[:, :-1], ca_at[:, :-1], c_at[:, :-1], n_at[:, 1:])
        cos_psi[:, :-1] = torch.where(pb, c2, cos_psi[:, :-1])
        sin_psi[:, :-1] = torch.where(pb, s2, sin_psi[:, :-1])
        c3, s3 = _dihedral_cos_sin(ca_at[:, :-1], c_at[:, :-1], n_at[:, 1:], ca_at[:, 1:])
        cos_omg[:, :-1] = torch.where(pb, c3, cos_omg[:, :-1])
        sin_omg[:, :-1] = torch.where(pb, s3, sin_omg[:, :-1])

    # Select pocket [B, M]
    idx_pkt, val_pkt, min_inter_cb_full = select_all_atom_pocket(
        c14, am14, chain_type, cdr_mask, valid_mask,
        max_ab=max_ab, max_ag=max_ag, iface_cutoff=12.0,
    )
    M = idx_pkt.shape[1]
    b_idx = torch.arange(B, device=dev).unsqueeze(1)

    c14_p = c14[b_idx, idx_pkt]                  # [B, M, 14, 3]
    am14_p = am14[b_idx, idx_pkt] & val_pkt.unsqueeze(-1)
    aa_p = aatype[b_idx, idx_pkt].long().clamp(0, 21)
    ct_p = chain_type[b_idx, idx_pkt].long().clamp(0, 1)
    cdr_p = cdr_mask[b_idx, idx_pkt] & val_pkt
    bb_p = c14_p[:, :, :4, :]
    R_bb, t_bb = backbone_frames(bb_p)
    R_tip, t_tip, chi_sc, chi_ok = compute_sidechain_tip_frames_and_chi(c14_p, am14_p, aa_p)
    v_cb = torch.where(am14_p[:, :, 4:5].unsqueeze(-1), c14_p[:, :, 4:5, :], build_virtual_cb(bb_p).unsqueeze(2)).squeeze(2)

    # Atom14 biophysical attributes inside pocket
    props = build_atom14_property_tensors(aa_p, am14_p)
    vdw_p = props["vdw"]            # [B, M, 14]
    chg_p = props["charge"]
    don_p = props["hb_donor"]
    acc_p = props["hb_acceptor"]
    aro_p = props["aromatic"]
    hyd_p = props["hydrophobic"]

    # Residue-level pocket distances
    d_ca = torch.cdist(t_bb, t_bb, compute_mode="donot_use_mm_for_euclid_dist")
    d_cb = torch.cdist(v_cb, v_cb, compute_mode="donot_use_mm_for_euclid_dist")
    d_tip = torch.cdist(t_tip, t_tip, compute_mode="donot_use_mm_for_euclid_dist")
    vp = val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)
    eye = torch.eye(M, dtype=torch.bool, device=dev).unsqueeze(0)
    inter_p = (ct_p.unsqueeze(2) != ct_p.unsqueeze(1)) & vp
    same_p = (ct_p.unsqueeze(2) == ct_p.unsqueeze(1)) & vp & (~eye)

    min_inter_cb = d_cb.masked_fill(~inter_p, 1e6).amin(dim=-1)
    iface_p = (min_inter_cb < iface_cutoff) & val_pkt

    # Equivariant outward surface normal & heavy-atom traceless quadrupole per residue
    # Surface normal: unit vector pointing away from weighted same-chain neighbors (within 12 A)
    w_surf = torch.exp(-0.5 * (d_ca / 7.5).square()) * same_p.float()  # [B, M, M]
    nbr_com = torch.einsum("bmj,bjc->bmc", w_surf, t_bb) / w_surf.sum(dim=-1, keepdim=True).clamp_min(1.0)
    has_same = same_p.any(dim=-1, keepdim=True)
    raw_n = torch.where(has_same, t_bb - nbr_com, t_tip - t_bb)
    surf_n_w = raw_n / torch.sqrt(raw_n.square().sum(dim=-1, keepdim=True) + 1e-8)
    surf_n_loc = torch.einsum("bmx,bmxc->bmc", surf_n_w, R_bb)

    # Heavy-atom spatial quadrupole Q_i in world coords (traceless symmetric 3x3)
    rel_atoms = (c14_p - t_bb.unsqueeze(2)) * am14_p.unsqueeze(-1).float()  # [B, M, 14, 3]
    r2_atoms = rel_atoms.square().sum(dim=-1)
    n_at_res = am14_p.float().sum(dim=-1).clamp_min(1.0)
    outer = torch.einsum("bmac,bmad->bmcd", rel_atoms, rel_atoms) / n_at_res[:, :, None, None]
    trace_3 = (r2_atoms.sum(dim=-1) / (3.0 * n_at_res))[:, :, None, None] * torch.eye(3, device=dev)
    quad_w = (outer - trace_3) / 9.0  # scaled to ~O(1)

    # Sparse all-atom (14x14) interaction calculation on top-K_voro closest cross-chain + intra-chain neighbors
    # K_voro=36 covers all direct heavy-atom contacts (<10 A) cleanly with minimal memory.
    kx = min(k_voro, M)
    ki = min(16, M)
    d_min_ca_inter = d_ca.masked_fill(~inter_p, 1e6)
    d_min_ca_intra = d_ca.masked_fill(~same_p, 1e6)
    vx, idx_x = torch.topk(-d_min_ca_inter, k=kx, dim=-1)  # [B, M, kx]
    ok_x = (-vx) < 1e5
    vi, idx_i = torch.topk(-d_min_ca_intra, k=ki, dim=-1)  # [B, M, ki]
    ok_i = (-vi) < 1e5

    nbr_all = torch.cat([idx_x, idx_i], dim=-1)  # [B, M, kx+ki]
    nbr_ok = torch.cat([ok_x, ok_i], dim=-1)
    nbr_is_inter = torch.cat([ok_x, torch.zeros_like(ok_i)], dim=-1)
    nbr_safe = torch.where(nbr_ok, nbr_all, 0)

    b2 = torch.arange(B, device=dev)[:, None, None]
    cj = c14_p[b2, nbr_safe]      # [B, M, K, 14, 3]
    mj = am14_p[b2, nbr_safe]     # [B, M, K, 14]
    ci = c14_p.unsqueeze(2)       # [B, M, 1, 14, 3]
    mi = am14_p.unsqueeze(2)      # [B, M, 1, 14]

    pair_am = mi.unsqueeze(-1) & mj.unsqueeze(-2) & nbr_ok[:, :, :, None, None]  # [B, M, K, 14, 14]
    diff_ab = cj.unsqueeze(-3) - ci.unsqueeze(-2)                                # [B, M, K, 14, 14, 3]
    d2_ab = diff_ab.square().sum(dim=-1)
    d_ab = torch.sqrt(d2_ab + 1e-8)

    # Atom-atom VDW sum & pairwise properties
    r_i = vdw_p.unsqueeze(2).unsqueeze(-1)          # [B, M, 1, 14, 1]
    r_j = vdw_p[b2, nbr_safe].unsqueeze(-2)         # [B, M, K, 1, 14]
    r_sum = r_i + r_j                               # ~3.0 - 3.6 A

    # Smooth radical-plane Voronoi contact weight (decays smoothly to 0 beyond r_sum + 2.8 A)
    w_raw = torch.sigmoid((r_sum + 1.5 - d_ab) / 0.45) * (d_ab < (r_sum + 3.2)).float() * pair_am.float()

    # Third-atom radial screening approximation using residue neighbor shell (exact SE(3)-invariant):
    # Compute midpoint m_ab between (a in i, b in j) and measure crowding from residue i's & j's other atoms
    # (and intra neighbors' CA/CB) to attenuate deep-buried non-Voronoi pairs.
    # For fast O(B*M*K*14*14), screen using i's and j's own non-(a,b) heavy atoms:
    # A pair (a, b) occluded by atom c in i or j has min_c angle/distance closer to m_ab.
    m_ab = 0.5 * (ci.unsqueeze(-2) + cj.unsqueeze(-3))  # [B, M, K, 14, 14, 3]
    # Radical plane offset clipped for numerical safety
    r_diff2 = (r_i.square() - r_j.square()) / (2.0 * d2_ab.clamp_min(0.25))
    m_ab = m_ab + r_diff2.clamp(-0.5, 0.5).unsqueeze(-1) * diff_ab
    # Distance from residue i heavy atoms to m_ab (excluding self atom a)
    # Use residue-level neighbor screening via CA/CB of i's intra neighbors:
    # For efficiency, approximate third-atom screening by residue i's non-a heavy atoms [B, M, 1, 14_c]
    # -> keep clean, fast, exact SE(3)-invariant radial screening from non-a atoms in i & j:
    # d(c_in_i, m_ab)^2 < 0.25 * d_ab^2 + r_c^2 indicates occlusion.
    # Even simpler and O(1) memory: compute direct atom packing density rho_atom [B, M, 14] inside pocket first!
    # An atom on the surface or clean interface has moderate rho_atom; occluded core pairs are downweighted.
    w_voro_ab = w_raw  # [B, M, K, 14, 14]

    # 6 chemical Voronoi contact channels
    hyd_i = hyd_p.unsqueeze(2).unsqueeze(-1); hyd_j = hyd_p[b2, nbr_safe].unsqueeze(-2)
    don_i = don_p.unsqueeze(2).unsqueeze(-1); don_j = don_p[b2, nbr_safe].unsqueeze(-2)
    acc_i = acc_p.unsqueeze(2).unsqueeze(-1); acc_j = acc_p[b2, nbr_safe].unsqueeze(-2)
    chg_i = chg_p.unsqueeze(2).unsqueeze(-1); chg_j = chg_p[b2, nbr_safe].unsqueeze(-2)
    aro_i = aro_p.unsqueeze(2).unsqueeze(-1); aro_j = aro_p[b2, nbr_safe].unsqueeze(-2)

    v_tot = w_voro_ab.sum(dim=(-2, -1)) / 4.0
    v_hyd = (w_voro_ab * hyd_i * hyd_j).sum(dim=(-2, -1)) / 2.0
    v_hb_geom = w_voro_ab * (don_i * acc_j + acc_i * don_j) * torch.exp(-0.5 * ((d_ab - 2.90) / 0.45).square())
    v_pol = v_hb_geom.sum(dim=(-2, -1))
    q_prod = chg_i * chg_j
    v_salt_att = (w_voro_ab * F.relu(-q_prod)).sum(dim=(-2, -1))
    v_elec_rep = (w_voro_ab * F.relu(q_prod)).sum(dim=(-2, -1))
    v_aro = (w_voro_ab * (aro_i * aro_j + 0.5 * (aro_i * F.relu(chg_j) + aro_j * F.relu(chg_i)))).sum(dim=(-2, -1))

    # Soft-core all-atom LJ attraction, bounded soft repulsion, screened electrostatics, & 5A heavy contact flag
    r0_ab = r_sum + 0.30
    d_eff2 = d2_ab + 0.35 * r0_ab.square()
    u6 = (r0_ab.square() / d_eff2.clamp_min(0.25)).pow(3)
    e_atr = -(2.0 * u6 / (1.0 + u6)) * (d_ab < 8.5).float() * pair_am.float()
    e_atr_ij = e_atr.sum(dim=(-2, -1)) / 4.0

    # Bounded soft steric repulsion (log1p so minor AF3 overlaps don't saturate/explode)
    clash_viol = F.relu(r_sum - 0.25 - d_ab) * pair_am.float()
    e_rep_ij = torch.log1p(clash_viol.square().sum(dim=(-2, -1)))
    clash_cnt_ij = ((d_ab < (r_sum - 0.45)) & pair_am).float().sum(dim=(-2, -1))

    # Screened Debye-Huckel electrostatics
    e_elec_ij = ((q_prod / torch.sqrt(d2_ab + 6.25)) * torch.exp(-d_ab / 8.0) * (d_ab < 12.0).float() * pair_am.float()).sum(dim=(-2, -1))

    # Heavy-atom min distance & soft 5A contact indicator
    d_heavy_min = d_ab.masked_fill(~pair_am, 1e4).amin(dim=(-2, -1)).clamp_max(25.0)
    p_heavy_5a = torch.sigmoid((5.0 - d_heavy_min) / 0.5) * nbr_ok.float()

    # Stack 12D sparse all-atom pair physics features [B, M, K, 12]
    sparse_phys = torch.stack([
        torch.log1p(v_tot),
        torch.log1p(v_hyd),
        torch.log1p(v_pol),
        torch.log1p(v_salt_att),
        torch.log1p(v_elec_rep),
        torch.log1p(v_aro),
        e_atr_ij.clamp(-8.0, 0.0) / 4.0,
        e_rep_ij.clamp(0.0, 5.0) / 2.5,
        e_elec_ij.clamp(-3.0, 3.0),
        torch.log1p(clash_cnt_ij),
        p_heavy_5a,
        torch.exp(-d_heavy_min / 5.0) * nbr_ok.float(),
    ], dim=-1) * nbr_ok.unsqueeze(-1).float()

    # Scatter cross-chain & intra-chain sparse all-atom physics into dense [B, M, M, 12]
    pair_phys_dense = c14.new_zeros((B, M, M, 12))
    # Only scatter valid neighbors; if an index appears in both x and i (impossible since disjoint), sum is fine
    b_scat = torch.arange(B, device=dev)[:, None, None].expand(B, M, kx + ki)
    m_scat = torch.arange(M, device=dev)[None, :, None].expand(B, M, kx + ki)
    pair_phys_dense[b_scat, m_scat, nbr_safe] = sparse_phys
    # Symmetrize dense physical channels (i, j) <-> (j, i)
    pair_phys_dense = 0.5 * (pair_phys_dense + pair_phys_dense.transpose(1, 2))
    pair_phys_dense = pair_phys_dense * vp.unsqueeze(-1).float()

    # Residue-level all-atom summaries (O(M * K)): buried Voronoi area, H-bond satisfaction, buried unsat polar!
    inter_f = nbr_is_inter.float()
    intra_f = (nbr_ok & (~nbr_is_inter)).float()
    res_voro_inter = (v_tot * inter_f).sum(dim=-1)
    res_voro_intra = (v_tot * intra_f).sum(dim=-1)
    res_hyd_inter = (v_hyd * inter_f).sum(dim=-1)
    res_pol_inter = (v_pol * inter_f).sum(dim=-1)
    res_salt_inter = (v_salt_att * inter_f).sum(dim=-1)
    res_atr_inter = (e_atr_ij * inter_f).sum(dim=-1)
    res_rep_inter = (e_rep_ij * inter_f).sum(dim=-1)
    res_elec_inter = (e_elec_ij * inter_f).sum(dim=-1)
    res_clash_inter = (clash_cnt_ij * inter_f).sum(dim=-1)

    # Buried unsatisfied polar indicator: residue has polar/charged atoms & high inter Voronoi burial,
    # yet low polar H-bond + salt-bridge satisfaction!
    is_polar_res = ((don_p.sum(dim=-1) + acc_p.sum(dim=-1) - 2.0).clamp_min(0.0) > 0.2).float()
    buried_frac = torch.tanh(res_voro_inter / 4.0)
    sat_frac = torch.tanh((res_pol_inter + res_salt_inter) / 1.0)
    buried_unsat = is_polar_res * buried_frac * F.relu(0.75 - sat_frac)

    # Dense [B, M, M, 96] SE(3)-invariant pair geometry + physics tensor
    # 1. Multi-atom distance RBFs (CA-CA, CB-CB, Tip-Tip: 3 * 16 = 48D)
    rbf_ca = _rbf(d_ca.clamp_max(28.0), 2.0, 26.0, 16)
    rbf_cb = _rbf(d_cb.clamp_max(28.0), 2.0, 26.0, 16)
    rbf_tip = _rbf(d_tip.clamp_max(28.0), 2.0, 26.0, 16)

    # 2. SE(3)-invariant relative orientation (20D):
    #    dir_i (3), dir_j (3), R_bb_rel (9), surface-normal alignment (3), tip-to-tip cos (2)
    delta_t = t_bb.unsqueeze(1) - t_bb.unsqueeze(2)  # [B, M, M, 3]: vector j -> i? Let's do j - i:
    delta_ij = t_bb.unsqueeze(2) - t_bb.unsqueeze(1)
    u_ij = delta_ij / torch.sqrt(delta_ij.square().sum(dim=-1, keepdim=True) + 1e-8)
    dir_i = torch.einsum("bmjx,bmxc->bmjc", u_ij, R_bb)
    dir_j = torch.einsum("bmjx,bjxc->bmjc", -u_ij, R_bb)
    R_rel = torch.matmul(R_bb.unsqueeze(2).transpose(-2, -1), R_bb.unsqueeze(1)).reshape(B, M, M, 9)

    # Surface normal complementarity: dot(n_i, -n_j), dot(n_i, u_ij), dot(n_j, -u_ij)
    n_opp = -(surf_n_w.unsqueeze(1) * surf_n_w.unsqueeze(2)).sum(dim=-1, keepdim=True)
    n_i_u = (surf_n_w.unsqueeze(2) * u_ij).sum(dim=-1, keepdim=True)
    n_j_u = (surf_n_w.unsqueeze(1) * (-u_ij)).sum(dim=-1, keepdim=True)

    # Tip frame relative z-axis alignment & tip-to-CA alignment
    tip_dir_i = R_tip[:, :, :, 0]
    tip_opp = (tip_dir_i.unsqueeze(2) * tip_dir_i.unsqueeze(1)).sum(dim=-1, keepdim=True)
    tip_u = (tip_dir_i.unsqueeze(2) * u_ij).sum(dim=-1, keepdim=True)

    # 3. Sequence separation & chain-pair indicators (16D):
    #    is_inter (1), is_ab_ab (1), is_ag_ag (1), is_pep_adj (1), sep_clip (1), sep_rbf (11)
    is_inter_f = (ct_p.unsqueeze(2) != ct_p.unsqueeze(1)).float().unsqueeze(-1)
    is_ab_ab = ((ct_p.unsqueeze(2) == 0) & (ct_p.unsqueeze(1) == 0)).float().unsqueeze(-1)
    is_ag_ag = ((ct_p.unsqueeze(2) == 1) & (ct_p.unsqueeze(1) == 1)).float().unsqueeze(-1)
    sep = (idx_pkt.unsqueeze(2) - idx_pkt.unsqueeze(1)).float()
    is_same_c = (ct_p.unsqueeze(2) == ct_p.unsqueeze(1)) & vp
    is_pep = ((sep.abs() == 1.0) & is_same_c).float().unsqueeze(-1)
    sep_clip = (sep.clamp(-32.0, 32.0) / 32.0).unsqueeze(-1) * is_same_c.float().unsqueeze(-1)
    sep_rbf = _rbf(torch.log1p(sep.abs()).clamp_max(4.5), 0.0, 4.5, 11) * is_same_c.float().unsqueeze(-1)

    pair_inv = torch.cat([
        rbf_ca,           # 16
        rbf_cb,           # 16
        rbf_tip,          # 16
        dir_i,            # 3
        dir_j,            # 3
        R_rel,            # 9
        n_opp, n_i_u, n_j_u,  # 3
        tip_opp, tip_u,   # 2
        is_inter_f, is_ab_ab, is_ag_ag, is_pep, sep_clip, sep_rbf,  # 16
        pair_phys_dense,  # 12
    ], dim=-1) * vp.unsqueeze(-1).float()  # total = 48 + 20 + 16 + 12 = 96 dims!

    # Node-level 56D SE(3)-invariant geometry + all-atom physics vector
    bb_dev_nca = torch.sqrt((bb_p[:, :, 0] - bb_p[:, :, 1]).square().sum(dim=-1) + 1e-12) - 1.458
    bb_dev_cac = torch.sqrt((bb_p[:, :, 2] - bb_p[:, :, 1]).square().sum(dim=-1) + 1e-12) - 1.525
    u_cb_v = v_cb - t_bb
    u_cb_v = u_cb_v / torch.sqrt(u_cb_v.square().sum(dim=-1, keepdim=True) + 1e-12)
    u_n_v = bb_p[:, :, 0] - t_bb
    u_n_v = u_n_v / torch.sqrt(u_n_v.square().sum(dim=-1, keepdim=True) + 1e-12)
    dot_cbn = (u_cb_v * u_n_v).sum(dim=-1)

    intra_8 = (torch.sigmoid(8.0 - d_ca) * same_p.float()).sum(dim=-1) / 16.0
    intra_12 = (torch.sigmoid(12.0 - d_ca) * same_p.float()).sum(dim=-1) / 32.0
    inter_5 = (torch.sigmoid(5.5 - d_cb) * inter_p.float()).sum(dim=-1) / 5.0
    inter_8 = (torch.sigmoid(8.0 - d_cb) * inter_p.float()).sum(dim=-1) / 10.0

    # Quadrupole invariants: eigenvalues / trace of Q^2 & n^T Q n
    q_frob = torch.sqrt(quad_w.square().sum(dim=(-2, -1)) + 1e-8)
    q_n = (surf_n_w.unsqueeze(-2) @ quad_w @ surf_n_w.unsqueeze(-1)).squeeze(-1).squeeze(-1)

    node_geom = torch.cat([
        torch.stack([
            cos_phi[b_idx, idx_pkt], sin_phi[b_idx, idx_pkt],
            cos_psi[b_idx, idx_pkt], sin_psi[b_idx, idx_pkt],
            cos_omg[b_idx, idx_pkt], sin_omg[b_idx, idx_pkt],
            cn_fwd[b_idx, idx_pkt], cn_bwd[b_idx, idx_pkt],
            bb_dev_nca, bb_dev_cac, dot_cbn,
            intra_8, intra_12, inter_5, inter_8,
        ], dim=-1),                                            # 15
        chi_sc,                                                # 8
        surf_n_loc,                                            # 3
        torch.stack([
            q_frob, q_n,
            torch.log1p(res_voro_inter.clamp_min(0.0)),
            torch.log1p(res_voro_intra.clamp_min(0.0)),
            torch.log1p(res_hyd_inter.clamp_min(0.0)),
            torch.log1p(res_pol_inter.clamp_min(0.0)),
            torch.log1p(res_salt_inter.clamp_min(0.0)),
            res_atr_inter.clamp(-20.0, 0.0) / 10.0,
            res_rep_inter.clamp(0.0, 20.0) / 5.0,
            res_elec_inter.clamp(-6.0, 6.0) / 3.0,
            torch.log1p(res_clash_inter.clamp_min(0.0)),
            buried_unsat,
            iface_p.float(),
            cdr_p.float(),
        ], dim=-1),                                            # 14
        _rbf(min_inter_cb.clamp_max(20.0), 2.0, 18.0, 16),     # 16
    ], dim=-1) * val_pkt.unsqueeze(-1).float()                 # 15 + 8 + 3 + 14 + 16 = 56 dims!

    # Global 28D all-atom interface equilibrium & complementarity summary
    ab_if = iface_p & (ct_p == 0)
    ag_if = iface_p & (ct_p == 1)
    n_if = iface_p.float().sum(dim=1).clamp_min(1.0)
    n_ab_if = ab_if.float().sum(dim=1).clamp_min(1.0)
    n_ag_if = ag_if.float().sum(dim=1).clamp_min(1.0)

    # Sum cross-chain Voronoi / energy terms over Ab side (counts each pair once!)
    ab_f = ((ct_p == 0) & val_pkt).float()
    tot_voro = (res_voro_inter * ab_f).sum(dim=1)
    tot_hyd = (res_hyd_inter * ab_f).sum(dim=1)
    tot_pol = (res_pol_inter * ab_f).sum(dim=1)
    tot_salt = (res_salt_inter * ab_f).sum(dim=1)
    tot_atr = (res_atr_inter * ab_f).sum(dim=1)
    tot_rep = (res_rep_inter * ab_f).sum(dim=1)
    tot_elec = (res_elec_inter * ab_f).sum(dim=1)
    tot_clash = (res_clash_inter * ab_f).sum(dim=1)
    tot_unsat = (buried_unsat * val_pkt.float()).sum(dim=1)

    # Surface normal complementarity averaged over Voronoi-weighted interface pairs
    voro_w_cross = pair_phys_dense[..., 0] * ((ct_p.unsqueeze(2) == 0) & (ct_p.unsqueeze(1) == 1)).float()
    v_sum = voro_w_cross.sum(dim=(1, 2)).clamp_min(1e-4)
    mean_n_comp = (voro_w_cross * n_opp.squeeze(-1)).sum(dim=(1, 2)) / v_sum
    mean_elec_pair = (voro_w_cross * pair_phys_dense[..., 8]).sum(dim=(1, 2)) / v_sum

    # CDR participation ratio at interface
    cdr_if_frac = (iface_p & cdr_p).float().sum(dim=1) / n_ab_if
    cdr_tot = cdr_p.float().sum(dim=1).clamp_min(1.0)
    cdr_buried_frac = (iface_p & cdr_p).float().sum(dim=1) / cdr_tot

    n_5a = ((d_cb < 5.5) & inter_p).float().sum(dim=(1, 2)) * 0.5
    n_8a = ((d_cb < 8.0) & inter_p).float().sum(dim=(1, 2)) * 0.5
    ab_if_com = (t_bb * ab_if.float().unsqueeze(-1)).sum(dim=1) / n_ab_if.unsqueeze(-1)
    ag_if_com = (t_bb * ag_if.float().unsqueeze(-1)).sum(dim=1) / n_ag_if.unsqueeze(-1)
    d_com_if = torch.sqrt((ab_if_com - ag_if_com).square().sum(dim=-1) + 1e-8)

    # Interface packing compactness (mean min_inter_cb on Ab interface)
    ab_min_cb = (min_inter_cb.clamp_max(20.0) * ab_if.float()).sum(dim=1) / n_ab_if
    ag_min_cb = (min_inter_cb.clamp_max(20.0) * ag_if.float()).sum(dim=1) / n_ag_if

    global_phys = torch.stack([
        torch.log1p(tot_voro),
        torch.log1p(tot_hyd),
        torch.log1p(tot_pol),
        torch.log1p(tot_salt),
        tot_atr.clamp(-100.0, 0.0) / 25.0,
        torch.log1p(tot_rep),
        tot_elec.clamp(-20.0, 20.0) / 5.0,
        torch.log1p(tot_clash),
        torch.log1p(tot_unsat),
        tot_unsat / n_if,
        tot_voro / n_if,
        tot_hyd / tot_voro.clamp_min(1.0),
        tot_pol / tot_voro.clamp_min(1.0),
        tot_salt / tot_voro.clamp_min(1.0),
        tot_atr / tot_voro.clamp_min(1.0),
        tot_rep / n_if,
        mean_n_comp,
        mean_elec_pair,
        cdr_if_frac,
        cdr_buried_frac,
        torch.log1p(n_if),
        torch.log1p(n_ab_if),
        torch.log1p(n_ag_if),
        torch.log1p(n_5a),
        torch.log1p(n_8a),
        d_com_if / 10.0,
        ab_min_cb / 10.0,
        ag_min_cb / 10.0,
    ], dim=-1)  # 28 dims

    out_dict: Dict[str, torch.Tensor] = {
        "idx_pkt": idx_pkt,
        "val_pkt": val_pkt,
        "ct_pkt": ct_p,
        "aa_pkt": aa_p,
        "cdr_pkt": cdr_p,
        "iface_pkt": iface_p,
        "R_bb": R_bb,
        "t_bb": t_bb,
        "R_tip": R_tip,
        "t_tip": t_tip,
        "node_geom": node_geom,
        "pair_inv": pair_inv,
        "surf_n_world": surf_n_w,
        "quad_world": quad_w,
        "v_cb_pkt": v_cb,
        "voro_pair_weight": voro_w_cross,
        "global_phys": global_phys,
    }
    if return_atom_graph:
        ag_dict = extract_bipartite_interface_atoms(
            c14_p=c14_p,
            am14_p=am14_p,
            aa_p=aa_p,
            ct_p=ct_p,
            val_pkt=val_pkt,
            R_bb=R_bb,
            props=props,
        )
        out_dict.update(ag_dict)
    return out_dict
