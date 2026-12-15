"""Analytical SE(3)-invariant biophysical potentials for DynEquiScorer.

Provides:
  - `_quintic_switch`: C2-smooth quintic cutoff switch.
  - `_split_lj_pair_energy`: WCA/Rosetta-style Split-LJ attractive dispersion and soft-core repulsion.
  - `reconstruct_backbone_amide_h`: Idealized backbone amide H reconstruction from (C_{i-1}, N_i, CA_i).
  - `_directional_hbond_matrix`: Cross-chain N-H...O=C directional hydrogen-bond energy matrix.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _quintic_switch(r: torch.Tensor, r_on: float, r_cut: float) -> torch.Tensor:
    """C2-smooth switching function: 1 for r <= r_on, 0 with zero 1st/2nd deriv for r >= r_cut."""
    t = ((r - r_on) / max(1e-6, r_cut - r_on)).clamp(0.0, 1.0)
    return 1.0 - t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


def _split_lj_pair_energy(
    d: torch.Tensor,
    r0: float,
    r_rep: float,
    r_on: float,
    r_cut: float,
    k_cushion: float = 0.25,
    k_rep: float = 3.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """WCA/Rosetta-style C1-smooth Split-LJ attractive dispersion + soft-core repulsion.

    Returns `(e_atr <= 0, e_rep >= 0)` per pair:
      - `e_atr`: exact LJ well `((r0/r)^12 - 2*(r0/r)^6) * S(r)` for `r >= r0`, flat `-1.0` for `r < r0`,
                 zero with zero derivative for `r >= r_cut`.
      - `e_rep`: smooth soft-core quadratic wall `k_cushion * relu(r0 - r)^2 + k_rep * relu(r_rep - r)^2`.
    """
    d_safe = d.clamp_min(r0)
    inv_r = r0 / d_safe
    inv_r6 = inv_r * inv_r * inv_r
    inv_r6 = inv_r6 * inv_r6
    v_lj = inv_r6 * inv_r6 - 2.0 * inv_r6  # minimum -1.0 at d == r0, zero derivative at d == r0
    sw = _quintic_switch(d, r_on, r_cut)
    e_atr = torch.where(d < r0, -torch.ones_like(d), v_lj * sw)
    e_atr = torch.where(d < r_cut, e_atr, torch.zeros_like(e_atr))

    e_rep = 0.5 * k_cushion * F.relu(r0 - d).square() + 0.5 * k_rep * F.relu(r_rep - d).square()
    return e_atr, e_rep


def reconstruct_backbone_amide_h(
    coords: torch.Tensor,                      # [B, N, 4, 3] (N, CA, C, O)
    aatype: torch.Tensor,                      # [B, N]
    valid_mask: torch.Tensor,                  # [B, N]
    peptide_bond_mask: Optional[torch.Tensor], # [B, N-1]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruct idealized backbone amide `H_i` from `(C_{i-1}, N_i, CA_i)` (excluding Proline).

    Returns `(h_pos [B, N, 3], h_dir [B, N, 3], has_h [B, N] bool)`.
    """
    B, N, _, _ = coords.shape
    dev = coords.device
    c32 = coords.float()
    n_at = c32[:, :, 0, :]
    ca_at = c32[:, :, 1, :]
    c_at = c32[:, :, 2, :]

    h_pos = n_at.clone()
    h_dir = c32.new_zeros((B, N, 3))
    has_h = torch.zeros((B, N), dtype=torch.bool, device=dev)

    if N > 1:
        if peptide_bond_mask is not None:
            pb_prev = peptide_bond_mask.bool() & valid_mask[:, :-1] & valid_mask[:, 1:]
        else:
            d_cn = torch.sqrt((c_at[:, :-1] - n_at[:, 1:]).square().sum(dim=-1) + 1e-12)
            pb_prev = (d_cn < 2.0) & valid_mask[:, :-1] & valid_mask[:, 1:]
        not_pro = (aatype[:, 1:] != 12) & (aatype[:, 1:] < 22)
        ok = pb_prev & not_pro

        v_nc = c_at[:, :-1] - n_at[:, 1:]
        v_nca = ca_at[:, 1:] - n_at[:, 1:]
        u_nc = v_nc / torch.sqrt(v_nc.square().sum(dim=-1, keepdim=True) + 1e-12).clamp_min(1e-6)
        u_nca = v_nca / torch.sqrt(v_nca.square().sum(dim=-1, keepdim=True) + 1e-12).clamp_min(1e-6)
        bis = -(u_nc + u_nca)
        bis_hat = bis / torch.sqrt(bis.square().sum(dim=-1, keepdim=True) + 1e-12).clamp_min(1e-6)
        h_1 = n_at[:, 1:] + 1.01 * bis_hat

        h_pos = torch.cat([n_at[:, :1], torch.where(ok.unsqueeze(-1), h_1, n_at[:, 1:])], dim=1)
        h_dir = torch.cat([c32.new_zeros((B, 1, 3)), torch.where(ok.unsqueeze(-1), bis_hat, c32.new_zeros((B, N - 1, 3)))], dim=1)
        has_h = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=dev), ok], dim=1)

    return h_pos, h_dir, has_h


def _directional_hbond_matrix(
    n_don: torch.Tensor,    # [na, 3]
    h_don: torch.Tensor,    # [na, 3]
    u_nh: torch.Tensor,     # [na, 3]
    has_h: torch.Tensor,    # [na] bool
    c_acc: torch.Tensor,    # [nb, 3]
    o_acc: torch.Tensor,    # [nb, 3]
    valid_acc: torch.Tensor,# [nb] bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute directional cross-chain N-H...O=C H-bond energy matrix `E_hb [na, nb] <= 0` and `cos_nho [na, nb]`."""
    diff_no = o_acc.unsqueeze(0) - n_don.unsqueeze(1)                         # [na, nb, 3]
    d_no = torch.sqrt(diff_no.square().sum(dim=-1) + 1e-12)                   # [na, nb]

    diff_ho = o_acc.unsqueeze(0) - h_don.unsqueeze(1)                         # [na, nb, 3]
    d_ho = torch.sqrt(diff_ho.square().sum(dim=-1) + 1e-12)
    u_ho = diff_ho / d_ho.clamp_min(1e-6).unsqueeze(-1)                       # H -> O unit vec

    v_co = o_acc - c_acc
    u_co = v_co / torch.sqrt(v_co.square().sum(dim=-1, keepdim=True) + 1e-12).clamp_min(1e-6)

    # Donor linearity: cos(N-H...O) = u_nh . u_ho (ideal = +1.0)
    cos_nho = (u_nh.unsqueeze(1) * u_ho).sum(dim=-1)
    f_don = (F.relu(cos_nho - 0.30) / 0.70).square()

    # Acceptor geometry: cos(C=O...H) = u_co . (-u_ho) (ideal ~ 0.5..1.0)
    cos_coh = (u_co.unsqueeze(0) * (-u_ho)).sum(dim=-1)
    f_acc = (F.relu(cos_coh - 0.15) / 0.85).square()

    # Smooth distance envelope peaking at d_NO = 2.95 A (2.6-3.4 A well, C2-zero at 4.2 A, damped < 2.55 A)
    g_gauss = torch.exp(-0.5 * ((d_no - 2.95) / 0.38).square())
    g_sw = _quintic_switch(d_no, 3.40, 4.20)
    g_anti = torch.sigmoid((d_no - 2.55) / 0.10)
    f_dist = g_gauss * g_sw * g_anti

    mask = (has_h.unsqueeze(1) & valid_acc.unsqueeze(0) & (d_no < 4.20)).float()
    e_hb = -(f_dist * f_don * f_acc) * mask
    return e_hb, cos_nho * mask
