"""EquiPair-QA: All-Atom SE(3)-Invariant Interface Pairformer & Distributional Free-Energy Ranker.

Architecture pillars:
  1. All-atom (atom14) interface representation: smooth Voronoi contact channels, soft-core vdW/H-bond/
     electrostatic potentials, buried unsatisfied polar indicators, surface normals, and side-chain tip frames.
  2. Dual-frame SE(3)-equivariant 2D Pairformer trunk:
       - Pocket Triangle Multiplicative Updates (Outgoing + Incoming) on Z_{ij}
       - Pair-biased Multi-Head Attention + Dual-Frame (Backbone + Side-Chain Tip) Point Attention
       - SO(3) L=1 vector & L=2 traceless quadrupole multipole message passing in local residue frames
  3. Dense distributional geometric posteriors (pDistErr 16-bin, pNatContact 5A/8A, piLDDT 16-bin)
     yielding an analytical expected DockQ-like structural quality Q_analyt + residual heteroscedastic head.
  4. Predictor-agnostic `Structure-Only` mode (`use_cofold_conf=False`) and optional `Confidence-Aware`
     mode (`use_cofold_conf=True`) with modality dropout, plus inference-time Boltzmann basin consensus.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from dhn_jit.geometry.all_atom_voronoi import compute_all_atom_pocket_physics
from dhn_jit.geometry.se3 import apply_se3, kabsch_transform
from dhn_jit.models.equiframe_refiner import RMSNorm, _drop_path

try:
    from torch_geometric.utils import scatter as _pyg_scatter
except Exception:
    _pyg_scatter = None

DIST_ERR_BIN_CENTERS: Tuple[float, ...] = (
    0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 4.5, 5.5,
    7.0, 9.0, 11.0, 13.5, 17.5, 25.0, 40.0, 60.0,
)
DIST_ERR_BIN_EDGES: Tuple[float, ...] = (
    0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0,
    8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 50.0,
)


def _psi_plddt(p: torch.Tensor) -> torch.Tensor:
    """Strictly single-structure monotone calibration expanding high-pLDDT [0.80, 0.94] range."""
    return (-torch.log(1.03 - p.clamp(0.0, 0.99)) + math.log(1.03)) / 3.2


class TriangleMultUpdate(nn.Module):
    """Memory-lean Pocket Triangle Multiplicative Update (Outgoing + Incoming) on Z [B, M, M, D_p]."""

    def __init__(self, d_pair: int, d_tri: int = 48, drop: float = 0.10, drop_path: float = 0.05) -> None:
        super().__init__()
        self.d_tri = int(d_tri)
        self.drop_path = float(drop_path)
        self.norm = RMSNorm(d_pair)

        # Outgoing & Incoming fused projections
        self.proj_ab_out = nn.Linear(d_pair, 4 * d_tri)
        self.proj_ab_in = nn.Linear(d_pair, 4 * d_tri)
        self.gate_out = nn.Linear(d_pair, d_pair)
        self.out_norm_o = RMSNorm(d_tri)
        self.out_norm_i = RMSNorm(d_tri)
        self.out_proj = nn.Linear(2 * d_tri, d_pair)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(d_pair))
        nn.init.zeros_(self.out_proj.bias)
        self.drop = nn.Dropout(drop)
        self.gamma = nn.Parameter(torch.full((d_pair,), 0.2))

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        # z: [B, M, M, D_p], pair_mask: [B, M, M] bool
        B, M, _, _ = z.shape
        pm_f = pair_mask.unsqueeze(-1).float()
        zn = self.norm(z)
        m_scale = torch.sqrt(pair_mask.float().sum(dim=-1).clamp_min(1.0).mean(dim=-1)).view(B, 1, 1, 1)

        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            zf = zn.float()
            a_o, b_o, ga_o, gb_o = self.proj_ab_out(zf).chunk(4, dim=-1)
            a_o = a_o * torch.sigmoid(ga_o) * pm_f
            b_o = b_o * torch.sigmoid(gb_o) * pm_f
            tri_out = torch.einsum("bikd,bjkd->bijd", a_o, b_o) / m_scale
            tri_out = self.out_norm_o(tri_out)

            a_i, b_i, ga_i, gb_i = self.proj_ab_in(zf).chunk(4, dim=-1)
            a_i = a_i * torch.sigmoid(ga_i) * pm_f
            b_i = b_i * torch.sigmoid(gb_i) * pm_f
            tri_in = torch.einsum("bkid,bkjd->bijd", a_i, b_i) / m_scale
            tri_in = self.out_norm_i(tri_in)

            g = torch.sigmoid(self.gate_out(zf))
            upd = self.out_proj(torch.cat([tri_out, tri_in], dim=-1)) * g

        upd = self.drop(upd.to(z.dtype)) * pm_f.to(z.dtype)
        return z + _drop_path(self.gamma * upd, self.drop_path, self.training)


class EquiPairformerBlock(nn.Module):
    """Dual-Frame SE(3)-Equivariant Pairformer Block:
    1. Triangle Multiplicative Update on Z_{ij}
    2. Pair-Biased Multi-Head Attention + Dual-Frame (Backbone + Side-Chain Tip) IPA
    3. SO(3) L=1 vector & L=2 traceless quadrupole local-frame mixing + outer-product Z update
    4. SwiGLU FFNs on single & pair tracks
    """

    def __init__(
        self,
        d_single: int = 256,
        d_pair: int = 128,
        num_heads: int = 8,
        d_tri: int = 48,
        ipa_points: int = 4,
        d_vec: int = 32,
        d_quad: int = 16,
        mlp_ratio: float = 2.0,
        attn_drop: float = 0.10,
        drop: float = 0.15,
        drop_path: float = 0.08,
        use_pairformer_tri: bool = True,
    ) -> None:
        super().__init__()
        assert d_single % num_heads == 0
        self.d_single = int(d_single)
        self.d_pair = int(d_pair)
        self.num_heads = int(num_heads)
        self.head_dim = d_single // num_heads
        self.ipa_points = int(ipa_points)
        self.d_vec = int(d_vec)
        self.d_quad = int(d_quad)
        self.drop_path = float(drop_path)
        self.use_pairformer_tri = bool(use_pairformer_tri)

        if self.use_pairformer_tri:
            self.tri_upd = TriangleMultUpdate(d_pair=d_pair, d_tri=d_tri, drop=drop, drop_path=drop_path)
        else:
            self.tri_upd = None

        self.norm_s1 = RMSNorm(d_single)
        self.norm_z1 = RMSNorm(d_pair)

        self.qkv = nn.Linear(d_single, 3 * d_single)
        self.z_bias = nn.Linear(d_pair, num_heads)
        self.z_val = nn.Linear(d_pair, d_single)

        # Dual-frame IPA (backbone frame + side-chain tip frame)
        n_pts = num_heads * ipa_points * 3
        self.ipa_q_bb = nn.Linear(d_single, n_pts)
        self.ipa_k_bb = nn.Linear(d_single, n_pts)
        self.ipa_v_bb = nn.Linear(d_single, n_pts)
        self.ipa_q_tip = nn.Linear(d_single, n_pts)
        self.ipa_k_tip = nn.Linear(d_single, n_pts)
        self.ipa_v_tip = nn.Linear(d_single, n_pts)
        self.ipa_head_w_bb = nn.Parameter(torch.zeros(num_heads))
        self.ipa_head_w_tip = nn.Parameter(torch.zeros(num_heads))

        in_s_out = d_single + 2 * (num_heads * ipa_points * 4)
        self.s_proj = nn.Linear(in_s_out, d_single)
        nn.init.normal_(self.s_proj.weight, std=0.04 / math.sqrt(d_single))
        nn.init.zeros_(self.s_proj.bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.s_drop = nn.Dropout(drop)
        self.gamma_s1 = nn.Parameter(torch.full((d_single,), 0.2))

        # SO(3) L=1 vector & L=2 traceless quadrupole local-frame mixing
        self.vec_gate = nn.Linear(d_single, d_vec)
        self.vec_mix = nn.Linear(2 * d_vec, d_vec, bias=False)
        self.quad_gate = nn.Linear(d_single, d_quad)
        self.quad_mix = nn.Linear(2 * d_quad, d_quad, bias=False)
        self.multipole_to_s = nn.Linear(d_vec + d_quad, d_single)
        nn.init.normal_(self.multipole_to_s.weight, std=0.02 / math.sqrt(d_single))
        nn.init.zeros_(self.multipole_to_s.bias)

        # Outer-product single + multipole invariant -> pair update
        self.outer_l = nn.Linear(d_single, 24)
        self.outer_r = nn.Linear(d_single, 24)
        self.pair_from_outer = nn.Linear(24 * 24 + d_vec + d_quad, d_pair)
        nn.init.normal_(self.pair_from_outer.weight, std=0.02 / math.sqrt(d_pair))
        nn.init.zeros_(self.pair_from_outer.bias)
        self.gamma_z1 = nn.Parameter(torch.full((d_pair,), 0.2))

        # SwiGLU FFN on single
        self.norm_s2 = RMSNorm(d_single)
        ffn_s = int(d_single * mlp_ratio)
        self.s_ffn_in = nn.Linear(d_single, 2 * ffn_s)
        self.s_ffn_out = nn.Linear(ffn_s, d_single)
        nn.init.normal_(self.s_ffn_out.weight, std=0.04 / math.sqrt(d_single))
        nn.init.zeros_(self.s_ffn_out.bias)
        self.gamma_s2 = nn.Parameter(torch.full((d_single,), 0.2))

        # SwiGLU FFN on pair
        self.norm_z2 = RMSNorm(d_pair)
        ffn_z = int(d_pair * mlp_ratio)
        self.z_ffn_in = nn.Linear(d_pair, 2 * ffn_z)
        self.z_ffn_out = nn.Linear(ffn_z, d_pair)
        nn.init.normal_(self.z_ffn_out.weight, std=0.04 / math.sqrt(d_pair))
        nn.init.zeros_(self.z_ffn_out.bias)
        self.z_drop = nn.Dropout(drop)
        self.gamma_z2 = nn.Parameter(torch.full((d_pair,), 0.2))

    def _attn_and_multipole(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        v_w: torch.Tensor,
        t_w: torch.Tensor,
        val_pkt: torch.Tensor,
        pair_mask: torch.Tensor,
        R_bb: torch.Tensor,
        t_bb: torch.Tensor,
        R_tip: torch.Tensor,
        t_tip: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, _ = s.shape
        H, Dh, P = self.num_heads, self.head_dim, self.ipa_points
        sn = self.norm_s1(s)
        zn = self.norm_z1(z)

        q, k, v = self.qkv(sn).chunk(3, dim=-1)
        q = q.view(B, M, H, Dh)
        k = k.view(B, M, H, Dh)
        v = v.view(B, M, H, Dh)
        logits = torch.einsum("bmhd,bjhd->bmjh", q, k) / math.sqrt(Dh) + self.z_bias(zn)  # [B, M, M, H]

        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            sn32 = sn.float()
            vm_f = val_pkt.unsqueeze(-1).float()

            def _ipa_logits_and_pts(
                q_proj: nn.Linear, k_proj: nn.Linear, v_proj: nn.Linear,
                head_w: nn.Parameter, R_fr: torch.Tensor, t_fr: torch.Tensor,
            ):
                ql = q_proj(sn32).view(B, M, H, P, 3)
                kl = k_proj(sn32).view(B, M, H, P, 3)
                vl = v_proj(sn32).view(B, M, H, P, 3)
                qw = torch.einsum("bmhpc,bmxc->bmhpx", ql, R_fr) + t_fr[:, :, None, None, :]
                kw = torch.einsum("bmhpc,bmxc->bmhpx", kl, R_fr) + t_fr[:, :, None, None, :]
                vw = torch.einsum("bmhpc,bmxc->bmhpx", vl, R_fr) + t_fr[:, :, None, None, :]
                c0 = (t_fr * vm_f).sum(dim=1, keepdim=True) / vm_f.sum(dim=1, keepdim=True).clamp_min(1.0)
                qc = qw - c0[:, :, None, None, :]
                kc = kw - c0[:, :, None, None, :]
                q2 = qc.square().sum(dim=(-1, -2))
                k2 = kc.square().sum(dim=(-1, -2))
                qk = torch.einsum("bmhpc,bjhpc->bmjh", qc, kc)
                d2_sum = (q2.unsqueeze(2) + k2.unsqueeze(1) - 2.0 * qk).clamp_min(0.0)
                w = F.softplus(head_w).view(1, 1, 1, H) * math.sqrt(2.0 / (9.0 * P))
                bias = -0.5 * w * d2_sum
                return bias, vw

            bias_bb, vw_bb = _ipa_logits_and_pts(self.ipa_q_bb, self.ipa_k_bb, self.ipa_v_bb, self.ipa_head_w_bb, R_bb, t_bb)
            bias_tip, vw_tip = _ipa_logits_and_pts(self.ipa_q_tip, self.ipa_k_tip, self.ipa_v_tip, self.ipa_head_w_tip, R_tip, t_tip)
            logits = logits + (bias_bb + bias_tip).to(logits.dtype)

        logits = logits.masked_fill(~pair_mask.unsqueeze(-1), -1e4)
        attn = torch.softmax(logits, dim=2) * val_pkt[:, :, None, None].to(logits.dtype)
        attn_d = self.attn_drop(attn)

        z_att = torch.einsum("bmjh,bmjp->bmhp", attn_d, zn)
        w_zv = self.z_val.weight.to(z_att.dtype).view(H, Dh, self.d_pair)
        z_out = torch.einsum("bmhp,hdp->bmhd", z_att, w_zv)
        if self.z_val.bias is not None:
            b_zv = self.z_val.bias.to(z_att.dtype).view(1, 1, H, Dh)
            z_out = z_out + attn_d.sum(dim=2).unsqueeze(-1) * b_zv
        out_s = (torch.einsum("bmjh,bjhd->bmhd", attn_d, v) + z_out).reshape(B, M, self.d_single)

        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            att32 = attn_d.float()
            def _agg_pts(vw: torch.Tensor, R_fr: torch.Tensor, t_fr: torch.Tensor) -> torch.Tensor:
                pw = torch.einsum("bmjh,bjhpx->bmhpx", att32, vw)
                pl = torch.einsum("bmhpx,bmxc->bmhpc", pw - t_fr[:, :, None, None, :], R_fr)
                pn = torch.sqrt(pl.square().sum(dim=-1, keepdim=True) + 1e-8)
                return torch.cat([pl.reshape(B, M, -1), pn.reshape(B, M, -1)], dim=-1)

            ipa_bb_f = _agg_pts(vw_bb, R_bb, t_bb)
            ipa_tip_f = _agg_pts(vw_tip, R_tip, t_tip)
            out_s_full = torch.cat([out_s.float(), ipa_bb_f, ipa_tip_f], dim=-1)

        s = s + _drop_path(self.gamma_s1 * self.s_drop(self.s_proj(out_s_full.to(s.dtype))), self.drop_path, self.training)

        # SO(3) L=1 vector & L=2 quadrupole local-frame update + invariant feedback
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            att_mean = attn.float().mean(dim=-1)  # [B, M, M]
            v_agg_w = torch.einsum("bmj,bjvc->bmvc", att_mean, v_w)
            v_cat_loc = torch.matmul(torch.cat([v_w, v_agg_w], dim=2), R_bb)          # [B, M, 2*Dv, 3]
            v_upd_loc = torch.einsum("bmvx,dv->bmdx", v_cat_loc, self.vec_mix.weight)
            vg = torch.sigmoid(self.vec_gate(sn32)).unsqueeze(-1)
            v_upd_w = torch.matmul(v_upd_loc * vg, R_bb.transpose(-2, -1))
            v_new = v_w + v_upd_w
            vn = torch.sqrt(v_new.square().sum(dim=-1, keepdim=True) + 1e-8)
            v_w = v_new * (2.0 * torch.tanh(vn / 2.0) / vn) * val_pkt[:, :, None, None].float()

            t_agg_w = torch.einsum("bmj,bjqcd->bmqcd", att_mean, t_w)
            R_bb_u = R_bb.unsqueeze(2)
            R_bb_uT = R_bb_u.transpose(-2, -1)
            t_cat_loc = torch.matmul(torch.matmul(R_bb_uT, torch.cat([t_w, t_agg_w], dim=2)), R_bb_u)
            t_upd_loc = torch.einsum("bmquw,dq->bmduw", t_cat_loc, self.quad_mix.weight)
            qg = torch.sigmoid(self.quad_gate(sn32))[:, :, :, None, None]
            t_upd_w = torch.matmul(torch.matmul(R_bb_u, t_upd_loc * qg), R_bb_uT)
            t_new = t_w + t_upd_w
            t_new = 0.5 * (t_new + t_new.transpose(-2, -1))
            tr = t_new.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1) / 3.0
            t_new = t_new - tr * torch.eye(3, device=s.device)
            tn = torch.sqrt(t_new.square().sum(dim=(-2, -1), keepdim=True) + 1e-8)
            t_w = t_new * (2.0 * torch.tanh(tn / 2.0) / tn) * val_pkt[:, :, None, None, None].float()

            # Single invariant feedback from multipole norms
            v_norm = torch.sqrt(v_w.square().sum(dim=-1) + 1e-8)
            t_norm = torch.sqrt(t_w.square().sum(dim=(-2, -1)) + 1e-8)
            s_mp = self.multipole_to_s(torch.cat([v_norm, t_norm], dim=-1))

            # Pair invariant feedback from exact bilinear outer-product factorization + multipole inner products
            ol = self.outer_l(sn32)  # [B, M, 24]
            orr = self.outer_r(sn32)
            w_full = self.pair_from_outer.weight.float()
            w_op = w_full[:, : 24 * 24].view(self.d_pair, 24, 24)
            w_mp = w_full[:, 24 * 24 :]
            ol_w = torch.einsum("bma,dac->bmdc", ol, w_op)
            z_op = torch.einsum("bmdc,bjc->bmjd", ol_w, orr)
            vv_b = torch.matmul(v_w.permute(0, 2, 1, 3), v_w.permute(0, 2, 3, 1))
            tf = t_w.reshape(B, M, self.d_quad, 9)
            tt_b = torch.matmul(tf.permute(0, 2, 1, 3), tf.permute(0, 2, 3, 1))
            w_v = w_mp[:, : self.d_vec] * 0.25
            w_q = w_mp[:, self.d_vec :] * 0.25
            z_upd = z_op + torch.einsum("bvmj,pv->bmjp", vv_b, w_v) + torch.einsum("bqmj,pq->bmjp", tt_b, w_q)
            if self.pair_from_outer.bias is not None:
                z_upd = z_upd + self.pair_from_outer.bias.float()

        s = s + _drop_path(self.gamma_s1 * s_mp.to(s.dtype), self.drop_path, self.training)
        z = z + _drop_path(self.gamma_z1 * self.z_drop(z_upd.to(z.dtype)), self.drop_path, self.training)
        z = z * pair_mask.unsqueeze(-1).to(z.dtype)
        return s, z, v_w, t_w

    def _ffn_step(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        val_pkt: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_s, v_s = self.s_ffn_in(self.norm_s2(s)).chunk(2, dim=-1)
        s = s + _drop_path(self.gamma_s2 * self.s_drop(self.s_ffn_out(F.silu(g_s) * v_s)), self.drop_path, self.training)
        s = s * val_pkt.unsqueeze(-1).to(s.dtype)

        g_z, v_z = self.z_ffn_in(self.norm_z2(z)).chunk(2, dim=-1)
        z = z + _drop_path(self.gamma_z2 * self.z_drop(self.z_ffn_out(F.silu(g_z) * v_z)), self.drop_path, self.training)
        z = z * pair_mask.unsqueeze(-1).to(z.dtype)
        return s, z

    def forward(
        self,
        s: torch.Tensor,          # [B, M, D_s]
        z: torch.Tensor,          # [B, M, M, D_p]
        v_w: torch.Tensor,        # [B, M, D_v, 3]
        t_w: torch.Tensor,        # [B, M, D_q, 3, 3]
        val_pkt: torch.Tensor,    # [B, M]
        R_bb: torch.Tensor,       # [B, M, 3, 3]
        t_bb: torch.Tensor,       # [B, M, 3]
        R_tip: torch.Tensor,      # [B, M, 3, 3]
        t_tip: torch.Tensor,      # [B, M, 3]
        use_ckpt: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pair_mask = val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)

        if self.tri_upd is not None:
            if use_ckpt:
                z = grad_checkpoint(self.tri_upd, z, pair_mask, use_reentrant=False)
            else:
                z = self.tri_upd(z, pair_mask)

        use_ckpt_heavy = use_ckpt and (s.shape[1] > 240)
        if use_ckpt:
            s, z, v_w, t_w = grad_checkpoint(
                self._attn_and_multipole,
                s, z, v_w, t_w, val_pkt, pair_mask, R_bb, t_bb, R_tip, t_tip,
                use_reentrant=False,
            )
            if use_ckpt_heavy:
                s, z = grad_checkpoint(self._ffn_step, s, z, val_pkt, pair_mask, use_reentrant=False)
            else:
                s, z = self._ffn_step(s, z, val_pkt, pair_mask)
        else:
            s, z, v_w, t_w = self._attn_and_multipole(s, z, v_w, t_w, val_pkt, pair_mask, R_bb, t_bb, R_tip, t_tip)
            s, z = self._ffn_step(s, z, val_pkt, pair_mask)
        return s, z, v_w, t_w


class AllAtomBipartiteInterfaceGNN(nn.Module):
    """Dual-branch (cross-chain Voronoi + internal packing) SE(3)-equivariant all-atom interface GNN.

    Operates directly on up to `N_a` heavy atoms (`Ab + Ag` interface), updating both scalar atom states
    `h` and equivariant 3D virtual relaxation coordinates `x`, and scattering learned atomic features back
    into residue representations `s` as well as producing an interface-level atomic readout.
    """

    def __init__(
        self,
        d_single: int = 256,
        d_atom: int = 128,
        n_layers: int = 4,
        d_edge_in: int = 34,
        n_rbf: int = 16,
        drop: float = 0.12,
    ) -> None:
        super().__init__()
        self.d_atom = int(d_atom)
        self.n_layers = int(n_layers)

        self.slot_emb = nn.Embedding(14, 16)
        self.res_ctx_proj = nn.Linear(d_single, d_atom // 2)
        self.atom_in = nn.Sequential(
            nn.Linear(16 + 12 + (d_atom // 2), d_atom),
            RMSNorm(d_atom),
            nn.SiLU(),
        )

        self.rbf_centers = nn.Parameter(torch.linspace(1.5, 8.5, n_rbf), requires_grad=False)
        self.rbf_width = float((8.5 - 1.5) / max(1, n_rbf))

        def _make_layers() -> nn.ModuleList:
            layers = []
            in_m = 2 * d_atom + n_rbf + d_edge_in
            for _ in range(n_layers):
                layers.append(nn.ModuleDict({
                    "msg": nn.Sequential(
                        nn.Linear(in_m, d_atom),
                        nn.SiLU(),
                        nn.Dropout(drop),
                        nn.Linear(d_atom, d_atom),
                        nn.SiLU(),
                    ),
                    "gate": nn.Sequential(
                        nn.Linear(d_atom, d_atom // 2),
                        nn.SiLU(),
                        nn.Linear(d_atom // 2, 1),
                        nn.Sigmoid(),
                    ),
                    "upd": nn.Linear(d_atom, d_atom),
                    "force": nn.Sequential(
                        nn.Linear(d_atom, 32),
                        nn.SiLU(),
                        nn.Linear(32, 1),
                    ),
                    "norm": RMSNorm(d_atom),
                }))
            return nn.ModuleList(layers)

        self.ext_layers = _make_layers()
        self.int_layers = _make_layers()
        self.ext_alpha = nn.Parameter(torch.zeros(n_layers))
        self.int_alpha = nn.Parameter(torch.zeros(n_layers))
        self.x_scale = 0.08

        self.atom_to_res = nn.Sequential(
            nn.Linear(d_atom, d_single),
            RMSNorm(d_single),
        )
        nn.init.normal_(self.atom_to_res[0].weight, std=0.02)
        nn.init.zeros_(self.atom_to_res[0].bias)

        self.ext_edge_readout = nn.Linear(2 * d_atom + d_edge_in, d_atom)
        self.ab_pool_gate = nn.Linear(d_atom + 1, 1)
        self.ag_pool_gate = nn.Linear(d_atom + 1, 1)

    def _step_branch(
        self,
        layer: nn.ModuleDict,
        h: torch.Tensor,
        x: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_mask: torch.Tensor,
        edge_feat: torch.Tensor,
        update_x: bool,
        alpha: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, Na, _ = h.shape
        K = nbr_idx.shape[-1]
        b_exp = torch.arange(B, device=h.device)[:, None, None]

        hu = h.unsqueeze(2).expand(B, Na, K, self.d_atom)
        hv = h[b_exp, nbr_idx]

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            xu = x.float().unsqueeze(2)
            xv = x.float()[b_exp, nbr_idx]
            r_uv = xu - xv
            d2 = r_uv.square().sum(dim=-1)
            d = torch.sqrt(d2 + 1e-8)
            rbf = torch.exp(-((d.unsqueeze(-1) - self.rbf_centers) / self.rbf_width).square())
            rbf = rbf * nbr_mask.unsqueeze(-1).float()

        m_in = torch.cat([hu, hv, rbf.to(h.dtype), edge_feat.to(h.dtype)], dim=-1)
        m = layer["msg"](m_in)
        g = layer["gate"](m) * nbr_mask.unsqueeze(-1).to(m.dtype)
        m_g = m * g
        agg = m_g.sum(dim=2)
        upd = layer["upd"](agg)
        h_new = layer["norm"](h.to(upd.dtype) + torch.sigmoid(alpha).to(upd.dtype) * upd)

        x_new = x
        if update_x:
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                coeff = layer["force"](m.float()) * self.x_scale * nbr_mask.unsqueeze(-1).float()
                u_uv = r_uv / (d.unsqueeze(-1) + 0.5)
                dx = (coeff * u_uv).sum(dim=2)
                x_new = x.float() + dx

        return h_new, x_new, m_g

    def forward(
        self,
        pkt: Dict[str, torch.Tensor],
        s_ctx: torch.Tensor,          # [B, M, D_s]
        atom_pos: torch.Tensor,       # [B, Na, 3]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(res_delta [B, M, D_s], atom_readout [B, 3*d_atom + 8])`."""
        B, M, _ = s_ctx.shape
        atom_val = pkt["atom_val"].bool()
        atom_ct = pkt["atom_ct"].long()
        atom_res = pkt["atom_res_idx"].long()
        atom_slot = pkt["atom_slot"].long()
        atom_sc = pkt["atom_scalar"].to(s_ctx.dtype)
        bsa = pkt["bsa_atom"].float()

        ext_idx = pkt["ext_idx"].long()
        ext_mask = pkt["ext_mask"].bool()
        ext_ef = pkt["ext_edge_feat"].to(s_ctx.dtype)
        ext_voro = pkt["ext_voro_area"].float()

        int_idx = pkt["int_idx"].long()
        int_mask = pkt["int_mask"].bool()
        int_ef = pkt["int_edge_feat"].to(s_ctx.dtype)

        b_idx = torch.arange(B, device=s_ctx.device).unsqueeze(1)
        ctx_a = F.silu(self.res_ctx_proj(s_ctx))[b_idx, atom_res]
        h0 = self.atom_in(torch.cat([self.slot_emb(atom_slot).to(s_ctx.dtype), atom_sc, ctx_a], dim=-1))
        h0 = h0 * atom_val.unsqueeze(-1).to(h0.dtype)

        # Dual branch: external cross-chain interface (with force displacement) & internal packing
        h_ext = h0
        x_ext = atom_pos.float()
        x0 = x_ext
        h_int = h0
        last_m_ext = None
        for li in range(self.n_layers):
            h_ext, x_ext, m_ext = self._step_branch(
                self.ext_layers[li], h_ext, x_ext, ext_idx, ext_mask, ext_ef,
                update_x=True, alpha=self.ext_alpha[li],
            )
            h_ext = h_ext * atom_val.unsqueeze(-1).to(h_ext.dtype)
            last_m_ext = m_ext

            h_int, _, _ = self._step_branch(
                self.int_layers[li], h_int, x0, int_idx, int_mask, int_ef,
                update_x=False, alpha=self.int_alpha[li],
            )
            h_int = h_int * atom_val.unsqueeze(-1).to(h_int.dtype)

        h_comb = 0.5 * (h_ext + h_int)

        # Scatter BSA-weighted atom states back into pocket residues in float32 (AMP-safe)
        res_atom_sum = torch.zeros((B, M, self.d_atom), device=s_ctx.device, dtype=torch.float32)
        w_scatter = ((0.2 + bsa.clamp_max(2.0)) * atom_val.float()).unsqueeze(-1)
        res_atom_sum.scatter_add_(1, atom_res.unsqueeze(-1).expand(-1, -1, self.d_atom), h_comb.float() * w_scatter)
        w_den = torch.zeros((B, M, 1), device=s_ctx.device, dtype=torch.float32)
        w_den.scatter_add_(1, atom_res.unsqueeze(-1), w_scatter)
        res_atom_mean = (res_atom_sum / w_den.clamp_min(1.0)).to(s_ctx.dtype)
        res_delta = self.atom_to_res(res_atom_mean).to(s_ctx.dtype) * pkt["val_pkt"].unsqueeze(-1).to(s_ctx.dtype)

        # Voronoi-weighted cross-chain edge readout
        b_exp = torch.arange(B, device=s_ctx.device)[:, None, None]
        h_ext_u = h_ext.unsqueeze(2).expand(-1, -1, ext_idx.shape[-1], -1)
        h_ext_v = h_ext[b_exp, ext_idx]
        e_rep = F.silu(self.ext_edge_readout(torch.cat([h_ext_u, h_ext_v, ext_ef], dim=-1)))
        w_e = ((0.05 + ext_voro) * ext_mask.float()).to(e_rep.dtype)
        edge_pool = (e_rep * w_e.unsqueeze(-1)).sum(dim=(1, 2)) / w_e.sum(dim=(1, 2)).clamp_min(1.0).unsqueeze(-1)

        # BSA-weighted Ab and Ag atom attention pooling
        def _pool_chain(c_val: int, gate_proj: nn.Linear) -> torch.Tensor:
            cm = atom_val & (atom_ct == c_val)
            g_in = torch.cat([h_comb, bsa.unsqueeze(-1).to(h_comb.dtype)], dim=-1)
            logits = gate_proj(g_in).squeeze(-1).masked_fill(~cm, -1e4)
            w = (torch.softmax(logits.float(), dim=1) * cm.any(dim=1, keepdim=True).float()).to(h_comb.dtype)
            return (h_comb * w.unsqueeze(-1)).sum(dim=1)

        ab_pool = _pool_chain(0, self.ab_pool_gate)
        ag_pool = _pool_chain(1, self.ag_pool_gate)

        # 8 SE(3)-invariant global atomic BSA, 3rd-atom Voronoi, vdW balance & virtual force scalars
        with torch.amp.autocast(device_type=s_ctx.device.type, enabled=False):
            ab_m = (atom_val & (atom_ct == 0)).float()
            ag_m = (atom_val & (atom_ct == 1)).float()
            bsa_ab = (bsa * ab_m).sum(dim=1)
            bsa_ag = (bsa * ag_m).sum(dim=1)
            bsa_tot = bsa_ab + bsa_ag
            n_if_atoms = ((ext_mask.any(dim=-1)) & atom_val).float().sum(dim=1).clamp_min(1.0)
            voro_tot = (ext_voro * ext_mask.float() * ab_m.unsqueeze(-1)).sum(dim=(1, 2))
            v_den = voro_tot.clamp_min(0.5)
            # ext_edge_feat channels: 17=e_atr, 18=e_rep, 20=v_hb
            e_ef32 = pkt["ext_edge_feat"].float()
            w_cross = ext_mask.float() * ab_m.unsqueeze(-1)
            atr_3 = (e_ef32[..., 17] * w_cross).sum(dim=(1, 2)) / v_den
            rep_3 = (e_ef32[..., 18] * w_cross).sum(dim=(1, 2)) / n_if_atoms
            hb_3 = (e_ef32[..., 20] * w_cross).sum(dim=(1, 2)) / v_den
            f_norm = torch.sqrt((x_ext - x0).square().sum(dim=-1) + 1e-8) * atom_val.float()
            mean_f_norm = f_norm.sum(dim=1) / atom_val.float().sum(dim=1).clamp_min(1.0)
            atom_glob = torch.stack([
                torch.log1p(bsa_ab),
                torch.log1p(bsa_ag),
                bsa_tot / n_if_atoms,
                torch.log1p(voro_tot),
                atr_3.clamp(-4.0, 0.0),
                rep_3.clamp(0.0, 4.0),
                hb_3.clamp(0.0, 4.0),
                mean_f_norm.clamp(0.0, 5.0),
            ], dim=-1)

        readout = torch.cat([edge_pool, ab_pool, ag_pool, atom_glob.to(h_comb.dtype)], dim=-1)
        return res_delta, readout


class EquiPairQARanker(nn.Module):
    """All-Atom SE(3)-Invariant Interface Pairformer + Distributional Geometric Quality & Free-Energy Ranker."""

    def __init__(
        self,
        d_single: int = 256,
        d_pair: int = 128,
        depth: int = 4,
        num_heads: int = 8,
        d_tri: int = 48,
        ipa_points: int = 4,
        d_vec: int = 32,
        d_quad: int = 16,
        max_ab: int = 128,
        max_ag: int = 192,
        k_voro: int = 36,
        esm_dim: int = 1280,
        esm_hidden: int = 128,
        esm_pair_rank: int = 32,
        ab_aa_drop: float = 0.10,
        ag_aa_drop: float = 0.40,
        ab_esm_drop: float = 0.15,
        ag_esm_drop: float = 0.30,
        use_cofold_conf: bool = False,
        conf_modality_drop: float = 0.50,
        use_all_atom_voronoi: bool = True,
        use_dist_heads: bool = True,
        use_pairformer_tri: bool = True,
        use_atomic_iface: bool = False,
        use_split_conf_masks: bool = False,
        strip_monomer_shortcuts: bool = False,
        use_rel_score_head: bool = True,
        use_thermo_prior: bool = False,
        thermo_v23: bool = False,
        esm_bottleneck_dim: int = 0,
        interface_only_pool: bool = False,
        d_atom: int = 128,
        n_atom_layers: int = 4,
        drop: float = 0.15,
        attn_drop: float = 0.10,
        drop_path: float = 0.10,
    ) -> None:
        super().__init__()
        self.d_single = int(d_single)
        self.d_pair = int(d_pair)
        self.max_ab = int(max_ab)
        self.max_ag = int(max_ag)
        self.k_voro = int(k_voro)
        self.ab_aa_drop = float(ab_aa_drop)
        self.ag_aa_drop = float(ag_aa_drop)
        self.ab_esm_drop = float(ab_esm_drop)
        self.ag_esm_drop = float(ag_esm_drop)
        self.use_cofold_conf = bool(use_cofold_conf)
        self.conf_modality_drop = float(conf_modality_drop)
        self.use_all_atom_voronoi = bool(use_all_atom_voronoi)
        self.use_dist_heads = bool(use_dist_heads)
        self.use_atomic_iface = bool(use_atomic_iface)
        self.use_split_conf_masks = bool(use_split_conf_masks)
        self.strip_monomer_shortcuts = bool(strip_monomer_shortcuts)
        self.use_rel_score_head = bool(use_rel_score_head)
        self.use_thermo_prior = bool(use_thermo_prior)
        self.thermo_v23 = bool(thermo_v23)
        self.esm_bottleneck_dim = int(esm_bottleneck_dim)
        self.interface_only_pool = bool(interface_only_pool)

        # Node embeddings (22 AA + 2 chain + 3 subchain + 7 CDR code + 56D all-atom geom/phys = 136D)
        self.aa_embed = nn.Embedding(22, 48)
        self.chain_embed = nn.Embedding(2, 16)
        self.subchain_embed = nn.Embedding(3, 8)
        self.cdr_embed = nn.Embedding(7, 8)
        self.node_in = nn.Sequential(
            nn.Linear(48 + 16 + 8 + 8 + 56, d_single),
            RMSNorm(d_single),
            nn.SiLU(),
            nn.Dropout(drop),
        )

        # Frozen ESM-2 projection + low-rank cross-chain sequence compatibility interaction
        self.esm_dim = int(esm_dim)
        if self.esm_bottleneck_dim > 0:
            self.esm_node_proj = nn.Sequential(
                nn.LayerNorm(esm_dim),
                nn.Dropout(0.40),
                nn.Linear(esm_dim, self.esm_bottleneck_dim),
                nn.Tanh(),
                nn.Linear(self.esm_bottleneck_dim, d_single),
            )
            esm_hid_dim = self.esm_bottleneck_dim
            esm_pr = min(16, esm_pair_rank)
        else:
            self.esm_node_proj = nn.Sequential(
                nn.LayerNorm(esm_dim),
                nn.Linear(esm_dim, esm_hidden),
                RMSNorm(esm_hidden),
                nn.SiLU(),
                nn.Linear(esm_hidden, d_single),
            )
            esm_hid_dim = esm_hidden
            esm_pr = esm_pair_rank
        nn.init.normal_(self.esm_node_proj[-1].weight, std=0.02)
        nn.init.zeros_(self.esm_node_proj[-1].bias)

        self.esm_ab_u = nn.Linear(esm_hid_dim, esm_pr, bias=False)
        self.esm_ag_v = nn.Linear(esm_hid_dim, esm_pr, bias=False)
        self.esm_pair_proj = nn.Linear(esm_pr, d_pair)
        nn.init.normal_(self.esm_pair_proj.weight, std=0.02)
        nn.init.zeros_(self.esm_pair_proj.bias)

        # Pair input: 96D geometry+Voronoi invariants
        self.pair_in = nn.Sequential(
            nn.Linear(96, d_pair),
            RMSNorm(d_pair),
            nn.SiLU(),
            nn.Linear(d_pair, d_pair),
            RMSNorm(d_pair),
        )

        # Optional co-folding confidence fusion (0 parameters when use_cofold_conf=False)
        if self.use_cofold_conf:
            if self.use_split_conf_masks:
                self.conf_node_in = nn.Sequential(
                    nn.Linear(6, d_single // 2),
                    nn.SiLU(),
                    nn.Linear(d_single // 2, d_single),
                )
                self.conf_pair_in = nn.Sequential(
                    nn.Linear(7, d_pair // 2),
                    nn.SiLU(),
                    nn.Linear(d_pair // 2, d_pair),
                )
                self.conf_glob_in = nn.Sequential(
                    nn.Linear(12, 48),
                    nn.SiLU(),
                    nn.Linear(48, d_single),
                )
            else:
                self.conf_node_in = nn.Sequential(
                    nn.Linear(4, d_single // 2),
                    nn.SiLU(),
                    nn.Linear(d_single // 2, d_single),
                )
                self.conf_pair_in = nn.Sequential(
                    nn.Linear(5, d_pair // 2),
                    nn.SiLU(),
                    nn.Linear(d_pair // 2, d_pair),
                )
                self.conf_glob_in = nn.Sequential(
                    nn.Linear(4, 32),
                    nn.SiLU(),
                    nn.Linear(32, d_single),
                )
            for m in (self.conf_node_in[-1], self.conf_pair_in[-1], self.conf_glob_in[-1]):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        else:
            self.conf_node_in = None
            self.conf_pair_in = None
            self.conf_glob_in = None

        if self.use_atomic_iface:
            self.atom_gnn = AllAtomBipartiteInterfaceGNN(
                d_single=d_single,
                d_atom=d_atom,
                n_layers=n_atom_layers,
                d_edge_in=34,
                n_rbf=16,
                drop=min(0.15, drop),
            )
            d_atom_rep = 3 * int(d_atom) + 8
        else:
            self.atom_gnn = None
            d_atom_rep = 0

        # Initial multipole projections from surface normal & quadrupole
        self.vec_init = nn.Linear(2, d_vec, bias=False)   # [surf_n, tip_dir]
        self.quad_init = nn.Linear(1, d_quad, bias=False) # [quad_w]

        self.blocks = nn.ModuleList([
            EquiPairformerBlock(
                d_single=d_single,
                d_pair=d_pair,
                num_heads=num_heads,
                d_tri=d_tri,
                ipa_points=ipa_points,
                d_vec=d_vec,
                d_quad=d_quad,
                mlp_ratio=2.0,
                attn_drop=attn_drop,
                drop=drop,
                drop_path=drop_path * (i / max(1, depth - 1)),
                use_pairformer_tri=use_pairformer_tri,
            )
            for i in range(depth)
        ])

        self.norm_s_out = RMSNorm(d_single)
        self.norm_z_out = RMSNorm(d_pair)

        # Dense distributional heads
        self.dist_err_head = nn.Sequential(
            nn.Linear(d_pair, d_pair),
            nn.SiLU(),
            nn.Linear(d_pair, 16),
        )
        self.nat_contact_head = nn.Sequential(
            nn.Linear(d_pair, d_pair // 2),
            nn.SiLU(),
            nn.Linear(d_pair // 2, 2),
        )
        self.ilddt_head = nn.Sequential(
            nn.Linear(d_single, d_single // 2),
            nn.SiLU(),
            nn.Linear(d_single // 2, 16),
        )

        # Voronoi-weighted cross-chain pair pooling & 4-region single attention pooling
        self.pair_pool_gate = nn.Linear(d_pair, 2)
        self.single_pool_attn = nn.Linear(d_single, 4)  # CDR, Ab-Iface, Ag-Iface, Full-Pocket
        self.g_proj = nn.Sequential(
            nn.Linear(28, d_single),
            RMSNorm(d_single),
            nn.SiLU(),
            nn.Dropout(drop),
        )

        d_rep = 2 * d_pair + 5 * d_single + (1 if self.use_dist_heads else 0) * 3 + d_atom_rep
        self.score_head = nn.Sequential(
            nn.Linear(d_rep, d_single),
            RMSNorm(d_single),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_single, 2),  # mu_res (or direct score), log_sigma_q
        )
        self.aux_head = nn.Sequential(
            nn.Linear(d_rep, d_single // 2),
            nn.SiLU(),
            nn.Linear(d_single // 2, 2),  # pred_dockq_f1, pred_irmsd
        )
        if self.use_rel_score_head:
            self.rel_score_head = nn.Sequential(
                nn.Linear(d_rep, d_single // 2, bias=False),
                nn.Tanh(),
                nn.Linear(d_single // 2, 1, bias=False),
            )
            nn.init.normal_(self.rel_score_head[-1].weight, std=0.02)
            self.phys_skip = None
            self.fnat_head = None
        else:
            self.rel_score_head = None
            self.phys_skip = nn.Linear(28, 1)
            nn.init.normal_(self.phys_skip.weight, std=0.01)
            nn.init.zeros_(self.phys_skip.bias)
            self.fnat_head = nn.Sequential(
                nn.Linear(d_rep, d_single // 2),
                nn.SiLU(),
                nn.Linear(d_single // 2, 1),
            )

        if self.use_thermo_prior:
            if self.thermo_v23:
                self.thermo_phys_raw = nn.Parameter(
                    torch.log(torch.expm1(torch.tensor([0.12, 0.08, 0.12, 0.14, 0.10, 0.12, 0.12], dtype=torch.float32)))
                )
                self.thermo_bias = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
                self.deep_gate_logit = nn.Parameter(torch.tensor(0.50, dtype=torch.float32))
                if self.use_cofold_conf and self.use_split_conf_masks:
                    self.thermo_conf_raw = nn.Parameter(
                        torch.log(torch.expm1(torch.tensor([0.65, 0.55, 0.70, 0.90], dtype=torch.float32)))
                    )
                else:
                    self.thermo_conf_raw = None
            else:
                self.thermo_phys_raw = nn.Parameter(
                    torch.log(torch.expm1(torch.tensor([0.22, 0.16, 0.14, 0.14, 0.10, 0.16, 0.14], dtype=torch.float32)))
                )
                self.thermo_bias = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
                self.deep_gate_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
                if self.use_cofold_conf and self.use_split_conf_masks:
                    self.thermo_conf_raw = nn.Parameter(
                        torch.log(torch.expm1(torch.tensor([0.55, 0.45, 0.55, 0.85], dtype=torch.float32)))
                    )
                else:
                    self.thermo_conf_raw = None
        else:
            self.thermo_phys_raw = None
            self.thermo_bias = None
            self.deep_gate_logit = None
            self.thermo_conf_raw = None

        self.register_buffer("dist_bin_centers", torch.tensor(DIST_ERR_BIN_CENTERS, dtype=torch.float32), persistent=False)
        self.register_buffer("ilddt_bin_centers", torch.linspace(0.03125, 0.96875, 16, dtype=torch.float32), persistent=False)

    @staticmethod
    def _sample_random_so3(B: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        a = torch.randn((B, 3, 3), device=device, dtype=torch.float32)
        q, r = torch.linalg.qr(a)
        diag_sign = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
        diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
        q = q * diag_sign.unsqueeze(-2)
        det = torch.det(q)
        flip = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
        q = q * torch.stack([flip, torch.ones_like(flip), torch.ones_like(flip)], dim=-1).unsqueeze(-2)
        return q.to(dtype)

    @torch.no_grad()
    def precompute_pocket_tensors(
        self,
        coords14: torch.Tensor,
        atom14_mask: torch.Tensor,
        aatype: torch.Tensor,
        chain_type: torch.Tensor,
        cdr_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        peptide_bond_mask: Optional[torch.Tensor] = None,
        subchain_type: Optional[torch.Tensor] = None,
        cdr_code: Optional[torch.Tensor] = None,
        cofold_conf: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Extract strictly deterministic pocket geometry/physics tensors for O(M) cached training."""
        B = coords14.shape[0]
        dev = coords14.device

        if not self.use_all_atom_voronoi:
            am14_in = atom14_mask.clone()
            am14_in[:, :, 4:] = False
            c14_in = coords14.clone()
            c14_in[:, :, 4:, :] = 0.0
        else:
            am14_in = atom14_mask
            c14_in = coords14

        phys = compute_all_atom_pocket_physics(
            coords14=c14_in,
            atom14_mask=am14_in,
            aatype=aatype,
            chain_type=chain_type,
            cdr_mask=cdr_mask,
            valid_mask=valid_mask,
            peptide_bond_mask=peptide_bond_mask,
            max_ab=self.max_ab,
            max_ag=self.max_ag,
            k_voro=self.k_voro,
            return_atom_graph=self.use_atomic_iface,
        )

        idx_pkt = phys["idx_pkt"]
        val_pkt = phys["val_pkt"]
        ct_p = phys["ct_pkt"]
        cdr_p = phys["cdr_pkt"]
        M = idx_pkt.shape[1]
        b_idx = torch.arange(B, device=dev).unsqueeze(1)

        if not self.use_all_atom_voronoi:
            pair_inv = phys["pair_inv"].clone()
            pair_inv[..., 84:94] = 0.0
            pair_inv[..., 95] = 0.0
            node_geom = phys["node_geom"].clone()
            node_geom[..., 15:23] = 0.0
            node_geom[..., 28:38] = 0.0
            global_phys = phys["global_phys"].clone()
            global_phys[..., :18] = 0.0
        else:
            pair_inv = phys["pair_inv"]
            node_geom = phys["node_geom"]
            global_phys = phys["global_phys"]

        sub_p = subchain_type[b_idx, idx_pkt].long().clamp(0, 2) if subchain_type is not None else torch.where(ct_p == 1, 2, 0)
        cdrc_p = cdr_code[b_idx, idx_pkt].long().clamp(0, 6) if cdr_code is not None else cdr_p.long()

        pkt: Dict[str, torch.Tensor] = {
            "idx_pkt": idx_pkt,
            "val_pkt": val_pkt,
            "ct_pkt": ct_p,
            "aa_pkt": phys["aa_pkt"],
            "cdr_pkt": cdr_p,
            "iface_pkt": phys["iface_pkt"],
            "sub_pkt": sub_p,
            "cdrc_pkt": cdrc_p,
            "R_bb": phys["R_bb"],
            "t_bb": phys["t_bb"],
            "R_tip": phys["R_tip"],
            "t_tip": phys["t_tip"],
            "node_geom": node_geom,
            "pair_inv": pair_inv,
            "surf_n_world": phys["surf_n_world"],
            "quad_world": phys["quad_world"],
            "voro_pair_weight": phys["voro_pair_weight"],
            "global_phys": global_phys,
        }
        if self.use_atomic_iface:
            for ak in (
                "atom_pos", "atom_val", "atom_ct", "atom_res_idx", "atom_slot", "atom_aa",
                "atom_scalar", "bsa_atom", "ext_idx", "ext_mask", "ext_edge_feat",
                "ext_voro_area", "int_idx", "int_mask", "int_edge_feat",
            ):
                pkt[ak] = phys[ak]

        if cofold_conf is not None:
            b2 = torch.arange(B, device=dev)[:, None, None]
            has_c = cofold_conf.get("has_conf", torch.ones((B,), dtype=torch.bool, device=dev)).bool()
            pkt["conf_has"] = has_c
            pkt["conf_has_plddt"] = cofold_conf.get("has_plddt", has_c).bool()
            pkt["conf_has_pae"] = cofold_conf.get("has_pae", has_c).bool()
            pkt["conf_has_iptm"] = cofold_conf.get("has_iptm", has_c).bool()
            pkt["conf_iptm"] = cofold_conf.get("iptm", torch.zeros((B,), device=dev)).float()
            pkt["conf_ptm"] = cofold_conf.get("ptm", torch.zeros((B,), device=dev)).float()
            if "plddt" in cofold_conf and cofold_conf["plddt"] is not None:
                pl_full = cofold_conf["plddt"].float()
                vm_f = valid_mask.float()
                pkt["conf_plddt_pkt"] = pl_full[b_idx, idx_pkt]
                pkt["conf_plddt_mean"] = (pl_full * vm_f).sum(dim=1) / vm_f.sum(dim=1).clamp_min(1.0)
            if "pae" in cofold_conf and cofold_conf["pae"] is not None:
                pkt["conf_pae_pkt"] = cofold_conf["pae"].float()[b2, idx_pkt.unsqueeze(2), idx_pkt.unsqueeze(1)]
            elif "pae_u8" in cofold_conf and cofold_conf["pae_u8"] is not None:
                pkt["conf_pae_pkt"] = cofold_conf["pae_u8"][b2, idx_pkt.unsqueeze(2), idx_pkt.unsqueeze(1)].float() / 8.0
            if "contact_prob" in cofold_conf and cofold_conf["contact_prob"] is not None:
                pkt["conf_cp_pkt"] = cofold_conf["contact_prob"].float()[b2, idx_pkt.unsqueeze(2), idx_pkt.unsqueeze(1)]
            elif "cp_u8" in cofold_conf and cofold_conf["cp_u8"] is not None:
                pkt["conf_cp_pkt"] = cofold_conf["cp_u8"][b2, idx_pkt.unsqueeze(2), idx_pkt.unsqueeze(1)].float() / 255.0

        return pkt

    def forward_from_pocket(
        self,
        pkt: Dict[str, torch.Tensor],
        esm_feat: Optional[torch.Tensor] = None,
        esm_pkt: Optional[torch.Tensor] = None,
        cofold_conf: Optional[Dict[str, torch.Tensor]] = None,
        augment_se3: bool = False,
        pool_slices: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Dict[str, torch.Tensor]:
        idx_pkt = pkt["idx_pkt"]
        val_pkt = pkt["val_pkt"].bool()
        ct_p = pkt["ct_pkt"].long()
        aa_p = pkt["aa_pkt"].long()
        cdr_p = pkt["cdr_pkt"].bool()
        if_p = pkt["iface_pkt"].bool()
        sub_p = pkt["sub_pkt"].long()
        cdrc_p = pkt["cdrc_pkt"].long()
        B, M = idx_pkt.shape
        dev = idx_pkt.device
        b_idx = torch.arange(B, device=dev).unsqueeze(1)

        node_geom = pkt["node_geom"].float()
        pair_inv = pkt["pair_inv"].float()
        global_phys = pkt["global_phys"].float()
        voro_pair_weight = pkt["voro_pair_weight"].float()

        R_bb = pkt["R_bb"].float()
        t_bb = pkt["t_bb"].float()
        R_tip = pkt["R_tip"].float()
        t_tip = pkt["t_tip"].float()
        surf_n_world = pkt["surf_n_world"].float()
        quad_world = pkt["quad_world"].float()
        atom_pos_w = pkt["atom_pos"].float() if self.use_atomic_iface else None

        if augment_se3:
            R_aug = self._sample_random_so3(B, dev, torch.float32)
            t_aug = torch.randn((B, 3), device=dev, dtype=torch.float32) * 10.0
            t_bb = torch.einsum("bxy,bmy->bmx", R_aug, t_bb) + t_aug[:, None, :]
            t_tip = torch.einsum("bxy,bmy->bmx", R_aug, t_tip) + t_aug[:, None, :]
            R_bb = torch.einsum("bxy,bmyz->bmxz", R_aug, R_bb)
            R_tip = torch.einsum("bxy,bmyz->bmxz", R_aug, R_tip)
            surf_n_world = torch.einsum("bxy,bmy->bmx", R_aug, surf_n_world)
            quad_world = torch.einsum("bux,bmxy,bvy->bmuv", R_aug, quad_world, R_aug)
            if atom_pos_w is not None:
                atom_pos_w = (torch.einsum("bxy,bay->bax", R_aug, atom_pos_w) + t_aug[:, None, :]) * pkt["atom_val"].unsqueeze(-1).float()

        if not self.use_all_atom_voronoi:
            pair_inv = pair_inv.clone()
            pair_inv[..., 84:94] = 0.0
            pair_inv[..., 95] = 0.0
            node_geom = node_geom.clone()
            node_geom[..., 15:23] = 0.0
            node_geom[..., 28:38] = 0.0
            global_phys = global_phys.clone()
            global_phys[..., :18] = 0.0

        if self.strip_monomer_shortcuts:
            # Strip crystal-vs-AF3 intra-chain backbone dihedral/bond/packing shortcuts
            node_geom = node_geom.clone()
            node_geom[..., :13] = 0.0
            node_geom[..., 29] = 0.0
            intra_mask = (ct_p.unsqueeze(2) == ct_p.unsqueeze(1)).unsqueeze(-1)
            pair_inv = pair_inv.clone()
            pair_inv[..., 84:] = torch.where(intra_mask, torch.zeros_like(pair_inv[..., 84:]), pair_inv[..., 84:])

        # Asymmetric Ab/Ag amino acid dropout during training to block antigen memorization
        aa_in = aa_p.clone()
        if self.training:
            drop_p = torch.where(ct_p == 1, self.ag_aa_drop, self.ab_aa_drop)
            aa_drop_m = (torch.rand((B, M), device=dev) < drop_p) & val_pkt
            aa_in = torch.where(aa_drop_m, torch.full_like(aa_in, 20), aa_in)

        s_raw = torch.cat([
            self.aa_embed(aa_in),
            self.chain_embed(ct_p),
            self.subchain_embed(sub_p),
            self.cdr_embed(cdrc_p),
            node_geom,
        ], dim=-1)
        use_ckpt = self.training and torch.is_grad_enabled()
        use_ckpt_heavy = use_ckpt and (M > 240)
        s = self.node_in(s_raw) * val_pkt.unsqueeze(-1).float()
        z_raw = grad_checkpoint(self.pair_in, pair_inv, use_reentrant=False) if use_ckpt_heavy else self.pair_in(pair_inv)
        z = z_raw * (val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)).unsqueeze(-1).float()

        # ESM-2 sequence features with asymmetric dropout
        if esm_pkt is not None or esm_feat is not None:
            if esm_pkt is not None:
                esm_p = esm_pkt.float()
            else:
                assert esm_feat is not None
                ef_src = esm_feat.expand(B, -1, -1) if (esm_feat.shape[0] == 1 and B > 1) else esm_feat
                esm_p = ef_src[b_idx, idx_pkt].float()
            if self.training:
                e_drop_p = torch.where(ct_p == 1, self.ag_esm_drop, self.ab_esm_drop)
                e_keep = (torch.rand((B, M), device=dev) >= e_drop_p) & val_pkt
            else:
                e_keep = val_pkt
            esm_p = esm_p * e_keep.unsqueeze(-1).float()

            if self.esm_bottleneck_dim > 0:
                esm_hid = self.esm_node_proj[:4](esm_p)
                s = s + self.esm_node_proj[4](esm_hid) * val_pkt.unsqueeze(-1).float()
            else:
                esm_ln = self.esm_node_proj[0](esm_p)
                esm_hid = F.silu(self.esm_node_proj[2](self.esm_node_proj[1](esm_ln)))
                s = s + self.esm_node_proj[4](esm_hid) * val_pkt.unsqueeze(-1).float()

            u_ab = self.esm_ab_u(esm_hid)
            v_ag = self.esm_ag_v(esm_hid)
            cross_ab_ag_e = (ct_p.unsqueeze(2) == 0) & (ct_p.unsqueeze(1) == 1)
            cross_ag_ab_e = (ct_p.unsqueeze(2) == 1) & (ct_p.unsqueeze(1) == 0)
            uv = (u_ab.unsqueeze(2) * v_ag.unsqueeze(1)) * cross_ab_ag_e.unsqueeze(-1).float() + (
                v_ag.unsqueeze(2) * u_ab.unsqueeze(1)
            ) * cross_ag_ab_e.unsqueeze(-1).float()
            z = z + self.esm_pair_proj(uv) * (cross_ab_ag_e | cross_ag_ab_e).unsqueeze(-1).float()

        # Optional co-folding confidence conditioning (AF3 / Boltz / split-modality)
        conf_glob_feat = None
        thermo_conf_terms = None
        has_pkt_conf = ("conf_has" in pkt) or (cofold_conf is not None)
        if self.use_cofold_conf and self.conf_node_in is not None and has_pkt_conf:
            if "conf_has" in pkt:
                has_c = pkt["conf_has"].bool()
                has_pl = pkt.get("conf_has_plddt", has_c).bool()
                has_pae = pkt.get("conf_has_pae", has_c).bool()
                has_ip = pkt.get("conf_has_iptm", has_c).bool()
                iptm_src = pkt.get("conf_iptm", torch.zeros((B,), device=dev))
                ptm_src = pkt.get("conf_ptm", torch.zeros((B,), device=dev))
                pl_src = pkt.get("conf_plddt_pkt")
                pl_mean_src = pkt.get("conf_plddt_mean")
                pae_src = pkt.get("conf_pae_pkt")
                cp_src = pkt.get("conf_cp_pkt")
            else:
                assert cofold_conf is not None
                b2 = torch.arange(B, device=dev)[:, None, None]
                has_c = cofold_conf.get("has_conf", torch.ones((B,), dtype=torch.bool, device=dev)).bool()
                has_pl = cofold_conf.get("has_plddt", has_c).bool()
                has_pae = cofold_conf.get("has_pae", has_c).bool()
                has_ip = cofold_conf.get("has_iptm", has_c).bool()
                iptm_src = cofold_conf.get("iptm", torch.zeros((B,), device=dev))
                ptm_src = cofold_conf.get("ptm", torch.zeros((B,), device=dev))
                pl_src = cofold_conf["plddt"][b_idx, idx_pkt] if cofold_conf.get("plddt") is not None else None
                pl_mean_src = cofold_conf["plddt"].float().mean(dim=1) if cofold_conf.get("plddt") is not None else None
                pae_src = (
                    cofold_conf["pae"][b2, idx_pkt.unsqueeze(2), idx_pkt.unsqueeze(1)]
                    if cofold_conf.get("pae") is not None
                    else (
                        cofold_conf["pae_u8"][b2, idx_pkt.unsqueeze(2), idx_pkt.unsqueeze(1)].float() / 8.0
                        if cofold_conf.get("pae_u8") is not None
                        else None
                    )
                )
                cp_src = (
                    cofold_conf["contact_prob"][b2, idx_pkt.unsqueeze(2), idx_pkt.unsqueeze(1)]
                    if cofold_conf.get("contact_prob") is not None
                    else (
                        cofold_conf["cp_u8"][b2, idx_pkt.unsqueeze(2), idx_pkt.unsqueeze(1)].float() / 255.0
                        if cofold_conf.get("cp_u8") is not None
                        else None
                    )
                )

            if self.use_split_conf_masks:
                if self.training:
                    slices_use = pool_slices if (pool_slices is not None and len(pool_slices) > 0) else [(i, i + 1) for i in range(B)]
                    m_pl = torch.zeros((B,), dtype=torch.bool, device=dev)
                    m_pae = torch.zeros((B,), dtype=torch.bool, device=dev)
                    m_ip = torch.zeros((B,), dtype=torch.bool, device=dev)
                    for s0, s1 in slices_use:
                        u = float(torch.rand((), device=dev).item())
                        p_pl_lim = 0.68 if self.thermo_v23 else 0.65
                        if u < 0.30:
                            pass  # pure structure-only regime
                        elif u < p_pl_lim:
                            m_pl[s0:s1] = True  # B-factor pLDDT-only regime (matches DR60)
                        else:
                            m_pl[s0:s1] = True
                            m_pae[s0:s1] = True
                            m_ip[s0:s1] = True  # full AF3 regime
                    has_pl = has_pl & m_pl & (pl_src is not None)
                    has_pae = has_pae & m_pae & (pae_src is not None)
                    has_ip = has_ip & m_ip
                else:
                    has_pl = has_pl & (pl_src is not None)
                    has_pae = has_pae & (pae_src is not None)

                hc_pl = has_pl.float()
                hc_pae = has_pae.float()
                hc_ip = has_ip.float()
                any_c = (has_pl | has_pae | has_ip).float()

                pl_p = (pl_src.float() / 100.0).clamp(0.0, 1.0) * hc_pl[:, None] if pl_src is not None else torch.zeros((B, M), device=dev)
                if_m_f = (if_p & val_pkt).float()
                pl_if_mean = ((pl_p * if_m_f).sum(dim=1, keepdim=True) / if_m_f.sum(dim=1, keepdim=True).clamp_min(1.0)) * hc_pl[:, None]
                iptm_b = iptm_src.float().clamp(0.0, 1.0) * hc_ip
                ptm_b = ptm_src.float().clamp(0.0, 1.0) * hc_ip
                c_node_in = torch.stack([
                    pl_p,
                    pl_p.square(),
                    (pl_p - pl_if_mean) * hc_pl[:, None],
                    hc_pl.unsqueeze(1).expand(B, M),
                    iptm_b.unsqueeze(1).expand(B, M),
                    hc_ip.unsqueeze(1).expand(B, M),
                ], dim=-1)
                s = s + self.conf_node_in(c_node_in) * ((has_pl | has_ip).float()[:, None, None]) * val_pkt.unsqueeze(-1).float()

                if pae_src is not None:
                    pae_sym = 0.5 * (pae_src.float() + pae_src.float().transpose(1, 2))
                    pae_norm = (pae_sym / 31.75).clamp(0.0, 1.0) * hc_pae[:, None, None]
                    pae_lor = (1.0 / (1.0 + (pae_sym / 4.0).square())) * hc_pae[:, None, None]
                else:
                    pae_norm = torch.zeros((B, M, M), device=dev)
                    pae_lor = torch.zeros((B, M, M), device=dev)
                cp_p = (cp_src.float().clamp(0.0, 1.0) * hc_pae[:, None, None]) if cp_src is not None else torch.zeros((B, M, M), device=dev)
                inter_b = (ct_p.unsqueeze(2) != ct_p.unsqueeze(1)) & (val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1))
                pl_pair_inter = (pl_p.unsqueeze(2) * pl_p.unsqueeze(1)) * inter_b.float() * hc_pl[:, None, None]
                pae_lor_cent = torch.zeros_like(pae_lor)
                if pool_slices is not None:
                    for s0, s1 in pool_slices:
                        if s1 - s0 >= 2 and bool(has_pae[s0:s1].all()):
                            sub_pl_pae = pae_lor[s0:s1]
                            pae_lor_cent[s0:s1] = (sub_pl_pae - sub_pl_pae.mean(dim=0, keepdim=True)) * inter_b[s0:s1].float()
                c_pair_in = torch.stack([
                    pae_norm,
                    pae_lor,
                    pae_lor_cent,
                    cp_p,
                    pl_pair_inter,
                    hc_pae[:, None, None].expand(B, M, M),
                    hc_pl[:, None, None].expand(B, M, M),
                ], dim=-1)
                pm = (val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)).unsqueeze(-1).float()
                z = z + self.conf_pair_in(c_pair_in) * ((has_pl | has_pae).float()[:, None, None, None]) * pm

                v_w_sum = voro_pair_weight.sum(dim=(1, 2)).clamp_min(1e-3)
                node_voro_w = (voro_pair_weight.sum(dim=2) + voro_pair_weight.sum(dim=1)) * val_pkt.float()
                pl_voro_if = ((pl_p * node_voro_w).sum(dim=1) / node_voro_w.sum(dim=1).clamp_min(1e-3)) * hc_pl
                cdr_m_f = (cdr_p & val_pkt).float()
                ag_if_f = (if_p & (ct_p == 1) & val_pkt).float()
                pl_cdr = ((pl_p * cdr_m_f).sum(dim=1) / cdr_m_f.sum(dim=1).clamp_min(1.0)) * hc_pl
                pl_ag_if = ((pl_p * ag_if_f).sum(dim=1) / ag_if_f.sum(dim=1).clamp_min(1.0)) * hc_pl
                pl_all_m = ((pl_p * val_pkt.float()).sum(dim=1) / val_pkt.float().sum(dim=1).clamp_min(1.0)) * hc_pl
                pl_if_delta = (pl_voro_if - pl_all_m) * hc_pl
                voro_pae_lor = ((voro_pair_weight * pae_lor).sum(dim=(1, 2)) / v_w_sum) * hc_pae
                pl_complex_mean = (
                    (pl_mean_src.float() / 100.0).clamp(0.0, 1.0) * hc_pl
                    if pl_mean_src is not None
                    else pl_all_m
                )
                pl_rel_src = (
                    0.5 * _psi_plddt(pl_voro_if) + 0.5 * _psi_plddt(pl_complex_mean)
                    if self.thermo_v23
                    else pl_voro_if
                )

                # Scalar-only pool-relative z-contrasts on interface pLDDT and PAE_lor
                pl_voro_rel = torch.zeros_like(pl_voro_if)
                pae_lor_rel = torch.zeros_like(voro_pae_lor)
                if pool_slices is not None:
                    for s0, s1 in pool_slices:
                        if s1 - s0 >= 2:
                            sub_pl = pl_rel_src[s0:s1]
                            if bool(has_pl[s0:s1].all()):
                                pl_voro_rel[s0:s1] = (sub_pl - sub_pl.mean()) / (sub_pl.std(unbiased=False) + 0.02)
                            sub_pae = voro_pae_lor[s0:s1]
                            if bool(has_pae[s0:s1].all()):
                                pae_lor_rel[s0:s1] = (sub_pae - sub_pae.mean()) / (sub_pae.std(unbiased=False) + 0.02)

                conf_glob_feat = self.conf_glob_in(torch.stack([
                    pl_voro_if, pl_cdr, pl_ag_if, pl_if_delta,
                    iptm_b, ptm_b, voro_pae_lor,
                    hc_pl, hc_pae, hc_ip,
                    pl_voro_rel.clamp(-3.0, 3.0) / 3.0,
                    pae_lor_rel.clamp(-3.0, 3.0) / 3.0,
                ], dim=-1)) * any_c[:, None]
                thermo_conf_terms = {
                    "pl_voro_if": pl_voro_if,
                    "pl_complex_mean": pl_complex_mean,
                    "voro_pae_lor": voro_pae_lor,
                    "iptm_b": iptm_b,
                    "ptm_b": ptm_b,
                    "hc_pl": hc_pl,
                    "hc_pae": hc_pae,
                    "hc_ip": hc_ip,
                    "any_c": any_c,
                }
            else:
                # Legacy v2.0 conf path; treat missing PAE safely as absent confidence so old Unified checkpoints don't see PAE=0,iptm=0 OOD contradictions
                has_c = has_c & has_pae & (pae_src is not None)
                if self.training and self.conf_modality_drop > 0.0:
                    has_c = has_c & (torch.rand((B,), device=dev) >= self.conf_modality_drop)
                hc_f = has_c.float()
                if pl_src is not None:
                    pl_p = (pl_src.float() / 100.0).clamp(0.0, 1.0) * hc_f[:, None]
                else:
                    pl_p = torch.zeros((B, M), device=dev)
                iptm_b = iptm_src.float().clamp(0.0, 1.0) * hc_f
                ptm_b = ptm_src.float().clamp(0.0, 1.0) * hc_f
                c_node_in = torch.stack([
                    pl_p,
                    pl_p.square(),
                    iptm_b.unsqueeze(1).expand(B, M),
                    hc_f.unsqueeze(1).expand(B, M),
                ], dim=-1)
                s = s + self.conf_node_in(c_node_in) * hc_f[:, None, None] * val_pkt.unsqueeze(-1).float()

                if pae_src is not None:
                    pae_p = pae_src.float()
                    pae_sym = 0.5 * (pae_p + pae_p.transpose(1, 2))
                    pae_norm = (pae_sym / 31.75).clamp(0.0, 1.0) * hc_f[:, None, None]
                    pae_lor = (1.0 / (1.0 + (pae_sym / 4.0).square())) * hc_f[:, None, None]
                else:
                    pae_norm = torch.zeros((B, M, M), device=dev)
                    pae_lor = torch.zeros((B, M, M), device=dev)
                if cp_src is not None:
                    cp_p = cp_src.float().clamp(0.0, 1.0) * hc_f[:, None, None]
                else:
                    cp_p = torch.zeros((B, M, M), device=dev)

                c_pair_in = torch.stack([
                    pae_norm,
                    pae_lor,
                    cp_p,
                    pae_lor * (ct_p.unsqueeze(2) != ct_p.unsqueeze(1)).float(),
                    hc_f[:, None, None].expand(B, M, M),
                ], dim=-1)
                pm = (val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)).unsqueeze(-1).float()
                z = z + self.conf_pair_in(c_pair_in) * hc_f[:, None, None, None] * pm

                inter_m = (ct_p.unsqueeze(2) != ct_p.unsqueeze(1)) & (val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1))
                if_pae_mean = (pae_norm * inter_m.float()).sum(dim=(1, 2)) / inter_m.float().sum(dim=(1, 2)).clamp_min(1.0)
                conf_glob_feat = self.conf_glob_in(torch.stack([iptm_b, ptm_b, if_pae_mean, hc_f], dim=-1)) * hc_f[:, None]

        # Run dual-branch All-Atom Bipartite Interface GNN before Pairformer trunk
        atom_readout = None
        if self.use_atomic_iface and self.atom_gnn is not None:
            assert atom_pos_w is not None
            res_atom_delta, atom_readout = self.atom_gnn(pkt=pkt, s_ctx=s, atom_pos=atom_pos_w)
            s = s + res_atom_delta

        # Initialize SE(3)-equivariant L=1 vectors & L=2 quadrupoles
        v_raw = torch.stack([surf_n_world, R_tip[:, :, :, 0]], dim=-2)  # [B, M, 2, 3]
        v_w = torch.einsum("bmvc,dv->bmdc", v_raw, self.vec_init.weight) * val_pkt[:, :, None, None].float()
        t_w = quad_world.unsqueeze(2) * self.quad_init.weight.view(1, 1, -1, 1, 1)
        t_w = t_w * val_pkt[:, :, None, None, None].float()

        for blk in self.blocks:
            s, z, v_w, t_w = blk(
                s=s, z=z, v_w=v_w, t_w=t_w, val_pkt=val_pkt,
                R_bb=R_bb, t_bb=t_bb,
                R_tip=R_tip, t_tip=t_tip,
                use_ckpt=use_ckpt,
            )

        sn = self.norm_s_out(s)
        zn = self.norm_z_out(z)

        # Dense distributional geometric posteriors
        dist_err_logits = self.dist_err_head(zn)        # [B, M, M, 16]
        nat_contact_logits = self.nat_contact_head(zn)  # [B, M, M, 2]
        ilddt_logits = self.ilddt_head(sn)              # [B, M, 16]

        cross_ab_ag = (ct_p.unsqueeze(2) == 0) & (ct_p.unsqueeze(1) == 1) & val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)
        cross_f = cross_ab_ag.float()

        if self.use_dist_heads:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                z_d = dist_err_logits.float()
                n_c = nat_contact_logits.float()
                il_l = ilddt_logits.float()

                p_dist = torch.softmax(z_d, dim=-1)
                lor_weights = 1.0 / (1.0 + (self.dist_bin_centers / 2.5).square())
                exp_lor_ij = (p_dist * lor_weights.view(1, 1, 1, 16)).sum(dim=-1)  # [B, M, M]

                p_nat5 = torch.sigmoid(n_c[..., 0]) * cross_f
                obs_5a = pair_inv[..., 94].float() * cross_f
                tp_nat = (p_nat5 * obs_5a).sum(dim=(1, 2))
                f1_nat_hat = (2.0 * tp_nat) / (p_nat5.sum(dim=(1, 2)) + obs_5a.sum(dim=(1, 2)) + 1.0)

                obs_shell = pair_inv[..., 95].float() * cross_f
                w_lor = (p_nat5.detach() + voro_pair_weight + 0.25 * obs_shell) * cross_f
                s_lor_hat = (w_lor * exp_lor_ij).sum(dim=(1, 2)) / (w_lor.sum(dim=(1, 2)) + 0.5)

                p_ilddt = torch.softmax(il_l, dim=-1)
                res_ilddt = (p_ilddt * self.ilddt_bin_centers.view(1, 1, 16)).sum(dim=-1)
                soft_if_w = (if_p.float() + p_nat5.max(dim=2).values.detach() + p_nat5.max(dim=1).values.detach()) * val_pkt.float()
                mean_ilddt_hat = (soft_if_w * res_ilddt).sum(dim=1) / (soft_if_w.sum(dim=1) + 1.0)

                q_analyt = (f1_nat_hat + s_lor_hat + mean_ilddt_hat) / 3.0
                analyt_feats = torch.stack([f1_nat_hat, s_lor_hat, mean_ilddt_hat], dim=-1)
        else:
            q_analyt = torch.zeros((B,), device=dev, dtype=torch.float32)
            analyt_feats = None

        # Multi-region Voronoi-weighted pair + single pooling
        pair_gates = self.pair_pool_gate(zn)  # [B, M, M, 2]
        w_pair_logits = pair_gates.masked_fill(~cross_ab_ag.unsqueeze(-1), -1e4)
        w_pair = torch.softmax(w_pair_logits.reshape(B, M * M, 2), dim=1).reshape(B, M, M, 2)
        voro_w = (0.1 + voro_pair_weight).unsqueeze(-1)
        w_pair_mod = w_pair * torch.cat([torch.ones_like(voro_w), voro_w], dim=-1)
        w_pair_mod = w_pair_mod / w_pair_mod.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        has_cross = cross_ab_ag.reshape(B, -1).any(dim=1).float().view(B, 1, 1)
        pooled_pair = (torch.einsum("bmjk,bmjd->bkd", w_pair_mod, zn) * has_cross).reshape(B, 2 * self.d_pair)

        if self.interface_only_pool:
            has_if = if_p.any(dim=1, keepdim=True)
            if_or_pkt = torch.where(has_if, if_p, val_pkt)
            reg_masks = torch.stack([
                torch.where((cdr_p & if_p).any(dim=1, keepdim=True), cdr_p & if_p, if_or_pkt & (ct_p == 0)),
                torch.where((if_p & (ct_p == 0)).any(dim=1, keepdim=True), if_p & (ct_p == 0), if_or_pkt),
                torch.where((if_p & (ct_p == 1)).any(dim=1, keepdim=True), if_p & (ct_p == 1), if_or_pkt),
                if_or_pkt,
            ], dim=-1)
        else:
            reg_masks = torch.stack([
                cdr_p & val_pkt,
                if_p & (ct_p == 0),
                if_p & (ct_p == 1),
                val_pkt,
            ], dim=-1)
        s_logits = self.single_pool_attn(sn).masked_fill(~reg_masks, -1e4)
        has_reg = reg_masks.any(dim=1, keepdim=True).float()
        w_s = torch.softmax(s_logits, dim=1) * has_reg
        pooled_s = torch.einsum("bmk,bmd->bkd", w_s, sn).reshape(B, 4 * self.d_single)

        g_feat = self.g_proj(global_phys.to(sn.dtype))
        if conf_glob_feat is not None:
            g_feat = g_feat + conf_glob_feat.to(g_feat.dtype)

        rep_parts = [pooled_pair, pooled_s, g_feat]
        if analyt_feats is not None:
            rep_parts.append(analyt_feats.to(sn.dtype))
        if atom_readout is not None:
            rep_parts.append(atom_readout.to(sn.dtype))
        rep = torch.cat(rep_parts, dim=-1)

        out_head = self.score_head(rep).float()
        aux_out = self.aux_head(rep).float()
        pred_fnat = self.fnat_head(rep).float().squeeze(-1) if self.fnat_head is not None else aux_out[:, 0]

        if self.use_thermo_prior and self.thermo_phys_raw is not None:
            vp_f = val_pkt.float()
            bb_strain = (
                (node_geom[..., 6].abs() + node_geom[..., 7].abs() + node_geom[..., 8].abs() + node_geom[..., 9].abs()) * vp_f
            ).sum(dim=1) / vp_f.sum(dim=1).clamp_min(1.0)
            atom_term = (
                0.5 * torch.tanh(atom_readout[:, -6].float() / 2.0) + 0.5 * torch.tanh(-atom_readout[:, -4].float() / 2.0)
                if atom_readout is not None
                else global_phys.new_zeros((B,))
            )
            if self.thermo_v23:
                phi_phys = torch.stack([
                    torch.tanh(global_phys[:, 14].clamp_min(-1.0) / 1.4),
                    torch.tanh(global_phys[:, 10].clamp_min(0.0) / 2.2),
                    global_phys[:, 18].clamp(-1.5, 1.5),
                    -(global_phys[:, 7] / 3.0).clamp(0.0, 3.0),
                    -global_phys[:, 9].clamp(0.0, 2.0),
                    -(bb_strain * 4.0).clamp(0.0, 3.0),
                    atom_term,
                ], dim=-1)
            else:
                phi_phys = torch.stack([
                    (global_phys[:, 14] / 2.0).clamp(-3.0, 3.0),
                    (global_phys[:, 10] / 3.0).clamp(0.0, 3.0),
                    global_phys[:, 18],
                    -(global_phys[:, 7] / 3.0).clamp(0.0, 3.0),
                    -global_phys[:, 9].clamp(0.0, 2.0),
                    -(bb_strain * 4.0).clamp(0.0, 3.0),
                    atom_term,
                ], dim=-1)  # [B, 7]
            w_phys = F.softplus(self.thermo_phys_raw.float())
            e_phys = (phi_phys * w_phys.unsqueeze(0)).sum(dim=-1)

            e_conf = global_phys.new_zeros((B,))
            if self.thermo_conf_raw is not None and thermo_conf_terms is not None:
                wc = F.softplus(self.thermo_conf_raw.float())
                if self.thermo_v23:
                    e_pl = 0.48 * _psi_plddt(thermo_conf_terms["pl_voro_if"]) + 0.52 * _psi_plddt(thermo_conf_terms["pl_complex_mean"])
                else:
                    e_pl = 0.58 * thermo_conf_terms["pl_voro_if"] + 0.42 * thermo_conf_terms["pl_complex_mean"]
                e_pae = thermo_conf_terms["voro_pae_lor"]
                e_ip = 0.80 * thermo_conf_terms["iptm_b"] + 0.20 * thermo_conf_terms["ptm_b"]
                hc_pl = thermo_conf_terms["hc_pl"]
                hc_pae = thermo_conf_terms["hc_pae"]
                hc_ip = thermo_conf_terms["hc_ip"]
                num_c = wc[0] * hc_pl * e_pl + wc[1] * hc_pae * e_pae + wc[2] * hc_ip * e_ip
                den_c = wc[0] * hc_pl + wc[1] * hc_pae + wc[2] * hc_ip + 1e-4
                e_conf = wc[3] * (num_c / den_c) * thermo_conf_terms["any_c"]

            if self.thermo_v23:
                q_micro = q_analyt if self.use_dist_heads else global_phys.new_zeros((B,))
                gamma_deep = 0.55 * torch.sigmoid(self.deep_gate_logit.float())
                e_deep = gamma_deep * torch.tanh(out_head[:, 0] / 2.0)
                score = self.thermo_bias.float() + q_micro + e_phys + e_conf + e_deep
            else:
                gamma_deep = 0.32 * torch.sigmoid(self.deep_gate_logit.float())
                e_deep = gamma_deep * torch.tanh(out_head[:, 0] / 2.0)
                score = self.thermo_bias.float() + e_phys + e_conf + e_deep
        elif self.use_rel_score_head and self.rel_score_head is not None:
            rep_f = rep.float()
            delta_rep = torch.zeros_like(rep_f)
            if pool_slices is not None:
                for s0, s1 in pool_slices:
                    if s1 - s0 >= 2:
                        sub = rep_f[s0:s1]
                        mu_p = sub.mean(dim=0, keepdim=True)
                        std_p = torch.sqrt((sub - mu_p).square().mean(dim=0, keepdim=True) + 0.01)
                        delta_rep[s0:s1] = (sub - mu_p) / (std_p + 0.25)
            rel_delta = 0.45 * torch.tanh(self.rel_score_head(delta_rep.to(rep.dtype)).float().squeeze(-1))
            if self.use_dist_heads:
                mu_res = 0.65 * torch.tanh(out_head[:, 0])
                score = q_analyt + mu_res + rel_delta
            else:
                score = out_head[:, 0] + rel_delta
        else:
            phys_anchor = 0.1 * self.phys_skip(torch.tanh(global_phys / 4.0)).float().squeeze(-1) if self.phys_skip is not None else 0.0
            if self.use_dist_heads:
                score = q_analyt + 0.65 * torch.tanh(out_head[:, 0]) + phys_anchor
            else:
                score = out_head[:, 0] + phys_anchor
        sigma = F.softplus(out_head[:, 1]) + 0.02

        return {
            "score": score,
            "sigma": sigma,
            "q_analyt": q_analyt,
            "pred_dockq_f1": aux_out[:, 0],
            "pred_irmsd": aux_out[:, 1],
            "pred_fnat": pred_fnat,
            "dist_err_logits": dist_err_logits,
            "nat_contact_logits": nat_contact_logits,
            "ilddt_logits": ilddt_logits,
            "idx_pkt": idx_pkt,
            "val_pkt": val_pkt,
            "ct_pkt": ct_p,
        }

    def forward(
        self,
        coords14: torch.Tensor,
        atom14_mask: torch.Tensor,
        aatype: torch.Tensor,
        chain_type: torch.Tensor,
        cdr_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        peptide_bond_mask: Optional[torch.Tensor] = None,
        subchain_type: Optional[torch.Tensor] = None,
        cdr_code: Optional[torch.Tensor] = None,
        esm_feat: Optional[torch.Tensor] = None,
        cofold_conf: Optional[Dict[str, torch.Tensor]] = None,
        pool_slices: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Dict[str, torch.Tensor]:
        pkt = self.precompute_pocket_tensors(
            coords14=coords14,
            atom14_mask=atom14_mask,
            aatype=aatype,
            chain_type=chain_type,
            cdr_mask=cdr_mask,
            valid_mask=valid_mask,
            peptide_bond_mask=peptide_bond_mask,
            subchain_type=subchain_type,
            cdr_code=cdr_code,
            cofold_conf=cofold_conf,
        )
        return self.forward_from_pocket(pkt=pkt, esm_feat=esm_feat, augment_se3=False, pool_slices=pool_slices)


@torch.no_grad()
def compute_pool_pose_similarity(
    coords14_pool: torch.Tensor,  # [K, N, 14, 3]
    chain_type: torch.Tensor,     # [N]
    valid_mask: torch.Tensor,     # [N]
    d0: float = 4.0,
) -> torch.Tensor:
    """Compute strictly SE(3)-invariant multi-kernel pairwise pose similarity K_pose [K, K] in [0, 1].

    Combines:
      1) Multi-scale Kabsch Ab-aligned Ag-interface RMSD (d0=3.5 A and d0=7.0 A)
      2) Soft antigen epitope footprint Jaccard
      3) Soft cross-chain <6.0 A CB contact-pair Jaccard
    """
    K, N, _, _ = coords14_pool.shape
    dev = coords14_pool.device
    if K <= 1:
        return torch.ones((K, K), device=dev, dtype=torch.float32)

    ca = coords14_pool[:, :, 1, :].float()  # [K, N, 3]
    ab_m = (chain_type == 0) & valid_mask
    ag_m = (chain_type == 1) & valid_mask

    d_ab_ag = torch.cdist(ca[:, ab_m], ca[:, ag_m], compute_mode="donot_use_mm_for_euclid_dist")  # [K, N_ab, N_ag]
    min_ag_d = d_ab_ag.amin(dim=1)  # [K, N_ag]
    epi_soft = torch.sigmoid((10.0 - min_ag_d) / 1.5)  # [K, N_ag]

    inter_epi = torch.minimum(epi_soft.unsqueeze(1), epi_soft.unsqueeze(0)).sum(dim=-1)
    union_epi = torch.maximum(epi_soft.unsqueeze(1), epi_soft.unsqueeze(0)).sum(dim=-1).clamp_min(1e-6)
    jacc_epi = inter_epi / union_epi

    # Soft cross-chain <6.0 A contact-pair Jaccard
    c_flat = torch.sigmoid((6.5 - d_ab_ag) / 0.8).reshape(K, -1)  # [K, N_ab * N_ag]
    inter_c = torch.einsum("ka,la->kl", c_flat, c_flat)
    c_norm = c_flat.square().sum(dim=-1)
    union_c = (c_norm.unsqueeze(1) + c_norm.unsqueeze(0) - inter_c).clamp_min(1e-6)
    jacc_contacts = inter_c / union_c

    ab_ca = ca[:, ab_m]
    ag_ca = ca[:, ag_m]
    sim_pose = torch.eye(K, device=dev, dtype=torch.float32)

    for i in range(K):
        for j in range(i + 1, K):
            R, t = kabsch_transform(ab_ca[j : j + 1], ab_ca[i : i + 1])
            ag_j_al = apply_se3(ag_ca[j : j + 1], R, t)[0]
            w_epi = torch.maximum(epi_soft[i], epi_soft[j])
            w_sum = w_epi.sum().clamp_min(1.0)
            rmsd2 = ((ag_j_al - ag_ca[i]).square().sum(dim=-1) * w_epi).sum() / w_sum
            s_geom = 0.5 * float(torch.exp(-rmsd2 / (3.5 * 3.5)).item()) + 0.5 * float(torch.exp(-rmsd2 / (7.0 * 7.0)).item())
            s_val = (s_geom + float(jacc_epi[i, j].item()) + float(jacc_contacts[i, j].item())) / 3.0
            sim_pose[i, j] = s_val
            sim_pose[j, i] = s_val
    return sim_pose


def compute_funnel_coherence(sim_pose: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute worst-pair funnel coherence s_min and single-funnel regime weight w_funnel in [0, 1]."""
    K = sim_pose.shape[0]
    if K <= 1:
        return sim_pose.new_tensor(1.0), sim_pose.new_tensor(0.0)
    eye = torch.eye(K, dtype=torch.bool, device=sim_pose.device)
    s_min = sim_pose.masked_fill(eye, 2.0).amin()
    w_funnel = ((s_min - 0.45) / 0.20).clamp(0.0, 1.0)
    return s_min, w_funnel


def combine_two_scale_scores(
    q_macro: torch.Tensor,
    sig_macro: torch.Tensor,
    q_micro: torch.Tensor,
    sig_micro: torch.Tensor,
    sim_pose: torch.Tensor,
    plddt_mean: Optional[torch.Tensor] = None,
    is_plddt_only: bool = False,
    pl_weight: float = 0.70,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Funnel-coherence-gated two-scale renormalization between macro epitope and micro refinement potentials."""
    K = q_macro.shape[0]
    if K <= 1:
        return q_macro, sig_macro
    _, w_f = compute_funnel_coherence(sim_pose)
    mu_ma, sd_ma = q_macro.mean(), q_macro.std(unbiased=False)
    mu_mi, sd_mi = q_micro.mean(), q_micro.std(unbiased=False)
    z_ma = (q_macro - mu_ma) / (sd_ma + 0.015)
    z_mi = (q_micro - mu_mi) / (sd_mi + 0.015)
    if is_plddt_only and plddt_mean is not None:
        pl = plddt_mean.to(device=q_macro.device, dtype=q_macro.dtype)
        z_pl = (pl - pl.mean()) / (pl.std(unbiased=False) + 0.002)
        z_ma = (1.0 - pl_weight) * z_ma + pl_weight * z_pl
    z_mix = (1.0 - w_f) * z_ma + w_f * z_mi
    mu_ref = (1.0 - w_f) * mu_ma + w_f * mu_mi
    sd_ref = (1.0 - w_f) * sd_ma + w_f * sd_mi + 0.02
    q_out = mu_ref + sd_ref * z_mix
    sig_out = torch.sqrt(((1.0 - w_f) * sig_macro.square() + w_f * sig_micro.square()).clamp_min(1e-6))
    return q_out, sig_out


def score_pool_boltzmann(
    q_scores: torch.Tensor,       # [K]
    sigma_scores: torch.Tensor,   # [K]
    sim_pose: torch.Tensor,       # [K, K]
    beta_ent: float = 0.03,
    tau_q: float = 0.80,
    unc_pen: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Combine single-pose quality with scale-adaptive z-standardized Boltzmann basin density."""
    K = q_scores.shape[0]
    q_eff = q_scores - unc_pen * sigma_scores
    if K <= 1:
        return {
            "score_fe": q_eff,
            "k_eff": q_scores.new_tensor(1.0),
            "delta_12": q_scores.new_tensor(0.0),
        }

    eye = torch.eye(K, dtype=torch.bool, device=q_scores.device)
    mu_q = q_eff.mean()
    sig_q = q_eff.std(unbiased=False)
    q_norm = (q_eff - mu_q) / (sig_q + 0.03)
    w_q = torch.softmax(q_norm / max(1e-3, tau_q), dim=0)  # [K]

    sim_no_diag = sim_pose * (~eye).float()
    # Zero-diagonal structural basin density weighted by Boltzmann weights
    w_others = w_q.unsqueeze(0).expand(K, K) * (~eye).float()
    w_den = w_others.sum(dim=-1).clamp_min(1e-6)
    b_m = (sim_no_diag * w_others).sum(dim=-1) / w_den
    b_z = (b_m - b_m.mean()) / (b_m.std(unbiased=False) + 0.05)

    # 10-step Markov PageRank structural centrality on multi-kernel similarity graph
    row_sum = sim_pose.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    P = sim_pose / row_sum
    pr = torch.full((K, 1), 1.0 / float(K), device=q_scores.device, dtype=torch.float32)
    P_t = P.transpose(0, 1)
    for _ in range(10):
        pr = 0.85 * (P_t @ pr) + 0.15 / float(K)
    pr_1d = pr.squeeze(-1)
    pr_z = (pr_1d - pr_1d.mean()) / (pr_1d.std(unbiased=False) + 1e-3)

    basin_z = 0.65 * b_z + 0.35 * pr_z
    _, w_funnel = compute_funnel_coherence(sim_pose)
    d_multi = 1.0 - w_funnel
    s_sample = math.tanh(max(0.0, float(K) - 2.0) / 9.0)
    beta_eff = beta_ent * s_sample * d_multi
    score_fe = q_eff + beta_eff * (sig_q + 0.04) * basin_z

    k_eff = (1.0 / sim_pose.sum(dim=-1).clamp_min(1.0)).sum().clamp(1.0, float(K))
    order = torch.argsort(score_fe, descending=True)
    i1, i2 = order[0], order[1]
    denom12 = torch.sqrt(sigma_scores[i1].square() + sigma_scores[i2].square() + 1e-6)
    delta_12 = (score_fe[i1] - score_fe[i2]) / denom12

    return {
        "score_fe": score_fe,
        "k_eff": k_eff,
        "delta_12": delta_12,
    }
