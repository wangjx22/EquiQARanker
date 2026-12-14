"""Unit tests for EquiQARanker (QA-B): parameter count, SE(3) invariance, antigen-ID blindness, and parity."""
from __future__ import annotations

import math
import torch

from dhn_jit.models.equiqa_ranker import EquiQARanker


def _make_synthetic_batch(B: int = 1, N_ab: int = 24, N_ag: int = 16, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    N = N_ab + N_ag
    x0 = torch.zeros((B, N, 4, 3), dtype=torch.float32)
    for b in range(B):
        for i in range(N):
            is_ag = i >= N_ab
            base_x = (i - N_ab) * 3.8 if is_ag else i * 3.8
            base_y = 6.5 if is_ag else 0.0
            base_z = 0.4 * math.sin(i * 0.5)
            c = torch.tensor([base_x, base_y, base_z])
            x0[b, i, 0] = c + torch.tensor([-1.20, 0.25, 0.0])
            x0[b, i, 1] = c
            x0[b, i, 2] = c + torch.tensor([1.45, 0.15, 0.0])
            x0[b, i, 3] = c + torch.tensor([2.00, 1.20, 0.0])
        x0[b] += 0.03 * torch.randn((N, 4, 3), generator=g)

    aatype = torch.randint(0, 20, (B, N), generator=g)
    chain_type = torch.zeros((B, N), dtype=torch.long)
    chain_type[:, N_ab:] = 1
    cdr_mask = torch.zeros((B, N), dtype=torch.bool)
    cdr_mask[:, 8:14] = True
    valid_mask = torch.ones((B, N), dtype=torch.bool)
    pb_mask = torch.ones((B, N - 1), dtype=torch.bool)
    pb_mask[:, N_ab - 1] = False
    pb_mask[:, (N_ab // 2) - 1] = False

    force_feat = 0.05 * torch.randn((B, N, 46), generator=g)
    force_feat[..., 42:46] = force_feat[..., 42:46].abs()
    mpnn_hv = 0.1 * torch.randn((B, N, 128), generator=g)

    return {
        "coords": x0,
        "force_feat": force_feat,
        "aatype": aatype,
        "chain_type": chain_type,
        "cdr_mask": cdr_mask,
        "valid_mask": valid_mask,
        "peptide_bond_mask": pb_mask,
        "mpnn_hv": mpnn_hv,
    }


def _random_rotation(seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn((3, 3), generator=g))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def test_qa_b_exact_param_count():
    """Verify locked QA-B configuration matches the exact 432,259 parameter count."""
    model = EquiQARanker(
        hidden_size=96,
        depth=3,
        num_heads=4,
        edge_dim=32,
        use_mpnn_hv=True,
        mpnn_hv_dim=128,
        mpnn_hv_bottleneck=16,
        mpnn_hv_drop=0.35,
        use_set_rank=False,
    )
    assert sum(p.numel() for p in model.parameters()) == 432259


def test_qa_b_se3_invariance_and_determinism():
    """Verify deterministic eval() scoring and strict SE(3) invariance (<1e-4) under random rigid transforms."""
    model = EquiQARanker(use_mpnn_hv=True, use_set_rank=False).eval()
    batch = _make_synthetic_batch(B=1, seed=11)

    with torch.no_grad():
        out1 = model(**batch)
        out1_repeat = model(**batch)

        Q = _random_rotation(seed=99)
        d = torch.tensor([15.0, -9.2, 6.4])
        batch_rot = dict(batch)
        batch_rot["coords"] = batch["coords"] @ Q.T + d
        out2 = model(**batch_rot)

    assert torch.equal(out1["score"], out1_repeat["score"])
    score_err = (out1["score"] - out2["score"]).abs().max().item()
    aux_err = (out1["pred_dockq_f1"] - out2["pred_dockq_f1"]).abs().max().item()
    assert score_err < 1e-4, f"SE(3) invariance violation in score: {score_err}"
    assert aux_err < 1e-4, f"SE(3) invariance violation in pred_dockq_f1: {aux_err}"


def test_qa_b_antigen_identity_blindness_and_batch_parity():
    """Verify invariance to non-Gly/Pro antigen AA identity swaps and B=2 vs B=1 batch parity (<1e-5)."""
    model = EquiQARanker(use_mpnn_hv=True, use_set_rank=False).eval()
    b0 = _make_synthetic_batch(B=1, seed=31)
    b_mut = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b0.items()}
    # Swap non-Gly(5)/non-Pro(12) antigen residue identities -> score must be identical
    ag_mask = (b_mut["chain_type"] == 1) & (b_mut["aatype"] != 5) & (b_mut["aatype"] != 12)
    b_mut["aatype"][ag_mask] = 0  # ALA (neither GLY=5 nor PRO=12)

    b2 = {k: torch.cat([b0[k], b0[k]], dim=0) for k in b0}

    with torch.no_grad():
        out0 = model(**b0)
        out_mut = model(**b_mut)
        out_b2 = model(**b2)

    assert (out0["score"] - out_mut["score"]).abs().max().item() < 1e-6
    assert (out0["score"][0] - out_b2["score"][0]).abs().max().item() < 1e-5
