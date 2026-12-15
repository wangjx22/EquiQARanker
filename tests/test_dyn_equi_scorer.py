"""Unit tests for DynEquiScorer (RC3): SE(3) invariance, antigen-ID blindness, PurePhys mode, and parity."""
from __future__ import annotations

import torch

from dhn_jit.models.dyn_equi_scorer import DynEquiScorer
from test_equiqa_ranker import _make_synthetic_batch, _random_rotation


def test_dyn_equi_scorer_param_counts_and_outputs():
    """Verify exact trainable param counts for Base, IPA128, and PurePhys configurations."""
    m_base = DynEquiScorer(hidden_size=96, depth=3, edge_dim=32, use_mpnn_hv=True, use_residual_dyn=True)
    m_ipa = DynEquiScorer(hidden_size=128, depth=4, edge_dim=48, use_mpnn_hv=True, use_sparse_ipa=True, use_residual_dyn=True)
    m_pp = DynEquiScorer(hidden_size=128, depth=4, edge_dim=48, use_mpnn_hv=False, use_sparse_ipa=True, use_residual_dyn=True)

    p_base = sum(p.numel() for p in m_base.parameters() if p.requires_grad)
    p_ipa = sum(p.numel() for p in m_ipa.parameters() if p.requires_grad)
    p_pp = sum(p.numel() for p in m_pp.parameters() if p.requires_grad)
    assert p_base == 662071, f"Unexpected Base trainable params: {p_base}"
    assert p_ipa == 1426043, f"Unexpected IPA128 trainable params: {p_ipa}"
    assert p_pp == 1421771, f"Unexpected PurePhys trainable params: {p_pp}"


def test_dyn_equi_scorer_se3_invariance_all_variants():
    """Verify deterministic eval() and SE(3) invariance (<1e-4) across residual & sparse-IPA variants."""
    batch = _make_synthetic_batch(B=2, seed=21)
    Q = _random_rotation(seed=77)
    t = torch.tensor([18.0, -11.5, 9.2])
    batch_rot = dict(batch)
    batch_rot["coords"] = batch["coords"] @ Q.T + t

    for use_res in (False, True):
        for use_ipa in (False, True):
            model = DynEquiScorer(
                hidden_size=(128 if use_ipa else 96),
                depth=(4 if use_ipa else 3),
                edge_dim=(48 if use_ipa else 32),
                use_mpnn_hv=True,
                use_sparse_ipa=use_ipa,
                use_residual_dyn=use_res,
            ).eval()
            with torch.no_grad():
                o1 = model(**batch)
                o1_rep = model(**batch)
                o2 = model(**batch_rot)
            assert torch.equal(o1["score"], o1_rep["score"])
            assert torch.all(o1["sigma"] > 0)
            assert torch.isfinite(o1["z_proj"]).all()
            err = (o1["score"] - o2["score"]).abs().max().item()
            assert err < 1e-4, f"SE(3) error {err} for residual={use_res}, ipa={use_ipa}"


def test_dyn_equi_scorer_antigen_blindness_purephys_and_batch_parity():
    """Verify 18-AA antigen blindness, PurePhys mpnn_hv invariance, and B=2 vs B=1 parity."""
    b0 = _make_synthetic_batch(B=1, seed=37)
    b_mut = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b0.items()}
    ag_mask = (b_mut["chain_type"] == 1) & (b_mut["aatype"] != 5) & (b_mut["aatype"] != 12)
    b_mut["aatype"][ag_mask] = 0
    b2 = {k: torch.cat([b0[k], b0[k]], dim=0) for k in b0}

    m_full = DynEquiScorer(use_mpnn_hv=True, use_residual_dyn=True).eval()
    m_pp = DynEquiScorer(use_mpnn_hv=False, use_residual_dyn=True).eval()

    with torch.no_grad():
        o0 = m_full(**b0)
        om = m_full(**b_mut)
        ob2 = m_full(**b2)
        assert (o0["score"] - om["score"]).abs().max().item() < 1e-6
        assert (o0["score"][0] - ob2["score"][0]).abs().max().item() < 1e-5

        b_nohv = dict(b0)
        b_nohv["mpnn_hv"] = None
        opp_a = m_pp(**b0)
        opp_b = m_pp(**b_nohv)
        assert torch.allclose(opp_a["score"], opp_b["score"], atol=1e-6)
