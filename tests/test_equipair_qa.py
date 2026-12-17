"""Unit tests for EquiPairQARanker (v2): all-atom IO, SE(3) invariance, batch parity, and ablation modes."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import torch

from dhn_jit.data.all_atom_io import RESTYPE_ATOM14_NAMES, parse_all_atom_structure
from dhn_jit.models.equipair_qa import (
    EquiPairQARanker,
    combine_two_scale_scores,
    compute_funnel_coherence,
    compute_pool_pose_similarity,
    score_pool_boltzmann,
)


def _make_all_atom_batch(B: int = 1, N_ab: int = 20, N_ag: int = 16, seed: int = 123):
    g = torch.Generator().manual_seed(seed)
    N = N_ab + N_ag
    coords14 = torch.zeros((B, N, 14, 3), dtype=torch.float32)
    mask14 = torch.zeros((B, N, 14), dtype=torch.bool)
    aatype = torch.randint(0, 20, (B, N), generator=g)

    for b in range(B):
        for i in range(N):
            is_ag = i >= N_ab
            bx = (i - N_ab) * 3.8 if is_ag else i * 3.8
            by = 7.2 if is_ag else 0.0
            bz = 0.5 * math.sin(i * 0.6)
            ca = torch.tensor([bx, by, bz])
            coords14[b, i, 0] = ca + torch.tensor([-1.20, 0.25, 0.0])
            coords14[b, i, 1] = ca
            coords14[b, i, 2] = ca + torch.tensor([1.45, 0.15, 0.0])
            coords14[b, i, 3] = ca + torch.tensor([2.00, 1.20, 0.0])
            n_at = len(RESTYPE_ATOM14_NAMES[int(aatype[b, i])])
            mask14[b, i, :n_at] = True
            for a in range(4, n_at):
                dir_y = -1.0 if is_ag else 1.0
                coords14[b, i, a] = ca + torch.tensor([0.2 * (a - 4), dir_y * (1.2 + 0.35 * (a - 4)), 0.15 * ((a % 3) - 1)])
        coords14[b] += 0.03 * torch.randn((N, 14, 3), generator=g) * mask14[b].unsqueeze(-1).float()

    chain_type = torch.zeros((B, N), dtype=torch.long)
    chain_type[:, N_ab:] = 1
    subchain_type = torch.where(chain_type == 1, 2, 0)
    cdr_mask = torch.zeros((B, N), dtype=torch.bool)
    cdr_mask[:, 6:12] = True
    cdr_code = torch.zeros((B, N), dtype=torch.long)
    cdr_code[:, 6:12] = 3
    valid_mask = torch.ones((B, N), dtype=torch.bool)
    pb_mask = torch.ones((B, N - 1), dtype=torch.bool)
    pb_mask[:, N_ab - 1] = False
    esm_feat = 0.1 * torch.randn((B, N, 1280), generator=g)

    return {
        "coords14": coords14,
        "atom14_mask": mask14,
        "aatype": aatype,
        "chain_type": chain_type,
        "subchain_type": subchain_type,
        "cdr_mask": cdr_mask,
        "cdr_code": cdr_code,
        "valid_mask": valid_mask,
        "peptide_bond_mask": pb_mask,
        "esm_feat": esm_feat,
    }


def _rand_rot(seed: int = 19) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn((3, 3), generator=g))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def test_equipair_se3_invariance_and_boltzmann():
    model = EquiPairQARanker(
        d_single=128,
        d_pair=64,
        depth=2,
        num_heads=4,
        d_tri=24,
        d_vec=16,
        d_quad=8,
        use_cofold_conf=True,
    ).eval()
    batch = _make_all_atom_batch(B=1, seed=7)
    N = batch["coords14"].shape[1]
    conf = {
        "plddt": torch.full((1, N), 85.0),
        "pae": torch.full((1, N, N), 6.0),
        "contact_prob": torch.full((1, N, N), 0.3),
        "iptm": torch.tensor([0.55]),
        "ptm": torch.tensor([0.75]),
        "has_conf": torch.tensor([True]),
    }

    with torch.no_grad():
        out1 = model(**batch, cofold_conf=conf)
        Q = _rand_rot(seed=55)
        t = torch.tensor([22.0, -14.5, 9.8])
        b_rot = dict(batch)
        b_rot["coords14"] = (batch["coords14"] @ Q.T + t) * batch["atom14_mask"].unsqueeze(-1).float()
        out2 = model(**b_rot, cofold_conf=conf)

    assert (out1["score"] - out2["score"]).abs().max().item() < 1e-4
    assert (out1["sigma"] - out2["sigma"]).abs().max().item() < 1e-4
    assert (out1["q_analyt"] - out2["q_analyt"]).abs().max().item() < 1e-4

    # Precomputed pocket parity and O(M) SE(3) augmentation invariance
    with torch.no_grad():
        pkt = model.precompute_pocket_tensors(
            coords14=batch["coords14"],
            atom14_mask=batch["atom14_mask"],
            aatype=batch["aatype"],
            chain_type=batch["chain_type"],
            cdr_mask=batch["cdr_mask"],
            valid_mask=batch["valid_mask"],
            peptide_bond_mask=batch["peptide_bond_mask"],
            subchain_type=batch["subchain_type"],
            cdr_code=batch["cdr_code"],
            cofold_conf=conf,
        )
        out_pkt = model.forward_from_pocket(pkt, esm_feat=batch["esm_feat"], augment_se3=False)
        out_aug = model.forward_from_pocket(pkt, esm_feat=batch["esm_feat"], augment_se3=True)
    assert (out1["score"] - out_pkt["score"]).abs().max().item() < 1e-5
    assert (out1["q_analyt"] - out_pkt["q_analyt"]).abs().max().item() < 1e-5
    assert (out_pkt["score"] - out_aug["score"]).abs().max().item() < 1e-4
    assert (out_pkt["q_analyt"] - out_aug["q_analyt"]).abs().max().item() < 1e-4

    # Boltzmann pool similarity SE(3) invariance (independent transform per decoy)
    pool = torch.cat([batch["coords14"], b_rot["coords14"], batch["coords14"] + 0.02], dim=0)
    sim1 = compute_pool_pose_similarity(pool, batch["chain_type"][0], batch["valid_mask"][0])
    Q2 = _rand_rot(seed=77)
    pool_rot = (pool @ Q2.T + torch.tensor([-5.0, 11.0, 3.0])) * batch["atom14_mask"][0].unsqueeze(0).unsqueeze(-1).float()
    sim2 = compute_pool_pose_similarity(pool_rot, batch["chain_type"][0], batch["valid_mask"][0])
    assert (sim1 - sim2).abs().max().item() < 1e-4

    fe = score_pool_boltzmann(torch.tensor([0.5, 0.5, 0.48]), torch.tensor([0.05, 0.05, 0.06]), sim1)
    assert torch.isfinite(fe["score_fe"]).all()


def test_equipair_batch_parity_and_ablations():
    for kw in [
        {},
        {"use_all_atom_voronoi": False},
        {"use_dist_heads": False},
        {"use_pairformer_tri": False},
    ]:
        model = EquiPairQARanker(d_single=96, d_pair=48, depth=2, num_heads=4, d_tri=16, d_vec=8, d_quad=4, **kw).eval()
        b1 = _make_all_atom_batch(B=1, seed=21)
        b2 = {k: torch.cat([v, v], dim=0) for k, v in b1.items()}
        with torch.no_grad():
            o1 = model(**b1)
            o2 = model(**b2)
        assert (o1["score"][0] - o2["score"][0]).abs().item() < 1e-4
        assert torch.isfinite(o2["score"]).all()


def test_all_atom_pdb_and_cif_parsers():
    pdb_text = "\n".join([
        "ATOM      1  N   ALA H   1       0.000   0.000   0.000  1.00 90.00           N",
        "ATOM      2  CA  ALA H   1       1.458   0.000   0.000  1.00 90.00           C",
        "ATOM      3  C   ALA H   1       2.000   1.400   0.000  1.00 90.00           C",
        "ATOM      4  O   ALA H   1       1.300   2.400   0.000  1.00 90.00           O",
        "ATOM      5  CB  ALA H   1       1.950  -0.750   1.220  1.00 90.00           C",
        "ATOM      6  N   TYR A  10       6.000   0.000   0.000  1.00 80.00           N",
        "ATOM      7  CA  TYR A  10       7.458   0.000   0.000  1.00 80.00           C",
        "ATOM      8  C   TYR A  10       8.000   1.400   0.000  1.00 80.00           C",
        "ATOM      9  O   TYR A  10       7.300   2.400   0.000  1.00 80.00           O",
        "ATOM     10  CB  TYR A  10       7.950  -0.750   1.220  1.00 80.00           C",
        "ATOM     11  OH  TYR A  10      10.500  -2.100   2.500  1.00 80.00           O",
        "END",
    ])
    cif_text = "\n".join([
        "data_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "ATOM 1 N ALA H 1 ? 0.000 0.000 0.000",
        "ATOM 2 CA ALA H 1 ? 1.458 0.000 0.000",
        "ATOM 3 C ALA H 1 ? 2.000 1.400 0.000",
        "ATOM 4 O ALA H 1 ? 1.300 2.400 0.000",
        "ATOM 5 CB ALA H 1 ? 1.950 -0.750 1.220",
        "ATOM 6 N TYR A 10 ? 6.000 0.000 0.000",
        "ATOM 7 CA TYR A 10 ? 7.458 0.000 0.000",
        "ATOM 8 C TYR A 10 ? 8.000 1.400 0.000",
        "ATOM 9 O TYR A 10 ? 7.300 2.400 0.000",
        "ATOM 10 CB TYR A 10 ? 7.950 -0.750 1.220",
        "ATOM 11 OH TYR A 10 ? 10.500 -2.100 2.500",
    ])
    s_pdb = parse_all_atom_structure(text=pdb_text, fmt="pdb")
    s_cif = parse_all_atom_structure(text=cif_text, fmt="cif")
    assert torch.allclose(s_pdb.coords14, s_cif.coords14, atol=1e-5)
    assert torch.equal(s_pdb.atom14_mask, s_cif.atom14_mask)
    assert s_pdb.res_ids == [("H", 1, ""), ("A", 10, "")]
    assert bool(s_pdb.atom14_mask[1, 11])  # TYR OH is index 11 in atom14


def test_qab_mpnn_order_mask_identity():
    import torch.nn.functional as F

    B, L, K = 3, 29, 12
    g = torch.Generator().manual_seed(99)
    order_1d = torch.randperm(L, generator=g)
    E_idx = torch.randint(0, L, (B, L, K), generator=g)

    tri_mask = 1.0 - torch.triu(torch.ones((L, L), dtype=torch.float32))
    order = order_1d.unsqueeze(0).expand(B, L)
    perm = F.one_hot(order, num_classes=L).float()
    omb = torch.einsum("ij,biq,bjp->bqp", tri_mask, perm, perm)
    ma_orig = torch.gather(omb, 2, E_idx).unsqueeze(-1)

    inv_order = torch.empty_like(order_1d)
    inv_order[order_1d] = torch.arange(L, dtype=order_1d.dtype)
    ma_fast = (inv_order.view(1, L, 1) > inv_order[E_idx]).to(torch.float32).unsqueeze(-1)
    assert torch.equal(ma_fast, ma_orig)


def test_bilinear_outer_and_grad_checkpoint_parity():
    import torch.nn.functional as F

    torch.manual_seed(17)
    B, M, D_p, Dv, Dq = 2, 16, 48, 8, 4
    model = EquiPairQARanker(
        d_single=96, d_pair=D_p, depth=2, num_heads=4, d_tri=16, d_vec=Dv, d_quad=Dq, drop=0.0, drop_path=0.0
    ).train()
    blk = model.blocks[0]
    sn32 = torch.randn((B, M, 96))
    v_w = torch.randn((B, M, Dv, 3))
    t_w = torch.randn((B, M, Dq, 3, 3))
    ol = blk.outer_l(sn32)
    orr = blk.outer_r(sn32)
    op = (ol.unsqueeze(2).unsqueeze(-1) * orr.unsqueeze(1).unsqueeze(-2)).reshape(B, M, M, 24 * 24)
    vv_dot = torch.einsum("bmvc,bjvc->bmjv", v_w, v_w) / 4.0
    tt_dot = torch.einsum("bmqcd,bjqcd->bmjq", t_w, t_w) / 4.0
    z_naive = blk.pair_from_outer(torch.cat([op, vv_dot, tt_dot], dim=-1))

    w_full = blk.pair_from_outer.weight.float()
    w_op = w_full[:, : 24 * 24].view(D_p, 24, 24)
    w_mp = w_full[:, 24 * 24 :]
    ol_w = torch.einsum("bma,dac->bmdc", ol, w_op)
    z_fact = torch.einsum("bmdc,bjc->bmjd", ol_w, orr) + F.linear(torch.cat([vv_dot, tt_dot], dim=-1), w_mp, blk.pair_from_outer.bias.float())
    assert (z_naive - z_fact).abs().max().item() < 1e-5

    # z_val factorization parity
    attn_d = torch.softmax(torch.randn((B, M, M, 4)), dim=2)
    zn = torch.randn((B, M, M, D_p))
    zv = blk.z_val(zn).view(B, M, M, 4, 24)
    z_out_naive = torch.einsum("bmjh,bmjhd->bmhd", attn_d, zv)
    z_att = torch.einsum("bmjh,bmjp->bmhp", attn_d, zn)
    w_zv = blk.z_val.weight.view(4, 24, D_p)
    z_out_fact = torch.einsum("bmhp,hdp->bmhd", z_att, w_zv) + attn_d.sum(dim=2).unsqueeze(-1) * blk.z_val.bias.view(1, 1, 4, 24)
    assert (z_out_naive - z_out_fact).abs().max().item() < 1e-5

    batch = _make_all_atom_batch(B=2, seed=31)
    m_det = EquiPairQARanker(
        d_single=96, d_pair=D_p, depth=2, num_heads=4, d_tri=16, d_vec=Dv, d_quad=Dq,
        drop=0.0, attn_drop=0.0, drop_path=0.0, ab_aa_drop=0.0, ag_aa_drop=0.0, ab_esm_drop=0.0, ag_esm_drop=0.0,
    )
    m_det.eval()
    with torch.no_grad():
        o_eval = m_det(**batch)["score"]
    m_det.train()
    o_train = m_det(**batch)["score"]
    assert (o_eval - o_train).abs().max().item() < 1e-4

    out = model(**batch)
    loss = out["score"].sum() + out["dist_err_logits"].sum() * 0.01
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_multipole_matmul_and_compact_conf_parity():
    import torch.nn.functional as F

    torch.manual_seed(43)
    B, M, D_p, Dv, Dq = 2, 14, 48, 8, 4
    model = EquiPairQARanker(
        d_single=96, d_pair=D_p, depth=2, num_heads=4, d_tri=16, d_vec=Dv, d_quad=Dq,
        max_ab=96, max_ag=128, use_cofold_conf=True, drop=0.0, attn_drop=0.0, drop_path=0.0,
        ab_aa_drop=0.0, ag_aa_drop=0.0, ab_esm_drop=0.0, ag_esm_drop=0.0,
    ).eval()
    blk = model.blocks[0]

    # 1. Exact parity between original einsum multipole/outer formulas and matmul implementation
    R_bb = EquiPairQARanker._sample_random_so3(B * M, torch.device("cpu")).view(B, M, 3, 3)
    v_w = torch.randn((B, M, Dv, 3))
    v_agg = torch.randn((B, M, Dv, 3))
    t_w = torch.randn((B, M, Dq, 3, 3))
    t_agg = torch.randn((B, M, Dq, 3, 3))
    vg = torch.sigmoid(torch.randn((B, M, Dv, 1)))
    qg = torch.sigmoid(torch.randn((B, M, Dq, 1, 1)))

    v_cat_ein = torch.cat([torch.einsum("bmvc,bmcx->bmvx", v_w, R_bb), torch.einsum("bmvc,bmcx->bmvx", v_agg, R_bb)], dim=2)
    v_upd_ein = torch.einsum("bmvx,bmcx->bmvc", torch.einsum("bmvx,dv->bmdx", v_cat_ein, blk.vec_mix.weight) * vg, R_bb)
    v_cat_mm = torch.matmul(torch.cat([v_w, v_agg], dim=2), R_bb)
    v_upd_mm = torch.matmul(torch.einsum("bmvx,dv->bmdx", v_cat_mm, blk.vec_mix.weight) * vg, R_bb.transpose(-2, -1))
    assert (v_upd_ein - v_upd_mm).abs().max().item() < 1e-5

    t_cat_ein = torch.cat([
        torch.einsum("bmcu,bmqcd,bmdw->bmquw", R_bb, t_w, R_bb),
        torch.einsum("bmcu,bmqcd,bmdw->bmquw", R_bb, t_agg, R_bb),
    ], dim=2)
    t_upd_ein = torch.einsum("bmcu,bmquw,bmdw->bmqcd", R_bb, torch.einsum("bmquw,dq->bmduw", t_cat_ein, blk.quad_mix.weight) * qg, R_bb)
    R_u = R_bb.unsqueeze(2)
    R_uT = R_u.transpose(-2, -1)
    t_cat_mm = torch.matmul(torch.matmul(R_uT, torch.cat([t_w, t_agg], dim=2)), R_u)
    t_upd_mm = torch.matmul(torch.matmul(R_u, torch.einsum("bmquw,dq->bmduw", t_cat_mm, blk.quad_mix.weight) * qg), R_uT)
    assert (t_upd_ein - t_upd_mm).abs().max().item() < 1e-5

    w_mp = blk.pair_from_outer.weight.float()[:, 24 * 24 :]
    b_p = blk.pair_from_outer.bias.float()
    vv_dot = torch.einsum("bmvc,bjvc->bmjv", v_w, v_w) / 4.0
    tt_dot = torch.einsum("bmqcd,bjqcd->bmjq", t_w, t_w) / 4.0
    mp_ein = F.linear(torch.cat([vv_dot, tt_dot], dim=-1), w_mp, b_p)
    vv_b = torch.matmul(v_w.permute(0, 2, 1, 3), v_w.permute(0, 2, 3, 1))
    tf = t_w.reshape(B, M, Dq, 9)
    tt_b = torch.matmul(tf.permute(0, 2, 1, 3), tf.permute(0, 2, 3, 1))
    mp_mm = torch.einsum("bvmj,pv->bmjp", vv_b, w_mp[:, :Dv] * 0.25) + torch.einsum("bqmj,pq->bmjp", tt_b, w_mp[:, Dv:] * 0.25) + b_p
    assert (mp_ein - mp_mm).abs().max().item() < 1e-5

    # 2. Exact parity for shared [1, N, 1280] esm_feat + compact uint8 pae_u8/cp_u8 vs full float tensors
    base = _make_all_atom_batch(B=1, seed=29)
    N = base["coords14"].shape[1]
    b2 = {k: torch.cat([v, v], dim=0) for k, v in base.items()}
    pae_u8 = torch.randint(0, 120, (2, N, N), dtype=torch.uint8)
    cp_u8 = torch.randint(0, 255, (2, N, N), dtype=torch.uint8)
    plddt = torch.full((2, N), 82.5)
    conf_f = {
        "plddt": plddt,
        "pae": pae_u8.float() / 8.0,
        "contact_prob": cp_u8.float() / 255.0,
        "iptm": torch.tensor([0.52, 0.52]),
        "ptm": torch.tensor([0.74, 0.74]),
        "has_conf": torch.tensor([True, True]),
    }
    conf_u8 = {
        "plddt": plddt,
        "pae_u8": pae_u8,
        "cp_u8": cp_u8,
        "iptm": torch.tensor([0.52, 0.52]),
        "ptm": torch.tensor([0.74, 0.74]),
        "has_conf": torch.tensor([True, True]),
    }
    with torch.no_grad():
        o_full = model(**b2, cofold_conf=conf_f)
        b2_shared = dict(b2)
        b2_shared["esm_feat"] = base["esm_feat"]  # [1, N, 1280]
        o_compact = model(**b2_shared, cofold_conf=conf_u8)
    assert (o_full["score"] - o_compact["score"]).abs().max().item() < 1e-5

    # 3. Finite gradients and SE(3) invariance in max_ab=96, max_ag=128 (uncheckpointed FFN) mode
    Q = _rand_rot(seed=83)
    b_rot = dict(b2_shared)
    b_rot["coords14"] = (b2_shared["coords14"] @ Q.T + torch.tensor([9.0, -7.0, 5.0])) * b2_shared["atom14_mask"].unsqueeze(-1).float()
    with torch.no_grad():
        o_rot = model(**b_rot, cofold_conf=conf_u8)
    assert (o_compact["score"] - o_rot["score"]).abs().max().item() < 1e-4

    model.train()
    o_tr = model(**b2_shared, cofold_conf=conf_u8)
    (o_tr["score"].sum() + o_tr["dist_err_logits"].sum() * 0.01).backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_bidirectional_ilddt_and_pool_contrastive_invariance():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "v2"))
    from common_metrics import compute_dense_targets

    # 1. Wrong-epitope decoy (d_dec < 8A, d_gt > 25A) receives gt_ilddt_bin == 0 (not -1!)
    b = _make_all_atom_batch(B=1, N_ab=16, N_ag=16, seed=101)
    N = b["coords14"].shape[1]
    gt_c14 = b["coords14"][0].clone()
    dec_c14 = gt_c14.clone()
    gt_c14[16:, :, :] = gt_c14[16:, :, :] + torch.tensor([0.0, 40.0, 0.0])
    idx_pkt = torch.arange(N, dtype=torch.long)
    val_pkt = torch.ones((N,), dtype=torch.bool)
    dt = compute_dense_targets(
        decoy_c14=dec_c14,
        decoy_m14=b["atom14_mask"][0],
        gt_c14=gt_c14,
        gt_m14=b["atom14_mask"][0],
        gt_res_mask=torch.ones((N,), dtype=torch.bool),
        idx_pkt=idx_pkt,
        val_pkt=val_pkt,
        ct_pkt=b["chain_type"][0],
    )
    assert (dt["gt_ilddt_bin"] == 0).sum().item() > 0, "Wrong-epitope decoy interface must be supervised as 0, not ignored!"

    # 2. Zero-preserving rel_score_head parity & 3-decoy heterogeneous pool SE(3) invariance
    model = EquiPairQARanker(
        d_single=96, d_pair=48, depth=2, num_heads=4, d_tri=16, d_vec=8, d_quad=4,
        max_ab=96, max_ag=128, drop=0.0, attn_drop=0.0, drop_path=0.0,
        ab_aa_drop=0.0, ag_aa_drop=0.0, ab_esm_drop=0.0, ag_esm_drop=0.0,
    ).eval()
    b1 = _make_all_atom_batch(B=1, seed=21)
    b2 = {k: torch.cat([v, v], dim=0) for k, v in b1.items()}
    with torch.no_grad():
        s1 = model(**b1)["score"][0]
        s2 = model(**b2, pool_slices=[(0, 2)])["score"][0]
    assert (s1 - s2).abs().item() < 1e-4

    # 3-decoy heterogeneous pool (shift antigen relative to antibody for 3 distinct poses)
    c14_0 = b1["coords14"].clone()
    c14_1 = b1["coords14"].clone()
    c14_2 = b1["coords14"].clone()
    c14_1[:, 20:] += torch.tensor([0.0, 2.5, 0.0])
    c14_2[:, 20:] += torch.tensor([0.0, 12.0, 0.0])
    c14_3 = torch.cat([c14_0, c14_1, c14_2], dim=0) * torch.cat([b1["atom14_mask"]] * 3, dim=0).unsqueeze(-1).float()
    b3 = {k: torch.cat([v, v, v], dim=0) for k, v in b1.items()}
    b3["coords14"] = c14_3

    c14_3_rot = c14_3.clone()
    for d_i in range(3):
        Qd = _rand_rot(seed=200 + d_i)
        td = torch.tensor([7.0 * (d_i + 1), -5.0 * d_i, 3.0])
        c14_3_rot[d_i] = (c14_3[d_i] @ Qd.T + td) * b3["atom14_mask"][d_i].unsqueeze(-1).float()
    b3_rot = dict(b3)
    b3_rot["coords14"] = c14_3_rot

    with torch.no_grad():
        sc_a = model(**b3, pool_slices=[(0, 3)])["score"]
        sc_b = model(**b3_rot, pool_slices=[(0, 3)])["score"]
    assert (sc_a - sc_b).abs().max().item() < 1e-4
    assert torch.equal(torch.argsort(sc_a), torch.argsort(sc_b))


def test_v21_atomic_iface_se3_and_partial_conf_collation():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "v2"))
    from train_equipair_qa import _collate_allatom

    # 1. Exact SE(3) invariance + O(M) pocket parity for AllAtomBipartiteInterfaceGNN + v2.1 flags
    m_st = EquiPairQARanker(
        d_single=96,
        d_pair=48,
        depth=2,
        num_heads=4,
        d_tri=16,
        d_vec=8,
        d_quad=4,
        max_ab=56,
        max_ag=64,
        use_dist_heads=False,
        use_atomic_iface=True,
        strip_monomer_shortcuts=True,
        use_rel_score_head=False,
        d_atom=48,
        n_atom_layers=2,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
    ).eval()

    batch = _make_all_atom_batch(B=2, seed=404)
    with torch.no_grad():
        o1 = m_st(**batch)
        Q = _rand_rot(seed=606)
        b_rot = dict(batch)
        b_rot["coords14"] = (batch["coords14"] @ Q.T + torch.tensor([-18.0, 27.0, -9.0])) * batch["atom14_mask"].unsqueeze(-1).float()
        o2 = m_st(**b_rot)
        pkt = m_st.precompute_pocket_tensors(
            coords14=batch["coords14"],
            atom14_mask=batch["atom14_mask"],
            aatype=batch["aatype"],
            chain_type=batch["chain_type"],
            cdr_mask=batch["cdr_mask"],
            valid_mask=batch["valid_mask"],
            peptide_bond_mask=batch["peptide_bond_mask"],
            subchain_type=batch["subchain_type"],
            cdr_code=batch["cdr_code"],
        )
        o_pkt = m_st.forward_from_pocket(pkt, esm_feat=batch["esm_feat"], augment_se3=True)

    assert (o1["score"] - o2["score"]).abs().max().item() < 1e-4
    assert (o1["score"] - o_pkt["score"]).abs().max().item() < 1e-4
    assert torch.isfinite(o1["score"]).all() and torch.isfinite(o1["pred_fnat"]).all()

    m_st.train()
    o_tr = m_st(**batch)
    (o_tr["score"].sum() + o_tr["pred_fnat"].sum() * 0.1).backward()
    grads = [p.grad for p in m_st.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)

    # 2. Partial confidence collation (plddt-only, None entry, full AF3 dict) & SplitModality model forward
    N = 16
    base = _make_all_atom_batch(B=1, N_ab=8, N_ag=8, seed=707)

    def _mk_rec(conf_list):
        return {
            "complex_key": "test_cpx",
            "num_residues": N,
            "decoy_coords14": base["coords14"].repeat(3, 1, 1, 1).half(),
            "decoy_atom14_mask": base["atom14_mask"].repeat(3, 1, 1),
            "aatype": base["aatype"][0],
            "chain_type": base["chain_type"][0],
            "subchain_type": base["subchain_type"][0],
            "cdr_mask": base["cdr_mask"][0],
            "cdr_code": base["cdr_code"][0],
            "peptide_bond_mask": base["peptide_bond_mask"][0],
            "gt_coords14": base["coords14"][0].half(),
            "gt_atom14_mask": base["atom14_mask"][0],
            "gt_res_mask": base["valid_mask"][0],
            "dockq": torch.tensor([0.6, 0.2, 0.1]),
            "dockq_f1": torch.tensor([0.6, 0.2, 0.1]),
            "fnat": torch.tensor([0.7, 0.3, 0.1]),
            "irmsd": torch.tensor([1.5, 4.5, 12.0]),
            "conf": conf_list,
        }

    # Mix: partial DR60-like plddt-only, None (surf), and full AF3 dict
    r_mixed = _mk_rec([
        {"plddt_f16": torch.full((N,), 88.0, dtype=torch.float16), "mean_plddt": 88.0, "model_name": "m0"},
        None,
        {
            "plddt_f16": torch.full((N,), 91.0, dtype=torch.float16),
            "pae_u8": torch.full((N, N), 24, dtype=torch.uint8),
            "cp_u8": torch.full((N, N), 120, dtype=torch.uint8),
            "iptm": 0.68,
            "ptm": 0.81,
        },
    ])
    col = _collate_allatom([(r_mixed, [0, 1, 2], base["esm_feat"][0])], include_targets=True, include_conf=True)
    cc = col["cofold_conf"]
    assert torch.equal(cc["has_plddt"], torch.tensor([True, False, True]))
    assert torch.equal(cc["has_pae"], torch.tensor([False, False, True]))
    assert torch.equal(cc["has_iptm"], torch.tensor([False, False, True]))

    # Strictly pLDDT-only pool (no PAE anywhere -> pae_u8 is None)
    r_dr60 = _mk_rec([{"plddt_f16": torch.full((N,), 82.0, dtype=torch.float16), "mean_plddt": 82.0} for _ in range(3)])
    col_dr60 = _collate_allatom([(r_dr60, [0, 1, 2], base["esm_feat"][0])], include_targets=False, include_conf=True)
    assert col_dr60["cofold_conf"]["pae_u8"] is None

    m_un = EquiPairQARanker(
        d_single=96,
        d_pair=48,
        depth=2,
        num_heads=4,
        d_tri=16,
        d_vec=8,
        d_quad=4,
        max_ab=56,
        max_ag=64,
        use_cofold_conf=True,
        use_split_conf_masks=True,
        use_dist_heads=False,
        use_atomic_iface=True,
        strip_monomer_shortcuts=True,
        use_rel_score_head=False,
        d_atom=48,
        n_atom_layers=2,
    ).eval()
    with torch.no_grad():
        out_mix = m_un(
            coords14=col["coords14"].float(),
            atom14_mask=col["atom14_mask"],
            aatype=col["aatype"],
            chain_type=col["chain_type"],
            cdr_mask=col["cdr_mask"],
            valid_mask=col["valid_mask"],
            peptide_bond_mask=col["peptide_bond_mask"],
            subchain_type=col["subchain_type"],
            cdr_code=col["cdr_code"],
            esm_feat=col["esm_feat"],
            cofold_conf=col["cofold_conf"],
            pool_slices=col["pool_slices"],
        )
        out_dr = m_un(
            coords14=col_dr60["coords14"].float(),
            atom14_mask=col_dr60["atom14_mask"],
            aatype=col_dr60["aatype"],
            chain_type=col_dr60["chain_type"],
            cdr_mask=col_dr60["cdr_mask"],
            valid_mask=col_dr60["valid_mask"],
            peptide_bond_mask=col_dr60["peptide_bond_mask"],
            subchain_type=col_dr60["subchain_type"],
            cdr_code=col_dr60["cdr_code"],
            esm_feat=col_dr60["esm_feat"],
            cofold_conf=col_dr60["cofold_conf"],
            pool_slices=col_dr60["pool_slices"],
        )
    assert torch.isfinite(out_mix["score"]).all()
    assert torch.isfinite(out_dr["score"]).all()

    # 3. Verify legacy v2.0 default state_dict still loads strictly
    m_v20 = EquiPairQARanker(d_single=96, d_pair=48, depth=2, num_heads=4, d_tri=16, d_vec=8, d_quad=4)
    sd_v20 = m_v20.state_dict()
    assert "rel_score_head.0.weight" in sd_v20
    assert not any(k.startswith("atom_gnn.") for k in sd_v20)
    m_v20_reload = EquiPairQARanker(d_single=96, d_pair=48, depth=2, num_heads=4, d_tri=16, d_vec=8, d_quad=4)
    m_v20_reload.load_state_dict(sd_v20, strict=True)

    # 4. Verify bfloat16 autocast forward/backward compatibility on AllAtomBipartiteInterfaceGNN
    m_st.train()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        o_amp = m_st(**batch)
        loss_amp = o_amp["score"].sum()
    loss_amp.backward()
    assert torch.isfinite(o_amp["score"]).all()


def test_v22_thermo_prior_se3_and_modality_norm():
    # 1. Exact SE(3) invariance + pocket parity + bfloat16 backward for Struct & Unified v2.2
    for use_conf in (False, True):
        m = EquiPairQARanker(
            d_single=96,
            d_pair=48,
            depth=2,
            num_heads=4,
            d_tri=16,
            d_vec=8,
            d_quad=4,
            max_ab=56,
            max_ag=64,
            use_cofold_conf=use_conf,
            use_split_conf_masks=use_conf,
            use_dist_heads=False,
            use_atomic_iface=True,
            use_rel_score_head=False,
            use_thermo_prior=True,
            esm_bottleneck_dim=16,
            interface_only_pool=True,
            d_atom=48,
            n_atom_layers=2,
            drop=0.0,
            attn_drop=0.0,
            drop_path=0.0,
            ab_aa_drop=0.0,
            ag_aa_drop=0.0,
            ab_esm_drop=0.0,
            ag_esm_drop=0.0,
        ).eval()

        batch = _make_all_atom_batch(B=2, seed=505)
        N = batch["coords14"].shape[1]
        conf = (
            {
                "plddt": torch.full((2, N), 85.0),
                "pae": torch.full((2, N, N), 4.0),
                "contact_prob": torch.full((2, N, N), 0.4),
                "iptm": torch.tensor([0.65, 0.45]),
                "ptm": torch.tensor([0.78, 0.62]),
                "has_conf": torch.tensor([True, True]),
                "has_plddt": torch.tensor([True, True]),
                "has_pae": torch.tensor([True, True]),
                "has_iptm": torch.tensor([True, True]),
            }
            if use_conf
            else None
        )
        with torch.no_grad():
            o1 = m(**batch, cofold_conf=conf, pool_slices=[(0, 2)])
            Q = _rand_rot(seed=717)
            b_rot = dict(batch)
            b_rot["coords14"] = (batch["coords14"] @ Q.T + torch.tensor([14.0, -9.0, 21.0])) * batch["atom14_mask"].unsqueeze(-1).float()
            o2 = m(**b_rot, cofold_conf=conf, pool_slices=[(0, 2)])
            pkt = m.precompute_pocket_tensors(
                coords14=batch["coords14"],
                atom14_mask=batch["atom14_mask"],
                aatype=batch["aatype"],
                chain_type=batch["chain_type"],
                cdr_mask=batch["cdr_mask"],
                valid_mask=batch["valid_mask"],
                peptide_bond_mask=batch["peptide_bond_mask"],
                subchain_type=batch["subchain_type"],
                cdr_code=batch["cdr_code"],
                cofold_conf=conf,
            )
            o_pkt = m.forward_from_pocket(pkt, esm_feat=batch["esm_feat"], augment_se3=True, pool_slices=[(0, 2)])

        assert (o1["score"] - o2["score"]).abs().max().item() < 1e-4
        assert (o1["score"] - o_pkt["score"]).abs().max().item() < 1e-4
        assert torch.isfinite(o1["score"]).all()

        # Verify active-modality normalized confidence retains calibrated amplitude for pLDDT-only vs full AF3
        if use_conf:
            conf_pl_only = {
                "plddt": torch.full((2, N), 85.0),
                "iptm": torch.zeros((2,)),
                "ptm": torch.zeros((2,)),
                "has_conf": torch.tensor([True, True]),
                "has_plddt": torch.tensor([True, True]),
                "has_pae": torch.tensor([False, False]),
                "has_iptm": torch.tensor([False, False]),
            }
            conf_none = {
                "plddt": torch.zeros((2, N)),
                "has_conf": torch.tensor([False, False]),
                "has_plddt": torch.tensor([False, False]),
                "has_pae": torch.tensor([False, False]),
                "has_iptm": torch.tensor([False, False]),
            }
            with torch.no_grad():
                o_pl = m(**batch, cofold_conf=conf_pl_only, pool_slices=[(0, 2)])
                o_no = m(**batch, cofold_conf=conf_none, pool_slices=[(0, 2)])
            assert (o_pl["score"] - o_no["score"]).mean().item() > 0.30

        m.train()
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            o_tr = m(**batch, cofold_conf=conf, pool_slices=[(0, 2)])
            loss = o_tr["score"].sum() + o_tr["pred_fnat"].sum() * 0.1
        loss.backward()
        assert torch.isfinite(o_tr["score"]).all()

    # 2. Verify PageRank-augmented score_pool_boltzmann finite & SE(3) invariant
    b1 = _make_all_atom_batch(B=1, seed=808)
    pool = torch.cat([b1["coords14"], b1["coords14"], b1["coords14"]], dim=0)
    pool[1, 20:] += torch.tensor([0.0, 2.0, 0.0])
    pool[2, 20:] += torch.tensor([0.0, 14.0, 0.0])
    sim = compute_pool_pose_similarity(pool, b1["chain_type"][0], b1["valid_mask"][0])
    fe = score_pool_boltzmann(torch.tensor([0.55, 0.50, 0.25]), torch.tensor([0.05, 0.05, 0.08]), sim, beta_ent=0.10, tau_q=0.8)
    assert torch.isfinite(fe["score_fe"]).all() and fe["score_fe"].shape == (3,)


def test_v23_multiscale_thermo_dist_and_adaptive_boltzmann():
    # 1. SE(3) invariance, pocket parity, bfloat16 backward, and pLDDT sensitivity with use_dist_heads=True + thermo_v23=True
    for use_conf in (False, True):
        m = EquiPairQARanker(
            d_single=96,
            d_pair=48,
            depth=2,
            num_heads=4,
            d_tri=16,
            d_vec=8,
            d_quad=4,
            max_ab=80,
            max_ag=96,
            use_cofold_conf=use_conf,
            use_split_conf_masks=use_conf,
            use_dist_heads=True,
            use_atomic_iface=True,
            use_rel_score_head=False,
            use_thermo_prior=True,
            thermo_v23=True,
            esm_bottleneck_dim=16,
            interface_only_pool=True,
            d_atom=48,
            n_atom_layers=2,
            drop=0.0,
            attn_drop=0.0,
            drop_path=0.0,
            ab_aa_drop=0.0,
            ag_aa_drop=0.0,
            ab_esm_drop=0.0,
            ag_esm_drop=0.0,
        ).eval()

        batch = _make_all_atom_batch(B=2, seed=612)
        N = batch["coords14"].shape[1]
        conf = (
            {
                "plddt": torch.stack([torch.full((N,), 92.0), torch.full((N,), 79.0)], dim=0),
                "pae": torch.full((2, N, N), 4.0),
                "contact_prob": torch.full((2, N, N), 0.4),
                "iptm": torch.tensor([0.65, 0.45]),
                "ptm": torch.tensor([0.78, 0.62]),
                "has_conf": torch.tensor([True, True]),
                "has_plddt": torch.tensor([True, True]),
                "has_pae": torch.tensor([True, True]),
                "has_iptm": torch.tensor([True, True]),
            }
            if use_conf
            else None
        )
        with torch.no_grad():
            o1 = m(**batch, cofold_conf=conf, pool_slices=[(0, 2)])
            Q = _rand_rot(seed=919)
            b_rot = dict(batch)
            b_rot["coords14"] = (batch["coords14"] @ Q.T + torch.tensor([-11.0, 15.0, 7.0])) * batch["atom14_mask"].unsqueeze(-1).float()
            o2 = m(**b_rot, cofold_conf=conf, pool_slices=[(0, 2)])
            pkt = m.precompute_pocket_tensors(
                coords14=batch["coords14"],
                atom14_mask=batch["atom14_mask"],
                aatype=batch["aatype"],
                chain_type=batch["chain_type"],
                cdr_mask=batch["cdr_mask"],
                valid_mask=batch["valid_mask"],
                peptide_bond_mask=batch["peptide_bond_mask"],
                subchain_type=batch["subchain_type"],
                cdr_code=batch["cdr_code"],
                cofold_conf=conf,
            )
            o_pkt = m.forward_from_pocket(pkt, esm_feat=batch["esm_feat"], augment_se3=True, pool_slices=[(0, 2)])

        assert (o1["score"] - o2["score"]).abs().max().item() < 1e-4
        assert (o1["score"] - o_pkt["score"]).abs().max().item() < 1e-4
        assert torch.isfinite(o1["score"]).all() and torch.isfinite(o1["q_analyt"]).all()

        if use_conf:
            conf_pl_only = {
                "plddt": torch.stack([torch.full((N,), 93.0), torch.full((N,), 78.0)], dim=0),
                "iptm": torch.zeros((2,)),
                "ptm": torch.zeros((2,)),
                "has_conf": torch.tensor([True, True]),
                "has_plddt": torch.tensor([True, True]),
                "has_pae": torch.tensor([False, False]),
                "has_iptm": torch.tensor([False, False]),
            }
            with torch.no_grad():
                o_pl = m(**batch, cofold_conf=conf_pl_only, pool_slices=[(0, 2)])
            assert float(o_pl["score"][0] - o_pl["score"][1]) > 0.10

        m.train()
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            o_tr = m(**batch, cofold_conf=conf, pool_slices=[(0, 2)])
            loss = o_tr["score"].sum() + o_tr["pred_fnat"].sum() * 0.1 + o_tr["dist_err_logits"].sum() * 0.01
        loss.backward()
        assert torch.isfinite(o_tr["score"]).all()

    # 2. Verify landscape-adaptive Boltzmann preserves single-funnel Val(68)-like scores identically
    q_sf = torch.linspace(0.85, 0.70, 10)
    sig_sf = torch.full((10,), 0.05)
    sim_sf = torch.full((10, 10), 0.84)
    sim_sf.fill_diagonal_(1.0)
    fe_sf = score_pool_boltzmann(q_sf, sig_sf, sim_sf, beta_ent=0.35, tau_q=0.5)
    assert torch.allclose(fe_sf["score_fe"], q_sf, atol=1e-6)

    # Multi-epitope K=25 pool applies Boltzmann basin adjustment
    sim_me = torch.full((25, 25), 0.35)
    sim_me.fill_diagonal_(1.0)
    sim_me[2:10, 2:10] = 0.85
    q_me = torch.linspace(0.45, 0.25, 25)
    fe_me = score_pool_boltzmann(q_me, torch.full((25,), 0.05), sim_me, beta_ent=0.35, tau_q=0.5)
    assert not torch.allclose(fe_me["score_fe"], q_me, atol=1e-3)

    # 3. Verify backward compatibility: strict=True load of v2.2 config (thermo_v23=False) still succeeds
    m_v22 = EquiPairQARanker(
        d_single=96, d_pair=48, depth=2, num_heads=4, d_tri=16, d_vec=8, d_quad=4,
        use_dist_heads=False, use_atomic_iface=True, use_rel_score_head=False, use_thermo_prior=True,
    )
    sd_v22 = m_v22.state_dict()
    m_v22_reload = EquiPairQARanker(
        d_single=96, d_pair=48, depth=2, num_heads=4, d_tri=16, d_vec=8, d_quad=4,
        use_dist_heads=False, use_atomic_iface=True, use_rel_score_head=False, use_thermo_prior=True,
    )
    m_v22_reload.load_state_dict(sd_v22, strict=True)


def test_v24_two_scale_funnel_renormalization_se3_invariance():
    # 1. Funnel coherence order parameter & combine_two_scale_scores regimes
    q_ma = torch.tensor([0.55, 0.35, 0.25, 0.45])
    sig_ma = torch.full((4,), 0.05)
    q_mi = torch.tensor([0.25, 0.65, 0.45, 0.35])
    sig_mi = torch.full((4,), 0.04)

    # K=1 exact identity
    q1, s1 = combine_two_scale_scores(q_ma[:1], sig_ma[:1], q_mi[:1], sig_mi[:1], torch.ones((1, 1)))
    assert torch.allclose(q1, q_ma[:1]) and torch.allclose(s1, sig_ma[:1])

    # Multi-epitope regime s_min <= 0.45 -> w_funnel == 0.0 (pure macro + active Boltzmann)
    sim_multi = torch.tensor([
        [1.0, 0.82, 0.10, 0.15],
        [0.82, 1.0, 0.12, 0.18],
        [0.10, 0.12, 1.0, 0.78],
        [0.15, 0.18, 0.78, 1.0],
    ])
    smin_m, wf_m = compute_funnel_coherence(sim_multi)
    assert float(smin_m.item()) < 0.11 and float(wf_m.item()) == 0.0
    q_multi, _ = combine_two_scale_scores(q_ma, sig_ma, q_mi, sig_mi, sim_multi)
    assert torch.argmax(q_multi).item() == torch.argmax(q_ma).item()

    # Variance-matched pLDDT-only calibration flips tie/low macro toward strong pLDDT separation
    pl_mean = torch.tensor([0.81, 0.83, 0.82, 0.92])
    q_pl, _ = combine_two_scale_scores(q_ma, sig_ma, q_mi, sig_mi, sim_multi, plddt_mean=pl_mean, is_plddt_only=True)
    assert torch.argmax(q_pl).item() == 3

    # Single-funnel regime s_min >= 0.65 -> w_funnel == 1.0 (pure micro, Boltzmann d_multi == 0)
    sim_funnel = torch.full((4, 4), 0.70)
    sim_funnel.fill_diagonal_(1.0)
    smin_f, wf_f = compute_funnel_coherence(sim_funnel)
    assert float(smin_f.item()) >= 0.69 and float(wf_f.item()) == 1.0
    q_fun, s_fun = combine_two_scale_scores(q_ma, sig_ma, q_mi, sig_mi, sim_funnel)
    assert torch.argmax(q_fun).item() == torch.argmax(q_mi).item()
    fe_fun = score_pool_boltzmann(q_fun, s_fun, sim_funnel, beta_ent=0.35, tau_q=0.50)
    assert torch.allclose(fe_fun["score_fe"], q_fun, atol=1e-6)

    # 2. End-to-end independent per-decoy SE(3) invariance of Two-Scale + Boltzmann
    m_mac = EquiPairQARanker(
        d_single=64, d_pair=32, depth=2, num_heads=4, d_tri=16, d_vec=8, d_quad=4,
        use_dist_heads=False, use_atomic_iface=True, use_rel_score_head=False, use_thermo_prior=True,
        drop=0.0, attn_drop=0.0, drop_path=0.0, ab_aa_drop=0.0, ag_aa_drop=0.0, ab_esm_drop=0.0, ag_esm_drop=0.0,
    ).eval()
    m_mic = EquiPairQARanker(
        d_single=64, d_pair=32, depth=2, num_heads=4, d_tri=16, d_vec=8, d_quad=4,
        use_dist_heads=True, use_atomic_iface=True, use_rel_score_head=False, use_thermo_prior=True, thermo_v23=True,
        drop=0.0, attn_drop=0.0, drop_path=0.0, ab_aa_drop=0.0, ag_aa_drop=0.0, ab_esm_drop=0.0, ag_esm_drop=0.0,
    ).eval()
    b_pool = _make_all_atom_batch(B=4, seed=2024)
    b_rot = dict(b_pool)
    Q = torch.stack([_rand_rot(seed=100 + k) for k in range(4)], dim=0)
    t = torch.tensor([[12.0, -4.0, 8.0], [-7.0, 15.0, 3.0], [5.0, 9.0, -11.0], [-14.0, -6.0, 2.0]])
    b_rot["coords14"] = (torch.einsum("bxy,bnay->bnax", Q, b_pool["coords14"]) + t[:, None, None, :]) * b_pool["atom14_mask"].unsqueeze(-1).float()
    with torch.no_grad():
        om1, omi1 = m_mac(**b_pool), m_mic(**b_pool)
        om2, omi2 = m_mac(**b_rot), m_mic(**b_rot)
        sim1 = compute_pool_pose_similarity(b_pool["coords14"], b_pool["chain_type"][0], b_pool["valid_mask"][0])
        sim2 = compute_pool_pose_similarity(b_rot["coords14"], b_rot["chain_type"][0], b_rot["valid_mask"][0])
        q_c1, s_c1 = combine_two_scale_scores(om1["score"], om1["sigma"], omi1["score"], omi1["sigma"], sim1)
        q_c2, s_c2 = combine_two_scale_scores(om2["score"], om2["sigma"], omi2["score"], omi2["sigma"], sim2)
        fe1 = score_pool_boltzmann(q_c1, s_c1, sim1, beta_ent=0.26, tau_q=0.50)["score_fe"]
        fe2 = score_pool_boltzmann(q_c2, s_c2, sim2, beta_ent=0.26, tau_q=0.50)["score_fe"]
    assert (q_c1 - q_c2).abs().max().item() < 1e-4
    assert (fe1 - fe2).abs().max().item() < 1e-4
