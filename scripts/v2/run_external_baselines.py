#!/usr/bin/env python3
"""Unified evaluator for QA-B (v1), AF3 Confidence, AbPoolRank, and ABAG-Rank (noESM) on *_allatom.pt splits."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.models.equiqa_ranker import EquiQARanker
from qab_v1_features import _extract_hv_ln, _load_mpnn, build_chain_and_res_idx, extract_gt_free_physics_and_forces_chunk


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    vals = x[order]
    i, n = 0, len(x)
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
    rx, ry = _rankdata(x), _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 1e-12 else 0.0


def summarize_method(recs: List[dict], scores_list: List[np.ndarray]) -> Dict[str, dict]:
    per = []
    for rec, sc in zip(recs, scores_list):
        dq = rec["dockq"].numpy()
        ir = rec["irmsd"].numpy()
        bb = rec["n_bb_clash_30"].numpy()
        top1 = int(np.argmax(sc))
        ora = int(np.argmax(dq))
        per.append({
            "pdb_id": rec["pdb_id"],
            "ab_modality": rec.get("ab_modality", "VH_VL"),
            "is_novel_ag": bool(rec.get("is_novel_ag", False)),
            "is_strict_disjoint": bool(rec.get("is_strict_disjoint", True)),
            "is_mixed23": bool(dq.min() < 0.23 <= dq.max()),
            "spread": float(dq.max() - dq.min()),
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
        })

    def _agg(sub: List[dict]) -> dict:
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
        }

    return {
        "All": _agg(per),
        "VHH": _agg([x for x in per if x["ab_modality"] == "VHH"]),
        "VH_VL": _agg([x for x in per if x["ab_modality"] != "VHH"]),
        "NovelAg": _agg([x for x in per if x["is_novel_ag"]]),
        "StrictDisjoint": _agg([x for x in per if x["is_strict_disjoint"]]),
        "Mixed23": _agg([x for x in per if x["is_mixed23"]]),
        "Spread15": _agg([x for x in per if x["spread"] >= 0.15]),
    }


def _eval_qab_v1_single(recs: List[dict], ckpt_path: Path, mpnn_dir: Path, dev: torch.device, log_progress: bool = True) -> List[np.ndarray]:
    """Evaluate exact frozen QA-B (v1) EquiQARanker using GT-free MPNN force + h_V features."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("model_cfg", ckpt.get("cfg", {}))
    sd = ckpt.get("ema_state", ckpt.get("model_state", ckpt.get("state_dict")))
    model = EquiQARanker(**cfg).to(dev).eval()
    model.load_state_dict(sd, strict=True)
    mpnn, pmu = _load_mpnn(mpnn_dir, dev)

    scores_out: List[np.ndarray] = []
    chunk_k = 10
    for idx, r in enumerate(recs, 1):
        bb = r["decoy_coords14"][:, :, :4, :].float().to(dev)
        m4 = r["decoy_atom14_mask"][:, :, :4].bool()
        valid_1d = m4.all(dim=-1).all(dim=0).to(dev)
        K, N = bb.shape[:2]
        aa_1d = r["aatype"].long().to(dev)
        ct_1d = r["chain_type"].long().to(dev)
        cids = list(r["chain_ids"])
        ce_1d, ri_1d = build_chain_and_res_idx(cids)
        ce_dev = ce_1d.to(dev)
        ri_dev = ri_1d.to(dev)

        ff_chunks: List[torch.Tensor] = []
        hv_chunks: List[torch.Tensor] = []
        for s0 in range(0, K, chunk_k):
            bb_ch = bb[s0:s0 + chunk_k]
            Bk = bb_ch.shape[0]
            res = extract_gt_free_physics_and_forces_chunk(bb_ch, ct_1d, aa_1d, cids, valid_1d, mpnn, pmu)
            ff_ch = torch.cat([
                res["scalars"], res["f_cpx_loc"], res["f_dlb_loc"], res["f_clash_loc"], res["clash_stats"]
            ], dim=-1).float()
            ff_chunks.append(ff_ch)
            with torch.no_grad():
                hv_ch = _extract_hv_ln(
                    mpnn, pmu, bb_ch,
                    aa_1d.unsqueeze(0).expand(Bk, N),
                    ce_dev.unsqueeze(0).expand(Bk, N),
                    ri_dev.unsqueeze(0).expand(Bk, N),
                    valid_1d.unsqueeze(0).expand(Bk, N),
                ).float()
            hv_chunks.append(hv_ch)

        ff_all = torch.cat(ff_chunks, dim=0)
        hv_all = torch.cat(hv_chunks, dim=0)
        cdr_b = r["cdr_mask"].bool().to(dev).unsqueeze(0).expand(K, N)
        pb_b = r["peptide_bond_mask"].bool().to(dev).unsqueeze(0).expand(K, max(1, N - 1))
        with torch.no_grad():
            out = model(
                coords=bb,
                force_feat=ff_all,
                aatype=aa_1d.unsqueeze(0).expand(K, N),
                chain_type=ct_1d.unsqueeze(0).expand(K, N),
                cdr_mask=cdr_b,
                valid_mask=valid_1d.unsqueeze(0).expand(K, N),
                peptide_bond_mask=pb_b,
                mpnn_hv=hv_all,
                group_shape=(1, K),
            )
        scores_out.append(out["score"].float().cpu().numpy().astype(np.float32))
        if log_progress and (idx % 50 == 0 or idx == len(recs)):
            print(f"[QA-B v1] {idx}/{len(recs)}", flush=True)
    return scores_out


def _qab_chunk_worker(args_t: Tuple[str, bool, int, int, str, str]) -> List[np.ndarray]:
    split_pt_s, only_disjoint_430, s0, s1, ckpt_s, mpnn_s = args_t
    torch.set_num_threads(2)
    recs = torch.load(split_pt_s, weights_only=False)
    if only_disjoint_430:
        recs = [r for r in recs if not r.get("in_val68", False)]
    return _eval_qab_v1_single(recs[s0:s1], Path(ckpt_s), Path(mpnn_s), torch.device("cpu"), log_progress=False)


def eval_qab_v1(
    recs: List[dict],
    ckpt_path: Path,
    mpnn_dir: Path,
    dev: torch.device,
    workers: int = 1,
    split_pt: str = "",
    only_disjoint_430: bool = False,
) -> List[np.ndarray]:
    if dev.type == "cpu" and workers > 1 and len(recs) >= 4 and split_pt:
        nw = min(workers, len(recs))
        chunk_sz = (len(recs) + nw - 1) // nw
        shards = [(split_pt, only_disjoint_430, s, min(len(recs), s + chunk_sz), str(ckpt_path), str(mpnn_dir)) for s in range(0, len(recs), chunk_sz)]
        out: List[np.ndarray] = []
        with ProcessPoolExecutor(max_workers=nw, mp_context=multiprocessing.get_context("spawn")) as ex:
            for res in ex.map(_qab_chunk_worker, shards):
                out.extend(res)
        print(f"[QA-B v1] {len(recs)}/{len(recs)} done ({nw} CPU workers)", flush=True)
        return out
    return _eval_qab_v1_single(recs, ckpt_path, mpnn_dir, dev, log_progress=True)


def _eval_abpoolrank_single(recs: List[dict], abpool_src: Path, mode: str = "both") -> List[np.ndarray]:
    """Exact replica of AbPoolRank `Descriptor` + `pair_matrices` + `pool_features` + `SelectorModel`."""
    from scipy.spatial import cKDTree
    sys.path.insert(0, str(abpool_src))
    from abpoolrank.select.descriptors import CUT, MIN_AB_CA, MIN_AG_CA, SOFT_D0, SOFT_W, Descriptor
    from abpoolrank.select.features import pool_features
    from abpoolrank.select.model import SelectorModel
    from abpoolrank.select.pairwise import pair_matrices

    sel_both = SelectorModel.load(model="both")
    sel_vhh = SelectorModel.load(model="vhh-only")
    sel_pair = SelectorModel.load(model="paired-only")

    scores_out: List[np.ndarray] = []
    for r in recs:
        c14 = r["decoy_coords14"].float().numpy()  # [K, N, 14, 3]
        m14 = r["decoy_atom14_mask"].bool().numpy()
        ct = r["chain_type"].long().numpy()
        cids = r["chain_ids"]
        K, N = c14.shape[:2]

        ab_mask = ct == 0
        ag_mask = ct == 1
        descs: List[Optional[Descriptor]] = []
        for k in range(K):
            # Heavy atoms matching AbPoolRank descriptors.py
            ab_pts, ab_keys = [], []
            ag_pts, ag_keys = [], []
            for ri in range(N):
                rk = (cids[ri], ri + 1)
                pts = c14[k, ri, m14[k, ri]]
                if pts.shape[0] == 0:
                    continue
                if ab_mask[ri]:
                    ab_pts.append(pts)
                    ab_keys.extend([rk] * pts.shape[0])
                else:
                    ag_pts.append(pts)
                    ag_keys.extend([rk] * pts.shape[0])
            if not ab_pts or not ag_pts:
                descs.append(None)
                continue
            A = np.concatenate(ab_pts, axis=0)
            G = np.concatenate(ag_pts, axis=0)
            soft: dict = {}
            epi, pairs, para = set(), set(), set()
            nbrs = cKDTree(A).query_ball_tree(cKDTree(G), SOFT_D0 + 4.0 * SOFT_W)
            for ia, js in enumerate(nbrs):
                for jg in js:
                    d = float(np.linalg.norm(A[ia] - G[jg]))
                    w = 1.0 / (1.0 + math.exp((d - SOFT_D0) / SOFT_W))
                    if w >= 1e-3:
                        soft[ag_keys[jg]] = soft.get(ag_keys[jg], 0.0) + w
                    if d <= CUT:
                        epi.add(ag_keys[jg])
                        pairs.add((ab_keys[ia], ag_keys[jg]))
                        para.add(ab_keys[ia])
            ab_ca = {(cids[ri], ri + 1): c14[k, ri, 1] for ri in range(N) if ab_mask[ri] and m14[k, ri, 1]}
            ag_ca = {(cids[ri], ri + 1): c14[k, ri, 1] for ri in range(N) if ag_mask[ri] and m14[k, ri, 1]}
            if len(ab_ca) < MIN_AB_CA or len(ag_ca) < MIN_AG_CA:
                descs.append(None)
            else:
                descs.append(Descriptor(frozenset(epi), frozenset(pairs), frozenset(para), soft, ab_ca, ag_ca))

        mats = pair_matrices(descs, channels=("geom_sim", "epi_jac"))
        codes = np.zeros((K,), dtype=np.int64)  # single predictor pool -> srcbal == pss as documented
        X = pool_features(mats["geom_sim"], mats["epi_jac"], codes, n_sources=1)
        if mode == "matched":
            sel = sel_vhh if r.get("ab_modality") == "VHH" else sel_pair
        else:
            sel = sel_both
        sc = sel.predict(X)
        scores_out.append(sc)
    return scores_out


def _abpool_chunk_worker(args_t: Tuple[str, bool, int, int, str, str]) -> List[np.ndarray]:
    split_pt_s, only_disjoint_430, s0, s1, abpool_s, mode = args_t
    torch.set_num_threads(2)
    recs = torch.load(split_pt_s, weights_only=False)
    if only_disjoint_430:
        recs = [r for r in recs if not r.get("in_val68", False)]
    return _eval_abpoolrank_single(recs[s0:s1], Path(abpool_s), mode=mode)


def eval_abpoolrank(
    recs: List[dict],
    abpool_src: Path,
    mode: str = "both",
    workers: int = 1,
    split_pt: str = "",
    only_disjoint_430: bool = False,
) -> List[np.ndarray]:
    if workers > 1 and len(recs) >= 4 and split_pt:
        nw = min(workers, len(recs))
        chunk_sz = (len(recs) + nw - 1) // nw
        shards = [(split_pt, only_disjoint_430, s, min(len(recs), s + chunk_sz), str(abpool_src), mode) for s in range(0, len(recs), chunk_sz)]
        out: List[np.ndarray] = []
        with ProcessPoolExecutor(max_workers=nw, mp_context=multiprocessing.get_context("spawn")) as ex:
            for res in ex.map(_abpool_chunk_worker, shards):
                out.extend(res)
        return out
    return _eval_abpoolrank_single(recs, abpool_src, mode=mode)


@torch.no_grad()
def eval_abag_rank_noesm(recs: List[dict], abag_repo: Path, ckpt_path: Path, dev: torch.device) -> List[np.ndarray]:
    """Exact replica of ABAG-Rank (noESM) inference from AF3 PAE + CA dist + 1-hot + [iptm, ptm]."""
    sys.path.insert(0, str(abag_repo))
    from src.data.triangular_positional_encoding import triangular_encode_features
    from src.models.deep_set import DeepSet

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    if any(k.startswith("module.") for k in sd):
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
    in_dim = int(sd["phi.0.weight"].shape[1])
    # Detect phi & rho dims directly from state_dict
    phi_dims = []
    idx = 0
    while f"phi.{idx}.weight" in sd:
        phi_dims.append(int(sd[f"phi.{idx}.weight"].shape[0]))
        idx += 4
    rho_dims = []
    idx = 0
    while f"rho.{idx}.weight" in sd:
        out_f = int(sd[f"rho.{idx}.weight"].shape[0])
        if f"rho.{idx + 3}.weight" not in sd:
            break
        rho_dims.append(out_f)
        idx += 3
    agg = "attn_pool_concat_stats" if "pool_q" in sd else "concat_stats"
    rho_in = int(sd["rho.0.weight"].shape[1])
    base_rho = phi_dims[-1] * 4 + 1 if agg == "attn_pool_concat_stats" else phi_dims[-1] * 3 + 1
    sample_dim = rho_in - base_rho

    model = DeepSet(
        input_dim=in_dim,
        phi_hidden_dims=phi_dims,
        rho_hidden_dims=rho_dims,
        output_dim=1,
        aggregator=agg,
        sample_level_dim=sample_dim,
    ).to(dev).eval()
    model.load_state_dict(sd, strict=True)

    scores_out: List[np.ndarray] = []
    for r in recs:
        c14 = r["decoy_coords14"].float().numpy()  # [K, N, 14, 3]
        ct = r["chain_type"].long().numpy()
        aa = r["aatype"].long().numpy().clip(0, 20)
        K, N = c14.shape[:2]

        ab_idx = np.where(ct == 0)[0]
        ag_idx = np.where(ct == 1)[0]
        # Reorder indices to [ab_idx, ag_idx] matching preprocess_inference.py
        new_order = np.concatenate([ab_idx, ag_idx])
        aa_ord = aa[new_order]
        non_x = aa_ord < 20
        n_ab = len(ab_idx)
        n_ag = len(ag_idx)
        inter_i_base = np.repeat(np.arange(n_ab), n_ag)
        inter_j_base = np.tile(np.arange(n_ab, n_ab + n_ag), n_ab)
        valid_pair = non_x[inter_i_base] & non_x[inter_j_base]

        # Extract interchain PAE across all K samples for col_mean centering
        confs = r.get("conf", [])
        pae_all = []
        for k in range(K):
            if k < len(confs) and "pae_u8" in confs[k]:
                pm = confs[k]["pae_u8"].numpy().astype(np.float32) / 8.0
                pm_ord = pm[np.ix_(new_order, new_order)]
                pae_all.append(pm_ord[inter_i_base, inter_j_base])
            else:
                pae_all.append(np.zeros_like(inter_i_base, dtype=np.float32))
        pae_stack = np.stack(pae_all, axis=0)  # [K, n_ab*n_ag]
        pae_col_mean = pae_stack.mean(axis=0)

        old_to_new = np.full(len(aa_ord), -1, dtype=np.int64)
        nx_pos = np.where(non_x)[0]
        old_to_new[nx_pos] = np.arange(len(nx_pos))

        feats_list = []
        lengths = []
        sf_list = []
        for k in range(K):
            ca_ord = c14[k, new_order, 1]
            ca_dist = np.linalg.norm(ca_ord[inter_i_base] - ca_ord[inter_j_base], axis=-1).astype(np.float32)

            ii = old_to_new[inter_i_base[valid_pair]]
            jj = old_to_new[inter_j_base[valid_pair]]
            cd = ca_dist[valid_pair]
            pv = pae_stack[k][valid_pair]
            pm_f = pae_col_mean[valid_pair]
            aa_nx = aa_ord[non_x]

            dmask = cd <= 12.0
            if not dmask.any():
                dmask = np.zeros_like(cd, dtype=bool)
                dmask[int(np.argmin(cd))] = True

            ii = ii[dmask]
            jj = jj[dmask]
            cd = cd[dmask]
            pc = (pv[dmask] - pm_f[dmask])
            pm_f = pm_f[dmask]

            # Build [5 + 42, M] matching use_ca=True, use_pae=True, feature_centering=True, use_one_hot=True
            oh_i = np.eye(21, dtype=np.float32)[aa_nx[ii]].T
            oh_j = np.eye(21, dtype=np.float32)[aa_nx[jj]].T
            base = np.vstack([
                np.stack([ii.astype(np.float32), jj.astype(np.float32), pm_f, pc, cd], axis=0),
                oh_i,
                oh_j,
            ])
            base = triangular_encode_features(base)
            # If checkpoint excluded CA or one-hot or used extra dims, slice cleanly? Wait: assert exact match!
            assert base.shape[0] == in_dim, f"ABAG-Rank dim mismatch: got {base.shape[0]}, ckpt expects {in_dim}"
            feats_list.append(torch.from_numpy(base).float())
            lengths.append(base.shape[1])
            if sample_dim == 2:
                c = confs[k] if k < len(confs) else {}
                sf_list.append(torch.tensor([float(c.get("iptm", 0.0)), float(c.get("ptm", 0.0))], dtype=torch.float32))

        max_l = max(lengths)
        pad = torch.zeros((1, K, max_l, in_dim), dtype=torch.float32, device=dev)
        len_t = torch.tensor([lengths], dtype=torch.long, device=dev)
        for k in range(K):
            pad[0, k, :lengths[k]] = feats_list[k].T.to(dev)
        sf_t = torch.stack(sf_list, dim=0).unsqueeze(0).to(dev) if sample_dim == 2 else None
        pred = model(pad, len_t, sample_features=sf_t).squeeze(0).squeeze(-1).cpu().numpy()
        scores_out.append(pred)
    return scores_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_pt", type=str, required=True)
    ap.add_argument("--out_json", type=str, required=True)
    ap.add_argument("--out_scores_pt", type=str, default="")
    ap.add_argument("--qab_ckpt", type=str, default="")
    ap.add_argument("--mpnn_dir", type=str, default="")
    ap.add_argument("--abpool_src", type=str, default="")
    ap.add_argument("--abag_repo", type=str, default="")
    ap.add_argument("--abag_ckpt", type=str, default="")
    ap.add_argument("--workers", type=int, default=1, help="CPU shard workers for QA-B v1 & AbPoolRank")
    ap.add_argument("--only_disjoint_430", action="store_true", help="Filter out in_val68 for AF3-Dedup-430")
    args = ap.parse_args()

    recs = torch.load(args.split_pt, weights_only=False)
    if args.only_disjoint_430:
        recs = [r for r in recs if not r.get("in_val68", False)]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: Dict[str, object] = {"split": args.split_pt, "n_complexes": len(recs)}
    saved_scores: Dict[str, Dict[str, np.ndarray]] = {}

    def _record(name: str, sc_list: List[np.ndarray]) -> None:
        results[name] = summarize_method(recs, sc_list)
        saved_scores[name] = {r["complex_key"]: np.asarray(sc, dtype=np.float32) for r, sc in zip(recs, sc_list)}

    # Confidence baselines (when available)
    if recs and "conf" in recs[0] and recs[0]["conf"]:
        c0 = recs[0]["conf"][0]
        if "ranking_score" in c0:
            _record("af3_ranking_score", [np.array([float(c["ranking_score"]) for c in r["conf"]], dtype=np.float32) for r in recs])
        if "abag_pair_iptm_mean" in c0:
            _record("af3_abag_pair_iptm", [np.array([float(c["abag_pair_iptm_mean"]) for c in r["conf"]], dtype=np.float32) for r in recs])
        if "plddt_f16" in c0:
            _record("af3_mean_plddt", [np.array([float(c["plddt_f16"].float().mean()) for c in r["conf"]], dtype=np.float32) for r in recs])
        if "model_name" in c0:
            _record("af3_official_rank", [np.linspace(1.0, 0.0, len(r["conf"]), dtype=np.float32) for r in recs])

    if args.qab_ckpt and Path(args.qab_ckpt).exists():
        assert args.mpnn_dir and Path(args.mpnn_dir).exists(), f"Missing --mpnn_dir for QA-B v1: {args.mpnn_dir}"
        _record("QA_B_v1", eval_qab_v1(recs, Path(args.qab_ckpt), Path(args.mpnn_dir), dev, workers=args.workers, split_pt=args.split_pt, only_disjoint_430=args.only_disjoint_430))
        print("Finished QA-B v1", flush=True)

    if args.abpool_src and Path(args.abpool_src).exists():
        _record("AbPoolRank_both", eval_abpoolrank(recs, Path(args.abpool_src), mode="both", workers=args.workers, split_pt=args.split_pt, only_disjoint_430=args.only_disjoint_430))
        _record("AbPoolRank_matched", eval_abpoolrank(recs, Path(args.abpool_src), mode="matched", workers=args.workers, split_pt=args.split_pt, only_disjoint_430=args.only_disjoint_430))
        print("Finished AbPoolRank", flush=True)

    has_pae = bool(recs and recs[0].get("conf") and ("pae_u8" in recs[0]["conf"][0]))
    if has_pae and args.abag_repo and args.abag_ckpt and Path(args.abag_ckpt).exists():
        _record("ABAG_Rank_noESM", eval_abag_rank_noesm(recs, Path(args.abag_repo), Path(args.abag_ckpt), dev))
        print("Finished ABAG-Rank noESM", flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    if args.out_scores_pt:
        Path(args.out_scores_pt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved_scores, args.out_scores_pt)
    print(json.dumps({k: v.get("All") if isinstance(v, dict) and "All" in v else v for k, v in results.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
