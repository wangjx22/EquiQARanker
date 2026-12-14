#!/usr/bin/env python3
"""Single-pass Locked Test(519) evaluation for ForceEqui-QA (Track 1 QA-B, Track 2 FR-D2 K=1, and Unified K=10)."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import build_gt_interface_mask  # noqa: E402
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from dhn_jit.models.force_equiframe_refiner import ForceEquiRefiner  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_locked_test import _parse_test_complex  # noqa: E402
from eval_metrics_v2 import (  # noqa: E402
    K_IFACE,
    PHYSICAL_AVG_KEYS,
    compute_single_metrics,
    eval_anti_goodhart_gates,
    paired_bootstrap_summary,
    summarize_eval_rows,
)
from eval_val_energy_gated_refiner import _clash_totals, _cn_rmse_single, geodesic_manifold_interp  # noqa: E402
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import (  # noqa: E402
    _compute_per_res_clash_stats_and_force,
    _load_mpnn,
    extract_gt_free_physics_and_forces_chunk,
)
from extract_synth_neg_cache import _extract_hv_ln  # noqa: E402


def _spearman_1d(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return None
    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(a, dtype=np.float64)
        ranks[order] = np.arange(len(a), dtype=np.float64)
        _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
        for idx_v, cnt in enumerate(counts):
            if cnt > 1:
                m = inv == idx_v
                ranks[m] = ranks[m].mean()
        return ranks
    rx = _rank(xa); ry = _rank(ya)
    rx -= rx.mean(); ry -= ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return None if den < 1e-12 else float((rx * ry).sum() / den)


def _worker(
    gpu_id: int,
    rank_idx: int,
    n_workers: int,
    qa_ckpt_path: str,
    fr_ckpt_path: str,
    prep_dir_str: str,
    tmp_path_str: str,
    q: Any,
) -> None:
    try:
        t0 = time.time()
        prep_dir = Path(prep_dir_str)

        # Parse all Test complexes BEFORE CUDA init using local ProcessPool inside rank 0?
        # Even simpler: parse sequentially only our ~130 complexes (~0.8s) or pass parsed shard!
        # Let's parse only our shard from manifest_test_LOCKED.json cleanly without nested pools:
        man_rows = json.loads((prep_dir / "manifest_test_LOCKED.json").read_text())
        by_ck: Dict[str, List[Dict[str, Any]]] = {}
        for r in man_rows:
            by_ck.setdefault(r["complex_key"], []).append(r)
        all_cks = sorted(by_ck.keys())
        my_cks = all_cks[rank_idx::n_workers]

        my_cpx: List[Tuple[str, List[Dict[str, Any]]]] = []
        for ck in my_cks:
            ck_out, items, err = _parse_test_complex((ck, by_ck[ck]))
            if err is not None:
                raise RuntimeError(f"Failed parsing {ck}: {err}")
            my_cpx.append((ck_out, sorted(items, key=lambda x: x["id"])))

        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)

        qa_ck = torch.load(qa_ckpt_path, map_location="cpu", weights_only=False)
        qa_model = EquiQARanker(**qa_ck["model_cfg"]).to(dev).eval()
        qa_model.load_state_dict(qa_ck["ema_state"], strict=True)
        qa_use_hv = bool(qa_ck["model_cfg"].get("use_mpnn_hv", False))
        assert not bool(qa_ck["model_cfg"].get("use_set_rank", False)), "Fast batch eval expects individual QA-B scorer"

        fr_ck = torch.load(fr_ckpt_path, map_location="cpu", weights_only=False)
        fr_model = ForceEquiRefiner(**fr_ck["model_cfg"]).to(dev).eval()
        fr_model.load_state_dict(fr_ck["ema_state"], strict=True)

        test_ff = torch.load(prep_dir / "mpnn_force_cache/force_test.pt", map_location="cpu", weights_only=False)["records"]
        test_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_test.pt", map_location="cpu", weights_only=False)["records"] if qa_use_hv else None

        complex_results: List[Dict[str, Any]] = []
        parity_checked = False

        with torch.no_grad():
            for ci, (ck, items) in enumerate(my_cpx):
                K = len(items)
                L = int(items[0]["num_residues"])
                cids = items[0]["chain_ids"]
                ct1 = torch.as_tensor(items[0]["chain_type"]).long().unsqueeze(0).to(dev)
                aa1 = torch.as_tensor(items[0]["aatype"]).long().unsqueeze(0).to(dev)
                cdr1 = torch.as_tensor(items[0]["cdr_mask"]).bool().unsqueeze(0).to(dev)
                vd1 = torch.ones((1, L), dtype=torch.bool, device=dev)
                gt1 = torch.as_tensor(items[0]["gt"]).float().unsqueeze(0).to(dev)
                gm1 = torch.as_tensor(items[0]["gt_mask"]).bool().unsqueeze(0).to(dev)
                gt_if = build_gt_interface_mask(gt1, ct1, gm1, cutoff=K_IFACE)[0].bool() & gm1[0]
                ce1, ri1 = build_chain_and_res_idx(cids)
                ce1 = ce1.to(dev).unsqueeze(0)
                ri1 = ri1.to(dev).unsqueeze(0)

                x0_all = torch.stack([torch.as_tensor(it["decoys"][0]).float() for it in items], dim=0).to(dev)  # [K, L, 4, 3]
                pb_all = torch.stack([torch.as_tensor(it["peptide_bond_mask"]).bool() for it in items], dim=0).to(dev) if L > 1 else torch.zeros((K, 0), dtype=torch.bool, device=dev)
                ff0_all = torch.stack([test_ff[it["id"]].float() for it in items], dim=0).to(dev)
                hv0_all = torch.stack([test_hv[it["id"]][:, :128] for it in items], dim=0).to(dev) if test_hv is not None else None

                # 1. Rank K=10 decoys strictly blinded by deterministic random permutation
                rng_shuf = random.Random(20261205 + hash(ck) % 1000000)
                perm = list(range(K))
                rng_shuf.shuffle(perm)
                perm_t = torch.tensor(perm, dtype=torch.long, device=dev)

                q0_shuf = []
                for start in range(0, K, 5):
                    sl = perm_t[start : start + 5]
                    ks = sl.shape[0]
                    sc_s = qa_model(
                        x0_all[sl], ff0_all[sl],
                        aa1.expand(ks, L), ct1.expand(ks, L), cdr1.expand(ks, L), vd1.expand(ks, L),
                        pb_all[sl], mpnn_hv=(hv0_all[sl] if hv0_all is not None else None), group_shape=(ks, 1),
                    )["score"].tolist()
                    q0_shuf.extend(sc_s)

                ties_cpx = int(len(set(round(s, 9) for s in q0_shuf)) < len(q0_shuf))
                q0_orig = [0.0] * K
                for pos, oi in enumerate(perm):
                    q0_orig[oi] = float(q0_shuf[pos])

                # 2. Run FR-D2 batched refinement on chunks of 5 frames
                def _batch_force_fn(xc: torch.Tensor) -> torch.Tensor:
                    res = extract_gt_free_physics_and_forces_chunk(xc, ct1[0], aa1[0], cids, vd1[0], mpnn, pmu)
                    return torch.cat([res["scalars"], res["f_cpx_loc"], res["f_dlb_loc"], res["f_clash_loc"], res["clash_stats"]], dim=-1).float()

                pred_chunks = []
                for start in range(0, K, 5):
                    sl = slice(start, min(K, start + 5))
                    ks = sl.stop - sl.start
                    fine_s = (build_gt_interface_mask(x0_all[sl], ct1.expand(ks, L), vd1.expand(ks, L), cutoff=10.0) | (cdr1 & vd1).expand(ks, L)) & vd1.expand(ks, L)
                    p_chunk, _ = fr_model(
                        x0_all[sl], aa1.expand(ks, L), ct1.expand(ks, L), cdr1.expand(ks, L),
                        fine_s, vd1.expand(ks, L), pb_all[sl], _batch_force_fn, ff0_all[sl],
                    )
                    if (not parity_checked) and rank_idx == 0:
                        p_b1, _ = fr_model(
                            x0_all[0:1], aa1, ct1, cdr1, fine_s[0:1], vd1, pb_all[0:1], _batch_force_fn, ff0_all[0:1],
                        )
                        p_err = float((p_chunk[0] - p_b1[0]).abs().max().item())
                        print(f"[Batched B=5 vs B=1 parity check on {ck}] max_err={p_err:.2e} A", flush=True)
                        assert p_err < 1e-3, f"Batched B=5 parity error: {p_err}"
                        parity_checked = True
                    pred_chunks.append(p_chunk)
                pred1_all = torch.cat(pred_chunks, dim=0)  # [K, L, 4, 3]

                x05_all = geodesic_manifold_interp(x0_all, pred1_all, 0.5)
                x025_all = geodesic_manifold_interp(x0_all, pred1_all, 0.25)

                # 3. Fast guard_only check for all 3 gammas (1.0, 0.5, 0.25) using exact CrysA stats (no MPNN needed!)
                c5_0_list, bb30_0_list, ca36_0_list = [], [], []
                for k_i in range(K):
                    c50, bb0, ca0 = _clash_totals(ff0_all[k_i])
                    c5_0_list.append(c50); bb30_0_list.append(bb0); ca36_0_list.append(ca0)

                def _stats_ok_batch(x_cand: torch.Tensor) -> List[bool]:
                    st, _ = _compute_per_res_clash_stats_and_force(x_cand, ct1.expand(K, L), vd1.expand(K, L), aa1.expand(K, L))
                    oks = []
                    for k_i in range(K):
                        c5_g = float(st[k_i, :, 0].sum().item()) * 0.5
                        bb_g = float(st[k_i, :, 1].sum().item()) * 0.5
                        ca_g = float(st[k_i, :, 2].sum().item()) * 0.5
                        ok = (c5_g <= c5_0_list[k_i] + 0.05) and (bb_g <= bb30_0_list[k_i] + 1e-6) and (ca_g <= ca36_0_list[k_i] + 1e-6)
                        oks.append(ok)
                    return oks

                ok_10 = _stats_ok_batch(pred1_all)
                ok_05 = _stats_ok_batch(x05_all)
                ok_025 = _stats_ok_batch(x025_all)

                # Determine guard_only gamma and also collect which (k_i, g_idx) need QA-B scores for gated_tau_0.02
                guard_g_idx = []
                for k_i in range(K):
                    if ok_10[k_i]:
                        guard_g_idx.append(1)  # 1.0
                    elif ok_05[k_i]:
                        guard_g_idx.append(2)  # 0.5
                    elif ok_025[k_i]:
                        guard_g_idx.append(3)  # 0.25
                    else:
                        guard_g_idx.append(0)  # 0.0

                # Lazy QA-B scoring along g in [1.0, 0.5, 0.25] only for guard-passing candidates until accepted
                gated_g_idx = [0] * K
                cand_stacks = [x0_all, pred1_all, x05_all, x025_all]
                ok_stacks = [None, ok_10, ok_05, ok_025]
                resolved = [False] * K

                for g_i in (1, 2, 3):
                    need_ks = [k_i for k_i in range(K) if (not resolved[k_i]) and ok_stacks[g_i][k_i]]
                    if not need_ks:
                        continue
                    for s0 in range(0, len(need_ks), 5):
                        sub_ks = need_ks[s0 : s0 + 5]
                        ks_t = torch.tensor(sub_ks, dtype=torch.long, device=dev)
                        xc = cand_stacks[g_i][ks_t]
                        ff_c = _batch_force_fn(xc)
                        hv_c = _extract_hv_ln(mpnn, pmu, xc, aa1.expand(len(sub_ks), L), ce1.expand(len(sub_ks), L), ri1.expand(len(sub_ks), L), vd1.expand(len(sub_ks), L)) if qa_use_hv else None
                        sc_c = qa_model(
                            xc, ff_c,
                            aa1.expand(len(sub_ks), L), ct1.expand(len(sub_ks), L), cdr1.expand(len(sub_ks), L), vd1.expand(len(sub_ks), L),
                            pb_all[ks_t], mpnn_hv=hv_c, group_shape=(len(sub_ks), 1),
                        )["score"].tolist()
                        for j, k_i in enumerate(sub_ks):
                            if sc_c[j] - q0_orig[k_i] >= 0.02:
                                gated_g_idx[k_i] = g_i
                                resolved[k_i] = True

                # 4. Evaluate exact metrics for Input, Raw(1.0), Guard-Only, and Q_theta-Gated(0.02)
                frames_out = []
                for k_i, it in enumerate(items):
                    m_in = compute_single_metrics(x0_all[k_i], gt1[0], gm1[0], gt_if, pb_all[k_i], ct1[0], cids, aatype=aa1[0])
                    m_raw = compute_single_metrics(pred1_all[k_i], gt1[0], gm1[0], gt_if, pb_all[k_i], ct1[0], cids, aatype=aa1[0])

                    gg = guard_g_idx[k_i]
                    if gg == 0:
                        m_guard = m_in
                    elif gg == 1:
                        m_guard = m_raw
                    else:
                        m_guard = compute_single_metrics(cand_stacks[gg][k_i], gt1[0], gm1[0], gt_if, pb_all[k_i], ct1[0], cids, aatype=aa1[0])

                    qg = gated_g_idx[k_i]
                    if qg == 0:
                        m_gated = m_in
                    elif qg == 1:
                        m_gated = m_raw
                    elif qg == gg:
                        m_gated = m_guard
                    else:
                        m_gated = compute_single_metrics(cand_stacks[qg][k_i], gt1[0], gm1[0], gt_if, pb_all[k_i], ct1[0], cids, aatype=aa1[0])

                    frames_out.append({
                        "id": it["id"],
                        "q_score": q0_orig[k_i],
                        "guard_gamma_idx": gg,
                        "gated_gamma_idx": qg,
                        "m_in": m_in,
                        "m_raw": m_raw,
                        "m_guard": m_guard,
                        "m_gated": m_gated,
                    })

                complex_results.append({
                    "complex_key": ck,
                    "pdb_id": items[0]["pdb_id"],
                    "folder": items[0]["folder"],
                    "n_res": L,
                    "ties": ties_cpx,
                    "shuf_perm": perm,
                    "shuf_scores": q0_shuf,
                    "frames": frames_out,
                })

                if (ci + 1) % 20 == 0 or (ci + 1) == len(my_cpx):
                    print(f"[GPU {gpu_id}] {ci+1}/{len(my_cpx)} Test complexes ({time.time()-t0:.1f}s)", flush=True)

        torch.save(complex_results, tmp_path_str)
        q.put((gpu_id, tmp_path_str, None))
    except Exception:
        import traceback
        q.put((gpu_id, None, traceback.format_exc()))


def _summarize_k1(complexes: List[Dict[str, Any]], out_key: str, n_boot: int = 2000) -> Dict[str, Any]:
    rows = []
    for c in complexes:
        for f in c["frames"]:
            rows.append({
                "id": f["id"],
                "complex_key": c["complex_key"],
                "pdb_id": c["pdb_id"],
                "folder": c["folder"],
                "n_res": c["n_res"],
                "input": f["m_in"],
                "out": f[out_key],
                "out_fix": f[out_key],
            })
    summ = summarize_eval_rows(rows, n_boot=n_boot)
    gates = eval_anti_goodhart_gates(summ)
    cm_clean = {k: v for k, v in summ["complex_macro"].items() if k not in ("out_fix", "paired_fix")}
    return {
        "n_complexes": len(complexes),
        "n_frames": len(rows),
        "complex_macro": cm_clean,
        "paired_out": summ["complex_macro"]["paired_out"],
        "gates": gates,
    }


def _agg_ms(ms: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(ms))
    cn_n = sum(m["cn_n"] for m in ms)
    sse_gt = sum(m["cn_sse_gt"] for m in ms)
    sse_133 = sum(m["cn_sse_133"] for m in ms)
    out = {k: sum(m[k] for m in ms) / n for k in PHYSICAL_AVG_KEYS}
    out["gt_d_com_iface"] = sum(m["gt_d_com_iface"] for m in ms) / n
    out["cn_n"] = cn_n
    out["cn_sse_gt"] = sse_gt
    out["cn_sse_133"] = sse_133
    out["cn_rmse_gt"] = math.sqrt(sse_gt / max(1, cn_n))
    out["cn_rmse133"] = math.sqrt(sse_133 / max(1, cn_n))
    return out


def _macro_blocks(blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(blocks))
    cn_n = sum(b["cn_n"] for b in blocks)
    sse_gt = sum(b["cn_sse_gt"] for b in blocks)
    sse_133 = sum(b["cn_sse_133"] for b in blocks)
    out = {k: sum(b[k] for b in blocks) / n for k in PHYSICAL_AVG_KEYS}
    out["gt_d_com_iface"] = sum(b["gt_d_com_iface"] for b in blocks) / n
    out["cn_n"] = cn_n
    out["cn_rmse_gt"] = math.sqrt(sse_gt / max(1, cn_n))
    out["cn_rmse133"] = math.sqrt(sse_133 / max(1, cn_n))
    return out


def _summarize_k10(complexes: List[Dict[str, Any]], n_boot: int = 2000) -> Dict[str, Any]:
    nc = len(complexes)
    mean10_blocks = [_agg_ms([f["m_in"] for f in c["frames"]]) for c in complexes]
    mean10_macro = _macro_blocks(mean10_blocks)

    def _eval_sel(idx_fn, m_key: str = "m_in", topk: int = 1) -> Dict[str, Any]:
        blocks = []
        for c in complexes:
            idxs = idx_fn(c)[:topk]
            blocks.append(_agg_ms([c["frames"][i][m_key] for i in idxs]))
        macro = _macro_blocks(blocks)
        paired = {}
        for k, sign in [("dockq", 1.0), ("dockq_f1", 1.0), ("irmsd", -1.0), ("lrmsd", -1.0), ("fnat", 1.0), ("fnat_precision", 1.0), ("bb_clash_30", -1.0)]:
            deltas = [sign * (blocks[i][k] - mean10_blocks[i][k]) for i in range(nc)]
            paired[k] = paired_bootstrap_summary(deltas, n_boot=n_boot)
        gates = eval_anti_goodhart_gates({"complex_macro": {"input": mean10_macro, "out": macro}})
        return {"metrics": macro, "paired_vs_mean10": paired, "gates": gates}

    # Verify zero ties across shuffled order; pick max strictly on shuffled order
    total_ties = sum(c["ties"] for c in complexes)
    def _rank_qa_shuffled(c: Dict[str, Any]) -> List[int]:
        perm = c["shuf_perm"]
        sc = c["shuf_scores"]
        shuf_order = sorted(range(len(perm)), key=lambda j: sc[j], reverse=True)
        return [perm[j] for j in shuf_order]

    or_best_dq = _eval_sel(lambda c: sorted(range(len(c["frames"])), key=lambda i: -c["frames"][i]["m_in"]["dockq"]), "m_in", 1)
    or_best_f1 = _eval_sel(lambda c: sorted(range(len(c["frames"])), key=lambda i: -c["frames"][i]["m_in"]["dockq_f1"]), "m_in", 1)
    or_best_ir = _eval_sel(lambda c: sorted(range(len(c["frames"])), key=lambda i: c["frames"][i]["m_in"]["irmsd"]), "m_in", 1)

    qa_top1 = _eval_sel(_rank_qa_shuffled, "m_in", 1)
    qa_top3 = _eval_sel(_rank_qa_shuffled, "m_in", 3)
    qa_top1_raw = _eval_sel(_rank_qa_shuffled, "m_raw", 1)
    qa_top1_guard = _eval_sel(_rank_qa_shuffled, "m_guard", 1)
    qa_top1_gated = _eval_sel(_rank_qa_shuffled, "m_gated", 1)

    # Paired delta of Unified vs QA-B Top-1
    top1_in_blocks = [_agg_ms([c["frames"][_rank_qa_shuffled(c)[0]]["m_in"]]) for c in complexes]
    top1_guard_blocks = [_agg_ms([c["frames"][_rank_qa_shuffled(c)[0]]["m_guard"]]) for c in complexes]
    top1_gated_blocks = [_agg_ms([c["frames"][_rank_qa_shuffled(c)[0]]["m_gated"]]) for c in complexes]
    paired_guard_vs_qa = {
        k: paired_bootstrap_summary([s * (top1_guard_blocks[i][k] - top1_in_blocks[i][k]) for i in range(nc)], n_boot=n_boot)
        for k, s in [("dockq", 1.0), ("dockq_f1", 1.0), ("irmsd", -1.0), ("lrmsd", -1.0), ("bb_clash_30", -1.0)]
    }
    paired_gated_vs_qa = {
        k: paired_bootstrap_summary([s * (top1_gated_blocks[i][k] - top1_in_blocks[i][k]) for i in range(nc)], n_boot=n_boot)
        for k, s in [("dockq", 1.0), ("dockq_f1", 1.0), ("irmsd", -1.0), ("lrmsd", -1.0), ("bb_clash_30", -1.0)]
    }

    rhos_dq, rhos_f1, rhos_ir = [], [], []
    for c in complexes:
        perm = c["shuf_perm"]
        sc = c["shuf_scores"]
        r1 = _spearman_1d(sc, [c["frames"][p]["m_in"]["dockq"] for p in perm])
        r2 = _spearman_1d(sc, [c["frames"][p]["m_in"]["dockq_f1"] for p in perm])
        r3 = _spearman_1d(sc, [-c["frames"][p]["m_in"]["irmsd"] for p in perm])
        if r1 is not None: rhos_dq.append(r1)
        if r2 is not None: rhos_f1.append(r2)
        if r3 is not None: rhos_ir.append(r3)

    or_gain_dq = max(1e-9, or_best_dq["metrics"]["dockq"] - mean10_macro["dockq"])
    or_gain_f1 = max(1e-9, or_best_f1["metrics"]["dockq_f1"] - mean10_macro["dockq_f1"])
    or_gain_ir = max(1e-9, mean10_macro["irmsd"] - or_best_ir["metrics"]["irmsd"])
    qa_recovery = {
        "dockq": (qa_top1["metrics"]["dockq"] - mean10_macro["dockq"]) / or_gain_dq,
        "dockq_f1": (qa_top1["metrics"]["dockq_f1"] - mean10_macro["dockq_f1"]) / or_gain_f1,
        "irmsd": (mean10_macro["irmsd"] - qa_top1["metrics"]["irmsd"]) / or_gain_ir,
    }

    return {
        "n_complexes": nc,
        "total_ties": total_ties,
        "mean_of_10": mean10_macro,
        "oracle_best10_dockq": or_best_dq["metrics"],
        "oracle_best10_dockq_f1": or_best_f1["metrics"],
        "oracle_best10_irmsd": or_best_ir["metrics"],
        "qa_top1": qa_top1,
        "qa_top3": qa_top3,
        "unified_top1_raw": qa_top1_raw,
        "unified_top1_guard": qa_top1_guard,
        "unified_top1_gated": qa_top1_gated,
        "paired_guard_vs_qa_top1": paired_guard_vs_qa,
        "paired_gated_vs_qa_top1": paired_gated_vs_qa,
        "spearman_rho": {
            "dockq": sum(rhos_dq) / max(1, len(rhos_dq)),
            "dockq_f1": sum(rhos_f1) / max(1, len(rhos_f1)),
            "neg_irmsd": sum(rhos_ir) / max(1, len(rhos_ir)),
        },
        "qa_oracle_recovery_frac": qa_recovery,
    }


def main() -> None:
    """CLI entry point for locked Test(519) Track-1 ranking and Track-2 gated refinement evaluation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-ckpt", required=True)
    ap.add_argument("--fr-ckpt", required=True)
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--route-a-json", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep/route_a_rerank_val_test.json"))
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--gpus", default="0,1,3,4")
    ap.add_argument("--from-cache", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    prep_dir = Path(args.prep_dir)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    assert 5 not in gpus

    raw_cache_p = out_json.parent / "_raw_test_eval_cache.pt"
    if args.from_cache and raw_cache_p.exists():
        all_cpx = torch.load(raw_cache_p, map_location="cpu", weights_only=False)
        print(f"Loaded raw test cache ({len(all_cpx)} complexes) -> {raw_cache_p}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = []
        for k, gid in enumerate(gpus):
            tmp_p = str(out_json.parent / f"_tmp_locked_test_g{gid}.pt")
            p = ctx.Process(target=_worker, args=(gid, k, len(gpus), args.qa_ckpt, args.fr_ckpt, str(prep_dir), tmp_p, q))
            p.start()
            procs.append(p)

        all_cpx: List[Dict[str, Any]] = []
        for _ in gpus:
            gid, tp, err = q.get()
            if err is not None:
                for pp in procs:
                    pp.terminate()
                raise RuntimeError(f"Worker GPU {gid} failed:\n{err}")
            part = torch.load(tp, map_location="cpu", weights_only=False)
            all_cpx.extend(part)
            Path(tp).unlink(missing_ok=True)
        for pp in procs:
            pp.join()

        all_cpx.sort(key=lambda x: x["complex_key"])
        torch.save(all_cpx, raw_cache_p)
        print(f"Saved raw test cache -> {raw_cache_p}", flush=True)
    assert len(all_cpx) == 519, f"Expected 519 complexes, got {len(all_cpx)}"
    assert sum(len(c["frames"]) for c in all_cpx) == 5190
    total_ties = sum(c["ties"] for c in all_cpx)
    assert total_ties == 0, f"Detected {total_ties} ties on Locked Test!"

    # Sanity check Mean-of-10 baseline reproduction
    k10_all = _summarize_k10(all_cpx, n_boot=2000)
    m10 = k10_all["mean_of_10"]
    print(f"[Locked Test(519) Baseline] DockQ={m10['dockq']:.4f} DqF1={m10['dockq_f1']:.4f} iRMSD={m10['irmsd']:.4f} LRMSD={m10['lrmsd']:.4f} BB30={m10['bb_clash_30']:.4f}", flush=True)
    assert abs(m10["dockq"] - 0.6519) < 1e-4, f"Baseline DockQ mismatch: {m10['dockq']}"
    assert abs(m10["irmsd"] - 1.2811) < 1e-4, f"Baseline iRMSD mismatch: {m10['irmsd']}"

    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    test_leak = {x["complex_key"]: x for x in leak["test_per_complex"]}
    cpx_nnd = [c for c in all_cpx if not test_leak[c["complex_key"]].get("is_near_dup_90", False)]
    cpx_seen = [c for c in all_cpx if test_leak[c["complex_key"]].get("is_ag_dup_90", False)]
    cpx_nov = [c for c in all_cpx if not test_leak[c["complex_key"]].get("is_ag_dup_90", False)]
    assert len(cpx_nnd) == 427 and len(cpx_seen) == 261 and len(cpx_nov) == 258

    def _run_subset(sub: List[Dict[str, Any]], n_boot: int) -> Dict[str, Any]:
        return {
            "k1": {
                "raw": _summarize_k1(sub, "m_raw", n_boot=n_boot),
                "guard_only": _summarize_k1(sub, "m_guard", n_boot=n_boot),
                "gated_002": _summarize_k1(sub, "m_gated", n_boot=n_boot),
            },
            "k10": _summarize_k10(sub, n_boot=n_boot),
        }

    # Gamma distributions across 5190 frames
    g_map = {0: "0.0", 1: "1.0", 2: "0.5", 3: "0.25"}
    guard_gammas = {v: 0 for v in g_map.values()}
    gated_gammas = {v: 0 for v in g_map.values()}
    for c in all_cpx:
        for f in c["frames"]:
            guard_gammas[g_map[f["guard_gamma_idx"]]] += 1
            gated_gammas[g_map[f["gated_gamma_idx"]]] += 1

    # Quality bins (both CAPRI & route_a Mean-10 bins)
    capri_bins = {}
    for lbl, lo, hi in [("[0.00, 0.23)", 0.0, 0.23), ("[0.23, 0.49)", 0.23, 0.49), ("[0.49, 0.80)", 0.49, 0.80), ("[0.80, 1.01)", 0.80, 1.01)]:
        sub = [c for c in all_cpx if lo <= (sum(f["m_in"]["dockq"] for f in c["frames"]) / len(c["frames"])) < hi]
        capri_bins[lbl] = _run_subset(sub, n_boot=1000) if sub else {"n_complexes": 0}

    ra_bins = {}
    for lbl, lo, hi in [("[0.00, 0.50)", 0.0, 0.50), ("[0.50, 0.65)", 0.50, 0.65), ("[0.65, 0.80)", 0.65, 0.80), ("[0.80, 1.01)", 0.80, 1.01)]:
        sub = [c for c in all_cpx if lo <= (sum(f["m_in"]["dockq"] for f in c["frames"]) / len(c["frames"])) < hi]
        ra_bins[lbl] = _run_subset(sub, n_boot=1000) if sub else {"n_complexes": 0}

    # Attach Route A Zero-Shot MPNN reference metrics from verified JSON
    ra_ref = {}
    ra_path = Path(args.route_a_json)
    if ra_path.exists():
        ra = json.loads(ra_path.read_text())["test"]
        for sname in ("all_519", "non_near_dup_427", "seen_ag_261", "novel_ag_258"):
            ra_ref[sname] = {
                rn: ra[sname]["rankers"][rn]["top1"]
                for rn in ("mpnn_ll_cpx_union", "mpnn_ll_cpx_all")
                if rn in ra[sname]["rankers"]
            }

    out = {
        "qa_ckpt": args.qa_ckpt,
        "fr_ckpt": args.fr_ckpt,
        "elapsed_sec": time.time() - t_all,
        "gamma_counts_5190": {"guard_only": guard_gammas, "gated_002": gated_gammas},
        "zero_shot_mpnn_ref": ra_ref,
        "subsets": {
            "all_519": {"k1": _run_subset(all_cpx, 2000)["k1"], "k10": k10_all},
            "non_near_dup_427": _run_subset(cpx_nnd, 2000),
            "seen_ag_261": _run_subset(cpx_seen, 2000),
            "novel_ag_258": _run_subset(cpx_nov, 2000),
        },
        "capri_quality_bins": capri_bins,
        "route_a_quality_bins": ra_bins,
    }
    atomic_json(out_json, out)

    # Concise stdout summary
    for sname in ("all_519", "non_near_dup_427", "seen_ag_261", "novel_ag_258"):
        s = out["subsets"][sname]
        print(f"=== {sname} ===", flush=True)
        for kn in ("raw", "guard_only", "gated_002"):
            kr = s["k1"][kn]
            cm = kr["complex_macro"]
            o, inp = cm["out"], cm["input"]
            dp = kr["paired_out"]["dockq"]
            print(f"  K=1 {kn:10s}: Dq={o['dockq']:.4f}({o['dockq']-inp['dockq']:+.4f}, p={dp.get('p_ttest', 1):.2e}) "
                  f"DqF1={o['dockq_f1']:.4f}({o['dockq_f1']-inp['dockq_f1']:+.4f}) "
                  f"iR={o['irmsd']:.4f}({o['irmsd']-inp['irmsd']:+.4f}) "
                  f"LR={o['lrmsd']:.4f}({o['lrmsd']-inp['lrmsd']:+.4f}) "
                  f"BB30={o['bb_clash_30']:.3f}({inp['bb_clash_30']:.3f}) CN={o['cn_rmse_gt']:.4f} g={kr['gates']['n_gates']}/4", flush=True)
        k10 = s["k10"]
        m10_s = k10["mean_of_10"]
        for label, obj in [("K=10 QA-B Top1", k10["qa_top1"]), ("K=10 QA-B Top3", k10["qa_top3"]), ("K=10 Unified(guard)", k10["unified_top1_guard"]), ("K=10 Unified(gated)", k10["unified_top1_gated"])]:
            m = obj["metrics"]
            p_dq = obj["paired_vs_mean10"]["dockq"]
            print(f"  {label:19s}: Dq={m['dockq']:.4f}({m['dockq']-m10_s['dockq']:+.4f}, p={p_dq.get('p_ttest',1):.2e}) "
                  f"DqF1={m['dockq_f1']:.4f}({m['dockq_f1']-m10_s['dockq_f1']:+.4f}) "
                  f"iR={m['irmsd']:.4f}({m['irmsd']-m10_s['irmsd']:+.4f}) "
                  f"LR={m['lrmsd']:.4f}({m['lrmsd']-m10_s['lrmsd']:+.4f}) "
                  f"BB30={m['bb_clash_30']:.3f}({m10_s['bb_clash_30']:.3f}) g={obj['gates']['n_gates']}/4", flush=True)
    print(f"Saved Locked Test(519) report in {out['elapsed_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
