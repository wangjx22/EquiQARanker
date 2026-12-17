#!/usr/bin/env python3
"""Single-pass comprehensive evaluator for EquiPair-QA (v2) vs literature baselines.

Computes:
  - Per-benchmark and per-subset (All, StrictDisjoint, VHH, VH_VL, NovelAg, Mixed23, Spread05, Spread15)
    CAPRI ranking metrics + tie_rate + corr_sc_bb30
  - 2,000-replicate paired complex-level bootstrap 95% CIs on ΔTop1_DockQ & ΔSpearman
  - Two-sided Wilcoxon signed-rank & exact binomial sign-test p-values
  - Live SE(3) invariance gate on 32 random test complexes
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.models.equipair_qa import (
    EquiPairQARanker,
    combine_two_scale_scores,
    compute_pool_pose_similarity,
    score_pool_boltzmann,
)
from train_equipair_qa import _collate_allatom, _gather_esm_full, _pearson, _rankdata, _spearman, _to_device


def _load_models(ckpt_paths: Sequence[Path], dev: torch.device) -> Tuple[List[EquiPairQARanker], dict]:
    models: List[EquiPairQARanker] = []
    cfg0: dict = {}
    for cp in ckpt_paths:
        ckpt = torch.load(cp, map_location="cpu", weights_only=False)
        cfg = ckpt["model_cfg"]
        if not cfg0:
            cfg0 = cfg
        m = EquiQARanker_or_Pair(cfg, ckpt["model_state"], dev)
        models.append(m)
    return models, cfg0


def EquiQARanker_or_Pair(cfg: dict, sd: dict, dev: torch.device) -> EquiPairQARanker:
    m = EquiPairQARanker(**cfg).to(dev).eval()
    m.load_state_dict(sd, strict=True)
    return m


def _extract_plddt_only_info(rec: dict, use_cofold_conf: bool) -> Tuple[Optional[torch.Tensor], bool]:
    """Return full-complex mean pLDDT/100 and True iff pool carries only pLDDT (no PAE/ipTM)."""
    if not use_cofold_conf:
        return None, False
    K = int(rec["dockq"].shape[0])
    cfs = rec.get("conf")
    if not isinstance(cfs, (list, tuple)) or len(cfs) != K:
        return None, False
    if not all(isinstance(c, dict) and (c.get("plddt_f16") is not None) for c in cfs):
        return None, False
    has_only_pl = all(
        (c.get("pae_u8") is None) and ("iptm" not in c) and ("abag_pair_iptm_mean" not in c)
        for c in cfs
    )
    if not has_only_pl:
        return None, False
    pl_vec = torch.tensor([float(c["plddt_f16"].float().mean().item()) / 100.0 for c in cfs], dtype=torch.float32)
    return pl_vec, True


@torch.no_grad()
def _predict_raw_pool_stats(
    models: Sequence[EquiPairQARanker],
    recs: List[dict],
    esm_cache: Optional[Dict[str, torch.Tensor]],
    dev: torch.device,
    use_cofold_conf: bool,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Predict raw ensemble `(q_ens, sig_ens)` on CPU per complex."""
    out_stats: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    chunk_k = 30
    if esm_cache is not None:
        for r in recs:
            if "_esm_full" not in r:
                r["_esm_full"] = _gather_esm_full(r, esm_cache)
    for rec in recs:
        ck = rec["complex_key"]
        K = int(rec["dockq"].shape[0])
        esm_full = _gather_esm_full(rec, esm_cache)
        qs_chunks: List[torch.Tensor] = []
        sigs_chunks: List[torch.Tensor] = []
        for s0 in range(0, K, chunk_k):
            d_idxs = list(range(s0, min(K, s0 + chunk_k)))
            batch = _collate_allatom([(rec, d_idxs, esm_full)], include_targets=False, include_conf=use_cofold_conf)
            b_dev = _to_device(batch, dev)
            qs_m, sigs_m = [], []
            for m in models:
                out = m(
                    coords14=b_dev["coords14"].float(),     # type: ignore[union-attr]
                    atom14_mask=b_dev["atom14_mask"],       # type: ignore[arg-type]
                    aatype=b_dev["aatype"],                 # type: ignore[arg-type]
                    chain_type=b_dev["chain_type"],         # type: ignore[arg-type]
                    cdr_mask=b_dev["cdr_mask"],             # type: ignore[arg-type]
                    valid_mask=b_dev["valid_mask"],         # type: ignore[arg-type]
                    peptide_bond_mask=b_dev["peptide_bond_mask"],  # type: ignore[arg-type]
                    subchain_type=b_dev["subchain_type"],   # type: ignore[arg-type]
                    cdr_code=b_dev["cdr_code"],             # type: ignore[arg-type]
                    esm_feat=b_dev["esm_feat"],             # type: ignore[arg-type]
                    cofold_conf=b_dev["cofold_conf"],       # type: ignore[arg-type]
                    pool_slices=b_dev["pool_slices"],       # type: ignore[arg-type]
                )
                qs_m.append(out["score"].float())
                sigs_m.append(out["sigma"].float())
            qs_chunks.append(torch.stack(qs_m, dim=0))
            sigs_chunks.append(torch.stack(sigs_m, dim=0))
        q_stack = torch.cat(qs_chunks, dim=1)
        s_stack = torch.cat(sigs_chunks, dim=1)
        q_ens = q_stack.mean(dim=0)
        sig_ens = torch.sqrt((s_stack.square() + (q_stack - q_ens.unsqueeze(0)).square()).mean(dim=0).clamp_min(1e-6))
        out_stats[ck] = (q_ens.cpu(), sig_ens.cpu())
    return out_stats


@torch.no_grad()
def predict_ensemble(
    models: Sequence[EquiPairQARanker],
    recs: List[dict],
    esm_cache: Optional[Dict[str, torch.Tensor]],
    dev: torch.device,
    use_cofold_conf: bool,
    boltz_params: Optional[dict] = None,
    micro_models: Optional[Sequence[EquiPairQARanker]] = None,
    precomputed_sims: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]]]:
    """Return raw ensemble `{complex_key: score[K]}` and optional Boltzmann consensus `{complex_key: score_fe[K]}`."""
    raw_scores: Dict[str, np.ndarray] = {}
    fe_scores: Optional[Dict[str, np.ndarray]] = {} if boltz_params is not None else None
    macro_stats = _predict_raw_pool_stats(models, recs, esm_cache, dev, use_cofold_conf)
    micro_stats = (
        _predict_raw_pool_stats(micro_models, recs, esm_cache, dev, use_cofold_conf)
        if (micro_models is not None and len(micro_models) > 0)
        else None
    )

    for rec in recs:
        ck = rec["complex_key"]
        q_ens, sig_ens = macro_stats[ck]
        need_sim = (micro_stats is not None) or (fe_scores is not None and boltz_params is not None)
        sim_pose = None
        if need_sim:
            if precomputed_sims is not None and ck in precomputed_sims:
                sim_pose = precomputed_sims[ck]
            else:
                c14_full = rec["decoy_coords14"].float().to(dev)
                ct_0 = rec["chain_type"].long().to(dev)
                vm_0 = rec["decoy_atom14_mask"][:, :, :4].bool().all(dim=-1).all(dim=0).to(dev)
                sim_pose = compute_pool_pose_similarity(c14_full, ct_0, vm_0).cpu()

        if micro_stats is not None and sim_pose is not None:
            q_mic, sig_mic = micro_stats[ck]
            pl_vec, is_pl_only = _extract_plddt_only_info(rec, use_cofold_conf)
            q_ens, sig_ens = combine_two_scale_scores(
                q_ens, sig_ens, q_mic, sig_mic, sim_pose,
                plddt_mean=pl_vec, is_plddt_only=is_pl_only,
            )

        raw_scores[ck] = q_ens.numpy().astype(np.float32)

        if fe_scores is not None and boltz_params is not None and sim_pose is not None:
            fe = score_pool_boltzmann(
                q_ens,
                sig_ens,
                sim_pose,
                beta_ent=float(boltz_params.get("beta_ent", 0.08)),
                tau_q=float(boltz_params.get("tau_q", 0.50)),
                unc_pen=float(boltz_params.get("unc_pen", 0.0)),
            )
            fe_scores[ck] = fe["score_fe"].numpy().astype(np.float32)

    return raw_scores, fe_scores


def per_complex_rows(recs: List[dict], scores_map: Dict[str, np.ndarray]) -> List[dict]:
    rows: List[dict] = []
    for rec in recs:
        ck = rec["complex_key"]
        if ck not in scores_map:
            continue
        sc = np.asarray(scores_map[ck], dtype=np.float64)
        dq = rec["dockq"].numpy().astype(np.float64)
        ir = rec["irmsd"].numpy().astype(np.float64)
        bb = rec["n_bb_clash_30"].numpy().astype(np.float64)
        top1 = int(np.argmax(sc))
        ora = int(np.argmax(dq))
        is_tie = float(np.sum(np.isclose(sc, sc[top1], rtol=0.0, atol=1e-7)) > 1)
        rows.append({
            "complex_key": ck,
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
            "corr_sc_bb30": _pearson(sc, bb),
            "is_tie": is_tie,
        })
    return rows


def summarize_rows(rows: List[dict]) -> Dict[str, dict]:
    def _agg(sub: List[dict]) -> dict:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "top1_dockq": float(np.mean([x["top1_dockq"] for x in sub])),
            "oracle_dockq": float(np.mean([x["oracle_dockq"] for x in sub])),
            "mean_dockq": float(np.mean([x["mean_dockq"] for x in sub])),
            "regret": float(np.mean([x["regret"] for x in sub])),
            "top1_irmsd": float(np.mean([x["top1_irmsd"] for x in sub])),
            "top1_bb30": float(np.mean([x["top1_bb30"] for x in sub])),
            "hit23": float(np.mean([x["hit23"] for x in sub])),
            "hit49": float(np.mean([x["hit49"] for x in sub])),
            "hit80": float(np.mean([x["hit80"] for x in sub])),
            "spearman": float(np.mean([x["spearman"] for x in sub])),
            "corr_sc_bb30": float(np.mean([x["corr_sc_bb30"] for x in sub])),
            "tie_rate": float(np.mean([x["is_tie"] for x in sub])),
        }

    return {
        "All": _agg(rows),
        "StrictDisjoint": _agg([x for x in rows if x["is_strict_disjoint"]]),
        "VHH": _agg([x for x in rows if x["ab_modality"] == "VHH"]),
        "VH_VL": _agg([x for x in rows if x["ab_modality"] != "VHH"]),
        "NovelAg": _agg([x for x in rows if x["is_novel_ag"]]),
        "Mixed23": _agg([x for x in rows if x["is_mixed23"]]),
        "Spread05": _agg([x for x in rows if x["spread"] >= 0.05]),
        "Spread15": _agg([x for x in rows if x["spread"] >= 0.15]),
    }


def _wilcoxon_two_sided_p(d: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value (normal approx with tie correction)."""
    nz = d[np.abs(d) > 1e-12]
    n = int(nz.size)
    if n < 5:
        return 1.0
    ranks = _rankdata(np.abs(nz)) + 1.0
    w_pos = float(ranks[nz > 0].sum())
    w_neg = float(ranks[nz < 0].sum())
    w = min(w_pos, w_neg)
    mu = 0.25 * n * (n + 1)
    _, counts = np.unique(ranks, return_counts=True)
    tie_corr = float(np.sum(counts ** 3 - counts))
    var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var <= 1e-12:
        return 1.0
    z = (abs(w - mu) - 0.5) / math.sqrt(var)
    return float(math.erfc(max(0.0, z) / math.sqrt(2.0)))


def _exact_sign_test_p(d: np.ndarray) -> float:
    nz = d[np.abs(d) > 1e-12]
    n = int(nz.size)
    if n == 0:
        return 1.0
    k = int(min((nz > 0).sum(), (nz < 0).sum()))
    prob = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n) * 2.0
    return float(min(1.0, prob))


def paired_comparison(
    rows_a: List[dict],
    rows_b: List[dict],
    n_boot: int = 2000,
    seed: int = 20261216,
) -> dict:
    """Compare method A vs baseline B paired by complex_key."""
    map_a = {r["complex_key"]: r for r in rows_a}
    map_b = {r["complex_key"]: r for r in rows_b}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common:
        return {"n": 0}

    dq_a = np.array([map_a[k]["top1_dockq"] for k in common], dtype=np.float64)
    dq_b = np.array([map_b[k]["top1_dockq"] for k in common], dtype=np.float64)
    sp_a = np.array([map_a[k]["spearman"] for k in common], dtype=np.float64)
    sp_b = np.array([map_b[k]["spearman"] for k in common], dtype=np.float64)

    diff_dq = dq_a - dq_b
    diff_sp = sp_a - sp_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    boot_dq = diff_dq[idx].mean(axis=1)
    boot_sp = diff_sp[idx].mean(axis=1)

    return {
        "n": len(common),
        "wins": int((diff_dq > 1e-9).sum()),
        "losses": int((diff_dq < -1e-9).sum()),
        "ties": int((np.abs(diff_dq) <= 1e-9).sum()),
        "delta_top1_dockq": float(diff_dq.mean()),
        "delta_top1_dockq_ci95": [float(np.quantile(boot_dq, 0.025)), float(np.quantile(boot_dq, 0.975))],
        "wilcoxon_p_dockq": _wilcoxon_two_sided_p(diff_dq),
        "sign_p_dockq": _exact_sign_test_p(diff_dq),
        "delta_spearman": float(diff_sp.mean()),
        "delta_spearman_ci95": [float(np.quantile(boot_sp, 0.025)), float(np.quantile(boot_sp, 0.975))],
        "wilcoxon_p_spearman": _wilcoxon_two_sided_p(diff_sp),
    }


@torch.no_grad()
def run_live_se3_gate(
    model: EquiPairQARanker,
    recs: List[dict],
    esm_cache: Optional[Dict[str, torch.Tensor]],
    dev: torch.device,
    use_cofold_conf: bool,
    n_complexes: int = 32,
    micro_model: Optional[EquiPairQARanker] = None,
) -> dict:
    """Assert exact SE(3) score invariance & zero Top-1 flips across random rigid transforms."""
    rng = np.random.default_rng(20261216)
    pick_idxs = rng.choice(len(recs), size=min(n_complexes, len(recs)), replace=False)
    max_diff = 0.0
    n_flips = 0
    for idx in pick_idxs:
        rec = recs[int(idx)]
        K = int(rec["dockq"].shape[0])
        esm_full = _gather_esm_full(rec, esm_cache)
        batch = _collate_allatom([(rec, list(range(K)), esm_full)], include_targets=False, include_conf=use_cofold_conf)
        b_dev = _to_device(batch, dev)
        c14 = b_dev["coords14"].float()         # type: ignore[union-attr]
        m14 = b_dev["atom14_mask"]              # type: ignore[assignment]
        R = EquiPairQARanker._sample_random_so3(K, dev, torch.float32)
        t = torch.randn((K, 3), device=dev, dtype=torch.float32) * 15.0
        c14_rot = (torch.einsum("bxy,bnay->bnax", R, c14) + t[:, None, None, :]) * m14.unsqueeze(-1).float()  # type: ignore[union-attr]

        kw = {
            "atom14_mask": m14,
            "aatype": b_dev["aatype"],
            "chain_type": b_dev["chain_type"],
            "cdr_mask": b_dev["cdr_mask"],
            "valid_mask": b_dev["valid_mask"],
            "peptide_bond_mask": b_dev["peptide_bond_mask"],
            "subchain_type": b_dev["subchain_type"],
            "cdr_code": b_dev["cdr_code"],
            "esm_feat": b_dev["esm_feat"],
            "cofold_conf": b_dev["cofold_conf"],
            "pool_slices": b_dev["pool_slices"],
        }
        o1 = model(coords14=c14, **kw)
        o2 = model(coords14=c14_rot, **kw)
        s1_t, sig1_t = o1["score"].float(), o1["sigma"].float()
        s2_t, sig2_t = o2["score"].float(), o2["sigma"].float()
        if micro_model is not None:
            om1 = micro_model(coords14=c14, **kw)
            om2 = micro_model(coords14=c14_rot, **kw)
            ct_0 = rec["chain_type"].long().to(dev)
            vm_0 = m14[:, :, :4].bool().all(dim=-1).all(dim=0)
            sim1 = compute_pool_pose_similarity(c14, ct_0, vm_0)
            sim2 = compute_pool_pose_similarity(c14_rot, ct_0, vm_0)
            s1_t, _ = combine_two_scale_scores(s1_t, sig1_t, om1["score"].float(), om1["sigma"].float(), sim1)
            s2_t, _ = combine_two_scale_scores(s2_t, sig2_t, om2["score"].float(), om2["sigma"].float(), sim2)
        s1 = s1_t.cpu().numpy()
        s2 = s2_t.cpu().numpy()
        max_diff = max(max_diff, float(np.abs(s1 - s2).max()))
        if int(np.argmax(s1)) != int(np.argmax(s2)):
            n_flips += 1

    assert max_diff < 1e-4, f"SE(3) gate failed: max_abs_diff={max_diff:.6e}"
    assert n_flips == 0, f"SE(3) gate Top-1 flips: {n_flips}"
    return {"n_complexes": int(len(pick_idxs)), "max_abs_diff": float(max_diff), "n_top1_flips": int(n_flips), "status": "PASS"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_dir", type=str, default="")
    ap.add_argument("--esm_cache", type=str, default="")
    ap.add_argument("--out_json", type=str, required=True)
    ap.add_argument("--struct_ckpts", type=str, default="", help="Comma-separated EquiPair-QA-Struct macro checkpoints")
    ap.add_argument("--struct_micro_ckpts", type=str, default="", help="Optional EquiPair-QA-Struct micro-refinement checkpoints")
    ap.add_argument("--unified_ckpts", type=str, default="", help="Comma-separated EquiPair-QA-Unified macro checkpoints")
    ap.add_argument("--unified_micro_ckpts", type=str, default="", help="Optional EquiPair-QA-Unified micro-refinement checkpoints")
    ap.add_argument("--ablation_ckpts", type=str, default="", help="Comma-separated name:ckpt_path")
    ap.add_argument("--ext_scores_dir", type=str, default="")
    ap.add_argument("--boltz_params_json", type=str, default="")
    ap.add_argument("--boltz_struct_json", type=str, default="")
    ap.add_argument("--boltz_unified_json", type=str, default="")
    ap.add_argument("--only_benchmarks", type=str, default="", help="Comma-separated score_stem filter")
    ap.add_argument("--merge_shard_jsons", type=str, default="", help="Comma-separated shard JSON paths to merge")
    args = ap.parse_args()

    if args.merge_shard_jsons.strip():
        merged: Dict[str, object] = {"benchmarks": {}}
        for sp_str in [x.strip() for x in args.merge_shard_jsons.split(",") if x.strip()]:
            d = json.loads(Path(sp_str).read_text())
            for k in ("boltz_struct_params", "boltz_unified_params", "se3_gate"):
                if k in d and d[k] is not None:
                    merged[k] = d[k]
            for b_k, b_v in d.get("benchmarks", {}).items():
                if b_k not in merged["benchmarks"]:  # type: ignore[operator]
                    merged["benchmarks"][b_k] = b_v  # type: ignore[index]
                else:
                    merged["benchmarks"][b_k]["methods"].update(b_v.get("methods", {}))  # type: ignore[index]
                    merged["benchmarks"][b_k]["paired_stats"].update(b_v.get("paired_stats", {}))  # type: ignore[index]
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(merged, f, indent=2)
        print(f"Merged {len(merged['benchmarks'])} benchmark shards -> {args.out_json}", flush=True)
        return

    if not args.splits_dir or (not args.struct_ckpts.strip() and not args.ablation_ckpts.strip()):
        raise ValueError("--splits_dir and at least one checkpoint group are required unless --merge_shard_jsons is set")

    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_dir = Path(args.splits_dir)
    esm_cache = torch.load(args.esm_cache, weights_only=False) if (args.esm_cache and Path(args.esm_cache).exists()) else None
    default_boltz = json.loads(Path(args.boltz_params_json).read_text()) if (args.boltz_params_json and Path(args.boltz_params_json).exists()) else {"beta_ent": 0.03, "tau_q": 0.80, "unc_pen": 0.0}
    boltz_struct = json.loads(Path(args.boltz_struct_json).read_text()) if (args.boltz_struct_json and Path(args.boltz_struct_json).exists()) else default_boltz
    boltz_unified = json.loads(Path(args.boltz_unified_json).read_text()) if (args.boltz_unified_json and Path(args.boltz_unified_json).exists()) else default_boltz

    struct_paths = [Path(p.strip()) for p in args.struct_ckpts.split(",") if p.strip()]
    struct_micro_paths = [Path(p.strip()) for p in args.struct_micro_ckpts.split(",") if p.strip()]
    unified_paths = [Path(p.strip()) for p in args.unified_ckpts.split(",") if p.strip()]
    unified_micro_paths = [Path(p.strip()) for p in args.unified_micro_ckpts.split(",") if p.strip()]
    ablation_specs: List[Tuple[str, Path]] = []
    for item in [x.strip() for x in args.ablation_ckpts.split(",") if x.strip()]:
        label, path = item.split(":")
        ablation_specs.append((label, Path(path)))

    benchmarks = [
        ("AF3-Dedup-430", "af3_dedup_439_allatom.pt", True, "af3_dedup_430"),
        ("Locked-Test(519)", "locked_test519_allatom.pt", False, "locked_test519"),
        ("DeepRank-Ab-AF3-60", "deeprank_af3_test60_allatom.pt", False, "deeprank_af3_test60"),
        ("AF3-Ext-Val", "af3_ext_val_allatom.pt", False, "af3_ext_val"),
        ("Val(68)", "val68_allatom.pt", False, "val68"),
    ]

    ext_dir = Path(args.ext_scores_dir) if args.ext_scores_dir else None
    out: Dict[str, object] = {
        "boltz_struct_params": boltz_struct,
        "boltz_unified_params": boltz_unified,
        "benchmarks": {},
    }

    only_set = {x.strip() for x in args.only_benchmarks.split(",") if x.strip()}
    se3_done = False
    for b_name, fn, filter_val68, score_stem in benchmarks:
        if only_set and score_stem not in only_set:
            continue
        sp = splits_dir / fn
        if not sp.exists():
            continue
        recs = torch.load(sp, weights_only=False)
        if filter_val68:
            recs = [r for r in recs if not r.get("in_val68", False)]

        sim_cache: Dict[str, torch.Tensor] = {}
        for rec in recs:
            c14_full = rec["decoy_coords14"].float().to(dev)
            ct_0 = rec["chain_type"].long().to(dev)
            vm_0 = rec["decoy_atom14_mask"][:, :, :4].bool().all(dim=-1).all(dim=0).to(dev)
            sim_cache[rec["complex_key"]] = compute_pool_pose_similarity(c14_full, ct_0, vm_0).cpu()

        method_scores: Dict[str, Dict[str, np.ndarray]] = {}
        if ext_dir is not None:
            for suf in (f"{score_stem}_scores.pt", f"{score_stem}_deeprank_scores.pt"):
                ep = ext_dir / suf
                if ep.exists():
                    loaded = torch.load(ep, weights_only=False)
                    for m_k, sc_map in loaded.items():
                        method_scores[m_k] = sc_map

        def _run_group(paths: List[Path], uconf_default: bool) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], bool]:
            ms, cfg = _load_models(paths, dev)
            uc = bool(cfg.get("use_cofold_conf", uconf_default))
            stats = _predict_raw_pool_stats(ms, recs, esm_cache, dev, uc)
            del ms
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            return stats, uc

        # Live SE(3) gate on 32 complexes (loaded sequentially in minimal VRAM)
        if (not se3_done) and b_name == "AF3-Dedup-430" and struct_paths:
            m_mac, cfg_mac = _load_models([struct_paths[0]], dev)
            m_mic = _load_models([struct_micro_paths[0]], dev)[0][0] if struct_micro_paths else None
            out["se3_gate"] = run_live_se3_gate(
                m_mac[0], recs, esm_cache, dev,
                bool(cfg_mac.get("use_cofold_conf", False)),
                n_complexes=32, micro_model=m_mic,
            )
            del m_mac, m_mic
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            se3_done = True

        # Evaluate EquiPair-QA-Struct (+Boltz) with optional two-scale micro ensemble
        if struct_paths:
            st_mac_stats, _ = _run_group(struct_paths, False)
            st_mic_stats, _ = _run_group(struct_micro_paths, False) if struct_micro_paths else (None, False)
            sc_st, sc_st_b = {}, {}
            for rec in recs:
                ck = rec["complex_key"]
                q_e, s_e = st_mac_stats[ck]
                if st_mic_stats is not None:
                    q_e, s_e = combine_two_scale_scores(q_e, s_e, st_mic_stats[ck][0], st_mic_stats[ck][1], sim_cache[ck])
                sc_st[ck] = q_e.numpy().astype(np.float32)
                sc_st_b[ck] = score_pool_boltzmann(
                    q_e, s_e, sim_cache[ck],
                    beta_ent=float(boltz_struct.get("beta_ent", 0.08)),
                    tau_q=float(boltz_struct.get("tau_q", 0.50)),
                    unc_pen=float(boltz_struct.get("unc_pen", 0.0)),
                )["score_fe"].numpy().astype(np.float32)
            method_scores["EquiPair_QA_Struct"] = sc_st
            method_scores["EquiPair_QA_Struct_Boltz"] = sc_st_b

        # Evaluate EquiPair-QA-Unified (+Boltz) with optional two-scale micro ensemble + pLDDT-only calibration
        if unified_paths:
            un_mac_stats, _ = _run_group(unified_paths, True)
            un_mic_stats, _ = _run_group(unified_micro_paths, True) if unified_micro_paths else (None, True)
            sc_un, sc_un_b = {}, {}
            for rec in recs:
                ck = rec["complex_key"]
                q_e, s_e = un_mac_stats[ck]
                if un_mic_stats is not None:
                    pl_vec, is_pl_only = _extract_plddt_only_info(rec, True)
                    q_e, s_e = combine_two_scale_scores(
                        q_e, s_e, un_mic_stats[ck][0], un_mic_stats[ck][1], sim_cache[ck],
                        plddt_mean=pl_vec, is_plddt_only=is_pl_only,
                    )
                sc_un[ck] = q_e.numpy().astype(np.float32)
                sc_un_b[ck] = score_pool_boltzmann(
                    q_e, s_e, sim_cache[ck],
                    beta_ent=float(boltz_unified.get("beta_ent", 0.08)),
                    tau_q=float(boltz_unified.get("tau_q", 0.50)),
                    unc_pen=float(boltz_unified.get("unc_pen", 0.0)),
                )["score_fe"].numpy().astype(np.float32)
            method_scores["EquiPair_QA_Unified"] = sc_un
            method_scores["EquiPair_QA_Unified_Boltz"] = sc_un_b

        # Evaluate single-seed ablations / M1..M3 sequentially
        for ab_name, ab_path in ablation_specs:
            ab_stats, _ = _run_group([ab_path], False)
            method_scores[ab_name] = {ck: v[0].numpy().astype(np.float32) for ck, v in ab_stats.items()}

        rows_by_m: Dict[str, List[dict]] = {}
        summ_by_m: Dict[str, dict] = {}
        for m_name, sc_map in method_scores.items():
            rows = per_complex_rows(recs, sc_map)
            rows_by_m[m_name] = rows
            summ_by_m[m_name] = summarize_rows(rows)

        # Paired statistical comparisons vs baselines
        comps: Dict[str, dict] = {}
        focus_ours = [m for m in ("EquiPair_QA_Struct", "EquiPair_QA_Struct_Boltz", "EquiPair_QA_Unified", "EquiPair_QA_Unified_Boltz") if m in rows_by_m]
        ref_baselines = [m for m in ("QA_B_v1", "af3_ranking_score", "af3_abag_pair_iptm", "af3_mean_plddt", "af3_official_rank", "AbPoolRank_both", "AbPoolRank_matched", "ABAG_Rank_noESM", "DeepRank_Ab_EGNN") if m in rows_by_m]
        for mo in focus_ours:
            comps[mo] = {}
            for mb in ref_baselines:
                comps[mo][f"vs_{mb}__All"] = paired_comparison(rows_by_m[mo], rows_by_m[mb])
                mix_a = [x for x in rows_by_m[mo] if x["is_mixed23"]]
                mix_b = [x for x in rows_by_m[mb] if x["is_mixed23"]]
                if mix_a and mix_b:
                    comps[mo][f"vs_{mb}__Mixed23"] = paired_comparison(mix_a, mix_b)

        out["benchmarks"][b_name] = {  # type: ignore[index]
            "n_complexes": len(recs),
            "methods": summ_by_m,
            "paired_stats": comps,
        }
        print(f"Evaluated {b_name} ({len(recs)} complexes, {len(summ_by_m)} methods)", flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved full benchmark report JSON -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
