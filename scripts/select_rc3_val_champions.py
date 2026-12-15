#!/usr/bin/env python3
"""Strict Val(68)-only model & multi-seed ensemble selection (no holdout peeking)."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
_SRC_OR_CODE = CODE_ROOT / "src" if (CODE_ROOT / "src").is_dir() else CODE_ROOT / "code"
sys.path.insert(0, str(_SRC_OR_CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_metrics_v2 import eval_anti_goodhart_gates  # noqa: E402
from eval_rc3_blind_benchmarks import _auroc_auprc, _load_model, _score_complex, _spearman_1d  # noqa: E402
from train_rc3_dynamics_qa import _compute_target  # noqa: E402


@torch.no_grad()
def eval_val68_ensemble(
    ckpt_paths: List[Path],
    val_records: List[Dict[str, Any]],
    val_force: Dict[str, torch.Tensor],
    val_hv: Dict[str, torch.Tensor],
    val_metrics: Dict[str, Dict[str, Any]],
    nov_keys: set,
    synth_clash: Dict[str, List[Dict[str, Any]]],
    synth_meta: Dict[str, List[Dict[str, Any]]],
    dev: torch.device,
    beta_unc: float = 0.0,
) -> Dict[str, Any]:
    models = [_load_model(p, dev)[0] for p in ckpt_paths]
    per_c_rows = []
    ties = 0
    pool_top_scores, pool_labels = [], []

    for r in val_records:
        ck = r["complex_key"]
        n = int(r["num_residues"])
        K = len(r["frames"])
        rng_shuf = random.Random(20261205 + hash(ck) % 1000000)
        perm = list(range(K))
        rng_shuf.shuffle(perm)

        coords = r["decoys"][perm].float().to(dev)
        ff = torch.stack([val_force[f"{ck}_f{int(r['frames'][i]):03d}"] for i in perm], dim=0).to(dev)
        hv = torch.stack([val_hv[f"{ck}_f{int(r['frames'][i]):03d}"][:, :128] for i in perm], dim=0).to(dev)
        aa = r["aatype"].long().unsqueeze(0).expand(K, n).to(dev)
        ct = r["chain_type"].long().unsqueeze(0).expand(K, n).to(dev)
        cdr = r["cdr_mask"].bool().unsqueeze(0).expand(K, n).to(dev)
        vd = torch.ones((K, n), dtype=torch.bool, device=dev)
        pb = r["peptide_bond_masks"][perm].bool().to(dev) if n > 1 else torch.zeros((K, 0), dtype=torch.bool, device=dev)

        mu_s, sig_s, sel_s = _score_complex(models, coords, ff, aa, ct, cdr, vd, pb, hv, beta_unc=beta_unc)
        if len(set(round(s, 9) for s in sel_s)) < len(sel_s):
            ties += 1
        best_pos = max(range(K), key=lambda i: sel_s[i])
        best_orig_i = perm[best_pos]

        m_frames = val_metrics[ck]["frames"]
        keys_avg = ("dockq", "dockq_f1", "irmsd", "lrmsd", "fnat", "fnat_precision", "cb_precision", "cb_f1", "bb_clash_30", "ca_clash_36", "cn_rmse_gt")
        m_mean = {k: sum(float(m[k]) for m in m_frames) / K for k in keys_avg}
        m_top1 = {k: float(m_frames[best_orig_i][k]) for k in keys_avg}
        rho_dqf1 = _spearman_1d(sel_s, [float(m_frames[p]["dockq_f1"]) for p in perm]) or 0.0
        rho_dq = _spearman_1d(sel_s, [float(m_frames[p]["dockq"]) for p in perm]) or 0.0
        per_c_rows.append((ck, m_mean, m_top1, rho_dqf1, rho_dq))

        pool_top_scores.append(mu_s[best_pos])
        pool_labels.append(1)

    def _agg(sub):
        nc = max(1, len(sub))
        keys_avg = ("dockq", "dockq_f1", "irmsd", "lrmsd", "fnat", "fnat_precision", "cb_precision", "cb_f1", "bb_clash_30", "ca_clash_36", "cn_rmse_gt")
        inp = {k: sum(x[1][k] for x in sub) / nc for k in keys_avg}
        out_m = {k: sum(x[2][k] for x in sub) / nc for k in keys_avg}
        gates = eval_anti_goodhart_gates({"complex_macro": {"input": inp, "out": out_m}})
        return {
            "n_complexes": len(sub), "out": out_m,
            "delta": {k: out_m[k] - inp[k] for k in keys_avg},
            "rho_dqf1": sum(x[3] for x in sub) / nc,
            "rho_dq": sum(x[4] for x in sub) / nc,
            "gates": gates,
        }

    wrong_tops = []
    for r in val_records:
        ck = r["complex_key"]
        if ck not in synth_meta:
            continue
        negs = synth_meta[ck]
        src_fi = int(negs[0]["src_frame_idx"])
        n = int(r["num_residues"])
        items = [negs[0], negs[-1]]
        c_p = torch.stack([items[0]["coords"].float(), items[1]["coords"].float()], dim=0).to(dev)
        ff_p = torch.stack([items[0]["force_feat"], items[1]["force_feat"]], dim=0).to(dev)
        aa_p = r["aatype"].long().unsqueeze(0).expand(2, n).to(dev)
        ct_p = r["chain_type"].long().unsqueeze(0).expand(2, n).to(dev)
        cdr_p = r["cdr_mask"].bool().unsqueeze(0).expand(2, n).to(dev)
        vd_p = torch.ones((2, n), dtype=torch.bool, device=dev)
        pb_p = r["peptide_bond_masks"][src_fi].bool().unsqueeze(0).expand(2, max(n - 1, 0)).to(dev) if n > 1 else torch.zeros((2, 0), dtype=torch.bool, device=dev)
        hv_p = torch.stack([items[0]["mpnn_hv"], items[1]["mpnn_hv"]], dim=0).to(dev)
        mu_n, _, _ = _score_complex(models, c_p, ff_p, aa_p, ct_p, cdr_p, vd_p, pb_p, hv_p, beta_unc=beta_unc)
        wrong_tops.append(max(mu_n))

    mix_auroc, _ = _auroc_auprc(pool_top_scores + wrong_tops, pool_labels + [0] * len(wrong_tops))
    a68 = _agg(per_c_rows)
    n18 = _agg([x for x in per_c_rows if x[0] in nov_keys])
    comp_score = float(a68["out"]["dockq_f1"]) + 0.35 * float(n18["out"]["dockq_f1"]) + 0.08 * float(a68["rho_dqf1"]) + 0.015 * int(n18["gates"]["gate_pass"])
    return {
        "ties": ties,
        "all68_dockq": a68["out"]["dockq"],
        "all68_dqf1": a68["out"]["dockq_f1"],
        "all68_irmsd": a68["out"]["irmsd"],
        "all68_bb30": a68["out"]["bb_clash_30"],
        "all68_gates": a68["gates"]["n_gates"],
        "all68_pass": a68["gates"]["gate_pass"],
        "nov18_dockq": n18["out"]["dockq"],
        "nov18_dqf1": n18["out"]["dockq_f1"],
        "nov18_gates": n18["gates"]["n_gates"],
        "nov18_pass": n18["gates"]["gate_pass"],
        "rho_dqf1": a68["rho_dqf1"],
        "rho_dq": a68["rho_dq"],
        "mix_auroc": mix_auroc,
        "composite_score": comp_score,
        "ckpts": [str(p) for p in ckpt_paths],
        "beta_unc": beta_unc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--rc3-dir", default=str(CODE_ROOT / "runs/rc3_dynamics_qa_20261214"))
    args = ap.parse_args()

    torch.cuda.set_device(args.gpu)
    dev = torch.device(f"cuda:{args.gpu}")
    prep_dir = Path(args.prep_dir)
    rc3_dir = Path(args.rc3_dir)
    cache_dir = rc3_dir / "cache"

    val_records = torch.load(prep_dir / "cache_val.pt", map_location="cpu", weights_only=False)["records"]
    val_force = torch.load(prep_dir / "mpnn_force_cache/force_val.pt", map_location="cpu", weights_only=False)["records"]
    val_metrics = torch.load(prep_dir / "mpnn_force_cache/val_frame_metrics.pt", map_location="cpu", weights_only=False)["records"]
    val_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_val.pt", map_location="cpu", weights_only=False)["records"]
    synth_clash = torch.load(prep_dir / "mpnn_force_cache/synth_neg_val.pt", map_location="cpu", weights_only=False)["records"]
    synth_meta = torch.load(cache_dir / "metastable_neg_val.pt", map_location="cpu", weights_only=False)["records"]
    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    nov_keys = {x["complex_key"] for x in (leak.get("validation_per_complex") or leak.get("val_per_complex") or []) if not x.get("is_ag_dup_90", False)}

    w2_dir = rc3_dir / "wave2"
    candidates: List[Tuple[str, List[Path], float]] = []

    # Singles (best & swa)
    for name in [
        "W2_00_sharp_hier_ag",
        "W2_full_s4242", "W2_full_s2026", "W2_full_s7777",
        "W2_ipa128_s4242", "W2_ipa128_s2026", "W2_ipa128_s7777",
        "W2_purephys_s4242", "W2_purephys_s2026", "W2_purephys_s7777",
    ]:
        for tag in ("best", "swa"):
            cp = w2_dir / name / "checkpoints" / f"{tag}.pt"
            if cp.exists():
                candidates.append((f"{name}_{tag}", [cp], 0.0))

    # Ensembles
    for tag in ("best", "swa"):
        full3 = [w2_dir / f"W2_full_s{s}" / "checkpoints" / f"{tag}.pt" for s in (4242, 2026, 7777)]
        ipa3 = [w2_dir / f"W2_ipa128_s{s}" / "checkpoints" / f"{tag}.pt" for s in (4242, 2026, 7777)]
        pp3 = [w2_dir / f"W2_purephys_s{s}" / "checkpoints" / f"{tag}.pt" for s in (4242, 2026, 7777)]
        for beta in (0.0, 0.03, 0.06):
            if all(p.exists() for p in full3):
                candidates.append((f"Ens3_full_{tag}_b{beta:.2f}", full3, beta))
            if all(p.exists() for p in ipa3):
                candidates.append((f"Ens3_ipa128_{tag}_b{beta:.2f}", ipa3, beta))
            if all(p.exists() for p in full3 + ipa3):
                candidates.append((f"Ens6_full_ipa_{tag}_b{beta:.2f}", full3 + ipa3, beta))
            if all(p.exists() for p in pp3):
                candidates.append((f"Ens3_purephys_{tag}_b{beta:.2f}", pp3, beta))

    results = {}
    print(f"{'Candidate':<32} {'All68Dq':>7} {'All68F1':>7} {'iR':>5} {'Nov18Dq':>7} {'g68/18':>6} {'rhoF1':>6} {'mixAUC':>6} {'Comp':>7}")
    for cname, ckpts, beta in candidates:
        r = eval_val68_ensemble(ckpts, val_records, val_force, val_hv, val_metrics, nov_keys, synth_clash, synth_meta, dev, beta_unc=beta)
        results[cname] = r
        print(f"{cname:<32} {r['all68_dockq']:7.4f} {r['all68_dqf1']:7.4f} {r['all68_irmsd']:5.3f} {r['nov18_dockq']:7.4f} {r['all68_gates']}/{r['nov18_gates']}    {r['rho_dqf1']:+6.3f} {r['mix_auroc']:6.3f} {r['composite_score']:7.4f}", flush=True)

    out_p = rc3_dir / "eval" / "val68_selection_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
