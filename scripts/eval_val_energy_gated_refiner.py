#!/usr/bin/env python3
"""Evaluate Track 2 (ForceEquiRefiner) on Val(68) under Raw, CrysA Clash-Guard, and Q_theta-Gated Geodesic Backtracking."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import _so3_exp_batch, backbone_frames, build_gt_interface_mask  # noqa: E402
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from dhn_jit.models.force_equiframe_refiner import ForceEquiRefiner  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_metrics_v2 import K_IFACE, compute_single_metrics, eval_anti_goodhart_gates, summarize_eval_rows  # noqa: E402
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import _load_mpnn, extract_gt_free_physics_and_forces_chunk  # noqa: E402
from extract_synth_neg_cache import _extract_hv_ln  # noqa: E402
from train_force_refiner import compute_batched_gt_free_forces  # noqa: E402


def geodesic_manifold_interp(x0: torch.Tensor, x1: torch.Tensor, gamma: float) -> torch.Tensor:
    """Exact per-residue SE(3) geodesic interpolation between x0 (gamma=0) and x1 (gamma=1).

    Expects x0, x1 of shape [B, N, 4, 3].
    """
    if gamma <= 0.0:
        return x0
    if gamma >= 1.0:
        return x1
    R0, t0 = backbone_frames(x0.float())  # [B, N, 3, 3], [B, N, 3] (cols = local axes)
    R1, t1 = backbone_frames(x1.float())
    R_rel = torch.matmul(R1, R0.transpose(-2, -1))
    trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_t = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_t)
    skew_v = torch.stack([
        R_rel[..., 2, 1] - R_rel[..., 1, 2],
        R_rel[..., 0, 2] - R_rel[..., 2, 0],
        R_rel[..., 1, 0] - R_rel[..., 0, 1],
    ], dim=-1)
    sinc_t = torch.sinc(theta / math.pi).clamp_min(1e-4).unsqueeze(-1)
    omega = 0.5 * skew_v / sinc_t
    dR = _so3_exp_batch((gamma * omega).reshape(-1, 3)).reshape_as(R0)
    R_g = torch.matmul(dR, R0)
    t_g = t0 + float(gamma) * (t1 - t0)
    x_loc0 = torch.matmul(x0.float() - t0.unsqueeze(2), R0)  # local coords in frame R0
    return torch.matmul(x_loc0, R_g.transpose(-2, -1)) + t_g.unsqueeze(2)


def _cn_rmse_single(x: torch.Tensor, pb: torch.Tensor) -> float:
    if x.shape[0] < 2 or int(pb.sum().item()) == 0:
        return 0.0
    d_cn = torch.sqrt((x[:-1, 2] - x[1:, 0]).square().sum(dim=-1) + 1e-12)
    err = (d_cn - 1.33)[pb.bool()]
    return float(torch.sqrt(err.square().mean() + 1e-12).item())


def _clash_totals(ff: torch.Tensor) -> Tuple[float, float, float]:
    # ff: [L, 46]; dims 42=clash5_res, 43=bb30_res, 44=ca36_res (sum across L * 0.5)
    c5 = float(ff[:, 42].float().sum().item()) * 0.5
    bb30 = float(ff[:, 43].float().sum().item()) * 0.5
    ca36 = float(ff[:, 44].float().sum().item()) * 0.5
    return c5, bb30, ca36


def _worker(
    gpu_id: int,
    rank_idx: int,
    n_workers: int,
    fr_ckpts_json: str,
    qa_ckpt_path: str,
    prep_dir_str: str,
    tmp_path_str: str,
    q: Any,
) -> None:
    try:
        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        prep_dir = Path(prep_dir_str)
        fr_specs: List[Tuple[str, str]] = json.loads(fr_ckpts_json)

        mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)
        qa_ckpt = torch.load(qa_ckpt_path, map_location="cpu", weights_only=False)
        qa_model = EquiQARanker(**qa_ckpt["model_cfg"]).to(dev).eval()
        qa_model.load_state_dict(qa_ckpt["ema_state"], strict=True)
        qa_use_hv = bool(qa_ckpt["model_cfg"].get("use_mpnn_hv", False))
        qa_use_set = bool(qa_ckpt["model_cfg"].get("use_set_rank", False))

        fr_models: Dict[str, ForceEquiRefiner] = {}
        for name, ckpath in fr_specs:
            ck = torch.load(ckpath, map_location="cpu", weights_only=False)
            m = ForceEquiRefiner(**ck["model_cfg"]).to(dev).eval()
            m.load_state_dict(ck["ema_state"], strict=True)
            fr_models[name] = m

        val_recs = torch.load(prep_dir / "cache_val.pt", map_location="cpu", weights_only=False)["records"]
        val_ff = torch.load(prep_dir / "mpnn_force_cache/force_val.pt", map_location="cpu", weights_only=False)["records"]
        val_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_val.pt", map_location="cpu", weights_only=False)["records"] if qa_use_hv else None

        my_recs = val_recs[rank_idx::n_workers]
        out_records: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in fr_specs}
        t0 = time.time()

        with torch.no_grad():
            for ci, r in enumerate(my_recs):
                ck = r["complex_key"]
                L = int(r["num_residues"])
                ct1 = r["chain_type"].long().unsqueeze(0).to(dev)
                aa1 = r["aatype"].long().unsqueeze(0).to(dev)
                cdr1 = r["cdr_mask"].bool().unsqueeze(0).to(dev)
                vd1 = torch.ones((1, L), dtype=torch.bool, device=dev)
                gt1 = r["gt"].float().unsqueeze(0).to(dev)
                gm1 = r["gt_mask"].bool().unsqueeze(0).to(dev)
                gt_if = build_gt_interface_mask(gt1, ct1, gm1, cutoff=K_IFACE)[0].bool() & gm1[0]
                ce1, ri1 = build_chain_and_res_idx(r["chain_ids"])
                ce1 = ce1.to(dev).unsqueeze(0)
                ri1 = ri1.to(dev).unsqueeze(0)

                for fi, fnum in enumerate(r["frames"]):
                    iid = f"{ck}_f{int(fnum):03d}"
                    x0 = r["decoys"][fi : fi + 1].float().to(dev)
                    pb1 = r["peptide_bond_masks"][fi : fi + 1].bool().to(dev) if L > 1 else torch.zeros((1, 0), dtype=torch.bool, device=dev)
                    ff0 = val_ff[iid].float().unsqueeze(0).to(dev)
                    hv0 = val_hv[iid][:, :128].unsqueeze(0).to(dev) if val_hv is not None else None
                    fine = (build_gt_interface_mask(x0, ct1, vd1, cutoff=10.0) | (cdr1 & vd1)) & vd1

                    m_in = compute_single_metrics(x0[0], gt1[0], gm1[0], gt_if, pb1[0], ct1[0], r["chain_ids"], aatype=aa1[0])
                    c5_0, bb30_0, ca36_0 = _clash_totals(ff0[0])
                    cn_0 = _cn_rmse_single(x0[0], pb1[0])

                    for arm_name, fr_m in fr_models.items():
                        force_fn = lambda xc: compute_batched_gt_free_forces(xc, ct1, aa1, [r["chain_ids"]], vd1, mpnn, pmu)
                        pred1, _ = fr_m(x0, aa1, ct1, cdr1, fine, vd1, pb1, force_fn, ff0)

                        x05 = geodesic_manifold_interp(x0, pred1, 0.5)
                        x025 = geodesic_manifold_interp(x0, pred1, 0.25)

                        # Compute exact GT-free forces (+ hv_ln if QA-B) on [pred1, x05, x025]
                        cands3 = torch.cat([pred1, x05, x025], dim=0)
                        ff_res = extract_gt_free_physics_and_forces_chunk(cands3, ct1[0], aa1[0], r["chain_ids"], vd1[0], mpnn, pmu)
                        ff3 = torch.cat([ff_res["scalars"], ff_res["f_cpx_loc"], ff_res["f_dlb_loc"], ff_res["f_clash_loc"], ff_res["clash_stats"]], dim=-1)
                        ff4 = torch.cat([ff0, ff3.float()], dim=0)
                        cands4 = torch.cat([x0, cands3], dim=0)

                        if qa_use_hv:
                            hv3 = _extract_hv_ln(mpnn, pmu, cands3, aa1.expand(3, L), ce1.expand(3, L), ri1.expand(3, L), vd1.expand(3, L))
                            hv4 = torch.cat([hv0, hv3], dim=0)
                        else:
                            hv4 = None

                        q_scores = qa_model(
                            cands4, ff4,
                            aa1.expand(4, L), ct1.expand(4, L), cdr1.expand(4, L), vd1.expand(4, L),
                            pb1.expand(4, max(0, L - 1)), mpnn_hv=hv4, group_shape=(1, 4),
                        )["score"].tolist()

                        # Collect metrics & physical guards for g = 0.0, 1.0, 0.5, 0.25
                        cand_gammas = [0.0, 1.0, 0.5, 0.25]
                        cand_info = {}
                        for gi, gval in enumerate(cand_gammas):
                            if gi == 0:
                                mg = m_in
                                c5_g, bb30_g, ca36_g, cn_g = c5_0, bb30_0, ca36_0, cn_0
                            else:
                                xg = cands4[gi]
                                mg = compute_single_metrics(xg, gt1[0], gm1[0], gt_if, pb1[0], ct1[0], r["chain_ids"], aatype=aa1[0])
                                c5_g, bb30_g, ca36_g = _clash_totals(ff4[gi])
                                cn_g = _cn_rmse_single(xg, pb1[0])
                            guard_ok = (c5_g <= c5_0 + 0.05) and (bb30_g <= bb30_0 + 1e-6) and (ca36_g <= ca36_0 + 1e-6) and (cn_g <= max(cn_0, 0.04) + 1e-6)
                            cand_info[str(gval)] = {
                                "q": float(q_scores[gi]),
                                "dq": float(q_scores[gi] - q_scores[0]),
                                "guard_ok": bool(guard_ok),
                                "metrics": mg,
                            }

                        out_records[arm_name].append({
                            "id": iid,
                            "complex_key": ck,
                            "pdb_id": r["pdb_id"],
                            "folder": r["folder"],
                            "n_res": L,
                            "input": m_in,
                            "cands": cand_info,
                        })

                if (ci + 1) % 4 == 0 or (ci + 1) == len(my_recs):
                    print(f"[GPU {gpu_id}] {ci+1}/{len(my_recs)} Val complexes ({time.time()-t0:.1f}s)", flush=True)

        torch.save(out_records, tmp_path_str)
        q.put((gpu_id, tmp_path_str, None))
    except Exception:
        import traceback
        q.put((gpu_id, None, traceback.format_exc()))


def main() -> None:
    """CLI entry point for tuning QA-B energy-gating thresholds on Val(68)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-ckpt", required=True)
    ap.add_argument("--fr-a-ckpt", required=True)
    ap.add_argument("--fr-b-ckpt", required=True)
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--gpus", default="0,1,3,4")
    args = ap.parse_args()

    prep_dir = Path(args.prep_dir)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    assert 5 not in gpus

    n1 = torch.load(args.fr_a_ckpt, map_location="cpu", weights_only=False).get("arm_name", "ARM1")
    n2 = torch.load(args.fr_b_ckpt, map_location="cpu", weights_only=False).get("arm_name", "ARM2")
    if n2 == n1:
        n2 = n2 + "_2"
    fr_specs = [(str(n1), args.fr_a_ckpt), (str(n2), args.fr_b_ckpt)]
    fr_json = json.dumps(fr_specs)

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = []
    for k, gid in enumerate(gpus):
        tmp_p = str(out_json.parent / f"_tmp_val_gated_g{gid}.pt")
        p = ctx.Process(target=_worker, args=(gid, k, len(gpus), fr_json, args.qa_ckpt, str(prep_dir), tmp_p, q))
        p.start()
        procs.append(p)

    merged: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in fr_specs}
    for _ in gpus:
        gid, tp, err = q.get()
        if err is not None:
            for pp in procs:
                pp.terminate()
            raise RuntimeError(f"Worker GPU {gid} failed:\n{err}")
        part = torch.load(tp, map_location="cpu", weights_only=False)
        for name in merged:
            merged[name].extend(part[name])
        Path(tp).unlink(missing_ok=True)
    for pp in procs:
        pp.join()

    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    nov_keys = {x["complex_key"] for x in (leak.get("validation_per_complex") or leak.get("val_per_complex") or []) if not x.get("is_ag_dup_90", False)}

    results: Dict[str, Any] = {"qa_ckpt": args.qa_ckpt, "arms": {}}
    best_cfg = None
    best_sel = None

    for arm_name, rows_raw in merged.items():
        arm_res: Dict[str, Any] = {}
        configs: List[Tuple[str, Optional[float]]] = [("raw_1.0", None), ("guard_only", -1e9)] + [(f"gated_tau_{tau:.2f}", tau) for tau in (0.0, 0.02, 0.05)]
        for cfg_name, tau in configs:
            eval_rows = []
            gamma_counts = {"1.0": 0, "0.5": 0, "0.25": 0, "0.0": 0}
            for item in rows_raw:
                if tau is None:
                    chosen_g = "1.0"
                else:
                    chosen_g = "0.0"
                    for gstr in ("1.0", "0.5", "0.25"):
                        ci = item["cands"][gstr]
                        if ci["dq"] >= tau and ci["guard_ok"]:
                            chosen_g = gstr
                            break
                gamma_counts[chosen_g] += 1
                m_out = item["cands"][chosen_g]["metrics"]
                eval_rows.append({
                    "id": item["id"],
                    "complex_key": item["complex_key"],
                    "pdb_id": item["pdb_id"],
                    "folder": item["folder"],
                    "n_res": item["n_res"],
                    "input": item["input"],
                    "out": m_out,
                    "out_fix": m_out,
                })
            s_all = summarize_eval_rows(eval_rows, n_boot=1000)
            s_nov = summarize_eval_rows([r for r in eval_rows if r["complex_key"] in nov_keys], n_boot=1000)
            g_all = eval_anti_goodhart_gates(s_all)
            g_nov = eval_anti_goodhart_gates(s_nov)
            arm_res[cfg_name] = {
                "tau": tau,
                "gamma_counts": gamma_counts,
                "all_68": {"complex_macro": s_all["complex_macro"], "deltas": s_all.get("deltas_complex_macro"), "gates": g_all},
                "novel_ag_18": {"complex_macro": s_nov["complex_macro"], "deltas": s_nov.get("deltas_complex_macro"), "gates": g_nov},
            }
            oa = s_all["complex_macro"]["out"]; ia = s_all["complex_macro"]["input"]
            on = s_nov["complex_macro"]["out"]; inn = s_nov["complex_macro"]["input"]
            print(
                f"[{arm_name} | {cfg_name}] gammas={gamma_counts} | "
                f"All68: dDq={oa['dockq']-ia['dockq']:+.4f} dDqF1={oa['dockq_f1']-ia['dockq_f1']:+.4f} diR={oa['irmsd']-ia['irmsd']:+.4f} dLR={oa['lrmsd']-ia['lrmsd']:+.4f} BB30={oa['bb_clash_30']:.3f}(in={ia['bb_clash_30']:.3f}) CN={oa['cn_rmse_gt']:.4f}(in={ia['cn_rmse_gt']:.4f}) g={g_all['n_gates']}/4 | "
                f"Nov18: dDq={on['dockq']-inn['dockq']:+.4f} dDqF1={on['dockq_f1']-inn['dockq_f1']:+.4f} diR={on['irmsd']-inn['irmsd']:+.4f} g={g_nov['n_gates']}/4",
                flush=True,
            )
            sel = (
                int(g_all["gate_pass"] and g_nov["gate_pass"]),
                int(g_all["n_gates"]) + int(g_nov["n_gates"]),
                round((oa["dockq"] - ia["dockq"]) + 0.5 * (on["dockq"] - inn["dockq"]), 6),
                -round(oa["irmsd"] - ia["irmsd"], 6),
            )
            if best_sel is None or sel > best_sel:
                best_sel = sel
                best_cfg = {"arm": arm_name, "config": cfg_name, "tau": tau}
        results["arms"][arm_name] = arm_res

    results["recommended_locked_config"] = best_cfg
    atomic_json(out_json, results)
    print(f"Saved Val energy-gated refiner summary -> {out_json} | Best={best_cfg}", flush=True)


if __name__ == "__main__":
    main()
