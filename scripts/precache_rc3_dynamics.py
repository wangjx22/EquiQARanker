#!/usr/bin/env python3
"""Pre-cache competitive low-clash metastable negatives (Train 833 / Val 68) and
read-only blind-eval tensor caches (Locked Test 519 / AF3-Dedup-439), then verify Gate 1 (QA-B parity).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
_SRC_OR_CODE = CODE_ROOT / "src" if (CODE_ROOT / "src").is_dir() else CODE_ROOT / "code"
sys.path.insert(0, str(_SRC_OR_CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import _so3_exp_batch, build_gt_interface_mask, build_virtual_cb  # noqa: E402
from dhn_jit.models.baker_biophys_potentials import _split_lj_pair_energy  # noqa: E402
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from eval_af3_external_benchmark import _decode_record as _decode_af3_rec
from eval_locked_test import _parse_test_complex  # noqa: E402
from eval_metrics_v2 import K_IFACE, compute_single_metrics  # noqa: E402
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import _load_mpnn, extract_gt_free_physics_and_forces_chunk  # noqa: E402
from extract_synth_neg_cache import _extract_hv_ln  # noqa: E402


def _relax_low_clash_ag(
    x_init: torch.Tensor,  # [L, 4, 3]
    ct0: torch.Tensor,     # [L]
    vd0: torch.Tensor,     # [L]
    target_n8a: float,
    n_steps: int = 10,
    lr: float = 0.08,
) -> torch.Tensor:
    """Optimize rigid SE(3) pose of antigen (ct0==1) to minimize CrysA steric clashes while retaining burial."""
    ag_m = (ct0 == 1) & vd0
    ab_m = (ct0 == 0) & vd0
    if not ag_m.any() or not ab_m.any():
        return x_init
    x_ab = x_init[ab_m].detach()
    x_ag0 = x_init[ag_m].detach()
    piv = x_ag0[:, 1].mean(dim=0, keepdim=True)  # [1, 3]
    x_ag_rel = x_ag0 - piv.unsqueeze(1)

    rotvec = torch.zeros((1, 3), device=x_init.device, dtype=torch.float32, requires_grad=True)
    trans = torch.zeros((1, 3), device=x_init.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([rotvec, trans], lr=lr)

    # Prebuild 5-atom Ab coords [Na, 5, 3]
    cb_ab = build_virtual_cb(x_ab.unsqueeze(0))[0]
    a_ab = torch.cat([x_ab, cb_ab.unsqueeze(1)], dim=1)  # [Na, 5, 3]

    with torch.enable_grad():
        for _ in range(n_steps):
            opt.zero_grad()
            R = _so3_exp_batch(rotvec)[0]
            x_ag = torch.einsum("njc,cd->njd", x_ag_rel, R.T) + (piv + trans).unsqueeze(1)
            cb_ag = build_virtual_cb(x_ag.unsqueeze(0))[0]
            a_ag = torch.cat([x_ag, cb_ag.unsqueeze(1)], dim=1)  # [Ng, 5, 3]

            # Cross-chain CB-CB distance & burial
            d_cb = torch.cdist(a_ab[:, 4], a_ag[:, 4])  # [Na, Ng]
            n8a = torch.sigmoid(8.0 - d_cb).sum()
            loss_bsa = 0.08 * F.relu(target_n8a - n8a).square()

            # Cross-chain soft-core repulsion (BB 3.06, CA 3.61, CB 3.15)
            d_ca = torch.cdist(a_ab[:, 1], a_ag[:, 1])
            d_bb = torch.cdist(a_ab[:, :4].reshape(-1, 3), a_ag[:, :4].reshape(-1, 3))
            loss_clash = (
                2.5 * F.relu(3.06 - d_bb).square().sum()
                + 2.0 * F.relu(3.61 - d_ca).square().sum()
                + 1.5 * F.relu(3.15 - d_cb).square().sum()
            )
            # Gentle Split-LJ attraction on CB-CB so interface remains packed
            e_atr, _ = _split_lj_pair_energy(d_cb, r0=4.2, r_rep=3.15, r_on=6.0, r_cut=7.5, k_cushion=0.0, k_rep=0.0)
            loss_atr = 0.05 * e_atr.sum()
            loss = loss_clash + loss_bsa + loss_atr
            loss.backward()
            opt.step()

    with torch.no_grad():
        R = _so3_exp_batch(rotvec)[0]
        x_ag = torch.einsum("njc,cd->njd", x_ag_rel, R.T) + (piv + trans).unsqueeze(1)
        x_out = x_init.clone()
        x_out[ag_m] = x_ag
    return x_out


def _gen_metastable_for_complex(
    rec: Dict[str, Any],
    m_frames: List[Dict[str, Any]],
    cpx_seed: int,
    mpnn: Any,
    pmu: Any,
    dev: torch.device,
) -> List[Dict[str, Any]]:
    rng = random.Random(cpx_seed)
    L = int(rec["num_residues"])
    ct0 = rec["chain_type"].long().to(dev)
    aa0 = rec["aatype"].long().to(dev)
    vd0 = torch.ones((L,), dtype=torch.bool, device=dev)
    gm0 = rec["gt_mask"].bool().to(dev)
    gt0 = rec["gt"].float().to(dev)
    v_gt = vd0 & gm0
    gt_if = build_gt_interface_mask(gt0.unsqueeze(0), ct0.unsqueeze(0), gm0.unsqueeze(0), cutoff=K_IFACE)[0].bool() & v_gt
    cids = rec["chain_ids"]
    ce, ri = build_chain_and_res_idx(cids)
    ce_t = ce.to(dev).unsqueeze(0)
    ri_t = ri.to(dev).unsqueeze(0)

    # Pick top-half clean frames as starting bases
    scored = sorted([(float(m_frames[i]["dockq_f1"]), i) for i in range(len(m_frames))], reverse=True)
    pool_idx = [idx for _, idx in scored[: max(1, len(scored) // 2)]]

    out_items: List[Dict[str, Any]] = []
    x_list: List[torch.Tensor] = []
    meta_list: List[Tuple[int, str, Dict[str, Any]]] = []

    for neg_type in ("meta_near_0", "meta_near_1", "meta_wrong_0", "meta_wrong_1"):
        src_fi = rng.choice(pool_idx)
        x_base = rec["decoys"][src_fi].float().to(dev)
        pb0 = rec["peptide_bond_masks"][src_fi].bool().to(dev) if L > 1 else torch.zeros((0,), dtype=torch.bool, device=dev)

        ab_m = (ct0 == 0) & vd0
        ag_m = (ct0 == 1) & vd0
        cb0 = build_virtual_cb(x_base.unsqueeze(0))[0]
        d_cb0 = torch.cdist(cb0[ab_m], cb0[ag_m])
        n8a_0 = float(torch.sigmoid(8.0 - d_cb0).sum().item())

        f_if = build_gt_interface_mask(x_base.unsqueeze(0), ct0.unsqueeze(0), vd0.unsqueeze(0), cutoff=K_IFACE)[0].bool() & vd0
        ab_if = (ct0 == 0) & f_if
        ag_if = (ct0 == 1) & f_if
        if not ab_if.any(): ab_if = ab_m
        if not ag_if.any(): ag_if = ag_m
        u_rad = F.normalize(x_base[ab_if, 1].mean(0) - x_base[ag_if, 1].mean(0), dim=0)
        piv_ag = x_base[ag_m, 1].mean(0)

        if neg_type.startswith("meta_near"):
            # Tangential slide (2.0-4.0 A) + moderate rotation (12-30 deg) -> tight burial, misaligned contacts
            t_tan = torch.randn(3, device=dev)
            t_tan = t_tan - (t_tan * u_rad).sum() * u_rad
            t_tan = F.normalize(t_tan, dim=0) * rng.uniform(2.0, 4.0)
            rot_rad = rng.uniform(12.0, 30.0) * math.pi / 180.0
            axis = F.normalize(torch.randn(3, device=dev), dim=0)
            R = _so3_exp_batch((axis * rot_rad).unsqueeze(0))[0]
            x_ag = (x_base - piv_ag) @ R.T + piv_ag + t_tan
            x_pert = torch.where((ct0 == 1)[:, None, None], x_ag, x_base)
            x_rel = _relax_low_clash_ag(x_pert, ct0, vd0, target_n8a=max(8.0, 0.82 * n8a_0), n_steps=10, lr=0.10)
        else:
            # Wrong-epitope rotation (50-140 deg) around Ag centroid, then relax low clash & compact contact
            rot_rad = rng.uniform(50.0, 140.0) * math.pi / 180.0
            axis = F.normalize(torch.randn(3, device=dev), dim=0)
            R = _so3_exp_batch((axis * rot_rad).unsqueeze(0))[0]
            x_ag = (x_base - piv_ag) @ R.T + piv_ag
            x_pert = torch.where((ct0 == 1)[:, None, None], x_ag, x_base)
            x_rel = _relax_low_clash_ag(x_pert, ct0, vd0, target_n8a=max(6.0, 0.70 * n8a_0), n_steps=12, lr=0.15)

        with torch.no_grad():
            m_rel = compute_single_metrics(x_rel, gt0, v_gt, gt_if, pb0, ct0, cids, aatype=aa0)
        x_list.append(x_rel)
        meta_list.append((src_fi, neg_type, m_rel))

    x_chunk = torch.stack(x_list, dim=0)
    ff_out = extract_gt_free_physics_and_forces_chunk(x_chunk, ct0, aa0, cids, vd0, mpnn, pmu)
    packed = torch.cat([
        ff_out["scalars"], ff_out["f_cpx_loc"], ff_out["f_dlb_loc"],
        ff_out["f_clash_loc"], ff_out["clash_stats"],
    ], dim=-1).to(torch.float16).cpu()
    hv = _extract_hv_ln(
        mpnn, pmu, x_chunk,
        aa0.unsqueeze(0).expand(len(x_list), L),
        ce_t.expand(len(x_list), L),
        ri_t.expand(len(x_list), L),
        vd0.unsqueeze(0).expand(len(x_list), L),
    ).cpu()

    for i, (src_fi, ntype, m_rel) in enumerate(meta_list):
        out_items.append({
            "src_frame_idx": src_fi,
            "neg_type": ntype,
            "coords": x_list[i].cpu().to(torch.float32),
            "force_feat": packed[i],
            "mpnn_hv": hv[i],
            "metrics": m_rel,
        })
    return out_items


def _meta_worker(gpu_id: int, rank_idx: int, n_workers: int, split: str, prep_dir_str: str, out_dir_str: str, q: Any) -> None:
    try:
        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        prep_dir = Path(prep_dir_str)
        mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)
        cache_name = "cache_train.pt" if split == "train" else "cache_val.pt"
        met_name = "train_frame_metrics.pt" if split == "train" else "val_frame_metrics.pt"
        records = torch.load(prep_dir / cache_name, map_location="cpu", weights_only=False)["records"]
        metrics = torch.load(prep_dir / "mpnn_force_cache" / met_name, map_location="cpu", weights_only=False)["records"]

        my_recs = records[rank_idx::n_workers]
        part = {}
        for r in my_recs:
            ck = r["complex_key"]
            seed = (20261214 if split == "train" else 20261215) + (hash(ck) & 0xFFFFFF)
            part[ck] = _gen_metastable_for_complex(r, metrics[ck]["frames"], seed, mpnn, pmu, dev)
        tmp_p = Path(out_dir_str) / f"_tmp_meta_{split}_{rank_idx}.pt"
        torch.save(part, tmp_p)
        q.put((rank_idx, str(tmp_p), None))
    except Exception as exc:
        import traceback
        q.put((rank_idx, None, traceback.format_exc()))




def _eval_cache_worker(gpu_id: int, rank_idx: int, n_workers: int, target: str, prep_dir_str: str, qa_dir_str: str, out_dir_str: str, q: Any) -> None:
    try:
        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        prep_dir = Path(prep_dir_str)
        qa_dir = Path(qa_dir_str)
        mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)

        out_list = []
        if target == "test519":
            man_rows = json.loads((prep_dir / "manifest_test_LOCKED.json").read_text())
            by_ck: Dict[str, List[Dict[str, Any]]] = {}
            for r in man_rows:
                by_ck.setdefault(r["complex_key"], []).append(r)
            all_cks = sorted(by_ck.keys())
            my_cks = all_cks[rank_idx::n_workers]
            test_ff = torch.load(prep_dir / "mpnn_force_cache/force_test.pt", map_location="cpu", weights_only=False)["records"]
            test_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_test.pt", map_location="cpu", weights_only=False)["records"]
            raw_eval = {c["complex_key"]: c for c in torch.load(qa_dir / "_raw_test_eval_cache.pt", map_location="cpu", weights_only=False)}

            for ck in my_cks:
                _, items, err = _parse_test_complex((ck, by_ck[ck]))
                if err is not None:
                    raise RuntimeError(err)
                items = sorted(items, key=lambda x: x["id"])
                L = int(items[0]["num_residues"])
                K = len(items)
                x0_all = torch.stack([torch.as_tensor(it["decoys"][0]).float() for it in items], dim=0)
                pb_all = torch.stack([torch.as_tensor(it["peptide_bond_mask"]).bool() for it in items], dim=0) if L > 1 else torch.zeros((K, 0), dtype=torch.bool)
                ff_all = torch.stack([test_ff[it["id"]].to(torch.float16) for it in items], dim=0)
                hv_all = torch.stack([test_hv[it["id"]][:, :128].to(torch.float16) for it in items], dim=0)
                out_list.append({
                    "complex_key": ck,
                    "num_residues": L,
                    "chain_ids": items[0]["chain_ids"],
                    "aatype": torch.as_tensor(items[0]["aatype"], dtype=torch.long),
                    "chain_type": torch.as_tensor(items[0]["chain_type"], dtype=torch.long),
                    "cdr_mask": torch.as_tensor(items[0]["cdr_mask"], dtype=torch.bool),
                    "gt": torch.as_tensor(items[0]["gt"], dtype=torch.float32),
                    "gt_mask": torch.as_tensor(items[0]["gt_mask"], dtype=torch.bool),
                    "coords": x0_all,
                    "pb_mask": pb_all,
                    "force_feat": ff_all,
                    "mpnn_hv": hv_all,
                    "frames_eval": raw_eval[ck]["frames"],
                })
        elif target == "af3":
            with gzip.open(qa_dir / "af3_dedup_bundle.pkl.gz", "rb") as gz:
                bundle = pickle.load(gz)
            raw_af3 = {c["source_record_id"]: c for c in torch.load(qa_dir / "_raw_af3_eval_cache.pt", map_location="cpu", weights_only=False)["complexes"]}
            all_recs = sorted(bundle["records"], key=lambda r: r["source_record_id"])
            my_recs = all_recs[rank_idx::n_workers]

            with torch.no_grad():
                for rec in my_recs:
                    sid = rec["source_record_id"]
                    dec = _decode_af3_rec(rec)
                    K = dec["x0_all"].shape[0]
                    L = int(rec["num_residues"])
                    cids = dec["cids"]
                    ct1 = dec["ct"].to(dev)
                    aa1 = dec["aa"].to(dev)
                    vd1 = torch.ones((L,), dtype=torch.bool, device=dev)
                    x0_d = dec["x0_all"].to(dev)
                    res = extract_gt_free_physics_and_forces_chunk(x0_d, ct1, aa1, cids, vd1, mpnn, pmu)
                    ff_d = torch.cat([res["scalars"], res["f_cpx_loc"], res["f_dlb_loc"], res["f_clash_loc"], res["clash_stats"]], dim=-1).to(torch.float16).cpu()
                    ce1, ri1 = build_chain_and_res_idx(cids)
                    hv_d = _extract_hv_ln(
                        mpnn, pmu, x0_d,
                        aa1.unsqueeze(0).expand(K, L),
                        ce1.to(dev).unsqueeze(0).expand(K, L),
                        ri1.to(dev).unsqueeze(0).expand(K, L),
                        vd1.unsqueeze(0).expand(K, L),
                    ).cpu()
                    rc_meta = raw_af3[sid]
                    out_list.append({
                        "source_record_id": sid,
                        "pdb_id": rc_meta["pdb_id"],
                        "ab_modality": rc_meta["ab_modality"],
                        "in_val68": rc_meta["in_val68"],
                        "in_roles_train1310": rc_meta["in_roles_train1310"],
                        "in_test519": rc_meta["in_test519"],
                        "num_residues": L,
                        "chain_ids": cids,
                        "aatype": dec["aa"],
                        "chain_type": dec["ct"],
                        "cdr_mask": dec["cdr"],
                        "gt": dec["gt"],
                        "gt_mask": dec["gt_mask"],
                        "coords": dec["x0_all"],
                        "pb_mask": dec["pb_all"],
                        "force_feat": ff_d,
                        "mpnn_hv": hv_d,
                        "frames_eval": rc_meta["frames"],
                    })
        tmp_p = Path(out_dir_str) / f"_tmp_eval_{target}_{rank_idx}.pt"
        torch.save(out_list, tmp_p)
        q.put((rank_idx, str(tmp_p), None))
    except Exception:
        import traceback
        q.put((rank_idx, None, traceback.format_exc()))


def _run_pool(fn, gpus, args_fn):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = []
    for ri, gid in enumerate(gpus):
        p = ctx.Process(target=fn, args=args_fn(gid, ri, len(gpus), q))
        p.start()
        procs.append(p)
    res = [q.get() for _ in procs]
    for p in procs:
        p.join()
    for ri, path_s, err in res:
        if err is not None:
            raise RuntimeError(f"Worker {ri} failed:\n{err}")
    return sorted(res, key=lambda x: x[0])


def verify_gate1_qab_parity(cache_dir: Path, prep_dir: Path, qa_ckpt_path: Path, dev: torch.device) -> None:
    ck = torch.load(qa_ckpt_path, map_location="cpu", weights_only=False)
    model = EquiQARanker(**ck["model_cfg"]).to(dev).eval()
    model.load_state_dict(ck["ema_state"], strict=True)

    # 1. Test(519) parity
    t519 = torch.load(cache_dir / "test519_scorer_eval_cache.pt", map_location="cpu", weights_only=False)["records"]
    dq_list, dqf1_list, ties = [], [], 0
    with torch.no_grad():
        for rec in t519:
            K, L = rec["coords"].shape[0], int(rec["num_residues"])
            rng_shuf = random.Random(20261205 + hash(rec["complex_key"]) % 1000000)
            perm = list(range(K))
            rng_shuf.shuffle(perm)
            pt = torch.tensor(perm, dtype=torch.long)
            sc = model(
                rec["coords"][pt].to(dev), rec["force_feat"][pt].to(dev),
                rec["aatype"].unsqueeze(0).expand(K, L).to(dev),
                rec["chain_type"].unsqueeze(0).expand(K, L).to(dev),
                rec["cdr_mask"].unsqueeze(0).expand(K, L).to(dev),
                torch.ones((K, L), dtype=torch.bool, device=dev),
                rec["pb_mask"][pt].to(dev),
                mpnn_hv=rec["mpnn_hv"][pt].to(dev),
                group_shape=(K, 1),
            )["score"].tolist()
            if len(set(round(s, 9) for s in sc)) < len(sc):
                ties += 1
            best_i = perm[max(range(K), key=lambda i: sc[i])]
            m = rec["frames_eval"][best_i]["m_in"]
            dq_list.append(m["dockq"])
            dqf1_list.append(m["dockq_f1"])
    t_dq = sum(dq_list) / len(dq_list)
    print(f"[Gate 1 Test519] QA-B Top1 DockQ={t_dq:.4f} (expected 0.7053), ties={ties}", flush=True)
    assert ties == 0 and abs(t_dq - 0.7053) < 2e-4, f"Test519 parity failed: {t_dq}, ties={ties}"

    # 2. AF3-Dedup-430 parity
    af3 = torch.load(cache_dir / "af3_scorer_eval_cache.pt", map_location="cpu", weights_only=False)["records"]
    af3_430 = [r for r in af3 if not r["in_val68"]]
    dq_list, ties = [], 0
    with torch.no_grad():
        for rec in af3_430:
            K, L = rec["coords"].shape[0], int(rec["num_residues"])
            rng_shuf = random.Random(20261205 + hash(rec["source_record_id"]) % 1000000)
            perm = list(range(K))
            rng_shuf.shuffle(perm)
            pt = torch.tensor(perm, dtype=torch.long)
            sc = model(
                rec["coords"][pt].to(dev), rec["force_feat"][pt].to(dev),
                rec["aatype"].unsqueeze(0).expand(K, L).to(dev),
                rec["chain_type"].unsqueeze(0).expand(K, L).to(dev),
                rec["cdr_mask"].unsqueeze(0).expand(K, L).to(dev),
                torch.ones((K, L), dtype=torch.bool, device=dev),
                rec["pb_mask"][pt].to(dev),
                mpnn_hv=rec["mpnn_hv"][pt].to(dev),
                group_shape=(K, 1),
            )["score"].tolist()
            if len(set(round(s, 9) for s in sc)) < len(sc):
                ties += 1
            best_i = perm[max(range(K), key=lambda i: sc[i])]
            dq_list.append(rec["frames_eval"][best_i]["m_in"]["dockq"])
    a_dq = sum(dq_list) / len(dq_list)
    print(f"[Gate 1 AF3-430] QA-B Top1 DockQ={a_dq:.4f} (expected 0.3587), ties={ties}", flush=True)
    assert ties == 0 and abs(a_dq - 0.3587) < 2e-4, f"AF3-430 parity failed: {a_dq}, ties={ties}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["meta_train", "meta_val", "eval_test519", "eval_af3", "verify_gate1"])
    ap.add_argument("--gpus", default="0,1,2,3,4,5")
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--qa-dir", default=str(CODE_ROOT / "runs/force_equi_qa_20261205"))
    ap.add_argument("--out-dir", default=str(CODE_ROOT / "runs/rc3_dynamics_qa_20261214/cache"))
    args = ap.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.task in ("meta_train", "meta_val"):
        split = "train" if args.task == "meta_train" else "val"
        res = _run_pool(_meta_worker, gpus, lambda g, ri, nw, q: (g, ri, nw, split, args.prep_dir, str(out_dir), q))
        merged: Dict[str, Any] = {}
        for _, tp, _ in res:
            merged.update(torch.load(tp, map_location="cpu", weights_only=False))
            Path(tp).unlink()
        out_p = out_dir / f"metastable_neg_{split}.pt"
        torch.save({"records": merged}, out_p)
        # Print clash & dockq stats
        all_items = [it for v in merged.values() for it in v]
        near = [it for it in all_items if it["neg_type"].startswith("meta_near")]
        wrong = [it for it in all_items if it["neg_type"].startswith("meta_wrong")]
        print(f"[meta_{split}] saved {len(merged)} complexes ({len(all_items)} decoys) in {time.time()-t0:.1f}s -> {out_p}")
        print(f"  near:  n={len(near)} avg_Dq={sum(x['metrics']['dockq'] for x in near)/len(near):.3f} avg_BB30={sum(x['metrics']['bb_clash_30'] for x in near)/len(near):.3f}")
        print(f"  wrong: n={len(wrong)} avg_Dq={sum(x['metrics']['dockq'] for x in wrong)/len(wrong):.3f} avg_BB30={sum(x['metrics']['bb_clash_30'] for x in wrong)/len(wrong):.3f}")
    elif args.task in ("eval_test519", "eval_af3"):
        target = "test519" if args.task == "eval_test519" else "af3"
        res = _run_pool(_eval_cache_worker, gpus, lambda g, ri, nw, q: (g, ri, nw, target, args.prep_dir, args.qa_dir, str(out_dir), q))
        merged_list: List[Dict[str, Any]] = []
        for _, tp, _ in res:
            merged_list.extend(torch.load(tp, map_location="cpu", weights_only=False))
            Path(tp).unlink()
        if target == "test519":
            merged_list.sort(key=lambda x: x["complex_key"])
        else:
            merged_list.sort(key=lambda x: x["source_record_id"])
        out_p = out_dir / f"{target}_scorer_eval_cache.pt"
        torch.save({"records": merged_list}, out_p)
        print(f"[eval_{target}] saved {len(merged_list)} complexes in {time.time()-t0:.1f}s -> {out_p}")
    elif args.task == "verify_gate1":
        verify_gate1_qab_parity(out_dir, Path(args.prep_dir), Path(args.qa_dir) / "qa_b/checkpoints/best.pt", torch.device(f"cuda:{gpus[0]}"))


if __name__ == "__main__":
    main()
