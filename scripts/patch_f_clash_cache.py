#!/usr/bin/env python3
"""Patch f_clash_loc (dims 30:42) in force_{val,train,test}.pt and verify SE(3)."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import apply_se3, backbone_frames  # noqa: E402
from extract_mpnn_force_cache import (  # noqa: E402
    _compute_per_res_clash_stats_and_force,
    _load_cache_complexes,
    _load_mpnn,
    _parse_test_complex,
    extract_gt_free_physics_and_forces_chunk,
)


def patch_complex_list(split: str, cpx_list: List[Tuple[str, List[Dict[str, Any]]]], prep_dir: Path, dev: torch.device, skip_if_done: bool = True) -> Any:
    """Recompute differentiable local-frame CrysA clash forces (`ff32[..., 30:42]`) in-place on cached splits."""
    t0 = time.time()
    fpath = prep_dir / f"mpnn_force_cache/force_{split}.pt"
    fobj = torch.load(fpath, map_location="cpu", weights_only=False)
    fdict = fobj["records"]

    if skip_if_done:
        vals = torch.cat([v[:, 30:42].float().reshape(-1) for v in fdict.values()])
        if float(vals.abs().max().item()) > 0.5 and float((vals.abs() > 0).float().mean().item()) > 0.0:
            print(f"[{split}] already patched ({len(fdict)} frames): abs_max={vals.abs().max().item():.4f} nonzero_frac={(vals.abs()>0).float().mean().item():.5f}", flush=True)
            if split == "val":
                for ck, items in cpx_list:
                    for it in items:
                        t_ex = fdict[it["id"]]
                        if float(t_ex[:, 42].sum().item()) > 0.1 and float(t_ex[:, 30:42].abs().max().item()) > 0.1:
                            return (it, t_ex.clone())
            return None

    max_stat_diff = 0.0
    max_abs = 0.0
    sum_abs = 0.0
    nz_cnt = 0
    tot_cnt = 0
    first_clashed = None

    for ck, items in cpx_list:
        ct = torch.as_tensor(items[0]["chain_type"]).long().to(dev)
        aa = torch.as_tensor(items[0]["aatype"]).long().to(dev)
        L = int(items[0]["num_residues"])
        for start in range(0, len(items), 5):
            chunk_items = items[start : start + 5]
            x_all = torch.stack([torch.as_tensor(it["decoys"][0]).float() for it in chunk_items], dim=0).to(dev)
            K = x_all.shape[0]
            vd = torch.ones((K, L), dtype=torch.bool, device=dev)
            ct_b = ct.unsqueeze(0).expand(K, L)
            aa_b = aa.unsqueeze(0).expand(K, L)

            stats, f_clash_w = _compute_per_res_clash_stats_and_force(x_all, ct_b, vd, aa_b)
            with torch.no_grad():
                R_loc, _ = backbone_frames(x_all)
                f_clash_loc = torch.einsum("blax,blxc->blac", f_clash_w, R_loc).reshape(K, L, 12).to(torch.float16).cpu()
                stats_cpu = stats.to(torch.float16).cpu()

            for fi, it in enumerate(chunk_items):
                iid = it["id"]
                old_t = fdict[iid].clone()
                diff_st = float((old_t[:, 42:46].float() - stats_cpu[fi].float()).abs().max().item())
                if diff_st > max_stat_diff:
                    max_stat_diff = diff_st
                fc = f_clash_loc[fi].float()
                old_t[:, 30:42] = f_clash_loc[fi]
                fdict[iid] = old_t

                max_abs = max(max_abs, float(fc.abs().max().item()))
                sum_abs += float(fc.abs().sum().item())
                nz_cnt += int((fc.abs() > 0).sum().item())
                tot_cnt += fc.numel()
                if first_clashed is None and float(stats_cpu[fi, :, 0].sum().item()) > 0.1:
                    first_clashed = (it, old_t.clone())

    tmp_path = str(fpath) + ".tmp"
    torch.save(fobj, tmp_path)
    os.replace(tmp_path, str(fpath))

    print(
        f"[{split}] patched {len(fdict)} frames in {time.time()-t0:.1f}s | "
        f"clash_stats_diff={max_stat_diff:.2e} | f_clash_loc abs_max={max_abs:.4f} "
        f"mean_abs={sum_abs/max(1,tot_cnt):.5f} nonzero_frac={nz_cnt/max(1,tot_cnt):.5f}",
        flush=True,
    )
    assert max_stat_diff < 1e-2, f"Clash stats mismatch on {split}: {max_stat_diff}"
    assert max_abs > 0.5 and nz_cnt > 0, f"f_clash_loc still zero on {split}!"
    return first_clashed


def main() -> None:
    """CLI entry point for patching cached force tensors with analytical CrysA clash gradients."""
    prep_dir = CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"

    man_rows = json.loads((prep_dir / "manifest_test_LOCKED.json").read_text())
    by_ck: Dict[str, List[Dict[str, Any]]] = {}
    for r in man_rows:
        by_ck.setdefault(r["complex_key"], []).append(r)
    test_cpx: List[Tuple[str, List[Dict[str, Any]]]] = []
    skipped = []
    with ProcessPoolExecutor(max_workers=16, mp_context=mp.get_context("spawn")) as pool:
        for ck, items, err in pool.map(_parse_test_complex, sorted(by_ck.items())):
            if err is not None:
                skipped.append((ck, err))
            else:
                test_cpx.append((ck, sorted(items, key=lambda x: x["id"])))
    assert len(skipped) == 0 and len(test_cpx) == 519
    print(f"Parsed {len(test_cpx)} test complexes cleanly.", flush=True)

    dev = torch.device("cuda:0")
    val_cpx = _load_cache_complexes(prep_dir / "cache_val.pt")
    clashed_sample = patch_complex_list("val", val_cpx, prep_dir, dev, skip_if_done=True)

    tr_cpx = _load_cache_complexes(prep_dir / "cache_train.pt")
    patch_complex_list("train", tr_cpx, prep_dir, dev, skip_if_done=True)

    patch_complex_list("test", test_cpx, prep_dir, dev, skip_if_done=True)

    assert clashed_sample is not None, "Expected at least one clashed val frame"
    it, feat_cached = clashed_sample
    mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)
    x0 = torch.as_tensor(it["decoys"][0]).float().unsqueeze(0).to(dev)
    ct = torch.as_tensor(it["chain_type"]).long().to(dev)
    aa = torch.as_tensor(it["aatype"]).long().to(dev)
    L = int(it["num_residues"])
    vd = torch.ones((L,), dtype=torch.bool, device=dev)

    gen = torch.Generator(device="cpu").manual_seed(2026)
    Q, _ = torch.linalg.qr(torch.randn((3, 3), generator=gen))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    R = Q.unsqueeze(0).to(dev)
    t = (torch.randn((1, 3), generator=gen) * 20.0).to(dev)
    x_rot = apply_se3(x0, R, t)

    with torch.no_grad():
        out_orig = extract_gt_free_physics_and_forces_chunk(x0, ct, aa, it["chain_ids"], vd, mpnn, pmu)
        out_rot = extract_gt_free_physics_and_forces_chunk(x_rot, ct, aa, it["chain_ids"], vd, mpnn, pmu)

    p_orig = torch.cat([out_orig["scalars"], out_orig["f_cpx_loc"], out_orig["f_dlb_loc"], out_orig["f_clash_loc"], out_orig["clash_stats"]], dim=-1)[0].float()
    p_rot = torch.cat([out_rot["scalars"], out_rot["f_cpx_loc"], out_rot["f_dlb_loc"], out_rot["f_clash_loc"], out_rot["clash_stats"]], dim=-1)[0].float()
    err_se3 = float((p_orig - p_rot).abs().max().item())
    err_cache = float((p_orig.cpu() - feat_cached.float()).abs().max().item())
    it_id = it["id"]
    print(f"[SE(3) verify on clashed {it_id}] max_err_se3={err_se3:.5f} max_err_vs_patched_cache={err_cache:.5f} f_clash_max={p_orig[:,30:42].abs().max().item():.4f}", flush=True)
    assert err_se3 < 5e-3, f"SE(3) check failed on clashed frame: {err_se3}"
    assert err_cache < 5e-3, f"Patched cache mismatch: {err_cache}"
    print("PATCH & SE(3) CLASH VERIFICATION PASSED!", flush=True)


if __name__ == "__main__":
    main()
