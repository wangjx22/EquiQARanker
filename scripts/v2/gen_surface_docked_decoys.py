#!/usr/bin/env python3
"""Generate tight-BSA, low-clash wrong-epitope & near-epitope surface-docked decoys from clean training complexes."""
from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common_metrics import compute_capri_metrics


def _rot_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotation matrix R in SO(3) mapping unit vector u -> unit vector v."""
    u = u / max(1e-8, float(np.linalg.norm(u)))
    v = v / max(1e-8, float(np.linalg.norm(v)))
    c = float(np.dot(u, v))
    if c > 0.999999:
        return np.eye(3, dtype=np.float64)
    if c < -0.999999:
        # 180 deg around orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        ax = np.cross(u, ortho)
        ax /= max(1e-8, float(np.linalg.norm(ax)))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=np.float64)
        return np.eye(3) + 2.0 * (K @ K)
    ax = np.cross(u, v)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=np.float64)
    return np.eye(3) + K + (K @ K) / (1.0 + c)


def _axis_angle_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    ax = axis / max(1e-8, float(np.linalg.norm(axis)))
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _gen_complex_surface_decoys(rec: dict, seed: int = 2026, use_decoy_monomers: bool = False) -> Optional[dict]:
    try:
        rng = np.random.default_rng(seed + (abs(hash(rec["complex_key"])) % 1000000))
        gt_c14 = rec["gt_coords14"].float().numpy().astype(np.float64)
        gt_m14 = rec["gt_atom14_mask"].bool().numpy()
        gt_rm = rec["gt_res_mask"].bool().numpy()
        ct = rec["chain_type"].long().numpy()
        cdr = rec["cdr_mask"].bool().numpy()
        has_dec_pool = use_decoy_monomers and ("decoy_coords14" in rec) and (int(rec["decoy_coords14"].shape[0]) > 0)
        K_src = int(rec["decoy_coords14"].shape[0]) if has_dec_pool else 0

        # Pick reference coordinates for identifying interface & surface candidates
        ref_c14 = rec["decoy_coords14"][0].float().numpy().astype(np.float64) if has_dec_pool else gt_c14
        ref_m14 = rec["decoy_atom14_mask"][0].bool().numpy() if has_dec_pool else gt_m14

        ab_idx = np.where((ct == 0) & gt_rm & ref_m14[:, :4].all(axis=1) & gt_m14[:, :4].all(axis=1))[0]
        ag_idx = np.where((ct == 1) & gt_rm & ref_m14[:, :4].all(axis=1) & gt_m14[:, :4].all(axis=1))[0]
        if ab_idx.size < 20 or ag_idx.size < 20:
            return None

        ag_ca = gt_c14[ag_idx, 1]
        ab_ca = gt_c14[ab_idx, 1]

        cdr_sub = np.where((ct == 0) & cdr & gt_rm)[0]
        if cdr_sub.size < 3:
            cdr_sub = ab_idx
        c_cdr = gt_c14[cdr_sub, 1].mean(axis=0)
        c_ab = ab_ca.mean(axis=0)
        n_ab = c_cdr - c_ab
        if np.linalg.norm(n_ab) < 1e-4:
            n_ab = np.array([1.0, 0.0, 0.0])
        n_ab = n_ab / np.linalg.norm(n_ab)

        # Native epitope center on Ag
        d_nat = np.linalg.norm(ag_ca[:, None, :] - ab_ca[None, :, :], axis=-1).min(axis=1)
        nat_epi_mask = d_nat < 10.0
        c_epi_nat = ag_ca[nat_epi_mask].mean(axis=0) if nat_epi_mask.any() else ag_ca.mean(axis=0)

        # Target cross-chain CA contacts < 9A to mimic realistic interface BSA
        n_nat_9a = int((np.linalg.norm(ab_ca[:, None, :] - ag_ca[None, :, :], axis=-1) < 9.0).sum())
        n_target = max(12, min(40, max(18, n_nat_9a)))

        # Solvent-exposed Ag residues + outward normal
        d_ag_ag = np.linalg.norm(ag_ca[:, None, :] - ag_ca[None, :, :], axis=-1)
        w_ag = np.exp(-0.5 * (d_ag_ag / 7.5) ** 2)
        np.fill_diagonal(w_ag, 0.0)
        nbr_com = (w_ag @ ag_ca) / np.maximum(w_ag.sum(axis=-1, keepdims=True), 1e-4)
        surf_n_ag = ag_ca - nbr_com
        surf_norms = np.linalg.norm(surf_n_ag, axis=-1, keepdims=True)
        surf_n_ag = surf_n_ag / np.maximum(surf_norms, 1e-6)
        intra_dens = (d_ag_ag < 10.0).sum(axis=1)
        surf_cand = np.where(intra_dens <= np.quantile(intra_dens, 0.68))[0]
        if surf_cand.size < 4:
            surf_cand = np.arange(ag_idx.size)

        d_to_nat_epi = np.linalg.norm(ag_ca - c_epi_nat[None, :], axis=-1)

        # Pick 3 wrong-epitope patches (>16A from native epitope) via farthest-point sampling
        far_pool = surf_cand[d_to_nat_epi[surf_cand] > 16.0]
        if far_pool.size < 3:
            far_pool = surf_cand[np.argsort(-d_to_nat_epi[surf_cand])[:max(3, min(12, surf_cand.size))]]
        wrong_targets: List[int] = []
        if far_pool.size > 0:
            wrong_targets.append(int(far_pool[int(rng.integers(0, far_pool.size))]))
            while len(wrong_targets) < 3:
                d_prev = np.min(
                    np.stack([np.linalg.norm(ag_ca[far_pool] - ag_ca[t][None, :], axis=-1) for t in wrong_targets], axis=0),
                    axis=0,
                )
                wrong_targets.append(int(far_pool[int(np.argmax(d_prev))]))

        # Pick 3 near-epitope patches (4..12A from native epitope center)
        near_pool = surf_cand[(d_to_nat_epi[surf_cand] >= 4.0) & (d_to_nat_epi[surf_cand] <= 13.0)]
        if near_pool.size < 3:
            near_pool = surf_cand[np.argsort(np.abs(d_to_nat_epi[surf_cand] - 7.5))[:max(3, min(10, surf_cand.size))]]
        near_targets = [int(near_pool[int(i % near_pool.size)]) for i in rng.choice(near_pool.size, size=min(3, near_pool.size), replace=False)]
        while len(near_targets) < 3:
            near_targets.append(int(near_pool[len(near_targets) % near_pool.size]))

        pose_specs = [("wrong", t) for t in wrong_targets] + [("near", t) for t in near_targets]

        shifts = np.linspace(0.0, 22.0, 45)  # 0.5A resolution scan along outward normal

        out_c14_list: List[torch.Tensor] = []
        out_m14_list: List[torch.Tensor] = []
        src_decoy_idxs: List[int] = []
        metrics_list: List[dict] = []
        tags: List[str] = []

        gt_t = torch.from_numpy(gt_c14).float()
        gm_gt_t = torch.from_numpy(gt_m14 & gt_rm[:, None])
        ct_t = torch.tensor(ct, dtype=torch.long)

        for p_idx, (kind, ag_p_idx) in enumerate(pose_specs):
            if has_dec_pool:
                k_src = int((p_idx * max(1, K_src // 6)) % K_src)
                base_c14 = rec["decoy_coords14"][k_src].float().numpy().astype(np.float64)
                base_m14 = rec["decoy_atom14_mask"][k_src].bool().numpy()
                src_decoy_idxs.append(k_src)
            else:
                base_c14 = gt_c14
                base_m14 = gt_m14
                src_decoy_idxs.append(-1)

            ag_ca_src = base_c14[ag_idx, 1]
            ag_bb_src = base_c14[ag_idx, :4]
            ag_bb_flat = ag_bb_src.reshape(-1, 3)
            ag_heavy_pts = base_c14[ag_idx][base_m14[ag_idx]]

            ab_c14_orig = base_c14[ab_idx]
            ab_ca_orig = ab_c14_orig[:, 1]
            ab_cdr_sub = np.where((ct == 0) & cdr & gt_rm & base_m14[:, 1])[0]
            c_cdr_src = base_c14[ab_cdr_sub, 1].mean(axis=0) if ab_cdr_sub.size >= 3 else ab_ca_orig.mean(axis=0)
            n_ab_src = c_cdr_src - ab_ca_orig.mean(axis=0)
            if np.linalg.norm(n_ab_src) < 1e-4:
                n_ab_src = np.array([1.0, 0.0, 0.0])
            n_ab_src = n_ab_src / np.linalg.norm(n_ab_src)

            # Recompute Ag outward normal on source Ag coords for exact alignment on predicted Ag monomers
            d_ag_src = np.linalg.norm(ag_ca_src[:, None, :] - ag_ca_src[None, :, :], axis=-1)
            w_ag_src = np.exp(-0.5 * (d_ag_src / 7.5) ** 2)
            np.fill_diagonal(w_ag_src, 0.0)
            nbr_src = (w_ag_src @ ag_ca_src) / np.maximum(w_ag_src.sum(axis=-1, keepdims=True), 1e-4)
            n_ag_src = ag_ca_src - nbr_src
            n_ag_src = n_ag_src / np.maximum(np.linalg.norm(n_ag_src, axis=-1, keepdims=True), 1e-6)

            p_target = ag_ca_src[ag_p_idx]
            n_target_dir = n_ag_src[ag_p_idx]
            R_align = _rot_between(n_ab_src, -n_target_dir)

            ag_bb_near = ag_bb_flat[np.linalg.norm(ag_bb_flat - (p_target + 6.0 * n_target_dir)[None, :], axis=-1) < 34.0]
            ag_ca_near = ag_ca_src[np.linalg.norm(ag_ca_src - (p_target + 6.0 * n_target_dir)[None, :], axis=-1) < 34.0]
            ag_hv_near = ag_heavy_pts[np.linalg.norm(ag_heavy_pts - (p_target + 6.0 * n_target_dir)[None, :], axis=-1) < 26.0]
            if ag_bb_near.size == 0:
                ag_bb_near = ag_bb_flat
                ag_ca_near = ag_ca_src
            if ag_hv_near.size == 0:
                ag_hv_near = ag_heavy_pts

            ab_hv_mask = base_m14[ab_idx]
            best_obj = 1e12
            best_ab_rot = ab_c14_orig - c_cdr_src[None, None, :]
            best_t_cand = p_target + 8.0 * n_target_dir

            # Test 3 twist angles x 45 outward shifts to avoid sidechain clashes as well as BB clashes
            twist0 = float(rng.uniform(0.0, 2.0 * math.pi))
            for tw_idx in range(3):
                twist = twist0 + tw_idx * (2.0 * math.pi / 3.0)
                R_twist = _axis_angle_rot(n_target_dir, twist)
                tilt_axis = rng.normal(size=3)
                tilt_axis -= np.dot(tilt_axis, n_target_dir) * n_target_dir
                tilt_deg = float(rng.uniform(0.0, 28.0) if kind == "wrong" else rng.uniform(25.0, 72.0))
                R_tilt = _axis_angle_rot(tilt_axis, math.radians(tilt_deg)) if np.linalg.norm(tilt_axis) > 1e-4 else np.eye(3)
                R_tot = R_tilt @ R_twist @ R_align

                ab_rot_c14 = np.einsum("xy,nay->nax", R_tot, (ab_c14_orig - c_cdr_src[None, None, :]))
                ab_rot_ca = ab_rot_c14[:, 1, :]
                ab_rot_bb = ab_rot_c14[:, :4, :].reshape(-1, 3)
                ab_rot_hv = ab_rot_c14[ab_hv_mask]

                for s in shifts:
                    t_cand = p_target + float(s) * n_target_dir
                    bb_p = ab_rot_bb + t_cand[None, :]
                    ca_p = ab_rot_ca + t_cand[None, :]
                    d2_bb = ((bb_p[:, None, :] - ag_bb_near[None, :, :]) ** 2).sum(axis=-1)
                    n_bb30 = int((d2_bb < 9.0).sum())
                    d2_ca = ((ca_p[:, None, :] - ag_ca_near[None, :, :]) ** 2).sum(axis=-1)
                    n_ca36 = int((d2_ca < 12.96).sum())
                    n_c9 = int((d2_ca < 81.0).sum())
                    base_obj = 50.0 * n_bb30 + 15.0 * n_ca36 + 0.35 * ((n_c9 - n_target) ** 2)
                    if base_obj >= best_obj:
                        continue
                    hv_p = ab_rot_hv + t_cand[None, :]
                    d2_hv = ((hv_p[:, None, :] - ag_hv_near[None, :, :]) ** 2).sum(axis=-1)
                    n_hv25 = int((d2_hv < 6.25).sum())
                    obj = base_obj + 4.0 * n_hv25
                    if obj < best_obj:
                        best_obj = obj
                        best_ab_rot = ab_rot_c14
                        best_t_cand = t_cand

            # Build full-complex tensor in original order preserving source decoy's monomers
            dec_c14 = base_c14.copy()
            dec_c14[ab_idx] = (best_ab_rot + best_t_cand[None, None, :]) * base_m14[ab_idx, :, None]
            dec_t = torch.from_numpy(dec_c14).float()
            dm_t = torch.from_numpy(base_m14)

            met = compute_capri_metrics(dec_t, dm_t, gt_t, gm_gt_t, ct_t)
            out_c14_list.append(dec_t.to(torch.float16))
            out_m14_list.append(dm_t)
            metrics_list.append(met)
            tags.append(kind)

        out_d = {
            "complex_key": rec["complex_key"],
            "source_record_id": rec["source_record_id"],
            "pdb_id": rec["pdb_id"],
            "ab_modality": rec["ab_modality"],
            "ab_seq": rec["ab_seq"],
            "ag_seqs": rec["ag_seqs"],
            "num_residues": rec["num_residues"],
            "chain_ids": rec["chain_ids"],
            "chain_seqs": rec["chain_seqs"],
            "aatype": rec["aatype"],
            "chain_type": rec["chain_type"],
            "subchain_type": rec["subchain_type"],
            "cdr_mask": rec["cdr_mask"],
            "cdr_code": rec["cdr_code"],
            "peptide_bond_mask": rec["peptide_bond_mask"],
            "gt_coords14": rec["gt_coords14"],
            "gt_atom14_mask": rec["gt_atom14_mask"],
            "gt_res_mask": rec["gt_res_mask"],
            "decoy_coords14": torch.stack(out_c14_list, dim=0),
            "decoy_atom14_mask": torch.stack(out_m14_list, dim=0),
            "src_decoy_idx": torch.tensor(src_decoy_idxs, dtype=torch.long),
            "pose_tags": tags,
            "metrics": metrics_list,
            "dockq": torch.tensor([m["dockq"] for m in metrics_list], dtype=torch.float32),
            "dockq_f1": torch.tensor([m["dockq_f1"] for m in metrics_list], dtype=torch.float32),
            "irmsd": torch.tensor([m["irmsd"] for m in metrics_list], dtype=torch.float32),
            "lrmsd": torch.tensor([m["lrmsd"] for m in metrics_list], dtype=torch.float32),
            "fnat": torch.tensor([m["fnat"] for m in metrics_list], dtype=torch.float32),
            "n_bb_clash_30": torch.tensor([m["n_bb_clash_30"] for m in metrics_list], dtype=torch.float32),
        }
        return {k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in out_d.items()}
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_pt", type=str, required=True)
    ap.add_argument("--out_pt", type=str, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--use_decoy_monomers", action="store_true")
    args = ap.parse_args()

    torch.multiprocessing.set_sharing_strategy("file_system")
    recs = torch.load(args.in_pt, weights_only=False)
    out: List[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_gen_complex_surface_decoys, r, args.seed, args.use_decoy_monomers) for r in recs]
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res is not None:
                out.append({k: (torch.from_numpy(v.copy()) if isinstance(v, np.ndarray) else v) for k, v in res.items()})
            if idx % 200 == 0 or idx == len(recs):
                print(f"[SurfDecoys] {idx}/{len(recs)} (kept {len(out)})", flush=True)

    out.sort(key=lambda x: x["complex_key"])
    torch.save(out, args.out_pt)
    if out:
        all_dq = torch.cat([r["dockq"] for r in out])
        all_bb = torch.cat([r["n_bb_clash_30"] for r in out])
        print(
            f"Saved {len(out)} surface-docked complexes ({len(out)*6} poses) -> {args.out_pt} | "
            f"mean DockQ={float(all_dq.mean()):.4f}, frac(DockQ<0.23)={float((all_dq<0.23).float().mean()):.3f}, "
            f"zero_bb30={float((all_bb==0).float().mean()):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
