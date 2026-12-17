#!/usr/bin/env python3
"""Build leakage-free all-atom (atom14) training, validation, and test splits for EquiPair-QA.

Outputs under `<base>/splits/`:
  - locked_test519_allatom.pt
  - val68_allatom.pt
  - af3_dedup_439_allatom.pt
  - af3_ext_train_allatom.pt
  - af3_ext_val_allatom.pt
  - edm_v8_clean_train_allatom.pt
  - SPLIT_LEAKAGE_AUDIT_V2.json
"""
from __future__ import annotations

import argparse
import csv
import functools
import gzip
import json
import os
import random
import sys
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.data.all_atom_io import AllAtomComplex, match_reference_all_atom, parse_all_atom_structure
from dhn_jit.data.pdb_io import infer_peptide_bond_mask
from common_metrics import (
    align_af3_confidence_to_res_ids,
    align_reference_with_chain_map,
    compute_capri_metrics,
    infer_cdr_masks_and_codes,
    seq_from_aatype,
    split_chains_from_complex,
)

GPFS_EDM_PREFIX = "/remote-home/tinghaoxia/jit_fixed_reference.S2bAqdWn/abag_data/EDM_COMPLETED_EXPORT_20261116"
PRO_EDM_PREFIX = "/data/home/chengyongzhi/ab_ag_codex_work/output/EDM_COMPLETED_EXPORT_20261116"
EDM_PREFIX = PRO_EDM_PREFIX
AF3_ROOT_PREFIX = ""
AF3_FIXED_CSV = "/data/home/chengyongzhi/ab_ag_af3_predictions/AF3_FIXED_500.csv"
AF3_EXT_INV = "/data/home/chengyongzhi/ab_ag_af3_predictions/af3_extension1000_20261204/DOWNLOAD_INVENTORY_550.csv"
AF3_EXT_SEL = "/data/home/chengyongzhi/ab_ag_af3_predictions/af3_extension1000_20261204/selected_1000.csv"
V8_MANIFEST = f"{PRO_EDM_PREFIX}/VALID_V8/MANIFEST.csv"
MASTER_V2_CSV = "/data/home/chengyongzhi/ab_ag_codex_work/output/master_v2_working_2026-10-20/master_v2_source_records.csv"


def _map_af3_path(p: str) -> Path:
    if Path(p).exists():
        return Path(p)
    if AF3_ROOT_PREFIX:
        if p.startswith("/"):
            cand = Path(AF3_ROOT_PREFIX) / p.lstrip("/")
            if cand.exists():
                return cand
        else:
            cand = Path(AF3_ROOT_PREFIX) / "data/home/chengyongzhi/ab_ag_codex_work" / p
            if cand.exists():
                return cand
            cand2 = Path(AF3_ROOT_PREFIX) / p
            if cand2.exists():
                return cand2
    return Path(p)


def _rewrite_edm_path(p: str) -> Path:
    if p.startswith(GPFS_EDM_PREFIX):
        return Path(EDM_PREFIX + p[len(GPFS_EDM_PREFIX):])
    if p.startswith(PRO_EDM_PREFIX):
        return Path(EDM_PREFIX + p[len(PRO_EDM_PREFIX):])
    return Path(p)


@functools.lru_cache(maxsize=250_000)
def _seq_id_cached(a: str, b: str, min_q_milli: int) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a > b:
        a, b = b, a
    min_thresh = min_q_milli / 1000.0
    la, lb = len(a), len(b)
    if (2.0 * min(la, lb)) / (la + lb) < min_thresh:
        return 0.0
    sm = SequenceMatcher(None, a, b, autojunk=False)
    if sm.real_quick_ratio() < min_thresh or sm.quick_ratio() < min_thresh:
        return 0.0
    return float(sm.ratio())


def _seq_id(a: str, b: str, min_thresh: float = 0.45) -> float:
    return _seq_id_cached(a, b, int(round(min_thresh * 1000)))


@functools.lru_cache(maxsize=250_000)
def _pair_ag_seq_id_tuple(ags_a: Tuple[str, ...], ags_b: Tuple[str, ...], min_q_milli: int) -> float:
    if len(ags_a) == 1 and len(ags_b) == 1:
        return _seq_id_cached(ags_a[0], ags_b[0], min_q_milli)
    cat_a = "".join(sorted(ags_a))
    cat_b = "".join(sorted(ags_b))
    best = _seq_id_cached(cat_a, cat_b, min_q_milli)
    if best > 0.90:
        return best
    for sa in ags_a:
        for sb in ags_b:
            s = _seq_id_cached(sa, sb, min_q_milli)
            if s > best:
                best = s
                if best > 0.90:
                    return best
    return best


def _pair_ag_seq_id(ags_a: Sequence[str], ags_b: Sequence[str], min_thresh: float = 0.45) -> float:
    return _pair_ag_seq_id_tuple(tuple(ags_a), tuple(ags_b), int(round(min_thresh * 1000)))


def _is_near_dup(
    pdb_id: str,
    ab_seq: str,
    ag_seqs: Sequence[str],
    ref_pdbs: Set[str],
    ref_seqs: Sequence[Tuple[str, str, Tuple[str, ...]]],
    ab_thresh: float = 0.90,
    ag_thresh: float = 0.90,
) -> Optional[str]:
    pid = pdb_id.upper().strip()
    if pid in ref_pdbs:
        return f"pdb_id:{pid}"
    ag_t = tuple(ag_seqs)
    for r_pid, r_ab, r_ags in ref_seqs:
        if _pair_ag_seq_id(ag_t, r_ags, ag_thresh) > ag_thresh:
            if _seq_id(ab_seq, r_ab, ab_thresh) > ab_thresh:
                return f"seq>0.90:{r_pid}"
    return None


def _max_ag_seq_id(ag_seqs: Sequence[str], ref_ag_list: Sequence[Tuple[str, ...]], min_thresh: float = 0.50) -> float:
    best = 0.0
    ag_t = tuple(ag_seqs)
    for r_ags in ref_ag_list:
        s = _pair_ag_seq_id(ag_t, r_ags, min_thresh)
        if s > best:
            best = s
            if best >= 0.999:
                break
    return best


def _ag_cluster_chunk_worker(args_t: Tuple[List[Tuple[str, ...]], int, int]) -> List[Tuple[int, int]]:
    u_ags, i_start, i_end = args_t
    n_u = len(u_ags)
    edges: List[Tuple[int, int]] = []
    for u_i in range(i_start, i_end):
        a_i = u_ags[u_i]
        for u_j in range(u_i + 1, n_u):
            if _pair_ag_seq_id_tuple(a_i, u_ags[u_j], 500) >= 0.50:
                edges.append((u_i, u_j))
    return edges


def _process_edm_complex_task(task: dict) -> Optional[dict]:
    """Worker for Val68 / Locked Test519 (fixed 10 frames from manifest) or V8 Clean Train (stratified 12 frames)."""
    try:
        ref_path = Path(task["gt_pdb"])
        ref_cpx = parse_all_atom_structure(ref_path)
        N = len(ref_cpx.res_ids)
        heavy_set = set(task["heavy_chains"])
        light_set = set(task["light_chains"])
        ag_set = set(task["antigen_chains"])

        chain_type = torch.zeros((N,), dtype=torch.long)
        subchain_type = torch.zeros((N,), dtype=torch.long)
        valid_c = 0
        has_ab = False
        has_ag = False
        for i, cid in enumerate(ref_cpx.chain_ids):
            if cid in heavy_set:
                chain_type[i] = 0
                subchain_type[i] = 0
                has_ab = True
                valid_c += 1
            elif cid in light_set:
                chain_type[i] = 0
                subchain_type[i] = 1
                has_ab = True
                valid_c += 1
            elif cid in ag_set:
                chain_type[i] = 1
                subchain_type[i] = 2
                has_ag = True
                valid_c += 1
            else:
                # Unexpected chain excluded cleanly
                return None
        if valid_c != N or not has_ab or not has_ag:
            return None

        cdr_mask, cdr_code = infer_cdr_masks_and_codes(ref_cpx.aatype, ref_cpx.chain_ids, subchain_type)
        pb_mask = infer_peptide_bond_mask(ref_cpx.res_ids, ref_cpx.coords14[:, :4, :])

        chains_split = split_chains_from_complex(ref_cpx)
        ab_seqs: List[str] = []
        ag_seqs: List[str] = []
        for cid, _, seq in chains_split:
            if cid in heavy_set or cid in light_set:
                ab_seqs.append(seq)
            else:
                ag_seqs.append(seq)
        ab_seq_cat = "".join(ab_seqs)

        cand_paths = [Path(p) for p in task["decoy_pdbs"]]
        frame_ids = list(task["frames"])
        parsed_c14: List[torch.Tensor] = []
        parsed_m14: List[torch.Tensor] = []
        metrics_list: List[dict] = []

        for dp in cand_paths:
            dcpx = parse_all_atom_structure(dp)
            # Alignment check against reference residue IDs (EDM decoys have identical topology)
            if dcpx.res_ids == ref_cpx.res_ids:
                c14 = dcpx.coords14
                m14 = dcpx.atom14_mask
            else:
                c14, m14, rm = match_reference_all_atom(ref_cpx.res_ids, dcpx)
                if not bool(rm.all()):
                    return None
            met = compute_capri_metrics(c14, m14, ref_cpx.coords14, ref_cpx.atom14_mask, chain_type)
            parsed_c14.append(c14)
            parsed_m14.append(m14)
            metrics_list.append(met)

        keep_k = task.get("keep_stratified")
        if keep_k is not None and len(metrics_list) > keep_k:
            # Sort indices by DockQ and pick `keep_k` quantiles evenly across the quality spectrum
            order = np.argsort([m["dockq"] for m in metrics_list])
            sel_pos = np.unique(np.linspace(0, len(order) - 1, keep_k, dtype=int))
            sel = [int(order[p]) for p in sel_pos]
            # Guarantee frame_001 (start) is included if budget allows and missing
            if 0 not in sel and len(sel) >= 2:
                sel[len(sel) // 2] = 0
            sel = sorted(sel)
            parsed_c14 = [parsed_c14[i] for i in sel]
            parsed_m14 = [parsed_m14[i] for i in sel]
            metrics_list = [metrics_list[i] for i in sel]
            frame_ids = [frame_ids[i] for i in sel]

        c14_stack = torch.stack(parsed_c14, dim=0).to(torch.float16)  # [K, N, 14, 3]
        m14_stack = torch.stack(parsed_m14, dim=0)
        return _to_ipc_safe({
            "complex_key": task["complex_key"],
            "source_record_id": task.get("source_record_id", task["complex_key"]),
            "pdb_id": task["pdb_id"],
            "ab_modality": "VH_VL" if light_set else "VHH",
            "ab_seq": ab_seq_cat,
            "ag_seqs": ag_seqs,
            "num_residues": N,
            "chain_ids": ref_cpx.chain_ids,
            "chain_seqs": [(cid, seq, 0 if cid in heavy_set else (1 if cid in light_set else 2)) for cid, _, seq in chains_split],
            "aatype": ref_cpx.aatype.to(torch.uint8),
            "chain_type": chain_type.to(torch.uint8),
            "subchain_type": subchain_type.to(torch.uint8),
            "cdr_mask": cdr_mask,
            "cdr_code": cdr_code.to(torch.uint8),
            "peptide_bond_mask": pb_mask,
            "gt_coords14": ref_cpx.coords14.to(torch.float16),
            "gt_atom14_mask": ref_cpx.atom14_mask,
            "gt_res_mask": torch.ones((N,), dtype=torch.bool),
            "decoy_coords14": c14_stack,
            "decoy_atom14_mask": m14_stack,
            "frames": frame_ids,
            "metrics": metrics_list,
            "dockq": torch.tensor([m["dockq"] for m in metrics_list], dtype=torch.float32),
            "dockq_f1": torch.tensor([m["dockq_f1"] for m in metrics_list], dtype=torch.float32),
            "irmsd": torch.tensor([m["irmsd"] for m in metrics_list], dtype=torch.float32),
            "lrmsd": torch.tensor([m["lrmsd"] for m in metrics_list], dtype=torch.float32),
            "fnat": torch.tensor([m["fnat"] for m in metrics_list], dtype=torch.float32),
            "n_bb_clash_30": torch.tensor([m["n_bb_clash_30"] for m in metrics_list], dtype=torch.float32),
        })
    except Exception as exc:
        print(f"[WARN _process_edm_complex_task failed on {task.get('complex_key')}]: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        return None


def _process_af3_dedup_task(task: dict) -> dict:
    """Build exact all-atom AF3-Dedup record verified <1e-3 A against af3_dedup_bundle."""
    import pickle

    rec = pickle.loads(task["rec_bytes"])
    N = int(rec["num_residues"])
    zp = Path(task["zip_path"])
    ref_path = Path(task["reference_path"])
    ref_cpx = parse_all_atom_structure(ref_path)

    raw_x0 = rec["x0_samples_f32_bytes"]
    if isinstance(raw_x0, list):
        x0_ref_bb = np.stack([np.frombuffer(b, dtype=np.float32).reshape(N, 4, 3) for b in raw_x0], axis=0)
    else:
        x0_ref_bb = np.frombuffer(raw_x0, dtype=np.float32).reshape(5, N, 4, 3)
    gt_ref_bb = np.frombuffer(rec["gt_f32_bytes"], dtype=np.float32).reshape(N, 4, 3)
    gt_mask_bundle = np.asarray(rec["gt_mask"], dtype=bool)

    rec_cids = list(rec["chain_ids"])
    rec_res_keys: List[Tuple[str, int, str]] = []
    per_chain_counter: Dict[str, int] = {}
    for cid in rec_cids:
        k = per_chain_counter.get(cid, 0) + 1
        per_chain_counter[cid] = k
        rec_res_keys.append((cid, k, ""))

    role_map = {}
    for cm in rec["chains_meta"]:
        rl = cm["role"].lower()
        cid = cm["predicted_chain_id"]
        if rl in ("vhh", "vh", "heavy"):
            role_map[cid] = 0
        elif rl in ("vl", "light"):
            role_map[cid] = 1
        else:
            role_map[cid] = 2

    chain_type = torch.tensor(rec["chain_type"], dtype=torch.long)
    subchain_type = torch.tensor([role_map.get(c, 2 if ct == 1 else 0) for c, ct in zip(rec_cids, rec["chain_type"])], dtype=torch.long)
    aatype = torch.tensor(rec["aatype"], dtype=torch.long)
    cdr_mask_bundle = torch.tensor(rec["cdr_mask"], dtype=torch.bool)
    _, cdr_code = infer_cdr_masks_and_codes(aatype, rec_cids, subchain_type)

    dec_c14_list: List[torch.Tensor] = []
    dec_m14_list: List[torch.Tensor] = []
    conf_list: List[dict] = []
    metrics_list: List[dict] = []
    max_bb_err = 0.0

    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        # First sample determines reference alignment
        gt_c14_aligned = None
        gt_m14_aligned = None
        gt_rm_aligned = None

        for s_idx in range(5):
            pref = f"seed-1_sample-{s_idx}/"
            cif_name = next(n for n in names if n.startswith(pref) and n.endswith("_model.cif"))
            sc_name = next(n for n in names if n.startswith(pref) and n.endswith("_summary_confidences.json"))
            cf_name = next(n for n in names if n.startswith(pref) and n.endswith("_confidences.json"))

            cif_text = zf.read(cif_name).decode("utf-8", errors="ignore")
            dcpx = parse_all_atom_structure(text=cif_text, fmt="cif")
            if dcpx.res_ids == rec_res_keys:
                c14, m14 = dcpx.coords14, dcpx.atom14_mask
            else:
                c14, m14, rm = match_reference_all_atom(rec_res_keys, dcpx)
                assert bool(rm.all()), f"{rec['source_record_id']} sample-{s_idx} missing residues"

            bb_err = float(np.abs(c14[:, :4, :].numpy() - x0_ref_bb[s_idx]).max())
            max_bb_err = max(max_bb_err, bb_err)
            assert bb_err < 1e-3, f"BB parity failed on {rec['source_record_id']} s{s_idx}: {bb_err}"

            if gt_c14_aligned is None:
                # Match ref_cpx onto dcpx/rec_cids using Kabsch/position similarity vs gt_ref_bb
                # First try exact coordinate match against gt_ref_bb for each ref chain
                ref_chains = split_chains_from_complex(ref_cpx)
                dec_chains = split_chains_from_complex(dcpx)
                # Build ref_chain_roles by matching sequences/roles to decoy chains or gt_ref_bb
                ref_roles: List[Tuple[str, int, str]] = []
                # Use exact CA distance against gt_ref_bb where gt_mask_bundle is True
                gt_ca_ref = torch.from_numpy(gt_ref_bb[:, 1, :])
                gt_ca_mask = torch.from_numpy(gt_mask_bundle)
                used_d = set()
                for rcid, ridxs, rseq in ref_chains:
                    best_role = 2
                    best_score = 1e9
                    best_dcid = None
                    for dcid, didxs, dseq in dec_chains:
                        if len(didxs) == len(ridxs) and _seq_id(dseq, rseq) > 0.75:
                            # Compare RMSD if possible, else seq score
                            d_sub = np.array([gt_ref_bb[i, 1] for i in didxs if gt_mask_bundle[i]])
                            if len(d_sub) > 0 and len(ridxs) == len(didxs):
                                gm_sub = np.array([gt_mask_bundle[i] for i in didxs])
                                err = float(np.linalg.norm(ref_cpx.coords14[ridxs, 1].numpy()[gm_sub] - d_sub, axis=-1).mean())
                            else:
                                err = 100.0 * (1.0 - _seq_id(dseq, rseq))
                            bonus = -10.0 if dcid not in used_d else 0.0
                            if err + bonus < best_score:
                                best_score = err + bonus
                                best_role = role_map[dcid]
                                best_dcid = dcid
                    if best_dcid is not None:
                        used_d.add(best_dcid)
                    ref_roles.append((rcid, best_role, rseq))

                gt_c14_aligned, gt_m14_aligned, gt_rm_aligned = align_reference_with_chain_map(
                    decoy_cpx=AllAtomComplex(
                        coords14=c14, atom14_mask=m14, aatype=aatype,
                        chain_ids=rec_cids, res_ids=rec_res_keys, resnames=dcpx.resnames,
                    ),
                    decoy_chain_map=role_map,
                    ref_cpx=ref_cpx,
                    ref_chain_roles=ref_roles,
                    allow_symmetry=True,
                )

            summary = json.loads(zf.read(sc_name))
            conf = json.loads(zf.read(cf_name))
            c_aligned = align_af3_confidence_to_res_ids(summary, conf, cif_text, rec_res_keys)
            s_meta = rec["sample_meta"][s_idx]
            c_aligned["abag_pair_iptm_mean"] = float(s_meta.get("abag_chain_pair_iptm_mean", c_aligned["iptm"]))
            c_aligned["abag_pae_mean_A"] = float(s_meta.get("abag_pae_mean_A", 0.0))
            c_aligned["is_platform_top"] = bool(s_meta.get("is_platform_top", False))
            conf_list.append(c_aligned)

            met = compute_capri_metrics(
                c14, m14, gt_c14_aligned, gt_m14_aligned & gt_rm_aligned.unsqueeze(-1), chain_type
            )
            metrics_list.append(met)
            dec_c14_list.append(c14)
            dec_m14_list.append(m14)

    pb_mask = infer_peptide_bond_mask(rec_res_keys, dec_c14_list[0][:, :4, :])
    # Chain seqs
    c_seqs: List[Tuple[str, str, int]] = []
    cur_c = None
    cur_i: List[int] = []
    for i, cid in enumerate(rec_cids):
        if cid != cur_c:
            if cur_i and cur_c is not None:
                c_seqs.append((cur_c, seq_from_aatype(aatype[cur_i].tolist()), role_map[cur_c]))
            cur_c = cid
            cur_i = [i]
        else:
            cur_i.append(i)
    if cur_i and cur_c is not None:
        c_seqs.append((cur_c, seq_from_aatype(aatype[cur_i].tolist()), role_map[cur_c]))

    csv_dockq = torch.tensor([float(m["csv_DockQ"]) for m in rec["sample_meta"]], dtype=torch.float32)
    csv_irmsd = torch.tensor([float(m["csv_iRMSD"]) for m in rec["sample_meta"]], dtype=torch.float32)
    csv_lrmsd = torch.tensor([float(m["csv_LRMSD"]) for m in rec["sample_meta"]], dtype=torch.float32)
    csv_fnat = torch.tensor([float(m["csv_fnat"]) for m in rec["sample_meta"]], dtype=torch.float32)
    csv_f1 = torch.tensor([float(m["csv_F1"]) for m in rec["sample_meta"]], dtype=torch.float32)

    return _to_ipc_safe({
        "source_record_id": rec["source_record_id"],
        "complex_key": rec["source_record_id"],
        "pdb_id": rec["pdb_id"],
        "batch": rec["batch"],
        "ab_modality": rec["ab_modality"],
        "ab_seq": rec["ab_seq"],
        "ag_seqs": list(rec["ag_seqs"]),
        "in_val68": bool(rec["in_val68"]),
        "in_test519": bool(rec["in_test519"]),
        "in_roles_train1310": bool(rec["in_roles_train1310"]),
        "num_residues": N,
        "chain_ids": rec_cids,
        "chain_seqs": c_seqs,
        "aatype": aatype.to(torch.uint8),
        "chain_type": chain_type.to(torch.uint8),
        "subchain_type": subchain_type.to(torch.uint8),
        "cdr_mask": cdr_mask_bundle,
        "cdr_code": cdr_code.to(torch.uint8),
        "peptide_bond_mask": pb_mask,
        "gt_coords14": gt_c14_aligned.to(torch.float16),
        "gt_atom14_mask": gt_m14_aligned,
        "gt_res_mask": gt_rm_aligned,
        "decoy_coords14": torch.stack(dec_c14_list, dim=0).to(torch.float16),
        "decoy_atom14_mask": torch.stack(dec_m14_list, dim=0),
        "conf": conf_list,
        "sample_meta": rec["sample_meta"],
        "dockq": csv_dockq,
        "recomputed_dockq": torch.tensor([m["dockq"] for m in metrics_list], dtype=torch.float32),
        "dockq_f1": torch.tensor([(float(csv_f1[k]) + 1.0 / (1.0 + (float(csv_irmsd[k]) / 1.5) ** 2) + 1.0 / (1.0 + (float(csv_lrmsd[k]) / 8.5) ** 2)) / 3.0 for k in range(5)], dtype=torch.float32),
        "irmsd": csv_irmsd,
        "lrmsd": csv_lrmsd,
        "fnat": csv_fnat,
        "f1": csv_f1,
        "n_bb_clash_30": torch.tensor([m["n_bb_clash_30"] for m in metrics_list], dtype=torch.float32),
        "max_bb_parity_err": float(max_bb_err),
    })


def _process_af3_ext_task(task: dict) -> Optional[dict]:
    """Parse AF3-Ext-550 record (PLATFORM_ZIP or STORED_COMPRESSED_FILES) & compute exact CAPRI metrics."""
    try:
        ce = json.load(open(task["completeness_evidence"]))
        inp = json.load(open(task["input_path"]))
        ref_cpx = parse_all_atom_structure(Path(task["reference_path"]))
        ref_chains = split_chains_from_complex(ref_cpx)
        ref_cids_present = {cid for cid, _, _ in ref_chains}

        # Map completeness_evidence chains -> roles (0=H/VHH, 1=L, 2=Ag)
        ce_chains = ce.get("chains", [])
        ce_entries: List[Tuple[str, int, str]] = []
        for ch in ce_chains:
            roles_l = [r.lower() for r in ch.get("roles", [])]
            if any(r in ("vh", "heavy", "vhh") for r in roles_l):
                rl = 0
            elif any(r in ("vl", "light") for r in roles_l):
                rl = 1
            else:
                rl = 2
            ac = ch.get("auth_chain", "")
            lc = ch.get("label_chain", "")
            cid = ac if ac in ref_cids_present else lc
            if cid in ref_cids_present:
                ce_entries.append((cid, rl, ch.get("target_sequence", "")))
        if not ce_entries:
            return None

        # Predicted AF3 chains A, B, ... match input_path['molecules'] order
        mols = [m for m in inp.get("molecules", []) if m.get("type", "protein") == "protein"]
        if not mols:
            return None
        pred_role_map: Dict[str, int] = {}
        used_ce = set()
        for m_idx, mol in enumerate(mols):
            pred_cid = chr(ord("A") + m_idx)
            mseq = mol["sequence"]
            best_i = None
            best_sc = -1.0
            for ci, (_, r_rl, r_seq) in enumerate(ce_entries):
                sc = 2.0 if mseq == r_seq else _seq_id(mseq, r_seq)
                if ci not in used_ce:
                    sc += 0.1
                if sc > best_sc:
                    best_sc = sc
                    best_i = ci
            if best_i is None or best_sc < 0.5:
                return None
            used_ce.add(best_i)
            pred_role_map[pred_cid] = ce_entries[best_i][1]

        if not any(v in (0, 1) for v in pred_role_map.values()) or not any(v == 2 for v in pred_role_map.values()):
            return None

        ref_chain_roles: List[Tuple[str, int, str]] = []
        ce_by_cid = {cid: rl for cid, rl, _ in ce_entries}
        for cid, _, rseq in ref_chains:
            if cid in ce_by_cid:
                ref_chain_roles.append((cid, ce_by_cid[cid], rseq))
        if len(ref_chain_roles) != len(ref_chains):
            return None

        fmt = task["format"]
        src_path = Path(task["path"])
        samples_raw: List[Tuple[str, dict, dict]] = []

        if fmt == "PLATFORM_ZIP":
            with zipfile.ZipFile(src_path) as zf:
                names = zf.namelist()
                for s_idx in range(5):
                    pref = f"seed-1_sample-{s_idx}/"
                    cifs = [n for n in names if n.startswith(pref) and n.endswith("_model.cif")]
                    scs = [n for n in names if n.startswith(pref) and n.endswith("_summary_confidences.json")]
                    cfs = [n for n in names if n.startswith(pref) and n.endswith("_confidences.json")]
                    if not (cifs and scs and cfs):
                        return None
                    samples_raw.append((
                        zf.read(cifs[0]).decode("utf-8", errors="ignore"),
                        json.loads(zf.read(scs[0])),
                        json.loads(zf.read(cfs[0])),
                    ))
        else:
            for s_idx in range(5):
                sdir = src_path / f"seed-1_sample-{s_idx}"
                cifs = list(sdir.glob("*_model.cif*"))
                scs = list(sdir.glob("*_summary_confidences.json*"))
                cfs = list(sdir.glob("*_confidences.json*"))
                if not (cifs and scs and cfs):
                    return None
                cif_txt = gzip.open(cifs[0], "rt").read() if cifs[0].suffix == ".gz" else cifs[0].read_text()
                sc_d = json.load(gzip.open(scs[0], "rt") if scs[0].suffix == ".gz" else open(scs[0]))
                cf_d = json.load(gzip.open(cfs[0], "rt") if cfs[0].suffix == ".gz" else open(cfs[0]))
                samples_raw.append((cif_txt, sc_d, cf_d))

        c14_list: List[torch.Tensor] = []
        m14_list: List[torch.Tensor] = []
        conf_list: List[dict] = []
        metrics_list: List[dict] = []

        cpx0 = parse_all_atom_structure(text=samples_raw[0][0], fmt="cif")
        if any(cid not in pred_role_map for cid in cpx0.chain_ids):
            return None
        N = len(cpx0.res_ids)
        chain_type = torch.tensor([1 if pred_role_map[c] == 2 else 0 for c in cpx0.chain_ids], dtype=torch.long)
        subchain_type = torch.tensor([pred_role_map[c] for c in cpx0.chain_ids], dtype=torch.long)
        cdr_mask, cdr_code = infer_cdr_masks_and_codes(cpx0.aatype, cpx0.chain_ids, subchain_type)
        pb_mask = infer_peptide_bond_mask(cpx0.res_ids, cpx0.coords14[:, :4, :])

        gt_c14, gt_m14, gt_rm = align_reference_with_chain_map(
            cpx0, pred_role_map, ref_cpx, ref_chain_roles, allow_symmetry=True
        )
        gt_m14_eff = gt_m14 & gt_rm.unsqueeze(-1)

        for s_idx, (cif_txt, sc_d, cf_d) in enumerate(samples_raw):
            dcpx = cpx0 if s_idx == 0 else parse_all_atom_structure(text=cif_txt, fmt="cif")
            if dcpx.res_ids == cpx0.res_ids:
                c14, m14 = dcpx.coords14, dcpx.atom14_mask
            else:
                c14, m14, rm = match_reference_all_atom(cpx0.res_ids, dcpx)
                if not bool(rm.all()):
                    return None
            met = compute_capri_metrics(c14, m14, gt_c14, gt_m14_eff, chain_type)
            c_aligned = align_af3_confidence_to_res_ids(sc_d, cf_d, cif_txt, cpx0.res_ids)
            # Compute mean Ab<->Ag pair iptm from chain_pair_iptm matrix
            cpi = sc_d.get("chain_pair_iptm")
            if cpi and len(cpi) == len(mols):
                ab_is = [i for i in range(len(mols)) if pred_role_map[chr(ord("A") + i)] in (0, 1)]
                ag_is = [i for i in range(len(mols)) if pred_role_map[chr(ord("A") + i)] == 2]
                vals = [float(cpi[a][g]) for a in ab_is for g in ag_is if cpi[a][g] is not None]
                c_aligned["abag_pair_iptm_mean"] = float(sum(vals) / len(vals)) if vals else c_aligned["iptm"]
            else:
                c_aligned["abag_pair_iptm_mean"] = c_aligned["iptm"]
            c14_list.append(c14)
            m14_list.append(m14)
            conf_list.append(c_aligned)
            metrics_list.append(met)

        chains_split = split_chains_from_complex(cpx0)
        ab_seqs = [seq for cid, _, seq in chains_split if pred_role_map[cid] in (0, 1)]
        ag_seqs = [seq for cid, _, seq in chains_split if pred_role_map[cid] == 2]

        return _to_ipc_safe({
            "source_record_id": task["source_record_id"],
            "complex_key": task["source_record_id"],
            "pdb_id": task["pdb_id"],
            "ab_modality": task["antibody_type"],
            "ab_seq": "".join(ab_seqs),
            "ag_seqs": ag_seqs,
            "num_residues": N,
            "chain_ids": cpx0.chain_ids,
            "chain_seqs": [(cid, seq, pred_role_map[cid]) for cid, _, seq in chains_split],
            "aatype": cpx0.aatype.to(torch.uint8),
            "chain_type": chain_type.to(torch.uint8),
            "subchain_type": subchain_type.to(torch.uint8),
            "cdr_mask": cdr_mask,
            "cdr_code": cdr_code.to(torch.uint8),
            "peptide_bond_mask": pb_mask,
            "gt_coords14": gt_c14.to(torch.float16),
            "gt_atom14_mask": gt_m14,
            "gt_res_mask": gt_rm,
            "decoy_coords14": torch.stack(c14_list, dim=0).to(torch.float16),
            "decoy_atom14_mask": torch.stack(m14_list, dim=0),
            "conf": conf_list,
            "metrics": metrics_list,
            "dockq": torch.tensor([m["dockq"] for m in metrics_list], dtype=torch.float32),
            "dockq_f1": torch.tensor([m["dockq_f1"] for m in metrics_list], dtype=torch.float32),
            "irmsd": torch.tensor([m["irmsd"] for m in metrics_list], dtype=torch.float32),
            "lrmsd": torch.tensor([m["lrmsd"] for m in metrics_list], dtype=torch.float32),
            "fnat": torch.tensor([m["fnat"] for m in metrics_list], dtype=torch.float32),
            "f1": torch.tensor([m["f1"] for m in metrics_list], dtype=torch.float32),
            "n_bb_clash_30": torch.tensor([m["n_bb_clash_30"] for m in metrics_list], dtype=torch.float32),
        })
    except Exception as exc:
        print(f"[WARN _process_af3_ext_task failed on {task.get('source_record_id')}]: {exc}", file=sys.stderr, flush=True)
        return None


def _to_ipc_safe(obj):
    if isinstance(obj, torch.Tensor):
        return ("__T__", obj.detach().cpu().numpy())
    if isinstance(obj, dict):
        return {k: _to_ipc_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_ipc_safe(v) for v in obj]
    return obj


def _from_ipc_safe(obj):
    if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "__T__":
        return torch.from_numpy(obj[1].copy())
    if isinstance(obj, dict):
        return {k: _from_ipc_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_ipc_safe(v) for v in obj]
    return obj


def _run_pool(tasks: List[dict], fn, workers: int, desc: str) -> List[dict]:
    out: List[dict] = []
    if not tasks:
        return out
    torch.multiprocessing.set_sharing_strategy("file_system")

    def _wrapped(t):
        r = fn(t)
        return _to_ipc_safe(r) if r is not None else None

    # Use module-level wrapper? Wait: local closure can't be pickled! Call fn directly if workers use global wrapper:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                out.append(_from_ipc_safe(res))
            if done % 100 == 0 or done == len(tasks):
                print(f"[{desc}] {done}/{len(tasks)} done (kept {len(out)})", flush=True)
    return out


def _group_edm_manifest(manifest_rows: List[dict], roles_by_folder: Dict[str, dict]) -> List[dict]:
    by_ckey: Dict[str, List[dict]] = {}
    for r in manifest_rows:
        by_ckey.setdefault(r["complex_key"], []).append(r)
    tasks: List[dict] = []
    for ckey, rows in sorted(by_ckey.items()):
        rows = sorted(rows, key=lambda x: int(x["frame"]))
        r0 = rows[0]
        folder = r0["folder"]
        role_info = roles_by_folder.get(folder, {})
        tasks.append({
            "complex_key": ckey,
            "source_record_id": role_info.get("source_record_id", ckey),
            "pdb_id": r0["pdb_id"],
            "folder": folder,
            "gt_pdb": str(_rewrite_edm_path(r0["gt_pdb"])),
            "decoy_pdbs": [str(_rewrite_edm_path(x["decoy_pdb"])) for x in rows],
            "frames": [int(x["frame"]) for x in rows],
            "heavy_chains": list(r0["heavy_chains"]),
            "light_chains": list(r0["light_chains"]),
            "antigen_chains": list(r0["antigen_chains"]),
        })
    return tasks


def _resolve_v8_chain_roles(v8_row: dict, roles_train: Dict[str, dict], m2_map: Dict[str, dict]) -> Optional[Tuple[List[str], List[str], List[str]]]:
    folder = v8_row["folder"]
    if folder in roles_train:
        ri = roles_train[folder]
        h, l, ag = list(ri.get("heavy", [])), list(ri.get("light", [])), list(ri.get("antigen", []))
        if (h or l) and ag:
            return h, l, ag

    # Fallback: match reference.pdb chains against master_v2_source_records vh/vl/antigen sequences
    m2 = m2_map.get(v8_row["source_record_id"])
    if m2 is None:
        return None
    ref_p = Path(EDM_PREFIX) / "PDB_PAIRS/structures" / folder / "ground_truth/reference.pdb"
    if not ref_p.exists():
        return None
    try:
        ref_cpx = parse_all_atom_structure(ref_p)
    except Exception:
        return None
    vh_seq = (m2.get("vh_sequence") or "").strip()
    vl_seq = (m2.get("vl_sequence") or "").strip()
    ag_raw = (m2.get("antigen_sequences") or "").strip()
    ag_list = [s.strip() for s in ag_raw.replace("|", ";").split(";") if s.strip()]
    h_c: List[str] = []
    l_c: List[str] = []
    ag_c: List[str] = []
    for cid, _, seq in split_chains_from_complex(ref_cpx):
        s_vh = _seq_id(seq, vh_seq) if vh_seq else 0.0
        s_vl = _seq_id(seq, vl_seq) if vl_seq else 0.0
        s_ag = max((_seq_id(seq, a) for a in ag_list), default=0.0)
        best = max(s_vh, s_vl, s_ag)
        if best < 0.70:
            return None
        if s_vh == best and s_vh >= s_ag and s_vh >= s_vl:
            h_c.append(cid)
        elif s_vl == best and s_vl >= s_ag:
            l_c.append(cid)
        else:
            ag_c.append(cid)
    if (h_c or l_c) and ag_c:
        return h_c, l_c, ag_c
    return None


def main() -> None:
    global EDM_PREFIX, AF3_ROOT_PREFIX, AF3_FIXED_CSV, AF3_EXT_INV, AF3_EXT_SEL, V8_MANIFEST, MASTER_V2_CSV
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=str, default="/data/home/wangjinxian/work/equiqa_v2_20261216")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--edm_prefix", type=str, default=PRO_EDM_PREFIX)
    ap.add_argument("--af3_root", type=str, default="")
    ap.add_argument("--master_v2_csv", type=str, default=MASTER_V2_CSV)
    ap.add_argument("--v8_manifest", type=str, default="", help="Override VALID_V8/MANIFEST.csv path")
    ap.add_argument("--step", type=str, default="all", choices=["all", "edm_eval", "af3", "edm_train", "audit"])
    args = ap.parse_args()

    EDM_PREFIX = args.edm_prefix
    AF3_ROOT_PREFIX = args.af3_root
    V8_MANIFEST = args.v8_manifest if args.v8_manifest else f"{EDM_PREFIX}/VALID_V8/MANIFEST.csv"
    MASTER_V2_CSV = args.master_v2_csv
    if AF3_ROOT_PREFIX:
        AF3_FIXED_CSV = str(_map_af3_path(AF3_FIXED_CSV))
        AF3_EXT_INV = str(_map_af3_path(AF3_EXT_INV))
        AF3_EXT_SEL = str(_map_af3_path(AF3_EXT_SEL))

    base = Path(args.base)
    meta_dir = base / "data_meta"
    out_dir = base / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    roles_val = {r["folder"]: r for r in json.load(open(meta_dir / "roles_validation.json"))}
    roles_test = {r["folder"]: r for r in json.load(open(meta_dir / "roles_test.json"))}
    roles_train = {r["folder"]: r for r in json.load(open(meta_dir / "roles_train.json"))}

    # 1. Val(68)
    val68_p = out_dir / "val68_allatom.pt"
    if (args.skip_existing and val68_p.exists()) or args.step not in ("all", "edm_eval"):
        val68_recs = torch.load(val68_p, weights_only=False) if val68_p.exists() else []
    else:
        m_val = json.load(open(meta_dir / "manifest_val.json"))
        val68_recs = _run_pool(_group_edm_manifest(m_val, roles_val), _process_edm_complex_task, args.workers, "Val68")
        assert len(val68_recs) == 68, f"Expected 68 Val68 complexes, got {len(val68_recs)}"
        val68_recs.sort(key=lambda x: x["complex_key"])
        torch.save(val68_recs, val68_p)
    print(f"Saved {len(val68_recs)} Val(68) complexes -> {val68_p}", flush=True)

    # 2. Locked Test(519)
    t519_p = out_dir / "locked_test519_allatom.pt"
    if (args.skip_existing and t519_p.exists()) or args.step not in ("all", "edm_eval"):
        t519_recs = torch.load(t519_p, weights_only=False) if t519_p.exists() else []
    else:
        m_test = json.load(open(meta_dir / "manifest_test_LOCKED.json"))
        t519_recs = _run_pool(_group_edm_manifest(m_test, roles_test), _process_edm_complex_task, args.workers, "Test519")
        assert len(t519_recs) == 519, f"Expected 519 Locked Test complexes, got {len(t519_recs)}"
        t519_recs.sort(key=lambda x: x["complex_key"])
        torch.save(t519_recs, t519_p)
    print(f"Saved {len(t519_recs)} Locked Test(519) complexes -> {t519_p}", flush=True)

    if args.step == "edm_eval":
        return

    # 3. AF3-Dedup-439 (contains AF3-Dedup-430 with in_val68 == False)
    af3d_p = out_dir / "af3_dedup_439_allatom.pt"
    if (args.skip_existing and af3d_p.exists()) or args.step not in ("all", "af3"):
        af3d_recs = torch.load(af3d_p, weights_only=False)
    else:
        import pickle
        with gzip.open(meta_dir / "af3_dedup_bundle.pkl.gz", "rb") as f:
            bundle = pickle.load(f)
        with open(AF3_FIXED_CSV) as f:
            r500 = {r["source_record_id"]: r for r in csv.DictReader(f)}
        sub_cache: Dict[str, dict] = {}
        tasks = []
        for rec in bundle["records"]:
            sid = rec["source_record_id"]
            row = r500[sid]
            mp = _map_af3_path(str(Path(row["manifest"]).parent / "SUBMISSIONS.json"))
            if str(mp) not in sub_cache:
                sub_cache[str(mp)] = {x["source_record_id"]: x for x in json.load(open(mp))}
            jid = sub_cache[str(mp)][sid]["job_id"]
            tasks.append({
                "rec_bytes": pickle.dumps(rec),
                "zip_path": str(_map_af3_path(str(Path(row["manifest"]).parent / "downloads" / f"{jid}.zip"))),
                "reference_path": str(_map_af3_path(row["reference_path"])),
            })
        af3d_recs = _run_pool(tasks, _process_af3_dedup_task, args.workers, "AF3-Dedup-439")
        assert len(af3d_recs) == 439, f"Expected 439 AF3-Dedup records, got {len(af3d_recs)}"
        af3d_recs.sort(key=lambda x: x["source_record_id"])
        max_err = max(r["max_bb_parity_err"] for r in af3d_recs)
        print(f"AF3-Dedup-439 max backbone parity error: {max_err:.6e} A", flush=True)
        torch.save(af3d_recs, af3d_p)
    print(f"Saved {len(af3d_recs)} AF3-Dedup-439 complexes -> {af3d_p}", flush=True)

    # Build locked holdout index (Val68 + Test519 + AF3-Dedup-439)
    locked_eval_recs = val68_recs + t519_recs + af3d_recs
    locked_pdbs = {r["pdb_id"].upper().strip() for r in locked_eval_recs}
    locked_seqs = [(r["pdb_id"].upper().strip(), r["ab_seq"], tuple(r["ag_seqs"])) for r in locked_eval_recs]

    # 4. AF3-Ext-550 -> filter against locked holdouts -> cluster by Ag>=0.50 -> 80/20 split
    af3_ext_tr_p = out_dir / "af3_ext_train_allatom.pt"
    af3_ext_va_p = out_dir / "af3_ext_val_allatom.pt"
    if (args.skip_existing and af3_ext_tr_p.exists() and af3_ext_va_p.exists()) or args.step not in ("all", "af3"):
        af3_ext_tr = torch.load(af3_ext_tr_p, weights_only=False)
        af3_ext_va = torch.load(af3_ext_va_p, weights_only=False)
    else:
        with open(AF3_EXT_SEL) as f:
            sel1000 = {r["source_record_id"]: r for r in csv.DictReader(f)}
        with open(AF3_EXT_INV) as f:
            inv550 = list(csv.DictReader(f))
        ext_tasks = []
        excluded_ext_pdb = 0
        for r in inv550:
            sid = r["source_record_id"]
            srow = sel1000[sid]
            if srow["pdb_id"].upper().strip() in locked_pdbs:
                excluded_ext_pdb += 1
                continue
            ext_tasks.append({
                "source_record_id": sid,
                "pdb_id": srow["pdb_id"],
                "antibody_type": srow["antibody_type"],
                "input_path": str(_map_af3_path(srow["input_path"])),
                "reference_path": str(_map_af3_path(srow["reference_path"])),
                "completeness_evidence": str(_map_af3_path(srow["completeness_evidence"])),
                "format": r["format"],
                "path": str(_map_af3_path(r["path"])),
            })
        print(f"AF3-Ext candidate tasks after fast PDB-ID filter: {len(ext_tasks)} (dropped {excluded_ext_pdb} exact PDB overlaps)", flush=True)
        raw_ext = _run_pool(ext_tasks, _process_af3_ext_task, args.workers, "AF3-Ext")
        clean_ext = []
        excluded_ext_seq = 0
        for rec in raw_ext:
            hit = _is_near_dup(rec["pdb_id"], rec["ab_seq"], rec["ag_seqs"], locked_pdbs, locked_seqs, 0.90, 0.90)
            if hit is not None:
                excluded_ext_seq += 1
                continue
            clean_ext.append(rec)
        print(f"AF3-Ext after Ab>0.90&Ag>0.90 filter: {len(clean_ext)} (dropped {excluded_ext_seq})", flush=True)

        # Cluster by connected components of Ag_seq_id >= 0.50 (or exact PDB_ID)
        n_ext = len(clean_ext)
        parent = list(range(n_ext))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        by_pdb: Dict[str, List[int]] = {}
        by_ag_seq: Dict[Tuple[str, ...], List[int]] = {}
        for i in range(n_ext):
            by_pdb.setdefault(clean_ext[i]["pdb_id"].upper(), []).append(i)
            by_ag_seq.setdefault(tuple(clean_ext[i]["ag_seqs"]), []).append(i)
        for idxs in by_pdb.values():
            for idx in idxs[1:]:
                _union(idxs[0], idx)
        for idxs in by_ag_seq.values():
            for idx in idxs[1:]:
                _union(idxs[0], idx)

        u_ags = sorted(by_ag_seq.keys())
        n_u = len(u_ags)
        if n_u > 1:
            chunk = max(1, (n_u + max(1, args.workers) - 1) // max(1, args.workers))
            tasks_ag = [(u_ags, s, min(n_u, s + chunk)) for s in range(0, n_u, chunk)]
            with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks_ag))) as ex:
                for edges in ex.map(_ag_cluster_chunk_worker, tasks_ag):
                    for u_i, u_j in edges:
                        _union(by_ag_seq[u_ags[u_i]][0], by_ag_seq[u_ags[u_j]][0])

        clusters_map: Dict[int, List[int]] = {}
        for i in range(n_ext):
            clusters_map.setdefault(_find(i), []).append(i)
        clusters = sorted(clusters_map.values(), key=lambda c: (-len(c), clean_ext[c[0]]["pdb_id"]))

        # Stratified greedy assignment of whole antigen clusters (~20% val, targeting balanced VHH ratio)
        target_val = max(1, int(round(0.20 * n_ext)))
        val_idxs: List[int] = []
        train_idxs: List[int] = []
        rng = random.Random(20261216)
        # Shuffle clusters of equal size deterministically
        grouped_sizes: Dict[int, List[List[int]]] = {}
        for c in clusters:
            grouped_sizes.setdefault(len(c), []).append(c)
        ordered_clusters: List[List[int]] = []
        for sz in sorted(grouped_sizes.keys()):
            cl = grouped_sizes[sz]
            rng.shuffle(cl)
            ordered_clusters.extend(cl)

        # Pick medium/small/mixed clusters cleanly to hit ~20% val without overloading one cluster
        tot_vhh = sum(1 for r in clean_ext if r["ab_modality"] == "VHH")
        target_val_vhh = 0.20 * tot_vhh
        cur_val_vhh = 0
        for c in ordered_clusters:
            c_vhh = sum(1 for i in c if clean_ext[i]["ab_modality"] == "VHH")
            need_more = len(val_idxs) + len(c) <= target_val + 4
            if len(val_idxs) < target_val and need_more:
                # Favor balancing VHH ratio
                if (len(val_idxs) == 0) or (abs((cur_val_vhh + c_vhh) - target_val_vhh * (len(val_idxs) + len(c)) / max(1, target_val)) <= abs(cur_val_vhh - target_val_vhh * len(val_idxs) / max(1, target_val)) + 1.5):
                    val_idxs.extend(c)
                    cur_val_vhh += c_vhh
                    continue
            train_idxs.extend(c)

        af3_ext_tr = sorted([clean_ext[i] for i in train_idxs], key=lambda x: x["source_record_id"])
        af3_ext_va = sorted([clean_ext[i] for i in val_idxs], key=lambda x: x["source_record_id"])
        assert len(af3_ext_tr) + len(af3_ext_va) >= 200, f"Too few AF3-Ext complexes: {len(af3_ext_tr)}+{len(af3_ext_va)}"
        torch.save(af3_ext_tr, af3_ext_tr_p)
        torch.save(af3_ext_va, af3_ext_va_p)
    print(f"AF3-Ext-Train: {len(af3_ext_tr)}, AF3-Ext-Val: {len(af3_ext_va)}", flush=True)

    if args.step == "af3":
        return

    # 5. Build EDM-V8-Clean-Train strictly disjoint from ALL eval sets (Val68 + Test519 + AF3-Dedup-439 + AF3-Ext-Val)
    all_eval_recs = locked_eval_recs + af3_ext_va
    eval_pdbs = {r["pdb_id"].upper().strip() for r in all_eval_recs}
    eval_seqs = [(r["pdb_id"].upper().strip(), r["ab_seq"], tuple(r["ag_seqs"])) for r in all_eval_recs]

    edm_tr_p = out_dir / "edm_v8_clean_train_allatom.pt"
    if (args.skip_existing and edm_tr_p.exists()) or args.step not in ("all", "edm_train"):
        edm_tr_recs = torch.load(edm_tr_p, weights_only=False)
    else:
        with open(V8_MANIFEST) as f:
            v8_rows = list(csv.DictReader(f))
        with open(MASTER_V2_CSV) as f:
            m2_map = {r["master_v2_record_id"]: r for r in csv.DictReader(f)}

        # Pre-filter by eval_pdbs first (fast!), resolve H/L/Ag chains, sample 16 frames -> keep 12 DockQ-stratified
        frame_pool = [1, 7, 13, 19, 25, 31, 37, 43, 50, 57, 64, 71, 78, 85, 92, 100]
        edm_tasks = []
        skipped_pdb = 0
        skipped_roles = 0
        for vr in v8_rows:
            if vr["pdb_id"].upper().strip() in eval_pdbs:
                skipped_pdb += 1
                continue
            resolved = _resolve_v8_chain_roles(vr, roles_train, m2_map)
            if resolved is None:
                skipped_roles += 1
                continue
            h_c, l_c, ag_c = resolved
            fdir = Path(EDM_PREFIX) / "PDB_PAIRS/structures" / vr["folder"]
            dp_list = [fdir / "decoys" / f"frame_{fi:03d}.pdb" for fi in frame_pool]
            if not all(dp.exists() for dp in dp_list):
                continue
            edm_tasks.append({
                "complex_key": vr["folder"],
                "source_record_id": vr["source_record_id"],
                "pdb_id": vr["pdb_id"],
                "folder": vr["folder"],
                "gt_pdb": str(fdir / "ground_truth/reference.pdb"),
                "decoy_pdbs": [str(dp) for dp in dp_list],
                "frames": frame_pool,
                "heavy_chains": h_c,
                "light_chains": l_c,
                "antigen_chains": ag_c,
                "keep_stratified": 12,
            })
        print(f"EDM-V8-Clean-Train tasks: {len(edm_tasks)} (skipped {skipped_pdb} eval-PDB overlaps, {skipped_roles} unresolved roles)", flush=True)
        raw_edm_tr = _run_pool(edm_tasks, _process_edm_complex_task, args.workers, "EDM-V8-Train")

        edm_tr_recs = []
        dropped_seq = 0
        for rec in raw_edm_tr:
            hit = _is_near_dup(rec["pdb_id"], rec["ab_seq"], rec["ag_seqs"], eval_pdbs, eval_seqs, 0.90, 0.90)
            if hit is not None:
                dropped_seq += 1
                continue
            edm_tr_recs.append(rec)
        edm_tr_recs.sort(key=lambda x: x["complex_key"])
        assert len(edm_tr_recs) >= 800, f"Too few EDM-V8-Clean-Train complexes: {len(edm_tr_recs)}"
        print(f"EDM-V8-Clean-Train final: {len(edm_tr_recs)} (dropped {dropped_seq} seq>0.90 overlaps)", flush=True)
        torch.save(edm_tr_recs, edm_tr_p)

    # Tag NovelAg on AF3-Ext-Val vs union of ALL training antigen sequences!
    all_train_ags = sorted({tuple(r["ag_seqs"]) for r in (edm_tr_recs + af3_ext_tr)})
    n_novel_ag = 0
    for r in af3_ext_va:
        max_ag_id = _max_ag_seq_id(r["ag_seqs"], all_train_ags, min_thresh=0.50)
        r["max_train_ag_seq_id"] = float(max_ag_id)
        r["is_novel_ag"] = bool(max_ag_id < 0.50)
        if r["is_novel_ag"]:
            n_novel_ag += 1
    torch.save(af3_ext_va, af3_ext_va_p)

    # Strict cross-split leakage audit across ALL (train, eval) pairs
    train_splits = {"EDM-V8-Clean-Train": edm_tr_recs, "AF3-Ext-Train": af3_ext_tr}
    eval_splits = {
        "Val(68)": val68_recs,
        "AF3-Ext-Val": af3_ext_va,
        "AF3-Dedup-430": [r for r in af3d_recs if not r["in_val68"]],
        "AF3-Dedup-439": af3d_recs,
        "Locked-Test(519)": t519_recs,
    }
    audit_pairs = {}
    for tname, trecs in train_splits.items():
        t_pdbs = {r["pdb_id"].upper().strip() for r in trecs}
        t_seqs = [(r["pdb_id"].upper().strip(), r["ab_seq"], tuple(r["ag_seqs"])) for r in trecs]
        for ename, erecs in eval_splits.items():
            e_pdbs = {r["pdb_id"].upper().strip() for r in erecs}
            pdb_ov = sorted(t_pdbs & e_pdbs)
            seq_ov = []
            for er in erecs:
                h = _is_near_dup(er["pdb_id"], er["ab_seq"], er["ag_seqs"], set(), t_seqs, 0.90, 0.90)
                if h is not None:
                    seq_ov.append((er["pdb_id"], h))
            assert len(pdb_ov) == 0, f"LEAKAGE PDB overlap {tname} vs {ename}: {pdb_ov[:5]}"
            assert len(seq_ov) == 0, f"LEAKAGE Seq>0.90 overlap {tname} vs {ename}: {seq_ov[:5]}"
            audit_pairs[f"{tname}__vs__{ename}"] = {"pdb_overlap": 0, "seq_overlap_ab90_ag90": 0}

    audit = {
        "counts": {
            "EDM-V8-Clean-Train": len(edm_tr_recs),
            "AF3-Ext-Train": len(af3_ext_tr),
            "AF3-Ext-Val": len(af3_ext_va),
            "AF3-Ext-Val_NovelAg": n_novel_ag,
            "Val(68)": len(val68_recs),
            "AF3-Dedup-430": len(eval_splits["AF3-Dedup-430"]),
            "AF3-Dedup-439": len(af3d_recs),
            "Locked-Test(519)": len(t519_recs),
        },
        "leakage_checks": audit_pairs,
        "status": "PASS_ZERO_LEAKAGE",
    }
    with open(out_dir / "SPLIT_LEAKAGE_AUDIT_V2.json", "w") as f:
        json.dump(audit, f, indent=2)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
