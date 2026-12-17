#!/usr/bin/env python3
"""Build all-atom (atom14) split from DeepRank-Ab Zenodo af3_test_set (60 complexes x multi-model PDBs) + reference."""
from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.data.all_atom_io import AllAtomComplex, match_reference_all_atom, parse_all_atom_structure
from dhn_jit.data.pdb_io import infer_peptide_bond_mask
from common_metrics import (
    align_reference_with_chain_map,
    compute_capri_metrics,
    infer_cdr_masks_and_codes,
    seq_from_aatype,
    split_chains_from_complex,
)


def _split_multimodel_pdb(pdb_path: Path, max_models: int = 25) -> List[Tuple[str, str]]:
    """Return evenly strided `(model_name, pdb_text)` entries from a multi-model PDB."""
    models: List[Tuple[str, str]] = []
    cur_lines: List[str] = []
    cur_name = "model_1"
    in_model = False
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("REMARK     MODEL "):
                parts = line.strip().split()
                cur_name = parts[-1] if parts else cur_name
            elif line.startswith("MODEL "):
                in_model = True
                cur_lines = []
            elif line.startswith("ENDMDL"):
                if cur_lines:
                    models.append((cur_name, "".join(cur_lines) + "END\n"))
                in_model = False
                cur_lines = []
            elif in_model and (line.startswith("ATOM  ") or line.startswith("TER")):
                cur_lines.append(line)
    if not models:
        return []
    if len(models) > max_models:
        idxs = np.linspace(0, len(models) - 1, max_models, dtype=int)
        models = [models[int(i)] for i in idxs]
    return models


def _is_antibody_seq(seq: str) -> bool:
    """Detect VH, VL, or merged VH+VL antibody sequence using conserved Cys/Trp/WGxG motifs."""
    if len(seq) < 85:
        return False
    # Check first domain [0:140]
    def _has_ig(sub: str) -> bool:
        c1 = "C" in sub[14:32]
        w1 = "W" in sub[28:48]
        jm = bool(re.search(r"[WF]G.G", sub[85:138]))
        c2 = "C" in sub[78:110]
        return (c1 and w1) or (c2 and jm)

    if _has_ig(seq[:min(len(seq), 145)]):
        return True
    if len(seq) > 180 and _has_ig(seq[105:min(len(seq), 255)]):
        return True
    return False


def _extract_ca_bfactor_pdb(pdb_text: str, res_ids: List[Tuple[str, int, str]]) -> torch.Tensor:
    ca_b: Dict[Tuple[str, int, str], float] = {}
    for ln in pdb_text.splitlines():
        if not ln.startswith("ATOM  "):
            continue
        if ln[12:16].strip() != "CA":
            continue
        cid = ln[21].strip() or "_"
        try:
            rs = int(ln[22:26])
            b = float(ln[60:66])
        except ValueError:
            continue
        ic = ln[26].strip()
        k = (cid, rs, ic)
        if k not in ca_b:
            ca_b[k] = b
    return torch.tensor([ca_b.get(rk, 0.0) for rk in res_ids], dtype=torch.float32)


def _process_one_target(task: dict) -> Optional[dict]:
    try:
        pdb_path = Path(task["pdb_path"])
        ref_path = Path(task["ref_path"])
        models = _split_multimodel_pdb(pdb_path, max_models=task["max_models"])
        if len(models) < 2:
            return None

        cpx0 = parse_all_atom_structure(text=models[0][1], fmt="pdb")
        ref_cpx = parse_all_atom_structure(ref_path)
        chains0 = split_chains_from_complex(cpx0)
        if len(chains0) < 2:
            return None

        # Determine which chain(s) are antibody vs antigen (DeepRank-Ab uses A=Ab, B=Ag, often with B ordered first)
        role_map: Dict[str, int] = {}
        ab_chains = []
        ag_chains = []
        cids_set = {c[0] for c in chains0}
        if cids_set == {"A", "B"} and any(c[0] == "A" and _is_antibody_seq(c[2]) for c in chains0):
            role_map = {"A": 0, "B": 2}
            ab_chains = [(c[0], c[2]) for c in chains0 if c[0] == "A"]
            ag_chains = [(c[0], c[2]) for c in chains0 if c[0] == "B"]
        else:
            for cid, idxs, seq in chains0:
                if _is_antibody_seq(seq):
                    role_map[cid] = 0
                    ab_chains.append((cid, seq))
                else:
                    role_map[cid] = 2
                    ag_chains.append((cid, seq))
            if not ab_chains or not ag_chains:
                if "A" in cids_set and "B" in cids_set:
                    role_map = {c[0]: (0 if c[0] == "A" else 2) for c in chains0}
                    ab_chains = [(c[0], c[2]) for c in chains0 if c[0] == "A"]
                    ag_chains = [(c[0], c[2]) for c in chains0 if c[0] == "B"]
                else:
                    return None

        # Detect VH_VL merged chain vs VHH
        ab_seq_cat = "".join(s for _, s in ab_chains)
        ab_modality = "VH_VL" if len(ab_seq_cat) > 175 else "VHH"

        N = len(cpx0.res_ids)
        chain_type = torch.tensor([1 if role_map[c] == 2 else 0 for c in cpx0.chain_ids], dtype=torch.long)
        # Track Ab-local offset because antigen chain B often precedes antibody chain A
        split_pos = len(ab_seq_cat) // 2
        if ab_modality == "VH_VL" and len(ab_chains) == 1:
            c2_idx = ab_seq_cat.find("C", 118, min(len(ab_seq_cat), 160))
            if c2_idx >= 0:
                split_pos = max(95, min(140, c2_idx - 22))
        sub_list: List[int] = []
        ab_offset = 0
        for cid in cpx0.chain_ids:
            if role_map[cid] == 2:
                sub_list.append(2)
            elif ab_modality == "VH_VL" and len(ab_chains) == 1:
                sub_list.append(0 if ab_offset < split_pos else 1)
                ab_offset += 1
            else:
                sub_list.append(role_map[cid])
                ab_offset += 1
        subchain_type = torch.tensor(sub_list, dtype=torch.long)
        cdr_mask, cdr_code = infer_cdr_masks_and_codes(cpx0.aatype, cpx0.chain_ids, subchain_type)
        pb_mask = infer_peptide_bond_mask(cpx0.res_ids, cpx0.coords14[:, :4, :])

        ref_chains = split_chains_from_complex(ref_cpx)
        ref_roles = [
            (cid, role_map[cid] if cid in role_map else (0 if _is_antibody_seq(seq) else 2), seq)
            for cid, _, seq in ref_chains
        ]
        gt_c14, gt_m14, gt_rm = align_reference_with_chain_map(
            cpx0, role_map, ref_cpx, ref_roles, allow_symmetry=False
        )
        gt_m14_eff = gt_m14 & gt_rm.unsqueeze(-1)

        dec_c14 = []
        dec_m14 = []
        metrics = []
        confs = []
        for mname, mtxt in models:
            dcpx = parse_all_atom_structure(text=mtxt, fmt="pdb")
            if dcpx.res_ids == cpx0.res_ids:
                c14, m14 = dcpx.coords14, dcpx.atom14_mask
            else:
                c14, m14, rm = match_reference_all_atom(cpx0.res_ids, dcpx)
                if not bool(rm.all()):
                    continue
            met = compute_capri_metrics(c14, m14, gt_c14, gt_m14_eff, chain_type)
            pl = _extract_ca_bfactor_pdb(mtxt, cpx0.res_ids)
            confs.append({"plddt_f16": pl.to(torch.float16), "mean_plddt": float(pl.mean()), "model_name": mname})
            dec_c14.append(c14.to(torch.float16))
            dec_m14.append(m14)
            metrics.append(met)

        if len(dec_c14) < 2:
            return None

        out = {
            "complex_key": task["pdb_id"],
            "pdb_id": task["pdb_id"].upper(),
            "ab_modality": ab_modality,
            "ab_seq": ab_seq_cat,
            "ag_seqs": [s for _, s in ag_chains],
            "num_residues": N,
            "chain_ids": cpx0.chain_ids,
            "chain_seqs": [(cid, seq, role_map[cid]) for cid, _, seq in chains0],
            "aatype": cpx0.aatype.to(torch.uint8),
            "chain_type": chain_type.to(torch.uint8),
            "subchain_type": subchain_type.to(torch.uint8),
            "cdr_mask": cdr_mask,
            "cdr_code": cdr_code.to(torch.uint8),
            "peptide_bond_mask": pb_mask,
            "gt_coords14": gt_c14.to(torch.float16),
            "gt_atom14_mask": gt_m14,
            "gt_res_mask": gt_rm,
            "decoy_coords14": torch.stack(dec_c14, dim=0),
            "decoy_atom14_mask": torch.stack(dec_m14, dim=0),
            "conf": confs,
            "metrics": metrics,
            "dockq": torch.tensor([m["dockq"] for m in metrics], dtype=torch.float32),
            "dockq_f1": torch.tensor([m["dockq_f1"] for m in metrics], dtype=torch.float32),
            "irmsd": torch.tensor([m["irmsd"] for m in metrics], dtype=torch.float32),
            "lrmsd": torch.tensor([m["lrmsd"] for m in metrics], dtype=torch.float32),
            "fnat": torch.tensor([m["fnat"] for m in metrics], dtype=torch.float32),
            "n_bb_clash_30": torch.tensor([m["n_bb_clash_30"] for m in metrics], dtype=torch.float32),
        }
        return {k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
    except Exception as exc:
        print(f"[WARN deeprank target {task['pdb_id']}]: {exc}", file=sys.stderr, flush=True)
        return None


def _tag_strict_disjoint(recs: List[dict], train_pts: List[str]) -> List[dict]:
    from build_all_atom_splits import _is_near_dup

    tr_recs: List[dict] = []
    for tp in train_pts:
        p = Path(tp)
        if p.exists():
            tr_recs.extend(torch.load(p, weights_only=False))
    if not tr_recs:
        for r in recs:
            r["is_strict_disjoint"] = True
            r["train_overlap_reason"] = ""
        return recs

    tr_pdbs = {r["pdb_id"].upper().strip() for r in tr_recs}
    tr_seqs = [(r["pdb_id"].upper().strip(), r["ab_seq"], tuple(r["ag_seqs"])) for r in tr_recs]
    n_dis = 0
    for r in recs:
        hit = _is_near_dup(r["pdb_id"], r["ab_seq"], r["ag_seqs"], tr_pdbs, tr_seqs, 0.90, 0.90)
        r["is_strict_disjoint"] = bool(hit is None)
        r["train_overlap_reason"] = hit or ""
        if r["is_strict_disjoint"]:
            n_dis += 1
    print(f"[DeepRank-AF3] StrictDisjoint vs {len(tr_recs)} train complexes: {n_dis}/{len(recs)}", flush=True)
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--af3_dir", type=str, default="")
    ap.add_argument("--ref_dir", type=str, default="")
    ap.add_argument("--out_pt", type=str, default="")
    ap.add_argument("--tag_existing_pt", type=str, default="")
    ap.add_argument("--train_pts", type=str, default="", help="Comma-separated train *_allatom.pt paths to tag is_strict_disjoint")
    ap.add_argument("--max_models", type=int, default=25)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    tr_pts = [x.strip() for x in args.train_pts.split(",") if x.strip()]
    if args.tag_existing_pt:
        p = Path(args.tag_existing_pt)
        out = torch.load(p, weights_only=False)
        out = _tag_strict_disjoint(out, tr_pts)
        torch.save(out, p)
        return

    assert args.af3_dir and args.ref_dir and args.out_pt, "Specify --af3_dir, --ref_dir, --out_pt (or --tag_existing_pt)"
    torch.multiprocessing.set_sharing_strategy("file_system")
    af3_pdbs = sorted(Path(args.af3_dir).glob("*.pdb"))
    refs = {p.name.split("_")[0][:4].lower(): p for p in Path(args.ref_dir).rglob("*.pdb")}
    tasks = []
    for p in af3_pdbs:
        pid = p.name[:4].lower()
        if pid in refs:
            tasks.append({"pdb_id": pid.upper(), "pdb_path": str(p), "ref_path": str(refs[pid]), "max_models": args.max_models})

    out = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_one_target, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res is not None:
                out.append({k: (torch.from_numpy(v.copy()) if isinstance(v, np.ndarray) else v) for k, v in res.items()})
            if idx % 15 == 0 or idx == len(tasks):
                print(f"[DeepRank-AF3] {idx}/{len(tasks)} (kept {len(out)})", flush=True)

    out.sort(key=lambda x: x["pdb_id"])
    if tr_pts:
        out = _tag_strict_disjoint(out, tr_pts)
    Path(args.out_pt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out_pt)
    dq = torch.stack([r["dockq"] for r in out])
    print(f"Saved {len(out)} DeepRank-Ab AF3 targets (K={dq.shape[1]}) | mean={float(dq.mean()):.4f}, oracle={float(dq.max(dim=1).values.mean()):.4f}", flush=True)


if __name__ == "__main__":
    main()
