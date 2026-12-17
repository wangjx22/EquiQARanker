#!/usr/bin/env python3
"""Offline batch evaluator for official DeepRank-Ab (v1.3.1 pretrained EGNN) on *_allatom.pt splits."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.data.all_atom_io import IDX_TO_AA3, RESTYPE_ATOM14_NAMES
from run_external_baselines import summarize_method


def _format_pdb_atom(serial: int, aname: str, res3: str, cid: str, resseq: int, xyz: Sequence[float]) -> str:
    a4 = f"{aname:<4s}" if len(aname) >= 4 else f" {aname:<3s}"
    elem = aname[0] if aname[0] in ("N", "C", "O", "S") else "C"
    return (
        f"ATOM  {serial % 100000:5d} {a4:4s} {res3:3s} {cid:1s}{resseq:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 50.00          {elem:>2s}  \n"
    )


def _write_merged_pdb(
    out_pdb: Path,
    c14: np.ndarray,
    m14: np.ndarray,
    aatype: np.ndarray,
    chain_type: np.ndarray,
) -> Tuple[str, str]:
    """Write merged PDB (`A`=Ab, `B`=Ag) matching DeepRank-Ab conventions."""
    aa_1_map = {
        0: "A", 1: "C", 2: "D", 3: "E", 4: "F", 5: "G", 6: "H", 7: "I", 8: "K", 9: "L",
        10: "M", 11: "N", 12: "P", 13: "Q", 14: "R", 15: "S", 16: "T", 17: "V", 18: "W", 19: "Y",
        20: "A", 21: "A",
    }
    ab_idxs = np.where(chain_type == 0)[0]
    ag_idxs = np.where(chain_type == 1)[0]

    lines: List[str] = []
    serial = 1
    ab_chars: List[str] = []
    ag_chars: List[str] = []

    for rseq, ri in enumerate(ab_idxs, 1):
        aa = int(aatype[ri])
        aa_use = aa if 0 <= aa < 20 else 0
        res3 = IDX_TO_AA3[aa_use]
        ab_chars.append(aa_1_map[aa_use])
        names = RESTYPE_ATOM14_NAMES[aa_use]
        for ai, aname in enumerate(names):
            if m14[ri, ai]:
                lines.append(_format_pdb_atom(serial, aname, res3, "A", rseq, c14[ri, ai]))
                serial += 1
    lines.append("TER\n")

    for rseq, ri in enumerate(ag_idxs, 1):
        aa = int(aatype[ri])
        aa_use = aa if 0 <= aa < 20 else 0
        res3 = IDX_TO_AA3[aa_use]
        ag_chars.append(aa_1_map[aa_use])
        names = RESTYPE_ATOM14_NAMES[aa_use]
        for ai, aname in enumerate(names):
            if m14[ri, ai]:
                lines.append(_format_pdb_atom(serial, aname, res3, "B", rseq, c14[ri, ai]))
                serial += 1
    lines.append("TER\nEND\n")

    out_pdb.write_text("".join(lines))
    return "".join(ab_chars), "".join(ag_chars)


def _gather_ab_ag_esm(
    rec: dict,
    esm_cache: Dict[str, torch.Tensor],
    ab_len: int,
    ag_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Assemble `[N_ab, 1280]` and `[N_ag, 1280]` float32 ESM-2 layer-33 matrices."""
    ab_parts: List[torch.Tensor] = []
    ag_parts: List[torch.Tensor] = []
    for _, seq, role in rec["chain_seqs"]:
        t = esm_cache.get(seq)
        t32 = t.float() if t is not None else torch.zeros((len(seq), 1280), dtype=torch.float32)
        if int(role) in (0, 1):
            ab_parts.append(t32)
        else:
            ag_parts.append(t32)
    ab_emb = torch.cat(ab_parts, dim=0) if ab_parts else torch.zeros((ab_len, 1280), dtype=torch.float32)
    ag_emb = torch.cat(ag_parts, dim=0) if ag_parts else torch.zeros((ag_len, 1280), dtype=torch.float32)
    return ab_emb, ag_emb


def _score_one_complex(
    rec: dict,
    esm_cache: Dict[str, torch.Tensor],
    work_root: Path,
    model_path: Path,
    n_cores: int,
    dev_name: str,
) -> np.ndarray:
    import h5py
    from deeprank_ab.DataSet import HDF5DataSet, PreCluster
    from deeprank_ab.EGNN import egnn
    from deeprank_ab.GraphGenMP import GraphHDF5
    from deeprank_ab.NeuralNet_focal_EMA import NeuralNet
    from deeprank_ab.tools.annotate import annotate_folder_one_by_one_mp

    safe_key = "".join(c if c.isalnum() or c in "._-" else "_" for c in rec["complex_key"])
    cpx_dir = work_root / safe_key
    if cpx_dir.exists():
        shutil.rmtree(cpx_dir, ignore_errors=True)
    proc_dir = cpx_dir / "processed"
    fasta_dir = cpx_dir / "fastas"
    anno_dir = cpx_dir / "annotations"
    embed_dir = proc_dir / "embeddings"
    tmp_g = cpx_dir / "tmp_graph"
    for d in (proc_dir, fasta_dir, anno_dir, embed_dir, tmp_g):
        d.mkdir(parents=True, exist_ok=True)

    c14_all = rec["decoy_coords14"].float().numpy()
    m14_all = rec["decoy_atom14_mask"].bool().numpy()
    aa_np = rec["aatype"].long().numpy()
    ct_np = rec["chain_type"].long().numpy()
    sub_np = rec["subchain_type"].long().numpy()
    K = c14_all.shape[0]

    # Build H and L FASTA strings per residue in chain_type==0
    aa_1_map = "ACDEFGHIKLMNPQRSTVWYXX"
    ab_idxs = np.where(ct_np == 0)[0]
    ag_idxs = np.where(ct_np == 1)[0]
    seq_H = "".join(aa_1_map[min(21, max(0, int(aa_np[i])))] for i in ab_idxs if int(sub_np[i]) == 0)
    seq_L = "".join(aa_1_map[min(21, max(0, int(aa_np[i])))] for i in ab_idxs if int(sub_np[i]) == 1)
    if not seq_H and not seq_L:
        seq_H = "".join(aa_1_map[min(21, max(0, int(aa_np[i])))] for i in ab_idxs)

    ab_emb, ag_emb = _gather_ab_ag_esm(rec, esm_cache, len(ab_idxs), len(ag_idxs))
    canon_a = embed_dir / "_canon.A.pt"
    canon_b = embed_dir / "_canon.B.pt"
    torch.save({"representations": {33: ab_emb.mean(dim=-1, keepdim=True)}}, canon_a)
    torch.save({"representations": {33: ag_emb.mean(dim=-1, keepdim=True)}}, canon_b)

    stems: List[str] = []
    for k in range(K):
        stem = f"decoy_{k:03d}"
        stems.append(stem)
        _write_merged_pdb(proc_dir / f"{stem}.pdb", c14_all[k], m14_all[k], aa_np, ct_np)
        fasta_annot = fasta_dir / f"{stem}_HL.fasta"
        with open(fasta_annot, "w") as f:
            if seq_H:
                f.write(f">{stem}.H\n{seq_H}\n")
            if seq_L:
                f.write(f">{stem}.L\n{seq_L}\n")
        (embed_dir / f"{stem}.A.pt").symlink_to(canon_a.resolve())
        (embed_dir / f"{stem}.B.pt").symlink_to(canon_b.resolve())

    n_use = min(n_cores, max(1, K))
    if n_use <= 1:
        from deeprank_ab.tools.annotate import _annotate_single_wrapper

        all_annotations = {}
        for pdb_file in sorted(proc_dir.glob("*.pdb")):
            res = _annotate_single_wrapper((fasta_dir / f"{pdb_file.stem}_HL.fasta", pdb_file, "B"))
            if res:
                all_annotations.update(res)
        anno_dir.mkdir(parents=True, exist_ok=True)
        (anno_dir / "annotations_cdrs.json").write_text(json.dumps(all_annotations, indent=2))
    else:
        annotate_folder_one_by_one_mp(
            proc_dir,
            fasta_dir,
            output_dir=str(anno_dir),
            n_cores=n_use,
            antigen_chainid="B",
        )
    reg_json = anno_dir / "annotations_cdrs.json"
    reg_data = json.loads(reg_json.read_text())
    reg_json.write_text(json.dumps({k.replace(".pdb", ""): v for k, v in reg_data.items()}, indent=2))

    graph_h5 = cpx_dir / f"{safe_key}_graph.hdf5"
    GraphHDF5(
        pdb_path=str(proc_dir),
        graph_type="atom",
        outfile=str(graph_h5),
        nproc=n_use,
        tmpdir=str(tmp_g),
        use_regions=True,
        region_json=str(reg_json),
        add_orientation=True,
        contact_features=True,
        antigen_chainid="B",
        use_voro=True,
        embedding_path=str(embed_dir),
    )

    scores = np.full((K,), -1.0, dtype=np.float32)
    with h5py.File(graph_h5, "r") as f:
        present = list(f.keys())

    if present:
        dataset = HDF5DataSet(name="Eval", root=str(cpx_dir), database=str(graph_h5))
        PreCluster(dataset, method="mcl")
        pred_h5 = cpx_dir / f"{safe_key}_pred.hdf5"
        net = NeuralNet(
            database=str(graph_h5),
            Net=egnn,
            node_feature=["atom_type", "polarity", "bsa", "region", "embedding"],
            edge_feature=["voro_area", "covalent", "vdw", "orientation"],
            target=None,
            task="reg",
            batch_size=64,
            num_workers=0 if n_use <= 1 else 1,
            device_name=dev_name,
            shuffle=False,
            pretrained_model=str(model_path),
            cluster_nodes="mcl",
        )
        net.predict(database_test=str(graph_h5), hdf5=str(pred_h5))

        with h5py.File(pred_h5, "r") as pf:
            grp = pf["epoch_0000"]["pred"]
            mols = [m.decode("utf-8") if isinstance(m, bytes) else str(m) for m in grp["mol"][()]]
            outs = np.asarray(grp["outputs"][()], dtype=np.float32).reshape(-1)
            pred_map = {m.replace(".pdb", ""): float(v) for m, v in zip(mols, outs)}
        for k, stem in enumerate(stems):
            if stem in pred_map:
                scores[k] = pred_map[stem]

    shutil.rmtree(cpx_dir, ignore_errors=True)
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_pt", type=str, required=True)
    ap.add_argument("--esm_cache", type=str, required=True)
    ap.add_argument("--deeprank_repo", type=str, required=True)
    ap.add_argument("--work_dir", type=str, required=True)
    ap.add_argument("--out_json", type=str, required=True)
    ap.add_argument("--out_scores_pt", type=str, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only_disjoint_430", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--merge_only", action="store_true")
    args = ap.parse_args()

    repo_src = Path(args.deeprank_repo) / "src"
    if str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))
    model_path = repo_src / "deeprank_ab/data/af/top_mse_ep37_mse2.3192e-02_treg_ydockq_b128_e100_lr2e-03.pth.tar"
    assert model_path.exists(), f"Missing DeepRank-Ab weights: {model_path}"

    recs = torch.load(args.split_pt, weights_only=False)
    if args.only_disjoint_430:
        recs = [r for r in recs if not r.get("in_val68", False)]
    if args.limit > 0:
        recs = recs[:args.limit]

    if args.merge_only:
        score_map: Dict[str, np.ndarray] = {}
        for sid in range(args.num_shards):
            sp = Path(args.out_scores_pt).with_suffix(f".shard{sid}.pt")
            assert sp.exists(), f"Missing DeepRank-Ab shard output: {sp}"
            score_map.update(torch.load(sp, weights_only=False))
        missing = [r["complex_key"] for r in recs if r["complex_key"] not in score_map]
        assert not missing, f"Missing {len(missing)} complexes after shard merge: {missing[:5]}"
        scores_list = [score_map[r["complex_key"]] for r in recs]
        n_fallback = sum(1 for sc in scores_list if np.allclose(sc, -1.0))
        print(f"[DeepRank-Ab] Merged {len(recs)} complexes across {args.num_shards} shards (n_fallback={n_fallback})", flush=True)
        assert n_fallback <= max(1, int(0.05 * len(recs))), f"Too many DeepRank-Ab fallbacks: {n_fallback}/{len(recs)}"
        summary = {"split": args.split_pt, "n_complexes": len(recs), "n_fallback": n_fallback, "DeepRank_Ab_EGNN": summarize_method(recs, scores_list)}
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2)
        Path(args.out_scores_pt).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"DeepRank_Ab_EGNN": {r["complex_key"]: sc for r, sc in zip(recs, scores_list)}}, args.out_scores_pt)
        print(json.dumps(summary["DeepRank_Ab_EGNN"].get("All", {}), indent=2), flush=True)
        return

    esm_cache: Dict[str, torch.Tensor] = torch.load(args.esm_cache, weights_only=False)
    if args.num_shards > 1:
        run_recs = recs[args.shard_id::args.num_shards]
        work_root = Path(args.work_dir).resolve() / f"shard_{args.shard_id}"
        ckpt_pt = Path(args.out_scores_pt).with_suffix(f".shard{args.shard_id}.ckpt.pt")
        shard_out_pt = Path(args.out_scores_pt).with_suffix(f".shard{args.shard_id}.pt")
    else:
        run_recs = recs
        work_root = Path(args.work_dir).resolve()
        ckpt_pt = Path(args.out_scores_pt).with_suffix(".ckpt.pt")
        shard_out_pt = None
    work_root.mkdir(parents=True, exist_ok=True)
    dev_name = "cuda:0" if torch.cuda.is_available() else "cpu"

    score_map = torch.load(ckpt_pt, weights_only=False) if ckpt_pt.exists() else {}

    t0 = time.time()
    for idx, r in enumerate(run_recs, 1):
        ck = r["complex_key"]
        if ck not in score_map or len(score_map[ck]) != int(r["dockq"].shape[0]):
            try:
                score_map[ck] = _score_one_complex(r, esm_cache, work_root, model_path, args.workers, dev_name)
            except Exception as exc:
                print(f"[WARN DeepRank-Ab failed on {ck}]: {exc}", file=sys.stderr, flush=True)
                score_map[ck] = np.full((int(r["dockq"].shape[0]),), -1.0, dtype=np.float32)
        if idx % 5 == 0 or idx == len(run_recs):
            Path(args.out_scores_pt).parent.mkdir(parents=True, exist_ok=True)
            torch.save(score_map, ckpt_pt)
            el = time.time() - t0
            print(f"[DeepRank-Ab s{args.shard_id}/{args.num_shards}] {idx}/{len(run_recs)} done ({el:.1f}s)", flush=True)

    if shard_out_pt is not None:
        torch.save({r["complex_key"]: score_map[r["complex_key"]] for r in run_recs}, shard_out_pt)
        if ckpt_pt.exists():
            ckpt_pt.unlink()
        print(f"Saved DeepRank-Ab shard {args.shard_id}/{args.num_shards} -> {shard_out_pt}", flush=True)
        return

    scores_list = [score_map[r["complex_key"]] for r in recs]
    n_fallback = sum(1 for sc in scores_list if np.allclose(sc, -1.0))
    assert n_fallback <= max(1, int(0.05 * len(recs))), f"Too many DeepRank-Ab fallbacks: {n_fallback}/{len(recs)}"
    summary = {"split": args.split_pt, "n_complexes": len(recs), "n_fallback": n_fallback, "DeepRank_Ab_EGNN": summarize_method(recs, scores_list)}

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    torch.save({"DeepRank_Ab_EGNN": {r["complex_key"]: sc for r, sc in zip(recs, scores_list)}}, args.out_scores_pt)
    if ckpt_pt.exists():
        ckpt_pt.unlink()
    print(json.dumps(summary["DeepRank_Ab_EGNN"].get("All", {}), indent=2), flush=True)


if __name__ == "__main__":
    main()
