#!/usr/bin/env python3
"""Offline frozen ProteinMPNN (v_48_020) 3D structural prior extractor (train/val/test)."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))

from dhn_jit.data.pdb_io import IDX_TO_AA3, parse_backbone_pdb  # noqa: E402
from dhn_jit.training.recovery import atomic_json, atomic_torch_save  # noqa: E402


def build_chain_and_res_idx(chain_ids: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map residue chain_ids to 1-based chain_encoding_all and +100 chain-break residue_idx."""
    seen: Dict[str, int] = {}
    c_enc = []
    r_idx = []
    for pos, cid in enumerate(chain_ids):
        if cid not in seen:
            seen[cid] = len(seen) + 1
        c_num = seen[cid]
        c_enc.append(c_num)
        r_idx.append(100 * (c_num - 1) + pos)
    return torch.tensor(c_enc, dtype=torch.long), torch.tensor(r_idx, dtype=torch.long)


@torch.inference_mode()
def encode_mpnn_batch(
    model: Any,
    pmu: Any,
    items: List[Dict[str, Any]],
    device: torch.device,
) -> List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run frozen ProteinMPNN encoder + bi-directional (fwd/rev) decoder on a batch of frames."""
    B = len(items)
    lengths = [int(it["num_residues"]) for it in items]
    L_max = max(lengths)

    X = torch.zeros((B, L_max, 4, 3), dtype=torch.float32)
    S = torch.full((B, L_max), 20, dtype=torch.long)
    mask = torch.zeros((B, L_max), dtype=torch.float32)
    chain_M = torch.zeros((B, L_max), dtype=torch.float32)
    chain_enc = torch.zeros((B, L_max), dtype=torch.long)
    res_idx = torch.full((B, L_max), -100, dtype=torch.long)
    order_fwd = torch.zeros((B, L_max), dtype=torch.long)
    order_rev = torch.zeros((B, L_max), dtype=torch.long)

    for b, it in enumerate(items):
        n = lengths[b]
        X[b, :n] = it["coords"]
        # dhn_jit aatype: 0..19 -> 20 AAs, 20=UNK, 21=PAD; ProteinMPNN vocab=0..20 ('...X')
        S[b, :n] = it["aatype"].long().clamp(0, 20)
        mask[b, :n] = 1.0
        chain_M[b, :n] = 1.0
        chain_enc[b, :n] = it["chain_enc"]
        res_idx[b, :n] = it["res_idx"]
        order_fwd[b, :n] = torch.arange(n, dtype=torch.long)
        order_rev[b, :n] = torch.arange(n - 1, -1, -1, dtype=torch.long)
        if n < L_max:
            tail = torch.arange(n, L_max, dtype=torch.long)
            order_fwd[b, n:] = tail
            order_rev[b, n:] = tail

    X = X.to(device)
    S = S.to(device)
    mask = mask.to(device)
    chain_M = chain_M.to(device)
    chain_enc = chain_enc.to(device)
    res_idx = res_idx.to(device)
    order_fwd = order_fwd.to(device)
    order_rev = order_rev.to(device)

    # 1. Encoder pass (exact match to ProteinMPNN.forward)
    E, E_idx = model.features(X, mask, res_idx, chain_enc)
    h_V_enc = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=device, dtype=E.dtype)
    h_E = model.W_e(E)
    mask_attend_enc = pmu.gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
    mask_attend_enc = mask.unsqueeze(-1) * mask_attend_enc
    for layer in model.encoder_layers:
        h_V_enc, h_E = layer(h_V_enc, h_E, E_idx, mask, mask_attend_enc)

    h_V_ln = F.layer_norm(h_V_enc, (h_V_enc.shape[-1],))

    # Shared decoder tensors
    h_S = model.W_s(S)
    h_ES = pmu.cat_neighbors_nodes(h_S, h_E, E_idx)
    h_EX_encoder = pmu.cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
    h_EXV_encoder = pmu.cat_neighbors_nodes(h_V_enc, h_EX_encoder, E_idx)
    mask_1D = mask.view([B, L_max, 1, 1])
    tri_mask = 1.0 - torch.triu(torch.ones((L_max, L_max), device=device, dtype=torch.float32))

    def _run_decoder(dec_order: torch.Tensor) -> torch.Tensor:
        perm = F.one_hot(dec_order, num_classes=L_max).float()
        order_mask_bw = torch.einsum("ij,biq,bjp->bqp", tri_mask, perm, perm)
        m_att = torch.gather(order_mask_bw, 2, E_idx).unsqueeze(-1)
        mask_bw = mask_1D * m_att
        mask_fw = mask_1D * (1.0 - m_att)
        h_EXV_fw = mask_fw * h_EXV_encoder
        h_dec = h_V_enc
        for layer in model.decoder_layers:
            h_ESV = pmu.cat_neighbors_nodes(h_dec, h_ES, E_idx)
            h_ESV = mask_bw * h_ESV + h_EXV_fw
            h_dec = layer(h_dec, h_ESV, mask)
        logits = model.W_out(h_dec)
        return F.log_softmax(logits, dim=-1)

    lp_fwd = _run_decoder(order_fwd)
    lp_rev = _run_decoder(order_rev)

    S_idx = S.clamp(0, 19).unsqueeze(-1)
    log_p_native = 0.5 * (
        lp_fwd.gather(-1, S_idx).squeeze(-1) + lp_rev.gather(-1, S_idx).squeeze(-1)
    )
    valid_aa = (S < 20) & (mask > 0.5)
    log_p_native = torch.where(valid_aa, log_p_native, torch.zeros_like(log_p_native))

    ent_fwd = -(lp_fwd.exp() * lp_fwd).sum(dim=-1)
    ent_rev = -(lp_rev.exp() * lp_rev).sum(dim=-1)
    entropy = 0.5 * (ent_fwd + ent_rev)

    h_V_cpu = h_V_ln.cpu()
    lp_cpu = log_p_native.cpu()
    ent_cpu = entropy.cpu()
    s_cpu = S.cpu()

    results = []
    for b, it in enumerate(items):
        n = lengths[b]
        results.append((
            it["item_id"],
            h_V_cpu[b, :n].clone(),
            lp_cpu[b, :n].clone(),
            ent_cpu[b, :n].clone(),
            s_cpu[b, :n].clone(),
        ))
    return results


def _parse_test_decoy_only(row: Dict[str, Any]) -> Dict[str, Any]:
    allowed = list(row["heavy_chains"]) + list(row["light_chains"]) + list(row["antigen_chains"])
    comp = parse_backbone_pdb(Path(row["decoy_pdb"]), allowed_chains=allowed)
    c_enc, r_idx = build_chain_and_res_idx(comp.chain_ids)
    return {
        "item_id": row["id"],
        "num_residues": int(len(comp.resnames)),
        "coords": comp.coords,
        "aatype": comp.aatype,
        "chain_enc": c_enc,
        "res_idx": r_idx,
    }


@torch.inference_mode()
def main() -> None:
    """CLI entry point for extracting frozen ProteinMPNN likelihood and encoder feature caches."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--mpnn-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--reuse-train-val", action="store_true")
    args = ap.parse_args()

    prep_dir = Path(args.prep_dir)
    mpnn_dir = Path(args.mpnn_dir) if args.mpnn_dir else (prep_dir / "proteinmpnn_v48_020")
    out_dir = Path(args.out_dir) if args.out_dir else (prep_dir / "mpnn_v48_020_cache")
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(mpnn_dir))
    import protein_mpnn_utils as pmu  # noqa: E402

    ckpt_path = mpnn_dir / "v_48_020.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    h = hashlib.sha256()
    with ckpt_path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    weight_sha = h.hexdigest()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = pmu.ProteinMPNN(
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        vocab=21,
        k_neighbors=int(ckpt["num_edges"]),
        augment_eps=0.0,
        dropout=0.0,
    ).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    # Sanity check 10-residue alphabet alignment on first val record
    val_payload = torch.load(prep_dir / "cache_val.pt", map_location="cpu", weights_only=False)
    r0 = val_payload["records"][0]
    mpnn_alpha = "ACDEFGHIKLMNPQRSTVWYX"
    sample10 = [(IDX_TO_AA3[int(r0["aatype"][i])], mpnn_alpha[min(20, int(r0["aatype"][i]))]) for i in range(10)]
    print("[MPNN SANITY] First 10 residues of val[0]:", sample10, flush=True)

    def _items_from_cache(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for r in payload["records"]:
            c_enc, r_idx = build_chain_and_res_idx(r["chain_ids"])
            n = int(r["num_residues"])
            for fi, fnum in enumerate(r["frames"]):
                items.append({
                    "item_id": f"{r['complex_key']}_f{fnum:03d}",
                    "num_residues": n,
                    "coords": r["decoys"][fi],
                    "aatype": r["aatype"],
                    "chain_enc": c_enc,
                    "res_idx": r_idx,
                })
        return items

    t0 = time.perf_counter()

    def _run_split(name: str, items: List[Dict[str, Any]]) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        items_sorted = sorted(items, key=lambda x: (x["num_residues"], x["item_id"]))
        raw_out: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for s in range(0, len(items_sorted), args.batch_size):
            batch = items_sorted[s : s + args.batch_size]
            for iid, hv, lp, ent, s_vec in encode_mpnn_batch(model, pmu, batch, device):
                assert torch.isfinite(hv).all() and torch.isfinite(lp).all() and torch.isfinite(ent).all()
                raw_out[iid] = (hv, lp, ent, s_vec)
            done = min(s + args.batch_size, len(items_sorted))
            if done % 2400 == 0 or done == len(items_sorted):
                print(f"[MPNN {name}] {done}/{len(items_sorted)} frames ({time.perf_counter()-t0:.1f}s)", flush=True)
        return raw_out

    split_meta = {}
    if args.reuse_train_val and (out_dir / "mpnn_train.pt").exists() and (out_dir / "mpnn_val.pt").exists():
        tr_p = torch.load(out_dir / "mpnn_train.pt", map_location="cpu", weights_only=False)
        va_p = torch.load(out_dir / "mpnn_val.pt", map_location="cpu", weights_only=False)
        assert len(tr_p["records"]) == 16660 and len(va_p["records"]) == 680
        stats = dict(va_p["stats"])
        split_meta["train"] = {"n_frames": len(tr_p["records"]), "size_mb": round((out_dir / "mpnn_train.pt").stat().st_size / 1024**2, 1)}
        split_meta["val"] = {"n_frames": len(va_p["records"]), "size_mb": round((out_dir / "mpnn_val.pt").stat().st_size / 1024**2, 1)}
        print("[MPNN REUSE] Verified existing mpnn_train.pt (16660) and mpnn_val.pt (680), stats=", json.dumps(stats), flush=True)
        del tr_p, va_p
    else:
        # 1. Train split -> compute frozen z-score stats ONLY on train valid residues (S < 20)
        train_payload = torch.load(prep_dir / "cache_train.pt", map_location="cpu", weights_only=False)
        train_items = _items_from_cache(train_payload)
        assert len(train_items) == 16660, f"Expected 16660 train frames, got {len(train_items)}"
        train_raw = _run_split("train", train_items)

        lp_vals, ent_vals = [], []
        for _, lp, ent, s_vec in train_raw.values():
            m = s_vec < 20
            lp_vals.append(lp[m])
            ent_vals.append(ent[m])
        all_lp = torch.cat(lp_vals)
        all_ent = torch.cat(ent_vals)
        stats = {
            "log_p_mean": float(all_lp.mean().item()),
            "log_p_std": float(all_lp.std(unbiased=False).clamp_min(1e-6).item()),
            "ent_mean": float(all_ent.mean().item()),
            "ent_std": float(all_ent.std(unbiased=False).clamp_min(1e-6).item()),
        }
        print("[MPNN TRAIN STATS]", json.dumps(stats), flush=True)

    def _finalize_and_save(name: str, raw: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]) -> Dict[str, Any]:
        records: Dict[str, torch.Tensor] = {}
        for iid, (hv, lp, ent, _) in raw.items():
            lp_z = ((lp - stats["log_p_mean"]) / stats["log_p_std"]).unsqueeze(-1)
            ent_z = ((ent - stats["ent_mean"]) / stats["ent_std"]).unsqueeze(-1)
            feat = torch.cat([hv, lp_z, ent_z], dim=-1).to(torch.float16).contiguous()
            assert feat.shape[-1] == 130 and torch.isfinite(feat).all()
            records[iid] = feat
        out_path = out_dir / f"mpnn_{name}.pt"
        atomic_torch_save(out_path, {"model": "ProteinMPNN_v_48_020", "hidden_dim": 130, "stats": stats, "records": records})
        return {"n_frames": len(records), "size_mb": round(out_path.stat().st_size / 1024**2, 1)}

    if "train" not in split_meta:
        split_meta["train"] = _finalize_and_save("train", train_raw)
        del train_raw, train_items, train_payload, lp_vals, ent_vals, all_lp, all_ent
        val_items = _items_from_cache(val_payload)
        assert len(val_items) == 680, f"Expected 680 val frames, got {len(val_items)}"
        val_raw = _run_split("val", val_items)
        split_meta["val"] = _finalize_and_save("val", val_raw)
        del val_raw, val_items
    del val_payload

    # 3. Test split (decoy PDBs ONLY — zero GT contact! Use spawn context to avoid CUDA fork deadlock)
    test_rows = json.loads((prep_dir / "manifest_test_LOCKED.json").read_text())
    assert len(test_rows) == 5190, f"Expected 5190 test rows, got {len(test_rows)}"
    test_items = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for idx_t, it_t in enumerate(ex.map(_parse_test_decoy_only, test_rows), start=1):
            test_items.append(it_t)
            if idx_t % 1500 == 0 or idx_t == len(test_rows):
                print(f"[MPNN parse test] {idx_t}/{len(test_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    assert len({it["item_id"] for it in test_items}) == 5190
    test_raw = _run_split("test", test_items)
    split_meta["test"] = _finalize_and_save("test", test_raw)

    meta = {
        "ckpt_path": str(ckpt_path),
        "weight_sha256": weight_sha,
        "num_edges": int(ckpt["num_edges"]),
        "noise_level": float(ckpt["noise_level"]),
        "hidden_dim": 130,
        "train_stats": stats,
        "splits": split_meta,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    atomic_json(out_dir / "mpnn_cache_meta.json", meta)
    print("MPNN_CACHE_DONE:", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
