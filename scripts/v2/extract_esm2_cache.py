#!/usr/bin/env python3
"""Offline frozen ESM2-650M per-residue sequence feature extractor (layer -1, 1280D float16).

Supports:
  1. Direct reuse of pre-extracted chain embeddings from `esm2_{train,val,test}_layer_m1.pt`.
  2. Zero-dependency pure-PyTorch inference from HuggingFace `model.safetensors` (for nodes without `transformers`).
  3. Strict parity assertion (`cosine > 0.9999`) against reference `esm2_val_layer_m1.pt`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_SAFETENSORS_DTYPES = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
}


def load_safetensors_state_dict(path: Path) -> Dict[str, torch.Tensor]:
    """Load a `.safetensors` file using stdlib `struct` + `json` + `torch.frombuffer`."""
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        out: Dict[str, torch.Tensor] = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            dt = _SAFETENSORS_DTYPES[meta["dtype"]]
            s0, s1 = meta["data_offsets"]
            f.seek(base + s0)
            buf = bytearray(f.read(s1 - s0))
            t = torch.frombuffer(buf, dtype=dt).reshape(tuple(meta["shape"])).clone()
            out[k] = t
    return out


class PurePyTorchEsm2Encoder(nn.Module):
    """Exact pure-PyTorch implementation of `facebook/esm2_t33_650M_UR50D` encoder (last hidden state)."""

    def __init__(self, model_dir: Path, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        cfg = json.loads((model_dir / "config.json").read_text())
        self.num_layers = int(cfg["num_hidden_layers"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.hidden_size = int(cfg["hidden_size"])
        self.head_dim = self.hidden_size // self.num_heads
        self.eps = float(cfg.get("layer_norm_eps", 1e-5))
        self.mask_token_id = int(cfg.get("mask_token_id", 32))
        self.pad_token_id = int(cfg.get("pad_token_id", 1))
        self.token_dropout = bool(cfg.get("token_dropout", True))

        vocab_lines = [ln.strip() for ln in (model_dir / "vocab.txt").read_text().splitlines() if ln.strip()]
        self.tok_to_id = {tok: idx for idx, tok in enumerate(vocab_lines)}
        self.cls_id = self.tok_to_id.get("<cls>", 0)
        self.eos_id = self.tok_to_id.get("<eos>", 2)
        self.unk_id = self.tok_to_id.get("<unk>", 3)

        sd = load_safetensors_state_dict(model_dir / "model.safetensors")
        self.weights: Dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith("esm.embeddings.") or k.startswith("esm.encoder."):
                self.weights[k] = v.to(dtype if v.is_floating_point() else v.dtype)
        self.compute_dtype = dtype

    def to(self, device: torch.device):
        for k in list(self.weights.keys()):
            self.weights[k] = self.weights[k].to(device)
        return self

    def tokenize(self, seq: str) -> torch.Tensor:
        ids = [self.cls_id] + [self.tok_to_id.get(ch, self.unk_id) for ch in seq] + [self.eos_id]
        return torch.tensor(ids, dtype=torch.long)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    def _encode_chunk(self, seq: str, device: torch.device) -> torch.Tensor:
        ids = self.tokenize(seq).unsqueeze(0).to(device)  # [1, L+2]
        S = ids.shape[1]
        W = self.weights

        x = F.embedding(ids, W["esm.embeddings.word_embeddings.weight"], padding_idx=self.pad_token_id)
        if self.token_dropout:
            x = x * (1.0 - 0.15 * 0.8)  # mask_ratio_observed == 0 on unmasked inference

        pos = torch.arange(S, device=device, dtype=torch.float32)

        for li in range(self.num_layers):
            p = f"esm.encoder.layer.{li}"
            x_ln = F.layer_norm(
                x, (self.hidden_size,),
                weight=W[f"{p}.attention.LayerNorm.weight"],
                bias=W[f"{p}.attention.LayerNorm.bias"],
                eps=self.eps,
            )
            q = F.linear(x_ln, W[f"{p}.attention.self.query.weight"], W[f"{p}.attention.self.query.bias"])
            k = F.linear(x_ln, W[f"{p}.attention.self.key.weight"], W[f"{p}.attention.self.key.bias"])
            v = F.linear(x_ln, W[f"{p}.attention.self.value.weight"], W[f"{p}.attention.self.value.bias"])

            q = q.view(1, S, self.num_heads, self.head_dim).transpose(1, 2)  # [1, H, S, Dh]
            k = k.view(1, S, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(1, S, self.num_heads, self.head_dim).transpose(1, 2)

            inv_freq = W[f"{p}.attention.self.rotary_embeddings.inv_freq"].float()
            freqs = torch.outer(pos, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)[None, None, :, :]
            cos = emb.cos().to(q.dtype)
            sin = emb.sin().to(q.dtype)
            q = (q * cos) + (self._rotate_half(q) * sin)
            k = (k * cos) + (self._rotate_half(k) * sin)

            attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, S, self.hidden_size)
            x = x + F.linear(attn_out, W[f"{p}.attention.output.dense.weight"], W[f"{p}.attention.output.dense.bias"])

            x_ln2 = F.layer_norm(
                x, (self.hidden_size,),
                weight=W[f"{p}.LayerNorm.weight"],
                bias=W[f"{p}.LayerNorm.bias"],
                eps=self.eps,
            )
            ff = F.gelu(F.linear(x_ln2, W[f"{p}.intermediate.dense.weight"], W[f"{p}.intermediate.dense.bias"]))
            ff = F.linear(ff, W[f"{p}.output.dense.weight"], W[f"{p}.output.dense.bias"])
            x = x + ff

        x = F.layer_norm(
            x, (self.hidden_size,),
            weight=W["esm.encoder.emb_layer_norm_after.weight"],
            bias=W["esm.encoder.emb_layer_norm_after.bias"],
            eps=self.eps,
        )
        return x[0, 1:-1].to(torch.float16).cpu()  # [L, 1280]

    @torch.inference_mode()
    def encode_sequence(self, seq: str, device: torch.device) -> torch.Tensor:
        L = len(seq)
        if L == 0:
            return torch.empty((0, self.hidden_size), dtype=torch.float16)
        max_aa = 1020
        if L <= max_aa:
            return self._encode_chunk(seq, device)
        sum_h = torch.zeros((L, self.hidden_size), dtype=torch.float32)
        cnt = torch.zeros((L, 1), dtype=torch.float32)
        stride = 768
        for start in range(0, L, stride):
            end = min(L, start + max_aa)
            hm = self._encode_chunk(seq[start:end], device)
            sum_h[start:end] += hm.float()
            cnt[start:end] += 1.0
            if end == L:
                break
        return (sum_h / cnt).to(torch.float16)


def _harvest_reuse_cache(reuse_dir: Optional[Path], splits_dir: Path, cache: Dict[str, torch.Tensor]) -> int:
    """Slice pre-extracted chain features from legacy `esm2_{val,test,train}_layer_m1.pt`."""
    if reuse_dir is None or not reuse_dir.exists():
        return 0
    added = 0
    # 1. From all-atom Val(68) and Test(519) (exact residue order matches legacy manifests)
    for sp_pt, legacy_fn in [
        (splits_dir / "val68_allatom.pt", "esm2_val_layer_m1.pt"),
        (splits_dir / "locked_test519_allatom.pt", "esm2_test_layer_m1.pt"),
    ]:
        leg_p = reuse_dir / legacy_fn
        if sp_pt.exists() and leg_p.exists():
            recs = torch.load(sp_pt, weights_only=False)
            leg = torch.load(leg_p, map_location="cpu", weights_only=False)["records"]
            for r in recs:
                lr = leg.get(r["complex_key"])
                if lr is None:
                    continue
                feat = lr["feat"]
                if feat.shape[0] != r["num_residues"]:
                    continue
                pos = 0
                for _, seq, _ in r["chain_seqs"]:
                    L = len(seq)
                    if seq not in cache:
                        cache[seq] = feat[pos:pos + L].to(torch.float16).clone()
                        added += 1
                    pos += L
    # 2. Also harvest from all other splits matching legacy `esm2_train_layer_m1.pt` via sha256 or unique (pdb_id, num_residues)
    leg_tr_p = reuse_dir / "esm2_train_layer_m1.pt"
    if leg_tr_p.exists():
        leg = torch.load(leg_tr_p, map_location="cpu", weights_only=False)["records"]
        by_sha = {v["seq_sha256"]: v for v in leg.values() if isinstance(v, dict) and v.get("seq_sha256")}
        pdb_len_counts: Dict[Tuple[str, int], int] = {}
        by_pdb_len: Dict[Tuple[str, int], dict] = {}
        for lk, lv in leg.items():
            if not isinstance(lv, dict) or "_" not in lk:
                continue
            key_pl = (lk.split("_")[0].upper(), int(lv["num_residues"]))
            pdb_len_counts[key_pl] = pdb_len_counts.get(key_pl, 0) + 1
            by_pdb_len[key_pl] = lv
        unique_pdb_len = {k: v for k, v in by_pdb_len.items() if pdb_len_counts.get(k, 0) == 1}

        for sp_fn in (
            "edm_v8_clean_train_allatom.pt",
            "af3_ext_train_allatom.pt",
            "af3_ext_val_allatom.pt",
            "af3_dedup_439_allatom.pt",
            "deeprank_af3_test60_allatom.pt",
        ):
            sp_p = splits_dir / sp_fn
            if not sp_p.exists():
                continue
            recs = torch.load(sp_p, weights_only=False)
            for r in recs:
                ck = r["complex_key"]
                full_seq = "".join(seq for _, seq, _ in r["chain_seqs"])
                sha = hashlib.sha256(full_seq.encode("utf-8")).hexdigest()
                lr = leg.get(ck) or by_sha.get(sha) or unique_pdb_len.get((r["pdb_id"].upper(), int(r["num_residues"])))
                if lr is None:
                    continue
                feat = lr["feat"]
                if feat.shape[0] != len(full_seq):
                    continue
                pos = 0
                for _, seq, _ in r["chain_seqs"]:
                    L = len(seq)
                    if seq not in cache:
                        cache[seq] = feat[pos:pos + L].to(torch.float16).clone()
                        added += 1
                    pos += L
    return added


def _esm_encode_worker(args_t: Tuple[List[str], str, int]) -> Dict[str, torch.Tensor]:
    seqs, model_dir_s, threads = args_t
    torch.set_num_threads(max(1, threads))
    dev = torch.device("cpu")
    enc = PurePyTorchEsm2Encoder(Path(model_dir_s), dtype=torch.float32).to(dev).eval()
    out: Dict[str, torch.Tensor] = {}
    for seq in seqs:
        out[seq] = enc.encode_sequence(seq, dev)
    return out


def _verify_encoder_parity(model_dir: Path, reuse_dir: Path, splits_dir: Path, device: torch.device) -> None:
    """Assert pure-PyTorch ESM-2 output matches legacy HF esm2_val_layer_m1.pt with cos > 0.9999."""
    val_pt = splits_dir / "val68_allatom.pt"
    leg_p = reuse_dir / "esm2_val_layer_m1.pt"
    if not (val_pt.exists() and leg_p.exists()):
        print("[Parity] Skipped (val68 or legacy val cache not present).", flush=True)
        return
    r0 = torch.load(val_pt, weights_only=False)[0]
    leg = torch.load(leg_p, map_location="cpu", weights_only=False)["records"]
    feat = leg[r0["complex_key"]]["feat"].float()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    enc = PurePyTorchEsm2Encoder(model_dir, dtype=dtype).to(device).eval()

    pos = 0
    for cid, seq, _ in r0["chain_seqs"][:2]:
        ref_f = feat[pos:pos + len(seq)]
        pos += len(seq)
        pred_f = enc.encode_sequence(seq, device).float()
        cos = float(F.cosine_similarity(pred_f, ref_f, dim=-1).mean().item())
        mad = float((pred_f - ref_f).abs().max().item())
        print(f"[Parity] {r0['complex_key']} chain {cid} L={len(seq)}: mean_cos={cos:.6f}, max_abs={mad:.5f}", flush=True)
        assert cos > 0.9999, f"ESM-2 parity check failed: cos={cos:.6f}"
        assert mad < 0.05, f"ESM-2 max abs error too large: {mad:.5f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_dir", type=str, required=True)
    ap.add_argument("--split_files", type=str, default="val68_allatom.pt,locked_test519_allatom.pt,af3_dedup_439_allatom.pt,af3_ext_train_allatom.pt,af3_ext_val_allatom.pt,edm_v8_clean_train_allatom.pt")
    ap.add_argument("--model_dir", type=str, default="/remote-home/tinghaoxia/jit_fixed_reference.S2bAqdWn/esm2_t33_650M_UR50D")
    ap.add_argument("--reuse_cache_dir", type=str, default="/remote-home/tinghaoxia/jit_fixed_reference.S2bAqdWn/abag_refinement_code/runs/arm_c_jit_fape_official_20261203/data_prep/esm2_650m_cache")
    ap.add_argument("--out_pt", type=str, required=True)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=1)
    ap.add_argument("--verify_only", action="store_true")
    args = ap.parse_args()

    splits_dir = Path(args.splits_dir)
    model_dir = Path(args.model_dir)
    reuse_dir = Path(args.reuse_cache_dir) if args.reuse_cache_dir else None
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(args.threads)

    if reuse_dir is not None and reuse_dir.exists():
        _verify_encoder_parity(model_dir, reuse_dir, splits_dir, dev)
        if args.verify_only:
            return

    out_path = Path(args.out_pt)
    cache: Dict[str, torch.Tensor] = torch.load(out_path, weights_only=False) if out_path.exists() else {}
    print(f"Initial cache size: {len(cache)} sequences", flush=True)

    reused = _harvest_reuse_cache(reuse_dir, splits_dir, cache)
    print(f"Reused {reused} unique sequences from legacy ESM-2 cache (now {len(cache)})", flush=True)

    needed_seqs: List[str] = []
    seen_s = set(cache.keys())
    for fn in [x.strip() for x in args.split_files.split(",") if x.strip()]:
        p = splits_dir / fn
        if not p.exists():
            continue
        recs = torch.load(p, weights_only=False)
        for r in recs:
            for _, seq, _ in r["chain_seqs"]:
                if seq and seq not in seen_s:
                    seen_s.add(seq)
                    needed_seqs.append(seq)

    print(f"Missing unique sequences to encode on {dev}: {len(needed_seqs)}", flush=True)
    if needed_seqs:
        if dev.type == "cpu" and args.num_workers > 1 and len(needed_seqs) > 8:
            nw = min(args.num_workers, len(needed_seqs))
            per_t = max(1, args.threads // nw)
            shards = [(needed_seqs[i::nw], str(model_dir), per_t) for i in range(nw)]
            t0 = time.time()
            with ProcessPoolExecutor(max_workers=nw, mp_context=multiprocessing.get_context("spawn")) as ex:
                for sub_d in ex.map(_esm_encode_worker, shards):
                    cache.update(sub_d)
            print(f"[ESM2 encode MP] Encoded {len(needed_seqs)} sequences across {nw} workers in {time.time() - t0:.1f}s", flush=True)
        else:
            dtype = torch.float16 if dev.type == "cuda" else torch.float32
            enc = PurePyTorchEsm2Encoder(model_dir, dtype=dtype).to(dev).eval()
            t0 = time.time()
            for i, seq in enumerate(needed_seqs, 1):
                cache[seq] = enc.encode_sequence(seq, dev)
                if i % 50 == 0 or i == len(needed_seqs):
                    el = time.time() - t0
                    rate = i / max(1e-3, el)
                    eta = (len(needed_seqs) - i) / max(1e-3, rate)
                    print(f"[ESM2 encode] {i}/{len(needed_seqs)} ({rate:.2f} seq/s, ETA {eta/60:.1f}m)", flush=True)
                    if i % 200 == 0:
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        torch.save(cache, out_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, out_path)
    print(f"Saved {len(cache)} unique sequences -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
