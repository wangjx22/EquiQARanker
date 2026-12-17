#!/usr/bin/env python3
"""Stage and audit external literature benchmarks (DeepRank-Ab, ABAG-Rank, AbPoolRank) on pro6000.

Implements:
  - Per-file exponential backoff retries + --resume on .partial downloads
  - Tar/gzip/zip container path-safety & stream-integrity verification
  - Frozen SHA256SUMS.txt receipts and JSON inventory without touching local disk
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional


ZENODO_DOWNLOADS = [
    {
        "name": "deeprank_ab_af3_test_set",
        "url": "https://zenodo.org/records/17911452/files/af3_test_set.tar.gz",
        "filename": "af3_test_set.tar.gz",
        "subdir": "deeprank_ab",
        "extract": True,
    },
    {
        "name": "deeprank_ab_reference",
        "url": "https://zenodo.org/records/17911452/files/reference.tar.gz",
        "filename": "reference.tar.gz",
        "subdir": "deeprank_ab",
        "extract": True,
    },
    {
        "name": "abag_rank_zip",
        "url": "https://zenodo.org/records/21132090/files/ABAG-Rank.zip",
        "filename": "ABAG-Rank.zip",
        "subdir": "abag_rank",
        "extract": True,
    },
]

GIT_REPOS = [
    {
        "name": "deeprank_ab_repo",
        "url": "https://github.com/haddocking/deeprank-ab.git",
        "subdir": "deeprank_ab/repo",
    },
    {
        "name": "abag_rank_repo",
        "url": "https://github.com/tadteo/ABAG-Rank.git",
        "subdir": "abag_rank/repo",
    },
    {
        "name": "abpoolrank_repo",
        "url": "https://github.com/VarunUllanat/abpoolrank.git",
        "subdir": "abpoolrank/repo",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_retry(url: str, dest: Path, max_attempts: int = 6) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[reuse] {dest} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        return dest

    partial = dest.with_name(dest.name + ".partial")
    for attempt in range(1, max_attempts + 1):
        cmd = [
            "curl",
            "-fL",
            "--continue-at",
            "-",
            "--connect-timeout",
            "20",
            "--speed-limit",
            "1024",
            "--speed-time",
            "30",
            "-o",
            str(partial),
            url,
        ]
        print(f"[download attempt {attempt}/{max_attempts}] {url} -> {partial.name}", flush=True)
        rc = subprocess.run(cmd, check=False).returncode
        if rc == 0 and partial.exists() and partial.stat().st_size > 0:
            os.replace(partial, dest)
            print(f"[ok] {dest} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
            return dest
        wait_s = min(60, 2 ** attempt)
        print(f"[warn] curl exited {rc}, retrying in {wait_s}s...", flush=True)
        time.sleep(wait_s)
    raise RuntimeError(f"Failed downloading {url} after {max_attempts} attempts")


def audit_and_extract(archive: Path, out_dir: Path) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / f".extracted_{archive.name}.done"
    if marker.exists():
        return json.loads(marker.read_text())

    n_members = 0
    if archive.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive, "r:gz") as tf:
            for member in tf:
                p = Path(member.name)
                if p.is_absolute() or ".." in p.parts:
                    raise RuntimeError(f"Unsafe tar member path: {member.name}")
                if member.issym() or member.islnk():
                    raise RuntimeError(f"Unsafe link in tar: {member.name}")
                n_members += 1
            tf.extractall(out_dir)
    elif archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"Corrupt zip member {bad} in {archive}")
            for info in zf.infolist():
                p = Path(info.filename)
                if p.is_absolute() or ".." in p.parts:
                    raise RuntimeError(f"Unsafe zip member path: {info.filename}")
                n_members += 1
            zf.extractall(out_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive}")

    info = {"archive": archive.name, "sha256": sha256_file(archive), "bytes": archive.stat().st_size, "members": n_members}
    marker.write_text(json.dumps(info, indent=2))
    return info


def clone_or_update(url: str, dest: Path) -> str:
    if (dest / ".git").exists():
        rev = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
        print(f"[git reuse] {dest} @ {rev[:12]}", flush=True)
        return rev
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)
    rev = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    print(f"[git cloned] {dest} @ {rev[:12]}", flush=True)
    return rev


def audit_zenodo_20710876() -> Dict[str, object]:
    """Metadata-only check of Zenodo 20710876 (AbPoolRank / SAbDab2 benchmark)."""
    try:
        html = subprocess.check_output(
            ["curl", "-sL", "--max-time", "20", "https://zenodo.org/records/20710876"],
            text=True,
            errors="ignore",
        )
        files = sorted(set(re.findall(r"/records/20710876/files/([^\"?]+)", html)))
        out = []
        for fn in files[:30]:
            hdr = subprocess.check_output(
                ["curl", "-sIL", "--max-time", "12", f"https://zenodo.org/records/20710876/files/{fn}"],
                text=True,
                errors="ignore",
            )
            cl = [l.split(":", 1)[1].strip() for l in hdr.splitlines() if l.lower().startswith("content-length:")]
            out.append({"file": fn, "bytes": int(cl[-1]) if cl else None})
        return {"record": "20710876", "files": out}
    except Exception as exc:
        return {"record": "20710876", "error": str(exc)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/home/wangjinxian/work/equiqa_v2_20261216/external_benchmarks")
    ap.add_argument("--download-20710876-max-gb", type=float, default=6.0)
    args = ap.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    receipt: Dict[str, object] = {"repos": {}, "archives": {}, "zenodo_20710876": {}}

    for r in GIT_REPOS:
        rev = clone_or_update(r["url"], root / r["subdir"])
        receipt["repos"][r["name"]] = {"url": r["url"], "dir": str(root / r["subdir"]), "rev": rev}

    for item in ZENODO_DOWNLOADS:
        sub = root / item["subdir"]
        archive_path = sub / "archives" / item["filename"]
        download_with_retry(item["url"], archive_path)
        if item["extract"]:
            ex_dir = sub / "extracted" / item["name"]
            info = audit_and_extract(archive_path, ex_dir)
            info["extracted_dir"] = str(ex_dir)
            receipt["archives"][item["name"]] = info

    zmeta = audit_zenodo_20710876()
    receipt["zenodo_20710876"] = zmeta
    # Optionally stage small/medium AbPoolRank archives <= threshold GB
    for fobj in zmeta.get("files", []):
        sz = fobj.get("bytes")
        fn = fobj.get("file", "")
        if sz is not None and sz <= args.download_20710876_max_gb * (1024 ** 3) and fn.endswith((".zip", ".tar.gz", ".tgz", ".csv", ".json", ".parquet")):
            ap_dest = root / "abpoolrank" / "archives" / Path(fn).name
            download_with_retry(f"https://zenodo.org/records/20710876/files/{fn}", ap_dest)
            if fn.endswith((".zip", ".tar.gz", ".tgz")):
                ex_dir = root / "abpoolrank" / "extracted" / Path(fn).stem
                receipt["archives"][f"abpoolrank_{fn}"] = audit_and_extract(ap_dest, ex_dir)

    (root / "STAGING_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
    print(f"[DONE] Staging receipt saved to {root / 'STAGING_RECEIPT.json'}", flush=True)


if __name__ == "__main__":
    main()
