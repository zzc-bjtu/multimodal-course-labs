#!/usr/bin/env python3
"""Download the pinned ONNX model files from the Hugging Face mirror.

All files are verified against scripts/model_manifest.json (size + SHA256).
Already-present, verified files are skipped, so rerunning is cheap and safe.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mma.config import load_model_manifest, MODELS_DIR
from mma.download_utils import download_file, format_mib


def build_url(source: str, repo: str, revision: str, remote_path: str) -> str:
    return f"{source.rstrip('/')}/{repo}/resolve/{revision}/{remote_path}?download=true"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download pinned ONNX models from hf-mirror.com")
    parser.add_argument("--models-dir", default=str(MODELS_DIR), help="model root directory (default: ./models)")
    parser.add_argument("--only", action="append", choices=["e5-multilingual-small", "clip-vit-base-patch32-vision", "clip-vit-base-patch32-text-multilingual"], help="only this model (repeatable)")
    args = parser.parse_args(argv)

    manifest = load_model_manifest()
    models = [m for m in manifest["models"] if not args.only or m["name"] in args.only]
    total = sum(f["size"] for m in models for f in m["files"])
    print(f"Downloading {len(models)} model group(s), {sum(len(m['files']) for m in models)} files, {format_mib(total)}")
    print(f"Source: {manifest['source']}  (revisions pinned in scripts/model_manifest.json)")
    print(f"Destination: {Path(args.models_dir).resolve()}")
    downloaded = 0
    for mi, model in enumerate(models, 1):
        print(f"[{mi}/{len(models)}] {model['name']}  [{model['role']}]", flush=True)
        for f in model["files"]:
            dest = Path(args.models_dir) / model["name"] / f["local_path"]
            url = build_url(manifest["source"], model["repo"], model["revision"], f["remote_path"])
            if dest.is_file() and dest.stat().st_size == f["size"]:
                print(f"    {f['local_path']} ({format_mib(f['size'])}) ... checking SHA256", flush=True)
            else:
                print(f"    {f['local_path']} ({format_mib(f['size'])}) ... downloading", flush=True)
            state = download_file(url, dest, expected_size=f["size"], expected_sha256=f["sha256"])
            if state == "downloaded":
                downloaded += 1
            print(f"    {f['local_path']} ... {state}, SHA256 OK", flush=True)
    print(f"Models ready: {sum(len(m['files']) for m in models)} files verified, {format_mib(total)}; new downloads this run: {downloaded}")
    print("Next: python scripts/download_dataset.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
