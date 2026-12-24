"""Download the frozen, vision-only DINOv2 ONNX checkpoints used by this solution.

No text tower and no label names are sent to a model. The annotation strings are only
class identifiers used after image features / image logits have been computed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "models"
MIRROR = "https://hf-mirror.com"

# Pin the repository commit so repeated runs resolve exactly the same weights.
MODELS = {
    "dinov2-small": {
        "repo": "onnx-community/dinov2-small",
        "revision": "8b1f705a3a7f6f062f6bdd21986c1583d3ef105d",
        "files": ["onnx/model.onnx", "config.json", "preprocessor_config.json"],
        "license": "Apache-2.0 (facebook/dinov2-small)",
    },
    "dinov2-small-imagenet1k": {
        "repo": "onnx-community/dinov2-small-imagenet1k-1-layer",
        "revision": "9f34447f1a77d5b3a9a193d0288e0010e4668ec3",
        "files": ["onnx/model.onnx", "config.json", "preprocessor_config.json"],
        "license": "Apache-2.0 (facebook/dinov2-small-imagenet1k-1-layer)",
    },
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    if partial.exists():
        partial.unlink()
    req = urllib.request.Request(url, headers={"User-Agent": "dsh-vision-lab/1.0"})
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as response, partial.open("wb") as out:
                total = int(response.headers.get("Content-Length") or 0)
                copied = 0
                next_report = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    copied += len(chunk)
                    if copied >= next_report:
                        print(f"  {target.name}: {copied / 1e6:.1f}" + (f"/{total / 1e6:.1f}" if total else "") + " MB", flush=True)
                        next_report = copied + 16 * 1024 * 1024
            if copied == 0:
                raise OSError("empty response")
            partial.replace(target)
            return
        except Exception as exc:  # network errors are retried; hashes are checked later
            last_error = exc
            print(f"  attempt {attempt + 1} failed: {exc}", file=sys.stderr, flush=True)
            time.sleep(2 + attempt * 3)
    if partial.exists():
        partial.unlink()
    raise RuntimeError(f"Could not download {url}: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only verify downloaded files")
    parser.add_argument("--force", action="store_true", help="redownload existing files")
    args = parser.parse_args()
    manifest = {}
    for local_name, spec in MODELS.items():
        destination = MODEL_ROOT / local_name
        entries = {}
        for rel in spec["files"]:
            target = destination / Path(rel).name
            if args.force or not target.exists():
                if args.check:
                    raise FileNotFoundError(target)
                url = f"{MIRROR}/{spec['repo']}/resolve/{spec['revision']}/{rel}"
                print(f"Downloading {spec['repo']}/{rel}", flush=True)
                download(url, target)
            entries[Path(rel).name] = {"bytes": target.stat().st_size, "sha256": digest(target)}
        manifest[local_name] = {"repo": spec["repo"], "revision": spec["revision"], "license": spec["license"], "files": entries}
    manifest_path = MODEL_ROOT / "manifest.json"
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if manifest_path.exists() and manifest_path.read_text(encoding="utf-8") != text:
        if args.check:
            raise RuntimeError("model manifest differs; rerun without --check after inspecting files")
        manifest_path.write_text(text, encoding="utf-8", newline="\n")
    elif not manifest_path.exists():
        manifest_path.write_text(text, encoding="utf-8", newline="\n")
    print(f"OK: {len(MODELS)} frozen visual encoders available under {MODEL_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
