#!/usr/bin/env python3
"""Download the assignment dataset: 50 arXiv PDFs and 128 COCO images.

The paper list is read from scripts/dataset_manifest.json (extracted from the
assignment appendix). Papers go to data/papers/<arxiv-id>.pdf. COCO128 is
downloaded from its official GitHub release and only its 128 train2017 images
are extracted to data/images/. Downloads resume via .part files.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mma.config import PROJECT_ROOT, load_dataset_manifest
from mma.download_utils import SSL_CONTEXT, USER_AGENT, download_file, format_mib


def is_pdf(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(5) == b"%PDF-"
    except OSError:
        return False


def remote_size(url: str) -> int | None:
    try:
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60, context=SSL_CONTEXT) as response:
            value = response.headers.get("Content-Length")
            return int(value) if value and value.isdigit() else None
    except Exception as exc:
        print(f"    (HEAD failed, continuing without expected size: {exc!r})", flush=True)
        return None


def download_one(paper: dict, dest_dir: Path) -> str:
    dest = dest_dir / paper["filename"]
    if dest.exists() and dest.stat().st_size > 10000 and is_pdf(dest):
        return f"cached ({format_mib(dest.stat().st_size)})"
    size = remote_size(paper["pdf_url"])
    state = download_file(paper["pdf_url"], dest, expected_size=size)
    if not is_pdf(dest):
        raise ValueError("downloaded file does not start with %PDF-")
    return f"{state} ({format_mib(dest.stat().st_size)})"


def download_papers(manifest: dict, data_dir: Path, only_ids: list[str], workers: int = 4) -> tuple[int, list[str]]:
    dest_dir = data_dir / "papers"
    dest_dir.mkdir(parents=True, exist_ok=True)
    papers = manifest["papers"]
    if only_ids:
        papers = [p for p in papers if p["id"] in only_ids]
    print(f"Papers: {len(papers)} PDF -> {dest_dir}  (parallel workers: {workers})", flush=True)
    failures: list[str] = []
    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(download_one, paper, dest_dir): paper for paper in papers}
        for future in as_completed(futures):
            paper = futures[future]
            completed += 1
            try:
                message = future.result()
                print(f"[{completed}/{len(papers)}] {paper['filename']}  {message}", flush=True)
            except Exception as exc:
                failures.append(paper["filename"])
                print(f"[{completed}/{len(papers)}] {paper['filename']}  FAILED: {exc!r}", file=sys.stderr, flush=True)
    return len(papers), failures


def download_coco(manifest: dict, data_dir: Path) -> tuple[int, list[str]]:
    images = manifest["images"]
    archives = data_dir / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    archive = archives / images["archive_filename"]
    print("COCO128 archive:", images["archive_url"], flush=True)
    state = download_file(images["archive_url"], archive, expected_size=images["archive_size"])
    print(f"Archive {state} ({format_mib(archive.stat().st_size)})", flush=True)

    dest_dir = data_dir / "images"
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with zipfile.ZipFile(archive) as zf:
        members = []
        for name in zf.namelist():
            normalized = name.replace("\\", "/")
            if "/images/train2017/" in normalized and normalized.lower().endswith((".jpg", ".jpeg", ".png")):
                members.append((name, normalized))
        print(f"Archive members selected under images/train2017: {len(members)}", flush=True)
        for name, normalized in members:
            filename = Path(normalized).name
            if not filename or filename in (".", ".."):
                continue
            out = dest_dir / filename
            with zf.open(name) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(filename)
    print(f"Extracted {len(extracted)} images -> {dest_dir}", flush=True)
    failures: list[str] = []
    if len(extracted) != images["expected_images"]:
        failures.append(f"expected {images['expected_images']} images, got {len(extracted)}")
    return len(extracted), failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the Experiment 2 paper and image datasets")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"), help="dataset root (default: ./data)")
    parser.add_argument("--only-papers", action="store_true", help="skip the COCO128 archive")
    parser.add_argument("--only-images", action="store_true", help="skip the paper PDFs")
    parser.add_argument("--paper-ids", nargs="*", default=[], help="optional arXiv ids to restrict the paper download")
    parser.add_argument("--workers", type=int, default=4, help="parallel paper downloads (default: 4)")
    args = parser.parse_args(argv)
    if args.only_papers and args.only_images:
        parser.error("--only-papers and --only-images are mutually exclusive")

    data_dir = Path(args.data_dir).resolve()
    manifest = load_dataset_manifest()
    failures: list[str] = []
    if not args.only_images:
        _, paper_failures = download_papers(manifest, data_dir, args.paper_ids, workers=args.workers)
        failures.extend(paper_failures)
    if not args.only_papers:
        count, image_failures = download_coco(manifest, data_dir)
        failures.extend(image_failures)

    if failures:
        print(f"\nFinished with {len(failures)} failure(s): {failures}", file=sys.stderr)
        return 1
    print(f"\nDataset ready under {data_dir}")
    if not args.only_images:
        print(f"  python main.py index_papers \"{data_dir / 'papers'}\"")
    if not args.only_papers:
        print(f"  python main.py index_images \"{data_dir / 'images'}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
