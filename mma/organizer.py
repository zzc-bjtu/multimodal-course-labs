"""High-level indexing, search, and organization operations."""
from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .config import load_dataset_manifest
from .encoders import CLIPImageEncoder, E5TextEncoder, ModelNotReadyError  # noqa: F401 (re-export)
from .pdf_utils import build_page_chunks, extract_pdf, infer_title
from .store import LibraryStore
from .topics import encode_topics, parse_topics, rank_topics, safe_topic_folder

LogFn = Callable[[str], None]
PDF_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def _noop_log(message: str) -> None:
    return None


def discover_files(target: str | Path, suffixes: set[str]) -> list[Path]:
    """Resolve a file or recursively list matching files under a directory."""
    root = Path(target).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {root}")
    if root.is_file():
        if root.suffix.lower() not in suffixes:
            raise ValueError(f"Unsupported file type: {root.suffix or '(none)'} ({root})")
        return [root]
    return sorted(
        (path.resolve() for path in root.rglob("*") if path.is_file() and path.suffix.lower() in suffixes),
        key=lambda path: str(path).lower(),
    )


def _known_titles() -> dict[str, str]:
    try:
        return {paper["id"]: paper["title"] for paper in load_dataset_manifest()["papers"]}
    except Exception:
        return {}


def index_papers(
    target: str | Path,
    index_path: str | Path,
    *,
    models_dir: str | None = None,
    force: bool = False,
    encoder: E5TextEncoder | None = None,
    log: LogFn = _noop_log,
) -> dict[str, Any]:
    """Extract, chunk, embed, and persist every PDF under target.

    Unchanged files (same size and mtime) are skipped unless force=True, so the
    command can be re-run after adding only a few papers.
    """
    paths = discover_files(target, PDF_SUFFIXES)
    report: dict[str, Any] = {"found": len(paths), "indexed": 0, "skipped": 0, "chunks": 0, "failures": []}
    if not paths:
        log("No PDF files found.")
        return report
    known_titles = _known_titles()
    with LibraryStore(index_path) as store:
        for number, path in enumerate(paths, start=1):
            stat = path.stat()
            previous = store.paper_state(path)
            if (
                not force
                and previous is not None
                and previous["file_size"] == stat.st_size
                and previous["mtime_ns"] == stat.st_mtime_ns
                and previous["chunk_count"] > 0
            ):
                report["skipped"] += 1
                log(f"[{number}/{len(paths)}] unchanged: {path.name}")
                continue
            log(f"[{number}/{len(paths)}] reading {path.name}")
            try:
                document = extract_pdf(path)
                page_chunks = build_page_chunks(document.page_texts)
                if not page_chunks:
                    raise ValueError("no extractable text (a scanned PDF would need OCR)")
                page_numbers = [item[0] for item in page_chunks]
                texts = [item[2] for item in page_chunks]
                if encoder is None:
                    encoder = E5TextEncoder(models_dir)
                log(f"    embedding {len(texts)} chunks from {document.num_pages} pages...")
                embeddings = encoder.encode_documents(texts)
                title = infer_title(
                    path,
                    metadata_title=document.metadata_title,
                    first_page_text=document.page_texts[0] if document.page_texts else "",
                    known_titles=known_titles,
                )
                store.replace_paper(
                    path, title, stat.st_size, stat.st_mtime_ns, document.num_pages,
                    page_numbers, texts, embeddings,
                )
                report["indexed"] += 1
                report["chunks"] += len(texts)
                log(f"    OK: {len(texts)} chunks / {document.num_pages} pages | {title[:100]}")
            except Exception as exc:  # continue with the rest of the library
                report["failures"].append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
                log(f"    FAILED: {type(exc).__name__}: {exc}")
    return report


def index_images(
    target: str | Path,
    index_path: str | Path,
    *,
    models_dir: str | None = None,
    force: bool = False,
    encoder: CLIPImageEncoder | None = None,
    log: LogFn = _noop_log,
) -> dict[str, Any]:
    """Read, CLIP-embed, and persist all supported images under target."""
    paths = discover_files(target, IMAGE_SUFFIXES)
    report: dict[str, Any] = {"found": len(paths), "indexed": 0, "skipped": 0, "failures": []}
    if not paths:
        log("No image files found.")
        return report
    with LibraryStore(index_path) as store:
        pending: list[Path] = []
        for number, path in enumerate(paths, start=1):
            stat = path.stat()
            previous = store.image_state(path)
            if (
                not force
                and previous is not None
                and previous["file_size"] == stat.st_size
                and previous["mtime_ns"] == stat.st_mtime_ns
            ):
                report["skipped"] += 1
                log(f"[{number}/{len(paths)}] unchanged: {path.name}")
            else:
                pending.append(path)
        if pending:
            log(f"Embedding {len(pending)} images with CLIP ViT-B/32...")
            if encoder is None:
                encoder = CLIPImageEncoder(models_dir)
            for start in range(0, len(pending), 16):
                batch = pending[start:start + 16]
                images: list[Image.Image] = []
                metadata: list[tuple[Path, int, int, int, int]] = []
                for path in batch:
                    try:
                        stat = path.stat()
                        with Image.open(path) as opened:
                            image = ImageOps.exif_transpose(opened)
                            width, height = image.size
                            rgb = image.convert("RGB")
                            rgb.load()
                            images.append(rgb.copy())
                            metadata.append((path, stat.st_size, stat.st_mtime_ns, width, height))
                    except Exception as exc:
                        report["failures"].append(
                            {"path": str(path), "error": f"{type(exc).__name__}: {exc}"}
                        )
                        log(f"    FAILED: {path.name}: {type(exc).__name__}: {exc}")
                if not images:
                    continue
                try:
                    embeddings = encoder.encode_images(images)
                except Exception as exc:
                    report["failures"].append({"path": str(batch[0]), "error": f"{type(exc).__name__}: {exc}"})
                    log(f"    FAILED image batch: {type(exc).__name__}: {exc}")
                    continue
                for (path, size, mtime_ns, width, height), vector in zip(metadata, embeddings):
                    store.upsert_image(path, size, mtime_ns, width, height, vector)
                    report["indexed"] += 1
                    log(f"    indexed {path.name} ({width}x{height})")
    return report


def _unique_destination(store: LibraryStore, destination: Path) -> Path:
    """Avoid replacing an existing file or colliding with a stale DB row."""
    candidate = destination
    suffix = 1
    while candidate.exists() or store.paper_state(candidate) is not None:
        suffix += 1
        candidate = destination.with_name(f"{destination.stem} ({suffix}){destination.suffix}")
    return candidate


def _move_indexed_paper(store: LibraryStore, source: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(destination))
    try:
        store.rename_paper_path(source, destination)
    except Exception:
        shutil.move(str(destination), str(source))
        raise
    return destination


def add_paper(
    path: str | Path,
    topics: str | list[str],
    index_path: str | Path,
    *,
    models_dir: str | None = None,
    encoder: E5TextEncoder | None = None,
    dry_run: bool = False,
    log: LogFn = _noop_log,
) -> dict[str, Any]:
    """Index/classify one PDF then move it into <parent>/<topic>/<file>."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Paper not found: {source}")
    if source.suffix.lower() != ".pdf":
        raise ValueError(f"Not a PDF file: {source}")
    topic_names = parse_topics(topics)
    if encoder is None:
        encoder = E5TextEncoder(models_dir)
    index_report = index_papers(source, index_path, models_dir=models_dir, encoder=encoder, log=log)
    if index_report["indexed"] == 0 and index_report["skipped"] == 0:
        errors = "; ".join(item["error"] for item in index_report["failures"])
        raise RuntimeError(f"Could not index {source}: {errors or 'unknown indexing error'}")

    with LibraryStore(index_path) as store:
        paper = store.paper_state(source)
        if paper is None:
            raise RuntimeError(f"Paper is not in the index after indexing: {source}")
        topic_embeddings = encode_topics(topic_names, encoder)
        ranking = rank_topics(store.chunk_embeddings(paper["id"]), topic_embeddings, topic_names)
        best = ranking[0]
        topic_folder = safe_topic_folder(best["topic"])
        # Calling add_paper again on an already filed paper (or on a paper
        # that happens to sit in a folder named after its topic) must not
        # create <topic>/<topic>/file.pdf.
        if source.parent.name == topic_folder:
            destination = source
        else:
            destination = source.parent / topic_folder / source.name
        moved = False
        final_path = destination
        if not dry_run and destination != source:
            destination = _unique_destination(store, destination)
            final_path = _move_indexed_paper(store, source, destination)
            moved = True
        elif dry_run:
            final_path = destination
    return {
        "source": str(source),
        "path": str(final_path),
        "topic": best["topic"],
        "score": best["score"],
        "scores": ranking,
        "moved": moved,
        "dry_run": dry_run,
        "index_report": index_report,
    }


def organize_papers(
    directory: str | Path,
    topics: str | list[str],
    index_path: str | Path,
    *,
    models_dir: str | None = None,
    encoder: E5TextEncoder | None = None,
    dry_run: bool = False,
    log: LogFn = _noop_log,
) -> dict[str, Any]:
    """Classify every PDF under directory and sort it into <directory>/<topic>/."""
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"organize_papers expects a directory: {root}")
    topic_names = parse_topics(topics)
    paths = discover_files(root, PDF_SUFFIXES)
    report: dict[str, Any] = {
        "root": str(root), "found": len(paths), "moved": 0, "unchanged": 0,
        "failed": 0, "counts": {name: 0 for name in topic_names}, "items": [],
    }
    if not paths:
        log("No PDF files found.")
        return report

    if encoder is None:
        encoder = E5TextEncoder(models_dir)
    report["index_report"] = index_papers(root, index_path, models_dir=models_dir, encoder=encoder, log=log)
    topic_embeddings = encode_topics(topic_names, encoder)
    with LibraryStore(index_path) as store:
        for number, source in enumerate(paths, start=1):
            paper = store.paper_state(source)
            if paper is None:
                report["failed"] += 1
                report["items"].append({"path": str(source), "error": "not indexed"})
                log(f"[{number}/{len(paths)}] SKIPPED: not indexed: {source}")
                continue
            ranking = rank_topics(store.chunk_embeddings(paper["id"]), topic_embeddings, topic_names)
            best = ranking[0]
            destination = root / safe_topic_folder(best["topic"]) / source.name
            final_path = destination
            moved = False
            try:
                if not dry_run and destination != source:
                    destination = _unique_destination(store, destination)
                    final_path = _move_indexed_paper(store, source, destination)
                    moved = True
                if not dry_run:
                    report["moved" if moved else "unchanged"] += 1
                report["counts"][best["topic"]] += 1
                report["items"].append({
                    "source": str(source), "path": str(final_path), "topic": best["topic"],
                    "score": best["score"], "scores": ranking, "moved": moved,
                })
                action = "would move to" if dry_run else ("moved to" if moved else "already in")
                log(f"[{number}/{len(paths)}] {source.name} -> {action} {safe_topic_folder(best['topic'])} ({best['score']:.3f})")
            except Exception as exc:
                report["failed"] += 1
                report["items"].append({"source": str(source), "error": f"{type(exc).__name__}: {exc}"})
                log(f"[{number}/{len(paths)}] FAILED to move {source.name}: {exc}")
    return report
