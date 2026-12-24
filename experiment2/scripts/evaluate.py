#!/usr/bin/env python3
"""Run reproducible retrieval sanity checks on the indexed assignment datasets.

The numbers here describe this small demo, not a held-out benchmark. Paper
exact-title queries check that chunking/indexing preserves the source. The
hand-written paraphrases are a smoke test. Image zero-shot hits use the COCO128
box labels shipped in the same assignment archive (no model was trained on them).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mma.config import resolve_index_path
from mma.encoders import CLIPMultilingualTextEncoder, E5TextEncoder
from mma.store import LibraryStore

# (query, accepted arXiv stems). These are hand-written sanity probes, not a benchmark.
PARAPHRASE_QUERIES = [
    ("residual connections for training very deep image recognition networks", ["1512.03385"]),
    ("one pass object detector predicts bounding boxes and class labels", ["1506.02640"]),
    ("masked autoencoders reconstruct pixels for scalable vision learning", ["2111.06377"]),
    ("bidirectional transformer pretraining for language understanding", ["1810.04805"]),
    ("sentence embeddings using siamese BERT networks", ["1908.10084"]),
    ("retrieval augmented generation for knowledge intensive NLP tasks", ["2005.11401"]),
    ("contrastive pretraining of multimodal image text embeddings", ["2103.00020", "2303.15343"]),
    ("automatic image captioning with bootstrapped language image pretraining", ["2201.12086"]),
    ("generating high resolution images with latent diffusion models", ["2112.10752"]),
    ("variational autoencoder for generative modelling", ["1312.6114"]),
    ("proximal policy optimization for reinforcement learning", ["1707.06347"]),
    ("world models for learning compressed spatial temporal representations", ["1803.10122"]),
    ("multilingual vision language encoder trained with sigmoid loss", ["2502.14786", "2303.15343"]),
    ("video self supervised learning for understanding prediction and planning", ["2506.09985", "2603.14482"]),
    ("vision language action model controlling robot arms", ["2307.15818", "2406.09246", "2410.24164", "2605.30280"]),
    ("segment anything from interactive prompts", ["2304.02643", "2511.16719"]),
    ("training diffusion models with transformers", ["2212.09748"]),
    ("flow matching for generative modeling", ["2210.02747"]),
    ("open vocabulary image segmentation with concepts", ["2511.16719"]),
    ("large language model reasoning with reinforcement learning", ["2501.12948"]),
]

# Standard 80 COCO class names; index == YOLO label class id.
COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def _paper_id(path: str) -> str:
    return Path(path).stem


def _load_coco_labels(archive: Path) -> dict[str, set[int]]:
    """Map image stem -> set of COCO class ids using zip members under labels/train2017."""
    labels: dict[str, set[int]] = {}
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            parts = member.replace("\\", "/").split("/")
            if "labels" not in parts or len(parts) < 2 or not member.endswith(".txt"):
                continue
            if "train2017" not in parts:
                continue
            classes: set[int] = set()
            for line in zf.read(member).decode("utf-8", errors="replace").splitlines():
                columns = line.split()
                if columns:
                    try:
                        classes.add(int(float(columns[0])))
                    except ValueError:
                        continue
            labels[Path(parts[-1]).stem] = classes
    return labels


def evaluate_papers(store: LibraryStore, encoder: E5TextEncoder, manifest: dict) -> dict:
    papers = manifest["papers"]
    known_ids = {paper["id"] for paper in papers}
    known_titles = {paper["id"]: paper["title"] for paper in papers}
    start = time.perf_counter()
    vectors = encoder.encode_queries([paper["title"] for paper in papers])
    encode_ms = (time.perf_counter() - start) * 1000
    exact_hits = []
    search_start = time.perf_counter()
    for paper, vector in zip(papers, vectors):
        results = store.search_papers(vector, top_k=5, query=paper["title"])
        ids = [_paper_id(item["path"]) for item in results]
        exact_hits.append({"id": paper["id"], "title": paper["title"], "top1": bool(ids and ids[0] == paper["id"]),
                           "top5": paper["id"] in ids, "ranked_ids": ids})
    search_ms = (time.perf_counter() - search_start) * 1000
    paraphrases = []
    par_start = time.perf_counter()
    for query, expected in PARAPHRASE_QUERIES:
        vector = encoder.encode_queries([query])[0]
        results = store.search_papers(vector, top_k=5, query=query)
        ids = [_paper_id(item["path"]) for item in results]
        paraphrases.append({
            "query": query, "accepted_ids": expected,
            "hit_top1": bool(ids and ids[0] in expected), "hit_top5": any(cid in expected for cid in ids),
            "top1": ({"id": ids[0], "title": results[0]["title"], "score": round(float(results[0]["score"]), 4),
                      "page": int(results[0]["page"])} if results else None),
            "top5_ids": ids,
        })
    par_ms = (time.perf_counter() - par_start) * 1000
    return {
        "protocol": "E5 queries: exact titles (index-preservation check) + hand-written paraphrases (sanity only, not held out).",
        "n_papers": len(papers), "chunk_hits": int(store.stats()["chunks"]),
        "exact_title_top1": sum(h["top1"] for h in exact_hits), "exact_title_top5": sum(h["top5"] for h in exact_hits),
        "exact_title_details": exact_hits,
        "paraphrase_hit_top1": sum(h["hit_top1"] for h in paraphrases), "paraphrase_hit_top5": sum(h["hit_top5"] for h in paraphrases),
        "paraphrases": paraphrases,
        "timings_ms": {"encode_50_titles": round(encode_ms, 1), "search_50_titles": round(search_ms, 1),
                       "encode_plus_search_20_paraphrases": round(par_ms, 1)},
        "unknown_expected_ids": sorted({i for _, ids in PARAPHRASE_QUERIES for i in ids} - known_ids),
    }


def evaluate_images(store: LibraryStore, archive: Path, data_dir: Path, encoder: CLIPMultilingualTextEncoder) -> dict:
    labels_by_stem = _load_coco_labels(archive)
    rows = store.conn.execute("SELECT path, embedding FROM images ORDER BY id").fetchall()
    rows = [row for row in rows if Path(row["path"]).is_file()]
    if not rows:
        raise ValueError("no indexed image files found; run: python main.py index_images data/images")
    # COCO128 as distributed in the course archive has two images without a
    # same-stem label file (and two orphan label files).  Do not guess labels:
    # exclude only those images from the optional evaluation and report this.
    indexed_stems = {Path(row["path"]).stem for row in rows}
    unlabeled = sorted(indexed_stems - set(labels_by_stem))
    orphan_labels = sorted(set(labels_by_stem) - indexed_stems)
    image_vectors = np.stack([np.frombuffer(row["embedding"], dtype="<f4").astype("float32") for row in rows])
    image_vectors /= np.maximum(np.linalg.norm(image_vectors, axis=1, keepdims=True), 1e-12)
    prompts = [f"a photo of a {name}" for name in COCO80]
    start = time.perf_counter()
    text_vectors = encoder.encode_queries(prompts).astype("float32")
    prompt_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    sims = image_vectors @ text_vectors.T
    similarity_ms = (time.perf_counter() - start) * 1000
    top1_hits = 0
    top5_hits = 0
    positive_sims = []
    failures = []
    for i, row in enumerate(rows):
        truth = labels_by_stem.get(Path(row["path"]).stem)
        if not truth:
            continue
        order = np.argsort(-sims[i])
        prediction = [COCO80[int(j)] for j in order[:5]]
        truth_names = sorted(COCO80[j] for j in truth if 0 <= j < len(COCO80))
        hit1 = prediction[0] in truth_names
        hit5 = any(name in truth_names for name in prediction)
        top1_hits += int(hit1)
        top5_hits += int(hit5)
        positive_sims.append(float(max(sims[i, int(j)] for j in truth)))
        if not hit1:
            failures.append({"image": Path(row["path"]).name, "truth": truth_names, "predicted_top1": prediction[0]})
    n = len(positive_sims)
    return {
        "protocol": "COCO80 zero-shot text prompts ('a photo of a <class>'); hit = top prediction is one of the COCO box labels in the archive. Optional sanity check, not a full COCO benchmark. Two indexed images have no same-stem label in the course archive and are excluded; no labels were inferred.",
        "n_images": len(rows), "images_with_labels": n,
        "unlabeled_indexed_images": unlabeled, "orphan_label_stems_not_used": orphan_labels,
        "top1_hit": top1_hits, "top1_hit_rate": round(top1_hits / n, 4) if n else None,
        "top5_hit": top5_hits, "top5_hit_rate": round(top5_hits / n, 4) if n else None,
        "mean_best_true_class_cosine": round(float(np.mean(positive_sims)), 4) if n else None,
        "timings_ms": {"encode_80_prompts": round(prompt_ms, 1), "score_128_x_80": round(similarity_ms, 1)},
        "label_source": str(archive),
        "first_top1_misses": failures[:15],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the local demo index and write a JSON report.")
    parser.add_argument("--index-dir", default=None, help="index directory (default: .mma)")
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--out", default=str(ROOT / "docs" / "evaluation.json"))
    parser.add_argument("--skip-images", action="store_true")
    args = parser.parse_args(argv)
    index_path = resolve_index_path(args.index_dir)
    data_dir = Path(args.data_dir)
    archive = data_dir / "archives" / "coco128.zip"
    manifest = json.loads((ROOT / "scripts" / "dataset_manifest.json").read_text(encoding="utf-8"))
    result: dict = {"index": str(index_path)}
    with LibraryStore(index_path) as store:
        result["stats"] = store.stats()
        e5 = E5TextEncoder(args.models_dir)
        result["papers"] = evaluate_papers(store, e5, manifest)
        if not args.skip_images:
            clip = CLIPMultilingualTextEncoder(args.models_dir)
            result["images"] = evaluate_images(store, archive, data_dir, clip)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "stats": result["stats"],
        "exact_title_top1": result["papers"]["exact_title_top1"],
        "exact_title_top5": result["papers"]["exact_title_top5"],
        "n_papers": result["papers"]["n_papers"],
        "paraphrase_hit_top1": result["papers"]["paraphrase_hit_top1"],
        "paraphrase_hit_top5": result["papers"]["paraphrase_hit_top5"],
        "n_paraphrases": len(result["papers"]["paraphrases"]),
        "images": result.get("images", {}).get("top1_hit_rate"),
        "out": str(out),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
