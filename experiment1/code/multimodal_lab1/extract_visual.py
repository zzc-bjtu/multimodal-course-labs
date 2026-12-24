"""Run both frozen image-only DINOv2 heads and cache deterministic visual evidence.

Only JPEG pixel data enters the networks. Annotation strings are stored separately
and are never converted into text prompts or sent to the model.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from visual_runtime import (CLASSIFIER_MODEL, EMBEDDING_MODEL, IMAGES_ZIP, MODELS_DIR, OUTPUTS_DIR, ROOT,
                            RECORDS_PATH, RESIZE_SHORTEST, IMAGE_SIZE, l2_normalize,
                            archive_image_members, load_records, make_image_batch,
                            sha256_file, sha256_json, verify_models)


def make_session(model_name: str, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(MODELS_DIR / model_name / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"])


def run_both(sessions: list[ort.InferenceSession], batch: np.ndarray):
    feed = {"pixel_values": batch}
    embedding = sessions[0].run(None, feed)[0]
    logits = sessions[1].run(None, feed)[0]
    if embedding.ndim != 3 or embedding.shape[0] != len(batch) or embedding.shape[2] != 384:
        raise ValueError(f"unexpected embedding shape: {embedding.shape}")
    if logits.ndim != 2 or logits.shape != (len(batch), 1000):
        raise ValueError(f"unexpected classifier shape: {logits.shape}")
    if not np.isfinite(embedding).all() or not np.isfinite(logits).all():
        raise ValueError("non-finite model output")
    return embedding[:, 0, :], logits


def save_array(name: str, array: np.ndarray, output_dir: Path) -> dict:
    path = output_dir / name
    np.save(path, array, allow_pickle=False)
    return {"shape": list(array.shape), "dtype": str(array.dtype), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--limit", type=int, default=0, help="smoke-test only: first N images")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = verify_models()
    records = load_records()
    if args.limit > 0:
        records = records[:args.limit]
    n = len(records)
    print(f"Visual inference for {n} images; no labels or text prompts are model inputs.", flush=True)
    started = time.perf_counter()
    sessions = [make_session(EMBEDDING_MODEL, args.threads), make_session(CLASSIFIER_MODEL, args.threads)]
    embeddings = np.empty((n, 384), dtype=np.float32)
    logits = np.empty((n, 1000), dtype=np.float32)
    orig_embeddings = np.empty_like(embeddings)
    flip_embeddings = np.empty_like(embeddings)
    orig_logits = np.empty_like(logits)
    flip_logits = np.empty_like(logits)
    members = archive_image_members()
    with zipfile.ZipFile(IMAGES_ZIP) as archive:
        for start in range(0, n, args.batch_size):
            stop = min(n, start + args.batch_size)
            images = []
            for record in records[start:stop]:
                with archive.open(members[record["filename"]]) as handle:
                    with Image.open(handle) as image:
                        image.load()
                        images.append(image.copy())
            original, flipped = make_image_batch(images)
            both = np.concatenate([original, flipped], axis=0)
            emb_both, logits_both = run_both(sessions, both)
            count = stop - start
            e_original = l2_normalize(emb_both[:count])
            e_flipped = l2_normalize(emb_both[count:])
            orig_embeddings[start:stop] = e_original
            flip_embeddings[start:stop] = e_flipped
            embeddings[start:stop] = l2_normalize(e_original + e_flipped)
            orig_logits[start:stop] = logits_both[:count]
            flip_logits[start:stop] = logits_both[count:]
            logits[start:stop] = 0.5 * (logits_both[:count] + logits_both[count:])
            print(f"  {stop}/{n}", flush=True)
    arrays = {
        "embeddings.npy": save_array("embeddings.npy", embeddings, output_dir),
        "embeddings_orig.npy": save_array("embeddings_orig.npy", orig_embeddings, output_dir),
        "embeddings_flip.npy": save_array("embeddings_flip.npy", flip_embeddings, output_dir),
        "imagenet_logits.npy": save_array("imagenet_logits.npy", logits, output_dir),
        "imagenet_logits_orig.npy": save_array("imagenet_logits_orig.npy", orig_logits, output_dir),
        "imagenet_logits_flip.npy": save_array("imagenet_logits_flip.npy", flip_logits, output_dir),
    }
    include_records = records
    extraction = {
        "schema_version": 1,
        "purpose": "Cached output of frozen vision-only encoders; consumed by visual_detect.py",
        "records_path": RECORDS_PATH.relative_to(ROOT.parent).as_posix(),
        "records_sha256": sha256_file(RECORDS_PATH),
        "filenames_sha256": sha256_json([r["filename"] for r in include_records]),
        "labels_sha256": sha256_json([r["annotation_cls"] for r in include_records]),
        "record_count": n,
        "models_manifest_sha256": sha256_file(MODELS_DIR / "manifest.json"),
        "embedding_model": EMBEDDING_MODEL,
        "classifier_model": CLASSIFIER_MODEL,
        "preprocess": {"color": "RGB", "resize_shortest_edge": RESIZE_SHORTEST, "resample": "bicubic",
                        "center_crop": [IMAGE_SIZE, IMAGE_SIZE], "mean": [0.485, 0.456, 0.406],
                        "std": [0.229, 0.224, 0.225]},
        "feature_view": "CLS token, L2-normalized; mean of normalized original and horizontal-flip views, renormalized",
        "logits_view": "mean of the two original and horizontal-flip 1000-way logit vectors",
        "arrays": arrays,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "onnxruntime": ort.__version__,
                    "providers": ["CPUExecutionProvider"], "batch_size": args.batch_size, "intra_op_threads": args.threads},
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "smoke_limit": args.limit or None,
    }
    (output_dir / "visual_manifest.json").write_text(json.dumps(extraction, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved visual evidence to {output_dir} in {extraction['elapsed_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
