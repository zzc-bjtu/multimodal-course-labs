"""Shared image-only inference utilities for the visual noisy-label pipeline."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
EXPERIMENT_DIR = ROOT.parent / "Experiment1"
IMAGES_DIR = EXPERIMENT_DIR / "Experiment1_Image"
IMAGES_ZIP = EXPERIMENT_DIR / "Experiment1_Image.zip"
RECORDS_PATH = EXPERIMENT_DIR / "experiment_1_infos.json"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

EMBEDDING_MODEL = "dinov2-small"
CLASSIFIER_MODEL = "dinov2-small-imagenet1k"
IMAGE_SIZE = 224
RESIZE_SHORTEST = 256
IMAGE_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def archive_image_members() -> dict[str, str]:
    """Return filename -> ZIP member, excluding directory and macOS resource entries."""
    if not IMAGES_ZIP.is_file():
        raise FileNotFoundError(IMAGES_ZIP)
    with zipfile.ZipFile(IMAGES_ZIP) as zf:
        result = {}
        for member in zf.namelist():
            if member.endswith("/") or member.startswith("__MACOSX/"):
                continue
            parts = Path(member).parts
            if len(parts) != 2 or parts[0] != "Experiment1_Image":
                continue
            if not parts[1].lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            result[parts[1]] = member
    if len(result) != len(set(result)):
        raise ValueError("duplicate basenames in image archive")
    return result


def load_records() -> list[dict[str, str]]:
    data = json.loads(RECORDS_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("experiment_1_infos.json must be a list")
    members = archive_image_members()
    records: list[dict[str, str]] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"record {i} is not an object")
        filename, label = item.get("filename"), item.get("annotation_cls")
        if not isinstance(filename, str) or not isinstance(label, str):
            raise ValueError(f"record {i} lacks filename/annotation_cls strings")
        if Path(filename).name != filename or filename not in members:
            raise FileNotFoundError(f"missing or unsafe image member at record {i}: {filename!r}")
        records.append({"filename": filename, "annotation_cls": label, "index": i})
    if len({r["filename"] for r in records}) != len(records):
        raise ValueError("duplicate filenames in annotations")
    return records


def verify_models() -> dict[str, Any]:
    manifest_path = MODELS_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for model_name in (EMBEDDING_MODEL, CLASSIFIER_MODEL):
        entry = manifest[model_name]
        for filename, expected in entry["files"].items():
            path = MODELS_DIR / model_name / filename
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
                raise ValueError(f"model file fails pinned hash check: {path}")
    return manifest


def load_visual_vocabulary(records: list[dict[str, str]]):
    """Map annotation strings to the classifier indices without reading filenames."""
    vocab = sorted({r["annotation_cls"] for r in records})
    cfg = json.loads((MODELS_DIR / CLASSIFIER_MODEL / "config.json").read_text(encoding="utf-8"))
    id2label = cfg["id2label"]
    label_to_idx = {label: int(idx) for idx, label in id2label.items()}
    missing = [label for label in vocab if label not in label_to_idx]
    if missing:
        raise ValueError(f"annotation strings absent from image classifier vocabulary: {missing}")
    indices = np.asarray([label_to_idx[label] for label in vocab], dtype=np.int64)
    return vocab, indices


def _resize_shortest_and_center_crop(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    scale = RESIZE_SHORTEST / min(width, height)
    new_width = max(RESIZE_SHORTEST, int(round(width * scale)))
    new_height = max(RESIZE_SHORTEST, int(round(height * scale)))
    resized = image.resize((new_width, new_height), Image.Resampling.BICUBIC)
    left = (new_width - IMAGE_SIZE) // 2
    top = (new_height - IMAGE_SIZE) // 2
    return resized.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Return one normalized NCHW float32 image (no horizontal flip)."""
    cropped = _resize_shortest_and_center_crop(image)
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    arr = (arr - IMAGE_MEAN) / IMAGE_STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def make_image_batch(images: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
    orig = np.stack([preprocess_image(image) for image in images]).astype(np.float32, copy=False)
    flipped = np.ascontiguousarray(orig[:, :, :, ::-1])
    return orig, flipped


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    if np.any(norm <= 1e-12):
        raise ValueError("cannot normalize a near-zero feature vector")
    return (x / norm).astype(np.float32)


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted.astype(np.float64))
    return (exp / np.sum(exp, axis=axis, keepdims=True)).astype(np.float64)
