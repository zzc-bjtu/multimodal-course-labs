"""Shared paths and lightweight helpers for Local Multimodal Research Library."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_MANIFEST = PROJECT_ROOT / "scripts" / "model_manifest.json"
DATASET_MANIFEST = PROJECT_ROOT / "scripts" / "dataset_manifest.json"


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return (Path(value).expanduser() if value else default).resolve()


MODELS_DIR = _env_path("MMA_MODELS_DIR", PROJECT_ROOT / "models")
DEFAULT_INDEX_DIR = _env_path("MMA_INDEX_DIR", PROJECT_ROOT / ".mma")
DEFAULT_INDEX_PATH = DEFAULT_INDEX_DIR / "index.sqlite"

MODEL_NAMES = (
    "e5-multilingual-small",
    "clip-vit-base-patch32-vision",
    "clip-vit-base-patch32-text-multilingual",
)


def resolve_index_path(index_dir: Optional[str] = None) -> Path:
    """Return the SQLite file for a CLI index directory or the configured default."""
    if index_dir:
        return (Path(index_dir).expanduser() / "index.sqlite").resolve()
    return DEFAULT_INDEX_PATH


def load_model_manifest() -> dict:
    with MODEL_MANIFEST.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_dataset_manifest() -> dict:
    with DATASET_MANIFEST.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def model_file_paths(name: str, models_dir: Optional[str] = None) -> dict[str, Path]:
    """Map manifest local names to absolute paths for one model."""
    base = Path(models_dir).expanduser() if models_dir else MODELS_DIR
    model = next(m for m in load_model_manifest()["models"] if m["name"] == name)
    return {f["local_path"]: (base / name / f["local_path"]) for f in model["files"]}


def model_is_ready(name: str, models_dir: Optional[str] = None) -> bool:
    manifest = load_model_manifest()
    model = next((m for m in manifest["models"] if m["name"] == name), None)
    if model is None:
        return False
    base = Path(models_dir).expanduser() if models_dir else MODELS_DIR
    folder = base / name
    return all((folder / f["local_path"]).is_file() and (folder / f["local_path"]).stat().st_size == f["size"] for f in model["files"])
