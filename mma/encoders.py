"""Local ONNX encoders for text, images, and multilingual image-search queries."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from tokenizers import Tokenizer

from .config import model_file_paths


class ModelNotReadyError(FileNotFoundError):
    """Raised when the pinned model files have not been downloaded yet."""


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim == 1:
        array = array[None, :]
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return (array / np.maximum(norms, 1e-12)).astype(np.float32)


def _require_files(paths: dict[str, Path], model_name: str) -> None:
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ModelNotReadyError(
            f"Model {model_name} is not downloaded yet. Run: python scripts/download_models.py\n"
            f"Missing e.g. {missing[0]}"
        )


def _new_session(path: Path) -> ort.InferenceSession:
    # CPU is intentionally the default: no GPU toolkit is needed, and this is fast
    # enough for the 50-paper / 128-image dataset.
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _mean_pool(hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    weights = attention_mask.astype(np.float32)[..., None]
    summed = (hidden * weights).sum(axis=1)
    return summed / np.maximum(weights.sum(axis=1), 1e-9)


def load_safetensors_array(path: Path, preferred_key: str | None = None) -> np.ndarray:
    """Read one float tensor from a .safetensors file without extra dependencies."""
    dtype_map = {"F32": np.float32, "F16": np.float16, "F64": np.float64}
    with Path(path).open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Invalid safetensors file: {path}")
        header_length = struct.unpack("<Q", prefix)[0]
        header = json.loads(fh.read(header_length).decode("utf-8"))
        payload = fh.read()
    tensors = {name: info for name, info in header.items() if name != "__metadata__"}
    if not tensors:
        raise ValueError(f"No tensors in {path}")
    name = preferred_key if preferred_key in tensors else next(iter(tensors))
    info = tensors[name]
    if info["dtype"] not in dtype_map:
        raise TypeError(f"Unsupported safetensors dtype {info['dtype']}")
    start, end = info["data_offsets"]
    array = np.frombuffer(payload[start:end], dtype=dtype_map[info["dtype"]]).reshape(info["shape"])
    return array.astype(np.float32, copy=True)


class E5TextEncoder:
    """multilingual-e5-small, mean pooling over the attention mask + L2 norm."""

    model_name = "e5-multilingual-small"
    dimension = 384

    def __init__(self, models_dir: str | None = None, max_length: int = 512, batch_size: int = 16):
        self.paths = model_file_paths(self.model_name, models_dir)
        _require_files(self.paths, self.model_name)
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = Tokenizer.from_file(str(self.paths["tokenizer.json"]))
        pad_id = self.tokenizer.token_to_id("<pad>")
        if pad_id is None:
            raise ValueError("E5 tokenizer has no <pad> token")
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")
        self.session = _new_session(self.paths["model.onnx"])
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.output_names = [item.name for item in self.session.get_outputs()]

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        outputs: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [prefix + text for text in texts[start:start + self.batch_size]]
            encodings = self.tokenizer.encode_batch(batch)
            input_ids = np.asarray([item.ids for item in encodings], dtype=np.int64)
            attention_mask = np.asarray([item.attention_mask for item in encodings], dtype=np.int64)
            feed = {"input_ids": input_ids, "attention_mask": attention_mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(input_ids)
            hidden = self.session.run(None, feed)[0]
            if hidden.ndim != 3:
                raise ValueError(f"Unexpected E5 output shape: {hidden.shape}")
            outputs.append(l2_normalize(_mean_pool(hidden, attention_mask)))
        return np.concatenate(outputs, axis=0).astype(np.float32)

    def encode_queries(self, texts: str | Sequence[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        return self._encode(list(texts), "query: ")

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(list(texts), "passage: ")


class CLIPMultilingualTextEncoder:
    """Multilingual CLIP text tower: DistilBERT mean pooling -> Dense(768 -> 512)."""

    model_name = "clip-vit-base-patch32-text-multilingual"
    dimension = 512

    def __init__(self, models_dir: str | None = None, batch_size: int = 16):
        self.paths = model_file_paths(self.model_name, models_dir)
        _require_files(self.paths, self.model_name)
        self.batch_size = batch_size
        self.tokenizer = Tokenizer.from_file(str(self.paths["tokenizer.json"]))
        pad_id = self.tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            pad_id = 0
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")
        self.session = _new_session(self.paths["model.onnx"])
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.output_names = [item.name for item in self.session.get_outputs()]
        self.dense_weight = load_safetensors_array(self.paths["dense.safetensors"], "linear.weight")
        if self.dense_weight.shape == (512, 768):
            self.dense_weight = self.dense_weight.T
        if self.dense_weight.shape != (768, 512):
            raise ValueError(f"Unexpected CLIP text Dense weight shape: {self.dense_weight.shape}")

    def encode_queries(self, texts: str | Sequence[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        outputs: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            encodings = self.tokenizer.encode_batch(batch)
            input_ids = np.asarray([item.ids for item in encodings], dtype=np.int64)
            attention_mask = np.asarray([item.attention_mask for item in encodings], dtype=np.int64)
            feed = {"input_ids": input_ids, "attention_mask": attention_mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(input_ids)
            values = self.session.run(None, feed)
            by_name = dict(zip(self.output_names, values))
            hidden = by_name.get("last_hidden_state")
            if hidden is None or hidden.ndim != 3:
                hidden = next((value for value in values if value.ndim == 3), None)
            if hidden is None:
                raise ValueError(f"CLIP text model has no hidden-state output: {self.output_names}")
            pooled = _mean_pool(hidden, attention_mask).astype(np.float32)
            projected = pooled @ self.dense_weight
            outputs.append(l2_normalize(projected))
        return np.concatenate(outputs, axis=0).astype(np.float32)


class CLIPImageEncoder:
    """CLIP ViT-B/32 image tower (224x224 RGB, CLIP normalization)."""

    model_name = "clip-vit-base-patch32-vision"
    dimension = 512

    def __init__(self, models_dir: str | None = None, batch_size: int = 8):
        self.paths = model_file_paths(self.model_name, models_dir)
        _require_files(self.paths, self.model_name)
        self.batch_size = batch_size
        preprocessor = json.loads(self.paths["preprocessor_config.json"].read_text(encoding="utf-8"))
        crop = preprocessor.get("crop_size", {"height": 224, "width": 224})
        self.image_size = int(crop["height"] if isinstance(crop, dict) else crop)
        self.image_mean = np.asarray(preprocessor["image_mean"], dtype=np.float32).reshape(3, 1, 1)
        self.image_std = np.asarray(preprocessor["image_std"], dtype=np.float32).reshape(3, 1, 1)
        self.resample = Image.Resampling.BICUBIC
        self.session = _new_session(self.paths["model.onnx"])
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.output_names = [item.name for item in self.session.get_outputs()]
        self.input_name = self.input_names[0]

    def preprocess(self, images: Sequence[Image.Image]) -> np.ndarray:
        arrays: list[np.ndarray] = []
        size = self.image_size
        for image in images:
            image = ImageOps.exif_transpose(image)
            if image.mode != "RGB":
                image = image.convert("RGB")
            width, height = image.size
            if width <= 0 or height <= 0:
                raise ValueError("image has an empty size")
            if width <= height:
                new_width, new_height = size, int(round(size * height / width))
            else:
                new_width, new_height = int(round(size * width / height)), size
            image = image.resize((new_width, new_height), self.resample)
            left = (new_width - size) // 2
            top = (new_height - size) // 2
            image = image.crop((left, top, left + size, top + size))
            array = np.asarray(image, dtype=np.float32) / 255.0
            array = (array.transpose(2, 0, 1) - self.image_mean) / self.image_std
            arrays.append(array.astype(np.float32))
        if not arrays:
            return np.zeros((0, 3, size, size), dtype=np.float32)
        return np.stack(arrays, axis=0).astype(np.float32)

    def _select_embeddings(self, values: Sequence[np.ndarray]) -> np.ndarray:
        by_name = dict(zip(self.output_names, values))
        for name in ("image_embeds", "pooler_output"):
            value = by_name.get(name)
            if value is not None and value.ndim == 2:
                return value.astype(np.float32)
        for value in values:
            if value.ndim == 2:
                return value.astype(np.float32)
        for name in ("last_hidden_state", "vision_model"):
            value = by_name.get(name)
            if value is not None and value.ndim == 3:
                return value[:, 0, :].astype(np.float32)
        raise ValueError(f"Could not find an image embedding output among {self.output_names}")

    def encode_images(self, images: Iterable[Image.Image]) -> np.ndarray:
        images = list(images)
        if not images:
            return np.zeros((0, self.dimension), dtype=np.float32)
        outputs: list[np.ndarray] = []
        for start in range(0, len(images), self.batch_size):
            pixels = self.preprocess(images[start:start + self.batch_size])
            values = self.session.run(None, {self.input_name: pixels})
            embeddings = self._select_embeddings(values)
            outputs.append(l2_normalize(embeddings))
        result = np.concatenate(outputs, axis=0).astype(np.float32)
        if result.shape[1] != self.dimension:
            raise ValueError(f"Unexpected CLIP image dimension: {result.shape}")
        return result
