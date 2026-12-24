"""Pure-visual noisy-label detection: image logits + leave-one-out graph + clean prototypes."""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from visual_runtime import (CLASSIFIER_MODEL, EMBEDDING_MODEL, MODELS_DIR, OUTPUTS_DIR,
                            load_records, load_visual_vocabulary, sha256_file, softmax,
                            verify_models)


@dataclass(frozen=True)
class Config:
    neighbors: int = 20
    neighbor_tau: float = 0.10
    anchor_fraction: float = 0.60
    prototype_tau: float = 0.10
    supervise_temperature: float = 1.0
    # Primary detector: frozen image classifier alone (supervised slot). The graph
    # and prototype slots are computed for diagnostics/ablation, not used here.
    fusion_weights: tuple[float, float, float] = (1.0, 0.0, 0.0)
    label_weights: tuple[float, float, float] = (1.0, 0.0, 0.0)
    noise_budget: int = 50


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Stable average ranks in [0, 1]; tied values receive identical ranks."""
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    out = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        # Average zero-based rank, mapped to (0, 1).
        out[order[i:j]] = (i + j - 1) / 2.0 / max(1, n - 1)
        i = j
    return out


def verify_visual_cache(output_dir: Path, records: list[dict[str, str]]):
    manifest_path = output_dir / "visual_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("record_count") != len(records):
        raise ValueError("visual cache was built for a different number of records")
    if manifest.get("models_manifest_sha256") != sha256_file(MODELS_DIR / "manifest.json"):
        raise ValueError("visual cache references different model weights")
    from visual_runtime import RECORDS_PATH, sha256_json
    if manifest.get("records_sha256") != sha256_file(RECORDS_PATH):
        raise ValueError("visual cache references a different annotations file")
    if manifest.get("filenames_sha256") != sha256_json([r["filename"] for r in records]):
        raise ValueError("visual cache record order differs from annotations")
    for name, info in manifest["arrays"].items():
        path = output_dir / name
        if path.stat().st_size != info["bytes"] or sha256_file(path) != info["sha256"]:
            raise ValueError(f"visual cache array failed checksum: {name}")
    embeddings = np.load(output_dir / "embeddings.npy", allow_pickle=False)
    logits = np.load(output_dir / "imagenet_logits.npy", allow_pickle=False)
    return embeddings, logits, manifest


def supervised_evidence(candidate_logits: np.ndarray, y_idx: np.ndarray, temperature: float):
    scaled = candidate_logits.astype(np.float64) / temperature
    probs = softmax(scaled)
    n, num_classes = scaled.shape
    rows = np.arange(n)
    other = scaled.copy()
    other[rows, y_idx] = -np.inf
    best_other = np.argmax(other, axis=1)
    max_other = other[rows, best_other]
    # Positive margin means the image-only classifier prefers another class.
    margin = max_other - scaled[rows, y_idx]
    delta = -margin
    return {"probabilities": probs, "delta": delta, "anomaly": margin,
            "best_other": best_other, "p_annotated": probs[rows, y_idx]}


def neighbor_evidence(embeddings: np.ndarray, y_idx: np.ndarray, cfg: Config):
    n, num_classes = len(embeddings), int(y_idx.max()) + 1
    sim = embeddings @ embeddings.T
    np.fill_diagonal(sim, -np.inf)
    k = min(cfg.neighbors, n - 1)
    nearest = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    sim_top = np.take_along_axis(sim, nearest, axis=1)
    order = np.argsort(-sim_top, axis=1, kind="mergesort")
    nearest = np.take_along_axis(nearest, order, axis=1)
    sim_top = np.take_along_axis(sim_top, order, axis=1)
    weights = np.exp((sim_top - sim_top[:, :1]) / cfg.neighbor_tau)
    weights /= weights.sum(axis=1, keepdims=True)
    probs = np.zeros((n, num_classes), dtype=np.float64)
    for i in range(n):
        np.add.at(probs[i], y_idx[nearest[i]], weights[i])
    rows = np.arange(n)
    other = probs.copy()
    other[rows, y_idx] = -np.inf
    best_other = np.argmax(other, axis=1)
    delta = probs[rows, y_idx] - other[rows, best_other]
    return {"probabilities": probs, "delta": delta, "anomaly": -delta,
            "best_other": best_other, "p_annotated": probs[rows, y_idx],
            "neighbors": nearest, "neighbor_similarity": sim_top}


def choose_anchors(labels: np.ndarray, y_idx: np.ndarray, sup: dict[str, Any], vote: dict[str, Any], cfg: Config):
    """Per class, keep the highest visual-agreement fraction (at least one)."""
    rows = np.arange(len(labels))
    agreement = sup["p_annotated"] * vote["p_annotated"]
    anchors = np.zeros(len(labels), dtype=bool)
    for cls in range(int(y_idx.max()) + 1):
        members = np.flatnonzero(labels == cls)
        if len(members) == 0:
            continue
        m = max(1, int(math.ceil(cfg.anchor_fraction * len(members))))
        ranking = members[np.argsort(-agreement[members], kind="mergesort")]
        anchors[ranking[:m]] = True
    return anchors, agreement


def prototype_evidence(embeddings: np.ndarray, labels: np.ndarray, y_idx: np.ndarray,
                       anchors: np.ndarray, cfg: Config):
    """Build class centroids from anchors; exclude the query from its own prototype."""
    n, dim = embeddings.shape
    num_classes = int(y_idx.max()) + 1
    sums = np.zeros((num_classes, dim), dtype=np.float64)
    counts = np.zeros(num_classes, dtype=np.int64)
    for i in range(n):
        if anchors[i]:
            sums[labels[i]] += embeddings[i]
            counts[labels[i]] += 1
    if np.any(counts == 0):
        raise ValueError("a class has no anchor; lower anchor_fraction or inspect data")
    prototypes = sums / counts[:, None]
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
    cos = embeddings.astype(np.float64) @ prototypes.T
    rows = np.arange(n)
    # Remove the query itself from its annotated class centroid.
    for i in range(n):
        c = labels[i]
        if anchors[i]:
            remaining_count = counts[c] - 1
            remaining_sum = sums[c] - embeddings[i]
        else:
            remaining_count = counts[c]
            remaining_sum = sums[c]
        if remaining_count == 0:
            # Only anchor of this class: use non-anchor annotated peers as a fallback.
            peers = embeddings[(labels == c) & (rows != i)]
            if len(peers) == 0:
                raise ValueError(f"class {c} has only one sample; cannot leave query out")
            mean = peers.astype(np.float64).mean(axis=0)
        else:
            mean = remaining_sum / remaining_count
        mean /= np.linalg.norm(mean)
        cos[i, c] = float(embeddings[i] @ mean)
    other = cos.copy()
    other[rows, y_idx] = -np.inf
    best_other = np.argmax(other, axis=1)
    delta = cos[rows, y_idx] - other[rows, best_other]
    probs = softmax(cos / cfg.prototype_tau)
    return {"probabilities": probs, "cosine": cos, "delta": delta, "anomaly": -delta,
            "best_other": best_other, "p_annotated": probs[rows, y_idx]}


def fuse(sup: dict[str, Any], vote: dict[str, Any], proto: dict[str, Any], cfg: Config):
    weights = np.asarray(cfg.fusion_weights, dtype=np.float64)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("fusion_weights must be nonnegative and sum to one")
    ranks = np.stack([average_ranks(d["anomaly"]) for d in (sup, vote, proto)], axis=0)
    fusion = weights @ ranks
    label_weights = np.asarray(cfg.label_weights, dtype=np.float64)
    label_weights = label_weights / label_weights.sum()
    eps = 1e-12
    log_scores = (label_weights[0] * np.log(np.clip(sup["probabilities"], eps, 1)) +
                  label_weights[1] * np.log(np.clip(vote["probabilities"], eps, 1)) +
                  label_weights[2] * np.log(np.clip(proto["probabilities"], eps, 1)))
    return {"fusion": fusion, "anomaly_ranks": ranks, "log_label_scores": log_scores}


def run(records: list[dict[str, str]], embeddings: np.ndarray, logits: np.ndarray, cfg: Config):
    vocab, classifier_indices = load_visual_vocabulary(records)
    index_of = {label: i for i, label in enumerate(vocab)}
    labels = np.asarray([index_of[r["annotation_cls"]] for r in records], dtype=np.int64)
    candidate_logits = logits[:, classifier_indices].astype(np.float64)
    sup = supervised_evidence(candidate_logits, labels, cfg.supervise_temperature)
    vote = neighbor_evidence(embeddings, labels, cfg)
    anchors, agreement = choose_anchors(labels, labels, sup, vote, cfg)
    proto = prototype_evidence(embeddings, labels, labels, anchors, cfg)
    fused = fuse(sup, vote, proto, cfg)
    rows = np.arange(len(records))
    # Mask annotated labels when proposing the replacement label.
    label_log_scores = fused["log_label_scores"]
    label_log_scores[rows, labels] = -np.inf
    replacement_idx = np.argmax(label_log_scores, axis=1)
    # Deterministic tie-breaking inside equal fusion scores: confidence of supervisor, then index.
    order = np.lexsort((rows, -sup["anomaly"], -fused["fusion"]))
    selected = np.zeros(len(records), dtype=bool)
    selected[order[:cfg.noise_budget]] = True
    return {"vocab": vocab, "labels": labels, "anchors": anchors, "agreement": agreement,
            "supervised": sup, "vote": vote, "prototype": proto, "fused": fused,
            "replacement_idx": replacement_idx, "selected": selected, "order": order}


def write_outputs(records, res, cfg: Config, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab = res["vocab"]
    labels = res["labels"]
    selected = res["selected"]
    fusion = res["fused"]["fusion"]
    ranks = res["fused"]["anomaly_ranks"]
    sup, vote, proto = res["supervised"], res["vote"], res["prototype"]
    replacements = res["replacement_idx"]
    selected_indices = np.flatnonzero(selected)
    noisy = []
    for i in selected_indices:
        noisy.append({"filename": records[i]["filename"],
                      "annotated_label": records[i]["annotation_cls"],
                      "predicted_true_label": vocab[int(replacements[i])],
                      "fusion_anomaly_rank": round(float(fusion[i]), 8)})
    noisy.sort(key=lambda item: item["filename"])
    # Required deliverable has only the two requested columns.
    with (output_dir / "noisy_labels.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "predicted_true_label"])
        for row in noisy:
            w.writerow([row["filename"], row["predicted_true_label"]])
    (output_dir / "noisy_labels.json").write_text(json.dumps([{k: r[k] for k in ("filename", "predicted_true_label")} for r in noisy], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "noisy_labels_with_context.json").write_text(json.dumps(noisy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "all_scores.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["row", "filename", "annotated_label", "flagged", "selection_rank", "fusion_anomaly_rank",
                  "rank_supervised", "rank_neighbor", "rank_prototype", "supervised_margin",
                  "neighbor_delta", "prototype_delta", "classifier_p_annotated",
                  "vote_p_annotated", "prototype_p_annotated", "anchor", "predicted_true_label",
                  "supervised_alternative", "neighbor_alternative", "prototype_alternative"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        selected_rank = {int(idx): k + 1 for k, idx in enumerate(res["order"]) if selected[idx]}
        for i, record in enumerate(records):
            w.writerow({
                "row": i, "filename": record["filename"], "annotated_label": record["annotation_cls"],
                "flagged": int(selected[i]), "selection_rank": selected_rank.get(i, ""),
                "fusion_anomaly_rank": f"{fusion[i]:.10f}",
                "rank_supervised": f"{ranks[0, i]:.10f}", "rank_neighbor": f"{ranks[1, i]:.10f}",
                "rank_prototype": f"{ranks[2, i]:.10f}", "supervised_margin": f"{sup['anomaly'][i]:.8f}",
                "neighbor_delta": f"{vote['delta'][i]:.10f}", "prototype_delta": f"{proto['delta'][i]:.10f}",
                "classifier_p_annotated": f"{sup['p_annotated'][i]:.10f}",
                "vote_p_annotated": f"{vote['p_annotated'][i]:.10f}",
                "prototype_p_annotated": f"{proto['p_annotated'][i]:.10f}",
                "anchor": int(res["anchors"][i]), "predicted_true_label": vocab[int(replacements[i])],
                "supervised_alternative": vocab[int(sup['best_other'][i])],
                "neighbor_alternative": vocab[int(vote['best_other'][i])],
                "prototype_alternative": vocab[int(proto['best_other'][i])],
            })
    m = res["fused"]["anomaly_ranks"]  # shape 3 x N
    metrics = {
        "method": "Image-only DINOv2-ImageNet classifier: annotated-class logit margin against the best other ImageNet class; graph/prototype evidence is reported as ablation only",
        "records": len(records), "candidate_classes": len(vocab), "flagged": int(selected.sum()),
        "anchors": int(res["anchors"].sum()), "anchor_fraction": cfg.anchor_fraction,
        "config": {"neighbors": cfg.neighbors, "neighbor_tau": cfg.neighbor_tau,
                   "anchor_fraction": cfg.anchor_fraction, "prototype_tau": cfg.prototype_tau,
                   "supervise_temperature": cfg.supervise_temperature,
                   "fusion_weights": list(cfg.fusion_weights), "label_weights": list(cfg.label_weights),
                   "noise_budget": cfg.noise_budget},
        "selected_fusion_min": float(fusion[selected].min()),
        "unselected_fusion_max": float(fusion[~selected].max()),
        "fusion_ties_at_boundary": int(np.sum(fusion == fusion[selected].min()) - np.sum(selected & (fusion == fusion[selected].min()))),
        "classifier_positive_margin_count": int(np.sum(sup["anomaly"] > 0)),
        "classifier_selected_margin_min": float(sup["anomaly"][selected].min()),
        "classifier_unselected_margin_max": float(sup["anomaly"][~selected].max()),
        "replacement_changed_from_annotation": int(sum(vocab[int(replacements[i])] != records[i]["annotation_cls"] for i in selected_indices)),
        "evidence_disagreement_on_selected": {
            "supervisor_top_other_equals_final": int(np.sum(res["supervised"]["best_other"][selected] == replacements[selected])),
            "vote_top_other_equals_final": int(np.sum(res["vote"]["best_other"][selected] == replacements[selected])),
            "prototype_top_other_equals_final": int(np.sum(res["prototype"]["best_other"][selected] == replacements[selected])),
        },
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": len(noisy), "first_selection": noisy[0]["filename"],
                      "last_selection": noisy[-1]["filename"], "fusion_min_selected": metrics["selected_fusion_min"]}, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visual-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--noise-budget", type=int, default=50)
    args = parser.parse_args()
    verify_models()
    records = load_records()
    embeddings, logits, _ = verify_visual_cache(args.visual_dir, records)
    cfg = Config(noise_budget=args.noise_budget)
    result = run(records, embeddings, logits, cfg)
    write_outputs(records, result, cfg, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
