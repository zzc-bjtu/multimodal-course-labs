"""Visual ablations and sensitivity diagnostics; never reads the metadata audit."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from visual_detect import Config, run, verify_visual_cache
from visual_runtime import OUTPUTS_DIR, load_records, verify_models


def jaccard(a, b):
    return len(a & b) / len(a | b)


def names_of(records, result):
    return {records[i]["filename"] for i in range(len(records)) if result["selected"][i]}


def compare(names, reference_names, reference_label="final"):
    return {f"overlap_with_{reference_label}": int(len(names & reference_names)),
            f"jaccard_with_{reference_label}": float(jaccard(names, reference_names))}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    args = parser.parse_args()
    verify_models()
    records = load_records()
    embeddings, logits, _ = verify_visual_cache(args.output_dir, records)
    with (args.output_dir / "all_scores.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    final_names = {r["filename"] for r in rows if r["flagged"] == "1"}
    cfg = Config()
    base = run(records, embeddings, logits, cfg)
    # Diagnostic only: equal-weight rank fusion is NOT used by the primary detector.
    alt_cfg = replace(cfg, fusion_weights=(1 / 3, 1 / 3, 1 / 3), label_weights=(0.40, 0.25, 0.35))
    alt = run(records, embeddings, logits, alt_cfg)
    alt_names = names_of(records, alt)
    evidence = {"classifier_margin_primary": compare(final_names, final_names)}
    for key, label in [("rank_supervised", "classifier_margin_from_csv"), ("rank_neighbor", "neighbor_vote_only"),
                       ("rank_prototype", "prototype_only")]:
        chosen = {r["filename"] for r in sorted(rows, key=lambda r: (-float(r[key]), int(r["row"])))[:50]}
        evidence[label] = compare(chosen, final_names)
    evidence["equal_weight_three_way_fusion_alternative"] = compare(alt_names, final_names)
    evidence["equal_weight_three_way_fusion_alternative"]["replacement_agreement_with_final"] = int(
        sum(alt["replacement_idx"][i] == base["replacement_idx"][i]
            for i, r in enumerate(records) if r["filename"] in final_names))
    views = {}
    for name, e_name, l_name in [("original_view", "embeddings_orig.npy", "imagenet_logits_orig.npy"),
                                  ("horizontal_flip_view", "embeddings_flip.npy", "imagenet_logits_flip.npy")]:
        result = run(records, np.load(args.output_dir / e_name, allow_pickle=False),
                     np.load(args.output_dir / l_name, allow_pickle=False), cfg)
        names = names_of(records, result)
        labels_same = int(sum(result["replacement_idx"][i] == base["replacement_idx"][i]
                              for i, r in enumerate(records) if r["filename"] in final_names))
        views[name] = compare(names, final_names)
        views[name]["final_selection_same_replacement"] = labels_same
    grid = {}
    for k in (10, 15, 20, 25, 30):
        result = run(records, embeddings, logits, replace(alt_cfg, neighbors=k))
        grid[f"k={k}"] = compare(names_of(records, result), alt_names, "alternative_equal_weight_base")
    anchor_grid = {}
    for fraction in (0.5, 0.6, 0.7):
        result = run(records, embeddings, logits, replace(alt_cfg, anchor_fraction=fraction))
        anchor_grid[f"fraction={fraction}"] = {"anchors": int(result["anchors"].sum()),
                                             **compare(names_of(records, result), alt_names, "alternative_equal_weight_base")}
    out = {"note": "Visual diagnostics only. Primary = frozen DINOv2 ImageNet classifier margin. Equal-weight fusion is an exploratory alternative; neighbor k and anchor fraction vary only that alternative.",
           "classifier_positive_margins": int(np.sum(base["supervised"]["anomaly"] > 0)),
           "single_evidence_overlap": evidence, "image_view_consistency": views,
           "alternative_equal_weight_fusion_neighbor_k_stability": grid,
           "alternative_equal_weight_fusion_anchor_fraction_stability": anchor_grid}
    (args.output_dir / "visual_stability.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
