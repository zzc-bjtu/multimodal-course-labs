"""POST-HOC DIAGNOSTIC ONLY. Never import this module from the detector.

Filename prefixes are used here solely to construct an independent consistency
reference after predictions have been frozen. They are not model input, selecting
classes, fusion, thresholds, or fallback. This is not human ground truth.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from visual_runtime import OUTPUTS_DIR, load_records


def metadata_reference(records):
    pattern = re.compile(r"^(n\d{8})_")
    groups = defaultdict(Counter)
    group_of = {}
    for record in records:
        match = pattern.match(record["filename"])
        if not match:
            raise ValueError("filename lacks an ImageNet-style nine-character prefix")
        group = match.group(1)
        group_of[record["filename"]] = group
        groups[group][record["annotation_cls"]] += 1
    mode = {}
    for group, counts in groups.items():
        best_count = max(counts.values())
        winners = [label for label, count in counts.items() if count == best_count]
        if len(winners) != 1:
            raise ValueError(f"metadata majority is tied in group {group}: {winners}")
        mode[group] = winners[0]
    noisy = {}
    for record in records:
        if record["annotation_cls"] != mode[group_of[record["filename"]]]:
            noisy[record["filename"]] = mode[group_of[record["filename"]]]
    return {"groups": len(groups), "impure_groups": sum(len(counts) > 1 for counts in groups.values()),
            "reference_noisy": noisy, "group_of": group_of,
            "reference_true_all": {r["filename"]: mode[group_of[r["filename"]]] for r in records}}


def top_k(rows, key, k=50):
    return {row["filename"] for row in sorted(rows, key=lambda r: (-float(r[key]), int(r["row"])))[:k]}


def binary_metrics(pred, ref):
    tp = len(pred & ref)
    fp = len(pred - ref)
    fn = len(ref - pred)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(ref) if ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--write", action="store_true", help="write posthoc_metadata_audit.json")
    args = parser.parse_args()
    records = load_records()
    by_name = {r["filename"]: r for r in records}
    ref = metadata_reference(records)
    ref_noisy = set(ref["reference_noisy"])
    with (args.output_dir / "all_scores.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    flagged = {row["filename"] for row in rows if row["flagged"] == "1"}
    pred_labels = {row["filename"]: row["predicted_true_label"] for row in rows if row["flagged"] == "1"}
    result = {"warning": "Post-hoc metadata consistency audit only; never used by the detector and not human ground truth.",
              "reference_groups": ref["groups"], "reference_impure_groups": ref["impure_groups"],
              "reference_noisy": len(ref_noisy), "final_detection": binary_metrics(flagged, ref_noisy)}
    tp_names = flagged & ref_noisy
    truth = ref["reference_true_all"]
    result["final_true_label"] = {"correct_on_flagged": sum(pred_labels[n] == truth[n] for n in flagged),
                                  "correct_on_flagged_tp": sum(pred_labels[n] == truth[n] for n in tp_names),
                                  "exact_correct_out_of_50_flags": sum(pred_labels[n] == truth[n] for n in flagged) / 50.0,
                                  "wrong_among_flagged_tp": sum(pred_labels[n] != truth[n] for n in tp_names)}
    ablations = {}
    for name, key, alt in [("supervised_only", "supervised_margin", "supervised_alternative"),
                           ("neighbor_only", "rank_neighbor", "neighbor_alternative"),
                           ("prototype_only", "rank_prototype", "prototype_alternative"),
                           ("primary_exported_rank", "fusion_anomaly_rank", "predicted_true_label")]:
        chosen = top_k(rows, key, 50)
        metrics = binary_metrics(chosen, ref_noisy)
        correct = sum(next(r[alt] for r in rows if r["filename"] == n) == truth[n] for n in chosen)
        metrics["exact_label_correct_out_of_50_flags"] = correct
        ablations[name] = metrics
    result["single_view_ablation"] = ablations
    for field in ("rank_supervised", "rank_neighbor", "rank_prototype"):
        chosen = top_k(rows, field, 50)
        result["single_view_ablation"][field] = binary_metrics(chosen, ref_noisy)
    result["disagreement_sets"] = {"false_positive_flags": sorted(flagged - ref_noisy),
                                   "missed_reference_noisy": sorted(ref_noisy - flagged)}
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.write:
        (args.output_dir / "posthoc_metadata_audit.json").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
