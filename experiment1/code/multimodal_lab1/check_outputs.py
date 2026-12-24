"""Verify new visual deliverables, cache integrity, and deterministic regeneration."""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from visual_detect import Config, run, verify_visual_cache, write_outputs
from visual_runtime import OUTPUTS_DIR, ROOT, load_records, load_visual_vocabulary, verify_models

DETERMINISTIC_FILES = ["noisy_labels.csv", "noisy_labels.json", "noisy_labels_with_context.json",
                      "all_scores.csv", "metrics.json"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--no-rerun", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    verify_models()
    records = load_records()
    assert len(records) == 441, len(records)
    vocab, _ = load_visual_vocabulary(records)
    assert len(vocab) == 97, len(vocab)
    embeddings, logits, _ = verify_visual_cache(output_dir, records)
    assert embeddings.shape == (441, 384) and np.isfinite(embeddings).all()
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=2e-6)
    assert logits.shape == (441, 1000) and np.isfinite(logits).all()
    with (output_dir / "noisy_labels.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["filename", "predicted_true_label"], reader.fieldnames
        noisy = list(reader)
    assert len(noisy) == 50, len(noisy)
    assert len({r["filename"] for r in noisy}) == 50
    annotation = {r["filename"]: r["annotation_cls"] for r in records}
    for row in noisy:
        assert row["filename"] in annotation
        assert row["predicted_true_label"] in vocab
        assert row["predicted_true_label"] != annotation[row["filename"]]
    assert [r["filename"] for r in noisy] == sorted(r["filename"] for r in noisy)
    json_rows = json.loads((output_dir / "noisy_labels.json").read_text(encoding="utf-8"))
    assert json_rows == noisy
    with (output_dir / "all_scores.csv").open(encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
    assert len(all_rows) == 441 and len({r["filename"] for r in all_rows}) == 441
    flagged = [r for r in all_rows if r["flagged"] == "1"]
    assert len(flagged) == 50
    assert {r["filename"] for r in flagged} == {r["filename"] for r in noisy}
    assert {r["filename"]: r["predicted_true_label"] for r in flagged} == {r["filename"]: r["predicted_true_label"] for r in noisy}
    by_rank = sorted(flagged, key=lambda r: int(r["selection_rank"]))
    assert [int(r["selection_rank"]) for r in by_rank] == list(range(1, 51))
    # Every selected item must have higher anomaly than every non-selected item.
    min_selected = min(float(r["fusion_anomaly_rank"]) for r in flagged)
    max_unselected = max(float(r["fusion_anomaly_rank"]) for r in all_rows if r["flagged"] == "0")
    assert max_unselected < min_selected, (max_unselected, min_selected)
    # Primary score is the supervised image-classifier margin; verify key consistency.
    for r in all_rows:
        assert abs(float(r["fusion_anomaly_rank"]) - float(r["rank_supervised"])) < 1e-10
        assert r["predicted_true_label"] == r["supervised_alternative"]
    flagged_margins = [float(r["supervised_margin"]) for r in flagged]
    unselected_margins = [float(r["supervised_margin"]) for r in all_rows if r["flagged"] == "0"]
    assert min(flagged_margins) > max(unselected_margins)
    cfg = Config()
    if not args.no_rerun:
        temp_root = ROOT / ".tmp"
        temp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="verify_", dir=temp_root) as temp:
            result = run(records, embeddings, logits, cfg)
            write_outputs(records, result, cfg, Path(temp))
            for name in DETERMINISTIC_FILES:
                lhs, rhs = (output_dir / name).read_bytes(), (Path(temp) / name).read_bytes()
                assert lhs == rhs, f"non-deterministic deliverable: {name}"
    print("PASS: 441 records, 97 classes, exactly 50 unique flags, valid replacements, checksummed cache" +
          ("; byte-identical rerun" if not args.no_rerun else "; rerun skipped"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
