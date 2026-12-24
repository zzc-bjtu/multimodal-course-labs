"""Assemble code, report, and result files locally; never sends email."""
from __future__ import annotations

import csv
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT.parent / "dist"
SOURCES = [
    "README.md", "REPORT.md", "requirements.txt", "download_models.py", "visual_runtime.py",
    "extract_visual.py", "visual_detect.py", "visual_stability.py", "posthoc_metadata_audit.py",
    "check_outputs.py", "package_submission.py",
]
RESULT_FILES = [
    "outputs/noisy_labels.csv", "outputs/noisy_labels.json", "outputs/noisy_labels_with_context.json",
    "outputs/all_scores.csv", "outputs/metrics.json", "outputs/visual_stability.json",
    "outputs/posthoc_metadata_audit.json", "outputs/visual_manifest.json", "models/manifest.json",
]


def main() -> int:
    with (ROOT / "outputs/noisy_labels.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 50 and len({r["filename"] for r in rows}) == 50
    assert list(rows[0]) == ["filename", "predicted_true_label"]
    DIST.mkdir(exist_ok=True)
    archive = DIST / "code.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in SOURCES + RESULT_FILES:
            path = ROOT / name
            assert path.is_file(), path
            info = zipfile.ZipInfo(f"multimodal_lab1/{name}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, path.read_bytes())
    shutil.copyfile(ROOT / "REPORT.md", DIST / "REPORT.md")
    shutil.copyfile(ROOT / "outputs/noisy_labels.csv", DIST / "noisy_labels.csv")
    print(f"Wrote {archive} ({archive.stat().st_size} bytes)")
    print(f"Wrote {DIST / 'REPORT.md'}")
    print(f"Wrote {DIST / 'noisy_labels.csv'} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
