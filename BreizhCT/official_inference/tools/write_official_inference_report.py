#!/usr/bin/env python3
"""Write a compact Markdown report for official BreizhCT checkpoint inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text()) if path.is_file() else {}


def write_report(staged_root: Path) -> Path:
    staged_root = staged_root.resolve()
    reports = staged_root / "reports"
    dataset = _load(reports / "official_inference_dataset_report.json")
    weights = _load(reports / "official_weights_report.json")
    collection = _load(reports / "prediction_collection_report.json")
    out = reports / "official_inference_report.md"
    lines = [
        "# BreizhCT Official Checkpoint Inference Report",
        "",
        "This route uses official released weights and does not train a model.",
        "",
        f"- staged_root: `{staged_root}`",
        f"- dataset cases included: `{dataset.get('included_cases', 'unknown')}`",
        f"- AB-TH weights ready: `{weights.get('ready_for_abth', 'unknown')}`",
        f"- HN weights ready: `{weights.get('ready_for_hn', 'unknown')}`",
        f"- collected predictions: `{collection.get('collected_predictions', 'unknown')}`",
        "",
        "Known limit: this local run cannot reproduce an official leaderboard score unless the same hidden validation/test ground truth is available.",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged_root", type=Path, default=Path("runs/official_inference"))
    print(write_report(parser.parse_args().staged_root))


if __name__ == "__main__":
    main()
