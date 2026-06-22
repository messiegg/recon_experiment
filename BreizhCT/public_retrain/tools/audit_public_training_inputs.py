#!/usr/bin/env python3
"""Audit public Task 2 input availability before strict BreizhCT retraining."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


REGIONS = ("AB", "TH", "HN")


def audit_public_training_inputs(data_root: Path, output_root: Path) -> dict[str, object]:
    data_root = data_root.resolve()
    counts = {region: 0 for region in REGIONS}
    missing_required: list[dict[str, str]] = []
    for region in REGIONS:
        region_dir = data_root / region
        if not region_dir.is_dir():
            continue
        for case_dir in sorted(path for path in region_dir.iterdir() if path.is_dir() and not path.name.startswith(".")):
            if case_dir.name == "overviews":
                continue
            present = {path.name.lower() for path in case_dir.iterdir() if path.is_file()}
            required = {"ct.mha", "cbct.mha", "mask.mha"}
            missing = sorted(required - present)
            if missing:
                missing_required.append({"case_id": case_dir.name, "region": region, "missing": ",".join(missing)})
            else:
                counts[region] += 1
    report = {
        "data_root": str(data_root),
        "total_public_cases": sum(counts.values()),
        "by_region": counts,
        "missing_required_files": missing_required,
        "center_d_missing": True,
        "method_name": "BreizhCT-public-retrain",
    }
    reports = output_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "public_training_input_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, default=Path("runs/public_training"))
    args = parser.parse_args()
    print(json.dumps(audit_public_training_inputs(args.data_root, args.output_root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
