#!/usr/bin/env python3
"""Verify official BreizhCT Task_2 weights without downloading them."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


GROUPS = ("AB-TH", "HN")


def _as_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return value.strip().lower() in {"1", "true", "yes", "y"}


def expected_files(group: str) -> list[str]:
    return [f"{group}/CV_{fold}.pt" for fold in range(5)] + [f"{group}/Prediction.yml"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_official_weights(
    weights_root: Path,
    report_path: Path,
    require_abth: bool = True,
    require_hn: bool = True,
) -> dict[str, object]:
    weights_root = weights_root.resolve()
    report_path = report_path.resolve()
    files: dict[str, dict[str, object]] = {}
    missing_files: list[str] = []
    for group in GROUPS:
        for relative in expected_files(group):
            path = weights_root / relative
            exists = path.is_file()
            entry: dict[str, object] = {
                "path": str(path),
                "exists": exists,
                "file_size": path.stat().st_size if exists else 0,
                "sha256": sha256_file(path) if exists else "",
            }
            files[relative] = entry
            if not exists:
                missing_files.append(relative)

    ready_for_abth = all(files[relative]["exists"] for relative in expected_files("AB-TH"))
    ready_for_hn = all(files[relative]["exists"] for relative in expected_files("HN"))
    report = {
        "weights_root": str(weights_root),
        "files": files,
        "missing_files": missing_files,
        "ready_for_abth": ready_for_abth,
        "ready_for_hn": ready_for_hn,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    required_missing = (require_abth and not ready_for_abth) or (require_hn and not ready_for_hn)
    if required_missing:
        raise SystemExit(
            "Official weights are incomplete. Download the Task_2 files from the official Hugging Face page and rerun verification."
        )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights_root", type=Path, required=True)
    parser.add_argument("--require_abth", default="true")
    parser.add_argument("--require_hn", default="true")
    parser.add_argument(
        "--report_path",
        type=Path,
        default=Path("runs/official_inference/reports/official_weights_report.json"),
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    report = verify_official_weights(
        args.weights_root,
        args.report_path,
        require_abth=_as_bool(args.require_abth),
        require_hn=_as_bool(args.require_hn),
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
