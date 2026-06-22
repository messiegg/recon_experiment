#!/usr/bin/env python3
"""Generate official BreizhCT KonfAI prediction commands and stage the runtime layout."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path


GROUPS = ("AB-TH", "HN")


def _safe_link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and Path(os.readlink(dst)) == src:
            return
        if dst.is_file() and src.is_file() and src.stat().st_size == dst.stat().st_size:
            return
        raise SystemExit(f"Refusing to overwrite existing runtime file: {dst}")
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def _prediction_relative_path_report(prediction_yml: Path) -> dict[str, object]:
    text = prediction_yml.read_text(errors="replace")
    path_lines = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        lowered = line.lower()
        if any(token in lowered for token in ("dataset", "prediction", "predictions", "output")):
            path_lines.append({"line": line_number, "text": line.strip()})
    return {
        "prediction_yml": str(prediction_yml),
        "path_related_lines": path_lines,
        "patched_config_path": None,
        "patched_config_diff": "",
    }


def prepare_runtime_layout(official_repo: Path, weights_root: Path, staged_root: Path, region_group: str) -> dict[str, object]:
    official_repo = official_repo.resolve()
    weights_root = weights_root.resolve()
    staged_root = staged_root.resolve()
    if region_group not in GROUPS:
        raise SystemExit(f"--region_group must be AB-TH or HN. Got: {region_group}")
    for required in ("UNetpp.py", "UnNormalize.py"):
        src = official_repo / "KonfAI" / required
        if not src.is_file():
            raise SystemExit(f"Missing official repo file: {src}")
        _safe_link_or_copy(src, staged_root / required)
    for fold in range(5):
        src = weights_root / region_group / f"CV_{fold}.pt"
        if not src.is_file():
            raise SystemExit(f"Missing official checkpoint: {src}")
        _safe_link_or_copy(src, staged_root / "Task_2" / region_group / f"CV_{fold}.pt")
    prediction_src = weights_root / region_group / "Prediction.yml"
    if not prediction_src.is_file():
        raise SystemExit(f"Missing official Prediction.yml: {prediction_src}")
    _safe_link_or_copy(prediction_src, staged_root / "Task_2" / region_group / "Prediction.yml")
    if not (staged_root / "Dataset").is_dir():
        raise SystemExit(f"Missing staged Dataset directory: {staged_root / 'Dataset'}")
    prediction_report = _prediction_relative_path_report(prediction_src)
    return {
        "official_repo": str(official_repo),
        "weights_root": str(weights_root),
        "staged_root": str(staged_root),
        "region_group": region_group,
        "runtime_layout_ready": True,
        **prediction_report,
    }


def build_command(region_group: str, gpu: str) -> str:
    models = " ".join(f"Task_2/{region_group}/CV_{fold}.pt" for fold in range(5))
    return f"konfai PREDICTION -y --gpu {gpu} --models {models} --config Task_2/{region_group}/Prediction.yml"


def generate_prediction_command(
    official_repo: Path,
    weights_root: Path,
    staged_root: Path,
    region_group: str,
    gpu: str,
    dry_run: bool = True,
) -> dict[str, object]:
    layout = prepare_runtime_layout(official_repo, weights_root, staged_root, region_group)
    command = build_command(region_group, gpu)
    report = {
        **layout,
        "command": command,
        "dry_run": dry_run,
    }
    report_path = staged_root / "reports" / f"official_prediction_command_{region_group}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    if not dry_run:
        subprocess.run(command.split(), cwd=staged_root, check=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official_repo", type=Path, required=True)
    parser.add_argument("--weights_root", type=Path, required=True)
    parser.add_argument("--staged_root", type=Path, default=Path("runs/official_inference"))
    parser.add_argument("--region_group", choices=["AB-TH", "HN"], required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--dry_run", default="true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    dry_run = str(args.dry_run).lower() in {"1", "true", "yes", "y"}
    report = generate_prediction_command(args.official_repo, args.weights_root, args.staged_root, args.region_group, args.gpu, dry_run)
    print(report["command"])


if __name__ == "__main__":
    main()
