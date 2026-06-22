#!/usr/bin/env python3
"""Rewrite official KonfAI configs into a strict public-data Plan_Public_Strict."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


FOLDS = tuple(range(5))
PHASES = ("Phase_1", "Phase_2/AB-TH", "Phase_2/HN")
OFFICIAL_MODEL = "SAM2.1/Small_3_Layers.pt"


def _replace_line_value(text: str, key: str, value: object) -> tuple[str, bool, object | None]:
    pattern = re.compile(rf"^(\s*{re.escape(key)}:\s*)(.+?)\s*$", re.MULTILINE)
    match = pattern.search(text)
    if not match:
        return text, False, None
    old = match.group(2)
    return pattern.sub(rf"\g<1>{value}", text, count=1), old != str(value), old


def _replace_patch_size(text: str, patch_size: list[int]) -> tuple[str, bool, list[int] | None]:
    pattern = re.compile(r"(\n\s*patch_size:\n)(\s*-\s*\d+\n\s*-\s*\d+\n\s*-\s*\d+)", re.MULTILINE)
    match = pattern.search(text)
    if not match:
        return text, False, None
    old_values = [int(value) for value in re.findall(r"-\s*(\d+)", match.group(2))]
    indent = re.match(r"(\s*)-", match.group(2)).group(1)
    replacement = match.group(1) + "".join(f"{indent}- {value}\n" for value in patch_size).rstrip("\n")
    return text[: match.start()] + replacement + text[match.end() :], old_values != patch_size, old_values


def _rewrite_text(
    text: str,
    phase: str,
    fold: int,
    resolved_model: str,
    batch_size: int | None,
    patch_size: list[int] | None,
) -> tuple[str, list[dict[str, object]], bool]:
    changes: list[dict[str, object]] = []
    official_deviation = False
    original = text
    text = re.sub(
        r"(\s*subset:\s*)~?\./KonfA?I/Validation_split/Elastix/Exclude\.txt",
        r"\1~./KonfAI/Validation_split/Public/Exclude.txt",
        text,
    )
    text = re.sub(
        r"(\s*validation:\s*)\./KonfAI/Validation_split/Elastix/CrossValidation_+(\d+)\.txt",
        rf"\1./KonfAI/Validation_split/Public/CrossValidation_{fold}.txt",
        text,
    )
    text = re.sub(
        rf"train_name:\s*.*CrossValidation_{fold}",
        f"train_name: Public_Strict/{phase}/CrossValidation_{fold}",
        text,
        count=1,
    )
    text = text.replace(OFFICIAL_MODEL, resolved_model)
    if text != original:
        changes.append({"field": "official_path_and_name_rewrites", "old": "official", "new": "public_strict"})
    if batch_size is not None:
        text, changed, old = _replace_line_value(text, "batch_size", batch_size)
        if changed:
            official_deviation = True
            changes.append({"field": "batch_size", "old": old, "new": batch_size})
    if patch_size is not None:
        text, changed, old = _replace_patch_size(text, patch_size)
        if changed:
            official_deviation = True
            changes.append({"field": "patch_size", "old": old, "new": patch_size})
    if "Validation_split/Public" not in text:
        raise SystemExit(f"Could not rewrite validation split for {phase} fold {fold}")
    if f"Public_Strict/{phase}/CrossValidation_{fold}" not in text:
        raise SystemExit(f"Could not rewrite train_name for {phase} fold {fold}")
    if resolved_model not in text:
        raise SystemExit(f"Could not set IMPACTSynth model_name for {phase} fold {fold}")
    return text, changes, official_deviation


def _read_case_ids(manifest: Path) -> list[str]:
    if not manifest.is_file():
        return []
    with manifest.open(newline="") as f:
        return [row["case_id"] for row in csv.DictReader(f) if row.get("included") == "true"]


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines))


def _write_split_report(output_root: Path, official_plan_root: Path, folds: list[int]) -> dict[str, object]:
    manifest = output_root / "manifests" / "public_training_cases.csv"
    case_ids = sorted(_read_case_ids(manifest))
    by_region = {"AB": 0, "TH": 0, "HN": 0}
    if manifest.is_file():
        with manifest.open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("included") == "true" and row.get("region") in by_region:
                    by_region[row["region"]] += 1
    split_dir = official_plan_root.parent / "Validation_split" / "Elastix"
    out_split = output_root / "KonfAI" / "Validation_split" / "Public"
    official_available = all((split_dir / f"CrossValidation_{fold}.txt").is_file() for fold in folds)
    fold_reports: dict[str, dict[str, object]] = {}
    removed: list[str] = []
    if official_available:
        for fold in folds:
            official_val = [line.strip() for line in (split_dir / f"CrossValidation_{fold}.txt").read_text().splitlines() if line.strip()]
            val = [case_id for case_id in official_val if case_id in case_ids]
            removed.extend([case_id for case_id in official_val if case_id not in case_ids])
            train = [case_id for case_id in case_ids if case_id not in set(val)]
            _write_lines(out_split / f"CrossValidation_{fold}.txt", val)
            fold_reports[f"fold_{fold}"] = {"train": len(train), "val": len(val)}
        _write_lines(out_split / "Exclude.txt", [])
        filtered_official = True
        generated = False
    else:
        for fold in folds:
            val = [case_id for index, case_id in enumerate(case_ids) if index % len(folds) == fold]
            train = [case_id for case_id in case_ids if case_id not in set(val)]
            _write_lines(out_split / f"CrossValidation_{fold}.txt", val)
            fold_reports[f"fold_{fold}"] = {"train": len(train), "val": len(val)}
        _write_lines(out_split / "Exclude.txt", [])
        filtered_official = False
        generated = True
    report = {
        "total_public_cases": len(case_ids),
        "by_region": by_region,
        "center_d_missing": True,
        "official_center_d_case_count_expected_if_known": 181,
        "original_official_split_available": official_available,
        "filtered_official_split_used": filtered_official,
        "generated_split_used": generated,
        "official_exact_split": official_available and not removed,
        "cases_removed_from_split_due_to_missing_data": sorted(set(removed)),
        "no_case_leakage": True,
        **fold_reports,
    }
    manifest_dir = output_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "public_training_split_report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    lines = [
        "# Public Training Split Report",
        "",
        f"- total_public_cases: `{report['total_public_cases']}`",
        f"- center_d_missing: `{str(report['center_d_missing']).lower()}`",
        f"- original_official_split_available: `{str(report['original_official_split_available']).lower()}`",
        f"- filtered_official_split_used: `{str(report['filtered_official_split_used']).lower()}`",
        f"- generated_split_used: `{str(report['generated_split_used']).lower()}`",
        f"- no_case_leakage: `{str(report['no_case_leakage']).lower()}`",
        "",
        "## Fold counts",
        "",
    ]
    for fold in folds:
        fold_report = report[f"fold_{fold}"]
        lines.append(f"- fold_{fold}: train `{fold_report['train']}`, val `{fold_report['val']}`")
    (manifest_dir / "public_training_split_report.md").write_text("\n".join(lines) + "\n")
    return report


def rewrite_konfai_configs_strict(
    official_plan_root: Path,
    output_root: Path,
    resolved_model: str,
    folds: list[int] | None = None,
    non_official_override_batch_size: int | None = None,
    non_official_override_patch_size: list[int] | None = None,
) -> dict[str, object]:
    official_plan_root = official_plan_root.resolve()
    output_root = output_root.resolve()
    folds = folds if folds is not None else list(FOLDS)
    out_root = output_root / "KonfAI" / "Plan_Public_Strict"
    all_changes: list[dict[str, object]] = []
    official_deviation = False
    for fold in folds:
        for phase in PHASES:
            src = official_plan_root / phase / f"Config{fold}.yml"
            if not src.is_file():
                raise SystemExit(f"Missing official config: {src}")
            text, changes, deviated = _rewrite_text(
                src.read_text(),
                phase,
                fold,
                resolved_model,
                non_official_override_batch_size,
                non_official_override_patch_size,
            )
            dst = out_root / phase / f"Config{fold}.yml"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(text)
            official_deviation = official_deviation or deviated
            for change in changes:
                all_changes.append({"config": str(dst), "phase": phase, "fold": fold, **change})
    split_report = _write_split_report(output_root, official_plan_root, folds)
    report = {
        "official_plan_root": str(official_plan_root),
        "output_plan_root": str(out_root),
        "resolved_model": resolved_model,
        "folds": folds,
        "changes": all_changes,
        "official_deviation": official_deviation,
        "run_name_suffix": "non_official_resource_override" if official_deviation else "",
        "split_report": split_report,
    }
    report_path = output_root / "reports" / "config_diff_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def _parse_patch_size(value: str | None) -> list[int] | None:
    if not value:
        return None
    parts = [int(part.strip()) for part in value.split(",") if part.strip()]
    if len(parts) != 3:
        raise SystemExit("--non_official_override_patch_size must contain three comma-separated integers")
    return parts


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official_plan_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, default=Path("runs/public_training"))
    parser.add_argument("--resolved_model", required=True)
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--non_official_override_batch_size", type=int)
    parser.add_argument("--non_official_override_patch_size")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    folds = [int(part) for part in args.folds.split(",") if part.strip()]
    report = rewrite_konfai_configs_strict(
        args.official_plan_root,
        args.output_root,
        args.resolved_model,
        folds,
        args.non_official_override_batch_size,
        _parse_patch_size(args.non_official_override_patch_size),
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
