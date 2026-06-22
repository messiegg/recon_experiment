#!/usr/bin/env python3
"""Prepare a public-data BreizhCT training workspace.

The official BreizhCT Task 2 repository expects a KonfAI working directory with
`raw_data/Train/Task_2/<REGION>/<CASE>/...`, public validation split files, and
training configs under the current working directory. This helper builds that
workspace for the currently available public SynthRAD2025 Task 2 data.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path


REGIONS = ("AB", "HN", "TH")
FOLDS = tuple(range(5))
REQUIRED_IMAGES = ("ct.mha", "cbct.mha", "mask.mha")
IMPACT_SYNTH_MODEL_NAME = "SAM2.1/SAM2.1_Small.pt"
UPSTREAM_IMPACT_SYNTH_MODEL_NAME = "SAM2.1/Small_3_Layers.pt"
IDENTITY_TRANSFORM = """#Insight Transform File V1.0
#Transform 0
Transform: IdentityTransform_double_3_3
Parameters:
FixedParameters:
"""


@dataclass(frozen=True)
class CaseRecord:
    region: str
    case_id: str
    ct_path: Path
    cbct_path: Path
    mask_path: Path

    @property
    def center(self) -> str:
        return self.case_id[3]


def discover_cases(raw_root: Path) -> list[CaseRecord]:
    cases: list[CaseRecord] = []
    for region in REGIONS:
        region_dir = raw_root / region
        if not region_dir.is_dir():
            continue
        for case_dir in sorted(region_dir.iterdir()):
            if not case_dir.is_dir():
                continue
            if case_dir.name == "overviews" or case_dir.name.startswith("."):
                continue
            required = {name: case_dir / name for name in REQUIRED_IMAGES}
            if not all(path.is_file() for path in required.values()):
                continue
            cases.append(
                CaseRecord(
                    region=region,
                    case_id=case_dir.name,
                    ct_path=required["ct.mha"].resolve(),
                    cbct_path=required["cbct.mha"].resolve(),
                    mask_path=required["mask.mha"].resolve(),
                )
            )
    return cases


def public_counts(cases: list[CaseRecord]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for case in cases:
        counts.setdefault(case.region, {})
        counts[case.region][case.center] = counts[case.region].get(case.center, 0) + 1
    return {region: dict(sorted(center_counts.items())) for region, center_counts in sorted(counts.items())}


def filter_fold_ids(fold_ids: list[str], present_case_ids: set[str]) -> tuple[list[str], list[str]]:
    kept: list[str] = []
    missing: list[str] = []
    for case_id in fold_ids:
        if case_id in present_case_ids:
            kept.append(case_id)
        else:
            missing.append(case_id)
    return kept, missing


def rewrite_public_config(text: str, phase: str, fold: int) -> str:
    rewritten_lines: list[str] = []
    saw_subset = False
    saw_validation = False
    for line in text.splitlines():
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        if stripped.startswith("subset:") and "Validation_split/Elastix/Exclude.txt" in stripped:
            rewritten_lines.append(f"{indent}subset: ~./KonfAI/Validation_split/Public/Exclude.txt")
            saw_subset = True
        elif stripped.startswith("validation:") and "Validation_split/Elastix" in stripped:
            rewritten_lines.append(
                f"{indent}validation: ./KonfAI/Validation_split/Public/CrossValidation_{fold}.txt"
            )
            saw_validation = True
        else:
            rewritten_lines.append(line)
    text = "\n".join(rewritten_lines)
    if text and not text.endswith("\n"):
        text += "\n"
    if not saw_subset:
        raise ValueError("Could not find Elastix subset line")
    if not saw_validation:
        raise ValueError("Could not find Elastix validation line")

    old_name = f"train_name: {phase}/CrossValidation_{fold}"
    new_name = f"train_name: Public/{phase}/CrossValidation_{fold}"
    if old_name not in text:
        raise ValueError(f"Could not find train_name line {old_name!r}")
    text = text.replace(old_name, new_name)
    return text.replace(UPSTREAM_IMPACT_SYNTH_MODEL_NAME, IMPACT_SYNTH_MODEL_NAME)


def _copytree(src: Path, dst: Path) -> None:
    def ignore(_dir: str, names: list[str]) -> set[str]:
        return {name for name in names if name in {"__pycache__", ".git"} or name.endswith(".pyc")}

    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=ignore)


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines))


def _safe_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and Path(dst.readlink()) == src:
            return
        raise FileExistsError(f"Refusing to overwrite existing path: {dst}")
    dst.symlink_to(src)


def stage_raw_data(cases: list[CaseRecord], run_dir: Path) -> None:
    train_root = run_dir / "raw_data" / "Train" / "Task_2"
    for case in cases:
        case_dir = train_root / case.region / case.case_id
        _safe_symlink(case.ct_path, case_dir / "ct.mha")
        _safe_symlink(case.cbct_path, case_dir / "cbct.mha")
        _safe_symlink(case.mask_path, case_dir / "mask.mha")
        for transform_name in ("IMPACT.itk.txt", "elastic.itk.txt"):
            transform_path = case_dir / transform_name
            if transform_path.exists():
                continue
            transform_path.write_text(IDENTITY_TRANSFORM)


def write_case_manifest(cases: list[CaseRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case_id", "region", "center", "ct_path", "cbct_path", "mask_path"],
        )
        writer.writeheader()
        for case in cases:
            writer.writerow(
                {
                    "case_id": case.case_id,
                    "region": case.region,
                    "center": case.center,
                    "ct_path": case.ct_path,
                    "cbct_path": case.cbct_path,
                    "mask_path": case.mask_path,
                }
            )


def write_public_splits(
    official_split_dir: Path,
    run_dir: Path,
    cases: list[CaseRecord],
) -> dict[str, object]:
    present_case_ids = {case.case_id for case in cases}
    public_split_dir = run_dir / "KonfAI" / "Validation_split" / "Public"
    public_split_dir.mkdir(parents=True, exist_ok=True)

    fold_summary: dict[str, object] = {}
    all_missing: set[str] = set()
    for fold in FOLDS:
        src = official_split_dir / f"CrossValidation_{fold}.txt"
        fold_ids = [line.strip() for line in src.read_text().splitlines() if line.strip()]
        kept, missing = filter_fold_ids(fold_ids, present_case_ids)
        all_missing.update(missing)
        _write_lines(public_split_dir / f"CrossValidation_{fold}.txt", kept)
        fold_summary[f"CrossValidation_{fold}"] = {
            "kept": len(kept),
            "missing": len(missing),
            "missing_center_counts": {
                center: sum(case_id[3] == center for case_id in missing)
                for center in "ABCDE"
                if any(case_id[3] == center for case_id in missing)
            },
        }

    exclude_src = official_split_dir / "Exclude.txt"
    exclude_ids = [line.strip() for line in exclude_src.read_text().splitlines() if line.strip()]
    kept_exclude, missing_exclude = filter_fold_ids(exclude_ids, present_case_ids)
    _write_lines(public_split_dir / "Exclude.txt", kept_exclude)

    summary = {
        "folds": fold_summary,
        "exclude_kept": len(kept_exclude),
        "exclude_missing": len(missing_exclude),
        "unique_missing_from_official_folds": len(all_missing),
        "missing_center_counts": {
            center: sum(case_id[3] == center for case_id in all_missing)
            for center in "ABCDE"
            if any(case_id[3] == center for case_id in all_missing)
        },
    }
    return summary


def write_public_configs(official_repo: Path, run_dir: Path) -> None:
    plan_root = official_repo / "KonfAI" / "Plan"
    out_root = run_dir / "KonfAI" / "Plan_Public"
    for fold in FOLDS:
        phase = "Phase_1"
        src = plan_root / phase / f"Config{fold}.yml"
        dst = out_root / phase / f"Config{fold}.yml"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(rewrite_public_config(src.read_text(), phase=phase, fold=fold))

        for group in ("AB-TH", "HN"):
            phase = f"Phase_2/{group}"
            src = plan_root / phase / f"Config{fold}.yml"
            dst = out_root / phase / f"Config{fold}.yml"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(rewrite_public_config(src.read_text(), phase=phase, fold=fold))


def write_report(
    path: Path,
    raw_root: Path,
    run_dir: Path,
    cases: list[CaseRecord],
    split_summary: dict[str, object],
) -> None:
    counts = public_counts(cases)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# BreizhCT Public Training Reproduction",
        "",
        "This report describes the current-data BreizhCT training workspace. It uses the public local SynthRAD2025 Task 2 data that are currently available, not the full restricted official training set.",
        "",
        f"- raw source: `{raw_root}`",
        f"- run directory: `{run_dir}`",
        f"- case count: `{len(cases)}`",
        "- transform handling: missing `IMPACT.itk.txt` and `elastic.itk.txt` are replaced with explicit identity transforms so the official `KonfAI/Data.py` preprocessing functions can run on the current public data.",
        "- model/training configs: copied from the official BreizhCT repository with only validation split paths and train output names rewritten to `Public/...`.",
        f"- IMPACTSynth model: generated configs use `{IMPACT_SYNTH_MODEL_NAME}` from `VBoussot/impact-torchscript-models`; the public BreizhCT configs reference `{UPSTREAM_IMPACT_SYNTH_MODEL_NAME}`, which is not present in the current public Hugging Face model repository.",
        "",
        "## Case Counts",
        "",
        "| region | A | B | C | D | E | total |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for region in REGIONS:
        center_counts = counts.get(region, {})
        total = sum(center_counts.values())
        values = [center_counts.get(center, 0) for center in "ABCDE"]
        lines.append(f"| {region} | {' | '.join(str(v) for v in values)} | {total} |")
    lines.extend(
        [
            "",
            "## Public Split Summary",
            "",
            "```json",
            json.dumps(split_summary, indent=2, sort_keys=True),
            "```",
            "",
            "## Generated Entrypoints",
            "",
            "- Prepare workspace: `scripts/10_prepare_breizhct_public_training.sh`",
            "- Run official preprocessing functions: `scripts/11_run_breizhct_public_preprocess.sh`",
            "- Train Phase 1: `scripts/12_train_breizhct_public_phase1.sh`",
            "- Train Phase 2: `scripts/13_train_breizhct_public_phase2.sh`",
            "- Sequential all-fold helper: `scripts/14_train_breizhct_public_all.sh`",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def prepare_workspace(args: argparse.Namespace) -> None:
    raw_root = args.raw_root.expanduser().resolve()
    official_repo = args.official_repo.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()

    cases = discover_cases(raw_root)
    if not cases:
        raise SystemExit(f"No valid cases found under {raw_root}")

    run_dir.mkdir(parents=True, exist_ok=True)
    _copytree(official_repo / "KonfAI", run_dir / "KonfAI")
    for name in ("UNetpp.py", "UnNormalize.py"):
        shutil.copy2(official_repo / "KonfAI" / name, run_dir / name)

    stage_raw_data(cases, run_dir)
    write_case_manifest(cases, run_dir / "manifests" / "public_training_cases.csv")
    split_summary = write_public_splits(
        official_repo / "KonfAI" / "Validation_split" / "Elastix",
        run_dir,
        cases,
    )
    write_public_configs(official_repo, run_dir)
    write_report(args.report.expanduser().resolve(), raw_root, run_dir, cases, split_summary)
    (run_dir / "public_training_summary.json").write_text(
        json.dumps(
            {
                "raw_root": str(raw_root),
                "run_dir": str(run_dir),
                "case_count": len(cases),
                "case_counts": public_counts(cases),
                "split_summary": split_summary,
            },
            indent=2,
            sort_keys=True,
        )
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--official-repo", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser


def main() -> None:
    prepare_workspace(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
