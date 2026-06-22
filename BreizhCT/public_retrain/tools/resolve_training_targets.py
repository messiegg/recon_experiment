#!/usr/bin/env python3
"""Resolve CT training targets for strict BreizhCT public-data retraining."""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path


REGIONS = ("AB", "TH", "HN")
FIELDS = [
    "case_id",
    "region",
    "cbct_path",
    "ct_path",
    "mask_path",
    "selected_target_type",
    "selected_ct_target_path",
    "impact_transform_path",
    "elastix_transform_path",
    "used_identity_transform",
    "geometry_ok",
    "included",
    "exclusion_reason",
]
IDENTITY_TRANSFORM = """#Insight Transform File V1.0
#Transform 0
Transform: IdentityTransform_double_3_3
Parameters:
FixedParameters:
"""


@dataclass(frozen=True)
class PublicCase:
    case_id: str
    region: str
    case_dir: Path
    ct_path: Path
    cbct_path: Path
    mask_path: Path


def _import_sitk():
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise SystemExit("SimpleITK is required to verify CT/CBCT/MASK geometry for strict public retraining.") from exc
    return sitk


def _bool(value: bool) -> str:
    return "true" if value else "false"


def _find_file(case_dir: Path, names: tuple[str, ...]) -> Path | None:
    wanted = {name.lower() for name in names}
    for path in case_dir.iterdir():
        if path.is_file() and path.name.lower() in wanted:
            return path
    return None


def discover_cases(data_root: Path, region: str) -> list[PublicCase]:
    data_root = data_root.resolve()
    selected = REGIONS if region == "ALL" else (region,)
    cases: list[PublicCase] = []
    for reg in selected:
        region_dir = data_root / reg
        if not region_dir.is_dir():
            continue
        for case_dir in sorted(path for path in region_dir.iterdir() if path.is_dir()):
            if case_dir.name.startswith(".") or case_dir.name == "overviews":
                continue
            ct = _find_file(case_dir, ("ct.mha", "CT.mha"))
            cbct = _find_file(case_dir, ("cbct.mha", "CBCT.mha"))
            mask = _find_file(case_dir, ("mask.mha", "MASK.mha"))
            if ct and cbct and mask:
                cases.append(PublicCase(case_dir.name, reg, case_dir, ct.resolve(), cbct.resolve(), mask.resolve()))
    return cases


def same_geometry(*paths: Path) -> bool:
    sitk = _import_sitk()
    images = [sitk.ReadImage(str(path)) for path in paths]
    first = images[0]
    return all(
        first.GetSize() == image.GetSize()
        and tuple(first.GetSpacing()) == tuple(image.GetSpacing())
        and tuple(first.GetOrigin()) == tuple(image.GetOrigin())
        and tuple(first.GetDirection()) == tuple(image.GetDirection())
        for image in images[1:]
    )


def _find_case_root(root: Path | None, case_id: str) -> Path | None:
    if root is None:
        return None
    root = root.resolve()
    direct = root / case_id
    if direct.is_dir():
        return direct
    matches = [path for path in root.rglob(case_id) if path.is_dir()]
    return matches[0] if matches else None


def _find_registration(root: Path | None, case_id: str, kind: str) -> tuple[Path | None, Path | None]:
    case_root = _find_case_root(root, case_id)
    if case_root is None:
        return None, None
    ct_candidates = [
        path
        for path in case_root.iterdir()
        if path.is_file() and path.suffix.lower() == ".mha" and "ct" in path.name.lower() and "cbct" not in path.name.lower()
    ]
    transform_names = ("IMPACT.itk.txt", "impact.itk.txt") if kind == "impact" else ("elastic.itk.txt", "ELASTIC.itk.txt", "elastix.itk.txt")
    transform = _find_file(case_root, transform_names)
    return (ct_candidates[0].resolve() if ct_candidates else None, transform.resolve() if transform else None)


def _target_order(preferred_target: str) -> list[str]:
    if preferred_target == "impact":
        return ["impact", "elastix", "original"]
    if preferred_target == "elastix":
        return ["elastix", "impact", "original"]
    if preferred_target == "original":
        return ["original", "impact", "elastix"]
    raise SystemExit(f"--preferred_target must be impact, elastix, or original. Got: {preferred_target}")


def _selected_row(
    case: PublicCase,
    impact_registration_root: Path | None,
    elastix_registration_root: Path | None,
    allow_identity_transform: bool,
    preferred_target: str,
) -> dict[str, str]:
    impact_ct, impact_transform = _find_registration(impact_registration_root, case.case_id, "impact")
    elastix_ct, elastix_transform = _find_registration(elastix_registration_root, case.case_id, "elastix")
    geometry_ok = same_geometry(case.ct_path, case.cbct_path, case.mask_path)
    selected_type = ""
    selected_target = ""
    used_identity = False
    included = True
    reason = ""

    for candidate in _target_order(preferred_target):
        if candidate == "impact" and (impact_ct or impact_transform):
            selected_type = "impact_prealigned"
            selected_target = str(impact_ct or case.ct_path)
            break
        if candidate == "elastix" and (elastix_ct or elastix_transform):
            selected_type = "elastix_prealigned"
            selected_target = str(elastix_ct or case.ct_path)
            break
        if candidate == "original" and geometry_ok:
            selected_type = "original_same_grid"
            selected_target = str(case.ct_path)
            break

    if not selected_type:
        if allow_identity_transform:
            selected_type = "identity_fallback"
            selected_target = str(case.ct_path)
            used_identity = True
        else:
            included = False
            reason = "requires_identity_transform_but_not_allowed"

    return {
        "case_id": case.case_id,
        "region": case.region,
        "cbct_path": str(case.cbct_path),
        "ct_path": str(case.ct_path),
        "mask_path": str(case.mask_path),
        "selected_target_type": selected_type,
        "selected_ct_target_path": selected_target,
        "impact_transform_path": str(impact_transform or ""),
        "elastix_transform_path": str(elastix_transform or ""),
        "used_identity_transform": _bool(used_identity),
        "geometry_ok": _bool(geometry_ok),
        "included": _bool(included),
        "exclusion_reason": reason,
    }


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _stage_raw_data(output_root: Path, rows: list[dict[str, str]]) -> None:
    raw_root = output_root / "raw_data" / "Train" / "Task_2"
    for row in rows:
        if row["included"] != "true":
            continue
        case_dir = raw_root / row["region"] / row["case_id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        links = {
            "ct.mha": Path(row["selected_ct_target_path"]),
            "cbct.mha": Path(row["cbct_path"]),
            "mask.mha": Path(row["mask_path"]),
        }
        for name, src in links.items():
            dst = case_dir / name
            if dst.exists() or dst.is_symlink():
                continue
            try:
                dst.symlink_to(src)
            except OSError:
                import shutil

                shutil.copy2(src, dst)
        if row["impact_transform_path"]:
            target = case_dir / "IMPACT.itk.txt"
            if not target.exists():
                target.symlink_to(Path(row["impact_transform_path"]))
        if row["elastix_transform_path"]:
            target = case_dir / "elastic.itk.txt"
            if not target.exists():
                target.symlink_to(Path(row["elastix_transform_path"]))
        if row["used_identity_transform"] == "true":
            (case_dir / "IMPACT.itk.txt").write_text(IDENTITY_TRANSFORM)
            (case_dir / "elastic.itk.txt").write_text(IDENTITY_TRANSFORM)


def _write_reports(output_root: Path, rows: list[dict[str, str]], report: dict[str, object]) -> None:
    reports = output_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "training_target_resolution_report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    lines = [
        "# Public Retrain Target Resolution Report",
        "",
        "This report belongs to `BreizhCT-public-retrain`, not official checkpoint reproduction.",
        "",
        f"- total cases: `{len(rows)}`",
        f"- included cases: `{report['included_cases']}`",
        f"- run_name: `{report['run_name']}`",
        "",
        "## Target Types",
        "",
    ]
    for target_type, count in sorted(report["target_type_counts"].items()):
        lines.append(f"- `{target_type}`: {count}")
    if report["excluded_cases"]:
        lines.extend(["", "## Exclusions", ""])
        for reason, count in sorted(report["exclusion_reasons"].items()):
            lines.append(f"- `{reason}`: {count}")
    (reports / "training_target_resolution_report.md").write_text("\n".join(lines) + "\n")


def _count_by(rows: list[dict[str, str]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = row[key] or "unresolved"
        counts[value] = counts.get(value, 0) + 1
    return counts


def resolve_training_targets(
    data_root: Path,
    output_root: Path,
    impact_registration_root: Path | None,
    elastix_registration_root: Path | None,
    allow_identity_transform: bool,
    preferred_target: str,
    region: str,
    stage_raw_data: bool = True,
) -> dict[str, object]:
    region = region.upper()
    if region not in (*REGIONS, "ALL"):
        raise SystemExit(f"--region must be HN, TH, AB, or ALL. Got: {region}")
    output_root = output_root.resolve()
    cases = discover_cases(data_root, region)
    if not cases:
        raise SystemExit(f"No public training cases found under {data_root}")
    rows = [
        _selected_row(
            case,
            impact_registration_root,
            elastix_registration_root,
            allow_identity_transform or os.environ.get("BREIZHCT_ALLOW_IDENTITY_TRANSFORM") == "1",
            preferred_target,
        )
        for case in cases
    ]
    manifest = output_root / "manifests" / "public_training_cases.csv"
    _write_manifest(manifest, rows)
    if stage_raw_data:
        _stage_raw_data(output_root, rows)
    target_counts = _count_by([row for row in rows if row["included"] == "true"], "selected_target_type")
    identity_used = target_counts.get("identity_fallback", 0) > 0
    run_name = "BreizhCT-public-retrain" + ("-identity_fallback" if identity_used else "")
    report = {
        "mode": "public_retrain",
        "method_name": "BreizhCT-public-retrain",
        "run_name": run_name,
        "data_root": str(Path(data_root).resolve()),
        "output_root": str(output_root),
        "manifest_path": str(manifest),
        "total_cases": len(rows),
        "included_cases": sum(row["included"] == "true" for row in rows),
        "excluded_cases": sum(row["included"] != "true" for row in rows),
        "target_type_counts": target_counts,
        "identity_fallback_used": identity_used,
        "exclusion_reasons": _count_by([row for row in rows if row["included"] != "true"], "exclusion_reason"),
    }
    _write_reports(output_root, rows, report)
    if any(row["exclusion_reason"] == "requires_identity_transform_but_not_allowed" for row in rows):
        raise SystemExit("One or more cases require identity fallback, but --allow_identity_transform was not set.")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, default=Path("runs/public_training"))
    parser.add_argument("--impact_registration_root", type=Path)
    parser.add_argument("--elastix_registration_root", type=Path)
    parser.add_argument("--allow_identity_transform", action="store_true")
    parser.add_argument("--preferred_target", choices=["impact", "elastix", "original"], default="impact")
    parser.add_argument("--region", choices=["HN", "TH", "AB", "ALL"], default="ALL")
    parser.add_argument("--no_stage_raw_data", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    report = resolve_training_targets(
        args.data_root,
        args.output_root,
        args.impact_registration_root,
        args.elastix_registration_root,
        args.allow_identity_transform,
        args.preferred_target,
        args.region,
        stage_raw_data=not args.no_stage_raw_data,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
