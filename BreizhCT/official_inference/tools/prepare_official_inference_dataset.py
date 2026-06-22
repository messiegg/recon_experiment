#!/usr/bin/env python3
"""Stage SynthRAD2025 Task 2 cases into the official BreizhCT inference layout."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


REGIONS = ("AB", "TH", "HN")
MANIFEST_FIELDS = [
    "case_id",
    "region",
    "cbct_source_path",
    "mask_source_path",
    "staged_cbct_path",
    "staged_mask_path",
    "size_z",
    "size_y",
    "size_x",
    "spacing_z",
    "spacing_y",
    "spacing_x",
    "geometry_ok",
    "included",
    "exclusion_reason",
]


@dataclass(frozen=True)
class SourceCase:
    case_id: str
    region: str
    case_dir: Path
    cbct_path: Path
    mask_path: Path | None


def _import_sitk():
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise SystemExit("SimpleITK is required to verify MHA geometry for official inference staging.") from exc
    return sitk


def _bool(value: bool) -> str:
    return "true" if value else "false"


def _find_image(case_dir: Path, names: Iterable[str]) -> Path | None:
    wanted = {name.lower() for name in names}
    for path in case_dir.iterdir():
        if path.is_file() and path.name.lower() in wanted:
            return path
    return None


def _case_manifest_filter(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "case_id" not in reader.fieldnames:
            raise SystemExit(f"case_manifest must contain a case_id column: {path}")
        return {row["case_id"] for row in reader if row.get("case_id")}


def _region_from_path(data_root: Path, case_dir: Path) -> str | None:
    try:
        parts = case_dir.relative_to(data_root).parts
    except ValueError:
        parts = case_dir.parts
    for part in parts[:-1]:
        upper = part.upper()
        if upper in REGIONS:
            return upper
    return None


def discover_cases(data_root: Path, region: str, case_manifest: Path | None = None) -> list[SourceCase]:
    data_root = data_root.resolve()
    allowed = _case_manifest_filter(case_manifest)
    candidates: list[SourceCase] = []
    for case_dir in sorted(path for path in data_root.rglob("*") if path.is_dir()):
        if case_dir.name.startswith(".") or case_dir.name == "overviews":
            continue
        cbct = _find_image(case_dir, ("cbct.mha", "CBCT.mha"))
        if cbct is None:
            continue
        case_id = case_dir.name
        if allowed is not None and case_id not in allowed:
            continue
        path_region = _region_from_path(data_root, case_dir)
        if path_region is None:
            if region == "ALL":
                raise SystemExit(
                    f"Cannot infer region for {case_dir}; pass --region HN, TH, or AB when paths do not contain a region layer."
                )
            path_region = region
        elif region != "ALL" and path_region != region:
            continue
        mask = _find_image(case_dir, ("mask.mha", "MASK.mha"))
        candidates.append(SourceCase(case_id=case_id, region=path_region, case_dir=case_dir, cbct_path=cbct, mask_path=mask))
    return candidates


def _geometry_row(cbct_path: Path, mask_path: Path | None) -> tuple[bool, dict[str, str]]:
    sitk = _import_sitk()
    cbct = sitk.ReadImage(str(cbct_path))
    size = cbct.GetSize()
    spacing = cbct.GetSpacing()
    row = {
        "size_z": str(size[2]),
        "size_y": str(size[1]),
        "size_x": str(size[0]),
        "spacing_z": str(spacing[2]),
        "spacing_y": str(spacing[1]),
        "spacing_x": str(spacing[0]),
    }
    if mask_path is None:
        return False, row
    mask = sitk.ReadImage(str(mask_path))
    geometry_ok = (
        cbct.GetSize() == mask.GetSize()
        and tuple(cbct.GetSpacing()) == tuple(mask.GetSpacing())
        and tuple(cbct.GetOrigin()) == tuple(mask.GetOrigin())
        and tuple(cbct.GetDirection()) == tuple(mask.GetDirection())
    )
    return geometry_ok, row


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_reports(output_root: Path, report: dict[str, object]) -> None:
    reports_dir = output_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "official_inference_dataset_report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    lines = [
        "# Official Inference Dataset Report",
        "",
        f"- data_root: `{report['data_root']}`",
        f"- output_root: `{report['output_root']}`",
        f"- requested_region: `{report['requested_region']}`",
        f"- total_cases_seen: `{report['total_cases_seen']}`",
        f"- included_cases: `{report['included_cases']}`",
        f"- excluded_cases: `{report['excluded_cases']}`",
        "",
        "This staging contains only `CBCT.mha` and `MASK.mha`; CT is intentionally not copied for official checkpoint inference.",
    ]
    if report["exclusion_reasons"]:
        lines.extend(["", "## Exclusions", ""])
        for reason, count in sorted(report["exclusion_reasons"].items()):
            lines.append(f"- `{reason}`: {count}")
    (reports_dir / "official_inference_dataset_report.md").write_text("\n".join(lines) + "\n")


def prepare_official_dataset(
    data_root: Path,
    output_root: Path,
    region: str,
    case_manifest: Path | None,
    overwrite: bool,
    allow_missing_mask: bool,
) -> dict[str, object]:
    region = region.upper()
    if region not in (*REGIONS, "ALL"):
        raise SystemExit(f"--region must be one of HN, TH, AB, ALL. Got: {region}")

    output_root = output_root.resolve()
    cases = discover_cases(data_root, region, case_manifest)
    if not cases:
        raise SystemExit(f"No cases with CBCT.mha/cbct.mha found under {data_root}")

    rows: list[dict[str, str]] = []
    exclusion_reasons: dict[str, int] = {}
    for case in cases:
        staged_dir = output_root / "Dataset" / case.region / case.case_id
        staged_cbct = staged_dir / "CBCT.mha"
        staged_mask = staged_dir / "MASK.mha"
        if staged_dir.exists() and not overwrite and (staged_cbct.exists() or staged_mask.exists()):
            raise SystemExit(f"Refusing to overwrite existing staged case without --overwrite: {staged_dir}")
        geometry_ok, geometry_fields = _geometry_row(case.cbct_path, case.mask_path)
        included = True
        reason = ""
        if case.mask_path is None:
            included = False
            reason = "missing_mask"
        elif not geometry_ok:
            included = False
            reason = "cbct_mask_geometry_mismatch"

        if not included:
            exclusion_reasons[reason] = exclusion_reasons.get(reason, 0) + 1
            if reason == "missing_mask" and not allow_missing_mask:
                rows.append(
                    {
                        "case_id": case.case_id,
                        "region": case.region,
                        "cbct_source_path": str(case.cbct_path),
                        "mask_source_path": "",
                        "staged_cbct_path": "",
                        "staged_mask_path": "",
                        **geometry_fields,
                        "geometry_ok": _bool(geometry_ok),
                        "included": "false",
                        "exclusion_reason": reason,
                    }
                )
                _write_csv(output_root / "manifests" / "official_inference_cases.csv", rows)
                raise SystemExit(f"Missing MASK.mha for {case.case_id}; use --allow_missing_mask to skip it.")
        if included:
            staged_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(case.cbct_path, staged_cbct)
            assert case.mask_path is not None
            shutil.copy2(case.mask_path, staged_mask)
        rows.append(
            {
                "case_id": case.case_id,
                "region": case.region,
                "cbct_source_path": str(case.cbct_path),
                "mask_source_path": str(case.mask_path or ""),
                "staged_cbct_path": str(staged_cbct if included else ""),
                "staged_mask_path": str(staged_mask if included else ""),
                **geometry_fields,
                "geometry_ok": _bool(geometry_ok),
                "included": _bool(included),
                "exclusion_reason": reason,
            }
        )

    manifest_path = output_root / "manifests" / "official_inference_cases.csv"
    _write_csv(manifest_path, rows)
    included_cases = sum(row["included"] == "true" for row in rows)
    report = {
        "data_root": str(Path(data_root).resolve()),
        "output_root": str(output_root),
        "requested_region": region,
        "manifest_path": str(manifest_path),
        "total_cases_seen": len(rows),
        "included_cases": included_cases,
        "excluded_cases": len(rows) - included_cases,
        "exclusion_reasons": exclusion_reasons,
    }
    _write_reports(output_root, report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, default=Path("runs/official_inference"))
    parser.add_argument("--region", choices=["HN", "TH", "AB", "ALL"], required=True)
    parser.add_argument("--case_manifest", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow_missing_mask", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    report = prepare_official_dataset(
        data_root=args.data_root,
        output_root=args.output_root,
        region=args.region,
        case_manifest=args.case_manifest,
        overwrite=args.overwrite,
        allow_missing_mask=args.allow_missing_mask,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
