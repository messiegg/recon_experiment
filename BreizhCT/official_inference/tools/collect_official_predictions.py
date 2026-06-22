#!/usr/bin/env python3
"""Collect raw KonfAI official predictions into the unified validation manifest layout."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


METHOD_NAME = "BreizhCT-official-checkpoint-inference"
SOURCE = "official_weights"


def _try_import_sitk():
    try:
        import SimpleITK as sitk
    except ImportError:
        return None
    return sitk


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return [row for row in csv.DictReader(f) if row.get("included") == "true"]


def _find_prediction(case_id: str, search_roots: list[Path]) -> Path | None:
    names = [f"{case_id}.mha", f"{case_id}.nii.gz", "sCT.mha", "sCT.nii.gz"]
    for root in search_roots:
        if not root.exists():
            continue
        direct = [root / name for name in names]
        for candidate in direct:
            if candidate.is_file() and (candidate.name.startswith(case_id) or candidate.name.startswith("sCT")):
                return candidate
        for candidate in root.rglob("*"):
            if not candidate.is_file():
                continue
            if candidate.name in names and (case_id in str(candidate.parent) or candidate.name.startswith(case_id)):
                return candidate
    return None


def _copy_or_convert(src: Path, dst: Path, cbct_path: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    sitk = _try_import_sitk()
    if src.suffix == ".mha":
        shutil.copy2(src, dst)
    else:
        if sitk is None:
            raise SystemExit(f"SimpleITK is required to convert {src} to MHA.")
        image = sitk.ReadImage(str(src))
        cbct = sitk.ReadImage(str(cbct_path))
        image.CopyInformation(cbct)
        sitk.WriteImage(image, str(dst))
    if sitk is None:
        return False
    pred = sitk.ReadImage(str(dst))
    cbct = sitk.ReadImage(str(cbct_path))
    return (
        pred.GetSize() == cbct.GetSize()
        and tuple(pred.GetSpacing()) == tuple(cbct.GetSpacing())
        and tuple(pred.GetOrigin()) == tuple(cbct.GetOrigin())
        and tuple(pred.GetDirection()) == tuple(cbct.GetDirection())
    )


def collect_predictions(staged_root: Path, konfai_output_dir: Path | None = None) -> dict[str, object]:
    staged_root = staged_root.resolve()
    manifest_path = staged_root / "manifests" / "official_inference_cases.csv"
    rows = _read_manifest(manifest_path)
    search_roots = []
    if konfai_output_dir is not None:
        search_roots.append(konfai_output_dir.resolve())
    search_roots.extend([staged_root / "Predictions", staged_root / "Predictions" / "Out" / "Dataset"])
    out_root = staged_root / "predictions" / METHOD_NAME
    validate_manifest = staged_root / "manifests" / "official_inference_predictions_for_validate.csv"
    validate_rows: list[dict[str, str]] = []
    missing: list[str] = []
    geometry_mismatches: list[str] = []
    for row in rows:
        case_id = row["case_id"]
        region = row["region"]
        found = _find_prediction(case_id, search_roots)
        if found is None:
            missing.append(case_id)
            continue
        dst = out_root / region / f"{case_id}.mha"
        geometry_ok = _copy_or_convert(found, dst, Path(row["staged_cbct_path"]))
        if not geometry_ok:
            geometry_mismatches.append(case_id)
        validate_rows.append(
            {
                "case_id": case_id,
                "region": region,
                "cbct_path": row["staged_cbct_path"],
                "mask_path": row["staged_mask_path"],
                "prediction_path": str(dst),
                "method_name": METHOD_NAME,
                "source": SOURCE,
            }
        )
    validate_manifest.parent.mkdir(parents=True, exist_ok=True)
    with validate_manifest.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case_id", "region", "cbct_path", "mask_path", "prediction_path", "method_name", "source"],
        )
        writer.writeheader()
        writer.writerows(validate_rows)
    report = {
        "staged_root": str(staged_root),
        "method_name": METHOD_NAME,
        "source": SOURCE,
        "collected_predictions": len(validate_rows),
        "missing_predictions": missing,
        "geometry_mismatches": geometry_mismatches,
        "validate_manifest": str(validate_manifest),
    }
    report_path = staged_root / "reports" / "prediction_collection_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged_root", type=Path, default=Path("runs/official_inference"))
    parser.add_argument("--konfai_output_dir", type=Path)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    print(json.dumps(collect_predictions(args.staged_root, args.konfai_output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
