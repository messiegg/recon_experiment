from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .dataset import cases_from_split
from .io import assert_same_geometry, read_image
from .preprocessing import HU_MAX, HU_MIN
from .utils import ensure_dir, write_json


def _psnr(masked_pred: np.ndarray, masked_gt: np.ndarray) -> float:
    mse = float(np.mean((masked_pred - masked_gt) ** 2))
    if mse <= 0:
        return float("inf")
    return 20.0 * math.log10((HU_MAX - HU_MIN) / math.sqrt(mse))


def _optional_ssim(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float | None:
    try:
        from skimage.metrics import structural_similarity
    except Exception:
        return None
    values = []
    for z in range(pred.shape[0]):
        if not np.any(mask[z] > 0):
            continue
        values.append(
            float(
                structural_similarity(
                    gt[z],
                    pred[z],
                    data_range=HU_MAX - HU_MIN,
                )
            )
        )
    if not values:
        return None
    return float(np.mean(values))


def _evaluate_case(pred_path: Path, gt_path: Path, mask_path: Path, case_id: str) -> dict[str, float | str]:
    pred, pred_image = read_image(pred_path)
    gt, gt_image = read_image(gt_path)
    mask, mask_image = read_image(mask_path)
    assert_same_geometry(pred_image, gt_image, "pred", "gt")
    assert_same_geometry(pred_image, mask_image, "pred", "mask")
    valid = mask > 0
    if not np.any(valid):
        raise ValueError(f"Mask is empty for case {case_id}: {mask_path}")
    masked_pred = pred[valid].astype(np.float64)
    masked_gt = gt[valid].astype(np.float64)
    row: dict[str, float | str] = {
        "case_id": case_id,
        "mae_masked_hu": float(np.mean(np.abs(masked_pred - masked_gt))),
        "rmse_masked_hu": float(np.sqrt(np.mean((masked_pred - masked_gt) ** 2))),
        "psnr_masked_hu": _psnr(masked_pred, masked_gt),
    }
    ssim = _optional_ssim(pred, gt, valid)
    if ssim is not None:
        row["ssim_optional"] = ssim
    return row


def run_evaluate(
    *,
    pred_dir: Path,
    output_csv: Path,
    output_json: Path,
    data_root: Path | None = None,
    split_json: Path | None = None,
    split: str = "val",
    region: str = "ALL",
    file_names: tuple[str, str, str] = ("cbct.mha", "ct.mha", "mask.mha"),
    gt_dir: Path | None = None,
    mask_dir: Path | None = None,
) -> tuple[Path, Path]:
    pred_dir = Path(pred_dir)
    rows: list[dict[str, float | str]] = []
    if data_root is not None and split_json is not None:
        cases = cases_from_split(Path(data_root), Path(split_json), split=split, region=region, file_names=file_names)
        for case in cases:
            pred_path = pred_dir / f"{case.output_stem}.mha"
            if not pred_path.exists():
                raise FileNotFoundError(f"Missing prediction for case {case.case_id}: {pred_path}")
            rows.append(_evaluate_case(pred_path, case.ct_path, case.mask_path, case.case_id))
    elif gt_dir is not None and mask_dir is not None:
        for pred_path in sorted(pred_dir.glob("*.mha")) + sorted(pred_dir.glob("*.nii.gz")):
            stem = pred_path.name.replace(".nii.gz", "").replace(".mha", "")
            gt_path = Path(gt_dir) / pred_path.name
            mask_path = Path(mask_dir) / pred_path.name
            if not gt_path.exists() or not mask_path.exists():
                raise FileNotFoundError(f"Missing gt or mask for prediction {pred_path}")
            rows.append(_evaluate_case(pred_path, gt_path, mask_path, stem))
    else:
        raise ValueError("Provide either data_root+split_json or gt_dir+mask_dir")

    if not rows:
        raise ValueError(f"No predictions found in {pred_dir}")

    output_csv = Path(output_csv)
    ensure_dir(output_csv.parent)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    mae_values = np.array([float(row["mae_masked_hu"]) for row in rows], dtype=np.float64)
    rmse_values = np.array([float(row["rmse_masked_hu"]) for row in rows], dtype=np.float64)
    psnr_values = np.array([float(row["psnr_masked_hu"]) for row in rows], dtype=np.float64)
    summary = {
        "case_count": len(rows),
        "mae_masked_hu_mean": float(mae_values.mean()),
        "mae_masked_hu_std": float(mae_values.std()),
        "rmse_masked_hu_mean": float(rmse_values.mean()),
        "psnr_masked_hu_mean": float(psnr_values.mean()),
        "primary_metric": "mae_masked_hu_mean",
    }
    ssim_values = [float(row["ssim_optional"]) for row in rows if "ssim_optional" in row]
    if ssim_values:
        summary["ssim_optional_mean"] = float(np.mean(ssim_values))
    write_json(Path(output_json), summary)
    return output_csv, Path(output_json)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate ImagePasNet-style predictions in HU space.")
    parser.add_argument("--pred_dir", required=True, type=Path)
    parser.add_argument("--data_root", type=Path)
    parser.add_argument("--split_json", type=Path)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--region", default="ALL", choices=["HN", "TH", "AB", "ALL"])
    parser.add_argument("--file_names", nargs=3, default=("cbct.mha", "ct.mha", "mask.mha"))
    parser.add_argument("--gt_dir", type=Path)
    parser.add_argument("--mask_dir", type=Path)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_json", required=True, type=Path)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    output_csv, output_json = run_evaluate(
        pred_dir=args.pred_dir,
        data_root=args.data_root,
        split_json=args.split_json,
        split=args.split,
        region=args.region,
        file_names=tuple(args.file_names),
        gt_dir=args.gt_dir,
        mask_dir=args.mask_dir,
        output_csv=args.output_csv,
        output_json=args.output_json,
    )
    print(f"output_csv={output_csv}")
    print(f"output_json={output_json}")


if __name__ == "__main__":
    main()
