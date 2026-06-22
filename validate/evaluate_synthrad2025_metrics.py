#!/usr/bin/env python3
"""Unified SynthRAD2025-style image evaluation for CBCT-to-CT predictions."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Iterable, Sequence

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import uniform_filter
from scipy.signal import fftconvolve
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.util.arraycrop import crop


SYNTHRAD_DYNAMIC_RANGE = (-1024.0, 3000.0)
METRIC_NAMES = ["mae", "psnr", "ms_ssim", "ssim_2d_mean", "rmse", "me"]
DEFAULT_PREDICTION_PATTERNS = ["{case_id}.mha", "{case_id}.nii.gz", "{case_id}.nii"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one or more prediction folders with SynthRAD2025-style "
            "mask-scoped image metrics."
        )
    )
    parser.add_argument("--manifest", required=True, help="CSV with at least case_id, ct_path, and mask_path columns.")
    parser.add_argument(
        "--pred-dir",
        "--pred-dirs",
        dest="pred_dirs",
        action="append",
        nargs="+",
        required=True,
        help="Prediction directory or directories. May be repeated.",
    )
    parser.add_argument(
        "--method-name",
        dest="method_names",
        action="append",
        help="Optional method name for each prediction directory, in the same order.",
    )
    parser.add_argument("--out-csv", required=True, help="Output per-case CSV.")
    parser.add_argument("--out-summary", required=True, help="Output per-method summary CSV.")
    parser.add_argument("--case-column", default="case_id")
    parser.add_argument("--ct-column", default="ct_path")
    parser.add_argument("--cbct-column", default="cbct_path")
    parser.add_argument("--mask-column", default="mask_path")
    parser.add_argument("--region-column", default="region")
    parser.add_argument(
        "--prediction-pattern",
        action="append",
        default=None,
        help=(
            "Prediction filename pattern relative to each prediction directory. "
            "Can use {case_id}. Defaults to .mha/.nii.gz/.nii exact matches."
        ),
    )
    parser.add_argument(
        "--ignore-geometry",
        action="store_true",
        help="Only require array shape match; by default spacing, origin, and direction must match CT.",
    )
    parser.add_argument(
        "--viz-dir",
        default=None,
        help="Optional output directory for per-case CBCT/CT/sCT PNG panels.",
    )
    parser.add_argument("--viz-window-min", type=float, default=-1000.0, help="Visualization HU window minimum.")
    parser.add_argument("--viz-window-max", type=float, default=1000.0, help="Visualization HU window maximum.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress display.")
    return parser.parse_args(argv)


def flatten_pred_dirs(raw: Sequence[Sequence[str]]) -> list[Path]:
    pred_dirs = [Path(item).expanduser().resolve() for group in raw for item in group]
    if not pred_dirs:
        raise ValueError("At least one prediction directory is required.")
    return pred_dirs


def read_manifest(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"manifest does not exist: {path}")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"manifest has no rows: {path}")
    return rows


def read_image(path: Path) -> tuple[sitk.Image, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"image does not exist: {path}")
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
    return image, array


def same_tuple(a: tuple[float, ...], b: tuple[float, ...], tol: float) -> bool:
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def validate_geometry(
    moving_name: str,
    moving_image: sitk.Image,
    moving_array: np.ndarray,
    ct_image: sitk.Image,
    ct_array: np.ndarray,
    *,
    ignore_geometry: bool,
) -> None:
    if moving_array.shape != ct_array.shape:
        raise ValueError(f"{moving_name} shape {moving_array.shape} differs from CT shape {ct_array.shape}")
    if ignore_geometry:
        return
    spacing_ok = same_tuple(moving_image.GetSpacing(), ct_image.GetSpacing(), 1e-5)
    origin_ok = same_tuple(moving_image.GetOrigin(), ct_image.GetOrigin(), 1e-4)
    direction_ok = same_tuple(moving_image.GetDirection(), ct_image.GetDirection(), 1e-5)
    if spacing_ok and origin_ok and direction_ok:
        return
    raise ValueError(
        f"{moving_name} geometry differs from CT: "
        f"spacing={moving_image.GetSpacing()} vs {ct_image.GetSpacing()}, "
        f"origin={moving_image.GetOrigin()} vs {ct_image.GetOrigin()}, "
        f"direction_differs={not direction_ok}"
    )


def find_prediction(pred_dir: Path, case_id: str, patterns: Sequence[str]) -> Path | None:
    for pattern in patterns:
        candidate = pred_dir / pattern.format(case_id=case_id)
        if candidate.exists():
            return candidate
    matches: list[Path] = []
    for suffix in ("*.mha", "*.nii.gz", "*.nii"):
        matches.extend(sorted(pred_dir.rglob(f"*{case_id}*{suffix.removeprefix('*')}")))
    return matches[0] if matches else None


def method_name(pred_dir: Path, explicit_name: str | None = None) -> str:
    if explicit_name:
        return explicit_name
    return pred_dir.name or str(pred_dir)


def safe_filename(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return safe.strip("._") or "unnamed"


def binarize_mask(mask: np.ndarray) -> np.ndarray:
    mask_bin = np.where(mask > 0, 1.0, 0.0)
    if int(mask_bin.sum()) == 0:
        raise ValueError("mask has zero foreground voxels")
    return mask_bin


def masked_arrays_for_synthrad(
    ct: np.ndarray, pred: np.ndarray, mask_bin: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    low = SYNTHRAD_DYNAMIC_RANGE[0]
    gt_masked = np.where(mask_bin == 0, low, ct).astype(np.float32, copy=False)
    pred_masked = np.where(mask_bin == 0, low, pred).astype(np.float32, copy=False)
    return gt_masked, pred_masked


def synthrad_mae(gt: np.ndarray, pred: np.ndarray, mask_bin: np.ndarray) -> float:
    return float(np.sum(np.abs(gt * mask_bin - pred * mask_bin)) / mask_bin.sum())


def synthrad_me(gt: np.ndarray, pred: np.ndarray, mask_bin: np.ndarray) -> float:
    return float(np.sum((pred * mask_bin) - (gt * mask_bin)) / mask_bin.sum())


def synthrad_rmse(gt: np.ndarray, pred: np.ndarray, mask_bin: np.ndarray) -> float:
    diff = (pred - gt)[mask_bin == 1]
    return float(np.sqrt(np.mean(diff**2)))


def synthrad_psnr(gt: np.ndarray, pred: np.ndarray, mask_bin: np.ndarray) -> float:
    low, high = SYNTHRAD_DYNAMIC_RANGE
    data_range = high - low
    gt_clip = np.clip(gt, low, high)
    pred_clip = np.clip(pred, low, high)
    return float(peak_signal_noise_ratio(gt_clip[mask_bin == 1], pred_clip[mask_bin == 1], data_range=data_range))


def structural_similarity_at_scale(
    im1: np.ndarray,
    im2: np.ndarray,
    *,
    luminance_weight: float,
    contrast_weight: float,
    structure_weight: float,
    win_size: int | None = None,
    data_range: float,
    full: bool = False,
) -> float | tuple[float, np.ndarray]:
    if win_size is None:
        win_size = 7
    cov_norm = (win_size ** im1.ndim) / (win_size ** im1.ndim - 1)

    ux = uniform_filter(im1, size=win_size)
    uy = uniform_filter(im2, size=win_size)
    uxx = uniform_filter(im1 * im1, size=win_size)
    uyy = uniform_filter(im2 * im2, size=win_size)
    uxy = uniform_filter(im1 * im2, size=win_size)

    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)
    vxsqrt = np.clip(vx, a_min=0, a_max=None) ** 0.5
    vysqrt = np.clip(vy, a_min=0, a_max=None) ** 0.5

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    c3 = c2 / 2.0

    luminance = np.clip((2 * ux * uy + c1) / (ux * ux + uy * uy + c1), a_min=0, a_max=None)
    contrast = np.clip((2 * vxsqrt * vysqrt + c2) / (vx + vy + c2), a_min=0, a_max=None)
    structure = np.clip((vxy + c3) / (vxsqrt * vysqrt + c3), a_min=0, a_max=None)

    result = (luminance**luminance_weight) * (contrast**contrast_weight) * (structure**structure_weight)
    pad = (win_size - 1) // 2
    mssim = crop(result, pad).mean(dtype=np.float64)
    if full:
        return float(mssim), result
    return float(mssim)


def synthrad_ms_ssim(gt: np.ndarray, pred: np.ndarray, mask_bin: np.ndarray) -> float:
    low, high = SYNTHRAD_DYNAMIC_RANGE
    data_range = high - low
    gt_work = np.clip(gt, low, high)
    pred_work = np.clip(pred, low, high)
    gt_work = np.where(mask_bin == 0, low, gt_work)
    pred_work = np.where(mask_bin == 0, low, pred_work)

    if low < 0:
        gt_work = gt_work - low
        pred_work = pred_work - low

    scale_weights = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
    luminance_weights = scale_weights
    levels = len(scale_weights)
    downsample_filter = np.ones((2, 2, 2), dtype=np.float64) / 8.0

    target_size = 97
    pad_values = [
        (
            int(np.clip((target_size - dim) // 2, a_min=0, a_max=None)),
            int(np.clip(target_size - dim - (target_size - dim) // 2, a_min=0, a_max=None)),
        )
        for dim in gt_work.shape
    ]
    gt_work = np.pad(gt_work, pad_values, mode="edge")
    pred_work = np.pad(pred_work, pad_values, mode="edge")
    mask_work = np.pad(mask_bin, pad_values, mode="edge")

    masked_values: list[float] = []
    for level in range(levels):
        _, ssim_map = structural_similarity_at_scale(
            gt_work,
            pred_work,
            luminance_weight=float(luminance_weights[level]),
            contrast_weight=float(scale_weights[level]),
            structure_weight=float(scale_weights[level]),
            data_range=data_range,
            full=True,
        )
        pad = 3
        cropped_mask = crop(mask_work, pad).astype(bool)
        cropped_map = crop(ssim_map, pad)
        if not np.any(cropped_mask):
            raise ValueError("mask disappeared during MS-SSIM downsampling")
        masked_values.append(float(cropped_map[cropped_mask].mean(dtype=np.float64)))

        filtered = [fftconvolve(image, downsample_filter, mode="same") for image in (gt_work, pred_work)]
        gt_work, pred_work, mask_work = [image[::2, ::2, ::2] for image in [*filtered, mask_work]]

    return float(np.prod([np.clip(value, a_min=0, a_max=1) for value in masked_values]))


def ssim_2d_mean(gt: np.ndarray, pred: np.ndarray, mask_bin: np.ndarray) -> float:
    low, high = SYNTHRAD_DYNAMIC_RANGE
    data_range = high - low
    gt_clip = np.clip(gt, low, high)
    pred_clip = np.clip(pred, low, high)
    values: list[float] = []
    for idx in range(gt_clip.shape[0]):
        if np.count_nonzero(mask_bin[idx]) == 0:
            continue
        min_side = min(gt_clip[idx].shape)
        if min_side < 3:
            continue
        win_size = min(7, min_side if min_side % 2 == 1 else min_side - 1)
        values.append(
            float(
                structural_similarity(
                    gt_clip[idx],
                    pred_clip[idx],
                    data_range=data_range,
                    win_size=win_size,
                )
            )
        )
    if not values:
        return float("nan")
    return float(np.mean(values))


def compute_synthrad_image_metrics(ct: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict[str, float | int]:
    if ct.shape != pred.shape:
        raise ValueError(f"prediction shape {pred.shape} differs from CT shape {ct.shape}")
    if mask.shape != ct.shape:
        raise ValueError(f"mask shape {mask.shape} differs from CT shape {ct.shape}")

    mask_bin = binarize_mask(mask)
    gt_masked, pred_masked = masked_arrays_for_synthrad(ct, pred, mask_bin)
    return {
        "mae": synthrad_mae(gt_masked, pred_masked, mask_bin),
        "me": synthrad_me(gt_masked, pred_masked, mask_bin),
        "rmse": synthrad_rmse(gt_masked, pred_masked, mask_bin),
        "psnr": synthrad_psnr(gt_masked, pred_masked, mask_bin),
        "ms_ssim": synthrad_ms_ssim(gt_masked, pred_masked, mask_bin),
        "ssim_2d_mean": ssim_2d_mean(gt_masked, pred_masked, mask_bin),
        "foreground_voxel_count": int(mask_bin.sum()),
    }


def visual_slice_index(mask: np.ndarray) -> int:
    foreground = np.argwhere(mask > 0)
    if foreground.size == 0:
        return int(mask.shape[0] // 2)
    return int(round(float(np.median(foreground[:, 0]))))


def window_for_display(array: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    if vmax <= vmin:
        raise ValueError(f"visualization window max must be greater than min, got {vmin}..{vmax}")
    return np.clip(array, vmin, vmax)


def write_visualization_panel(
    *,
    output_path: Path,
    case_id: str,
    method: str,
    cbct: np.ndarray,
    ct: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    window_min: float,
    window_max: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    slice_idx = visual_slice_index(mask)
    panels = [
        ("CBCT", cbct[slice_idx]),
        ("CT", ct[slice_idx]),
        ("sCT", pred[slice_idx]),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for axis, (title, image) in zip(axes, panels):
        axis.imshow(window_for_display(image, window_min, window_max), cmap="gray", vmin=window_min, vmax=window_max)
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(f"{case_id} | {method} | z={slice_idx}")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def progress_iter(rows: Iterable[dict[str, str]], *, enabled: bool) -> Iterable[dict[str, str]]:
    if not enabled:
        return rows
    try:
        from tqdm import tqdm
    except Exception:
        return rows
    return tqdm(rows, desc="Evaluate cases")


def numeric_values(rows: Sequence[dict[str, object]], metric: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(metric)
        if value in ("", None):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isnan(number):
            continue
        values.append(number)
    return values


def summarize(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["method"])].append(row)

    summary_rows: list[dict[str, object]] = []
    for method, method_rows in sorted(grouped.items()):
        ok_rows = [row for row in method_rows if not row.get("error")]
        out: dict[str, object] = {
            "method": method,
            "n_cases": len(ok_rows),
            "errors": sum(1 for row in method_rows if row.get("error")),
            "foreground_voxel_count_sum": int(
                sum(int(row.get("foreground_voxel_count") or 0) for row in ok_rows)
            ),
        }
        for metric in METRIC_NAMES:
            values = numeric_values(ok_rows, metric)
            out[f"{metric}_mean"] = float(mean(values)) if values else ""
            if len(values) >= 2 and all(math.isfinite(value) for value in values):
                out[f"{metric}_std"] = float(stdev(values))
            else:
                out[f"{metric}_std"] = ""
        summary_rows.append(out)
    return summary_rows


def write_csv(path: Path, rows: Sequence[dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = Path(args.manifest).expanduser()
    pred_dirs = flatten_pred_dirs(args.pred_dirs)
    method_names = args.method_names or []
    if method_names and len(method_names) != len(pred_dirs):
        raise ValueError("--method-name count must match prediction directory count")
    for pred_dir in pred_dirs:
        if not pred_dir.exists():
            raise FileNotFoundError(f"prediction directory does not exist: {pred_dir}")

    rows = read_manifest(manifest)
    patterns = args.prediction_pattern or DEFAULT_PREDICTION_PATTERNS
    viz_dir = Path(args.viz_dir).expanduser() if args.viz_dir else None
    output_rows: list[dict[str, object]] = []
    for row in progress_iter(rows, enabled=not args.no_progress):
        case_id = row.get(args.case_column)
        if not case_id:
            raise ValueError(f"manifest row is missing case column {args.case_column!r}")
        ct_path = Path(row[args.ct_column]).expanduser()
        mask_path = Path(row[args.mask_column]).expanduser()
        ct_image, ct = read_image(ct_path)
        mask_image, mask = read_image(mask_path)
        validate_geometry("mask", mask_image, mask, ct_image, ct, ignore_geometry=args.ignore_geometry)

        cbct_value = row.get(args.cbct_column, "") if viz_dir else ""
        cbct_path = Path(cbct_value).expanduser() if cbct_value else None
        cbct: np.ndarray | None = None
        cbct_error: Exception | None = None
        if viz_dir:
            try:
                if not cbct_path:
                    raise ValueError(f"manifest row is missing CBCT column {args.cbct_column!r}")
                cbct_image, cbct = read_image(cbct_path)
                validate_geometry("CBCT", cbct_image, cbct, ct_image, ct, ignore_geometry=args.ignore_geometry)
            except Exception as exc:
                cbct_error = exc

        for idx, pred_dir in enumerate(pred_dirs):
            method = method_name(pred_dir, method_names[idx] if method_names else None)
            pred_path = find_prediction(pred_dir, case_id, patterns)
            visualization_path = (
                viz_dir / safe_filename(method) / f"{safe_filename(case_id)}.png" if viz_dir else None
            )
            base: dict[str, object] = {
                "method": method,
                "case_id": case_id,
                "region": row.get(args.region_column, ""),
                "cbct_path": str(cbct_path or ""),
                "ct_path": str(ct_path),
                "mask_path": str(mask_path),
                "prediction_path": str(pred_path or ""),
                "visualization_path": str(visualization_path or ""),
                "error": "",
            }
            try:
                if pred_path is None:
                    raise FileNotFoundError(f"prediction missing for case {case_id} in {pred_dir}")
                pred_image, pred = read_image(pred_path)
                validate_geometry(
                    "prediction",
                    pred_image,
                    pred,
                    ct_image,
                    ct,
                    ignore_geometry=args.ignore_geometry,
                )
                base.update(compute_synthrad_image_metrics(ct, pred, mask))
                if viz_dir:
                    if cbct_error is not None:
                        raise cbct_error
                    if cbct is None or visualization_path is None:
                        raise RuntimeError("visualization requested but CBCT image was not loaded")
                    write_visualization_panel(
                        output_path=visualization_path,
                        case_id=case_id,
                        method=method,
                        cbct=cbct,
                        ct=ct,
                        pred=pred,
                        mask=mask,
                        window_min=args.viz_window_min,
                        window_max=args.viz_window_max,
                    )
            except Exception as exc:
                base.update({metric: "" for metric in METRIC_NAMES})
                base["foreground_voxel_count"] = ""
                base["error"] = str(exc)
            output_rows.append(base)

    per_case_fields = [
        "method",
        "case_id",
        "region",
        "cbct_path",
        "ct_path",
        "mask_path",
        "prediction_path",
        "visualization_path",
        "mae",
        "psnr",
        "ms_ssim",
        "ssim_2d_mean",
        "rmse",
        "me",
        "foreground_voxel_count",
        "error",
    ]
    summary_fields = [
        "method",
        "n_cases",
        "mae_mean",
        "mae_std",
        "psnr_mean",
        "psnr_std",
        "ms_ssim_mean",
        "ms_ssim_std",
        "ssim_2d_mean_mean",
        "ssim_2d_mean_std",
        "rmse_mean",
        "rmse_std",
        "me_mean",
        "me_std",
        "foreground_voxel_count_sum",
        "errors",
    ]
    write_csv(Path(args.out_csv).expanduser(), output_rows, per_case_fields)
    write_csv(Path(args.out_summary).expanduser(), summarize(output_rows), summary_fields)

    errors = sum(1 for row in output_rows if row.get("error"))
    if errors:
        raise RuntimeError(f"evaluation completed with {errors} per-case errors")


if __name__ == "__main__":
    main()
