from __future__ import annotations

from pathlib import Path

import numpy as np

from .io import CaseRecord, read_case
from .utils import write_json

HU_MIN = -1024.0
HU_MAX = 3071.0
EPS = 1e-8


def clip_hu(x: np.ndarray, hu_min: float = HU_MIN, hu_max: float = HU_MAX) -> np.ndarray:
    return np.clip(x.astype(np.float32), hu_min, hu_max)


def normalize(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (x.astype(np.float32) - float(mean)) / max(float(std), EPS)


def denormalize_ct(x: np.ndarray, ct_mean: float, ct_std: float) -> np.ndarray:
    return clip_hu(x.astype(np.float32) * float(ct_std) + float(ct_mean))


def normalized_air(mean: float, std: float) -> float:
    return float((HU_MIN - float(mean)) / max(float(std), EPS))


def apply_mask_outside_air_hu(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = x.copy()
    out[mask <= 0] = HU_MIN
    return out


def compute_dataset_stats(
    cases: list[CaseRecord],
    output_path: Path,
    stats_scope: str = "mask",
) -> dict[str, float | int | str]:
    cbct_values: list[np.ndarray] = []
    ct_values: list[np.ndarray] = []
    used_cases = 0
    skipped_empty_masks: list[str] = []

    for case in cases:
        cbct, ct, mask, _ = read_case(case)
        cbct = clip_hu(cbct)
        ct = clip_hu(ct)
        if stats_scope == "mask":
            valid = mask > 0
        elif stats_scope == "full":
            valid = np.ones_like(mask, dtype=bool)
        else:
            raise ValueError(f"Unsupported stats_scope={stats_scope}; expected mask or full")
        if not np.any(valid):
            skipped_empty_masks.append(case.case_id)
            continue
        cbct_values.append(cbct[valid].astype(np.float64))
        ct_values.append(ct[valid].astype(np.float64))
        used_cases += 1

    if used_cases == 0:
        raise ValueError("No non-empty cases available for dataset statistics")

    cbct_all = np.concatenate(cbct_values)
    ct_all = np.concatenate(ct_values)
    stats = {
        "cbct_mean": float(cbct_all.mean()),
        "cbct_std": float(max(cbct_all.std(), EPS)),
        "ct_mean": float(ct_all.mean()),
        "ct_std": float(max(ct_all.std(), EPS)),
        "hu_min": HU_MIN,
        "hu_max": HU_MAX,
        "stats_scope": stats_scope,
        "case_count": used_cases,
        "skipped_empty_mask_cases": skipped_empty_masks,
    }
    write_json(output_path, stats)
    return stats
