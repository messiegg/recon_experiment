from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import CaseRecord, discover_cases, read_case, read_image, select_cases_by_ids
from .preprocessing import (
    HU_MIN,
    apply_mask_outside_air_hu,
    clip_hu,
    normalize,
    normalized_air,
)
from .utils import read_json


PATCH_SIZE_BY_REGION = {
    "HN": (56, 192, 192),
    "TH": (40, 224, 224),
    "AB": (40, 224, 224),
    "ALL": (48, 192, 160),
}


@dataclass
class VolumeSample:
    cbct: np.ndarray
    ct: np.ndarray
    mask: np.ndarray
    case_id: str


def default_patch_size(region: str) -> tuple[int, int, int]:
    return PATCH_SIZE_BY_REGION.get(region.upper(), PATCH_SIZE_BY_REGION["ALL"])


def _crop_pad(
    array: np.ndarray,
    center: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    pad_value: float,
) -> np.ndarray:
    output = np.full(patch_size, pad_value, dtype=array.dtype)
    src_slices = []
    dst_slices = []
    for dim, patch in enumerate(patch_size):
        start = int(center[dim]) - patch // 2
        end = start + patch
        src_start = max(start, 0)
        src_end = min(end, array.shape[dim])
        dst_start = src_start - start
        dst_end = dst_start + (src_end - src_start)
        src_slices.append(slice(src_start, src_end))
        dst_slices.append(slice(dst_start, dst_end))
    output[tuple(dst_slices)] = array[tuple(src_slices)]
    return output


def load_volume_sample(
    case: CaseRecord,
    stats: dict[str, float],
    mask_outside_mode: str = "air",
) -> VolumeSample:
    cbct, ct, mask, _ = read_case(case)
    cbct = clip_hu(cbct)
    ct = clip_hu(ct)
    if mask_outside_mode == "air":
        cbct = apply_mask_outside_air_hu(cbct, mask)
    elif mask_outside_mode == "keep":
        pass
    else:
        raise ValueError(f"Unsupported mask_outside_mode={mask_outside_mode}; expected air or keep")
    cbct_norm = normalize(cbct, stats["cbct_mean"], stats["cbct_std"])
    ct_norm = normalize(ct, stats["ct_mean"], stats["ct_std"])
    return VolumeSample(
        cbct=cbct_norm.astype(np.float32),
        ct=ct_norm.astype(np.float32),
        mask=(mask > 0).astype(np.float32),
        case_id=case.case_id,
    )


class PatchDataset(Dataset):
    def __init__(
        self,
        cases: list[CaseRecord],
        stats: dict[str, float],
        patch_size: tuple[int, int, int],
        samples_per_epoch: int,
        foreground_prob: float = 0.8,
        seed: int = 42,
        augment: bool = False,
        mask_outside_mode: str = "air",
        max_cached_cases: int = 2,
    ) -> None:
        self.cases = cases
        self.stats = stats
        self.patch_size = tuple(int(v) for v in patch_size)
        self.samples_per_epoch = int(samples_per_epoch)
        self.foreground_prob = float(foreground_prob)
        self.seed = int(seed)
        self.epoch = 0
        self.augment = bool(augment)
        self.mask_outside_mode = mask_outside_mode
        self.max_cached_cases = int(max_cached_cases)
        self._cache: dict[str, VolumeSample] = {}
        self.cbct_air = normalized_air(stats["cbct_mean"], stats["cbct_std"])
        self.ct_air = normalized_air(stats["ct_mean"], stats["ct_std"])

        non_empty_cases = []
        for case in cases:
            mask, _ = read_image(case.mask_path)
            if np.any(mask > 0):
                non_empty_cases.append(case)
            else:
                warnings.warn(f"Skipping case with empty mask: {case.case_id}", RuntimeWarning)
        if not non_empty_cases:
            raise ValueError("All training cases have empty masks")
        self.cases = non_empty_cases

    def _load(self, case: CaseRecord) -> VolumeSample:
        sample = self._cache.get(case.case_id)
        if sample is None:
            sample = load_volume_sample(case, self.stats, self.mask_outside_mode)
            if self.max_cached_cases > 0:
                if len(self._cache) >= self.max_cached_cases:
                    oldest = next(iter(self._cache))
                    self._cache.pop(oldest, None)
                self._cache[case.case_id] = sample
        return sample

    def __len__(self) -> int:
        return self.samples_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _choose_center(self, sample: VolumeSample, rng: np.random.Generator) -> tuple[int, int, int]:
        if rng.random() < self.foreground_prob and np.any(sample.mask > 0):
            coords = np.argwhere(sample.mask > 0)
            return tuple(int(v) for v in coords[int(rng.integers(0, len(coords)))])
        return tuple(int(rng.integers(0, dim)) for dim in sample.mask.shape)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(index)]))
        case = self.cases[int(rng.integers(0, len(self.cases)))]
        sample = self._load(case)
        center = self._choose_center(sample, rng)
        cbct = _crop_pad(sample.cbct, center, self.patch_size, self.cbct_air)
        ct = _crop_pad(sample.ct, center, self.patch_size, self.ct_air)
        mask = _crop_pad(sample.mask, center, self.patch_size, 0.0)

        if self.augment:
            if rng.random() < 0.5:
                cbct = np.flip(cbct, axis=2)
                ct = np.flip(ct, axis=2)
                mask = np.flip(mask, axis=2)
            if rng.random() < 0.5:
                cbct = np.flip(cbct, axis=1)
                ct = np.flip(ct, axis=1)
                mask = np.flip(mask, axis=1)

        return {
            "cbct": torch.from_numpy(cbct.copy()[None]),
            "ct": torch.from_numpy(ct.copy()[None]),
            "mask": torch.from_numpy(mask.copy()[None]),
            "case_id": sample.case_id,
        }


def cases_from_split(
    data_root: Path,
    split_json: Path,
    split: str,
    region: str = "ALL",
    file_names: tuple[str, str, str] = ("cbct.mha", "ct.mha", "mask.mha"),
) -> list[CaseRecord]:
    all_cases = discover_cases(data_root, region=region, file_names=file_names)
    split_data = read_json(split_json)
    key = f"{split}_cases"
    if key not in split_data:
        raise KeyError(f"{split_json} does not contain {key}")
    return select_cases_by_ids(all_cases, split_data[key])
