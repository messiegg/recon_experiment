from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import SimpleITK as sitk

from .utils import safe_case_id


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    region: str
    case_dir: Path
    cbct_path: Path
    ct_path: Path
    mask_path: Path

    @property
    def output_stem(self) -> str:
        return safe_case_id(self.case_id)


def _has_case_files(case_dir: Path, file_names: tuple[str, str, str]) -> bool:
    return all((case_dir / name).is_file() for name in file_names)


def _case_record(case_dir: Path, region: str, data_root: Path, file_names: tuple[str, str, str]) -> CaseRecord:
    cbct_name, ct_name, mask_name = file_names
    rel = case_dir.relative_to(data_root)
    case_id = rel.as_posix()
    return CaseRecord(
        case_id=case_id,
        region=region,
        case_dir=case_dir,
        cbct_path=case_dir / cbct_name,
        ct_path=case_dir / ct_name,
        mask_path=case_dir / mask_name,
    )


def discover_cases(
    data_root: Path,
    region: str = "ALL",
    file_names: tuple[str, str, str] = ("cbct.mha", "ct.mha", "mask.mha"),
) -> list[CaseRecord]:
    data_root = Path(data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"data_root does not exist: {data_root}")
    region = region.upper()
    allowed_regions = {"HN", "TH", "AB"}
    records: list[CaseRecord] = []

    has_region_dirs = any((data_root / r).is_dir() for r in allowed_regions)
    if has_region_dirs:
        selected = sorted(allowed_regions if region == "ALL" else {region})
        unknown = [r for r in selected if r not in allowed_regions]
        if unknown:
            raise ValueError(f"Unsupported region {unknown}; expected HN, TH, AB, or ALL")
        for reg in selected:
            region_root = data_root / reg
            if not region_root.is_dir():
                continue
            for case_dir in sorted(p for p in region_root.iterdir() if p.is_dir()):
                if _has_case_files(case_dir, file_names):
                    records.append(_case_record(case_dir, reg, data_root, file_names))
    else:
        if region not in {"ALL", "HN", "TH", "AB"}:
            raise ValueError(f"Unsupported region {region}; expected HN, TH, AB, or ALL")
        for case_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
            if _has_case_files(case_dir, file_names):
                records.append(_case_record(case_dir, "ALL", data_root, file_names))

    if not records:
        cbct_name, ct_name, mask_name = file_names
        raise FileNotFoundError(
            f"No complete cases found under {data_root} for region={region}. "
            f"Expected files: {cbct_name}, {ct_name}, {mask_name}"
        )
    return records


def index_cases(cases: Iterable[CaseRecord]) -> dict[str, CaseRecord]:
    return {case.case_id: case for case in cases}


def select_cases_by_ids(cases: Iterable[CaseRecord], case_ids: Iterable[str]) -> list[CaseRecord]:
    case_map = index_cases(cases)
    selected: list[CaseRecord] = []
    missing: list[str] = []
    for case_id in case_ids:
        case = case_map.get(case_id)
        if case is None:
            missing.append(case_id)
        else:
            selected.append(case)
    if missing:
        raise FileNotFoundError(f"Cases from split not found in data_root: {missing}")
    return selected


def read_image(path: Path) -> tuple[np.ndarray, sitk.Image]:
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image).astype(np.float32)
    return array, image


def write_image_like(path: Path, array_zyx: np.ndarray, reference: sitk.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(array_zyx.astype(np.float32))
    image.CopyInformation(reference)
    sitk.WriteImage(image, str(path))


def assert_same_geometry(a: sitk.Image, b: sitk.Image, label_a: str, label_b: str) -> None:
    if a.GetSize() != b.GetSize():
        raise ValueError(f"Image size mismatch: {label_a}={a.GetSize()} {label_b}={b.GetSize()}")
    if a.GetSpacing() != b.GetSpacing():
        raise ValueError(f"Image spacing mismatch: {label_a}={a.GetSpacing()} {label_b}={b.GetSpacing()}")
    if a.GetOrigin() != b.GetOrigin():
        raise ValueError(f"Image origin mismatch: {label_a}={a.GetOrigin()} {label_b}={b.GetOrigin()}")
    if a.GetDirection() != b.GetDirection():
        raise ValueError(f"Image direction mismatch: {label_a}={a.GetDirection()} {label_b}={b.GetDirection()}")


def read_case(case: CaseRecord) -> tuple[np.ndarray, np.ndarray, np.ndarray, sitk.Image]:
    for path in (case.cbct_path, case.ct_path, case.mask_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing file for case {case.case_id}: {path}")
    cbct, cbct_image = read_image(case.cbct_path)
    ct, ct_image = read_image(case.ct_path)
    mask, mask_image = read_image(case.mask_path)
    assert_same_geometry(cbct_image, ct_image, "cbct", "ct")
    assert_same_geometry(cbct_image, mask_image, "cbct", "mask")
    return cbct, ct, (mask > 0).astype(np.float32), cbct_image
