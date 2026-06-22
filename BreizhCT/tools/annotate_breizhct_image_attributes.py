from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


CT_MIN = -1024.0
CT_MAX = 3071.0


def _array_string(value: float) -> str:
    return np.array2string(np.asarray([float(value)], dtype=np.float32), separator=" ")


def build_normalization_metadata(values: np.ndarray, v_min: float, v_max: float) -> dict[str, str]:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        values = np.asarray([v_min], dtype=np.float32)
    clipped = np.clip(values, v_min, v_max)
    image_std = float(np.std(clipped))
    if image_std <= 0:
        image_std = 1e-6
    return {
        "Min_0": _array_string(v_min),
        "Max_0": _array_string(v_max),
        "ImageMin_0": str(float(np.min(clipped))),
        "ImageMax_0": str(float(np.max(clipped))),
        "ImageMean_0": str(float(np.mean(clipped))),
        "ImageStd_0": str(image_std),
    }


def annotate_ct_target(path: Path, mask_path: Path | None = None) -> None:
    import SimpleITK as sitk

    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image).astype(np.float32)
    valid = array
    if mask_path is not None and mask_path.is_file():
        mask = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path))) > 0
        if mask.shape == array.shape and np.any(mask):
            valid = array[mask]
    valid_hu = (valid + 1.0) * 0.5 * (CT_MAX - CT_MIN) + CT_MIN
    for key, value in build_normalization_metadata(valid_hu, CT_MIN, CT_MAX).items():
        image.SetMetaData(key, value)
    sitk.WriteImage(image, str(path))


def annotate_dataset(dataset_root: Path) -> int:
    count = 0
    for case_dir in sorted(path for path in dataset_root.glob("*/*") if path.is_dir()):
        mask_path = case_dir / "MASK.mha"
        for image_name in ("CT.mha", "CT_ELASTIX.mha"):
            image_path = case_dir / image_name
            if not image_path.is_file():
                continue
            annotate_ct_target(image_path, mask_path)
            count += 1
    return count


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Add BreizhCT/KonfAI image normalization metadata to CT targets.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    count = annotate_dataset(args.dataset_root)
    print(f"annotated_images={count}")


if __name__ == "__main__":
    main()
