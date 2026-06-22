from __future__ import annotations

import argparse
from pathlib import Path

from .dataset import cases_from_split
from .inference import run_inference
from .utils import ensure_dir, parse_int_tuple


def run_batch_inference(
    *,
    checkpoint: Path,
    data_root: Path,
    split_json: Path,
    stats_json: Path,
    output_dir: Path,
    split: str = "val",
    region: str = "ALL",
    file_names: tuple[str, str, str] = ("cbct.mha", "ct.mha", "mask.mha"),
    patch_size: tuple[int, int, int],
    step_size: float = 0.3,
    tta: bool = False,
    weighting: str = "average",
    device: str = "cuda",
) -> list[Path]:
    output_dir = ensure_dir(Path(output_dir))
    cases = cases_from_split(Path(data_root), Path(split_json), split=split, region=region, file_names=file_names)
    outputs: list[Path] = []
    for case in cases:
        output_path = output_dir / f"{case.output_stem}.mha"
        run_inference(
            checkpoint=Path(checkpoint),
            input_cbct=case.cbct_path,
            input_mask=case.mask_path,
            stats_json=Path(stats_json),
            output_path=output_path,
            patch_size=patch_size,
            step_size=step_size,
            tta=tta,
            weighting=weighting,
            device=device,
        )
        outputs.append(output_path)
    return outputs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch inference for split cases.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data_root", required=True, type=Path)
    parser.add_argument("--split_json", required=True, type=Path)
    parser.add_argument("--stats_json", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--region", default="ALL", choices=["HN", "TH", "AB", "ALL"])
    parser.add_argument("--file_names", nargs=3, default=("cbct.mha", "ct.mha", "mask.mha"))
    parser.add_argument("--patch_size", nargs=3, required=True, type=int)
    parser.add_argument("--step_size", default=0.3, type=float)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--weighting", default="average", choices=["average", "gaussian"])
    parser.add_argument("--device", default="cuda")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    outputs = run_batch_inference(
        checkpoint=args.checkpoint,
        data_root=args.data_root,
        split_json=args.split_json,
        stats_json=args.stats_json,
        output_dir=args.output_dir,
        split=args.split,
        region=args.region,
        file_names=tuple(args.file_names),
        patch_size=parse_int_tuple(tuple(args.patch_size)),
        step_size=args.step_size,
        tta=args.tta,
        weighting=args.weighting,
        device=args.device,
    )
    print(f"wrote {len(outputs)} predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
