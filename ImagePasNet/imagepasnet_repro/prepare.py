from __future__ import annotations

import argparse
from pathlib import Path

from .io import discover_cases, select_cases_by_ids
from .preprocessing import compute_dataset_stats
from .split import create_or_load_split
from .utils import ensure_dir


def run_prepare(
    data_root: Path,
    output_dir: Path,
    region: str = "ALL",
    train_ratio: float = 0.9,
    seed: int = 42,
    file_names: tuple[str, str, str] = ("cbct.mha", "ct.mha", "mask.mha"),
    overwrite_split: bool = False,
    stats_scope: str = "mask",
) -> tuple[Path, Path]:
    data_root = Path(data_root)
    output_dir = ensure_dir(Path(output_dir))
    cases = discover_cases(data_root, region=region, file_names=file_names)
    split_path = output_dir / "split.json"
    stats_path = output_dir / "stats.json"
    split = create_or_load_split(
        cases=cases,
        split_path=split_path,
        train_ratio=train_ratio,
        seed=seed,
        region=region,
        overwrite_split=overwrite_split,
    )
    train_cases = select_cases_by_ids(cases, split["train_cases"])
    compute_dataset_stats(train_cases, stats_path, stats_scope=stats_scope)
    return split_path, stats_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare split and dataset statistics for ImagePasNet-style training.")
    parser.add_argument("--data_root", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--region", default="ALL", choices=["HN", "TH", "AB", "ALL"])
    parser.add_argument("--train_ratio", default=0.9, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--num_workers", default=0, type=int, help="Accepted for CLI symmetry; not used during prepare.")
    parser.add_argument("--spacing_mode", default="keep", choices=["keep"])
    parser.add_argument("--file_names", nargs=3, default=("cbct.mha", "ct.mha", "mask.mha"))
    parser.add_argument("--overwrite_split", action="store_true")
    parser.add_argument("--stats_scope", default="mask", choices=["mask", "full"])
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    split_path, stats_path = run_prepare(
        data_root=args.data_root,
        output_dir=args.output_dir,
        region=args.region,
        train_ratio=args.train_ratio,
        seed=args.seed,
        file_names=tuple(args.file_names),
        overwrite_split=args.overwrite_split,
        stats_scope=args.stats_scope,
    )
    print(f"split_json={split_path}")
    print(f"stats_json={stats_path}")


if __name__ == "__main__":
    main()
