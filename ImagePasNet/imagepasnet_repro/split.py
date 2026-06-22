from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .io import CaseRecord
from .utils import read_json, write_json


def create_or_load_split(
    cases: list[CaseRecord],
    split_path: Path,
    train_ratio: float = 0.9,
    seed: int = 42,
    region: str = "ALL",
    overwrite_split: bool = False,
) -> dict[str, object]:
    if split_path.exists() and not overwrite_split:
        split = read_json(split_path)
        train = set(split.get("train_cases", []))
        val = set(split.get("val_cases", []))
        overlap = sorted(train & val)
        if overlap:
            raise ValueError(f"Invalid split has cases in both train and val: {overlap}")
        return split

    if not 0.0 < float(train_ratio) < 1.0:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")
    case_ids = [case.case_id for case in cases]
    rng = np.random.default_rng(seed)
    order = np.array(case_ids, dtype=object)
    rng.shuffle(order)
    n_train = int(round(len(order) * train_ratio))
    if len(order) > 1:
        n_train = min(max(n_train, 1), len(order) - 1)
    else:
        n_train = 1
    train_cases = sorted(str(x) for x in order[:n_train])
    val_cases = sorted(str(x) for x in order[n_train:])
    split = {
        "train_cases": train_cases,
        "val_cases": val_cases,
        "seed": int(seed),
        "region": region,
        "train_ratio": float(train_ratio),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(split_path, split)
    return split
