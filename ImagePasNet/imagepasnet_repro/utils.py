from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except Exception:
        pass


def to_serializable(value: Any) -> Any:
    if is_dataclass(value):
        return to_serializable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [to_serializable(v) for v in value]
    if isinstance(value, list):
        return [to_serializable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    return value


def write_json(path: Path, data: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(to_serializable(data), indent=2, sort_keys=True) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_yaml_like(path: Path, data: dict[str, Any]) -> None:
    # JSON is a valid YAML subset and avoids adding a hard dependency on PyYAML.
    write_json(path, data)


def safe_case_id(case_id: str) -> str:
    return case_id.replace("/", "__").replace("\\", "__")


def worker_count(num_workers: int | None) -> int:
    if num_workers is not None:
        return int(num_workers)
    return max(0, min(8, (os.cpu_count() or 1) - 1))


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a") as f:
        f.write(json.dumps(to_serializable(row), sort_keys=True) + "\n")


def parse_int_tuple(values: list[int] | tuple[int, ...], expected: int = 3) -> tuple[int, ...]:
    if len(values) != expected:
        raise ValueError(f"Expected {expected} integers, got {values}")
    return tuple(int(v) for v in values)
