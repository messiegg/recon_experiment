from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path


def prepend_totalseg_nnunet_overlay(run_dir: Path) -> Path | None:
    overlay = Path(run_dir) / "nnunetv2_totalseg_overlay"
    if not (overlay / "nnunetv2").is_dir():
        return None
    overlay_str = str(overlay)
    if sys.path[:1] != [overlay_str]:
        sys.path = [p for p in sys.path if p != overlay_str]
        sys.path.insert(0, overlay_str)
    return overlay


def ensure_totalseg_nnunet_data_loader_alias() -> bool:
    """Expose the legacy nnU-Net data_loader module expected by TotalSegmentator."""
    module_name = "nnunetv2.training.dataloading.data_loader"
    try:
        importlib.import_module(module_name)
        return False
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise

    base_module = importlib.import_module("nnunetv2.training.dataloading.base_data_loader")
    compat_module = types.ModuleType(module_name)
    compat_module.nnUNetDataLoader = base_module.nnUNetDataLoaderBase
    sys.modules[module_name] = compat_module
    return True
