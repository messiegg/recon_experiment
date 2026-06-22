from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

from tools.nnunet_compat import ensure_totalseg_nnunet_data_loader_alias, prepend_totalseg_nnunet_overlay


def run_preprocess(run_dir: Path) -> None:
    run_dir = Path(run_dir).resolve()
    previous_cwd = Path.cwd()
    os.chdir(run_dir)
    try:
        prepend_totalseg_nnunet_overlay(run_dir)
        for module_name in ("SimpleITK", "totalsegmentator", "konfai"):
            importlib.import_module(module_name)

        ensure_totalseg_nnunet_data_loader_alias()
        sys.path.insert(0, str((run_dir / "KonfAI").resolve()))
        from Data import prepare_train_task_2  # noqa: E402
        from konfai.utils.dataset import Dataset  # noqa: E402

        dataset = Dataset("./Dataset/Train/Task_2", "mha")
        for region in ("AB", "HN", "TH"):
            prepare_train_task_2(dataset, region)
    finally:
        os.chdir(previous_cwd)


def main() -> None:
    run_preprocess(Path.cwd())


if __name__ == "__main__":
    main()
