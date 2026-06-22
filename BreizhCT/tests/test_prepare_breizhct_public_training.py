import tempfile
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.nnunet_compat import ensure_totalseg_nnunet_data_loader_alias, prepend_totalseg_nnunet_overlay
from tools.prepare_breizhct_public_training import (
    discover_cases,
    filter_fold_ids,
    public_counts,
    rewrite_public_config,
)
from tools.run_breizhct_public_preprocess import run_preprocess


def _touch_case(root: Path, region: str, case_id: str) -> None:
    case_dir = root / region / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    for name in ("ct.mha", "cbct.mha", "mask.mha"):
        (case_dir / name).write_text(name)


class PrepareBreizhCTPublicTrainingTests(unittest.TestCase):
    def test_discover_cases_ignores_overviews_and_hidden_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _touch_case(tmp_path, "AB", "2ABA001")
            _touch_case(tmp_path, "HN", "2HNA002")
            (tmp_path / "AB" / "overviews").mkdir()
            (tmp_path / "TH" / ".DS_Store").mkdir(parents=True)

            cases = discover_cases(tmp_path)

        self.assertEqual([case.case_id for case in cases], ["2ABA001", "2HNA002"])
        self.assertEqual(public_counts(cases), {"AB": {"A": 1}, "HN": {"A": 1}})

    def test_filter_fold_ids_keeps_present_cases_and_writes_missing_report(self) -> None:
        present = {"2ABA001", "2HNA002"}
        fold_ids = ["2ABA001", "2ABD999", "2HNA002", "2THD123"]

        kept, missing = filter_fold_ids(fold_ids, present)

        self.assertEqual(kept, ["2ABA001", "2HNA002"])
        self.assertEqual(missing, ["2ABD999", "2THD123"])

    def test_rewrite_public_config_uses_public_split_and_train_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            template = tmp_path / "Config0.yml"
            template.write_text(
                "\n".join(
                    [
                        "Trainer:",
                        "  Dataset:",
                        "    subset: ~./KonfAI/Validation_split/Elastix/Exclude.txt",
                        "    validation: ./KonfAI/Validation_split/Elastix/CrossValidation_0.txt",
                        "                  model_name: SAM2.1/Small_3_Layers.pt",
                        "  train_name: Phase_2/AB-TH/CrossValidation_0",
                    ]
                )
                + "\n"
            )

            text = rewrite_public_config(
                template.read_text(),
                phase="Phase_2/AB-TH",
                fold=0,
            )

        self.assertIn("Validation_split/Public/Exclude.txt", text)
        self.assertIn("Validation_split/Public/CrossValidation_0.txt", text)
        self.assertIn("model_name: SAM2.1/SAM2.1_Small.pt", text)
        self.assertIn("train_name: Public/Phase_2/AB-TH/CrossValidation_0", text)

    def test_rewrite_public_config_normalizes_official_split_typos(self) -> None:
        source = "\n".join(
            [
                "Trainer:",
                "  Dataset:",
                "    subset: ~./KonfA/Validation_split/Elastix/Exclude.txt",
                "    validation: ./KonfAI/Validation_split/Elastix/CrossValidation__2.txt",
                "  train_name: Phase_1/CrossValidation_2",
            ]
        )

        text = rewrite_public_config(source, phase="Phase_1", fold=2)

        self.assertIn("subset: ~./KonfAI/Validation_split/Public/Exclude.txt", text)
        self.assertIn("validation: ./KonfAI/Validation_split/Public/CrossValidation_2.txt", text)
        self.assertNotIn("Elastix", text)
        self.assertNotIn("CrossValidation__2", text)

    def test_totalseg_nnunet_data_loader_alias_uses_base_loader_when_legacy_module_is_missing(self) -> None:
        class FakeDataLoaderBase:
            pass

        fake_modules = {}
        for name in ("nnunetv2", "nnunetv2.training", "nnunetv2.training.dataloading"):
            module = types.ModuleType(name)
            module.__path__ = []
            fake_modules[name] = module
        base_module = types.ModuleType("nnunetv2.training.dataloading.base_data_loader")
        base_module.nnUNetDataLoaderBase = FakeDataLoaderBase
        fake_modules["nnunetv2.training.dataloading.base_data_loader"] = base_module

        with patch.dict("sys.modules", fake_modules, clear=False):
            created = ensure_totalseg_nnunet_data_loader_alias()
            module = __import__(
                "nnunetv2.training.dataloading.data_loader",
                fromlist=["nnUNetDataLoader"],
            )

        self.assertTrue(created)
        self.assertIs(module.nnUNetDataLoader, FakeDataLoaderBase)

    def test_prepend_totalseg_nnunet_overlay_prefers_local_original_nnunet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            overlay = tmp_path / "nnunetv2_totalseg_overlay"
            (overlay / "nnunetv2").mkdir(parents=True)

            with patch("sys.path", ["existing"]):
                selected = prepend_totalseg_nnunet_overlay(tmp_path)

                self.assertEqual(selected, overlay)
                self.assertEqual(sys.path[0], str(overlay))

    @unittest.skipUnless(__import__("importlib").util.find_spec("numpy"), "numpy is required for metadata helper")
    def test_build_normalization_metadata_writes_konfai_attribute_keys(self) -> None:
        from tools.annotate_breizhct_image_attributes import build_normalization_metadata

        metadata = build_normalization_metadata([-2000.0, 0.0, 4000.0], -1024.0, 3071.0)

        self.assertEqual(metadata["Min_0"], "[-1024.]")
        self.assertEqual(metadata["Max_0"], "[3071.]")
        self.assertEqual(metadata["ImageMin_0"], "-1024.0")
        self.assertEqual(metadata["ImageMax_0"], "3071.0")
        self.assertIn("ImageMean_0", metadata)
        self.assertIn("ImageStd_0", metadata)

    def test_run_preprocess_calls_public_regions_from_file_backed_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            konfai_dir = tmp_path / "KonfAI"
            konfai_dir.mkdir()
            calls_path = tmp_path / "regions.txt"
            (konfai_dir / "Data.py").write_text(
                "\n".join(
                    [
                        "from pathlib import Path",
                        "def prepare_train_task_2(dataset, region):",
                        f"    with Path({str(calls_path)!r}).open('a') as f:",
                        "        f.write(region + ':' + dataset.root + '\\n')",
                    ]
                )
                + "\n"
            )

            class FakeDataset:
                def __init__(self, root: str, suffix: str) -> None:
                    self.root = root
                    self.suffix = suffix

            fake_modules = {
                "SimpleITK": types.ModuleType("SimpleITK"),
                "totalsegmentator": types.ModuleType("totalsegmentator"),
                "konfai": types.ModuleType("konfai"),
                "konfai.utils": types.ModuleType("konfai.utils"),
                "konfai.utils.dataset": types.ModuleType("konfai.utils.dataset"),
            }
            fake_modules["konfai.utils.dataset"].Dataset = FakeDataset

            with patch.dict("sys.modules", fake_modules, clear=False):
                with patch("tools.run_breizhct_public_preprocess.ensure_totalseg_nnunet_data_loader_alias") as ensure:
                    run_preprocess(tmp_path)

            ensure.assert_called_once_with()
            self.assertEqual(
                calls_path.read_text().splitlines(),
                [
                    "AB:./Dataset/Train/Task_2",
                    "HN:./Dataset/Train/Task_2",
                    "TH:./Dataset/Train/Task_2",
                ],
            )


if __name__ == "__main__":
    unittest.main()
