import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from public_retrain.tools.resolve_training_targets import resolve_training_targets


def _write_image(path: Path, size=(4, 5, 6), spacing=(1.0, 1.0, 1.0)) -> None:
    import SimpleITK as sitk

    image = sitk.Image(size, sitk.sitkFloat32)
    image.SetSpacing(spacing)
    sitk.WriteImage(image, str(path))


@unittest.skipUnless(importlib.util.find_spec("SimpleITK"), "SimpleITK is required for geometry tests")
class ResolveTrainingTargetsTests(unittest.TestCase):
    def test_same_geometry_selects_original_same_grid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case_dir = root / "data" / "AB" / "2ABA001"
            case_dir.mkdir(parents=True)
            for name in ("ct.mha", "cbct.mha", "mask.mha"):
                _write_image(case_dir / name)

            report = resolve_training_targets(
                data_root=root / "data",
                output_root=root / "runs" / "public_training",
                impact_registration_root=None,
                elastix_registration_root=None,
                allow_identity_transform=False,
                preferred_target="impact",
                region="ALL",
            )

            self.assertEqual(report["target_type_counts"]["original_same_grid"], 1)
            rows = list(csv.DictReader((root / "runs" / "public_training" / "manifests" / "public_training_cases.csv").open()))
            self.assertEqual(rows[0]["selected_target_type"], "original_same_grid")
            self.assertEqual(rows[0]["used_identity_transform"], "false")

    def test_geometry_mismatch_without_identity_permission_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case_dir = root / "data" / "HN" / "2HNA001"
            case_dir.mkdir(parents=True)
            _write_image(case_dir / "ct.mha", spacing=(2.0, 1.0, 1.0))
            _write_image(case_dir / "cbct.mha")
            _write_image(case_dir / "mask.mha")

            with self.assertRaises(SystemExit):
                resolve_training_targets(
                    data_root=root / "data",
                    output_root=root / "runs" / "public_training",
                    impact_registration_root=None,
                    elastix_registration_root=None,
                    allow_identity_transform=False,
                    preferred_target="impact",
                    region="ALL",
                )

    def test_identity_permission_sets_suffix_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case_dir = root / "data" / "TH" / "2THA001"
            case_dir.mkdir(parents=True)
            _write_image(case_dir / "ct.mha", spacing=(2.0, 1.0, 1.0))
            _write_image(case_dir / "cbct.mha")
            _write_image(case_dir / "mask.mha")

            report = resolve_training_targets(
                data_root=root / "data",
                output_root=root / "runs" / "public_training",
                impact_registration_root=None,
                elastix_registration_root=None,
                allow_identity_transform=True,
                preferred_target="impact",
                region="ALL",
            )

            self.assertEqual(report["run_name"], "BreizhCT-public-retrain-identity_fallback")
            self.assertEqual(report["target_type_counts"]["identity_fallback"], 1)
            rows = list(csv.DictReader((root / "runs" / "public_training" / "manifests" / "public_training_cases.csv").open()))
            self.assertEqual(rows[0]["selected_target_type"], "identity_fallback")
            self.assertEqual(rows[0]["used_identity_transform"], "true")


if __name__ == "__main__":
    unittest.main()
