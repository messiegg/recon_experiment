import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from official_inference.tools.prepare_official_inference_dataset import prepare_official_dataset


def _write_image(path: Path, size=(4, 5, 6), spacing=(1.1, 1.2, 1.3)) -> None:
    import SimpleITK as sitk

    image = sitk.Image(size, sitk.sitkFloat32)
    image.SetSpacing(spacing)
    image.SetOrigin((2.0, 3.0, 4.0))
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(image, str(path))


@unittest.skipUnless(importlib.util.find_spec("SimpleITK"), "SimpleITK is required for MHA staging tests")
class PrepareOfficialInferenceDatasetTests(unittest.TestCase):
    def test_stages_cbct_and_mask_with_manifest_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case_dir = root / "source" / "HN" / "2HNA001"
            case_dir.mkdir(parents=True)
            _write_image(case_dir / "cbct.mha")
            _write_image(case_dir / "mask.mha")

            result = prepare_official_dataset(
                data_root=root / "source",
                output_root=root / "runs" / "official_inference",
                region="ALL",
                case_manifest=None,
                overwrite=False,
                allow_missing_mask=False,
            )

            staged_case = root / "runs" / "official_inference" / "Dataset" / "HN" / "2HNA001"
            self.assertTrue((staged_case / "CBCT.mha").is_file())
            self.assertTrue((staged_case / "MASK.mha").is_file())
            self.assertEqual(result["included_cases"], 1)

            manifest_path = root / "runs" / "official_inference" / "manifests" / "official_inference_cases.csv"
            rows = list(csv.DictReader(manifest_path.open()))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["case_id"], "2HNA001")
            self.assertEqual(rows[0]["region"], "HN")
            self.assertEqual(rows[0]["included"], "true")
            self.assertEqual(rows[0]["geometry_ok"], "true")
            self.assertEqual(rows[0]["size_z"], "6")
            self.assertEqual(rows[0]["spacing_z"], "1.3")

    def test_missing_mask_errors_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case_dir = root / "source" / "TH" / "2THA001"
            case_dir.mkdir(parents=True)
            _write_image(case_dir / "CBCT.mha")

            with self.assertRaises(SystemExit):
                prepare_official_dataset(
                    data_root=root / "source",
                    output_root=root / "runs" / "official_inference",
                    region="ALL",
                    case_manifest=None,
                    overwrite=False,
                    allow_missing_mask=False,
                )


if __name__ == "__main__":
    unittest.main()
