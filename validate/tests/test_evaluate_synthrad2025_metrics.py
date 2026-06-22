import csv
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import SimpleITK as sitk


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "validate" / "evaluate_synthrad2025_metrics.py"
OFFICIAL_METRICS = ROOT / "reproduce_synthrad2025_task2" / "third_party" / "metrics" / "functions" / "image_metrics.py"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_mha(path: Path, array: np.ndarray, *, origin=(0.0, 0.0, 0.0)) -> None:
    image = sitk.GetImageFromArray(array.astype(np.float32, copy=False))
    image.SetSpacing((1.0, 1.0, 2.5))
    image.SetOrigin(origin)
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(image, str(path), useCompression=True)


class SynthradMetricEvaluationTests(unittest.TestCase):
    def test_synthrad_image_metrics_match_official_implementation(self) -> None:
        evaluator = _load_module(SCRIPT, "evaluate_synthrad2025_metrics")
        official = _load_module(OFFICIAL_METRICS, "official_image_metrics")

        z, y, x = np.indices((10, 12, 14), dtype=np.float32)
        ct = -900.0 + z * 35.0 + y * 4.0 + x * 2.0
        pred = ct + np.sin(z + y / 4.0) * 18.0 - 6.0
        mask = np.zeros_like(ct, dtype=np.uint8)
        mask[:, 2:10, 3:12] = 1

        expected = official.ImageMetrics().score_patient(ct, pred, mask)
        actual = evaluator.compute_synthrad_image_metrics(ct, pred, mask)

        self.assertEqual(actual["foreground_voxel_count"], int(mask.sum()))
        for metric_name in ("mae", "psnr", "ms_ssim"):
            self.assertTrue(math.isfinite(actual[metric_name]))
            self.assertAlmostEqual(actual[metric_name], expected[metric_name], places=7)
        self.assertIn("ssim_2d_mean", actual)
        self.assertTrue(-1.0 <= actual["ssim_2d_mean"] <= 1.0)

    def test_cli_writes_per_case_and_summary_csv(self) -> None:
        evaluator = _load_module(SCRIPT, "evaluate_synthrad2025_metrics")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pred_dir = tmp_path / "predictions" / "method_a"
            pred_dir.mkdir(parents=True)

            ct = np.full((6, 9, 10), -700.0, dtype=np.float32)
            ct[:, 2:7, 2:8] = 80.0
            cbct = ct - 90.0
            pred = ct + 25.0
            mask = np.zeros_like(ct, dtype=np.uint8)
            mask[:, 2:7, 2:8] = 1

            cbct_path = tmp_path / "cbct.mha"
            ct_path = tmp_path / "ct.mha"
            mask_path = tmp_path / "mask.mha"
            pred_path = pred_dir / "case001.mha"
            _write_mha(cbct_path, cbct, origin=(10.0, 20.0, 30.0))
            _write_mha(ct_path, ct, origin=(10.0, 20.0, 30.0))
            _write_mha(mask_path, mask, origin=(10.0, 20.0, 30.0))
            _write_mha(pred_path, pred, origin=(10.0, 20.0, 30.0))

            manifest = tmp_path / "manifest.csv"
            manifest.write_text(
                "case_id,region,cbct_path,ct_path,mask_path\n"
                f"case001,AB,{cbct_path},{ct_path},{mask_path}\n"
            )
            per_case = tmp_path / "per_case.csv"
            summary = tmp_path / "summary.csv"
            viz_dir = tmp_path / "viz"

            evaluator.main(
                [
                    "--manifest",
                    str(manifest),
                    "--pred-dir",
                    str(pred_dir),
                    "--out-csv",
                    str(per_case),
                    "--out-summary",
                    str(summary),
                    "--viz-dir",
                    str(viz_dir),
                    "--no-progress",
                ]
            )

            with per_case.open(newline="") as f:
                rows = list(csv.DictReader(f))
            with summary.open(newline="") as f:
                summary_rows = list(csv.DictReader(f))

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["method"], "method_a")
            self.assertEqual(rows[0]["case_id"], "case001")
            self.assertEqual(rows[0]["error"], "")
            self.assertAlmostEqual(float(rows[0]["mae"]), 25.0, places=6)
            self.assertIn("psnr", rows[0])
            self.assertIn("ssim_2d_mean", rows[0])
            self.assertIn("ms_ssim", rows[0])
            self.assertIn("visualization_path", rows[0])
            viz_path = Path(rows[0]["visualization_path"])
            self.assertTrue(viz_path.exists())
            self.assertGreater(viz_path.stat().st_size, 0)
            self.assertEqual(viz_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

            self.assertEqual(len(summary_rows), 1)
            self.assertEqual(summary_rows[0]["method"], "method_a")
            self.assertEqual(summary_rows[0]["n_cases"], "1")
            self.assertAlmostEqual(float(summary_rows[0]["mae_mean"]), 25.0, places=6)


if __name__ == "__main__":
    unittest.main()
