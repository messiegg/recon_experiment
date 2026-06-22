import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from public_retrain.tools.verify_impact_feature_model import verify_impact_feature_model


class VerifyImpactFeatureModelTests(unittest.TestCase):
    def test_requested_model_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "SAM2.1").mkdir()
            (root / "SAM2.1" / "Small_3_Layers.pt").write_bytes(b"requested")

            report = verify_impact_feature_model(
                root,
                "SAM2.1/Small_3_Layers.pt",
                "SAM2.1/SAM2.1_Small.pt",
                allow_sam_fallback=False,
                report_path=root / "feature_model_report.json",
            )

            self.assertFalse(report["used_fallback"])
            self.assertEqual(report["resolved_model"], "SAM2.1/Small_3_Layers.pt")
            self.assertEqual(len(report["sha256"]), 64)

    def test_missing_requested_without_fallback_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(SystemExit):
                verify_impact_feature_model(
                    root,
                    "SAM2.1/Small_3_Layers.pt",
                    "SAM2.1/SAM2.1_Small.pt",
                    allow_sam_fallback=False,
                    report_path=root / "feature_model_report.json",
                )

    def test_allowed_fallback_records_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "SAM2.1").mkdir()
            (root / "SAM2.1" / "SAM2.1_Small.pt").write_bytes(b"fallback")

            report = verify_impact_feature_model(
                root,
                "SAM2.1/Small_3_Layers.pt",
                "SAM2.1/SAM2.1_Small.pt",
                allow_sam_fallback=True,
                report_path=root / "feature_model_report.json",
            )

            self.assertTrue(report["used_fallback"])
            self.assertEqual(report["run_name_suffix"], "sam_public_fallback")
            self.assertEqual(json.loads((root / "feature_model_report.json").read_text())["resolved_model"], "SAM2.1/SAM2.1_Small.pt")


if __name__ == "__main__":
    unittest.main()
