import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from official_inference.tools.verify_official_weights import verify_official_weights


class VerifyOfficialWeightsTests(unittest.TestCase):
    def test_missing_files_raise_and_report_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "runs" / "official_inference" / "reports" / "official_weights_report.json"
            with self.assertRaises(SystemExit):
                verify_official_weights(root / "Task_2", report_path, require_abth=True, require_hn=True)
            report = json.loads(report_path.read_text())
            self.assertIn("AB-TH/CV_0.pt", report["missing_files"])
            self.assertFalse(report["ready_for_abth"])

    def test_complete_files_write_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "Task_2"
            for group in ("AB-TH", "HN"):
                group_dir = weights / group
                group_dir.mkdir(parents=True)
                for fold in range(5):
                    (group_dir / f"CV_{fold}.pt").write_bytes(f"{group}-{fold}".encode())
                (group_dir / "Prediction.yml").write_text("Prediction: true\n")

            report_path = root / "reports" / "official_weights_report.json"
            report = verify_official_weights(weights, report_path, require_abth=True, require_hn=True)

            self.assertTrue(report["ready_for_abth"])
            self.assertTrue(report["ready_for_hn"])
            self.assertEqual(report["missing_files"], [])
            first = report["files"]["AB-TH/CV_0.pt"]
            self.assertTrue(first["exists"])
            self.assertEqual(len(first["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
