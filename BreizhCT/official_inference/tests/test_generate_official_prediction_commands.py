import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from official_inference.tools.generate_official_prediction_commands import generate_prediction_command


class GenerateOfficialPredictionCommandsTests(unittest.TestCase):
    def test_abth_command_contains_five_checkpoints_and_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "Task_2"
            official_repo = root / "repo"
            staged = root / "runs" / "official_inference"
            (official_repo / "KonfAI").mkdir(parents=True)
            (official_repo / "KonfAI" / "UNetpp.py").write_text("# model\n")
            (official_repo / "KonfAI" / "UnNormalize.py").write_text("# transform\n")
            (staged / "Dataset" / "AB").mkdir(parents=True)
            for fold in range(5):
                (weights / "AB-TH").mkdir(parents=True, exist_ok=True)
                (weights / "AB-TH" / f"CV_{fold}.pt").write_text("x")
            (weights / "AB-TH" / "Prediction.yml").write_text("Prediction:\n  output: Predictions\n")

            result = generate_prediction_command(official_repo, weights, staged, "AB-TH", gpu="0", dry_run=True)
            command = result["command"]

            self.assertIn("konfai PREDICTION", command)
            for fold in range(5):
                self.assertIn(f"Task_2/AB-TH/CV_{fold}.pt", command)
            self.assertIn("--config Task_2/AB-TH/Prediction.yml", command)

    def test_hn_command_contains_five_checkpoints_and_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "Task_2"
            official_repo = root / "repo"
            staged = root / "runs" / "official_inference"
            (official_repo / "KonfAI").mkdir(parents=True)
            (official_repo / "KonfAI" / "UNetpp.py").write_text("# model\n")
            (official_repo / "KonfAI" / "UnNormalize.py").write_text("# transform\n")
            (staged / "Dataset" / "HN").mkdir(parents=True)
            for fold in range(5):
                (weights / "HN").mkdir(parents=True, exist_ok=True)
                (weights / "HN" / f"CV_{fold}.pt").write_text("x")
            (weights / "HN" / "Prediction.yml").write_text("Prediction:\n  output: Predictions\n")

            result = generate_prediction_command(official_repo, weights, staged, "HN", gpu="1", dry_run=True)
            command = result["command"]

            self.assertIn("konfai PREDICTION", command)
            self.assertIn("--gpu 1", command)
            for fold in range(5):
                self.assertIn(f"Task_2/HN/CV_{fold}.pt", command)
            self.assertIn("--config Task_2/HN/Prediction.yml", command)


if __name__ == "__main__":
    unittest.main()
