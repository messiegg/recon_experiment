import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from public_retrain.tools.rewrite_konfai_configs_strict import rewrite_konfai_configs_strict


CONFIG_TEXT = """Trainer:
  Model:
    classpath: UNetpp:UNetpp
    UNetpp:
      schedulers:
        StepLR:
          step_size: 10
          gamma: 0.75
      outputs_criterions:
        Head:Tanh:
          targets_criterions:
            CT:
              criterions_loader:
                MAE:
                  is_loss: true
                IMPACTSynth:
                  model_name: SAM2.1/Small_3_Layers.pt
      Optimizer:
        name: AdamW
        lr: 0.001
        weight_decay: 0.001
  Dataset:
    Patch:
      patch_size:
      - 1
      - 320
      - 320
      extend_slice: 2
    subset: ~./KonfAI/Validation_split/Elastix/Exclude.txt
    dataset_filenames:
    - ./Dataset/Train/Task_2/AB:a:mha
    - ./Dataset/Train/Task_2/HN:a:mha
    - ./Dataset/Train/Task_2/TH:a:mha
    batch_size: 32
    validation: ./KonfAI/Validation_split/Elastix/CrossValidation_0.txt
  train_name: Phase_1/CrossValidation_0
  epochs: 100
"""


class RewriteKonfAIConfigsStrictTests(unittest.TestCase):
    def _write_plan(self, root: Path) -> Path:
        plan = root / "official" / "KonfAI" / "Plan"
        for phase in (plan / "Phase_1", plan / "Phase_2" / "AB-TH", plan / "Phase_2" / "HN"):
            phase.mkdir(parents=True)
            (phase / "Config0.yml").write_text(CONFIG_TEXT)
        return plan

    def test_default_preserves_batch_patch_epochs_and_sets_model_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self._write_plan(root)

            report = rewrite_konfai_configs_strict(
                official_plan_root=plan,
                output_root=root / "runs" / "public_training",
                resolved_model="SAM2.1/Small_3_Layers.pt",
                folds=[0],
                non_official_override_batch_size=None,
                non_official_override_patch_size=None,
            )

            out = root / "runs" / "public_training" / "KonfAI" / "Plan_Public_Strict" / "Phase_1" / "Config0.yml"
            text = out.read_text()
            self.assertIn("batch_size: 32", text)
            self.assertIn("- 320", text)
            self.assertIn("epochs: 100", text)
            self.assertIn("model_name: SAM2.1/Small_3_Layers.pt", text)
            self.assertFalse(report["official_deviation"])

    def test_batch_override_marks_official_deviation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self._write_plan(root)

            report = rewrite_konfai_configs_strict(
                official_plan_root=plan,
                output_root=root / "runs" / "public_training",
                resolved_model="SAM2.1/Small_3_Layers.pt",
                folds=[0],
                non_official_override_batch_size=4,
                non_official_override_patch_size=None,
            )

            text = (root / "runs" / "public_training" / "KonfAI" / "Plan_Public_Strict" / "Phase_1" / "Config0.yml").read_text()
            self.assertIn("batch_size: 4", text)
            self.assertTrue(report["official_deviation"])
            self.assertEqual(report["run_name_suffix"], "non_official_resource_override")
            diff = json.loads((root / "runs" / "public_training" / "reports" / "config_diff_report.json").read_text())
            self.assertTrue(diff["official_deviation"])


if __name__ == "__main__":
    unittest.main()
