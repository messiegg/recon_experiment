# BreizhCT Public Training Reproduction

This report describes the current-data BreizhCT training workspace. It uses the public local SynthRAD2025 Task 2 data that are currently available, not the full restricted official training set.

- raw source: `/18T/HRA/ct/data/synthrad2025_cbct/origin`
- run directory: `/18T/HRA/ct/recon_experimient/BreizhCT/runs/public_training`
- case count: `774`
- transform handling: missing `IMPACT.itk.txt` and `elastic.itk.txt` are replaced with explicit identity transforms so the official `KonfAI/Data.py` preprocessing functions can run on the current public data.
- model/training configs: copied from the official BreizhCT repository with only validation split paths and train output names rewritten to `Public/...`.
- IMPACTSynth model: generated configs use `SAM2.1/SAM2.1_Small.pt` from `VBoussot/impact-torchscript-models`; the public BreizhCT configs reference `SAM2.1/Small_3_Layers.pt`, which is not present in the current public Hugging Face model repository.

## Case Counts

| region | A | B | C | D | E | total |
|---|---:|---:|---:|---:|---:|---:|
| AB | 64 | 65 | 62 | 0 | 65 | 256 |
| HN | 65 | 65 | 65 | 0 | 65 | 260 |
| TH | 65 | 65 | 63 | 0 | 65 | 258 |

## Public Split Summary

```json
{
  "exclude_kept": 47,
  "exclude_missing": 3,
  "folds": {
    "CrossValidation_0": {
      "kept": 156,
      "missing": 37,
      "missing_center_counts": {
        "D": 37
      }
    },
    "CrossValidation_1": {
      "kept": 156,
      "missing": 37,
      "missing_center_counts": {
        "D": 37
      }
    },
    "CrossValidation_2": {
      "kept": 155,
      "missing": 37,
      "missing_center_counts": {
        "D": 37
      }
    },
    "CrossValidation_3": {
      "kept": 154,
      "missing": 35,
      "missing_center_counts": {
        "D": 35
      }
    },
    "CrossValidation_4": {
      "kept": 153,
      "missing": 35,
      "missing_center_counts": {
        "D": 35
      }
    }
  },
  "missing_center_counts": {
    "D": 181
  },
  "unique_missing_from_official_folds": 181
}
```

## Generated Entrypoints

- Prepare workspace: `scripts/10_prepare_breizhct_public_training.sh`
- Run official preprocessing functions: `scripts/11_run_breizhct_public_preprocess.sh`
- Train Phase 1: `scripts/12_train_breizhct_public_phase1.sh`
- Train Phase 2: `scripts/13_train_breizhct_public_phase2.sh`
- Sequential all-fold helper: `scripts/14_train_breizhct_public_all.sh`
