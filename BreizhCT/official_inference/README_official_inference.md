# BreizhCT Official Checkpoint Inference

This route is for `BreizhCT-official-checkpoint-inference`: official released weights, official prediction configs, 5-fold ensemble, TTA as encoded by the official `Prediction.yml`, and no training.

It is the closest local path to the official BreizhCT inference behavior, but it still cannot reproduce a leaderboard score unless the same hidden validation/test ground truth is available.

## Inputs

Prepare these paths through environment variables or `configs/example_paths.yaml`:

- `BREIZHCT_OFFICIAL_REPO`: local official repository checkout. Default: `third_party/Synthrad2025_Task_2`.
- `BREIZHCT_OFFICIAL_WEIGHTS_ROOT`: directory containing `Task_2/AB-TH` and `Task_2/HN` contents.
- `BREIZHCT_OFFICIAL_DATA_ROOT`: SynthRAD2025 Task 2 case directory.
- `BREIZHCT_OFFICIAL_OUTPUT_ROOT`: output workspace. Default: `runs/official_inference`.
- `BREIZHCT_OFFICIAL_GPU`: GPU id. Default: `0`.

The official repository and official weights are not downloaded automatically. Clone or copy the repository manually, and place weights downloaded from the official Hugging Face page under `Task_2/`.

## Verify Official Repo

```bash
BREIZHCT_OFFICIAL_REPO=/path/to/Synthrad2025_Task_2 \
  bash official_inference/scripts/00_sync_or_verify_official_repo.sh
```

The script checks `KonfAI/UNetpp.py`, `KonfAI/UnNormalize.py`, `Dockerfile`, and representative official Plan configs. It records the git commit hash when available.

## Verify Weights

Expected layout:

```text
Task_2/
  AB-TH/CV_0.pt ... CV_4.pt
  AB-TH/Prediction.yml
  HN/CV_0.pt ... CV_4.pt
  HN/Prediction.yml
```

```bash
BREIZHCT_OFFICIAL_WEIGHTS_ROOT=/path/to/Task_2 \
  bash official_inference/scripts/02_verify_official_weights.sh
```

The report is written to `runs/official_inference/reports/official_weights_report.json`.

## Stage Dataset

```bash
BREIZHCT_OFFICIAL_DATA_ROOT=/path/to/SynthRAD2025_Task2 \
BREIZHCT_OFFICIAL_REGION=ALL \
  bash official_inference/scripts/01_prepare_official_inference_dataset.sh
```

The staging output is:

```text
runs/official_inference/
  Dataset/AB/<case_id>/CBCT.mha
  Dataset/AB/<case_id>/MASK.mha
  Dataset/TH/<case_id>/CBCT.mha
  Dataset/TH/<case_id>/MASK.mha
  Dataset/HN/<case_id>/CBCT.mha
  Dataset/HN/<case_id>/MASK.mha
  manifests/official_inference_cases.csv
```

No CT is copied because official inference only needs CBCT and MASK. Missing masks stop the run unless `BREIZHCT_OFFICIAL_ALLOW_MISSING_MASK=1` is explicitly set, in which case excluded cases are recorded.

## Run AB-TH Inference

Dry-run command generation:

```bash
DRY_RUN=1 \
BREIZHCT_OFFICIAL_WEIGHTS_ROOT=/path/to/Task_2 \
  bash official_inference/scripts/03_run_official_inference_abth.sh
```

Actual run:

```bash
BREIZHCT_OFFICIAL_WEIGHTS_ROOT=/path/to/Task_2 \
BREIZHCT_OFFICIAL_GPU=0 \
  bash official_inference/scripts/03_run_official_inference_abth.sh
```

The generated command follows the official shape:

```bash
konfai PREDICTION -y --gpu 0 \
  --models Task_2/AB-TH/CV_0.pt Task_2/AB-TH/CV_1.pt Task_2/AB-TH/CV_2.pt Task_2/AB-TH/CV_3.pt Task_2/AB-TH/CV_4.pt \
  --config Task_2/AB-TH/Prediction.yml
```

## Run HN Inference

```bash
BREIZHCT_OFFICIAL_WEIGHTS_ROOT=/path/to/Task_2 \
BREIZHCT_OFFICIAL_GPU=0 \
  bash official_inference/scripts/04_run_official_inference_hn.sh
```

This uses the five HN checkpoints and `Task_2/HN/Prediction.yml`.

## Collect Predictions

```bash
bash official_inference/scripts/05_collect_official_predictions.sh
```

Collected predictions go to:

```text
runs/official_inference/predictions/BreizhCT-official-checkpoint-inference/<REGION>/<case_id>.mha
```

The validation manifest is:

```text
runs/official_inference/manifests/official_inference_predictions_for_validate.csv
```

## Evaluate With Unified Metrics

Use the repository-level unified image metrics script:

```bash
cd /path/to/recon_experimient
python validate/evaluate_synthrad2025_metrics.py \
  --manifest BreizhCT/runs/official_inference/manifests/official_inference_predictions_for_validate.csv \
  --output-dir BreizhCT/runs/official_inference/metrics
```

Use the server-side Python environment that contains the medical image dependencies. This route does not add dose, DVH, gamma, or segmentation-structure metrics.
