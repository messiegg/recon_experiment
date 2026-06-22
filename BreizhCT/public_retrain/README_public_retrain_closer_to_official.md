# BreizhCT Public Retrain Closer To Official

This route is `BreizhCT-public-retrain`: public-data retraining using the official BreizhCT/KonfAI structure where possible. It is not the official BreizhCT checkpoint reproduction and must not be described as the official third-place training condition.

## Boundary

The public dataset can be incomplete relative to the official training set. In the current known setup, Center D is missing. Official target registrations, the exact official IMPACTSynth feature model, and exact official split availability must be verified before making any official-training claim.

Strict mode makes these deviations explicit:

- missing target alignment does not silently become identity transform;
- missing `SAM2.1/Small_3_Layers.pt` does not silently become `SAM2.1/SAM2.1_Small.pt`;
- official configs are copied and rewritten only for paths, train names, validation split paths, dataset filenames when needed, and resolved IMPACTSynth model name;
- batch size or patch size changes require explicit non-official override variables and are recorded.

## Strict Prepare

```bash
BREIZHCT_PUBLIC_DATA_ROOT=/path/to/public/task2 \
BREIZHCT_IMPACT_MODEL_CACHE_ROOT=/path/to/model/cache \
  bash public_retrain/scripts/01_prepare_public_retrain_strict.sh
```

This writes:

```text
runs/public_training/manifests/public_training_cases.csv
runs/public_training/manifests/public_training_split_report.json
runs/public_training/manifests/public_training_split_report.md
runs/public_training/reports/training_target_resolution_report.json
runs/public_training/reports/impact_feature_model_report.json
runs/public_training/reports/config_diff_report.json
runs/public_training/reports/breizhct_public_retrain_closer_to_official.md
runs/public_training/KonfAI/Plan_Public_Strict
```

## Allow Identity Fallback

Identity fallback is disabled by default. Use it only when you explicitly accept that this is not official target alignment:

```bash
BREIZHCT_ALLOW_IDENTITY_TRANSFORM=1 \
BREIZHCT_PUBLIC_DATA_ROOT=/path/to/public/task2 \
  bash public_retrain/scripts/01_prepare_public_retrain_strict.sh
```

The run name becomes `BreizhCT-public-retrain-identity_fallback`, and the manifest/report records the fallback.

## Allow SAM Public Fallback

The requested model is `SAM2.1/Small_3_Layers.pt`. If it is unavailable and you explicitly allow the public fallback:

```bash
BREIZHCT_ALLOW_SAM_FALLBACK=1 \
BREIZHCT_IMPACT_MODEL_CACHE_ROOT=/path/to/model/cache \
  bash public_retrain/scripts/02_cache_or_verify_impact_feature_model.sh
```

The run name suffix is `sam_public_fallback`, and `impact_feature_model_report.json` records the resolved file, size, and sha256.

## Preprocess Strict

```bash
bash public_retrain/scripts/03_run_public_preprocess_strict.sh
```

Before preprocessing, the script checks that target manifest, feature model report, and `Plan_Public_Strict` exist. It stops if identity fallback or SAM fallback appears in reports without the matching environment variable.

The TotalSegmentator/nnU-Net compatibility overlay is allowed only as an import compatibility layer. It is recorded in:

```text
runs/public_training/reports/preprocessing_report.json
runs/public_training/reports/preprocessing_report.md
```

It must not change model, loss, optimizer, scheduler, patch, or training config.

## Train

Phase 1:

```bash
bash public_retrain/scripts/04_train_phase1_fold.sh 0
```

Phase 2:

```bash
bash public_retrain/scripts/05_train_phase2_fold.sh 0 AB-TH
bash public_retrain/scripts/05_train_phase2_fold.sh 0 HN
```

All folds:

```bash
BREIZHCT_PUBLIC_FOLDS="0 1 2 3 4" bash public_retrain/scripts/06_train_all_folds.sh
```

Dry-run:

```bash
DRY_RUN=1 bash public_retrain/scripts/04_train_phase1_fold.sh 0
DRY_RUN=1 bash public_retrain/scripts/05_train_phase2_fold.sh 0 AB-TH
```

Each launch writes a `run_provenance_*.json` file with mode, method name, fallback state, target counts, config hash, command, phase, fold, and timestamp.

## Result Names

- `BreizhCT-public-retrain`: strict public-data retraining.
- `BreizhCT-public-retrain-identity_fallback`: identity transform fallback explicitly enabled.
- `BreizhCT-public-retrain-sam_public_fallback`: public SAM fallback explicitly enabled.
- `BreizhCT-public-retrain-non_official_resource_override`: resource-driven batch or patch override explicitly enabled.

Fallback results cannot be called official reproduction.
