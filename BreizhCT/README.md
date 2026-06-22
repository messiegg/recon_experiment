# BreizhCT Reproduction Workspace

This workspace separates official checkpoint inference from public-data retraining. Do not mix the two routes in reports, result names, or metric tables.

## Recommended routes

1. Official checkpoint inference:
   see `official_inference/README_official_inference.md`

2. Public-data retraining:
   see `public_retrain/README_public_retrain_closer_to_official.md`

## Naming rules

- `BreizhCT-official-checkpoint-inference`:
  official released weights, no training.

- `BreizhCT-public-retrain`:
  current public available data retraining.

- `BreizhCT-public-retrain-identity_fallback`:
  public retrain with explicit identity transform fallback. Not official.

- `BreizhCT-public-retrain-sam_public_fallback`:
  public retrain with public SAM fallback. Not official.

- `BreizhCT-public-retrain-non_official_resource_override`:
  public retrain with explicit batch size or patch size override. Not official.

## Never claim

Do not claim public retrain reproduces the official third-place training condition unless:

- official full training data are available,
- official target registrations are available,
- official feature model is available,
- official splits are available,
- and no fallback is used.

## Current strict behavior

The new `public_retrain` route does not silently use identity transforms. Set `BREIZHCT_ALLOW_IDENTITY_TRANSFORM=1` or pass `--allow_identity_transform` only when you explicitly accept the fallback and the non-official result name.

The new `public_retrain` route does not silently replace `SAM2.1/Small_3_Layers.pt` with `SAM2.1/SAM2.1_Small.pt`. Set `BREIZHCT_ALLOW_SAM_FALLBACK=1` or pass `--allow_sam_fallback` only when you explicitly accept the public fallback and the non-official result name.

The TotalSegmentator/nnU-Net compatibility overlay remains a preprocessing import compatibility layer only. It must be recorded in preprocessing reports and must not change the model, loss, optimizer, scheduler, patch, or training configs.

## Legacy public-training notes

Older scripts under `scripts/10_*` to `scripts/14_*` are retained so previous public training work remains inspectable. They are no longer the recommended entrypoint because they were built around the earlier current-data workflow that explicitly wrote identity transforms and used the public `SAM2.1/SAM2.1_Small.pt` fallback.

Use the new scripts instead:

```bash
bash public_retrain/scripts/00_audit_public_training_inputs.sh
bash public_retrain/scripts/01_prepare_public_retrain_strict.sh
bash public_retrain/scripts/02_cache_or_verify_impact_feature_model.sh
bash public_retrain/scripts/03_run_public_preprocess_strict.sh
bash public_retrain/scripts/04_train_phase1_fold.sh 0
bash public_retrain/scripts/05_train_phase2_fold.sh 0 AB-TH
bash public_retrain/scripts/05_train_phase2_fold.sh 0 HN
```

## Evaluation

For CBCT reconstruction image metrics, use the repository-level unified evaluator:

```bash
cd /path/to/recon_experimient
python validate/evaluate_synthrad2025_metrics.py ...
```

The current unified image metric entrypoint covers SynthRAD2025-style image metrics such as mask MAE, PSNR, MS-SSIM, optional 2D SSIM mean, RMSE, and ME with the fixed HU range documented in `validate/`. Do not report segmentation, dose, DVH, or gamma metrics unless they are later implemented and verified.
