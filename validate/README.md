# Unified SynthRAD2025-Style Evaluation

`evaluate_synthrad2025_metrics.py` is the shared image-metric evaluator for this workspace. Use it for all CBCT-to-CT / sCT algorithm outputs before comparing methods.

## Scope

Current implemented metrics:

- `mae`: SynthRAD2025-style mask-scoped mean absolute error.
- `psnr`: SynthRAD2025-style mask-scoped PSNR with fixed HU range `[-1024, 3000]`.
- `ms_ssim`: SynthRAD2025 image metric, computed with the same fixed HU range and mask handling as the local official `ImageMetrics` implementation.
- `ssim_2d_mean`: additional plain axial-slice SSIM mean, using the same HU range and mask-filled background.
- `rmse` and `me`: auxiliary image-error diagnostics.

Optional visualization:

- When `--viz-dir` is provided, the evaluator writes one PNG panel per method and case.
- Each panel shows `CBCT | CT | sCT` on the same axial slice selected from the mask center.
- The per-case CSV records the PNG path in `visualization_path`.

Not implemented yet:

- segmentation-model structure metrics such as Dice / HD95 from TotalSegmentator-style segmentations.
- dose, DVH, or gamma metrics.

## Input Contract

The manifest CSV must contain at least:

- `case_id`
- `cbct_path` if `--viz-dir` is used
- `ct_path`
- `mask_path`

`region` is optional but recommended. Prediction folders should contain one output per case, normally named `{case_id}.mha`, `{case_id}.nii.gz`, or `{case_id}.nii`.

By default the evaluator is read-only and strict: prediction and mask arrays must match the CT shape, spacing, origin, and direction. It does not rewrite prediction headers. Use `--ignore-geometry` only for debugging outputs whose geometry is known to be safe by another route.

## Example

Run on `sj200` in the medical reconstruction environment:

```bash
cd /18T/HRA/ct/recon_experimient
/18T/envs/ctrecon-cu118/bin/python validate/evaluate_synthrad2025_metrics.py \
  --manifest reproduce_synthrad2025_task2/manifests/test_cases.csv \
  --pred-dir reproduce_synthrad2025_task2/predictions/breizhct \
  --pred-dir reproduce_synthrad2025_task2/predictions/imagepasnet \
  --out-csv validate/results/metrics_per_case.csv \
  --out-summary validate/results/metrics_summary.csv \
  --viz-dir validate/results/visualizations
```

For custom filenames:

```bash
/18T/envs/ctrecon-cu118/bin/python validate/evaluate_synthrad2025_metrics.py \
  --manifest path/to/manifest.csv \
  --pred-dir path/to/predictions \
  --prediction-pattern "{case_id}_prediction.mha" \
  --out-csv validate/results/custom_per_case.csv \
  --out-summary validate/results/custom_summary.csv \
  --viz-dir validate/results/custom_visualizations
```

The default visualization window is `[-1000, 1000]` HU. It can be changed with `--viz-window-min` and `--viz-window-max`.

## Interpretation Notes

These image metrics are useful for reliable algorithm comparison under one processing path. They do not by themselves prove anatomy preservation when CBCT and CT anatomy differ. For anatomy-preserving experiments, report the reference target and mask scope together with the metric table.
