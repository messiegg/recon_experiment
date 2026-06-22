# ImagePasNet-style SynthRAD2025 Task2 Reproduction

This folder contains an independent ImagePasNet-style CBCT-to-CT training pipeline for SynthRAD2025 Task2. It reproduces the public training flow and core algorithmic logic, not the official checkpoint, private data composition, exact official split, or leaderboard score.

This repository reproduces the ImagePasNet-style training pipeline. It does not reproduce the official ImagePasNet checkpoint, private/limited dataset composition, exact official split, or official compact AFP segmentation model unless the user provides an equivalent checkpoint.

## Runtime

Run from the server environment:

```bash
ssh sj200
cd /18T/HRA/ct/recon_experimient/ImagePasNet
conda activate ctrecon-cu118
```

The package is importable directly from this folder:

```bash
python -m imagepasnet_repro.prepare --help
python -m imagepasnet_repro.train --help
```

Main dependencies are `torch`, `numpy`, `SimpleITK`, and optionally `scikit-image` for SSIM.

## Supported Data Layout

Flat layout:

```text
data_root/
  case_xxx/
    cbct.mha
    ct.mha
    mask.mha
```

Region layout:

```text
data_root/
  HN/case_xxx/cbct.mha
  HN/case_xxx/ct.mha
  HN/case_xxx/mask.mha
  TH/case_xxx/...
  AB/case_xxx/...
```

`SimpleITK` arrays use `[z, y, x]`, and the model treats this as `[D, H, W]`. Output images copy spacing, origin, and direction from the input CBCT.

During training, empty-mask cases are skipped with a warning. The patch dataset scans masks up front, then lazily loads image volumes with a small cache so initialization does not pull the full training set into memory.

## Recipe and Defaults

Selected recipe:

- `recipe_name`: `medical_3d_reconstruction_unet`
- task: medical image reconstruction / CBCT-to-CT image translation
- model family: 3D patch residual U-Net
- tensor shape: `[B, C, D, H, W]`
- convolution: `Conv3d`
- norm: `InstanceNorm3d`
- activation: `LeakyReLU`
- output activation: none
- decoder upsampling: official-plan trilinear interpolation plus convolutional channel projection by default
- 3D fullres stages: features `(32, 64, 128, 256, 320, 320)`
- encoder residual blocks per stage: `(1, 3, 4, 6, 6, 6)`
- decoder residual blocks per stage: `(2, 2, 2, 2, 2)`
- kernel sizes: `((1,3,3), (3,3,3), (3,3,3), (3,3,3), (3,3,3), (3,3,3))`
- strides: `((1,1,1), (1,2,2), (2,2,2), (2,2,2), (2,2,2), (1,2,2))`
- primary metric: masked MAE in HU

ImagePasNet-style defaults:

- HU clipping: `[-1024, 3071]`
- separate dataset-level z-score stats for CBCT and CT
- stats scope: mask by default
- mask outside CBCT: set to `-1024 HU` before normalization
- training patch sampling: deterministic per seed, but refreshed every epoch
- data augmentation: disabled by default to match the public ImagePasNet MRCT trainer
- stage 1 loss: masked L1
- stage 2 loss: `l1_weight * masked_l1 + afp_weight * afp_loss`
- optimizer: SGD, lr `0.01` for L1, lr `0.001` for AFP fine-tuning
- momentum: `0.99`
- weight decay: `3e-5`
- scheduler: polynomial decay, power `0.9`
- AMP: enabled by default on CUDA
- gradient clipping: `12.0`
- validation: full-volume overlapping 3D sliding window
- sliding-window step size: `0.3`
- overlapping-window reconstruction: mean aggregation by default; Gaussian weighting is available as a non-official compatibility option

Default patch sizes use `(D, H, W)`:

- HN: `(56, 192, 192)`
- TH: `(40, 224, 224)`
- AB: `(40, 224, 224)`
- ALL: `(48, 192, 160)` to match the available official 3D fullres plan

## 1. Prepare Split and Statistics

```bash
python -m imagepasnet_repro.prepare \
  --data_root /path/to/SynthRAD2025_Task2 \
  --output_dir runs/imagepasnet_HN \
  --region HN \
  --train_ratio 0.9 \
  --seed 42
```

This writes:

- `runs/imagepasnet_HN/split.json`
- `runs/imagepasnet_HN/stats.json`

If `split.json` already exists it is reused unless `--overwrite_split` is passed.

## 2. Stage 1 L1 Training

```bash
python -m imagepasnet_repro.train \
  --stage l1 \
  --data_root /path/to/SynthRAD2025_Task2 \
  --output_dir runs/imagepasnet_HN \
  --region HN \
  --patch_size 56 192 192 \
  --batch_size 2 \
  --max_epochs 1500 \
  --initial_lr 0.01 \
  --num_workers 8 \
  --amp
```

Outputs include:

- `runs/imagepasnet_HN/config.yaml`
- `runs/imagepasnet_HN/logs/train_log.csv`
- `runs/imagepasnet_HN/logs/train_log.jsonl`
- `runs/imagepasnet_HN/checkpoints/best_l1.pth`
- `runs/imagepasnet_HN/checkpoints/latest.pth`

The validation loop performs full-volume sliding-window inference and reports HU-space masked MAE.

The default network follows the available `nnResUNetPlans` 3D fullres architecture: six stages, anisotropic early kernels/strides, ResNet-D style residual skips, trilinear decoder upsampling, and mean overlap reconstruction.

Older checkpoints trained before this architecture fix are loaded through the legacy model path for auditing only. They should not be used as evidence for the fixed official-plan-aligned implementation.

If the official 3D fullres model does not fit alongside other active jobs, `--activation_checkpointing` can be enabled. This recomputes intermediate activations during backward to reduce peak VRAM; it does not change the model topology, patch size, batch size, loss, optimizer, scheduler, validation, or inference settings.

## 3. Stage 2 AFP Fine-Tuning With Encoder Checkpoint

```bash
python -m imagepasnet_repro.train \
  --stage afp \
  --data_root /path/to/SynthRAD2025_Task2 \
  --output_dir runs/imagepasnet_HN \
  --region HN \
  --pretrained_checkpoint runs/imagepasnet_HN/checkpoints/best_l1.pth \
  --afp_encoder_checkpoint /path/to/anatomy_encoder.pth \
  --l1_weight 5.0 \
  --afp_weight 1.0 \
  --max_epochs 500 \
  --initial_lr 0.001 \
  --amp
```

The provided AFP checkpoint must be compatible with the included 3D AFP encoder interface, or with a compatible state dict containing `layer1` to `layer4` features.

Outputs include:

- `runs/imagepasnet_HN/checkpoints/best_afp.pth`
- `runs/imagepasnet_HN/checkpoints/best_afp_loss.pth`
- `runs/imagepasnet_HN/checkpoints/latest_afp.pth`
- `runs/imagepasnet_HN/logs/afp_log.csv`
- `runs/imagepasnet_HN/logs/afp_log.jsonl`

## 4. Stage 2 Without AFP Checkpoint

```bash
python -m imagepasnet_repro.train \
  --stage afp \
  --data_root /path/to/SynthRAD2025_Task2 \
  --output_dir runs/imagepasnet_HN \
  --region HN \
  --pretrained_checkpoint runs/imagepasnet_HN/checkpoints/best_l1.pth \
  --afp_mode none \
  --max_epochs 500 \
  --initial_lr 0.001 \
  --amp
```

This is L1-only fine-tuning. The log explicitly records:

```text
AFP checkpoint not provided; running L1-only fine-tuning.
```

Optional non-official fallback:

```bash
--afp_mode image_gradient
```

This uses a masked 3D image-gradient L1 term. It is AFP-style only and should not be described as the official AFP feature loss.

## 5. Single-Case Inference

```bash
python -m imagepasnet_repro.inference \
  --checkpoint runs/imagepasnet_HN/checkpoints/best_afp.pth \
  --input_cbct /path/to/case_xxx/cbct.mha \
  --input_mask /path/to/case_xxx/mask.mha \
  --stats_json runs/imagepasnet_HN/stats.json \
  --output_path outputs/case_xxx_sct.mha \
  --patch_size 56 192 192 \
  --step_size 0.3
```

The output is denormalized to HU, clamped to `[-1024, 3071]`, set to air outside the mask by default, and saved with the CBCT spatial metadata.

Checkpoints created before the `features_per_stage`, `encoder_blocks_per_stage`, and `decoder_blocks_per_stage` fields were added are loaded by single-case inference as legacy one-block transpose-upsampling models. They are useful for auditing old results, but they are not outputs of the fixed official-plan-aligned implementation.

## 6. Validation Batch Inference

```bash
python -m imagepasnet_repro.batch_inference \
  --checkpoint runs/imagepasnet_HN/checkpoints/best_afp.pth \
  --data_root /path/to/SynthRAD2025_Task2 \
  --split_json runs/imagepasnet_HN/split.json \
  --stats_json runs/imagepasnet_HN/stats.json \
  --output_dir runs/imagepasnet_HN/val_predictions \
  --split val \
  --region HN \
  --patch_size 56 192 192 \
  --step_size 0.3
```

## 7. Metrics

```bash
python -m imagepasnet_repro.evaluate \
  --pred_dir runs/imagepasnet_HN/val_predictions \
  --data_root /path/to/SynthRAD2025_Task2 \
  --split_json runs/imagepasnet_HN/split.json \
  --split val \
  --region HN \
  --output_csv runs/imagepasnet_HN/metrics/per_case_metrics.csv \
  --output_json runs/imagepasnet_HN/metrics/summary_metrics.json
```

Metrics are computed in HU space:

- masked MAE
- masked RMSE
- masked PSNR
- optional slice-wise SSIM if `scikit-image` is installed

If prediction, CT, and mask geometry differs, evaluation raises an error and does not silently resample.

## Resume

Resume stage 1 or stage 2 from a compatible checkpoint:

```bash
python -m imagepasnet_repro.train \
  --stage l1 \
  --data_root /path/to/SynthRAD2025_Task2 \
  --output_dir runs/imagepasnet_HN \
  --region HN \
  --resume runs/imagepasnet_HN/checkpoints/latest.pth \
  --amp
```

Checkpoints contain model, optimizer, scheduler, epoch, best metric, config, stats path, and split path.

## Smoke Test

The smoke test creates random temporary `.mha` volumes and runs:

1. prepare
2. train for 1 epoch
3. single-case inference
4. validation batch inference
5. metric computation

Run it on the server:

```bash
ssh sj200
cd /18T/HRA/ct/recon_experimient/ImagePasNet
PATH=/18T/envs/ctrecon-cu118/bin:$PATH /18T/envs/ctrecon-cu118/bin/python -m pytest tests/test_smoke_imagepasnet_repro.py -q
```

Current verified result:

```text
4 passed
```

## Differences From Official ImagePasNet

- No official ImagePasNet checkpoint is included.
- No official private or limited Center D data composition is reproduced.
- No guarantee of the official exact split.
- AFP requires a user-provided equivalent anatomy feature network checkpoint.
- Without an AFP checkpoint, stage 2 can only run L1 fine-tuning or the non-official image-gradient fallback.
- The 3D nnResU-Net is still implemented locally rather than importing the external `dynamic_network_architectures` package, but its default topology now follows the available official 3D fullres plan fields.

## Preview Runs

For previews or quick checks, keep the formal configuration semantics unchanged. Reduce data volume only, such as the number of cases or sampled batches. Do not replace the model structure, input resolution, crop strategy, loss, optimizer, learning-rate schedule, epoch budget, validation flow, inference method, or metrics with cheaper approximations.

## Fix Notes

The June 2026 fixed implementation addresses the main issues found in the first ImagePasNet-style run:

- Patch sampling is now epoch-aware. The same seed still gives reproducible training, but epoch 2 no longer repeats exactly the same crop sequence as epoch 1.
- Training augmentation is off by default. The previous hard-coded flip augmentation did not match the public MRCT trainer and was also fixed by the static sampler.
- Sliding-window inference uses mean overlap reconstruction by default, matching the public prediction command's `--rec mean` behavior.
- The default U-Net decoder no longer uses transposed convolution upsampling. It uses the official trilinear upsampling path followed by convolutional channel projection.
- The default model now uses the official six-stage residual layout, anisotropic kernels/strides, a stem convolution, ResNet-D style skip handling, and encoder/decoder block counts from `nnResUNetPlans`.
- The local official-plan model has been checked against the public `dynamic_network_architectures` `ResidualUNet` instantiation for the same 3D fullres plan: both have `122,270,917` trainable parameters and `92` `Conv3d` layers.
- Activation checkpointing is available as an explicit memory-only training option for constrained shared-GPU runs.
- Old checkpoints from `runs/imagepasnet_ALL` were trained with the previous static-sampling, one-block, transpose-upsampling implementation. Retrain from scratch before treating new metrics as fixed-model results.
