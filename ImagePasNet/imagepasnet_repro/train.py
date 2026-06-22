from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import PatchDataset, cases_from_split, default_patch_size, load_volume_sample
from .io import discover_cases, select_cases_by_ids
from .losses import AFPLoss, masked_l1
from .models import NNResUNet3D
from .models.nnresunet3d import (
    OFFICIAL_CHANNEL_MULTIPLIERS,
)
from .prepare import run_prepare
from .preprocessing import denormalize_ct
from .sliding_window import sliding_window_predict
from .utils import append_jsonl, ensure_dir, parse_int_tuple, read_json, set_global_seed, write_yaml_like


def build_model(
    base_channels: int = 32,
    channel_multipliers: tuple[int, ...] = OFFICIAL_CHANNEL_MULTIPLIERS,
    blocks_per_stage: int | tuple[int, ...] | None = None,
    encoder_blocks_per_stage: int | tuple[int, ...] | None = None,
    decoder_blocks_per_stage: int | tuple[int, ...] | None = None,
    kernel_sizes: tuple[tuple[int, int, int], ...] | None = None,
    strides: tuple[tuple[int, int, int], ...] | None = None,
    conv_bias: bool = True,
    upsample_mode: str = "trilinear",
    deep_supervision: bool = False,
    activation_checkpointing: bool = False,
) -> NNResUNet3D:
    return NNResUNet3D(
        in_channels=1,
        out_channels=1,
        base_channels=base_channels,
        channel_multipliers=channel_multipliers,
        blocks_per_stage=blocks_per_stage,
        encoder_blocks_per_stage=encoder_blocks_per_stage,
        decoder_blocks_per_stage=decoder_blocks_per_stage,
        kernel_sizes=kernel_sizes,
        strides=strides,
        conv_bias=conv_bias,
        upsample_mode=upsample_mode,
        deep_supervision=deep_supervision,
        activation_checkpointing=activation_checkpointing,
    )


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, momentum: float) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True)


def build_scheduler(optimizer: torch.optim.Optimizer, max_epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
    max_epochs = max(int(max_epochs), 1)

    def poly(epoch: int) -> float:
        return float((1.0 - min(epoch, max_epochs) / max_epochs) ** 0.9)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=poly)


def default_config(
    *,
    stage: str,
    region: str,
    patch_size: tuple[int, int, int],
    base_channels: int,
    channel_multipliers: tuple[int, ...],
    features_per_stage: tuple[int, ...],
    encoder_blocks_per_stage: tuple[int, ...],
    decoder_blocks_per_stage: tuple[int, ...],
    kernel_sizes: tuple[tuple[int, int, int], ...],
    strides: tuple[tuple[int, int, int], ...],
    conv_bias: bool,
    upsample_mode: str,
    max_epochs: int,
    batch_size: int,
    samples_per_epoch: int,
    augment: bool,
    initial_lr: float,
    momentum: float,
    weight_decay: float,
    amp: bool,
    activation_checkpointing: bool,
    grad_clip: float,
    step_size: float,
    weighting: str,
    l1_weight: float,
    afp_weight: float,
    afp_mode: str,
) -> dict[str, Any]:
    return {
        "recipe_name": "medical_3d_reconstruction_unet",
        "task": "medical_image_reconstruction",
        "stage": stage,
        "model": {
            "name": "nnresunet3d",
            "family": "medical_3d_reconstruction_unet",
            "spatial_dims": 3,
            "dimensionality": "3d",
            "conv_dim": "Conv3d",
            "norm": "InstanceNorm3d",
            "activation": "LeakyReLU",
            "output_activation": "none",
            "base_channels": base_channels,
            "channel_multipliers": list(channel_multipliers),
            "features_per_stage": list(features_per_stage),
            "encoder_blocks_per_stage": list(encoder_blocks_per_stage),
            "decoder_blocks_per_stage": list(decoder_blocks_per_stage),
            "kernel_sizes": [list(v) for v in kernel_sizes],
            "strides": [list(v) for v in strides],
            "conv_bias": conv_bias,
            "upsample_mode": upsample_mode,
            "activation_checkpointing": activation_checkpointing,
            "deep_supervision": False,
            "official_plan": "nnResUNetPlans 3d_fullres Dataset925_SynthRAD2025Task2_CBCT2CT",
            "input_shape_convention": "[B, C, D, H, W]",
        },
        "data": {
            "is_volumetric": True,
            "normalization": "dataset_level_z_score_separate_cbct_ct",
            "mask_outside_mode": "air_hu_then_normalize",
            "patch_size": list(patch_size),
            "patch_sampling": {"foreground_prob": 0.8, "background_prob": 0.2},
            "spacing_handling": "keep",
            "region": region,
        },
        "loss": {
            "name": "masked_l1" if stage == "l1" else "masked_l1_plus_afp",
            "l1_weight": l1_weight,
            "afp_weight": afp_weight,
            "afp_mode": afp_mode,
        },
        "optimizer": {
            "name": "SGD",
            "lr": initial_lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "nesterov": True,
        },
        "scheduler": {"name": "polynomial_decay", "power": 0.9, "warmup": "none"},
        "training": {
            "max_epochs": max_epochs,
            "batch_size": batch_size,
            "samples_per_epoch": samples_per_epoch,
            "augmentation": "flip_xy" if augment else "none",
            "amp": amp,
            "activation_checkpointing": activation_checkpointing,
            "grad_clip": grad_clip,
        },
        "validation": {
            "inference_mode": "sliding_window_3d",
            "sliding_window": True,
            "sliding_window_step_size": step_size,
            "sliding_window_overlap": 1.0 - step_size,
            "volume_aggregation": "gaussian_weighted_average" if weighting == "gaussian" else "mean",
            "primary_metric": "val_mae_masked_hu",
            "metric_mode": "min",
        },
        "metrics": ["masked_mae_hu", "masked_mae_norm", "psnr_hu_optional", "ssim_optional"],
    }


def _device(device: str) -> torch.device:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return torch.device(device)


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_metric: float,
    config: dict[str, Any],
    stats_path: Path,
    split_path: Path,
) -> None:
    ensure_dir(path.parent)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": int(epoch),
            "best_metric": float(best_metric),
            "config": config,
            "stats_path": str(stats_path),
            "split_path": str(split_path),
        },
        path,
    )


def _append_csv(path: Path, row: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


@torch.no_grad()
def validate_full_volume(
    model: torch.nn.Module,
    val_cases: list,
    stats: dict[str, float],
    patch_size: tuple[int, int, int],
    step_size: float,
    device: torch.device,
    weighting: str = "average",
    afp_loss: AFPLoss | None = None,
    l1_weight: float = 1.0,
    afp_weight: float = 0.0,
) -> dict[str, float]:
    mae_hu: list[float] = []
    mae_norm: list[float] = []
    total_loss: list[float] = []
    for case in val_cases:
        sample = load_volume_sample(case, stats)
        cbct = torch.from_numpy(sample.cbct[None]).float()
        pred_norm = sliding_window_predict(
            model,
            cbct,
            patch_size,
            step_size=step_size,
            device=device,
            weighting=weighting,
        )[0, 0].numpy()
        pred_hu = denormalize_ct(pred_norm, stats["ct_mean"], stats["ct_std"])
        target_hu = denormalize_ct(sample.ct, stats["ct_mean"], stats["ct_std"])
        mask = sample.mask > 0
        if not np.any(mask):
            continue
        case_mae_hu = float(np.mean(np.abs(pred_hu[mask] - target_hu[mask])))
        case_mae_norm = float(np.mean(np.abs(pred_norm[mask] - sample.ct[mask])))
        mae_hu.append(case_mae_hu)
        mae_norm.append(case_mae_norm)
        pred_t = torch.from_numpy(pred_norm[None, None]).float().to(device)
        target_t = torch.from_numpy(sample.ct[None, None]).float().to(device)
        mask_t = torch.from_numpy(sample.mask[None, None]).float().to(device)
        l1 = masked_l1(pred_t, target_t, mask_t)
        extra = afp_loss(pred_t, target_t, mask_t) if afp_loss is not None else pred_t.new_tensor(0.0)
        total_loss.append(float((l1_weight * l1 + afp_weight * extra).detach().cpu()))
    if not mae_hu:
        return {"val_mae_masked_hu": float("inf"), "val_mae_norm": float("inf"), "val_total_loss": float("inf")}
    return {
        "val_mae_masked_hu": float(np.mean(mae_hu)),
        "val_mae_norm": float(np.mean(mae_norm)),
        "val_total_loss": float(np.mean(total_loss)),
    }


def run_training(
    *,
    stage: str,
    data_root: Path,
    output_dir: Path,
    region: str = "ALL",
    train_ratio: float = 0.9,
    seed: int = 42,
    file_names: tuple[str, str, str] = ("cbct.mha", "ct.mha", "mask.mha"),
    overwrite_split: bool = False,
    pretrained_checkpoint: Path | None = None,
    resume: Path | None = None,
    afp_encoder_checkpoint: Path | None = None,
    afp_feature_layers: tuple[str, ...] = ("layer1", "layer2", "layer3", "layer4"),
    afp_mode: str = "none",
    l1_weight: float = 5.0,
    afp_weight: float = 1.0,
    patch_size: tuple[int, int, int] | None = None,
    batch_size: int = 2,
    max_epochs: int | None = None,
    samples_per_epoch: int = 250,
    initial_lr: float | None = None,
    momentum: float = 0.99,
    weight_decay: float = 3e-5,
    validation_interval: int = 10,
    checkpoint_interval: int = 50,
    base_channels: int = 32,
    channel_multipliers: tuple[int, ...] = OFFICIAL_CHANNEL_MULTIPLIERS,
    blocks_per_stage: int | tuple[int, ...] | None = None,
    encoder_blocks_per_stage: int | tuple[int, ...] | None = None,
    decoder_blocks_per_stage: int | tuple[int, ...] | None = None,
    kernel_sizes: tuple[tuple[int, int, int], ...] | None = None,
    strides: tuple[tuple[int, int, int], ...] | None = None,
    conv_bias: bool = True,
    upsample_mode: str = "trilinear",
    num_workers: int = 8,
    augment: bool = False,
    amp: bool = True,
    activation_checkpointing: bool = False,
    grad_clip: float = 12.0,
    step_size: float = 0.3,
    weighting: str = "average",
    device: str = "cuda",
) -> None:
    if stage not in {"l1", "afp"}:
        raise ValueError(f"stage must be l1 or afp, got {stage}")
    if patch_size is None:
        patch_size = default_patch_size(region)
    if max_epochs is None:
        max_epochs = 1500 if stage == "l1" else 500
    if initial_lr is None:
        initial_lr = 0.01 if stage == "l1" else 0.001

    output_dir = ensure_dir(Path(output_dir))
    split_path = output_dir / "split.json"
    stats_path = output_dir / "stats.json"
    if not split_path.exists() or not stats_path.exists() or overwrite_split:
        run_prepare(
            data_root=Path(data_root),
            output_dir=output_dir,
            region=region,
            train_ratio=train_ratio,
            seed=seed,
            file_names=file_names,
            overwrite_split=overwrite_split,
        )

    set_global_seed(seed)
    dev = _device(device)
    stats = read_json(stats_path)
    all_cases = discover_cases(Path(data_root), region=region, file_names=file_names)
    split_data = read_json(split_path)
    train_cases = select_cases_by_ids(all_cases, split_data["train_cases"])
    val_cases = select_cases_by_ids(all_cases, split_data["val_cases"]) if split_data.get("val_cases") else train_cases

    model = build_model(
        base_channels=base_channels,
        channel_multipliers=channel_multipliers,
        blocks_per_stage=blocks_per_stage,
        encoder_blocks_per_stage=encoder_blocks_per_stage,
        decoder_blocks_per_stage=decoder_blocks_per_stage,
        kernel_sizes=kernel_sizes,
        strides=strides,
        conv_bias=conv_bias,
        upsample_mode=upsample_mode,
        activation_checkpointing=activation_checkpointing,
    ).to(dev)

    config = default_config(
        stage=stage,
        region=region,
        patch_size=patch_size,
        base_channels=base_channels,
        channel_multipliers=channel_multipliers,
        features_per_stage=tuple(model.features_per_stage),
        encoder_blocks_per_stage=tuple(model.encoder_blocks_per_stage),
        decoder_blocks_per_stage=tuple(model.decoder_blocks_per_stage),
        kernel_sizes=tuple(model.kernel_sizes),
        strides=tuple(model.strides),
        conv_bias=bool(model.conv_bias),
        upsample_mode=upsample_mode,
        max_epochs=max_epochs,
        batch_size=batch_size,
        samples_per_epoch=samples_per_epoch,
        augment=augment,
        initial_lr=initial_lr,
        momentum=momentum,
        weight_decay=weight_decay,
        amp=amp,
        activation_checkpointing=activation_checkpointing,
        grad_clip=grad_clip,
        step_size=step_size,
        weighting=weighting,
        l1_weight=l1_weight,
        afp_weight=afp_weight,
        afp_mode="encoder" if afp_encoder_checkpoint else afp_mode,
    )
    write_yaml_like(output_dir / "config.yaml", config)

    optimizer = build_optimizer(model, lr=initial_lr, weight_decay=weight_decay, momentum=momentum)
    scheduler = build_scheduler(optimizer, max_epochs=max_epochs)
    start_epoch = 1
    best_metric = float("inf")
    best_loss = float("inf")

    if stage == "afp" and pretrained_checkpoint is not None:
        checkpoint = _load_checkpoint(Path(pretrained_checkpoint), dev)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if resume is not None:
        checkpoint = _load_checkpoint(Path(resume), dev)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint.get("best_metric", best_metric))

    dataset = PatchDataset(
        cases=train_cases,
        stats=stats,
        patch_size=patch_size,
        samples_per_epoch=samples_per_epoch,
        seed=seed,
        augment=augment,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(dev.type == "cuda"))
    amp_enabled = bool(amp and dev.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    afp_loss = AFPLoss(
        mode=afp_mode,
        encoder_checkpoint=Path(afp_encoder_checkpoint) if afp_encoder_checkpoint else None,
        feature_layers=afp_feature_layers,
        device=dev,
    )
    if stage == "afp" and afp_encoder_checkpoint is None and afp_mode == "none":
        append_jsonl(output_dir / "logs" / "afp_log.jsonl", {"message": "AFP checkpoint not provided; running L1-only fine-tuning."})

    checkpoints_dir = ensure_dir(output_dir / "checkpoints")
    log_prefix = "train" if stage == "l1" else "afp"
    csv_path = output_dir / "logs" / f"{log_prefix}_log.csv"
    jsonl_path = output_dir / "logs" / f"{log_prefix}_log.jsonl"

    for epoch in range(start_epoch, int(max_epochs) + 1):
        epoch_start = time.time()
        model.train()
        dataset.set_epoch(epoch - 1)
        train_l1_values: list[float] = []
        train_total_values: list[float] = []
        for batch in loader:
            cbct = batch["cbct"].to(dev, non_blocking=True).float()
            ct = batch["ct"].to(dev, non_blocking=True).float()
            mask = batch["mask"].to(dev, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                pred = model(cbct)
                l1 = masked_l1(pred, ct, mask)
                if stage == "l1":
                    total = l1
                else:
                    extra = afp_loss(pred, ct, mask)
                    total = l1_weight * l1 + afp_weight * extra
            scaler.scale(total).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            train_l1_values.append(float(l1.detach().cpu()))
            train_total_values.append(float(total.detach().cpu()))

        metrics = {"val_mae_masked_hu": float("nan"), "val_mae_norm": float("nan"), "val_total_loss": float("nan")}
        if epoch % validation_interval == 0 or epoch == max_epochs:
            metrics = validate_full_volume(
                model,
                val_cases=val_cases,
                stats=stats,
                patch_size=patch_size,
                step_size=step_size,
                device=dev,
                weighting=weighting,
                afp_loss=afp_loss if stage == "afp" else None,
                l1_weight=l1_weight if stage == "afp" else 1.0,
                afp_weight=afp_weight if stage == "afp" else 0.0,
            )
            if metrics["val_mae_masked_hu"] < best_metric:
                best_metric = metrics["val_mae_masked_hu"]
                best_name = "best_l1.pth" if stage == "l1" else "best_afp.pth"
                _save_checkpoint(checkpoints_dir / best_name, model, optimizer, scheduler, epoch, best_metric, config, stats_path, split_path)
            if stage == "afp" and metrics["val_total_loss"] < best_loss:
                best_loss = metrics["val_total_loss"]
                _save_checkpoint(checkpoints_dir / "best_afp_loss.pth", model, optimizer, scheduler, epoch, best_metric, config, stats_path, split_path)

        if epoch % checkpoint_interval == 0 or epoch == max_epochs:
            interval_name = f"checkpoint_epoch_{epoch:04d}.pth"
            _save_checkpoint(checkpoints_dir / interval_name, model, optimizer, scheduler, epoch, best_metric, config, stats_path, split_path)
        latest_name = "latest.pth" if stage == "l1" else "latest_afp.pth"
        _save_checkpoint(checkpoints_dir / latest_name, model, optimizer, scheduler, epoch, best_metric, config, stats_path, split_path)

        lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "lr": lr,
            "train_l1": float(np.mean(train_l1_values)),
            "train_total_loss": float(np.mean(train_total_values)),
            "val_mae_masked_hu": metrics["val_mae_masked_hu"],
            "val_mae_norm": metrics["val_mae_norm"],
            "best_val_mae": best_metric,
            "time": time.time() - epoch_start,
        }
        _append_csv(csv_path, row)
        append_jsonl(jsonl_path, row)
        scheduler.step()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ImagePasNet-style 3D CBCT-to-CT model.")
    parser.add_argument("--stage", required=True, choices=["l1", "afp"])
    parser.add_argument("--data_root", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--region", default="ALL", choices=["HN", "TH", "AB", "ALL"])
    parser.add_argument("--train_ratio", default=0.9, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument("--spacing_mode", default="keep", choices=["keep"])
    parser.add_argument("--file_names", nargs=3, default=("cbct.mha", "ct.mha", "mask.mha"))
    parser.add_argument("--overwrite_split", action="store_true")
    parser.add_argument("--pretrained_checkpoint", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--afp_encoder_checkpoint", type=Path)
    parser.add_argument("--afp_feature_layers", nargs="*", default=["layer1", "layer2", "layer3", "layer4"])
    parser.add_argument("--afp_mode", default="none", choices=["none", "image_gradient", "self_distill"])
    parser.add_argument("--l1_weight", default=5.0, type=float)
    parser.add_argument("--afp_weight", default=1.0, type=float)
    parser.add_argument("--patch_size", nargs=3, type=int)
    parser.add_argument("--batch_size", default=2, type=int)
    parser.add_argument("--max_epochs", type=int)
    parser.add_argument("--samples_per_epoch", default=250, type=int)
    parser.add_argument("--initial_lr", type=float)
    parser.add_argument("--momentum", default=0.99, type=float)
    parser.add_argument("--weight_decay", default=3e-5, type=float)
    parser.add_argument("--validation_interval", default=10, type=int)
    parser.add_argument("--checkpoint_interval", default=50, type=int)
    parser.add_argument("--base_channels", default=32, type=int)
    parser.add_argument("--channel_multipliers", nargs="*", type=int, default=list(OFFICIAL_CHANNEL_MULTIPLIERS))
    parser.add_argument("--blocks_per_stage", nargs="*", type=int, help="Compatibility shorthand for encoder blocks.")
    parser.add_argument("--encoder_blocks_per_stage", nargs="*", type=int)
    parser.add_argument("--decoder_blocks_per_stage", nargs="*", type=int)
    parser.add_argument("--conv_bias", action="store_true", help="Use convolution bias. Enabled by default for official plan alignment.")
    parser.add_argument("--no_conv_bias", action="store_true")
    parser.add_argument("--upsample_mode", default="trilinear", choices=["trilinear", "transpose"])
    parser.add_argument("--augment", action="store_true", help="Enable non-official fixed-axis flip augmentation.")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--activation_checkpointing", action="store_true")
    parser.add_argument("--grad_clip", default=12.0, type=float)
    parser.add_argument("--step_size", default=0.3, type=float)
    parser.add_argument("--weighting", default="average", choices=["average", "gaussian"])
    parser.add_argument("--device", default="cuda")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    amp = True if args.amp else not args.no_amp
    patch_size = tuple(args.patch_size) if args.patch_size else None
    blocks_per_stage = None
    if args.blocks_per_stage:
        blocks_per_stage = args.blocks_per_stage[0] if len(args.blocks_per_stage) == 1 else tuple(args.blocks_per_stage)
    encoder_blocks_per_stage = None
    if args.encoder_blocks_per_stage:
        encoder_blocks_per_stage = (
            args.encoder_blocks_per_stage[0]
            if len(args.encoder_blocks_per_stage) == 1
            else tuple(args.encoder_blocks_per_stage)
        )
    decoder_blocks_per_stage = None
    if args.decoder_blocks_per_stage:
        decoder_blocks_per_stage = (
            args.decoder_blocks_per_stage[0]
            if len(args.decoder_blocks_per_stage) == 1
            else tuple(args.decoder_blocks_per_stage)
        )
    conv_bias = False if args.no_conv_bias else True
    run_training(
        stage=args.stage,
        data_root=args.data_root,
        output_dir=args.output_dir,
        region=args.region,
        train_ratio=args.train_ratio,
        seed=args.seed,
        file_names=tuple(args.file_names),
        overwrite_split=args.overwrite_split,
        pretrained_checkpoint=args.pretrained_checkpoint,
        resume=args.resume,
        afp_encoder_checkpoint=args.afp_encoder_checkpoint,
        afp_feature_layers=tuple(args.afp_feature_layers),
        afp_mode=args.afp_mode,
        l1_weight=args.l1_weight,
        afp_weight=args.afp_weight,
        patch_size=patch_size,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        samples_per_epoch=args.samples_per_epoch,
        initial_lr=args.initial_lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        validation_interval=args.validation_interval,
        checkpoint_interval=args.checkpoint_interval,
        base_channels=args.base_channels,
        channel_multipliers=tuple(args.channel_multipliers),
        blocks_per_stage=blocks_per_stage,
        encoder_blocks_per_stage=encoder_blocks_per_stage,
        decoder_blocks_per_stage=decoder_blocks_per_stage,
        kernel_sizes=None,
        strides=None,
        conv_bias=conv_bias,
        upsample_mode=args.upsample_mode,
        num_workers=args.num_workers,
        augment=args.augment,
        amp=amp,
        activation_checkpointing=args.activation_checkpointing,
        grad_clip=args.grad_clip,
        step_size=args.step_size,
        weighting=args.weighting,
        device=args.device,
    )


if __name__ == "__main__":
    main()
