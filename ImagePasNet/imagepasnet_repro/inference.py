from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .io import read_image, write_image_like
from .models import LegacyNNResUNet3D, NNResUNet3D
from .preprocessing import (
    HU_MIN,
    apply_mask_outside_air_hu,
    clip_hu,
    denormalize_ct,
    normalize,
)
from .sliding_window import sliding_window_predict
from .utils import ensure_dir, parse_int_tuple, read_json


def _load_model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config: dict[str, Any] = checkpoint.get("config", {})
    model_cfg = config.get("model", {})
    if "features_per_stage" in model_cfg or "encoder_blocks_per_stage" in model_cfg:
        model = NNResUNet3D(
            in_channels=1,
            out_channels=1,
            base_channels=int(model_cfg.get("base_channels", 32)),
            channel_multipliers=tuple(model_cfg.get("channel_multipliers", [1, 2, 4, 8, 10, 10])),
            features_per_stage=tuple(model_cfg["features_per_stage"]) if "features_per_stage" in model_cfg else None,
            encoder_blocks_per_stage=tuple(model_cfg.get("encoder_blocks_per_stage", [1, 3, 4, 6, 6, 6])),
            decoder_blocks_per_stage=tuple(model_cfg.get("decoder_blocks_per_stage", [2, 2, 2, 2, 2])),
            kernel_sizes=tuple(tuple(v) for v in model_cfg.get("kernel_sizes", [])) or None,
            strides=tuple(tuple(v) for v in model_cfg.get("strides", [])) or None,
            conv_bias=bool(model_cfg.get("conv_bias", True)),
            upsample_mode=str(model_cfg.get("upsample_mode", "trilinear")),
            deep_supervision=bool(model_cfg.get("deep_supervision", False)),
        )
    else:
        model = LegacyNNResUNet3D(
            in_channels=1,
            out_channels=1,
            base_channels=int(model_cfg.get("base_channels", 32)),
            channel_multipliers=tuple(model_cfg.get("channel_multipliers", [1, 2, 4, 8, 10])),
            blocks_per_stage=int(model_cfg.get("blocks_per_stage", 1)),
            upsample_mode=str(model_cfg.get("upsample_mode", "transpose")),
            deep_supervision=bool(model_cfg.get("deep_supervision", False)),
        )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


def run_inference(
    *,
    checkpoint: Path,
    input_cbct: Path,
    input_mask: Path,
    stats_json: Path,
    output_path: Path,
    patch_size: tuple[int, int, int],
    step_size: float = 0.3,
    tta: bool = False,
    device: str = "cuda",
    weighting: str = "average",
    mask_outside_output_air: bool = True,
) -> Path:
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    stats = read_json(Path(stats_json))
    cbct, cbct_image = read_image(Path(input_cbct))
    mask, mask_image = read_image(Path(input_mask))
    if cbct_image.GetSize() != mask_image.GetSize():
        raise ValueError(f"CBCT/mask size mismatch: {input_cbct} vs {input_mask}")
    cbct = clip_hu(cbct)
    mask = (mask > 0).astype(np.float32)
    cbct = apply_mask_outside_air_hu(cbct, mask)
    cbct_norm = normalize(cbct, stats["cbct_mean"], stats["cbct_std"])
    model = _load_model_from_checkpoint(Path(checkpoint), dev)
    volume = torch.from_numpy(cbct_norm[None]).float()
    pred_norm = sliding_window_predict(
        model=model,
        volume=volume,
        patch_size=patch_size,
        step_size=step_size,
        device=dev,
        tta=tta,
        weighting=weighting,
    )[0, 0].numpy()
    pred_hu = denormalize_ct(pred_norm, stats["ct_mean"], stats["ct_std"])
    if mask_outside_output_air:
        pred_hu[mask <= 0] = HU_MIN
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    write_image_like(output_path, pred_hu, cbct_image)
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Single-case ImagePasNet-style CBCT-to-sCT inference.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input_cbct", required=True, type=Path)
    parser.add_argument("--input_mask", required=True, type=Path)
    parser.add_argument("--stats_json", required=True, type=Path)
    parser.add_argument("--output_path", required=True, type=Path)
    parser.add_argument("--patch_size", nargs=3, required=True, type=int)
    parser.add_argument("--step_size", default=0.3, type=float)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weighting", default="average", choices=["average", "gaussian"])
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    output_path = run_inference(
        checkpoint=args.checkpoint,
        input_cbct=args.input_cbct,
        input_mask=args.input_mask,
        stats_json=args.stats_json,
        output_path=args.output_path,
        patch_size=parse_int_tuple(tuple(args.patch_size)),
        step_size=args.step_size,
        tta=args.tta,
        device=args.device,
        weighting=args.weighting,
    )
    print(f"output_path={output_path}")


if __name__ == "__main__":
    main()
