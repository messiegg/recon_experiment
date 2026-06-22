from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def compute_start_positions(length: int, patch: int, step_size: float) -> list[int]:
    if patch <= 0:
        raise ValueError(f"patch must be positive, got {patch}")
    if length <= patch:
        return [0]
    stride = max(1, int(round(patch * float(step_size))))
    starts = list(range(0, max(length - patch, 0) + 1, stride))
    last = length - patch
    if starts[-1] != last:
        starts.append(last)
    return starts


def gaussian_weight(patch_size: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    coords = []
    for size in patch_size:
        center = (size - 1) / 2.0
        sigma = max(size / 8.0, 1.0)
        axis = torch.arange(size, device=device, dtype=torch.float32)
        coords.append(torch.exp(-0.5 * ((axis - center) / sigma) ** 2))
    weight = coords[0][:, None, None] * coords[1][None, :, None] * coords[2][None, None, :]
    weight = weight / weight.max().clamp_min(1e-8)
    return weight[None, None]


def _pad_to_patch(x: torch.Tensor, patch_size: tuple[int, int, int]) -> tuple[torch.Tensor, tuple[int, int, int]]:
    d, h, w = x.shape[-3:]
    pd = max(0, patch_size[0] - d)
    ph = max(0, patch_size[1] - h)
    pw = max(0, patch_size[2] - w)
    if pd or ph or pw:
        x = F.pad(x, (0, pw, 0, ph, 0, pd))
    return x, (d, h, w)


def _predict_once(
    model: torch.nn.Module,
    volume: torch.Tensor,
    patch_size: tuple[int, int, int],
    step_size: float,
    weighting: str = "average",
) -> torch.Tensor:
    padded, original_shape = _pad_to_patch(volume, patch_size)
    _, _, d, h, w = padded.shape
    output = torch.zeros_like(padded)
    counts = torch.zeros_like(padded)
    if weighting == "gaussian":
        weight = gaussian_weight(patch_size, padded.device).to(dtype=padded.dtype)
    elif weighting == "average":
        weight = torch.ones((1, 1, *patch_size), device=padded.device, dtype=padded.dtype)
    else:
        raise ValueError(f"Unsupported weighting={weighting}; expected gaussian or average")

    d_starts = compute_start_positions(d, patch_size[0], step_size)
    h_starts = compute_start_positions(h, patch_size[1], step_size)
    w_starts = compute_start_positions(w, patch_size[2], step_size)
    for zd in d_starts:
        for yh in h_starts:
            for xw in w_starts:
                patch = padded[:, :, zd : zd + patch_size[0], yh : yh + patch_size[1], xw : xw + patch_size[2]]
                pred = model(patch)
                output[:, :, zd : zd + patch_size[0], yh : yh + patch_size[1], xw : xw + patch_size[2]] += pred * weight
                counts[:, :, zd : zd + patch_size[0], yh : yh + patch_size[1], xw : xw + patch_size[2]] += weight
    output = output / counts.clamp_min(1e-8)
    od, oh, ow = original_shape
    return output[:, :, :od, :oh, :ow]


@torch.no_grad()
def sliding_window_predict(
    model: torch.nn.Module,
    volume: torch.Tensor,
    patch_size: tuple[int, int, int],
    step_size: float = 0.3,
    device: torch.device | str = "cuda",
    tta: bool = False,
    weighting: str = "average",
) -> torch.Tensor:
    model.eval()
    device = torch.device(device)
    if volume.ndim == 4:
        volume = volume[None]
    if volume.ndim != 5:
        raise ValueError(f"Expected volume shape [C,D,H,W] or [B,C,D,H,W], got {tuple(volume.shape)}")
    volume = volume.to(device)
    pred = _predict_once(model, volume, patch_size, step_size, weighting=weighting)
    if tta:
        flipped_w = torch.flip(volume, dims=[-1])
        pred += torch.flip(_predict_once(model, flipped_w, patch_size, step_size, weighting=weighting), dims=[-1])
        flipped_h = torch.flip(volume, dims=[-2])
        pred += torch.flip(_predict_once(model, flipped_h, patch_size, step_size, weighting=weighting), dims=[-2])
        pred = pred / 3.0
    return pred.cpu()
