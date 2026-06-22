from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .models.afp_encoder import load_basic_afp_encoder, resize_mask

EPS = 1e-8


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    mask = mask.to(dtype=pred.dtype)
    loss = torch.abs(pred - target) * mask
    return loss.sum() / (mask.sum() + eps)


def gradient_3d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dz = x[:, :, 1:, :, :] - x[:, :, :-1, :, :]
    dy = x[:, :, :, 1:, :] - x[:, :, :, :-1, :]
    dx = x[:, :, :, :, 1:] - x[:, :, :, :, :-1]
    return dz, dy, dx


def masked_gradient_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred_grads = gradient_3d(pred)
    target_grads = gradient_3d(target)
    masks = (
        mask[:, :, 1:, :, :] * mask[:, :, :-1, :, :],
        mask[:, :, :, 1:, :] * mask[:, :, :, :-1, :],
        mask[:, :, :, :, 1:] * mask[:, :, :, :, :-1],
    )
    losses = [masked_l1(p, t, m) for p, t, m in zip(pred_grads, target_grads, masks)]
    return sum(losses) / len(losses)


class AFPLoss(nn.Module):
    def __init__(
        self,
        mode: str = "none",
        encoder_checkpoint: Path | None = None,
        feature_layers: tuple[str, ...] = ("layer1", "layer2", "layer3", "layer4"),
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.feature_layers = feature_layers
        self.encoder: nn.Module | None = None
        if encoder_checkpoint is not None:
            if device is None:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.mode = "encoder"
            self.encoder = load_basic_afp_encoder(str(encoder_checkpoint), device)
        elif mode not in {"none", "image_gradient", "self_distill"}:
            raise ValueError(f"Unsupported afp_mode={mode}")

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return pred.new_tensor(0.0)
        if self.mode == "image_gradient":
            return masked_gradient_l1(pred, target, mask)
        if self.mode == "self_distill":
            smooth_pred = F.avg_pool3d(pred, kernel_size=3, stride=1, padding=1)
            smooth_target = F.avg_pool3d(target, kernel_size=3, stride=1, padding=1)
            return masked_l1(smooth_pred, smooth_target, mask)
        if self.mode == "encoder":
            if self.encoder is None:
                raise RuntimeError("AFP encoder mode requested but encoder is not loaded")
            pred_features = self.encoder(pred)
            with torch.no_grad():
                target_features = self.encoder(target)
            losses = []
            for layer in self.feature_layers:
                if layer not in pred_features or layer not in target_features:
                    raise KeyError(f"AFP feature layer {layer} not produced by encoder")
                feature_mask = resize_mask(mask, pred_features[layer])
                losses.append(masked_l1(pred_features[layer], target_features[layer], feature_mask))
            return sum(losses) / max(len(losses), 1)
        raise RuntimeError(f"Unhandled AFP mode: {self.mode}")
