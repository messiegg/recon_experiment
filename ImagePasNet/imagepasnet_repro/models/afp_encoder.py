from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class BasicAFPEncoder3D(nn.Module):
    """Small 3D encoder used when a compatible AFP state_dict is provided."""

    def __init__(self, in_channels: int = 1, base_channels: int = 16) -> None:
        super().__init__()
        self.layer1 = self._block(in_channels, base_channels)
        self.layer2 = self._block(base_channels, base_channels * 2, stride=2)
        self.layer3 = self._block(base_channels * 2, base_channels * 4, stride=2)
        self.layer4 = self._block(base_channels * 4, base_channels * 8, stride=2)

    @staticmethod
    def _block(in_channels: int, out_channels: int, stride: int = 1) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = {}
        for name in ("layer1", "layer2", "layer3", "layer4"):
            x = getattr(self, name)(x)
            features[name] = x
        return features


def load_basic_afp_encoder(checkpoint_path: str, device: torch.device) -> BasicAFPEncoder3D:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    model = BasicAFPEncoder3D()
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def resize_mask(mask: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
    if mask.shape[2:] == feature.shape[2:]:
        return mask
    return F.interpolate(mask, size=feature.shape[2:], mode="nearest")
