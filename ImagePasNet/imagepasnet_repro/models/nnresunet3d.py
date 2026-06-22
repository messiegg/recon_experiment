from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


OFFICIAL_CHANNEL_MULTIPLIERS = (1, 2, 4, 8, 10, 10)
OFFICIAL_KERNEL_SIZES = ((1, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3))
OFFICIAL_STRIDES = ((1, 1, 1), (1, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2), (1, 2, 2))
OFFICIAL_ENCODER_BLOCKS = (1, 3, 4, 6, 6, 6)
OFFICIAL_DECODER_BLOCKS = (2, 2, 2, 2, 2)


def _triple(value: int | Sequence[int]) -> tuple[int, int, int]:
    if isinstance(value, int):
        return (int(value), int(value), int(value))
    result = tuple(int(v) for v in value)
    if len(result) != 3:
        raise ValueError(f"Expected a 3D value, got {value}")
    return result


def _stage_tuple(
    value: int | Sequence[int] | None,
    length: int,
    *,
    name: str,
    default: Sequence[int] | None = None,
) -> tuple[int, ...]:
    if value is None:
        if default is not None and len(default) == length:
            return tuple(int(v) for v in default)
        return tuple(2 for _ in range(length))
    if isinstance(value, int):
        return tuple(int(value) for _ in range(length))
    result = tuple(int(v) for v in value)
    if len(result) != length:
        raise ValueError(f"{name} must have {length} entries, got {len(result)}")
    return result


def _kernel_sizes(value: Sequence[Sequence[int]] | None, n_stages: int) -> tuple[tuple[int, int, int], ...]:
    if value is None:
        if n_stages == len(OFFICIAL_KERNEL_SIZES):
            return OFFICIAL_KERNEL_SIZES
        return tuple((1, 3, 3) if stage == 0 else (3, 3, 3) for stage in range(n_stages))
    result = tuple(_triple(v) for v in value)
    if len(result) != n_stages:
        raise ValueError(f"kernel_sizes must have {n_stages} entries, got {len(result)}")
    return result


def _strides(value: Sequence[Sequence[int]] | None, n_stages: int) -> tuple[tuple[int, int, int], ...]:
    if value is None:
        if n_stages == len(OFFICIAL_STRIDES):
            return OFFICIAL_STRIDES
        return tuple((1, 1, 1) if stage == 0 else (2, 2, 2) for stage in range(n_stages))
    result = tuple(_triple(v) for v in value)
    if len(result) != n_stages:
        raise ValueError(f"strides must have {n_stages} entries, got {len(result)}")
    return result


def _has_stride(stride: tuple[int, int, int]) -> bool:
    return any(v != 1 for v in stride)


def _conv_padding(kernel_size: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(v // 2 for v in kernel_size)


class ConvNormAct3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        *,
        bias: bool = True,
        activate: bool = True,
    ) -> None:
        super().__init__()
        kernel_size = _triple(kernel_size)
        stride = _triple(stride)
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=_conv_padding(kernel_size),
            bias=bias,
        )
        self.norm = nn.InstanceNorm3d(out_channels, eps=1e-5, affine=True)
        self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True) if activate else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResidualBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        *,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        stride = _triple(stride)
        self.stride = stride
        self.conv1 = ConvNormAct3D(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            bias=conv_bias,
            activate=True,
        )
        self.conv2 = ConvNormAct3D(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            bias=conv_bias,
            activate=False,
        )
        self.final_act = nn.LeakyReLU(negative_slope=0.01, inplace=True)

        skip_ops: list[nn.Module] = []
        if _has_stride(stride):
            skip_ops.append(nn.AvgPool3d(kernel_size=stride, stride=stride))
        if in_channels != out_channels:
            skip_ops.append(ConvNormAct3D(in_channels, out_channels, kernel_size=1, stride=1, bias=False, activate=False))
        self.skip = nn.Sequential(*skip_ops) if skip_ops else nn.Identity()

    @property
    def final_norm(self) -> nn.InstanceNorm3d:
        return self.conv2.norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.conv2(self.conv1(x))
        return self.final_act(out + residual)


class ResidualStage3D(nn.Module):
    def __init__(
        self,
        n_blocks: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        initial_stride: int | Sequence[int],
        *,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        if int(n_blocks) < 1:
            raise ValueError("n_blocks must be at least 1")
        blocks = [
            ResidualBlock3D(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=initial_stride,
                conv_bias=conv_bias,
            )
        ]
        for _ in range(1, int(n_blocks)):
            blocks.append(
                ResidualBlock3D(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    conv_bias=conv_bias,
                )
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class UpsampleAndConv3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: Sequence[int], *, conv_bias: bool = True) -> None:
        super().__init__()
        self.stride = _triple(stride)
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=conv_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride[0] > 1:
            x = F.interpolate(x, scale_factor=(self.stride[0], 1, 1), mode="trilinear", align_corners=True)
        if self.stride[1] > 1:
            x = F.interpolate(x, scale_factor=(1, self.stride[1], 1), mode="trilinear", align_corners=True)
        if self.stride[2] > 1:
            x = F.interpolate(x, scale_factor=(1, 1, self.stride[2]), mode="trilinear", align_corners=True)
        return self.conv(x)


class LegacyResidualBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act1 = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        )
        self.act2 = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act2(out + identity)


class InterpolateUpBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.channel_proj = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
        x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)
        return self.channel_proj(x)


def _make_legacy_residual_stage(in_channels: int, out_channels: int, blocks_per_stage: int) -> nn.Sequential:
    blocks = [LegacyResidualBlock3D(in_channels, out_channels)]
    for _ in range(1, blocks_per_stage):
        blocks.append(LegacyResidualBlock3D(out_channels, out_channels))
    return nn.Sequential(*blocks)


class LegacyNNResUNet3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        channel_multipliers: tuple[int, ...] = (1, 2, 4, 8, 10),
        blocks_per_stage: int = 1,
        upsample_mode: str = "transpose",
        deep_supervision: bool = False,
    ) -> None:
        super().__init__()
        if len(channel_multipliers) < 2:
            raise ValueError("channel_multipliers must contain at least two stages")
        if int(blocks_per_stage) < 1:
            raise ValueError("blocks_per_stage must be at least 1")
        if upsample_mode not in {"trilinear", "transpose"}:
            raise ValueError(f"Unsupported upsample_mode={upsample_mode}; expected trilinear or transpose")
        self.deep_supervision = bool(deep_supervision)
        self.blocks_per_stage = int(blocks_per_stage)
        self.upsample_mode = upsample_mode
        channels = [int(base_channels * m) for m in channel_multipliers]
        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        prev = in_channels
        for idx, ch in enumerate(channels):
            self.encoders.append(_make_legacy_residual_stage(prev, ch, self.blocks_per_stage))
            if idx < len(channels) - 1:
                self.downsamples.append(nn.Conv3d(ch, channels[idx + 1], kernel_size=3, stride=2, padding=1))
            prev = channels[idx + 1] if idx < len(channels) - 1 else ch

        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        reversed_channels = list(reversed(channels))
        current = reversed_channels[0]
        for skip_ch in reversed_channels[1:]:
            if self.upsample_mode == "transpose":
                self.upsamples.append(nn.ConvTranspose3d(current, skip_ch, kernel_size=2, stride=2))
            else:
                self.upsamples.append(InterpolateUpBlock3D(current, skip_ch))
            self.decoders.append(_make_legacy_residual_stage(skip_ch * 2, skip_ch, self.blocks_per_stage))
            current = skip_ch
        self.head = nn.Conv3d(channels[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        out = x
        for idx, encoder in enumerate(self.encoders):
            out = encoder(out)
            skips.append(out)
            if idx < len(self.downsamples):
                out = self.downsamples[idx](out)

        skips = skips[:-1][::-1]
        for upsample, decoder, skip in zip(self.upsamples, self.decoders, skips):
            if isinstance(upsample, InterpolateUpBlock3D):
                out = upsample(out, size=skip.shape[2:])
            else:
                out = upsample(out)
            if out.shape[2:] != skip.shape[2:]:
                out = F.interpolate(out, size=skip.shape[2:], mode="trilinear", align_corners=False)
            out = torch.cat([out, skip], dim=1)
            out = decoder(out)
        return self.head(out)


class NNResUNet3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        channel_multipliers: tuple[int, ...] = OFFICIAL_CHANNEL_MULTIPLIERS,
        features_per_stage: Sequence[int] | None = None,
        blocks_per_stage: int | Sequence[int] | None = None,
        encoder_blocks_per_stage: int | Sequence[int] | None = None,
        decoder_blocks_per_stage: int | Sequence[int] | None = None,
        kernel_sizes: Sequence[Sequence[int]] | None = None,
        strides: Sequence[Sequence[int]] | None = None,
        conv_bias: bool = True,
        upsample_mode: str = "trilinear",
        deep_supervision: bool = False,
        initialize_weights: bool = True,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if features_per_stage is None:
            if len(channel_multipliers) < 2:
                raise ValueError("channel_multipliers must contain at least two stages")
            features_per_stage = tuple(int(base_channels * m) for m in channel_multipliers)
        else:
            features_per_stage = tuple(int(v) for v in features_per_stage)
        if len(features_per_stage) < 2:
            raise ValueError("features_per_stage must contain at least two stages")
        if upsample_mode not in {"trilinear", "transpose"}:
            raise ValueError(f"Unsupported upsample_mode={upsample_mode}; expected trilinear or transpose")

        n_stages = len(features_per_stage)
        if encoder_blocks_per_stage is None:
            encoder_blocks_per_stage = blocks_per_stage
        self.encoder_blocks_per_stage = _stage_tuple(
            encoder_blocks_per_stage,
            n_stages,
            name="encoder_blocks_per_stage",
            default=OFFICIAL_ENCODER_BLOCKS,
        )
        self.decoder_blocks_per_stage = _stage_tuple(
            decoder_blocks_per_stage,
            n_stages - 1,
            name="decoder_blocks_per_stage",
            default=OFFICIAL_DECODER_BLOCKS,
        )
        self.kernel_sizes = _kernel_sizes(kernel_sizes, n_stages)
        self.strides = _strides(strides, n_stages)
        self.features_per_stage = tuple(features_per_stage)
        self.channel_multipliers = tuple(int(round(ch / base_channels)) for ch in self.features_per_stage)
        self.base_channels = int(base_channels)
        self.conv_bias = bool(conv_bias)
        self.deep_supervision = bool(deep_supervision)
        self.upsample_mode = upsample_mode
        self.blocks_per_stage = self.encoder_blocks_per_stage
        self.activation_checkpointing = bool(activation_checkpointing)

        self.stem = ConvNormAct3D(in_channels, self.features_per_stage[0], self.kernel_sizes[0], stride=1, bias=self.conv_bias)
        self.encoder_stages = nn.ModuleList()
        prev = self.features_per_stage[0]
        for stage, out_channels_stage in enumerate(self.features_per_stage):
            self.encoder_stages.append(
                ResidualStage3D(
                    self.encoder_blocks_per_stage[stage],
                    prev,
                    out_channels_stage,
                    kernel_size=self.kernel_sizes[stage],
                    initial_stride=self.strides[stage],
                    conv_bias=self.conv_bias,
                )
            )
            prev = out_channels_stage

        self.upsamples = nn.ModuleList()
        self.decoder_stages = nn.ModuleList()
        self.seg_layers = nn.ModuleList()
        reversed_features = list(reversed(self.features_per_stage))
        reversed_strides = list(reversed(self.strides[1:]))
        reversed_kernels = list(reversed(self.kernel_sizes[:-1]))
        for stage, (below_features, skip_features, stride, kernel_size) in enumerate(
            zip(reversed_features[:-1], reversed_features[1:], reversed_strides, reversed_kernels)
        ):
            if self.upsample_mode == "transpose":
                self.upsamples.append(
                    nn.ConvTranspose3d(
                        below_features,
                        skip_features,
                        kernel_size=stride,
                        stride=stride,
                        bias=self.conv_bias,
                    )
                )
            else:
                self.upsamples.append(UpsampleAndConv3D(below_features, skip_features, stride, conv_bias=self.conv_bias))
            self.decoder_stages.append(
                ResidualStage3D(
                    self.decoder_blocks_per_stage[stage],
                    skip_features * 2,
                    skip_features,
                    kernel_size=kernel_size,
                    initial_stride=1,
                    conv_bias=self.conv_bias,
                )
            )
            self.seg_layers.append(nn.Conv3d(skip_features, out_channels, kernel_size=1, bias=True))

        if initialize_weights:
            self.apply(self._initialize_module)
            for module in self.modules():
                if isinstance(module, ResidualBlock3D):
                    nn.init.constant_(module.final_norm.weight, 0)
                    nn.init.constant_(module.final_norm.bias, 0)

    @staticmethod
    def _initialize_module(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
            nn.init.kaiming_normal_(module.weight, a=1e-2)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.InstanceNorm3d):
            if module.weight is not None:
                nn.init.constant_(module.weight, 1)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def _run_stage(self, stage: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.activation_checkpointing and self.training and torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(stage, x, use_reentrant=False)
        return stage(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        out = self.stem(x)
        for encoder in self.encoder_stages:
            out = self._run_stage(encoder, out)
            skips.append(out)

        out = skips[-1]
        decoder_skips = skips[:-1][::-1]
        for upsample, decoder, skip in zip(self.upsamples, self.decoder_stages, decoder_skips):
            out = upsample(out)
            if out.shape[2:] != skip.shape[2:]:
                out = F.interpolate(out, size=skip.shape[2:], mode="trilinear", align_corners=True)
            out = torch.cat((out, skip), dim=1)
            out = self._run_stage(decoder, out)
        return self.seg_layers[-1](out)
