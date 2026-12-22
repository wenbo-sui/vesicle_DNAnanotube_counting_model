"""Asymmetric 2D-to-3D U-Net: 2D multi-scale encoder -> Channel-to-Depth bridge -> (2+1)D decoder.

Uses factorized (2+1)D convolutions (spatial 3x3 Conv2d + axial 3x1 Conv2d) and factorized
trilinear upsampling so the entire 3D decoder runs natively on Apple Silicon MPS as well as
CUDA and CPU without unsupported Conv3d ops.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pick_num_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ResBlock2D(nn.Module):
    """2D residual block with GroupNorm + SiLU."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False)
        self.norm1 = nn.GroupNorm(_pick_num_groups(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_pick_num_groups(out_ch), out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h = F.relu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.relu(h + residual)


class FactorizedConv3D(nn.Module):
    """(2+1)D factorized 3D convolution: spatial (1, 3, 3) followed by axial (3, 1, 1)."""

    def __init__(self, in_ch: int, out_ch: int, bias: bool = False) -> None:
        super().__init__()
        self.spatial = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.axial = nn.Conv2d(out_ch, out_ch, kernel_size=(3, 1), padding=(1, 0), bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, D, H, W)
        b, c, d, h, w = x.shape
        # Spatial 3x3 across (H, W) for each Z slice
        y = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        y = self.spatial(y)
        out_c = y.shape[1]
        y = y.reshape(b, d, out_c, h, w).permute(0, 3, 2, 1, 4).reshape(b * h, out_c, d, w)
        # Axial 3x1 along Z
        y = self.axial(y)
        y = y.reshape(b, h, out_c, d, w).permute(0, 2, 3, 1, 4).contiguous()
        return y


class Pointwise3D(nn.Module):
    """1x1x1 convolution implemented via 1x1 Conv2d for full MPS/CUDA compatibility."""

    def __init__(self, in_ch: int, out_ch: int, bias: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        y = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        y = self.conv(y)
        out_c = y.shape[1]
        return y.reshape(b, d, out_c, h, w).permute(0, 2, 1, 3, 4).contiguous()


class ResBlock3D(nn.Module):
    """Factorized (2+1)D residual block with GroupNorm + SiLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = FactorizedConv3D(in_ch, out_ch, bias=False)
        self.norm1 = nn.GroupNorm(_pick_num_groups(out_ch), out_ch)
        self.conv2 = FactorizedConv3D(out_ch, out_ch, bias=False)
        self.norm2 = nn.GroupNorm(_pick_num_groups(out_ch), out_ch)
        self.skip = Pointwise3D(in_ch, out_ch, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h = F.relu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.relu(h + residual)


def factorized_trilinear_upsample_2x(x: torch.Tensor) -> torch.Tensor:
    """2x trilinear upsampling decomposed into 2D bilinear (H, W) + 2D bilinear (D, 1)."""
    b, c, d, h, w = x.shape
    # 1. Upsample (H, W) -> (2H, 2W)
    y = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
    y = F.interpolate(y, scale_factor=2.0, mode="bilinear", align_corners=False)
    h2, w2 = y.shape[2], y.shape[3]
    # 2. Upsample D -> 2D
    y = y.reshape(b, d, c, h2, w2).permute(0, 3, 2, 1, 4).reshape(b * h2, c, d, w2)
    y = F.interpolate(y, size=(d * 2, w2), mode="bilinear", align_corners=False)
    return y.reshape(b, h2, c, d * 2, w2).permute(0, 2, 3, 1, 4).contiguous()


class ChannelToDepthBridge(nn.Module):
    """Lift 2D feature map (B, C_2d, H, W) to 3D volume (B, C_3d, D, H, W) via 1x1 conv + reshape."""

    def __init__(self, in_ch_2d: int, out_ch_3d: int, depth: int) -> None:
        super().__init__()
        self.out_ch_3d = out_ch_3d
        self.depth = depth
        self.proj = nn.Conv2d(in_ch_2d, out_ch_3d * depth, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(_pick_num_groups(out_ch_3d), out_ch_3d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        y = self.proj(x).reshape(b, self.out_ch_3d, self.depth, h, w)
        return F.relu(self.norm(y))


class AsymmetricUNet2Dto3D(nn.Module):
    """Asymmetric 2D-Encoder -> Multi-Scale Channel-to-Depth Bridge -> (2+1)D 3D-Decoder.

    Input:
        image_2d: (B, in_channels, H, W)
    Outputs (dict):
        centerline_logits: (B, 1, D, H, W)
        centerline:        (B, 1, D, H, W) in [0, 1]
        tangent_field:     (B, 3, D, H, W) unit vectors (if predict_tangent_field)
        vesicle_logits:    (B, 1, D, H, W) (if predict_vesicle_mask)
        vesicle_mask:      (B, 1, D, H, W) in [0, 1] (if predict_vesicle_mask)
    """

    def __init__(
        self,
        in_channels: int = 1,
        depth_slices: int = 32,
        base_channels_2d: int = 32,
        base_channels_3d: int = 24,
        predict_tangent_field: bool = True,
        predict_vesicle_mask: bool = True,
        predict_multiplicity: bool = True,
    ) -> None:
        super().__init__()
        if depth_slices % 8 != 0:
            raise ValueError(f"depth_slices must be divisible by 8, got {depth_slices}")

        self.depth_slices = depth_slices
        self.predict_tangent_field = predict_tangent_field
        self.predict_vesicle_mask = predict_vesicle_mask
        self.predict_multiplicity = predict_multiplicity

        c2 = base_channels_2d
        c3 = base_channels_3d

        # 2D Multi-Scale Encoder (4 scales: 1x, 1/2x, 1/4x, 1/8x)
        self.enc0 = nn.Sequential(ResBlock2D(in_channels, c2), ResBlock2D(c2, c2))
        self.down1 = nn.Conv2d(c2, c2 * 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc1 = nn.Sequential(ResBlock2D(c2 * 2, c2 * 2), ResBlock2D(c2 * 2, c2 * 2))
        self.down2 = nn.Conv2d(c2 * 2, c2 * 4, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = nn.Sequential(ResBlock2D(c2 * 4, c2 * 4), ResBlock2D(c2 * 4, c2 * 4))
        self.down3 = nn.Conv2d(c2 * 4, c2 * 8, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc3 = nn.Sequential(
            ResBlock2D(c2 * 8, c2 * 8, dilation=1),
            ResBlock2D(c2 * 8, c2 * 8, dilation=2),
        )

        # Multi-Scale Channel-to-Depth Bridges
        self.bridge3 = ChannelToDepthBridge(c2 * 8, c3 * 4, depth_slices // 8)
        self.bridge2 = ChannelToDepthBridge(c2 * 4, c3 * 3, depth_slices // 4)
        self.bridge1 = ChannelToDepthBridge(c2 * 2, c3 * 2, depth_slices // 2)
        self.bridge0 = ChannelToDepthBridge(c2, c3, depth_slices)

        # 3D Factorized Decoder
        self.dec3 = ResBlock3D(c3 * 4, c3 * 4)
        self.dec2 = ResBlock3D(c3 * 4 + c3 * 3, c3 * 3)
        self.dec1 = ResBlock3D(c3 * 3 + c3 * 2, c3 * 2)
        self.dec0 = ResBlock3D(c3 * 2 + c3, c3)

        # Multi-Task Output Heads
        self.head_centerline = Pointwise3D(c3, 1, bias=True)
        # Initialize centerline bias negative for sparse foreground (~2% positive voxels)
        nn.init.constant_(self.head_centerline.conv.bias, -2.5)

        if predict_tangent_field:
            self.head_tangent = Pointwise3D(c3, 3, bias=True)
        else:
            self.head_tangent = None

        if predict_vesicle_mask:
            self.head_vesicle = Pointwise3D(c3, 1, bias=True)
        else:
            self.head_vesicle = None

        if predict_multiplicity:
            self.head_multiplicity = Pointwise3D(c3, 1, bias=True)
            nn.init.normal_(self.head_multiplicity.conv.weight, mean=0.0, std=0.01)
            # 0.5 + ReLU(0.55) = 1.05 -> starts near single-strand (1.0) inside active linear ReLU region
            nn.init.constant_(self.head_multiplicity.conv.bias, 0.55)
        else:
            self.head_multiplicity = None

    def forward(self, image_2d: torch.Tensor) -> dict[str, torch.Tensor]:
        # 2D Encoding
        s0 = self.enc0(image_2d)
        s1 = self.enc1(self.down1(s0))
        s2 = self.enc2(self.down2(s1))
        s3 = self.enc3(self.down3(s2))

        # Channel-to-Depth Lifting + 3D Decoding
        v3 = self.dec3(self.bridge3(s3))

        v2 = factorized_trilinear_upsample_2x(v3)
        v2 = self.dec2(torch.cat([v2, self.bridge2(s2)], dim=1))

        v1 = factorized_trilinear_upsample_2x(v2)
        v1 = self.dec1(torch.cat([v1, self.bridge1(s1)], dim=1))

        v0 = factorized_trilinear_upsample_2x(v1)
        v0 = self.dec0(torch.cat([v0, self.bridge0(s0)], dim=1))

        # Output Heads
        centerline_logits = self.head_centerline(v0)
        outputs: dict[str, torch.Tensor] = {
            "centerline_logits": centerline_logits,
            "centerline": torch.sigmoid(centerline_logits),
        }

        if self.head_tangent is not None:
            raw_tan = self.head_tangent(v0)
            outputs["tangent_field"] = F.normalize(raw_tan, p=2, dim=1, eps=1e-6)

        if self.head_vesicle is not None:
            ves_logits = self.head_vesicle(v0)
            outputs["vesicle_logits"] = ves_logits
            outputs["vesicle_mask"] = torch.sigmoid(ves_logits)

        if self.head_multiplicity is not None:
            raw_mult = self.head_multiplicity(v0)
            outputs["multiplicity"] = 0.5 + F.relu(raw_mult)

        return outputs
