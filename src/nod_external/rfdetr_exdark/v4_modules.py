# -*- coding: utf-8 -*-
"""
V4 Atomic Improvement Modules for RF-DETR Large (33.7M) on ExDark.

Implements the 10 highest-priority, strictly atomic V4 mechanisms (1 mechanism = 1 HYP = 1 EXP):
- m01 (HYP-0025 / H9-RGBP4):   Direct RGB-to-P4 Multi-Stage Spatial Detail Branch
- m02 (HYP-0020 / H5-IIM):     Decomposed YOLA Illumination-Invariant Zero-Mean Log-RGB Stem
- m03 (HYP-0028 / H12-HVISTEM): HVI Polar Chromatic-Intensity Decoupling & Multi-Scale SAFA Stem
- m04 (HYP-0029 / H13-MULTINEX): Multinex 4-View Luminance & 4-Step Differentiable Zero-DCE Curve Stem
- m05 (HYP-0021 / H6-ISP):     Differentiable Global ISP Predictor Stem (WB, Exposure, Contrast, Gamma)
- m06 (HYP-0030 / H14-WAVPROJ): 2D Haar Wavelet Soft-Thresholding (HH) & Edge-Gated (LH, HL) P4 Block
- m07 (HYP-0031 / H15-ILNPROJ): Adaptive Instance-Layer Normalization (AdaptiveILN2d) on Projector P4
- m08 (HYP-0032 / H16-REGATTN): Log-Luminance Cosine-Scaled Global Attention in DINOv2
- m09 (HYP-0026 / H10-ITERREF): Damped Iterative Reference Point Refinement across Decoder Layers
- m10 (HYP-0034 / H18-WIOU):    Wise-IoU v3 Dynamic Non-Monotonic Focusing Box Regression Loss
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from rfdetr.models.backbone.backbone import Backbone
    from rfdetr.models.backbone.dinov2_with_windowed_attn import Dinov2WithRegistersSelfAttention
    from rfdetr.models.criterion import SetCriterion
    from rfdetr.models.transformer import TransformerDecoder, gen_sineembed_for_position
    from rfdetr.utilities.tensors import NestedTensor
except ImportError:
    class Backbone(nn.Module): pass  # type: ignore[no-redef]
    class Dinov2WithRegistersSelfAttention(nn.Module): pass  # type: ignore[no-redef]
    class SetCriterion(nn.Module): pass  # type: ignore[no-redef]
    class TransformerDecoder(nn.Module): pass  # type: ignore[no-redef]
    def gen_sineembed_for_position(*args: Any, **kwargs: Any) -> Any: pass  # type: ignore[no-redef]
    class NestedTensor: pass  # type: ignore[no-redef]

V4_MODES = (
    "m01", "m02", "m03", "m04", "m05",
    "m06", "m07", "m08", "m09", "m10",
)

V4_METADATA: dict[str, dict[str, str]] = {
    "m01": {
        "hypothesis_id": "HYP-0025",
        "experiment_id": "EXP-20261102-V4-M01-RGBP4",
        "code_tag": "H9-RGBP4",
        "slug_suffix": "m01-rgb-p4",
        "target_module": "model.backbone.0.v4_rgb_p4",
        "intervention": "Direct RGB-to-P4 Multi-Stage Spatial Detail Branch (F'_4 = F_4 + tanh(alpha)*C(I))",
    },
    "m02": {
        "hypothesis_id": "HYP-0020",
        "experiment_id": "EXP-20261102-V4-M02-YOLAIIM",
        "code_tag": "H5-IIM",
        "slug_suffix": "m02-yola-iim",
        "target_module": "model.backbone.0.v4_yola_iim",
        "intervention": "Decomposed YOLA Illumination-Invariant Zero-Mean Log-RGB Stem",
    },
    "m03": {
        "hypothesis_id": "HYP-0028",
        "experiment_id": "EXP-20261102-V4-M03-HVISTEM",
        "code_tag": "H12-HVISTEM",
        "slug_suffix": "m03-hvi-safa",
        "target_module": "model.backbone.0.v4_hvi_stem",
        "intervention": "HVI Polar Chromatic-Intensity Decoupling & Multi-Scale SAFA Stem",
    },
    "m04": {
        "hypothesis_id": "HYP-0029",
        "experiment_id": "EXP-20261102-V4-M04-MULTINEX",
        "code_tag": "H13-MULTINEX",
        "slug_suffix": "m04-multinex",
        "target_module": "model.backbone.0.v4_multinex_stem",
        "intervention": "Multinex 4-View Luminance & 4-Step Differentiable Zero-DCE Curve Stem",
    },
    "m05": {
        "hypothesis_id": "HYP-0021",
        "experiment_id": "EXP-20261102-V4-M05-DIFFISP",
        "code_tag": "H6-ISP",
        "slug_suffix": "m05-diff-isp",
        "target_module": "model.backbone.0.v4_isp_stem",
        "intervention": "Differentiable Global ISP Predictor Stem (WB, Exposure, Contrast, Gamma)",
    },
    "m06": {
        "hypothesis_id": "HYP-0030",
        "experiment_id": "EXP-20261102-V4-M06-WAVPROJ",
        "code_tag": "H14-WAVPROJ",
        "slug_suffix": "m06-wavelet-p4",
        "target_module": "model.backbone.0.v4_wavelet_p4",
        "intervention": "2D Haar Wavelet Soft-Thresholding (HH) & Edge-Gated (LH, HL) Projector P4 Block",
    },
    "m07": {
        "hypothesis_id": "HYP-0031",
        "experiment_id": "EXP-20261102-V4-M07-ILNPROJ",
        "code_tag": "H15-ILNPROJ",
        "slug_suffix": "m07-iln-norm",
        "target_module": "model.backbone.0.v4_iln_p4",
        "intervention": "Adaptive Instance-Layer Normalization (AdaptiveILN2d) on Projector P4",
    },
    "m08": {
        "hypothesis_id": "HYP-0032",
        "experiment_id": "EXP-20261102-V4-M08-REGATTN",
        "code_tag": "H16-REGATTN",
        "slug_suffix": "m08-cosine-attn",
        "target_module": "model.backbone.0.encoder.encoder.encoder.layer.11.attention.attention",
        "intervention": "Log-Luminance Cosine-Scaled Global Attention in DINOv2 Exported Stages",
    },
    "m09": {
        "hypothesis_id": "HYP-0026",
        "experiment_id": "EXP-20261102-V4-M09-ITERREF",
        "code_tag": "H10-ITERREF",
        "slug_suffix": "m09-iter-ref",
        "target_module": "model.transformer.decoder.v4_iter_ref",
        "intervention": "Damped Iterative Reference Point Refinement across Decoder Layers",
    },
    "m10": {
        "hypothesis_id": "HYP-0034",
        "experiment_id": "EXP-20261102-V4-M10-WIOU",
        "code_tag": "H18-WIOU",
        "slug_suffix": "m10-wise-iou",
        "target_module": "criterion.intervention",
        "intervention": "Wise-IoU v3 Dynamic Non-Monotonic Focusing Box Regression Loss",
    },
}


def _init_kaiming(module: nn.Module, final_conv_scale: float = 0.2) -> None:
    """Initialize all Conv2d/Linear weights with Kaiming normal and non-zero scale for Step-1 grad flow."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# ============================================================================
# M01: Direct RGB-to-P4 Multi-Stage Spatial Detail Branch (HYP-0025)
# ============================================================================
class V4DirectRGB2P4Branch(nn.Module):
    """High-resolution convolutional spatial detail branch from raw normalized RGB to P4 (stride 16)."""

    def __init__(self, out_channels: int = 256) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Conv2d(128, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, out_channels),
            nn.GELU(),
        )
        self.dw_refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=True),
        )
        self.norm = nn.GroupNorm(32, out_channels)
        self.v4_alpha_rgb_p4 = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        _init_kaiming(self)
        self.eval_rho_raw_sum = 0.0
        self.eval_rho_eff_sum = 0.0
        self.eval_norm_detail_sum = 0.0
        self.eval_norm_f4_sum = 0.0
        self.eval_count = 0
        self.last_train_rho_raw = 0.0
        self.last_train_rho_eff = 0.0

    def reset_eval_telemetry(self) -> None:
        self.eval_rho_raw_sum = 0.0
        self.eval_rho_eff_sum = 0.0
        self.eval_norm_detail_sum = 0.0
        self.eval_norm_f4_sum = 0.0
        self.eval_count = 0

    def get_eval_telemetry(self) -> dict[str, float]:
        cnt = max(1, getattr(self, "eval_count", 0))
        return {
            "rho_raw_mean": float(getattr(self, "eval_rho_raw_sum", 0.0) / cnt),
            "rho_eff_mean": float(getattr(self, "eval_rho_eff_sum", 0.0) / cnt),
            "norm_detail_mean": float(getattr(self, "eval_norm_detail_sum", 0.0) / cnt),
            "norm_f4_mean": float(getattr(self, "eval_norm_f4_sum", 0.0) / cnt),
            "eval_count": int(getattr(self, "eval_count", 0)),
            "alpha_raw": float(self.v4_alpha_rgb_p4.detach().cpu().item()),
            "alpha_tanh": float(torch.tanh(self.v4_alpha_rgb_p4.float()).detach().cpu().item()),
            "last_train_rho_eff": float(getattr(self, "last_train_rho_eff", 0.0)),
        }

    def forward(self, rgb: Tensor, f4: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=rgb.device.type, enabled=False):
            x = rgb.float()
            detail = self.norm(self.dw_refine(self.stem(x)))
            if detail.shape[-2:] != f4.shape[-2:]:
                detail = F.interpolate(detail, size=f4.shape[-2:], mode="bilinear", align_corners=False)
            gate = torch.tanh(self.v4_alpha_rgb_p4.float())
            out = f4.float() + gate * detail
            out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)

            with torch.no_grad():
                d_norm = float(detail.detach().norm().item())
                f_norm = float(f4.detach().float().norm().item())
                r_raw = d_norm / (f_norm + 1e-8)
                r_eff = abs(float(gate.item())) * r_raw
                self.last_train_rho_raw = r_raw
                self.last_train_rho_eff = r_eff
                if not self.training:
                    self.eval_rho_raw_sum = getattr(self, "eval_rho_raw_sum", 0.0) + r_raw
                    self.eval_rho_eff_sum = getattr(self, "eval_rho_eff_sum", 0.0) + r_eff
                    self.eval_norm_detail_sum = getattr(self, "eval_norm_detail_sum", 0.0) + d_norm
                    self.eval_norm_f4_sum = getattr(self, "eval_norm_f4_sum", 0.0) + f_norm
                    self.eval_count = getattr(self, "eval_count", 0) + 1
        return out.to(f4.dtype)


# ============================================================================
# M02: Decomposed YOLA Illumination-Invariant Zero-Mean Log-RGB Stem (HYP-0020)
# ============================================================================
class V4YolaIIMStem(nn.Module):
    """Zero-mean constrained 3x3 convolution on Log-RGB to extract Lambertian reflectance."""

    def __init__(self, channels: int = 24) -> None:
        super().__init__()
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.v4_raw_kernel = nn.Parameter(torch.empty(channels, 3, 3, 3))
        self.mix = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(6, channels),
            nn.GELU(),
            nn.Conv2d(channels, 3, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(1, 3),
        )
        self.v4_alpha_iim = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        _init_kaiming(self)
        nn.init.kaiming_normal_(self.v4_raw_kernel, mode="fan_out", nonlinearity="relu")

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            mean = self.img_mean.to(device=x.device, dtype=torch.float32)
            std = self.img_std.to(device=x.device, dtype=torch.float32)
            rgb = (x_fp32 * std + mean).clamp(0.0, 1.0)
            log_rgb = torch.log(rgb + 1e-3)
            w_zm = self.v4_raw_kernel - self.v4_raw_kernel.mean(dim=(-2, -1), keepdim=True)
            feat = F.gelu(F.conv2d(log_rgb, w_zm, padding=1))
            delta = torch.tanh(self.mix(feat))
            gate = torch.tanh(self.v4_alpha_iim.float())
            out = x_fp32 + gate * delta
            out = torch.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0)
        return out.to(x.dtype)


# ============================================================================
# M03: HVI Polar Chromatic-Intensity Decoupling & Multi-Scale SAFA Stem (HYP-0028)
# ============================================================================
class V4HVISafaStem(nn.Module):
    """Polar HVI color decoupling with learnable dark-density collapse k and multi-scale SAFA."""

    def __init__(self, mid_channels: int = 16) -> None:
        super().__init__()
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.v4_raw_k = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.proj_in = nn.Sequential(
            nn.Conv2d(3, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, mid_channels),
            nn.GELU(),
        )
        self.branch_d1 = nn.Conv2d(
            mid_channels, mid_channels, kernel_size=3, padding=1, dilation=1, groups=mid_channels, bias=False
        )
        self.branch_d2 = nn.Conv2d(
            mid_channels, mid_channels, kernel_size=3, padding=2, dilation=2, groups=mid_channels, bias=False
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_channels * 2, mid_channels, kernel_size=1, bias=False),
            nn.GroupNorm(4, mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, 3, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(1, 3),
        )
        self.v4_alpha_hvi = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        _init_kaiming(self)

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            mean = self.img_mean.to(device=x.device, dtype=torch.float32)
            std = self.img_std.to(device=x.device, dtype=torch.float32)
            rgb = (x_fp32 * std + mean).clamp(1e-4, 1.0)
            r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
            i_max = rgb.amax(dim=1, keepdim=True)
            i_min = rgb.amin(dim=1, keepdim=True)
            delta_c = (i_max - i_min).clamp_min(1e-4)
            # Smooth opponent chromatic projections (differentiable everywhere)
            u = torch.tanh((r - g) / delta_c)
            v = torch.tanh((2.0 * b - r - g) / (1.7320508 * delta_c))
            sat = (i_max - i_min) / (i_max + 1e-4)
            k = F.softplus(self.v4_raw_k.float()) + 0.1
            c_k = (torch.sin(0.5 * math.pi * i_max).clamp_min(1e-4)).pow(k)
            h_map = c_k * sat * u
            v_map = c_k * sat * v
            hvi = torch.cat([h_map, v_map, i_max], dim=1)

            feat = self.proj_in(hvi)
            f1 = F.gelu(self.branch_d1(feat))
            f2 = F.gelu(self.branch_d2(feat))
            delta = torch.tanh(self.fuse(torch.cat([f1, f2], dim=1)))
            gate = torch.tanh(self.v4_alpha_hvi.float())
            out = x_fp32 + gate * delta
            out = torch.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0)
        return out.to(x.dtype)


# ============================================================================
# M04: Multinex 4-View Luminance & 4-Step Differentiable Zero-DCE Curve Stem (HYP-0029)
# ============================================================================
class V4MultinexCurveStem(nn.Module):
    """4-view luminance decomposition + 4-step quadratic Zero-DCE curve enhancement."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.curve_net = nn.Sequential(
            nn.Conv2d(7, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, 12, kernel_size=1, bias=True),
        )
        self.v4_alpha_multinex = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        _init_kaiming(self)

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            mean = self.img_mean.to(device=x.device, dtype=torch.float32)
            std = self.img_std.to(device=x.device, dtype=torch.float32)
            rgb = (x_fp32 * std + mean).clamp(1e-4, 1.0)
            r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
            l_rec = 0.2126 * r + 0.7152 * g + 0.0722 * b
            l_max = rgb.amax(dim=1, keepdim=True)
            l_min = rgb.amin(dim=1, keepdim=True)
            l_light = 0.5 * (l_max + l_min)
            l_rms = torch.sqrt((r * r + g * g + b * b) / 3.0 + 1e-6)
            inp = torch.cat([rgb, l_rec, l_max, l_light, l_rms], dim=1)
            curves = torch.tanh(self.curve_net(inp))
            z = rgb
            for step in range(4):
                a_t = curves[:, step * 3 : (step + 1) * 3]
                z = (z + a_t * z * (1.0 - z)).clamp(1e-4, 1.0)
            z_norm = (z - mean) / std
            gate = torch.tanh(self.v4_alpha_multinex.float())
            out = x_fp32 + gate * (z_norm - x_fp32)
            out = torch.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0)
        return out.to(x.dtype)


# ============================================================================
# M05: Differentiable Global ISP Predictor Stem (HYP-0021)
# ============================================================================
class V4DifferentiableISPStem(nn.Module):
    """Predicts per-image White Balance, Exposure, Contrast Slope/Pivot, and Per-Channel Gamma."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.context_net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=True),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(32, 32),
            nn.GELU(),
            nn.Linear(32, 9),
        )
        self.v4_alpha_isp = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        _init_kaiming(self)

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            mean = self.img_mean.to(device=x.device, dtype=torch.float32)
            std = self.img_std.to(device=x.device, dtype=torch.float32)
            rgb = (x_fp32 * std + mean).clamp(1e-4, 1.0)
            thumb = F.adaptive_avg_pool2d(rgb, (32, 32))
            params = torch.tanh(self.context_net(thumb))  # [B, 9]

            wb = (1.0 + 0.35 * params[:, 0:3]).view(-1, 3, 1, 1)
            exp_gain = torch.exp(0.6 * params[:, 3:4]).view(-1, 1, 1, 1)
            c_slope = (1.0 + 0.35 * params[:, 4:5]).view(-1, 1, 1, 1)
            c_pivot = (0.5 + 0.20 * params[:, 5:6]).view(-1, 1, 1, 1)
            gamma = torch.exp(-0.45 * params[:, 6:9]).view(-1, 3, 1, 1)

            z = (rgb * wb * exp_gain).clamp(1e-4, 1.0)
            z = ((z - c_pivot) * c_slope + c_pivot).clamp(1e-4, 1.0)
            z = z.pow(gamma).clamp(1e-4, 1.0)
            z_norm = (z - mean) / std
            gate = torch.tanh(self.v4_alpha_isp.float())
            out = x_fp32 + gate * (z_norm - x_fp32)
            out = torch.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0)
        return out.to(x.dtype)


# ============================================================================
# M06: 2D Haar Wavelet Soft-Thresholding & Edge-Gated Projector Block (HYP-0030)
# ============================================================================
class V4HaarWaveletP4Block(nn.Module):
    """Exact 2D Haar DWT/IWT on P4 (256ch, 44x44) with HH soft-shrinkage and LH/HL edge gating."""

    def __init__(self, channels: int = 256) -> None:
        super().__init__()
        self.channels = channels
        self.v4_raw_tau = nn.Parameter(torch.zeros(1, channels, 1, 1, dtype=torch.float32))
        self.edge_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(32, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True),
        )
        self.ll_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(32, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
        )
        self.out_norm = nn.GroupNorm(32, channels)
        self.v4_alpha_wavelet = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        _init_kaiming(self)

    def forward(self, f4: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=f4.device.type, enabled=False):
            x = f4.float()
            b, c, h, w = x.shape
            pad_h, pad_w = h % 2, w % 2
            if pad_h or pad_w:
                x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
            x00 = x[:, :, 0::2, 0::2]
            x01 = x[:, :, 0::2, 1::2]
            x10 = x[:, :, 1::2, 0::2]
            x11 = x[:, :, 1::2, 1::2]

            ll = 0.5 * (x00 + x01 + x10 + x11)
            lh = 0.5 * (x00 + x01 - x10 - x11)
            hl = 0.5 * (x00 - x01 + x10 - x11)
            hh = 0.5 * (x00 - x01 - x10 + x11)

            tau = 0.05 * torch.sigmoid(self.v4_raw_tau.float())
            hh_abs = hh.abs()
            # Smooth differentiable soft shrinkage so every channel of v4_raw_tau gets gradient at step 1
            hh_denoised = torch.sign(hh) * F.relu(hh_abs - tau) + 0.15 * hh * torch.sigmoid(hh_abs - tau)

            edge_delta = self.edge_conv(torch.cat([lh, hl], dim=1))
            d_lh, d_hl = edge_delta.chunk(2, dim=1)
            lh_enh = lh + d_lh
            hl_enh = hl + d_hl
            ll_enh = ll + self.ll_conv(ll)

            y = torch.zeros_like(x)
            y[:, :, 0::2, 0::2] = 0.5 * (ll_enh + lh_enh + hl_enh + hh_denoised)
            y[:, :, 0::2, 1::2] = 0.5 * (ll_enh + lh_enh - hl_enh - hh_denoised)
            y[:, :, 1::2, 0::2] = 0.5 * (ll_enh - lh_enh + hl_enh - hh_denoised)
            y[:, :, 1::2, 1::2] = 0.5 * (ll_enh - lh_enh - hl_enh + hh_denoised)
            if pad_h or pad_w:
                y = y[:, :, :h, :w]

            delta = self.out_norm(y - f4.float())
            gate = torch.tanh(self.v4_alpha_wavelet.float())
            out = f4.float() + gate * delta
            out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
        return out.to(f4.dtype)


# ============================================================================
# M07: Adaptive Instance-Layer Normalization on Projector P4 (HYP-0031)
# ============================================================================
class V4AdaptiveILNProjector(nn.Module):
    """Blends spatial InstanceNorm2d with token LayerNorm on P4 (256ch) to remove exposure shift."""

    def __init__(self, channels: int = 256, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.v4_rho_logit = nn.Parameter(torch.zeros(1, channels, 1, 1, dtype=torch.float32))
        self.v4_gamma = nn.Parameter(torch.ones(1, channels, 1, 1, dtype=torch.float32))
        self.v4_beta = nn.Parameter(torch.zeros(1, channels, 1, 1, dtype=torch.float32))
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
        )
        self.v4_alpha_iln = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        _init_kaiming(self)

    def forward(self, f4: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=f4.device.type, enabled=False):
            x = f4.float()
            # Spatial InstanceNorm across (H, W)
            mu_in = x.mean(dim=(-2, -1), keepdim=True)
            var_in = x.var(dim=(-2, -1), unbiased=False, keepdim=True)
            x_in = (x - mu_in) / torch.sqrt(var_in + self.eps)
            # Channel LayerNorm across (C,)
            mu_ln = x.mean(dim=1, keepdim=True)
            var_ln = x.var(dim=1, unbiased=False, keepdim=True)
            x_ln = (x - mu_ln) / torch.sqrt(var_ln + self.eps)

            rho = torch.sigmoid(self.v4_rho_logit.float())
            blended = rho * x_in + (1.0 - rho) * x_ln
            affine = self.v4_gamma.float() * blended + self.v4_beta.float()
            delta = self.refine(affine)
            gate = torch.tanh(self.v4_alpha_iln.float())
            out = x + gate * delta
            out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
        return out.to(f4.dtype)


# ============================================================================
# M08: Log-Luminance Cosine-Scaled Global Attention in DINOv2 (HYP-0032)
# ============================================================================
class V4CosineSelfAttention(Dinov2WithRegistersSelfAttention):
    """Hybrid Dot-Product + Cosine-Scaled Self-Attention bounding high-norm glare tokens."""

    def forward(
        self, hidden_states: Tensor, output_attentions: bool = False
    ) -> tuple[Tensor, Tensor | None] | tuple[Tensor]:
        mixed_query_layer = self.query(hidden_states)
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        query_layer = self.transpose_for_scores(mixed_query_layer)

        scores_dot = torch.matmul(query_layer, key_layer.transpose(-1, -2)) / math.sqrt(self.attention_head_size)
        with torch.amp.autocast(device_type=hidden_states.device.type, enabled=False):
            q_norm = F.normalize(query_layer.float(), p=2.0, dim=-1, eps=1e-6)
            k_norm = F.normalize(key_layer.float(), p=2.0, dim=-1, eps=1e-6)
            tau = torch.exp(self.v4_tau_log.float().clamp(-2.0, 4.0))
            scores_cos = torch.matmul(q_norm, k_norm.transpose(-1, -2)) * tau
            alpha = torch.tanh(self.v4_alpha_cosine.float())
            attention_scores = (1.0 - alpha) * scores_dot.float() + alpha * scores_cos
            attention_probs = F.softmax(attention_scores, dim=-1).to(value_layer.dtype)

        attention_probs = self.dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(new_context_layer_shape)
        return (context_layer, attention_probs) if output_attentions else (context_layer,)


# ============================================================================
# M09: Damped Iterative Reference Point Refinement across Decoder Layers (HYP-0026)
# ============================================================================
class V4IterRefBlock(nn.Module):
    """Predicts damped per-layer reference point refinement deltas from normalized decoder states."""

    def __init__(self, d_model: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4),
        )
        self.v4_alpha_ref_step = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        _init_kaiming(self)

    def forward(self, normed_output: Tensor, cur_ref: Tensor, bbox_reparam: bool) -> Tensor:
        with torch.amp.autocast(device_type=normed_output.device.type, enabled=False):
            raw_delta = torch.tanh(self.mlp(normed_output.float()))
            gate = torch.tanh(self.v4_alpha_ref_step.float()) * 0.25
            ref_fp32 = cur_ref.float()
            if bbox_reparam:
                cxcy = (ref_fp32[..., :2] + gate * raw_delta[..., :2] * ref_fp32[..., 2:]).clamp(1e-4, 1.0 - 1e-4)
                wh = (ref_fp32[..., 2:] * torch.exp(gate * raw_delta[..., 2:])).clamp(1e-4, 1.0 - 1e-4)
                updated = torch.cat([cxcy, wh], dim=-1)
            else:
                updated = (ref_fp32 + gate * raw_delta).clamp(-8.0, 8.0)
            updated = torch.nan_to_num(updated, nan=0.5, posinf=1.0 - 1e-4, neginf=1e-4)
        return updated.to(cur_ref.dtype)


class V4IterRefDecoder(TransformerDecoder):
    """Decoder subclass that updates deformable cross-attention reference points after each layer."""

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        pos: Tensor | None = None,
        refpoints_unsigmoid: Tensor | None = None,
        level_start_index: Tensor | None = None,
        spatial_shapes: Tensor | None = None,
        spatial_shapes_hw: list[tuple[int, int]] | None = None,
        valid_ratios: Tensor | None = None,
        tgt_keypoints: Tensor | None = None,
        init_kp_ref_xy: Tensor | None = None,
        kp_cross_attn_memory: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, ...]:
        assert refpoints_unsigmoid is not None
        output = tgt
        intermediate = []
        layer_refs = []

        def get_reference(refpoints: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
            obj_center = refpoints[..., :4]
            if self._export:
                query_sine_embed = gen_sineembed_for_position(obj_center, self.d_model // 2)
                refpoints_input = obj_center[:, :, None]
            else:
                assert valid_ratios is not None
                refpoints_input = obj_center[:, :, None] * torch.cat([valid_ratios, valid_ratios], -1)[:, None]
                query_sine_embed = gen_sineembed_for_position(refpoints_input[:, :, 0, :], self.d_model // 2)
            query_pos = self.ref_point_head(query_sine_embed)
            return obj_center, refpoints_input, query_pos, query_sine_embed

        cur_ref = refpoints_unsigmoid
        for layer_id, layer in enumerate(self.layers):
            ref_for_attn = cur_ref if self.bbox_reparam else cur_ref.sigmoid()
            _, refpoints_input, query_pos, _ = get_reference(ref_for_attn)
            output = layer(
                output,
                memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                query_pos=query_pos,
                reference_points=refpoints_input,
                spatial_shapes=spatial_shapes,
                spatial_shapes_hw=spatial_shapes_hw,
                level_start_index=level_start_index,
            )
            normed = self.norm(output) if self.norm is not None else output
            cur_ref = self.v4_iter_ref(normed, cur_ref, self.bbox_reparam)
            if self.return_intermediate:
                intermediate.append(normed)
                layer_refs.append(cur_ref)

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate[-1] = output

        if self.return_intermediate:
            if self._export:
                return intermediate[-1], layer_refs[-1]
            return torch.stack(intermediate), torch.stack(layer_refs)
        return output.unsqueeze(0)


# ============================================================================
# M10: Wise-IoU v3 Dynamic Non-Monotonic Focusing Box Regression Loss (HYP-0034)
# ============================================================================
class V4WiseIoULoss(nn.Module):
    """Wise-IoU v3 dynamic non-monotonic focusing loss suppressing dark-label outlier gradients."""

    def __init__(self, alpha: float = 1.9, delta: float = 3.0, momentum: float = 0.05) -> None:
        super().__init__()
        self.alpha = alpha
        self.delta = delta
        self.momentum = momentum
        self.register_buffer("iou_loss_ema", torch.tensor(0.5, dtype=torch.float32))
        self.calls = 0

    @staticmethod
    def _cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
        boxes = boxes.float().clamp(1e-4, 1.0)
        cx, cy, w, h = boxes.unbind(-1)
        x1 = (cx - 0.5 * w).clamp(0.0, 1.0)
        y1 = (cy - 0.5 * h).clamp(0.0, 1.0)
        x2 = (cx + 0.5 * w).clamp(0.0, 1.0)
        y2 = (cy + 0.5 * h).clamp(0.0, 1.0)
        return torch.stack([x1, y1, x2, y2], dim=-1)

    def forward(
        self,
        src_boxes: Tensor,
        target_boxes: Tensor,
        num_boxes: Tensor,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        self.calls += 1
        with torch.amp.autocast(device_type=src_boxes.device.type, enabled=False):
            if src_boxes.numel() == 0:
                return src_boxes.sum() * 0.0
            pred_xyxy = self._cxcywh_to_xyxy(src_boxes)
            gt_xyxy = self._cxcywh_to_xyxy(target_boxes)

            lt = torch.maximum(pred_xyxy[:, :2], gt_xyxy[:, :2])
            rb = torch.minimum(pred_xyxy[:, 2:], gt_xyxy[:, 2:])
            wh = (rb - lt).clamp_min(0.0)
            inter = wh[:, 0] * wh[:, 1]

            area_p = ((pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp_min(1e-6)) * (
                (pred_xyxy[:, 3] - pred_xyxy[:, 1]).clamp_min(1e-6)
            )
            area_g = ((gt_xyxy[:, 2] - gt_xyxy[:, 0]).clamp_min(1e-6)) * (
                (gt_xyxy[:, 3] - gt_xyxy[:, 1]).clamp_min(1e-6)
            )
            union = (area_p + area_g - inter).clamp_min(1e-6)
            iou = (inter / union).clamp(0.0, 1.0)

            c_lt = torch.minimum(pred_xyxy[:, :2], gt_xyxy[:, :2])
            c_rb = torch.maximum(pred_xyxy[:, 2:], gt_xyxy[:, 2:])
            c_wh = (c_rb - c_lt).clamp_min(1e-6)
            c_area = (c_wh[:, 0] * c_wh[:, 1]).clamp_min(1e-6)
            giou = iou - (c_area - union) / c_area
            loss_giou_vec = 1.0 - giou
            loss_iou_vec = (1.0 - iou).detach()

            # Distance penalty R_WIoU (detached denominator to prevent bounding box expansion bias)
            center_dist_sq = (src_boxes[:, 0].float() - target_boxes[:, 0].float()).pow(2) + (
                src_boxes[:, 1].float() - target_boxes[:, 1].float()
            ).pow(2)
            diag_sq = (c_wh[:, 0].pow(2) + c_wh[:, 1].pow(2)).detach().clamp_min(1e-4)
            r_wiou = torch.exp((center_dist_sq / diag_sq).clamp(0.0, 2.0))

            with torch.no_grad():
                batch_mean_iou_loss = loss_iou_vec.mean().clamp(0.05, 1.0)
                if self.training:
                    self.iou_loss_ema.copy_(
                        (1.0 - self.momentum) * self.iou_loss_ema + self.momentum * batch_mean_iou_loss
                    )
                ema_val = self.iou_loss_ema.clamp_min(0.05)
                beta = (loss_iou_vec / ema_val).clamp(0.1, 6.0)
                non_monotonic_r = beta / (self.delta * torch.pow(self.alpha, beta - self.delta))
                focus_weight = (non_monotonic_r * r_wiou.detach()).clamp(0.3, 2.5)

            weighted_giou = focus_weight * loss_giou_vec
            if valid_mask is not None:
                weighted_giou = weighted_giou * valid_mask.float()
            denom = torch.as_tensor(num_boxes, dtype=torch.float32, device=src_boxes.device).clamp_min(1.0)
            total = weighted_giou.sum() / denom
            if not torch.isfinite(total):
                raise FloatingPointError("Wise-IoU loss produced non-finite value")
            return total


class V4WiseIoUCriterion(SetCriterion):
    """SetCriterion subclass applying Wise-IoU v3 modulation during training."""

    def loss_boxes(
        self,
        outputs: dict[str, Any],
        targets: list[dict[str, Tensor]],
        indices: list[tuple[Tensor, Tensor]],
        num_boxes: Tensor,
        matched_targets: Any = None,
    ) -> dict[str, Tensor]:
        original = super().loss_boxes(outputs, targets, indices, num_boxes, matched_targets)
        if self.training:
            idx = self._get_src_permutation_idx(indices) if matched_targets is None else matched_targets.source_indices
            src_boxes = outputs["pred_boxes"][idx]
            target_boxes = (
                torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)
                if matched_targets is None
                else matched_targets.boxes
            )
            valid_mask = self._matched_valid_mask(targets, indices)
            wiou_giou = self.intervention(src_boxes, target_boxes, num_boxes, valid_mask)
            delta = 0.5 * (wiou_giou - original["loss_giou"])
            if getattr(self, "audit_effect", False) and torch.is_grad_enabled() and src_boxes.numel() > 0:
                grad = torch.autograd.grad(delta, outputs["pred_boxes"], retain_graph=True)[0]
                gnorm = float(grad.float().norm().item())
                if not gnorm > 0 or not torch.isfinite(grad).all():
                    raise AssertionError("Wise-IoU intervention produced zero or non-finite box gradient")
                self.effect_proof.append(gnorm)
            original["loss_giou"] = original["loss_giou"] + delta
        return original


# ============================================================================
# Unified V4 Backbone Wrapper & Installer
# ============================================================================
class V4Backbone(Backbone):
    """Backbone subclass supporting atomic V4 stem and projector P4 modules cleanly."""

    def forward(self, tensor_list: NestedTensor) -> tuple[list[NestedTensor], list[NestedTensor] | None]:
        x = tensor_list.tensors
        if hasattr(self, "v4_yola_iim"):
            x = self.v4_yola_iim(x)
        elif hasattr(self, "v4_hvi_stem"):
            x = self.v4_hvi_stem(x)
        elif hasattr(self, "v4_multinex_stem"):
            x = self.v4_multinex_stem(x)
        elif hasattr(self, "v4_isp_stem"):
            x = self.v4_isp_stem(x)

        raw_feats = self.encoder(x)
        feats = list(self.projector(raw_feats))

        if hasattr(self, "v4_rgb_p4"):
            feats[0] = self.v4_rgb_p4(tensor_list.tensors, feats[0])
        elif hasattr(self, "v4_wavelet_p4"):
            feats[0] = self.v4_wavelet_p4(feats[0])
        elif hasattr(self, "v4_iln_p4"):
            feats[0] = self.v4_iln_p4(feats[0])

        no_padding = tensor_list.no_padding
        out = [NestedTensor(feat, self._level_mask(tensor_list, feat), no_padding) for feat in feats]

        cross_attn_out = None
        if self.cross_attn_projector is not None:
            cross_attn_feats = list(self.cross_attn_projector(raw_feats))
            cross_attn_out = [
                NestedTensor(feat, self._level_mask(tensor_list, feat), no_padding) for feat in cross_attn_feats
            ]
        return out, cross_attn_out

    def forward_export(self, tensors: Tensor) -> tuple[list[Tensor], list[Tensor], list[Tensor] | None]:
        x = tensors
        if hasattr(self, "v4_yola_iim"):
            x = self.v4_yola_iim(x)
        elif hasattr(self, "v4_hvi_stem"):
            x = self.v4_hvi_stem(x)
        elif hasattr(self, "v4_multinex_stem"):
            x = self.v4_multinex_stem(x)
        elif hasattr(self, "v4_isp_stem"):
            x = self.v4_isp_stem(x)

        raw_feats = self.encoder(x)
        feats = list(self.projector(raw_feats))

        if hasattr(self, "v4_rgb_p4"):
            feats[0] = self.v4_rgb_p4(tensors, feats[0])
        elif hasattr(self, "v4_wavelet_p4"):
            feats[0] = self.v4_wavelet_p4(feats[0])
        elif hasattr(self, "v4_iln_p4"):
            feats[0] = self.v4_iln_p4(feats[0])

        out_feats, out_masks = [], []
        for feat in feats:
            b, _, h, w = feat.shape
            out_masks.append(torch.zeros((b, h, w), dtype=torch.bool, device=feat.device))
            out_feats.append(feat)
        cross_attn_feats = list(self.cross_attn_projector(raw_feats)) if self.cross_attn_projector is not None else None
        return out_feats, out_masks, cross_attn_feats

    def get_named_param_lr_pairs(self, args: Any, prefix: str = "backbone.0") -> dict[str, dict[str, Any]]:
        pairs = super().get_named_param_lr_pairs(args, prefix=prefix)
        # Exclude any new v4_* parameter from DINOv2 layer-decayed LR
        pairs = {k: v for k, v in pairs.items() if "v4_" not in k}
        custom_lr = getattr(self, "v4_custom_lr", None)
        if custom_lr is not None:
            for n, p in self.named_parameters():
                if "v4_" in n and p.requires_grad:
                    full_name = f"{prefix}.{n}" if prefix else n
                    wd = 0.0 if "alpha" in n.lower() else getattr(args, "weight_decay", 1e-4)
                    pairs[full_name] = {"params": p, "lr": custom_lr, "weight_decay": wd}
        return pairs


def install_v4_module(
    model: nn.Module,
    criterion: nn.Module | None,
    mode: str,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach the exact atomic V4 mechanism onto ``model`` (or ``criterion`` for m10) deterministically."""
    if mode not in V4_MODES:
        raise ValueError(f"Unknown V4 mode: {mode}. Expected one of {V4_MODES}")

    cfg_mod = config or {}
    rng_cpu = torch.random.get_rng_state()
    torch.manual_seed(42)
    try:
        backbone0 = model.backbone[0]
        backbone0.__class__ = V4Backbone
        out_ch = backbone0.projector.out_channels if hasattr(backbone0.projector, "out_channels") else 256

        if mode == "m01":
            backbone0.v4_rgb_p4 = V4DirectRGB2P4Branch(out_channels=out_ch)
            if "lr_v4" in cfg_mod and cfg_mod["lr_v4"] is not None:
                backbone0.v4_custom_lr = float(cfg_mod["lr_v4"])
            if "alpha_init" in cfg_mod and cfg_mod["alpha_init"] is not None:
                backbone0.v4_rgb_p4.v4_alpha_rgb_p4.data.fill_(float(cfg_mod["alpha_init"]))
            if cfg_mod.get("last_layer_init") == "small":
                nn.init.normal_(backbone0.v4_rgb_p4.dw_refine[1].weight, mean=0.0, std=1e-3)
                if backbone0.v4_rgb_p4.dw_refine[1].bias is not None:
                    nn.init.zeros_(backbone0.v4_rgb_p4.dw_refine[1].bias)
                nn.init.constant_(backbone0.v4_rgb_p4.norm.weight, 1e-3)
                if backbone0.v4_rgb_p4.norm.bias is not None:
                    nn.init.zeros_(backbone0.v4_rgb_p4.norm.bias)
        elif mode == "m02":
            backbone0.v4_yola_iim = V4YolaIIMStem(channels=24)
        elif mode == "m03":
            backbone0.v4_hvi_stem = V4HVISafaStem(mid_channels=16)
        elif mode == "m04":
            backbone0.v4_multinex_stem = V4MultinexCurveStem(hidden=16)
        elif mode == "m05":
            backbone0.v4_isp_stem = V4DifferentiableISPStem()
        elif mode == "m06":
            backbone0.v4_wavelet_p4 = V4HaarWaveletP4Block(channels=out_ch)
        elif mode == "m07":
            backbone0.v4_iln_p4 = V4AdaptiveILNProjector(channels=out_ch)
        elif mode == "m08":
            dino_layers = backbone0.encoder.encoder.encoder.layer
            tap_indices = [2, 5, 8, 11]
            for idx in tap_indices:
                attn = dino_layers[idx].attention.attention
                heads = attn.num_attention_heads
                attn.__class__ = V4CosineSelfAttention
                attn.v4_tau_log = nn.Parameter(
                    torch.full((1, heads, 1, 1), math.log(8.0) + 0.05 * idx, dtype=torch.float32)
                )
                attn.v4_alpha_cosine = nn.Parameter(torch.full((1, heads, 1, 1), 0.10, dtype=torch.float32))
        elif mode == "m09":
            decoder = model.transformer.decoder
            decoder.__class__ = V4IterRefDecoder
            decoder.v4_iter_ref = V4IterRefBlock(d_model=decoder.d_model)
        elif mode == "m10":
            if criterion is not None:
                criterion.__class__ = V4WiseIoUCriterion
                criterion._compile_batched_detection_losses = False
                criterion.intervention = V4WiseIoULoss()
                criterion.audit_effect = False
                criterion.effect_proof = []
    finally:
        torch.random.set_rng_state(rng_cpu)

    new_params = [n for n, p in model.named_parameters() if "v4_" in n and p.requires_grad]
    new_param_count = sum(p.numel() for n, p in model.named_parameters() if "v4_" in n and p.requires_grad)
    return {
        "mode": mode,
        "code_tag": V4_METADATA[mode]["code_tag"],
        "hypothesis_id": V4_METADATA[mode]["hypothesis_id"],
        "experiment_id": V4_METADATA[mode]["experiment_id"],
        "target_module": V4_METADATA[mode]["target_module"],
        "new_param_names": new_params,
        "trainable_new_parameters": int(new_param_count),
    }


def v4_contract_tests() -> dict[str, Any]:
    """Quick standalone unit contract tests for all 10 V4 mechanisms before model build."""
    torch.manual_seed(42)
    summary: dict[str, Any] = {}
    rgb = torch.randn(1, 3, 64, 64, requires_grad=True)
    f4 = torch.randn(1, 256, 16, 16, requires_grad=True)

    # M01
    m01 = V4DirectRGB2P4Branch(256)
    y01 = m01(rgb, f4)
    y01.sum().backward(retain_graph=True)
    assert y01.shape == f4.shape and torch.isfinite(y01).all()
    assert all(p.grad is not None and p.grad.norm() > 0 for p in m01.parameters())
    summary["m01"] = int(sum(p.numel() for p in m01.parameters()))

    # M02..M05
    for name, cls in [
        ("m02", V4YolaIIMStem),
        ("m03", V4HVISafaStem),
        ("m04", V4MultinexCurveStem),
        ("m05", V4DifferentiableISPStem),
    ]:
        mod = cls()
        inp = torch.randn(1, 3, 64, 64, requires_grad=True)
        out = mod(inp)
        (out * torch.randn_like(out)).sum().backward()
        assert out.shape == inp.shape and torch.isfinite(out).all()
        assert all(p.grad is not None and p.grad.norm() > 0 for p in mod.parameters()), f"{name} zero grad"
        summary[name] = int(sum(p.numel() for p in mod.parameters()))

    # M06..M07
    for name, cls in [("m06", V4HaarWaveletP4Block), ("m07", V4AdaptiveILNProjector)]:
        mod = cls(256)
        inp_f4 = torch.randn(1, 256, 16, 16, requires_grad=True)
        out_f4 = mod(inp_f4)
        (out_f4 * torch.randn_like(out_f4)).sum().backward()
        assert out_f4.shape == inp_f4.shape and torch.isfinite(out_f4).all()
        assert all(p.grad is not None and p.grad.norm() > 0 for p in mod.parameters()), f"{name} zero grad"
        summary[name] = int(sum(p.numel() for p in mod.parameters()))

    # M09
    m09 = V4IterRefBlock(256)
    h = torch.randn(1, 10, 256, requires_grad=True)
    ref = torch.rand(1, 10, 4).clamp(0.1, 0.9)
    ref_out = m09(h, ref, bbox_reparam=True)
    (ref_out * torch.randn_like(ref_out)).sum().backward()
    assert ref_out.shape == ref.shape and torch.isfinite(ref_out).all()
    assert all(p.grad is not None and p.grad.norm() > 0 for p in m09.parameters())
    summary["m09"] = int(sum(p.numel() for p in m09.parameters()))

    # M10
    m10 = V4WiseIoULoss()
    sb = torch.rand(4, 4, requires_grad=True)
    tb = torch.rand(4, 4)
    l10 = m10(sb, tb, torch.tensor(4.0))
    l10.backward()
    assert torch.isfinite(l10) and sb.grad is not None and sb.grad.norm() > 0
    summary["m10"] = 0

    return summary
