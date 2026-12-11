# -*- coding: utf-8 -*-
"""Atomic Neck / Projector Modules for EXDARK-HOLDOUT72820-ARCH-V1.

- M5 (arch05_nfr_wav_bypass): Noise-Floored Retinex + Orthonormal 2D Haar Wavelet
  Stride-4 -> Stride-16 residual bypass into P4 (zero THASI cancellation).
- M6 (arch06_phase_fourier_p4): Pure FP32 Phase-Preserving 2D Fourier Amplitude Gate on P4.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .common import (
    attach_backbone0_lr_override,
    extract_backbone_raw_tensor,
    init_kaiming_small_out,
    replace_first_backbone_feat,
)


def _haar_dwt2(x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Orthonormal 2D Haar DWT returning (LL, LH, HL, HH) with half spatial dimensions."""
    _, _, h, w = x.shape
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    lh = 0.5 * (x00 - x01 + x10 - x11)
    hl = 0.5 * (x00 + x01 - x10 - x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return ll, lh, hl, hh


def _haar_idwt2(ll: Tensor, lh: Tensor, hl: Tensor, hh: Tensor, target_hw: tuple[int, int]) -> Tensor:
    """Exact inverse orthonormal 2D Haar transform restoring original HxW."""
    x00 = 0.5 * (ll + lh + hl + hh)
    x01 = 0.5 * (ll - lh + hl - hh)
    x10 = 0.5 * (ll + lh - hl - hh)
    x11 = 0.5 * (ll - lh - hl + hh)
    b, c, hh_d, hw_d = ll.shape
    out = ll.new_empty(b, c, hh_d * 2, hw_d * 2)
    out[:, :, 0::2, 0::2] = x00
    out[:, :, 0::2, 1::2] = x01
    out[:, :, 1::2, 0::2] = x10
    out[:, :, 1::2, 1::2] = x11
    return out[:, :, : target_hw[0], : target_hw[1]]


class NFRWavBypassBlock(nn.Module):
    """M5: 5ch Noise-Floored Retinex + Stride-4 Haar Wavelet Bypass -> P4 Residual."""

    def __init__(self, out_channels: int = 256, use_nfr: bool = True, use_haar: bool = False) -> None:
        super().__init__()
        self.use_nfr = bool(use_nfr)
        self.use_haar = bool(use_haar)
        if self.use_nfr == self.use_haar:
            raise ValueError("Select exactly one of NFR or Haar")
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

        # Input: norm_rgb(3) + R_chroma(3) + R_luma(1) + Edge_mag(1) = 8 channels
        self.stem_s4 = nn.Sequential(
            nn.Conv2d(8, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        # Learnable Haar HH denoising threshold (small init so softplus(-3.5) ~ 0.03 < typical HH)
        if self.use_haar:
            self.arch_hh_thresh = nn.Parameter(torch.full((64,), 0.001, dtype=torch.float32))
        if self.use_nfr:
            self.arch_noise_floor_raw = nn.Parameter(torch.tensor(-3.5, dtype=torch.float32))

        self.down_p4 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Conv2d(128, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, out_channels),
            nn.GELU(),
        )
        self.out_proj = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=True)
        self.arch_alpha_bypass = nn.Parameter(torch.tensor(0.02, dtype=torch.float32))
        init_kaiming_small_out(self, out_layer=self.out_proj, out_std=1e-3)

    def _extract_nfr_8ch(self, rgb_norm: Tensor) -> Tensor:
        x = rgb_norm.float()
        raw01 = (x * self.img_std.float() + self.img_mean.float()).clamp(0.0, 1.0)
        illum = F.avg_pool2d(F.pad(raw01, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
        if not self.use_nfr:
            return torch.cat([x, torch.zeros_like(x), torch.zeros_like(x[:, :1]), torch.zeros_like(x[:, :1])], dim=1)
        epsilon = 0.01 + F.softplus(self.arch_noise_floor_raw.float())
        illum_safe = illum + epsilon
        r_chroma = (raw01 / illum_safe).clamp(0.0, 4.0) - 1.0

        y = 0.299 * raw01[:, 0:1] + 0.587 * raw01[:, 1:2] + 0.114 * raw01[:, 2:3]
        illum_y = 0.299 * illum_safe[:, 0:1] + 0.587 * illum_safe[:, 1:2] + 0.114 * illum_safe[:, 2:3]
        r_luma = (y / illum_y.clamp(min=1e-4)).clamp(0.0, 4.0) - 1.0

        gx = F.conv2d(y, self.sobel_x.float(), padding=1)
        gy = F.conv2d(y, self.sobel_y.float(), padding=1)
        edge_mag = torch.zeros_like(y)
        return torch.cat([x, r_chroma, r_luma, edge_mag], dim=1)

    def forward(self, rgb_norm: Tensor, p4: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=p4.device.type, enabled=False):
            feat8 = self._extract_nfr_8ch(rgb_norm)
            s4 = self.stem_s4(feat8)
            h4, w4 = s4.shape[-2:]
            if self.use_haar:
                ll, lh, hl, hh = _haar_dwt2(s4)
                thresh = self.arch_hh_thresh.float().clamp(min=1e-5).view(1, -1, 1, 1)
                hh_clean = torch.sign(hh) * F.relu(hh.abs() - thresh)
                s4_mix = _haar_idwt2(ll, lh, hl, hh_clean, (h4, w4))
            else:
                s4_mix = s4

            detail = self.out_proj(self.down_p4(s4_mix))
            if detail.shape[-2:] != p4.shape[-2:]:
                detail = F.interpolate(detail, size=p4.shape[-2:], mode="bilinear", align_corners=False)
            gate = torch.tanh(self.arch_alpha_bypass.float())
            out = p4.float() + gate * detail
            out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
        return out.to(p4.dtype)


class PhaseFourierP4Block(nn.Module):
    """M6: Pure FP32 phase-preserving 2D Fourier amplitude gate on projector P4."""

    def __init__(self, channels: int = 256, num_radial_bins: int = 16) -> None:
        super().__init__()
        hidden = max(16, channels // 4)
        self.spec_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )
        # Learnable channel x radial-frequency modulation profile (low->high freq bins)
        self.arch_radial_profile = nn.Parameter(torch.zeros(1, channels, 1, num_radial_bins, dtype=torch.float32))
        self.norm = nn.GroupNorm(32, channels)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.arch_alpha_fft = nn.Parameter(torch.tensor(0.20, dtype=torch.float32))
        init_kaiming_small_out(self, out_layer=self.out_proj, out_std=1e-2)

    def forward(self, p4: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=p4.device.type, enabled=False):
            x = p4.float()
            _, c, h, w = x.shape
            spec = torch.fft.rfft2(x, norm="ortho")
            mag = torch.sqrt(spec.real * spec.real + spec.imag * spec.imag + 1e-8)
            unit_real = spec.real / mag
            unit_imag = spec.imag / mag

            log_mag = torch.log1p(mag)
            spec_bias = self.spec_mlp(log_mag)

            fy = torch.fft.fftfreq(h, d=1.0, device=x.device).view(-1, 1) * 2.0
            fx = torch.fft.rfftfreq(w, d=1.0, device=x.device).view(1, -1) * 2.0
            radius = torch.sqrt(fy * fy + fx * fx).clamp(0.0, 1.0)
            # Map radial distance r in [0, 1] -> grid_sample coordinate [-1, 1] along 1xR profile
            grid_x = (radius * 2.0 - 1.0).unsqueeze(0).unsqueeze(-1)  # [1, H, Wf, 1] -> actually [1, H*Wf, 1]
            grid = torch.stack([grid_x.squeeze(-1), torch.zeros_like(grid_x.squeeze(-1))], dim=-1)  # [1, H, Wf, 2]
            rad_map = F.grid_sample(
                self.arch_radial_profile.float(),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )  # [1, C, H, Wf]

            gain = 1.0 + 0.5 * torch.tanh(spec_bias + rad_map)
            mag_mod = mag * gain
            spec_mod = torch.complex(mag_mod * unit_real, mag_mod * unit_imag)
            filtered = torch.fft.irfft2(spec_mod, s=(h, w), norm="ortho")

            delta = self.out_proj(self.norm(filtered))
            gate = torch.tanh(self.arch_alpha_fft.float())
            out = x + gate * delta
            out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
        return out.to(p4.dtype)


# Pure stateless top-level hooks (100% copy.deepcopy safe for EMA & Preflight)
def _nfr_pre_hook(mod: nn.Module, args: tuple[Any, ...]) -> None:
    mod._arch_raw_rgb_cache = extract_backbone_raw_tensor(args[0])


def _nfr_post_hook(mod: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
    raw_rgb = getattr(mod, "_arch_raw_rgb_cache", None)
    mod._arch_raw_rgb_cache = None
    if raw_rgb is None:
        raw_rgb = extract_backbone_raw_tensor(args[0])
    feat0 = output[0][0].tensors if hasattr(output[0][0], "tensors") else output[0][0]
    enhanced = mod.arch_nfr_wav(raw_rgb, feat0)
    return replace_first_backbone_feat(output, enhanced)


def _fourier_post_hook(mod: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
    feat0 = output[0][0].tensors if hasattr(output[0][0], "tensors") else output[0][0]
    enhanced = mod.arch_fourier_p4(feat0)
    return replace_first_backbone_feat(output, enhanced)


def install_nfr_wav_bypass(model: nn.Module, use_nfr: bool = True, use_haar: bool = False) -> None:
    """Install M5 (NFR-Retinex + Haar Wavelet P4 Bypass) onto model.backbone[0] cleanly."""
    backbone0 = model.backbone[0]
    attach_backbone0_lr_override(backbone0)
    out_ch = getattr(getattr(backbone0, "projector", None), "out_channels", 256)
    if not hasattr(backbone0, "arch_nfr_wav"):
        backbone0.arch_nfr_wav = NFRWavBypassBlock(out_channels=int(out_ch), use_nfr=use_nfr, use_haar=use_haar)
        backbone0.register_forward_pre_hook(_nfr_pre_hook)
        backbone0.register_forward_hook(_nfr_post_hook)


def install_phase_fourier_p4(model: nn.Module) -> None:
    """Install M6 (Phase-Preserving FP32 2D Fourier Amplitude Gate) onto model.backbone[0]."""
    backbone0 = model.backbone[0]
    attach_backbone0_lr_override(backbone0)
    out_ch = getattr(getattr(backbone0, "projector", None), "out_channels", 256)
    if not hasattr(backbone0, "arch_fourier_p4"):
        backbone0.arch_fourier_p4 = PhaseFourierP4Block(channels=int(out_ch))
        backbone0.register_forward_hook(_fourier_post_hook)
