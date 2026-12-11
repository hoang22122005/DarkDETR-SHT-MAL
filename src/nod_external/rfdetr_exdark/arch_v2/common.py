# -*- coding: utf-8 -*-
"""Shared safe math, box geometry helpers, and experiment metadata for EXDARK-HOLDOUT72820-ARCH-V1."""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

ARCH_V1_COHORT = "EXDARK-HOLDOUT72820-ARCH-V1"

ARCH_V1_MODES = (
    "arch01_fdr_edge",
    "arch02_pgr_bias",
    "arch03_aa_gc_qh",
    "arch04_besr",
    "arch05_nfr_wav_bypass",
    "arch06_phase_fourier_p4",
    "arch07_mpdiou_nwd",
    "arch08_coupled_iter_ref",
)

# Strictly atomic 8-slot architectural allocation across 5 Kaggle accounts (<= 2 concurrent GPU / account).
ARCH_V1_EXPERIMENTS: dict[str, dict[str, Any]] = {
    "arch01_fdr_edge": {
        "slot": 1,
        "account": "hoang22122005",
        "hypothesis_id": "HYP-ARCH-01",
        "experiment_id": "EXP-H72820-ARCH-01",
        "slug": "rf-detr-exdark-h72820-arch01-fdr-edge",
        "title": "H72820 ARCH-01: D-FINE 32-Bin Signed FDR + Global Union GO-LSD",
        "mode": "arch01_fdr_edge",
        "target_module_name": "model.arch_fdr_head",
        "is_loss_only": False,
        "axis": "Head",
        "soup_compatible": False,
        "delta": "32-bin non-uniform signed additive FDR + FGL + Full Global Union (Km+Ku) GO-LSD",
    },
    "arch02_pgr_bias": {
        "slot": 2,
        "account": "hoang22122005",
        "hypothesis_id": "HYP-ARCH-02",
        "experiment_id": "EXP-H72820-ARCH-02",
        "slug": "rf-detr-exdark-h72820-arch02-pgr-bias",
        "title": "H72820 ARCH-02: Stock Self-Attn 8D Polar-Log + Semantic Geometry Bias",
        "mode": "arch02_pgr_bias",
        "target_module_name": "model.transformer.decoder.arch_pgr_bias",
        "is_loss_only": False,
        "axis": "Decoder-SelfAttn",
        "soup_compatible": False,
        "delta": "8D Polar-Log + cosine semantic bias injected into pretrained self_attn per group_detr",
    },
    "arch03_aa_gc_qh": {
        "slot": 3,
        "account": "nhominh",
        "hypothesis_id": "HYP-ARCH-03",
        "experiment_id": "EXP-H72820-ARCH-03",
        "slug": "rf-detr-exdark-h72820-arch03-aa-gc-qh",
        "title": "H72820 ARCH-03: Assignment-Aware Class-Valid Scalar Quality Head",
        "mode": "arch03_aa_gc_qh",
        "target_module_name": "model.arch_quality_head",
        "is_loss_only": False,
        "axis": "Head-Calibration",
        "soup_compatible": False,
        "delta": "7D geo quality head supervised with class-valid matched IoU + hard-neg=0 + learnable eta",
    },
    "arch04_besr": {
        "slot": 4,
        "account": "nhominh",
        "hypothesis_id": "HYP-ARCH-04",
        "experiment_id": "EXP-H72820-ARCH-04",
        "slug": "rf-detr-exdark-h72820-arch04-besr",
        "title": "H72820 ARCH-04: Boundary Evidence Signed Edge Refiner (BESR)",
        "mode": "arch04_besr",
        "target_module_name": "model.arch_besr_refiner",
        "is_loss_only": False,
        "axis": "Decoder-Refiner",
        "soup_compatible": False,
        "delta": "P4 multi-point boundary strip grid_sample + final H -> signed edge refinement (L1+GIoU)",
    },
    "arch05_nfr_wav_bypass": {
        "slot": 5,
        "account": "cngchafifa",
        "hypothesis_id": "HYP-ARCH-05",
        "experiment_id": "EXP-H72820-ARCH-05",
        "slug": "rf-detr-exdark-h72820-arch05-nfr-wav",
        "title": "H72820 ARCH-05: NFR-Retinex + Stride-4 Haar Wavelet P4 Bypass",
        "mode": "arch05_nfr_wav_bypass",
        "target_module_name": "model.backbone.0.arch_nfr_wav",
        "is_loss_only": False,
        "axis": "Neck-Spatial",
        "soup_compatible": False,
        "delta": "5ch NFR-Retinex + orthonormal 2D Haar HH shrinkage & LH/HL boost -> P4 residual bypass",
    },
    "arch06_phase_fourier_p4": {
        "slot": 6,
        "account": "cngchafifa",
        "hypothesis_id": "HYP-ARCH-06",
        "experiment_id": "EXP-H72820-ARCH-06",
        "slug": "rf-detr-exdark-h72820-arch06-fourier-p4",
        "title": "H72820 ARCH-06: Phase-Preserving FP32 2D Fourier Amplitude Gate on P4",
        "mode": "arch06_phase_fourier_p4",
        "target_module_name": "model.backbone.0.arch_fourier_p4",
        "is_loss_only": False,
        "axis": "Neck-Frequency",
        "soup_compatible": False,
        "delta": "FP32 rfft2/irfft2 phase-preserving radial+channel amplitude gate on P4 projector output",
    },
    "arch07_mpdiou_nwd": {
        "slot": 7,
        "account": "ongphng",
        "hypothesis_id": "HYP-ARCH-07",
        "experiment_id": "EXP-H72820-ARCH-07",
        "slug": "rf-detr-exdark-h72820-arch07-mpdiou-nwd",
        "title": "H72820 ARCH-07: Normalized MPDIoU + 2D Gaussian NWD Box Loss",
        "mode": "arch07_mpdiou_nwd",
        "target_module_name": "criterion.criterion_loss_fn",
        "is_loss_only": True,
        "axis": "Loss",
        "soup_compatible": True,
        "delta": "Replace GIoU with convex 0.65*(1-MPDIoU) + 0.35*(1-NWD) keeping stock L1, ia_bce & matcher",
    },
    "arch08_coupled_iter_ref": {
        "slot": 8,
        "account": "ductheslayer",
        "hypothesis_id": "HYP-ARCH-08",
        "experiment_id": "EXP-H72820-ARCH-08",
        "slug": "rf-detr-exdark-h72820-arch08-coupled-iterref",
        "title": "H72820 ARCH-08: Coupled Layerwise Reference Refinement (MSDeformAttn + BBox)",
        "mode": "arch08_coupled_iter_ref",
        "target_module_name": "model.transformer.decoder.arch_iter_ref",
        "is_loss_only": False,
        "axis": "Decoder-CrossAttn",
        "soup_compatible": False,
        "delta": "Coupled bbox_reparam reference refinement across decoder layers updating MSDeformAttn + BBox",
    },
}


def safe_sigmoid(logits: Tensor, eps: float = 1e-6) -> Tensor:
    """Clamped FP32 sigmoid safe against exact 0/1 saturation under FP16/AMP."""
    return torch.sigmoid(logits.float().clamp(-20.0, 20.0)).clamp(eps, 1.0 - eps)


def safe_logit(probs: Tensor, eps: float = 1e-6) -> Tensor:
    """Bounded inverse sigmoid matching [-20, 20] logit safety band."""
    p = probs.float().clamp(eps, 1.0 - eps)
    return torch.log(p / (1.0 - p)).clamp(-20.0, 20.0)


def sanitized_box_cxcywh(boxes: Tensor, min_size: float = 1e-4) -> Tensor:
    """Clamp normalized (cx, cy, w, h) boxes to valid strictly positive finite ranges."""
    b = torch.nan_to_num(boxes.float(), nan=0.5, posinf=1.0, neginf=0.0)
    cx = b[..., 0].clamp(min_size * 0.5, 1.0 - min_size * 0.5)
    cy = b[..., 1].clamp(min_size * 0.5, 1.0 - min_size * 0.5)
    w = b[..., 2].clamp(min_size, 1.0)
    h = b[..., 3].clamp(min_size, 1.0)
    return torch.stack([cx, cy, w, h], dim=-1)


def box_cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    """Convert normalized (cx, cy, w, h) to (x1, y1, x2, y2)."""
    cx, cy, w, h = boxes.unbind(-1)
    hw = 0.5 * w.clamp(min=1e-5)
    hh = 0.5 * h.clamp(min=1e-5)
    return torch.stack([cx - hw, cy - hh, cx + hw, cy + hh], dim=-1)


def box_xyxy_to_cxcywh(xyxy: Tensor, min_size: float = 1e-4) -> Tensor:
    """Convert (x1, y1, x2, y2) cleanly to clamped valid (cx, cy, w, h)."""
    x1, y1, x2, y2 = xyxy.float().unbind(-1)
    x1c = x1.clamp(0.0, 1.0 - min_size)
    y1c = y1.clamp(0.0, 1.0 - min_size)
    x2c = torch.maximum(x2, x1c + min_size).clamp(min_size, 1.0)
    y2c = torch.maximum(y2, y1c + min_size).clamp(min_size, 1.0)
    cx = (0.5 * (x1c + x2c)).clamp(min_size * 0.5, 1.0 - min_size * 0.5)
    cy = (0.5 * (y1c + y2c)).clamp(min_size * 0.5, 1.0 - min_size * 0.5)
    w = (x2c - x1c).clamp(min_size, 1.0)
    h = (y2c - y1c).clamp(min_size, 1.0)
    return torch.stack([cx, cy, w, h], dim=-1)


def elementwise_box_iou(boxes1_cxcywh: Tensor, boxes2_cxcywh: Tensor, eps: float = 1e-6) -> Tensor:
    """Compute aligned elementwise IoU on normalized (cx, cy, w, h) boxes of identical leading shape."""
    b1 = box_cxcywh_to_xyxy(boxes1_cxcywh.float())
    b2 = box_cxcywh_to_xyxy(boxes2_cxcywh.float())
    inter_x1 = torch.maximum(b1[..., 0], b2[..., 0])
    inter_y1 = torch.maximum(b1[..., 1], b2[..., 1])
    inter_x2 = torch.minimum(b1[..., 2], b2[..., 2])
    inter_y2 = torch.minimum(b1[..., 3], b2[..., 3])
    inter_area = (inter_x2 - inter_x1).clamp(min=0.0) * (inter_y2 - inter_y1).clamp(min=0.0)
    area1 = (b1[..., 2] - b1[..., 0]).clamp(min=eps) * (b1[..., 3] - b1[..., 1]).clamp(min=eps)
    area2 = (b2[..., 2] - b2[..., 0]).clamp(min=eps) * (b2[..., 3] - b2[..., 1]).clamp(min=eps)
    union = (area1 + area2 - inter_area).clamp(min=eps)
    return (inter_area / union).clamp(0.0, 1.0)


def init_kaiming_small_out(module: nn.Module, out_layer: nn.Module | None = None, out_std: float = 1e-3) -> None:
    """Kaiming-normal hidden layers + small non-zero output projection so Step-0 is safe and Step-1 grad > 0."""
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
    if out_layer is not None and isinstance(out_layer, (nn.Conv2d, nn.Linear)):
        nn.init.normal_(out_layer.weight, mean=0.0, std=out_std)
        if out_layer.bias is not None:
            nn.init.zeros_(out_layer.bias)


def attach_backbone0_lr_override(backbone0: nn.Module) -> None:
    """Ensure any `arch_` submodule placed on backbone[0] gets full Neck LR (`args.lr`), not DINOv2 encoder LR."""
    base_cls = type(backbone0)
    if getattr(base_cls, "_arch_lr_patched", False):
        return

    class _ArchLRPatchedBackbone(base_cls):  # type: ignore[misc,valid-type]
        _arch_lr_patched = True

        def get_named_param_lr_pairs(self, args: Any, prefix: str = "backbone.0") -> dict[str, dict[str, Any]]:
            pairs = super().get_named_param_lr_pairs(args, prefix=prefix)
            pairs = {k: v for k, v in pairs.items() if "arch_" not in k}
            base_lr = float(getattr(args, "lr", 1e-4))
            base_wd = float(getattr(args, "weight_decay", 1e-4))
            for n, p in self.named_parameters():
                if "arch_" in n and p.requires_grad:
                    full_name = f"{prefix}.{n}" if prefix else n
                    wd = 0.0 if ("alpha" in n.lower() or "thresh" in n.lower()) else base_wd
                    pairs[full_name] = {"params": p, "lr": base_lr, "weight_decay": wd}
            return pairs

    backbone0.__class__ = _ArchLRPatchedBackbone


def extract_backbone_raw_tensor(tensor_list: Any) -> Tensor:
    """Unpack Tensor from RF-DETR NestedTensor or raw BCHW tensor."""
    return tensor_list.tensors if hasattr(tensor_list, "tensors") else tensor_list


def replace_first_backbone_feat(output: Any, new_feat0: Tensor) -> Any:
    """Cleanly swap level-0 (P4) tensor inside Backbone output `(feats_nt_list, cross_attn_out)`."""
    feats_out, cross_attn_out = output
    new_list = list(feats_out)
    old_nt = new_list[0]
    nt_cls = type(old_nt)
    if hasattr(old_nt, "no_padding"):
        new_nt = nt_cls(new_feat0.to(old_nt.tensors.dtype), old_nt.mask, old_nt.no_padding)
    elif hasattr(old_nt, "tensors") and hasattr(old_nt, "mask"):
        new_nt = nt_cls(new_feat0.to(old_nt.tensors.dtype), old_nt.mask)
    else:
        new_nt = new_feat0
    new_list[0] = new_nt
    return new_list, cross_attn_out
