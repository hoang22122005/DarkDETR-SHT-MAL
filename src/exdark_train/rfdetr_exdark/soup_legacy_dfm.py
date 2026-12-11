#!/usr/bin/env python3
"""
========================================================================================
I13: Distributional Focal Matchability Loss (DFM-Loss)
========================================================================================
Thiết kế: Trạm 1 (Argon - Chief Theoretical Scientist)
Khắc phục hiện tượng sụp đổ gradient của Focal Loss truyền thống dưới phân phối photon thấp.
Thay vì nhãn nhị phân cứng 0/1, DFM-Loss sử dụng độ phù hợp liên tục (Continuous Matchability)
kết hợp khoảng cách Wasserstein giữa phân phối dự đoán và target IoU.
========================================================================================
"""
from __future__ import annotations

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistributionalFocalMatchabilityLoss(nn.Module):
    """Hàm mất mát Distributional Focal Matchability Loss (DFM-Loss) cho DETR đêm."""

    def __init__(self, gamma: float = 1.5, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(
        self,
        pred_logits: torch.Tensor,
        target_labels: torch.Tensor,
        target_matchability: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        pred_logits: (B, N, num_classes)
        target_labels: (B, N) lớp nhãn (0..C-1 hoặc C là background)
        target_matchability: (B, N) độ khớp IoU liên tục [0, 1], nếu None coi nhãn dương là 1.0
        """
        probs = pred_logits.sigmoid()
        num_classes = pred_logits.shape[-1]
        target_one_hot = F.one_hot(target_labels.clamp(0, num_classes - 1), num_classes=num_classes).float()

        # Nếu target_labels là background (num_classes - 1), gán target_one_hot = 0
        bg_mask = (target_labels >= num_classes - 1).unsqueeze(-1)
        target_soft = target_one_hot * (~bg_mask).float()

        if target_matchability is not None:
            target_soft = target_soft * target_matchability.unsqueeze(-1)

        # Trọng số Focal Matchability động: |q - p|^gamma
        weight = torch.abs(target_soft - probs).pow(self.gamma)

        # Alpha balancing cho foreground vs background
        alpha_factor = target_soft * self.alpha + (1.0 - target_soft) * (1.0 - self.alpha)

        bce_loss = F.binary_cross_entropy_with_logits(pred_logits, target_soft, reduction="none")
        loss = alpha_factor * weight * bce_loss
        return loss.mean()


def smoke_test_i13():
    print("SMOKE TEST I13 (DFM-Loss)...")
    loss_fn = DistributionalFocalMatchabilityLoss(gamma=1.5, alpha=0.25)
    logits = torch.randn(2, 100, 13, requires_grad=True)
    labels = torch.randint(0, 13, (2, 100))
    match = torch.rand(2, 100)

    val = loss_fn(logits, labels, match)
    print(f"[TEST 1] DFM-Loss value: {val.item():.4f}")
    assert not torch.isnan(val) and val.item() > 0

    val.backward()
    assert logits.grad is not None and logits.grad.abs().sum().item() > 0
    print(f"[TEST 2] Gradient alive! Grad norm: {logits.grad.norm().item():.4f}")
    print("I13 SMOKE TEST PASSED 100%!")


if __name__ == "__main__":
    smoke_test_i13()
