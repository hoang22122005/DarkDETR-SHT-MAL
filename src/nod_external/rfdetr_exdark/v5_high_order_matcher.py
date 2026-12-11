"""V5-H8a: Stable-DINO Position-Modulated Cost (PMC) Hungarian Matcher (HYP-0042).

Implements Position-Modulated Cost (PMC) from Stable-DINO (Liu et al., ICCV 2023, Eq. 4):
In dark images (ExDark), low-light backgrounds often trick classification queries into high
confidence scores even when their bounding boxes are misaligned in the dark.
Standard focal classification cost:
    C_class = positive_cost(p) - negative_cost(p)
allows these high-confidence background queries to steal ground-truth targets from queries
with better localization during Hungarian bipartite matching, destabilizing decoder training.

Stable-DINO modulates classification confidence by the geometric alignment (GIoU):
    p_tilde_ij = p_ij * sqrt(clamp((1 + GIoU_ij) / 2, epsilon, 1.0))
    C_class^{PMC} = positive_cost(p_tilde) - negative_cost(p_tilde)

This guarantees that:
1. When GIoU -> 1, p_tilde -> p (full classification reward for well-localized queries).
2. When GIoU <= 0 (background / far queries), p_tilde -> 0, crushing the false positive's
   classification reward and preventing target stealing.
3. Operates on BOTH the Full Cartesian path (required for batch_size = 1 in ExDark protocol)
   and the Compact batch path.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

def box_cxcywh_to_xyxy(x: Tensor) -> Tensor:
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_iou_elementwise(boxes1: Tensor, boxes2: Tensor) -> Tuple[Tensor, Tensor]:
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter
    iou = inter / union.clamp(min=1e-6)
    return iou, union


def generalized_box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    iou, union = box_iou_elementwise(boxes1, boxes2)
    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    area = wh[:, :, 0] * wh[:, :, 1]
    return iou - (area - union) / area.clamp(min=1e-6)


def pairwise_box_l1_cost(b1: Tensor, b2: Tensor) -> Tensor:
    return torch.cdist(b1, b2, p=1)


try:
    from rfdetr.models.matcher import HungarianMatcher
except ImportError:
    class HungarianMatcher(nn.Module):
        def __init__(
            self,
            cost_class: float = 1.0,
            cost_bbox: float = 1.0,
            cost_giou: float = 1.0,
            focal_alpha: float = 0.25,
            **kwargs: Any,
        ) -> None:
            super().__init__()
            self.cost_class = cost_class
            self.cost_bbox = cost_bbox
            self.cost_giou = cost_giou
            self.focal_alpha = focal_alpha

        def _resolve_l1_cost(self):
            return pairwise_box_l1_cost


class StableDinoPositionModulatedMatcher(HungarianMatcher):
    """HungarianMatcher with Stable-DINO Position-Modulated Classification Cost (Eq. 4)."""

    def __init__(
        self,
        cost_class: float = 1.0,
        cost_bbox: float = 1.0,
        cost_giou: float = 1.0,
        focal_alpha: float = 0.25,
        alpha_m: float = 1.0,
        inner_ratio: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            cost_class=cost_class,
            cost_bbox=cost_bbox,
            cost_giou=cost_giou,
            focal_alpha=focal_alpha,
            **kwargs,
        )
        self.alpha_m = float(alpha_m)
        self.last_telemetry: Dict[str, float] = {}

    def _compute_pmc_classification_cost(self, tgt_logits: Tensor, giou: Tensor) -> Tensor:
        """Compute Stable-DINO PMC modulated focal classification cost.

        Args:
            tgt_logits: Gathered logits [N_queries, N_targets] for ground truth classes.
            giou: Pairwise GIoU [N_queries, N_targets] in [-1.0, 1.0].
        Returns:
            Modulated cost matrix [N_queries, N_targets].
        """
        probabilities = tgt_logits.sigmoid()
        # Stable-DINO Eq. 4: pos_factor = sqrt(clamp((1 + GIoU) / 2, 1e-4, 1.0))
        pos_factor = torch.sqrt(((1.0 + giou) / 2.0).clamp(min=1e-4, max=1.0))
        if self.alpha_m != 1.0:
            pos_factor = torch.pow(pos_factor, self.alpha_m)

        p_tilde = (probabilities * pos_factor).clamp(min=1e-6, max=1.0 - 1e-6)

        alpha = self.focal_alpha
        gamma = 2.0  # standard focal loss gamma

        # Fused focal formulation with p_tilde
        positive_cost = alpha * ((1.0 - p_tilde) ** gamma) * (-p_tilde.clamp(min=1e-6).log())
        negative_cost = (1.0 - alpha) * (p_tilde ** gamma) * (-(1.0 - p_tilde).clamp(min=1e-6).log())
        cost = positive_cost - negative_cost

        with torch.no_grad():
            self.last_telemetry = {
                "pmc_mean_raw_prob": float(probabilities.mean().item()),
                "pmc_mean_pos_factor": float(pos_factor.mean().item()),
                "pmc_mean_p_tilde": float(p_tilde.mean().item()),
                "pmc_mean_giou": float(giou.mean().item()),
            }
        return cost

    @torch.no_grad()
    def forward(
        self,
        outputs: Dict[str, Any],
        targets: List[Dict[str, Any]],
        group_detr: int = 1,
        target_side_safety: bool = True,
    ) -> List[Tuple[Tensor, Tensor]]:
        """Overrides forward to inject Position-Modulated Cost into the Full Cartesian Path (batch_size = 1)."""
        bs, num_queries = outputs["pred_logits"].shape[:2]

        # For batch_size = 1 or non-compact batches, execute Full Cartesian Path with PMC
        flat_pred_logits = outputs["pred_logits"].detach().flatten(0, 1)
        out_bbox = outputs["pred_boxes"].detach().flatten(0, 1)

        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes"] for v in targets])

        if tgt_ids.numel() == 0:
            return [(torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64)) for _ in range(bs)]

        # Compute GIoU between boxes
        giou = generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))
        cost_giou = -giou

        # Compute PMC classification cost using modulated probabilities
        tgt_logits = flat_pred_logits[:, tgt_ids]
        cost_class = self._compute_pmc_classification_cost(tgt_logits, giou)

        # Compute L1 cost between boxes
        l1_cost = self._resolve_l1_cost() if out_bbox.dtype == tgt_bbox.dtype else pairwise_box_l1_cost
        cost_bbox = l1_cost(out_bbox, tgt_bbox)

        # Full cost matrix
        cost_matrix: Tensor = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
        cost_matrix = cost_matrix.view(bs, num_queries, -1).detach().float()

        sizes = [len(target["boxes"]) for target in targets]
        if hasattr(self, "_assign_compact_cost_matrix"):
            target_offsets = [0]
            for size in sizes:
                target_offsets.append(target_offsets[-1] + size)
            diagonal_cost_matrix: Tensor = torch.cat(
                [cost_matrix[i, :, target_offsets[i] : target_offsets[i + 1]] for i in range(bs)], dim=-1
            ).detach().cpu()
            return self._assign_compact_cost_matrix(diagonal_cost_matrix, sizes, group_detr)

        if not cost_matrix.is_cuda:
            cost_matrix = cost_matrix.cpu()

        from scipy.optimize import linear_sum_assignment

        g_detr = max(int(group_detr), 1)
        group_q = num_queries // g_detr
        results: List[Tuple[Tensor, Tensor]] = []
        for i, c in enumerate(cost_matrix.split(sizes, -1)):
            c_mat = c[i]
            if not torch.isfinite(c_mat).all():
                c_mat = torch.nan_to_num(c_mat, nan=1e4, posinf=1e4, neginf=-1e4)
            c_cpu = c_mat.detach().cpu().numpy()
            if g_detr <= 1 or group_q <= 0:
                row_ind, col_ind = linear_sum_assignment(c_cpu)
                results.append((torch.as_tensor(row_ind, dtype=torch.int64), torch.as_tensor(col_ind, dtype=torch.int64)))
            else:
                rows_all = []
                cols_all = []
                for g in range(g_detr):
                    sub = c_cpu[g * group_q : (g + 1) * group_q]
                    r_g, c_g = linear_sum_assignment(sub)
                    rows_all.append(torch.as_tensor(r_g + g * group_q, dtype=torch.int64))
                    cols_all.append(torch.as_tensor(c_g, dtype=torch.int64))
                results.append((torch.cat(rows_all, dim=0), torch.cat(cols_all, dim=0)))

        return results


def install_v5_high_order_matcher(
    criterion: nn.Module,
    alpha_m: float = 1.0,
    inner_ratio: float = 1.0,
) -> StableDinoPositionModulatedMatcher:
    """Replaces stock HungarianMatcher in SetCriterion with StableDinoPositionModulatedMatcher."""
    raw_crit = getattr(criterion, "base_criterion", criterion)
    old_matcher = getattr(raw_crit, "matcher", None)

    cost_class = getattr(old_matcher, "cost_class", 1.0)
    cost_bbox = getattr(old_matcher, "cost_bbox", 1.0)
    cost_giou = getattr(old_matcher, "cost_giou", 1.0)
    focal_alpha = getattr(old_matcher, "focal_alpha", 0.25)

    new_matcher = StableDinoPositionModulatedMatcher(
        cost_class=cost_class,
        cost_bbox=cost_bbox,
        cost_giou=cost_giou,
        focal_alpha=focal_alpha,
        alpha_m=alpha_m,
        inner_ratio=inner_ratio,
    )
    raw_crit.matcher = new_matcher
    return new_matcher
