"""Frozen, independent loss interventions for the stock-start 2026-11-02 cohort.

MAL is a DEIM-style soft-IoU classification adaptation; DFM is a focal soft-IoU
classification adaptation, NOT a Wasserstein implementation. O2M adds positive
top-3 matching within each query group. No trainable loss parameters or schedules.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def xyxy(boxes):
    boxes = boxes.float().clamp(1e-4, 1.0)
    c, size = boxes[..., :2], boxes[..., 2:]
    return torch.cat((c - size / 2, c + size / 2), -1)


def pair_iou(boxes1, boxes2):
    a, b = xyxy(boxes1), xyxy(boxes2)
    lt, rb = torch.maximum(a[:, None, :2], b[None, :, :2]), torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    area1, area2 = (a[:, 2:] - a[:, :2]).prod(-1), (b[:, 2:] - b[:, :2]).prod(-1)
    union = (area1[:, None] + area2[None, :] - inter).clamp_min(1e-6)
    iou = (inter / union).clamp(0, 1)
    cover_lt, cover_rb = torch.minimum(a[:, None, :2], b[None, :, :2]), torch.maximum(a[:, None, 2:], b[None, :, 2:])
    cover = (cover_rb - cover_lt).clamp_min(0).prod(-1).clamp_min(1e-6)
    giou = iou - (cover - union) / cover
    return torch.nan_to_num(iou, nan=0.0), torch.nan_to_num(giou, nan=0.0).clamp(-1, 1)


class AtomicLoss(nn.Module):
    def __init__(self, mode, num_classes=12):
        super().__init__()
        if mode not in ('mal', 'o2m', 'dfm'):
            raise ValueError(mode)
        self.mode = mode
        self.num_classes = int(num_classes)
        self.calls = 0

    def forward(self, outputs, targets, indices=None, num_boxes=None, groups=1):
        self.calls += 1
        logits, boxes = outputs['pred_logits'].float(), outputs['pred_boxes'].float()
        if not torch.isfinite(logits).all() or not torch.isfinite(boxes).all():
            raise FloatingPointError('nonfinite predictions before atomic loss')
        for target in targets:
            if len(target['labels']) and not ((target['labels'] >= 0) & (target['labels'] < self.num_classes)).all():
                raise ValueError(f'expected remapped labels 0..{self.num_classes - 1}')
        if logits.shape[-1] != self.num_classes + 1:
            raise ValueError(f'expected {self.num_classes} foreground logits plus background slot')
        if self.mode == 'o2m':
            return self.o2m(logits, boxes, targets, groups)
        soft, positive = torch.zeros_like(logits), torch.zeros_like(logits, dtype=torch.bool)
        for batch_idx, (src, dst) in enumerate(indices):
            if not len(src):
                continue
            gt = targets[batch_idx]
            quality = pair_iou(boxes[batch_idx, src].detach(), gt['boxes'][dst].detach())[0].diagonal()
            labels = gt['labels'][dst]
            soft[batch_idx, src, labels] = quality.pow(1.5) if self.mode == 'mal' else quality
            positive[batch_idx, src, labels] = True
        prob = logits.sigmoid()
        if self.mode == 'mal':
            weight = torch.where(positive, torch.ones_like(prob), prob.detach().pow(1.5))
        else:
            alpha = torch.where(positive, 0.25, 0.75)
            weight = alpha * (soft - prob).abs().pow(1.5)
        # Stable soft-label BCE; the weight is intentionally differentiable for DFM.
        loss = (weight * F.binary_cross_entropy_with_logits(logits, soft, reduction='none')).sum()
        return self.checked(loss / torch.as_tensor(num_boxes, device=logits.device).clamp_min(1.0))

    @staticmethod
    def checked(loss):
        if not torch.isfinite(loss):
            raise FloatingPointError('atomic loss is nonfinite')
        return torch.nan_to_num(loss, nan=0.0)

    def o2m(self, logits, boxes, targets, groups):
        if logits.shape[1] % groups:
            raise ValueError('query count not divisible by query groups')
        count = logits.shape[1] // groups
        terms = []
        for bi, target in enumerate(targets):
            if not len(target['labels']):
                continue
            gt = target['boxes'].float().clamp(1e-4, 1.0)
            for group in range(groups):
                start, end = group * count, (group + 1) * count
                pred = boxes[bi, start:end].clamp(1e-4, 1.0)
                iou, giou = pair_iou(pred, gt)
                prob = logits[bi, start:end].sigmoid()
                with torch.no_grad():
                    score = prob[:, target['labels']].pow(0.4) * iou.clamp_min(1e-6).pow(0.6)
                    chosen = score.topk(min(3, count), dim=0).indices
                    allowed = torch.zeros_like(score, dtype=torch.bool)
                    allowed.scatter_(0, chosen, True)
                    # Each selected query has one target, preventing contradictory labels.
                    assignment = score.masked_fill(~allowed, -1).argmax(dim=1)
                    src = allowed.any(dim=1).nonzero(as_tuple=True)[0]
                    dst = assignment[src]
                selected_logits = logits[bi, start:end][src, target['labels'][dst]]
                cls = (0.25 * (1 - selected_logits.sigmoid()).pow(2) * F.softplus(-selected_logits)).sum()
                l1 = F.l1_loss(pred[src], gt[dst], reduction='sum')
                geo = (1 - giou[src, dst]).sum()
                terms.append((cls + 2.5 * l1 + geo) / max(1, len(src)))
        return self.checked(0.35 * torch.stack(terms).mean()) if terms else logits.sum() * 0


def install_atomic_criterion(criterion, mode, num_classes=12):
    """Use the real SetCriterion matching/normalization for all decoder/encoder layers."""
    if mode in ('m0', 'm1'):
        return criterion
    from rfdetr.models.criterion import SetCriterion

    class AtomicCriterion(SetCriterion):
        def loss_labels(self, outputs, targets, indices, num_boxes, log=True, matched_targets=None):
            original = super().loss_labels(outputs, targets, indices, num_boxes, log, matched_targets)
            if self.training and self.atomic_mode in ('mal', 'dfm'):
                alternative = self.intervention(outputs, targets, indices, num_boxes)
                delta = 0.5 * (alternative - original['loss_ce'])
                self.record_effect(delta, outputs['pred_logits'])
                original['loss_ce'] = original['loss_ce'] + delta
            return original

        def record_effect(self, delta, logits):
            if getattr(self, 'audit_effect', False) and torch.is_grad_enabled():
                grad = torch.autograd.grad(delta, logits, retain_graph=True)[0]
                value = float(grad.float().norm())
                if not value > 0 or not torch.isfinite(grad).all():
                    raise AssertionError('intervention has no finite nonzero gradient effect')
                self.effect_proof.append(value)

        def forward(self, outputs, targets, num_boxes=None):
            losses = super().forward(outputs, targets, num_boxes)
            if self.training and self.atomic_mode == 'o2m':
                groups = self.group_detr if self.training else 1
                extra = self.intervention(outputs, targets, groups=groups)
                self.record_effect(extra, outputs['pred_logits'])
                losses['loss_atomic_o2m'] = extra
            return losses

    criterion.__class__ = AtomicCriterion
    criterion.atomic_mode = mode
    criterion.intervention = AtomicLoss(mode, num_classes=num_classes)
    criterion.audit_effect = False
    if mode == 'o2m':
        criterion.weight_dict = dict(criterion.weight_dict, loss_atomic_o2m=1.0)
    return criterion


def loss_contract_tests():
    """Real backward checks: no-GT, class 11, grouping, active gradients and finite geometry."""
    torch.manual_seed(42)
    target = [{'labels': torch.tensor([0, 11]), 'boxes': torch.tensor([[.3,.3,.2,.2],[.7,.7,.2,.2]])}]
    idx = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
    values = {}
    for mode in ('mal', 'dfm', 'o2m'):
        logits = torch.randn(1, 8, 13, requires_grad=True)
        boxes = torch.rand(1, 8, 4, requires_grad=True)
        module = AtomicLoss(mode)
        value = module({'pred_logits': logits, 'pred_boxes': boxes}, target, idx, 2., groups=2)
        value.backward()
        assert torch.isfinite(value) and logits.grad.norm() > 0
        if mode == 'o2m':
            assert boxes.grad.norm() > 0
        # Correctly handles class11 as foreground; background slot12 is never a GT label.
        if mode != 'o2m':
            assert logits.grad[0, 1, 11].abs() > 0
        values[mode] = float(value.detach())
        empty = [{'labels': torch.empty(0, dtype=torch.long), 'boxes': torch.empty(0,4)}]
        z = module({'pred_logits': logits.detach(), 'pred_boxes': boxes.detach()}, empty,
                   [(torch.empty(0,dtype=torch.long),torch.empty(0,dtype=torch.long))], 1., groups=2)
        assert torch.isfinite(z)
    return values
