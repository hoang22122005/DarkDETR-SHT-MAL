# -*- coding: utf-8 -*-
"""Atomic Head & Localization Loss Modules for EXDARK-HOLDOUT72820-ARCH-V1.

- M1 (arch01_fdr_edge): D-FINE 32-bin non-uniform signed FDR + FGL + Full Global Union GO-LSD.
- M3 (arch03_aa_gc_qh): Assignment-Aware Class-Valid Scalar Quality Head (with learnable eta).
- M7 (arch07_mpdiou_nwd): Normalized MPDIoU + 2D Gaussian Wasserstein NWD replacing GIoU.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from rfdetr.models.criterion import SetCriterion
except ImportError:
    class SetCriterion(nn.Module):  # type: ignore[no-redef]
        pass

from .common import (
    box_cxcywh_to_xyxy,
    box_xyxy_to_cxcywh,
    elementwise_box_iou,
    init_kaiming_small_out,
    safe_logit,
    safe_sigmoid,
    sanitized_box_cxcywh,
)


# ============================================================================
# M1: D-FINE Signed Additive 32-Bin FDR + Full Global Union GO-LSD
# ============================================================================
def build_dfine_bins(num_bins: int = 32, a: float = 0.5, c: float = 0.25, max_offset: float = 0.25) -> Tensor:
    """Odd-symmetric non-uniform weighting bins W(n) scaled to [-max_offset, +max_offset]."""
    assert num_bins % 2 == 0
    w = torch.zeros(num_bins + 1, dtype=torch.float32)
    half = num_bins // 2
    for n in range(1, half):
        val = c - c * ((a / c + 1.0) ** ((num_bins - 2.0 * n) / (num_bins - 2.0)))
        w[n] = val
        w[num_bins - n] = -val
    w[half] = 0.0
    w[0] = 2.0 * w[1]
    w[num_bins] = 2.0 * w[num_bins - 1]
    scale = float(max_offset) / max(float(w[num_bins].abs().item()), 1e-6)
    return w * scale


class FDRHead(nn.Module):
    """32-bin Fine-grained Distribution Refinement accumulating residual edge logits across decoder layers."""

    def __init__(self, d_model: int = 256, hidden_dim: int = 128, num_bins: int = 32, max_offset: float = 0.25) -> None:
        super().__init__()
        self.num_bins = int(num_bins)
        self.max_offset = float(max_offset)
        self.register_buffer("bin_weights", build_dfine_bins(num_bins=self.num_bins, max_offset=self.max_offset))

        self.mlp = nn.Sequential(
            nn.Linear(d_model + 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4 * (self.num_bins + 1)),
        )
        self.arch_fdr_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        init_kaiming_small_out(self.mlp, out_layer=self.mlp[-1], out_std=1e-3)

    def forward(self, hs: Tensor, base_boxes: Tensor) -> tuple[Tensor, Tensor]:
        """Refine [L, B, Q, 4] base boxes using cumulative [L, B, Q, 4, B+1] distribution logits."""
        with torch.amp.autocast(device_type=hs.device.type, enabled=False):
            b0 = sanitized_box_cxcywh(base_boxes)
            L, B, Q, _ = hs.shape
            inp = torch.cat([hs.float(), b0], dim=-1)
            delta_logits = self.mlp(inp).view(L, B, Q, 4, self.num_bins + 1)
            cum_logits = torch.cumsum(delta_logits, dim=0)

            probs = F.softmax(cum_logits.clamp(-20.0, 20.0), dim=-1)
            w_bins = self.bin_weights.float().view(1, 1, 1, 1, -1)
            edge_offset = (probs * w_bins).sum(dim=-1) * torch.tanh(self.arch_fdr_scale.float()) * 1.315  # ~1.0 at init

            w_b = b0[..., 2]
            h_b = b0[..., 3]
            xyxy = box_cxcywh_to_xyxy(b0)
            x1, y1, x2, y2 = xyxy.unbind(-1)
            dl, dt, dr, db = edge_offset.unbind(-1)
            refined_xyxy = torch.stack([x1 - dl * w_b, y1 - dt * h_b, x2 + dr * w_b, y2 + db * h_b], dim=-1)
            refined_boxes = box_xyxy_to_cxcywh(refined_xyxy)
        return refined_boxes.to(base_boxes.dtype), cum_logits


def _fgl_loss(
    cum_logits_layer: Tensor,
    base_boxes_layer: Tensor,
    refined_boxes_layer: Tensor,
    target_boxes: Tensor,
    bin_weights: Tensor,
    indices: list[tuple[Tensor, Tensor]],
    num_boxes: Tensor,
) -> Tensor:
    """Fine-Grained Localization (FGL) loss via IoU-weighted linear bin interpolation CE."""
    idx_b = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    idx_q = torch.cat([src for src, _ in indices])
    if idx_b.numel() == 0:
        return cum_logits_layer.sum() * 0.0

    tgt = torch.cat([t_b[j] for t_b, (_, j) in zip(target_boxes, indices)], dim=0).float()
    b0 = sanitized_box_cxcywh(base_boxes_layer[idx_b, idx_q]).float()
    b_ref = sanitized_box_cxcywh(refined_boxes_layer[idx_b, idx_q]).float()
    logits = cum_logits_layer[idx_b, idx_q].float()  # [M, 4, B+1]

    xyxy_0 = box_cxcywh_to_xyxy(b0)
    xyxy_t = box_cxcywh_to_xyxy(tgt)
    w0 = b0[:, 2:3].clamp(min=1e-4)
    h0 = b0[:, 3:4].clamp(min=1e-4)
    phi_gt = torch.cat([
        (xyxy_0[:, 0:1] - xyxy_t[:, 0:1]) / w0,
        (xyxy_0[:, 1:2] - xyxy_t[:, 1:2]) / h0,
        (xyxy_t[:, 2:3] - xyxy_0[:, 2:3]) / w0,
        (xyxy_t[:, 3:4] - xyxy_0[:, 3:4]) / h0,
    ], dim=-1)  # [M, 4]

    bw = bin_weights.float()
    n_max = bw.numel() - 1
    phi_c = phi_gt.clamp(float(bw[0].item()), float(bw[-1].item()))
    right_idx = torch.searchsorted(bw, phi_c.contiguous()).clamp(1, n_max)
    left_idx = (right_idx - 1).clamp(0, n_max - 1)
    wl = bw[left_idx]
    wr = bw[right_idx]
    denom = (wr - wl).clamp(min=1e-6)
    w_right = ((phi_c - wl) / denom).clamp(0.0, 1.0)
    w_left = 1.0 - w_right

    log_probs = F.log_softmax(logits.clamp(-20.0, 20.0), dim=-1)  # [M, 4, B+1]
    lp_left = log_probs.gather(-1, left_idx.unsqueeze(-1)).squeeze(-1)
    lp_right = log_probs.gather(-1, right_idx.unsqueeze(-1)).squeeze(-1)
    ce_edges = -(w_left * lp_left + w_right * lp_right).mean(dim=-1)  # [M]

    with torch.no_grad():
        iou_w = elementwise_box_iou(b_ref.detach(), tgt).clamp(min=0.1)
    return (ce_edges * iou_w).sum() / num_boxes.clamp(min=1.0)


def _golsd_ddf_loss(
    cum_logits: Tensor,
    outputs: dict[str, Any],
    all_indices: list[list[tuple[Tensor, Tensor]]],
    targets: list[dict[str, Tensor]],
    num_layers: int,
    temperature: float = 5.0,
) -> Tensor:
    """Full Global Union Set (Km matched IoU-weighted + Ku unmatched conf-weighted) GO-LSD DDF KL."""
    if num_layers < 2:
        return cum_logits.sum() * 0.0

    teacher_logits = cum_logits[-1].detach()  # [B, Q, 4, B+1]
    B, Q, _, _ = teacher_logits.shape
    device = teacher_logits.device
    teacher_prob = F.softmax((teacher_logits / temperature).clamp(-20.0, 20.0), dim=-1)

    with torch.no_grad():
        weights = torch.zeros((B, Q), device=device, dtype=torch.float32)
        pred_boxes_last = outputs["pred_boxes"].detach()
        pred_probs_last = safe_sigmoid(outputs["pred_logits"].detach()).max(dim=-1).values  # [B, Q]

        # 1. Union of matched queries across all L decoder layers (Km) weighted by final IoU
        union_matched = torch.zeros((B, Q), device=device, dtype=torch.bool)
        for layer_indices in all_indices[:num_layers]:
            for b, (src_q, tgt_j) in enumerate(layer_indices):
                if src_q.numel() == 0:
                    continue
                union_matched[b, src_q] = True
                iou_k = elementwise_box_iou(pred_boxes_last[b, src_q], targets[b]["boxes"][tgt_j])
                weights[b, src_q] = torch.maximum(weights[b, src_q], iou_k.clamp(min=0.1))

        # 2. Top unmatched confident queries per image (Ku) weighted by confidence
        for b in range(B):
            unmatched_q = (~union_matched[b]).nonzero(as_tuple=False).squeeze(-1)
            if unmatched_q.numel() > 0:
                unm_scores = pred_probs_last[b, unmatched_q]
                k_top = min(64, int(unmatched_q.numel()))
                top_vals, top_idx = torch.topk(unm_scores, k=k_top)
                sel_q = unmatched_q[top_idx]
                weights[b, sel_q] = top_vals.clamp(min=0.05)

    w_norm = weights.sum().clamp(min=1e-4)
    ddf_total = cum_logits.new_zeros(())
    for l_idx in range(num_layers - 1):
        stud_log_prob = F.log_softmax((cum_logits[l_idx].float() / temperature).clamp(-20.0, 20.0), dim=-1)
        kl = F.kl_div(stud_log_prob, teacher_prob, reduction="none").sum(dim=-1).mean(dim=-1)  # [B, Q]
        ddf_total = ddf_total + ((kl * weights).sum() / w_norm) * (temperature * temperature)
    return ddf_total / float(num_layers - 1)


def _fdr_transformer_hook(mod: nn.Module, args: tuple[Any, ...], output: Any) -> None:
    mod._arch_fdr_hs = output[0]


def _fdr_model_hook(mod: nn.Module, args: tuple[Any, ...], outputs: dict[str, Any]) -> dict[str, Any]:
    tf = mod.transformer
    hs = getattr(tf, "_arch_fdr_hs", None)
    tf._arch_fdr_hs = None
    if hs is None or "pred_boxes" not in outputs:
        return outputs

    outputs = dict(outputs)
    aux_list = outputs.get("aux_outputs", [])
    base_layers = [dict(a)["pred_boxes"] for a in aux_list] + [outputs["pred_boxes"]]
    base_stack = torch.stack(base_layers, dim=0)  # [L, B, Q, 4]
    refined_stack, cum_logits = mod.arch_fdr_head(hs, base_stack)

    if aux_list:
        new_aux = []
        for idx, a in enumerate(aux_list):
            ad = dict(a)
            ad["pred_boxes"] = refined_stack[idx]
            new_aux.append(ad)
        outputs["aux_outputs"] = new_aux
    outputs["pred_boxes"] = refined_stack[-1]
    if mod.training:
        outputs["arch_fdr_cum_logits"] = cum_logits
        outputs["arch_fdr_base_boxes"] = base_stack
        outputs["arch_fdr_refined_boxes"] = refined_stack
    return outputs


def install_fdr_edge(model: nn.Module, criterion: nn.Module | None, use_golsd: bool = False) -> None:
    """Install M1 (D-FINE 32-Bin Signed FDR + FGL + Full Global Union GO-LSD)."""
    if not hasattr(model, "arch_fdr_head"):
        d_model = int(getattr(model.transformer, "d_model", 256))
        model.arch_fdr_head = FDRHead(d_model=d_model, hidden_dim=max(64, d_model // 2), num_bins=32)
        model.transformer.register_forward_hook(_fdr_transformer_hook)
        model.register_forward_hook(_fdr_model_hook)

    if criterion is not None and not getattr(criterion, "_arch_fdr_patched", False):
        criterion._arch_fdr_patched = True
        criterion._compile_batched_detection_losses = False
        criterion.weight_dict["loss_arch_fgl"] = 0.15
        if use_golsd:
            criterion.weight_dict["loss_arch_ddf"] = 1.50
        base_cls = type(criterion)

        class _ArchFDRCriterion(base_cls):  # type: ignore[misc,valid-type]
            def forward(self, outputs: dict[str, Any], targets: list[dict[str, Tensor]], num_boxes: Any = None) -> dict[str, Tensor]:
                clean_out = {k: v for k, v in outputs.items() if not k.startswith("arch_fdr_")}
                losses = super().forward(clean_out, targets, num_boxes=num_boxes)
                if "arch_fdr_cum_logits" not in outputs:
                    return losses

                cum_logits = outputs["arch_fdr_cum_logits"]
                base_stack = outputs["arch_fdr_base_boxes"]
                ref_stack = outputs["arch_fdr_refined_boxes"]
                num_l = cum_logits.shape[0]
                g_detr = self.group_detr if self.training else 1

                # Layer match order aligns: aux_0, aux_1, ..., final -> reorder cleanly to [0..num_l-1]
                aux_outs = clean_out.get("aux_outputs", [])
                layer_outs = list(aux_outs) + [{"pred_logits": clean_out["pred_logits"], "pred_boxes": clean_out["pred_boxes"]}]
                with torch.no_grad():
                    all_indices = [self.matcher(lo, targets, group_detr=g_detr) for lo in layer_outs]

                nb = self.num_boxes_for_targets(clean_out, targets) if num_boxes is None else torch.as_tensor(num_boxes, dtype=torch.float32, device=cum_logits.device)
                tgt_boxes = [t["boxes"] for t in targets]
                bw = build_dfine_bins(32, max_offset=0.25).to(cum_logits.device)

                fgl_sum = cum_logits.new_zeros(())
                for l_idx in range(num_l):
                    fgl_sum = fgl_sum + _fgl_loss(
                        cum_logits[l_idx], base_stack[l_idx], ref_stack[l_idx], tgt_boxes, bw, all_indices[l_idx], nb
                    )
                losses["loss_arch_fgl"] = fgl_sum / float(num_l)
                if use_golsd:
                    losses["loss_arch_ddf"] = _golsd_ddf_loss(cum_logits, clean_out, all_indices, targets, num_l)
                return losses

        criterion.__class__ = _ArchFDRCriterion


# ============================================================================
# M3: Assignment-Aware Class-Valid Scalar Quality Head (AA-GC-QH)
# ============================================================================
class AAQualityHead(nn.Module):
    """Predicts scalar box localization+classification quality q and learnable fusion exponent eta."""

    def __init__(self, d_model: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model + 7, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        # softplus(0.0) ~ 0.693; init -0.25 -> softplus(-0.25) ~ 0.576 calibration power
        self.arch_eta_logit = nn.Parameter(torch.tensor(-0.25, dtype=torch.float32))
        init_kaiming_small_out(self.mlp, out_layer=self.mlp[-1], out_std=1e-3)

    def eta(self) -> Tensor:
        return F.softplus(self.arch_eta_logit.float()).clamp(0.1, 2.0)

    def forward(self, hs_last: Tensor, boxes_cxcywh: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=hs_last.device.type, enabled=False):
            b = sanitized_box_cxcywh(boxes_cxcywh)
            cx, cy, w, h = b.unbind(-1)
            log_w = torch.log(w.clamp(min=1e-4))
            log_h = torch.log(h.clamp(min=1e-4))
            log_ar = torch.log(w.clamp(min=1e-4) / h.clamp(min=1e-4))
            geo7 = torch.stack([cx, cy, w, h, log_w, log_h, log_ar], dim=-1)
            q_logit = self.mlp(torch.cat([hs_last.float(), geo7], dim=-1))
        return q_logit


def _aa_qh_transformer_hook(mod: nn.Module, args: tuple[Any, ...], output: Any) -> None:
    hs = output[0]
    mod._arch_qh_hs = hs[-1] if hs is not None else None


def _aa_qh_model_hook(mod: nn.Module, args: tuple[Any, ...], outputs: dict[str, Any]) -> dict[str, Any]:
    tf = mod.transformer
    hs_last = getattr(tf, "_arch_qh_hs", None)
    tf._arch_qh_hs = None
    if hs_last is None or "pred_boxes" not in outputs or "pred_logits" not in outputs:
        return outputs

    outputs = dict(outputs)
    q_logit = mod.arch_quality_head(hs_last, outputs["pred_boxes"])
    eta = mod.arch_quality_head.eta()

    if mod.training:
        outputs["arch_quality_logits"] = q_logit
        outputs["arch_eta"] = eta
    else:
        with torch.amp.autocast(device_type=q_logit.device.type, enabled=False):
            q_prob = safe_sigmoid(q_logit)
            p_raw = safe_sigmoid(outputs["pred_logits"])
            p_cal = (p_raw * (q_prob ** eta)).clamp(1e-6, 1.0 - 1e-6)
            outputs["pred_logits"] = safe_logit(p_cal).to(outputs["pred_logits"].dtype)
    return outputs


def install_aa_quality_head(model: nn.Module, criterion: nn.Module | None) -> None:
    """Install M3 (Assignment-Aware Class-Valid Scalar Quality Head) on LWDETR + SetCriterion."""
    if not hasattr(model, "arch_quality_head"):
        d_model = int(getattr(model.transformer, "d_model", 256))
        model.arch_quality_head = AAQualityHead(d_model=d_model)
        model.transformer.register_forward_hook(_aa_qh_transformer_hook)
        model.register_forward_hook(_aa_qh_model_hook)

    if criterion is not None and not getattr(criterion, "_arch_qh_patched", False):
        criterion._arch_qh_patched = True
        criterion._compile_batched_detection_losses = False
        criterion.weight_dict["loss_arch_quality"] = 1.0
        base_cls = type(criterion)

        class _ArchQualityCriterion(base_cls):  # type: ignore[misc,valid-type]
            def forward(self, outputs: dict[str, Any], targets: list[dict[str, Tensor]], num_boxes: Any = None) -> dict[str, Tensor]:
                clean_out = {k: v for k, v in outputs.items() if not k.startswith("arch_")}
                losses = super().forward(clean_out, targets, num_boxes=num_boxes)
                if "arch_quality_logits" not in outputs:
                    return losses

                q_logit = outputs["arch_quality_logits"].squeeze(-1).float()  # [B, Q]
                eta = outputs["arch_eta"].float()
                raw_logits = clean_out["pred_logits"].detach().float()
                pred_boxes = clean_out["pred_boxes"].detach().float()
                B, Q = q_logit.shape
                g_detr = self.group_detr if self.training else 1

                with torch.no_grad():
                    indices = self.matcher({"pred_logits": raw_logits, "pred_boxes": pred_boxes}, targets, group_detr=g_detr)
                    # Note: RF-DETR num_classes = max_id + 1; exclude trailing/unused slot if needed via [:raw_logits.shape[-1]]
                    p_all = safe_sigmoid(raw_logits)
                    p_max, pred_cls = p_all.max(dim=-1)

                q_sel_logits: list[Tensor] = []
                p_sel_probs: list[Tensor] = []
                targets_list: list[Tensor] = []
                weights_list: list[Tensor] = []

                for b in range(B):
                    src_q, tgt_j = indices[b]
                    matched_mask = torch.zeros(Q, dtype=torch.bool, device=q_logit.device)
                    if src_q.numel() > 0:
                        matched_mask[src_q] = True
                        with torch.no_grad():
                            iou = elementwise_box_iou(pred_boxes[b, src_q], targets[b]["boxes"][tgt_j])
                            cls_ok = (pred_cls[b, src_q] == targets[b]["labels"][tgt_j]).float()
                            y_pos = iou * cls_ok
                        q_sel_logits.append(q_logit[b, src_q])
                        p_sel_probs.append(p_max[b, src_q])
                        targets_list.append(y_pos)
                        weights_list.append(torch.ones_like(y_pos))

                    unmatched = (~matched_mask).nonzero(as_tuple=False).squeeze(-1)
                    if unmatched.numel() > 0:
                        k_neg = min(30, int(unmatched.numel()))
                        _, top_i = torch.topk(p_max[b, unmatched], k=k_neg)
                        neg_q = unmatched[top_i]
                        q_sel_logits.append(q_logit[b, neg_q])
                        p_sel_probs.append(p_max[b, neg_q])
                        targets_list.append(torch.zeros(k_neg, device=q_logit.device, dtype=torch.float32))
                        weights_list.append(torch.full((k_neg,), 0.5, device=q_logit.device, dtype=torch.float32))

                if not q_sel_logits:
                    losses["loss_arch_quality"] = q_logit.sum() * 0.0 + eta * 0.0
                    return losses

                ql_all = torch.cat(q_sel_logits)
                p_all_sel = torch.cat(p_sel_probs)
                y_all = torch.cat(targets_list)
                w_all = torch.cat(weights_list)

                bce = F.binary_cross_entropy_with_logits(ql_all.clamp(-15.0, 15.0), y_all, reduction="none")
                log_s = torch.log(p_all_sel.clamp(min=1e-6)) + eta * F.logsigmoid(ql_all.clamp(-15.0, 15.0))
                s_cal = torch.exp(log_s).clamp(1e-6, 1.0 - 1e-6)
                cal_loss = F.smooth_l1_loss(s_cal, y_all, beta=0.1, reduction="none")

                denom = w_all.sum().clamp(min=1.0)
                losses["loss_arch_quality"] = ((bce + 0.5 * cal_loss) * w_all).sum() / denom
                return losses

        criterion.__class__ = _ArchQualityCriterion


# M12: class-valid COCO threshold quality, with monotonic probabilities.
class CQHHead(nn.Module):
    def __init__(self, d_model: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_model + 7, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 10))
        init_kaiming_small_out(self.mlp, out_layer=self.mlp[-1], out_std=1e-3)
        with torch.no_grad():
            self.mlp[-1].bias[1:].fill_(-4.0)

    def forward(self, hs_last: Tensor, boxes: Tensor) -> Tensor:
        b = sanitized_box_cxcywh(boxes)
        w, h = b[..., 2].clamp(min=1e-4), b[..., 3].clamp(min=1e-4)
        geo = torch.stack([b[..., 0], b[..., 1], w, h, w.log(), h.log(), (w / h).log()], dim=-1)
        raw = self.mlp(torch.cat([hs_last.float(), geo], dim=-1))
        # Sigmoid is monotonic in logits; positive increments make threshold probabilities decrease.
        return torch.cat([raw[..., :1], raw[..., :1] - torch.cumsum(F.softplus(raw[..., 1:]), dim=-1)], dim=-1)


def _cqh_transformer_hook(mod: nn.Module, args: tuple[Any, ...], output: Any) -> None:
    mod._arch_cqh_hs = output[0][-1]


def _cqh_model_hook(mod: nn.Module, args: tuple[Any, ...], outputs: dict[str, Any]) -> dict[str, Any]:
    hs = getattr(mod.transformer, "_arch_cqh_hs", None)
    mod.transformer._arch_cqh_hs = None
    if hs is None:
        raise RuntimeError("CQH decoder hidden state missing")
    out = dict(outputs)
    q_logits = mod.arch_cqh_head(hs, out["pred_boxes"])
    if mod.training:
        out["arch_cqh_logits"] = q_logits
    else:
        q = torch.sigmoid(q_logits.float()).mean(dim=-1, keepdim=True)
        p = safe_sigmoid(out["pred_logits"])
        out["pred_logits"] = safe_logit((p * q).clamp(1e-6, 1 - 1e-6)).to(out["pred_logits"].dtype)
    return out


def install_cqh_head(model: nn.Module, criterion: nn.Module | None) -> None:
    if not hasattr(model, "arch_cqh_head"):
        model.arch_cqh_head = CQHHead(d_model=int(getattr(model.transformer, "d_model", 256)))
        model.transformer.register_forward_hook(_cqh_transformer_hook)
        model.register_forward_hook(_cqh_model_hook)
    if criterion is None or getattr(criterion, "_arch_cqh_patched", False):
        return
    criterion._arch_cqh_patched = True
    criterion._compile_batched_detection_losses = False
    criterion.weight_dict["loss_arch_cqh"] = 1.0
    base_cls = type(criterion)

    class _ArchCQHCriterion(base_cls):  # type: ignore[misc,valid-type]
        def forward(self, outputs: dict[str, Any], targets: list[dict[str, Tensor]], num_boxes: Any = None) -> dict[str, Tensor]:
            clean = {k: v for k, v in outputs.items() if not k.startswith("arch_")}
            losses = super().forward(clean, targets, num_boxes=num_boxes)
            if "arch_cqh_logits" not in outputs:
                return losses
            q_logits = outputs["arch_cqh_logits"].float()
            raw_logits = clean["pred_logits"].detach().float()
            boxes = clean["pred_boxes"].detach().float()
            with torch.no_grad():
                matched = self.matcher({"pred_logits": raw_logits, "pred_boxes": boxes}, targets, group_detr=self.group_detr if self.training else 1)
                cls = raw_logits.argmax(dim=-1)
                labels = torch.zeros_like(q_logits)
                weights = torch.full(q_logits.shape[:2], 0.10, device=q_logits.device)
                thresholds = torch.arange(0.50, 1.00, 0.05, device=q_logits.device).view(1, -1)
                for b, (src, tgt) in enumerate(matched):
                    if src.numel() == 0:
                        continue
                    iou = elementwise_box_iou(boxes[b, src], targets[b]["boxes"][tgt]).view(-1, 1)
                    valid = (cls[b, src] == targets[b]["labels"][tgt]).view(-1, 1)
                    labels[b, src] = ((iou >= thresholds) & valid).float()
                    weights[b, src] = 1.0
                # Hard negatives from unassigned high-confidence queries, one mechanism of target sampling.
                for b, (src, _) in enumerate(matched):
                    unmatched = torch.ones(q_logits.shape[1], dtype=torch.bool, device=q_logits.device)
                    unmatched[src] = False
                    ids = unmatched.nonzero(as_tuple=False).flatten()
                    if ids.numel():
                        top = raw_logits[b, ids].sigmoid().max(dim=-1).values.topk(min(30, ids.numel())).indices
                        weights[b, ids[top]] = 0.5
            bce = F.binary_cross_entropy_with_logits(q_logits.clamp(-20, 20), labels, reduction="none").mean(dim=-1)
            losses["loss_arch_cqh"] = (bce * weights).sum() / weights.sum().clamp(min=1)
            return losses

    criterion.__class__ = _ArchCQHCriterion


# ============================================================================
# M7: Normalized MPDIoU + 2D Gaussian Wasserstein NWD (Atomic Loss Only)
# ============================================================================
def compute_mpdiou_nwd_loss(src_boxes: Tensor, target_boxes: Tensor, nwd_c: float = 0.05, nwd_w: float = 0.35) -> Tensor:
    """Compute convex 0.65*(1 - MPDIoU) + 0.35*(1 - NWD) per box in FP32."""
    p = sanitized_box_cxcywh(src_boxes)
    g = sanitized_box_cxcywh(target_boxes)
    iou = elementwise_box_iou(p, g)

    p_xyxy = box_cxcywh_to_xyxy(p)
    g_xyxy = box_cxcywh_to_xyxy(g)
    d1_sq = (p_xyxy[:, 0] - g_xyxy[:, 0]).pow(2) + (p_xyxy[:, 1] - g_xyxy[:, 1]).pow(2)
    d2_sq = (p_xyxy[:, 2] - g_xyxy[:, 2]).pow(2) + (p_xyxy[:, 3] - g_xyxy[:, 3]).pow(2)
    mpdiou = iou - (d1_sq + d2_sq) / 2.0

    w2_sq = (
        (p[:, 0] - g[:, 0]).pow(2)
        + (p[:, 1] - g[:, 1]).pow(2)
        + 0.25 * ((p[:, 2] - g[:, 2]).pow(2) + (p[:, 3] - g[:, 3]).pow(2))
    )
    nwd = torch.exp(-torch.sqrt(w2_sq + 1e-7) / float(nwd_c))
    loss = (1.0 - float(nwd_w)) * (1.0 - mpdiou) + float(nwd_w) * (1.0 - nwd)
    return torch.nan_to_num(loss, nan=0.0, posinf=4.0, neginf=0.0)


class MPDIoUNWDLossModule(nn.Module):
    """Named nn.Module wrapper so preflight_auditor verifies live forward execution via criterion.criterion_loss_fn."""

    def __init__(self, nwd_c: float = 0.05, nwd_w: float = 0.35, mode: str = "mpdiou") -> None:
        super().__init__()
        self.nwd_c = float(nwd_c)
        self.nwd_w = float(nwd_w)
        self.mode = mode

    def forward(self, src_boxes: Tensor, target_boxes: Tensor) -> Tensor:
        if self.mode == "mpdiou":
            return compute_mpdiou_nwd_loss(src_boxes, target_boxes, nwd_c=self.nwd_c, nwd_w=0.0)
        if self.mode == "nwd":
            return compute_mpdiou_nwd_loss(src_boxes, target_boxes, nwd_c=self.nwd_c, nwd_w=1.0)
        raise ValueError(self.mode)


def install_mpdiou_nwd_loss(model: nn.Module, criterion: nn.Module | None, mode: str = "mpdiou") -> None:
    """Install M7 (Atomic Normalized MPDIoU + Gaussian NWD Box Loss replacing GIoU)."""
    if criterion is None or getattr(criterion, "_arch_mpdiou_patched", False):
        return
    criterion._arch_mpdiou_patched = True
    criterion._compile_batched_detection_losses = False
    criterion.criterion_loss_fn = MPDIoUNWDLossModule(mode=mode)
    base_cls = type(criterion)

    class _ArchMPDIoUNWDCriterion(base_cls):  # type: ignore[misc,valid-type]
        def loss_boxes(
            self,
            outputs: dict[str, Any],
            targets: list[dict[str, Tensor]],
            indices: list[tuple[Tensor, Tensor]],
            num_boxes: Tensor,
            matched_targets: Any = None,
        ) -> dict[str, Tensor]:
            assert "pred_boxes" in outputs
            idx = self._get_src_permutation_idx(indices) if matched_targets is None else matched_targets.source_indices
            src_boxes = outputs["pred_boxes"][idx]
            target_boxes = (
                torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)
                if matched_targets is None
                else matched_targets.boxes
            )
            loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none")
            valid_mask = self._matched_valid_mask(targets, indices)
            if valid_mask is not None:
                loss_bbox = loss_bbox * valid_mask[:, None]

            loss_geom = self.criterion_loss_fn(src_boxes, target_boxes)
            if valid_mask is not None:
                loss_geom = loss_geom * valid_mask.float()

            return {
                "loss_bbox": loss_bbox.sum() / num_boxes,
                "loss_giou": loss_geom.sum() / num_boxes,
            }

    criterion.__class__ = _ArchMPDIoUNWDCriterion
