# -*- coding: utf-8 -*-
"""Atomic Decoder & Spatial Refiner Modules for EXDARK-HOLDOUT72820-ARCH-V1.

- M2 (arch02_pgr_bias): Continuous 8D Polar-Log + Cosine Semantic Bias injected
  into stock TransformerDecoderLayer.self_attn per group_detr (zero Q/K/V rewrite).
- M4 (arch04_besr): Boundary Evidence Signed Edge Refiner (grid_sample on P4 edges + H).
- M8 (arch08_coupled_iter_ref): Coupled layerwise reference refinement updating
  MSDeformAttn cross-attention locations + LWDETR bbox_embed base references.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .common import (
    box_cxcywh_to_xyxy,
    box_xyxy_to_cxcywh,
    init_kaiming_small_out,
    sanitized_box_cxcywh,
)


# ============================================================================
# M2: Stock Self-Attn 8D Polar-Log + Semantic Similarity Geometry Bias
# ============================================================================
class StockPGRBiasModule(nn.Module):
    """Computes pairwise [B*G*H, Nq, Nq] relational bias from 7D polar-log geometry + semantic similarity."""

    def __init__(self, d_model: int = 256, num_heads: int = 8, num_layers: int = 4) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.geo_mlp = nn.Sequential(
            nn.Linear(8, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, self.num_heads),
        )
        self.arch_head_gain = nn.Parameter(torch.full((self.num_layers, self.num_heads), 0.25, dtype=torch.float32))
        init_kaiming_small_out(self.geo_mlp, out_layer=self.geo_mlp[-1], out_std=1e-2)

    def forward(self, q_grp: Tensor, ref_boxes_full: Tensor, layer_idx: int) -> Tensor:
        """Return additive attention bias of shape [B_eff * H, Nq, Nq] in FP32."""
        with torch.amp.autocast(device_type=q_grp.device.type, enabled=False):
            b_eff, nq, _ = q_grp.shape
            # Match TransformerDecoderLayer split order: group outer, batch inner (`cat(x.split(nq, dim=1), dim=0)`)
            boxes = torch.cat(ref_boxes_full.float().split(nq, dim=1), dim=0)
            if boxes.shape[0] != b_eff:
                boxes = boxes.reshape(b_eff, nq, 4)
            cx, cy, w, h = boxes.unbind(-1)
            w = w.clamp(min=1e-4)
            h = h.clamp(min=1e-4)

            dx = (cx.unsqueeze(2) - cx.unsqueeze(1)) / torch.sqrt((w.unsqueeze(2) * w.unsqueeze(1)).clamp(min=1e-8))
            dy = (cy.unsqueeze(2) - cy.unsqueeze(1)) / torch.sqrt((h.unsqueeze(2) * h.unsqueeze(1)).clamp(min=1e-8))
            dx_c = dx.clamp(-20.0, 20.0)
            dy_c = dy.clamp(-20.0, 20.0)

            log_dx = torch.sign(dx_c) * torch.log1p(dx_c.abs())
            log_dy = torch.sign(dy_c) * torch.log1p(dy_c.abs())
            dist_sq = dx_c * dx_c + dy_c * dy_c + 1e-4
            dist = torch.sqrt(dist_sq)
            log_r = 0.5 * torch.log(dist_sq)
            cos_t = dx_c / dist
            sin_t = dy_c / dist
            log_dw = torch.log((w.unsqueeze(1) + 1e-4) / (w.unsqueeze(2) + 1e-4)).clamp(-5.0, 5.0)
            log_dh = torch.log((h.unsqueeze(1) + 1e-4) / (h.unsqueeze(2) + 1e-4)).clamp(-5.0, 5.0)

            class_weight = getattr(self, "_arch_class_weight", None)
            class_bias = getattr(self, "_arch_class_bias", None)
            if class_weight is None:
                raise RuntimeError("PGR class-sim source was not attached")
            class_prob = torch.sigmoid(F.linear(q_grp.float(), class_weight.float(), class_bias.float() if class_bias is not None else None)).detach()
            class_norm = F.normalize(class_prob, p=2, dim=-1, eps=1e-6)
            sim = torch.bmm(class_norm, class_norm.transpose(1, 2)).clamp(-1.0, 1.0)

            pair_feats = torch.stack([log_dx, log_dy, log_r, cos_t, sin_t, log_dw, log_dh, sim], dim=-1)
            raw_bias = self.geo_mlp(pair_feats)  # [B_eff, Nq, Nq, H]

            gain = torch.tanh(self.arch_head_gain[min(layer_idx, self.num_layers - 1)].float()) * 2.0
            bias = raw_bias * gain.view(1, 1, 1, self.num_heads)
            # Zero diagonal self-interaction so each query preserves its own content baseline
            eye = torch.eye(nq, device=bias.device, dtype=bias.dtype).view(1, nq, nq, 1)
            bias = bias * (1.0 - eye)
            bias = bias.permute(0, 3, 1, 2).reshape(b_eff * self.num_heads, nq, nq)
            bias = torch.nan_to_num(bias, nan=0.0, posinf=4.0, neginf=-4.0).clamp(-8.0, 8.0)
        return bias


def _pgr_layer_pre_hook(layer_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    ref_pts = kwargs.get("reference_points", None)
    if ref_pts is not None:
        layer_mod.self_attn._arch_pgr_ref_boxes = ref_pts[:, :, 0, :4]


def _pgr_model_pre_hook(mod: nn.Module, args: tuple[Any, ...]) -> None:
    bias = mod.transformer.decoder.arch_pgr_bias
    bias._arch_class_weight = mod.class_embed.weight
    bias._arch_class_bias = mod.class_embed.bias


def _pgr_model_post_hook(mod: nn.Module, args: tuple[Any, ...], output: Any) -> None:
    bias = mod.transformer.decoder.arch_pgr_bias
    bias._arch_class_weight = None
    bias._arch_class_bias = None


def _pgr_layer_post_hook(layer_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
    layer_mod.self_attn._arch_pgr_ref_boxes = None


def _pgr_self_attn_pre_hook(
    attn_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    ctx = getattr(attn_mod, "_arch_pgr_ctx", None)
    ref_boxes = getattr(attn_mod, "_arch_pgr_ref_boxes", None)
    if ctx is None or ref_boxes is None:
        return args, kwargs
    pgr_mod, lid = ctx
    q = args[0] if args else kwargs["query"]
    geo_bias = pgr_mod(q, ref_boxes, lid).to(q.dtype)

    new_kwargs = dict(kwargs)
    old_mask = new_kwargs.get("attn_mask", None)
    if old_mask is None:
        new_kwargs["attn_mask"] = geo_bias
    elif old_mask.dtype == torch.bool:
        float_mask = torch.zeros_like(geo_bias).masked_fill(old_mask, float("-inf"))
        new_kwargs["attn_mask"] = float_mask + geo_bias
    else:
        new_kwargs["attn_mask"] = old_mask + geo_bias
    return args, new_kwargs


def install_pgr_bias(model: nn.Module) -> None:
    """Install M2 (Stock Self-Attn 8D Polar-Log + Semantic Bias) onto transformer.decoder."""
    decoder = model.transformer.decoder
    if hasattr(decoder, "arch_pgr_bias"):
        return
    num_layers = len(decoder.layers)
    num_heads = int(decoder.layers[0].self_attn.num_heads)
    d_model = int(getattr(decoder, "d_model", 256))
    decoder.arch_pgr_bias = StockPGRBiasModule(d_model=d_model, num_heads=num_heads, num_layers=num_layers)
    model.register_forward_pre_hook(_pgr_model_pre_hook)
    model.register_forward_hook(_pgr_model_post_hook)

    for layer in decoder.layers:
        layer.register_forward_pre_hook(_pgr_layer_pre_hook, with_kwargs=True)
        layer.register_forward_hook(_pgr_layer_post_hook, with_kwargs=True)
        layer.self_attn.register_forward_pre_hook(_pgr_self_attn_pre_hook, with_kwargs=True)

    base_cls = type(decoder)

    class _ArchPGRDecoder(base_cls):  # type: ignore[misc,valid-type]
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            try:
                for lid, lyr in enumerate(self.layers):
                    lyr.self_attn._arch_pgr_ctx = (self.arch_pgr_bias, lid)
                return super().forward(*args, **kwargs)
            finally:
                for lyr in self.layers:
                    lyr.self_attn._arch_pgr_ctx = None
                    lyr.self_attn._arch_pgr_ref_boxes = None

    decoder.__class__ = _ArchPGRDecoder


# ============================================================================
# M4: Boundary Evidence Signed Edge Refiner (BESR)
# ============================================================================
class BESRRefiner(nn.Module):
    """Samples multi-point P4 evidence along 4 predicted box boundaries to refine edges."""

    def __init__(self, d_model: int = 256, num_pts_per_edge: int = 4, max_shift: float = 0.25) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_pts_per_edge = int(num_pts_per_edge)
        self.max_shift = float(max_shift)
        self.register_buffer("edge_t", torch.linspace(0.15, 0.85, self.num_pts_per_edge, dtype=torch.float32))

        self.edge_proj = nn.Linear(d_model, 64)
        self.fuse_mlp = nn.Sequential(
            nn.Linear(d_model + 256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 4),
        )
        self.arch_alpha_besr = nn.Parameter(torch.tensor(0.20, dtype=torch.float32))
        init_kaiming_small_out(self, out_layer=self.fuse_mlp[-1], out_std=1e-2)

    def _sample_edge_strips(self, p4: Tensor, xyxy: Tensor) -> Tensor:
        """Sample P4 [B, C, Hf, Wf] along 4 edges of xyxy [B, Q, 4] -> [B, Q, 256]."""
        b, q, _ = xyxy.shape
        x1, y1, x2, y2 = xyxy.unbind(-1)  # each [B, Q]
        t = self.edge_t.float().view(1, 1, self.num_pts_per_edge)  # [1, 1, K]
        xs_span = x1.unsqueeze(-1) + (x2 - x1).unsqueeze(-1) * t
        ys_span = y1.unsqueeze(-1) + (y2 - y1).unsqueeze(-1) * t

        left_pts = torch.stack([x1.unsqueeze(-1).expand_as(ys_span), ys_span], dim=-1)
        top_pts = torch.stack([xs_span, y1.unsqueeze(-1).expand_as(xs_span)], dim=-1)
        right_pts = torch.stack([x2.unsqueeze(-1).expand_as(ys_span), ys_span], dim=-1)
        bot_pts = torch.stack([xs_span, y2.unsqueeze(-1).expand_as(xs_span)], dim=-1)

        # [B, Q, 4*K, 2] mapped from [0, 1] -> grid_sample [-1, 1]
        pts = torch.cat([left_pts, top_pts, right_pts, bot_pts], dim=2)
        grid = (pts * 2.0 - 1.0).clamp(-1.0, 1.0)
        sampled = F.grid_sample(p4.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
        # sampled: [B, C, Q, 4*K] -> reshape [B, Q, 4, K, C] -> mean over K -> [B, Q, 4, C]
        sampled = sampled.permute(0, 2, 3, 1).reshape(b, q, 4, self.num_pts_per_edge, p4.shape[1]).mean(dim=3)
        proj = F.gelu(self.edge_proj(sampled))  # [B, Q, 4, 64]
        return proj.reshape(b, q, 256)

    def forward(self, p4: Tensor, hs_last: Tensor, boxes_cxcywh: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=boxes_cxcywh.device.type, enabled=False):
            b0 = sanitized_box_cxcywh(boxes_cxcywh)
            xyxy = box_cxcywh_to_xyxy(b0)
            edge_feat = self._sample_edge_strips(p4, xyxy)
            fused = torch.cat([hs_last.float(), edge_feat], dim=-1)
            raw_delta = torch.tanh(self.fuse_mlp(fused))
            scale = torch.tanh(self.arch_alpha_besr.float()) * self.max_shift
            dl, dt, dr, db = (raw_delta * scale).unbind(-1)

            w0 = b0[..., 2]
            h0 = b0[..., 3]
            x1, y1, x2, y2 = xyxy.unbind(-1)
            # Signed inward/outward boundary displacement ensuring positive width/height
            x1_new = x1 - dl * w0
            y1_new = y1 - dt * h0
            x2_new = x2 + dr * w0
            y2_new = y2 + db * h0
            refined = box_xyxy_to_cxcywh(torch.stack([x1_new, y1_new, x2_new, y2_new], dim=-1))
        return refined.to(boxes_cxcywh.dtype)


def _besr_backbone_hook(mod: nn.Module, args: tuple[Any, ...], output: Any) -> None:
    mod._arch_besr_p4 = output[0][0].tensors if hasattr(output[0][0], "tensors") else output[0][0]


def _besr_transformer_hook(mod: nn.Module, args: tuple[Any, ...], output: Any) -> None:
    hs = output[0]
    mod._arch_besr_hs = hs[-1] if hs is not None else None


def _besr_model_hook(mod: nn.Module, args: tuple[Any, ...], outputs: dict[str, Any]) -> dict[str, Any]:
    bb0 = mod.backbone[0]
    tf = mod.transformer
    p4 = getattr(bb0, "_arch_besr_p4", None)
    hs_last = getattr(tf, "_arch_besr_hs", None)
    bb0._arch_besr_p4 = None
    tf._arch_besr_hs = None
    if p4 is not None and hs_last is not None and "pred_boxes" in outputs:
        outputs = dict(outputs)
        outputs["pred_boxes"] = mod.arch_besr_refiner(p4, hs_last, outputs["pred_boxes"])
    return outputs


def install_besr_refiner(model: nn.Module) -> None:
    """Install M4 (BESR Boundary Evidence Refiner) cleanly onto LWDETR."""
    if hasattr(model, "arch_besr_refiner"):
        return
    d_model = int(getattr(model.transformer, "d_model", 256))
    model.arch_besr_refiner = BESRRefiner(d_model=d_model)
    model.backbone[0].register_forward_hook(_besr_backbone_hook)
    model.transformer.register_forward_hook(_besr_transformer_hook)
    model.register_forward_hook(_besr_model_hook)


# ============================================================================
# M8: Coupled Layerwise Reference Refinement (Coupled-IterRef)
# ============================================================================
class CoupledIterRefHead(nn.Module):
    """Predicts bounded relative reference-box refinement across decoder stages."""

    def __init__(self, d_model: int = 256, hidden_dim: int = 128) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )
        self.arch_alpha_ref = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        init_kaiming_small_out(self, out_layer=self.mlp[-1], out_std=1e-2)

    def forward(self, normed_hs: Tensor, cur_ref: Tensor, bbox_reparam: bool) -> Tensor:
        with torch.amp.autocast(device_type=cur_ref.device.type, enabled=False):
            delta = torch.tanh(self.mlp(normed_hs.float())) * (torch.tanh(self.arch_alpha_ref.float()) * 0.25)
            ref = cur_ref.float()
            if bbox_reparam:
                cxcy = (ref[..., :2] + delta[..., :2] * ref[..., 2:].clamp(min=1e-4)).clamp(1e-4, 1.0 - 1e-4)
                wh = (ref[..., 2:].clamp(min=1e-4) * torch.exp(delta[..., 2:].clamp(-2.0, 2.0))).clamp(1e-4, 1.0 - 1e-4)
                updated = torch.cat([cxcy, wh], dim=-1)
            else:
                updated = (ref + delta).clamp(-10.0, 10.0)
            updated = torch.nan_to_num(updated, nan=0.5, posinf=1.0 - 1e-4, neginf=1e-4)
        return updated.to(cur_ref.dtype)


def install_coupled_iter_ref(model: nn.Module) -> None:
    """Install M8 (Coupled Layerwise Reference Refinement) on transformer.decoder."""
    decoder = model.transformer.decoder
    if hasattr(decoder, "arch_iter_ref"):
        return
    d_model = int(getattr(decoder, "d_model", 256))
    decoder.arch_iter_ref = CoupledIterRefHead(d_model=d_model, hidden_dim=max(64, d_model // 2))

    try:
        from rfdetr.models.transformer import gen_sineembed_for_position
    except ImportError:
        def gen_sineembed_for_position(pos_tensor: Tensor, dim: int = 128) -> Tensor:
            scale = 2 * math.pi
            dim_t = torch.arange(dim, dtype=torch.float32, device=pos_tensor.device)
            dim_t = 10000 ** (2 * (dim_t // 2) / dim)
            res = []
            for idx in range(pos_tensor.shape[-1]):
                emb = pos_tensor[..., idx].unsqueeze(-1) * scale / dim_t.view(*([1] * (pos_tensor.dim() - 1)), -1)
                emb = torch.stack((emb[..., 0::2].sin(), emb[..., 1::2].cos()), dim=-1).flatten(-2)
                res.append(emb)
            return torch.cat(res, dim=-1)

    base_cls = type(decoder)

    class _ArchCoupledIterRefDecoder(base_cls):  # type: ignore[misc,valid-type]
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
        ) -> Any:
            assert refpoints_unsigmoid is not None
            output = tgt
            intermediate: list[Tensor] = []
            hs_refpoints: list[Tensor] = [refpoints_unsigmoid]
            cur_ref = refpoints_unsigmoid

            def get_reference(refpts: Tensor) -> tuple[Tensor, Tensor, Tensor]:
                obj_center = refpts[..., :4]
                if self._export:
                    sine = gen_sineembed_for_position(obj_center, self.d_model // 2)
                    ref_in = obj_center[:, :, None]
                else:
                    assert valid_ratios is not None
                    ref_in = obj_center[:, :, None] * torch.cat([valid_ratios, valid_ratios], -1)[:, None]
                    sine = gen_sineembed_for_position(ref_in[:, :, 0, :], self.d_model // 2)
                return obj_center, ref_in, self.ref_point_head(sine)

            for lid, layer in enumerate(self.layers):
                ref_for_attn = cur_ref if self.bbox_reparam else cur_ref.sigmoid()
                _, refpoints_input, query_pos = get_reference(ref_for_attn)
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
                if self.return_intermediate:
                    intermediate.append(normed)
                if lid < len(self.layers) - 1:
                    new_ref = self.arch_iter_ref(normed, cur_ref, self.bbox_reparam)
                    hs_refpoints.append(new_ref)
                    cur_ref = new_ref.detach()

            if self.return_intermediate:
                if self._export:
                    return intermediate[-1], hs_refpoints[-1]
                return torch.stack(intermediate), torch.stack(hs_refpoints)
            return output.unsqueeze(0), hs_refpoints[-1].unsqueeze(0)

    decoder.__class__ = _ArchCoupledIterRefDecoder
