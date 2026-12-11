# -*- coding: utf-8 -*-
"""
Standard Training Callbacks for RF-DETR ExDark Intrinsic Optimization.
Provides:
1. StandardBatchProgressLogger: Per-batch progress reporting with Loss, component losses, LR, speed, ETA.
2. StandardValidationSummaryReporter: Comprehensive per-epoch validation reporting (mAP, mAP50, mAP75,
   AP_S, AP_M, AP_L, mAR, Losses, Active Gates, Per-Class AP for 12 ExDark classes, Key Confusion Pairs).
3. hook_standard_training_callbacks: Helper to monkey-patch RF-DETR trainer builder cleanly.
"""
from __future__ import annotations

import time
import sys
from typing import Any, Mapping, Sequence
import torch

try:
    from pytorch_lightning import Callback
except ImportError:
    class Callback:  # type: ignore[no-redef]
        pass


EXDARK_CLASSES = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
    "Chair", "Cup", "Dog", "Motorbike", "People", "Table"
]


class StandardBatchProgressLogger(Callback):
    """Logs batch progress cleanly to stdout without interactive terminal escape sequences.
    
    Compatible with Kaggle headless execution (Papermill) and standard Jupyter notebook.
    """
    def __init__(self, log_interval: int = 100):
        super().__init__()
        self.log_interval = max(1, log_interval)
        self.epoch_start_time: float | None = None
        self.batch_start_time: float | None = None
        self.batch_times: list[float] = []

    def on_train_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        self.epoch_start_time = time.time()
        self.batch_times = []
        cur_epoch = int(getattr(trainer, "current_epoch", 0)) + 1
        max_epochs = int(getattr(trainer, "max_epochs", 1))
        print(f"\n{'='*80}", flush=True)
        print(f">>> [EPOCH {cur_epoch:02d}/{max_epochs:02d} TRAINING STARTED]", flush=True)
        print(f"{'='*80}", flush=True)

    def on_train_batch_start(self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int) -> None:
        self.batch_start_time = time.time()

    def on_train_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        now = time.time()
        start = self.batch_start_time or now
        elapsed_batch = max(now - start, 0.001)
        self.batch_times.append(elapsed_batch)
        if len(self.batch_times) > 40:
            self.batch_times.pop(0)
        avg_batch_time = sum(self.batch_times) / len(self.batch_times)

        total_batches = getattr(trainer, "num_training_batches", None)
        if total_batches is None or total_batches <= 0:
            total_batches = 1
        current_step = batch_idx + 1

        should_log = (
            current_step == 1
            or current_step % self.log_interval == 0
            or current_step == total_batches
        )

        if not should_log:
            return

        # Extract primary loss
        loss_val = None
        if isinstance(outputs, torch.Tensor):
            loss_val = outputs.item()
        elif isinstance(outputs, dict) and "loss" in outputs:
            v = outputs["loss"]
            loss_val = v.item() if hasattr(v, "item") else float(v)
        elif hasattr(trainer, "callback_metrics") and "train/loss" in trainer.callback_metrics:
            v = trainer.callback_metrics["train/loss"]
            loss_val = v.item() if hasattr(v, "item") else float(v)

        # Extract loss components
        comp_parts = []
        metrics = dict(getattr(trainer, "callback_metrics", {}))
        metrics.update(getattr(trainer, "progress_bar_metrics", {}))
        aliases = {"loss_ce": "loss_cls", "loss_bbox": "loss_box", "loss_giou": "loss_giou"}
        for k in ["loss_ce", "loss_bbox", "loss_giou"]:
            for full_key in (f"train/{k}", k, aliases[k]):
                if full_key in metrics:
                    val = metrics[full_key]
                    v_flt = val.item() if hasattr(val, "item") else float(val)
                    short_name = k.replace("loss_", "")
                    comp_parts.append(f"{short_name}: {v_flt:.3f}")
                    break

        loss_str = f"{loss_val:.4f}" if loss_val is not None else "N/A"
        comp_str = f" ({', '.join(comp_parts)})" if comp_parts else ""

        # Extract current learning rate
        lr_val = None
        optimizers = getattr(trainer, "optimizers", None)
        if optimizers and len(optimizers) > 0:
            opt = optimizers[0]
            if hasattr(opt, "param_groups") and opt.param_groups:
                lr_val = opt.param_groups[0].get("lr", None)
        lr_str = f"{lr_val:.2e}" if lr_val is not None else "N/A"

        # Calculate ETA
        rem_batches = max(0, total_batches - current_step)
        eta_sec = rem_batches * avg_batch_time
        eta_m = int(eta_sec // 60)
        eta_s = int(eta_sec % 60)
        eta_str = f"{eta_m:02d}m {eta_s:02d}s"

        cur_epoch = int(getattr(trainer, "current_epoch", 0)) + 1
        max_epochs = int(getattr(trainer, "max_epochs", 1))
        pct = (current_step / total_batches) * 100.0

        print(
            f"[Epoch {cur_epoch:02d}/{max_epochs:02d} | "
            f"Batch {current_step:04d}/{total_batches:04d} ({pct:5.1f}%)] | "
            f"Loss: {loss_str}{comp_str} | LR: {lr_str} | "
            f"{avg_batch_time:.2f}s/it | ETA: {eta_str}",
            flush=True,
        )


class StandardValidationSummaryReporter(Callback):
    """Reports complete validation metrics at the end of every epoch.
    
    Includes mAP@[0.50:0.95], mAP@50, mAP@75, AP_S, AP_M, AP_L, mAR@100,
    Losses, active Gate values, per-class AP breakdown for 12 ExDark classes,
    and night object confusion pairs (Table vs Chair, Motorbike vs Bicycle).
    """
    def __init__(self, class_names: Sequence[str] | None = None):
        super().__init__()
        self.class_names = list(class_names or EXDARK_CLASSES)
        self.history: list[dict[str, Any]] = []
        self.confusions: dict[str, int] = {}

    def on_validation_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        pairs = (("Table", "Chair"), ("Chair", "Table"),
                 ("Motorbike", "Bicycle"), ("Bicycle", "Motorbike"))
        self.confusions = {f"{left}→{right}": 0 for left, right in pairs
                           if left in self.class_names and right in self.class_names}

    def on_validation_batch_end(self, trainer: Any, pl_module: Any, outputs: Any,
                                batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None:
        if getattr(trainer, "sanity_checking", False):
            return
        if not isinstance(outputs, Mapping) or not all(k in outputs for k in ("results", "targets")):
            raise RuntimeError("validation reporter requires RF-DETR results and targets")
        if len(outputs["results"]) != len(outputs["targets"]):
            raise RuntimeError("validation prediction/target batch size mismatch")
        if not self.confusions:
            return
        from torchvision.ops import box_convert, box_iou
        pair_names = {(self.class_names.index(left), self.class_names.index(right)): name
                      for name in self.confusions for left, right in [name.split("→")]}
        for pred, target in zip(outputs["results"], outputs["targets"]):
            # Diagnostic only: class-agnostic score-ordered one-to-one IoU matching.
            # RF-DETR validation targets contain normalized cxcywh and orig_size H,W.
            boxes = target["boxes"]
            if not len(boxes):
                continue
            h, w = target["orig_size"].tolist()
            gt = box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy")
            gt = gt * gt.new_tensor([w, h, w, h])
            scores = pred["scores"]
            order = torch.argsort(scores, descending=True)
            used = set()
            overlaps = box_iou(pred["boxes"], gt)
            for pi in order.tolist():
                if float(scores[pi]) < 0.05:
                    break
                candidates = [(float(overlaps[pi, gi]), gi) for gi in range(len(gt)) if gi not in used]
                if not candidates:
                    break
                value, gi = max(candidates)
                if value < 0.5:
                    continue
                used.add(gi)
                key = pair_names.get((int(target["labels"][gi]), int(pred["labels"][pi])))
                if key:
                    self.confusions[key] += 1

    def on_validation_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        if not getattr(trainer, "is_global_zero", True):
            return

        cur_epoch = int(getattr(trainer, "current_epoch", 0)) + 1
        max_epochs = int(getattr(trainer, "max_epochs", 1))

        # Find COCOEvalCallback in trainer
        coco_cb = None
        for cb in getattr(trainer, "callbacks", []):
            if "COCOEvalCallback" in cb.__class__.__name__:
                coco_cb = cb
                break

        raw_metrics = getattr(coco_cb, "_last_raw_metrics", {}) or {}
        ema_metrics = getattr(coco_cb, "_last_ema_metrics", {}) or {}
        cb_metrics = getattr(trainer, "callback_metrics", {})

        def extract_val(d: Mapping[str, Any], *candidate_keys: str, default: float = float('nan')) -> float:
            for k in candidate_keys:
                if k in d:
                    v = d[k]
                    return float(v.item() if hasattr(v, "item") else v)
                for pfx in ["", "bbox_"]:
                    fk = f"{pfx}{k}"
                    if fk in d:
                        v = d[fk]
                        return float(v.item() if hasattr(v, "item") else v)
            return default

        # 1. Primary COCO detection metrics
        map_val = extract_val(raw_metrics, "map", default=extract_val(cb_metrics, "val/mAP_50_95", "val/map")) * 100.0
        map50 = extract_val(raw_metrics, "map_50", default=extract_val(cb_metrics, "val/mAP_50", "val/map_50")) * 100.0
        map75 = extract_val(raw_metrics, "map_75", default=extract_val(cb_metrics, "val/mAP_75", "val/map_75")) * 100.0
        map_s = extract_val(raw_metrics, "map_small", "map_s", default=extract_val(cb_metrics, "val/mAP_s")) * 100.0
        map_m = extract_val(raw_metrics, "map_medium", "map_m", default=extract_val(cb_metrics, "val/mAP_m")) * 100.0
        map_l = extract_val(raw_metrics, "map_large", "map_l", default=extract_val(cb_metrics, "val/mAP_l")) * 100.0
        mar = extract_val(raw_metrics, "mar_100", "mar", default=extract_val(cb_metrics, "val/mAR", "val/mar_100")) * 100.0

        # 2. Losses
        train_loss = extract_val(cb_metrics, "train/loss")
        val_loss = extract_val(cb_metrics, "val/loss")
        loss_ce_val = extract_val(cb_metrics, "val/loss_ce", "loss_ce", "train/loss_ce")
        loss_bbox_val = extract_val(cb_metrics, "val/loss_bbox", "loss_bbox", "train/loss_bbox")
        loss_giou_val = extract_val(cb_metrics, "val/loss_giou", "loss_giou", "train/loss_giou")

        # 3. Model Gate values inspection
        gate_entries = []
        named_params = pl_module.named_parameters() if hasattr(pl_module, "named_parameters") else []
        for n, p in named_params:
            n_lower = n.lower()
            if ("gate" in n_lower and n_lower.endswith(".alpha")) or "alpha_" in n_lower:
                try:
                    val = float(p.detach().cpu().item())
                    tanh_val = float(torch.tanh(p.detach().float().cpu()).item())
                    short_name = n.split(".")[-1]
                    gate_entries.append(f"{short_name}: {val:.4f} (tanh={tanh_val:.4f})")
                except Exception:
                    pass
        gate_summary = ", ".join(gate_entries) if gate_entries else "N/A (No active gate)"

        # 4. EMA metrics if available
        has_ema = bool(ema_metrics) or ("val/ema_mAP_50_95" in cb_metrics)
        ema_map = extract_val(ema_metrics, "map", default=extract_val(cb_metrics, "val/ema_mAP_50_95")) * 100.0
        ema_map50 = extract_val(ema_metrics, "map_50", default=extract_val(cb_metrics, "val/ema_mAP_50")) * 100.0
        ema_map75 = extract_val(ema_metrics, "map_75", default=extract_val(cb_metrics, "val/ema_mAP_75")) * 100.0
        ema_mar = extract_val(ema_metrics, "mar_100", "mar", default=extract_val(cb_metrics, "val/ema_mAR")) * 100.0

        # Save to internal record
        record: dict[str, Any] = {
            "epoch": cur_epoch,
            "val_map": map_val,
            "val_map50": map50,
            "val_map75": map75,
            "val_map_s": map_s,
            "val_map_m": map_m,
            "val_map_l": map_l,
            "val_mar": mar,
            "val_loss": val_loss,
            "train_loss": train_loss,
            "loss_ce": loss_ce_val,
            "loss_bbox": loss_bbox_val,
            "loss_giou": loss_giou_val,
        }
        if has_ema:
            record["ema_map"] = ema_map
            record["ema_map50"] = ema_map50
            record["ema_map75"] = ema_map75
            record["ema_mar"] = ema_mar
        self.history.append(record)

        # 5. Print Full Benchmark Report Table
        print("\n" + "=" * 92, flush=True)
        print(f"📊 [EPOCH {cur_epoch:02d}/{max_epochs:02d} FULL VALIDATION BENCHMARK REPORT]", flush=True)
        print("=" * 92, flush=True)
        print(f"  • mAP@[0.50:0.95] : {map_val:6.2f}%    |  mAP@50    : {map50:6.2f}%    |  mAP@75   : {map75:6.2f}%", flush=True)
        print(f"  • AP_Small        : {map_s:6.2f}%    |  AP_Medium : {map_m:6.2f}%    |  AP_Large : {map_l:6.2f}%", flush=True)
        print(f"  • mAR@100         : {mar:6.2f}%    |  Train Loss: {train_loss:8.4f}   |  Val Loss : {val_loss:8.4f}", flush=True)
        print(f"  • Loss Breakdown  : ce = {loss_ce_val:8.4f} | bbox = {loss_bbox_val:8.4f} | giou = {loss_giou_val:8.4f}", flush=True)
        print(f"  • Model Gate(s)   : {gate_summary}", flush=True)
        print(f"  • Confusion (class-agnostic IoU≥0.5, score≥0.05): {self.confusions}", flush=True)

        # Active Branch Telemetry inspection (e.g. M01 RGB-to-P4, V5 H1 GC-QH, V5 H3 DFL-BDR)
        for bname, bm in pl_module.named_modules() if hasattr(pl_module, "named_modules") else []:
            if hasattr(bm, "get_eval_telemetry"):
                bdata = bm.get_eval_telemetry()
                print("-" * 92, flush=True)
                print(f"[BRANCH TELEMETRY] ({bname}):", flush=True)
                if "rho_raw_mean" in bdata:
                    r_raw = bdata.get("rho_raw_mean", 0.0)
                    r_eff = bdata.get("rho_eff_mean", 0.0)
                    a_raw = bdata.get("alpha_raw", 0.0)
                    a_tanh = bdata.get("alpha_tanh", 0.0)
                    print(f"  * Output Ratio P4 : rho_raw = {r_raw:.4f}  |  rho_eff = {r_eff:.4f} (detail = {r_eff*100:.2f}% of P4 norm)", flush=True)
                    print(f"  * Gate Alpha State: alpha = {a_raw:.4f}   |  tanh(alpha) = {a_tanh:.4f}", flush=True)
                else:
                    kv_str = "  |  ".join(f"{k} = {v:.6f}" if isinstance(v, float) else f"{k} = {v}" for k, v in bdata.items())
                    print(f"  * {kv_str}", flush=True)
                break

        if has_ema:
            print("-" * 92, flush=True)
            print(f"  [EMA MODEL METRICS] mAP: {ema_map:6.2f}% | mAP@50: {ema_map50:6.2f}% | mAP@75: {ema_map75:6.2f}% | mAR: {ema_mar:6.2f}%", flush=True)

        # 6. Per-Class AP Breakdown
        per_class_map = raw_metrics.get("map_per_class", None)
        if per_class_map is not None:
            if hasattr(per_class_map, "tolist"):
                per_class_map = per_class_map.tolist()
            if isinstance(per_class_map, (int, float)) and len(self.class_names) == 1:
                per_class_map = [per_class_map]
            if isinstance(per_class_map, (list, tuple)) and len(per_class_map) >= len(self.class_names):
                print("-" * 92, flush=True)
                print("📋 PER-CLASS AP@[0.50:0.95] BREAKDOWN:", flush=True)
                print("-" * 92, flush=True)
                scores: dict[str, float | None] = {}
                for idx, cname in enumerate(self.class_names):
                    raw_ap = per_class_map[idx] if idx < len(per_class_map) else -1
                    ap_c = raw_ap * 100.0 if raw_ap >= 0 else None
                    scores[cname] = ap_c

                for i in range(0, len(self.class_names), 3):
                    chunk = self.class_names[i:i+3]
                    col_str = "   |   ".join(f"{cn:<10}: {scores[cn]:5.2f}%" if scores[cn] is not None
                                               else f"{cn:<10}: N/A" for cn in chunk)
                    print(f"  {col_str}", flush=True)

                pairs = [(left, right) for left, right in (("Table", "Chair"), ("Motorbike", "Bicycle"))
                         if left in scores and right in scores]
                if pairs:
                    print("-" * 92, flush=True)
                    print("🎯 KEY-CLASS AP GAPS (NOT CONFUSION COUNTS):", flush=True)
                for left, right in pairs:
                    a, b = scores[left], scores[right]
                    value = f"{a-b:+.2f} pp" if a is not None and b is not None else "N/A"
                    print(f"  • {left} vs {right} AP gap: {value}", flush=True)

        print("=" * 92 + "\n", flush=True)


class StandardConvergenceAuditor(Callback):
    """Audit disjoint new/backbone groups and emit a fail-closed acceptance record."""
    def __init__(self, output_path: str = "/kaggle/working/convergence_audit.json",
                 new_param_keyword: str | Sequence[str] | Mapping[str, Any] = "memory_gate",
                 epsilon: float = 1e-8):
        super().__init__()
        self.output_path = output_path
        self.new_param_keyword = new_param_keyword
        self.epsilon = epsilon
        self.initial: dict[str, dict[str, torch.Tensor]] = {}
        self.last_grad_norm: float | None = None
        self.last_group_grad_norms: dict[str, float] = {}
        self.epoch_grad_sums: dict[str, float] = {}
        self.epoch_grad_step_count: int = 0
        self.audit_history: list[dict[str, Any]] = []

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        self.initial = {}
        target_dict: Mapping[str, Any]
        if isinstance(self.new_param_keyword, Mapping):
            target_dict = {
                k: v if callable(v) else ([v] if isinstance(v, str) else list(v))
                for k, v in self.new_param_keyword.items()
            }
        elif isinstance(self.new_param_keyword, (list, tuple)):
            target_dict = {"new": list(self.new_param_keyword)}
        else:
            target_dict = {"new": [self.new_param_keyword]}

        for group_name in target_dict:
            self.initial[group_name] = {}
        self.initial["backbone"] = {}

        common_new_prefixes = ("token_memory_gate", "channel_memory_gate", "memory_gate", "laplacian", "adapter", "gate", "v8_", "v3_", "v4_", "v5_")

        for name, p in pl_module.named_parameters():
            if not p.requires_grad:
                continue
            matched_custom = False
            for group_name, matcher in target_dict.items():
                if callable(matcher):
                    is_match = bool(matcher(name))
                elif isinstance(matcher, (list, tuple)):
                    is_match = any(kw in name for kw in matcher)
                else:
                    is_match = str(matcher) in name
                if is_match:
                    self.initial[group_name][name] = p.detach().cpu().clone()
                    matched_custom = True

            # If not matched to custom groups, check common new prefixes if "new" group is requested
            if not matched_custom and "new" in self.initial and any(k in name for k in common_new_prefixes):
                self.initial["new"][name] = p.detach().cpu().clone()

            if "backbone" in name.lower() and not any(k in name for k in common_new_prefixes) and not matched_custom:
                self.initial["backbone"][name] = p.detach().cpu().clone()

        if not self.initial.get("backbone"):
            # Check if backbone was matched in a custom group with another name
            if not any("backbone" in g.lower() for g in self.initial if self.initial[g]):
                raise RuntimeError("convergence audit requires trainable backbone parameter group")
        self.initial = {k: v for k, v in self.initial.items() if v}

    def on_train_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        self.epoch_grad_step_count = 0
        self.epoch_grad_sums = {
            "m01_weights": 0.0,
            "m01_gate": 0.0,
            "projector": 0.0,
            "head": 0.0,
            "backbone": 0.0,
            "total": 0.0,
        }

    def on_before_optimizer_step(self, trainer: Any, pl_module: Any, optimizer: Any) -> None:
        import math
        grads = [p.grad.detach() for p in pl_module.parameters() if p.grad is not None]
        if not grads:
            return
        if any(not torch.isfinite(g).all().item() for g in grads):
            self.last_grad_norm = None
            return

        group_predicates = {
            "m01_weights": lambda n: "v4_rgb_p4" in n and "alpha" not in n.lower(),
            "m01_gate": lambda n: "alpha" in n.lower() and "v4_" in n,
            "projector": lambda n: "projector" in n and "v4_" not in n,
            "head": lambda n: "class_embed" in n or "bbox_embed" in n,
            "backbone": lambda n: "backbone.0.encoder" in n,
        }

        group_sq = {k: 0.0 for k in group_predicates}
        group_sq["total"] = 0.0

        for n, p in pl_module.named_parameters():
            if p.grad is None:
                continue
            gnorm_sq = float(p.grad.detach().float().norm().item()) ** 2
            group_sq["total"] += gnorm_sq
            for gname, pred in group_predicates.items():
                if pred(n):
                    group_sq[gname] += gnorm_sq

        self.last_group_grad_norms = {k: math.sqrt(v) for k, v in group_sq.items()}
        self.last_grad_norm = self.last_group_grad_norms["total"]

        if not hasattr(self, "epoch_grad_sums") or not self.epoch_grad_sums:
            self.epoch_grad_sums = {k: 0.0 for k in group_sq}
            self.epoch_grad_step_count = 0

        for k, v in self.last_group_grad_norms.items():
            self.epoch_grad_sums[k] = self.epoch_grad_sums.get(k, 0.0) + v
        self.epoch_grad_step_count += 1

    def on_validation_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        if hasattr(pl_module, "modules"):
            for m in pl_module.modules():
                if hasattr(m, "reset_eval_telemetry"):
                    m.reset_eval_telemetry()

    def on_validation_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        import math
        import os
        import json
        from pathlib import Path
        if getattr(trainer, "sanity_checking", False):
            return
        current = dict(pl_module.named_parameters())
        groups = {}
        for group, initial in self.initial.items():
            missing = set(initial) - set(current)
            if missing:
                raise RuntimeError(f"convergence audit: parameter names changed: {sorted(missing)[:3]}")
            w0_sq = sum(float(t.float().norm().item()) ** 2 for t in initial.values())
            diff_sq = sum(float((current[n].detach().cpu().float() - t.float()).norm().item()) ** 2
                          for n, t in initial.items())
            norm0, displacement = math.sqrt(w0_sq), math.sqrt(diff_sq)
            ratio = 100 * displacement / (norm0 + self.epsilon)
            groups[group] = {"initial_norm": norm0, "delta_norm": displacement,
                             "r_change_percent": ratio, "tensor_count": len(initial)}
        metrics = getattr(trainer, "callback_metrics", {})
        val = next((metrics[k] for k in ("val/loss", "val_loss", "validation/loss") if k in metrics), None)
        val = float(val.item() if hasattr(val, "item") else val) if val is not None else None
        if val is not None and not math.isfinite(val):
            val = None
        previous = self.audit_history[-1]["val_loss"] if self.audit_history else None
        slope = val - previous if val is not None and previous is not None else None

        # Collect mean gradient norms
        steps = max(1, getattr(self, "epoch_grad_step_count", 0))
        mean_grad_norms = {k: self.epoch_grad_sums.get(k, 0.0) / steps for k in getattr(self, "epoch_grad_sums", {})}

        # Collect branch telemetry
        branch_telemetry = {}
        if hasattr(pl_module, "named_modules"):
            for n, m in pl_module.named_modules():
                if hasattr(m, "get_eval_telemetry"):
                    branch_telemetry[n] = m.get_eval_telemetry()

        cur_ep = int(getattr(trainer, "current_epoch", 0)) + 1
        row = {
            "epoch": cur_ep,
            "groups": groups,
            "global_grad_norm": self.last_grad_norm,
            "mean_grad_norms": mean_grad_norms,
            "last_grad_norms": getattr(self, "last_group_grad_norms", {}),
            "branch_telemetry": branch_telemetry,
            "val_loss": val,
            "val_loss_delta": slope,
        }
        self.audit_history.append(row)

        # Print unified telemetry block
        group_summary = " ".join(f"{g}={groups[g]['r_change_percent']:.4f}%" for g in sorted(groups))
        print(f"[CONVERGENCE] epoch={row['epoch']} {group_summary} grad={self.last_grad_norm:.6f} val_loss={val} delta={slope}", flush=True)

        # Print per-group gradient norm summary
        grad_summary = " | ".join(f"{k}: {v:.4e}" for k, v in mean_grad_norms.items() if v > 0 or k in ("m01_weights", "m01_gate", "projector", "head", "backbone"))
        if grad_summary:
            print(f">>> [GRADIENT NORMS MEAN] {grad_summary}", flush=True)

        # Save structured telemetry_history.json
        try:
            telem_path = Path(self.output_path).parent / "telemetry_history.json"
            telem_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = telem_path.with_name(telem_path.name + ".tmp")
            tmp.write_text(json.dumps(self.audit_history, indent=2), encoding="utf-8")
            os.replace(tmp, telem_path)
        except Exception as e:
            print(f"[TELEMETRY WARNING] Could not write telemetry_history.json: {e}", flush=True)

    def on_train_end(self, trainer: Any, pl_module: Any) -> None:
        import json
        import math
        import os
        from pathlib import Path
        reasons = []
        if not self.audit_history:
            reasons.append("missing_validation_history")
        else:
            last = self.audit_history[-1]
            for name, group in last["groups"].items():
                # R_change is diagnostic telemetry. Preflight checks real gradient/update;
                # no universal percentage range is a valid convergence gate.
                if not math.isfinite(group["r_change_percent"]):
                    reasons.append(f"{name}_nonfinite_r_change")
            if last["global_grad_norm"] is None or not math.isfinite(last["global_grad_norm"]):
                reasons.append("missing_or_nonfinite_gradient_norm")
            if len(self.audit_history) < 2 or last["val_loss_delta"] is None:
                reasons.append("missing_validation_loss_slope")
        out = {"accepted": not reasons, "reasons": reasons, "epsilon": self.epsilon,
               "new_param_keyword": self.new_param_keyword, "history": self.audit_history}
        def sanitize_nan(obj):
            if isinstance(obj, float):
                return obj if math.isfinite(obj) else None
            if isinstance(obj, dict):
                return {k: sanitize_nan(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [sanitize_nan(v) for v in obj]
            if callable(obj):
                return getattr(obj, "__name__", str(obj))
            return obj

        sanitized_out = sanitize_nan(out)
        path = Path(self.output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(sanitized_out, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
        print(f"[CONVERGENCE] accepted={out['accepted']} reasons={reasons} output={path}", flush=True)


def hook_standard_training_callbacks(
    log_interval: int = 100,
    class_names: Sequence[str] | None = None,
    output_audit_path: str = "/kaggle/working/convergence_audit.json",
    new_param_keyword: str | Sequence[str] | Mapping[str, str | Sequence[str]] = "memory_gate",
) -> tuple[StandardBatchProgressLogger, StandardValidationSummaryReporter, StandardConvergenceAuditor]:
    """Hook standard batch logger, validation summary reporter, and convergence auditor into RF-DETR trainer builder.
    
    Ensures COCOEvalCallback metric extraction without ipywidgets/clear_output suppression.
    """
    import rfdetr.training.trainer as rft_trainer
    import rfdetr.training as rft_training
    from rfdetr.training.callbacks.coco_eval import COCOEvalCallback

    # 1. Hook COCOEvalCallback to capture raw metrics
    orig_compute_map = COCOEvalCallback._compute_map_metric

    def hooked_compute_map(self: Any, trainer: Any, metric: Any) -> Any:
        res = orig_compute_map(self, trainer, metric)
        if metric is getattr(self, "map_metric_ema", None):
            self._last_ema_metrics = res
        else:
            self._last_raw_metrics = res
        return res

    COCOEvalCallback._compute_map_metric = hooked_compute_map

    # 2. Hook COCOEvalCallback to capture EMA metrics
    orig_compute_ema = COCOEvalCallback._compute_and_log_ema_metrics

    def hooked_compute_ema(
        self: Any,
        trainer: Any,
        pl_module: Any,
        split: str,
        pfx: str,
        mar_key: str,
    ) -> Any:
        should_compute, ema_metrics = orig_compute_ema(self, trainer, pl_module, split, pfx, mar_key)
        self._last_ema_metrics = ema_metrics
        return should_compute, ema_metrics

    COCOEvalCallback._compute_and_log_ema_metrics = hooked_compute_ema

    # 3. Instantiate persistent callbacks
    batch_logger = StandardBatchProgressLogger(log_interval=log_interval)
    val_reporter = StandardValidationSummaryReporter(class_names=class_names)
    convergence_auditor = StandardConvergenceAuditor(output_path=output_audit_path, new_param_keyword=new_param_keyword)

    # 4. Wrap build_trainer
    orig_build_trainer = rft_trainer.build_trainer

    def custom_build_trainer(*args: Any, **kwargs: Any) -> Any:
        trainer = orig_build_trainer(*args, **kwargs)
        # Prevent COCOEvalCallback from suppressing outputs in notebook
        for cb in trainer.callbacks:
            if isinstance(cb, COCOEvalCallback):
                cb._in_notebook = False
        trainer.callbacks.insert(0, batch_logger)
        trainer.callbacks.append(val_reporter)
        trainer.callbacks.append(convergence_auditor)
        return trainer

    rft_trainer.build_trainer = custom_build_trainer
    rft_training.build_trainer = custom_build_trainer

    return batch_logger, val_reporter, convergence_auditor
