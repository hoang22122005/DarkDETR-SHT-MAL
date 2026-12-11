# -*- coding: utf-8 -*-
"""Clean, strictly atomic ExDark Max-mAP V1 training runner for 72/8/20 Holdout Split.

Enforces AGENTS.md scientific integrity constraints:
- 1 atomic mechanism = 1 HYP = 1 EXP (Anti-Bundling Directive).
- 72/8/20 Random Holdout (5,301 train / 589 validation / 1,473 test).
- Zero Held-out Test access or selection during training (Decoupled Evaluation).
- Mandatory Cell-1 deep-copy preflight audit via audit_model_integrity_and_convergence.
- Mandatory 100-batch heartbeat logging, 12-class validation breakdown, and ConvergenceAuditor.
"""
from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pytorch_lightning import seed_everything

from .atomic_relaunch import (
    AUTHOR_SHA256,
    CLASSES,
    SHT_ROWS,
    AuditBundle,
    build_without_backbone_download,
    sha,
    write_json,
)
from .holdout_80_20 import dataset_root, materialize
from .preflight_auditor import audit_model_integrity_and_convergence
from .standard_callbacks import hook_standard_training_callbacks
from .maxmap_v1_runner import (
    AUG_LOWLIGHT,
    DEFAULT_AUG,
    MaxMapIntegrityCallback,
    audit_selected_weights,
    build_model_and_train_configs,
    group_predicates,
    install_iter_ref_on_model,
    remap_p4_to_p3_p4_state,
    validate_custom_aug_config,
)

COHORT_72820 = "EXDARK-HOLDOUT72820-MAXMAP-V1"

# Exact box counts across the 12 ExDark classes for the 5,301 images in 72% train split.
TRAIN_COUNTS_72820 = [795, 1032, 1196, 515, 2070, 646, 1685, 1206, 746, 790, 5433, 1079]

HOLDOUT_MAXMAP_EXPERIMENTS: dict[str, dict[str, Any]] = {
    "exp00_control": {
        "hypothesis_id": "HYP-MAX-00",
        "experiment_id": "EXP-H72820-MAX-00-CTRL",
        "title": "Matched Clean SHT Control Baseline (72/8/20)",
        "slug": "rf-detr-exdark-h72820-v1-exp00-ctrl",
        "mode": "control",
        "delta": "Baseline SHT (704sq, 10e, lr=1e-4, lr_enc=1e-5, P4, HFlip)",
        "soup_compatible": True,
        "epochs": 10,
        "warmup_epochs": 1.0,
        "lr": 1e-4,
        "lr_encoder": 1e-5,
        "resolution": 704,
        "pe_size": 44,
        "square_resize_div_64": True,
        "multi_scale": False,
        "expanded_scales": False,
        "scale_jitter": False,
        "projector_scale": ["P4"],
        "aug_config": DEFAULT_AUG,
    },
    "exp01_lr_encoder_unlock": {
        "hypothesis_id": "HYP-MAX-01",
        "experiment_id": "EXP-H72820-MAX-01-LRENC",
        "title": "Unlock Backbone Encoder LR (5e-5 vs 1e-5)",
        "slug": "rf-detr-exdark-h72820-v1-exp01-lrenc",
        "mode": "lr_encoder_unlock",
        "delta": "lr_encoder=5e-5 (5x) to break <2% DINOv2 R_change freeze",
        "soup_compatible": True,
        "epochs": 10,
        "warmup_epochs": 1.0,
        "lr": 1e-4,
        "lr_encoder": 5e-5,
        "resolution": 704,
        "pe_size": 44,
        "square_resize_div_64": True,
        "multi_scale": False,
        "expanded_scales": False,
        "scale_jitter": False,
        "projector_scale": ["P4"],
        "aug_config": DEFAULT_AUG,
    },
    "exp02_epochs_20": {
        "hypothesis_id": "HYP-MAX-02",
        "experiment_id": "EXP-H72820-MAX-02-EP20",
        "title": "Extended Cosine Schedule (20 Epochs, 2 Warmup)",
        "slug": "rf-detr-exdark-h72820-v1-exp02-ep20",
        "mode": "epochs_20",
        "delta": "epochs=20, warmup_epochs=2.0 to finish cosine schedule plateau",
        "soup_compatible": True,
        "epochs": 20,
        "warmup_epochs": 2.0,
        "lr": 1e-4,
        "lr_encoder": 1e-5,
        "resolution": 704,
        "pe_size": 44,
        "square_resize_div_64": True,
        "multi_scale": False,
        "expanded_scales": False,
        "scale_jitter": False,
        "projector_scale": ["P4"],
        "aug_config": DEFAULT_AUG,
    },
    "exp03_hires_896": {
        "hypothesis_id": "HYP-MAX-03",
        "experiment_id": "EXP-H72820-MAX-03-RES896",
        "title": "High-Resolution Spatial Grid (896x896, PE=56)",
        "slug": "rf-detr-exdark-h72820-v1-exp03-res896",
        "mode": "hires_896",
        "delta": "resolution=896, positional_encoding_size=56 via bicubic ckpt interpolation",
        "soup_compatible": False,
        "epochs": 10,
        "warmup_epochs": 1.0,
        "lr": 1e-4,
        "lr_encoder": 1e-5,
        "resolution": 896,
        "pe_size": 56,
        "square_resize_div_64": True,
        "multi_scale": False,
        "expanded_scales": False,
        "scale_jitter": False,
        "projector_scale": ["P4"],
        "aug_config": DEFAULT_AUG,
    },
    "exp04_aspect_preserve": {
        "hypothesis_id": "HYP-MAX-04",
        "experiment_id": "EXP-H72820-MAX-04-ASPECT",
        "title": "Aspect-Preserving Native Resize (square_resize_div_64=False)",
        "slug": "rf-detr-exdark-h72820-v1-exp04-aspect",
        "mode": "aspect_preserve",
        "delta": "square_resize_div_64=False (short=704, max=1333, block32 collate)",
        "soup_compatible": True,
        "epochs": 10,
        "warmup_epochs": 1.0,
        "lr": 1e-4,
        "lr_encoder": 1e-5,
        "resolution": 704,
        "pe_size": 44,
        "square_resize_div_64": False,
        "multi_scale": False,
        "expanded_scales": False,
        "scale_jitter": False,
        "projector_scale": ["P4"],
        "aug_config": DEFAULT_AUG,
    },
    "exp05_multiscale_jitter": {
        "hypothesis_id": "HYP-MAX-05",
        "experiment_id": "EXP-H72820-MAX-05-MSJIT",
        "title": "Multi-Scale Training + Scale Crop Jitter",
        "slug": "rf-detr-exdark-h72820-v1-exp05-msjit",
        "mode": "multiscale_jitter",
        "delta": "multi_scale=per-batch [608..832] + scale_jitter=True",
        "soup_compatible": True,
        "epochs": 10,
        "warmup_epochs": 1.0,
        "lr": 1e-4,
        "lr_encoder": 1e-5,
        "resolution": 704,
        "pe_size": 44,
        "square_resize_div_64": True,
        "multi_scale": "per-batch",
        "expanded_scales": False,
        "scale_jitter": True,
        "projector_scale": ["P4"],
        "aug_config": DEFAULT_AUG,
    },
    "exp06_lowlight_aug": {
        "hypothesis_id": "HYP-MAX-06",
        "experiment_id": "EXP-H72820-MAX-06-LOWLIGHT",
        "title": "Photometric Low-Light & Robustness Augmentations",
        "slug": "rf-detr-exdark-h72820-v1-exp06-lowlight",
        "mode": "lowlight_aug",
        "delta": "Strict-verified RBC+HSV+CLAHE+Blur photometric augmentation",
        "soup_compatible": True,
        "epochs": 10,
        "warmup_epochs": 1.0,
        "lr": 1e-4,
        "lr_encoder": 1e-5,
        "resolution": 704,
        "pe_size": 44,
        "square_resize_div_64": True,
        "multi_scale": False,
        "expanded_scales": False,
        "scale_jitter": False,
        "projector_scale": ["P4"],
        "aug_config": AUG_LOWLIGHT,
    },
    "exp07_p3_p4_pyramid": {
        "hypothesis_id": "HYP-MAX-07",
        "experiment_id": "EXP-H72820-MAX-07-P3P4",
        "title": "Dual-Scale Feature Pyramid [P3, P4] (Stride 8 + 16)",
        "slug": "rf-detr-exdark-h72820-v1-exp07-p3p4",
        "mode": "p3_p4_pyramid",
        "delta": "projector_scale=['P3', 'P4'] with lossless P4 remap & active P3 branch",
        "soup_compatible": False,
        "epochs": 10,
        "warmup_epochs": 1.0,
        "lr": 1e-4,
        "lr_encoder": 1e-5,
        "resolution": 704,
        "pe_size": 44,
        "square_resize_div_64": True,
        "multi_scale": False,
        "expanded_scales": False,
        "scale_jitter": False,
        "projector_scale": ["P3", "P4"],
        "aug_config": DEFAULT_AUG,
    },
}


def prepare_holdout_72820_data(cfg: dict[str, Any], packed_train: str, packed_valid: str) -> tuple[Path, Path]:
    """Materialize 72% train (5,301 imgs) and 8% valid (589 imgs) from packed payload with zero Test leakage."""
    source = dataset_root()
    destination = Path("/kaggle/working/holdout_72820_data")
    weights_candidates = list(Path("/kaggle/input").rglob("rf-detr-large-2026.pth"))
    if len(weights_candidates) != 1:
        raise RuntimeError(f"Expected unique rf-detr-large-2026.pth in /kaggle/input, found {weights_candidates}")
    weights = weights_candidates[0]
    assert sha(weights) == AUTHOR_SHA256, f"Author weights SHA mismatch: {sha(weights)}"

    for split, content in (("train", packed_train), ("valid", packed_valid)):
        materialize(split, content, cfg["annotation_sha256"][split], source, destination)

    assert not (destination / "test").exists(), "CRITICAL: test partition must not exist in training data folder"
    print(f"HOLDOUT_72820_MATERIALIZED train={cfg['counts']['train']} valid={cfg['counts']['valid']}", flush=True)
    return destination, weights


def initialize_holdout_model(model: torch.nn.Module, author_path: Path, mc: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    """Initialize model from verified Author COCO + SHT + 72/8/20 prior bias + atomic variant wiring."""
    payload = torch.load(author_path, map_location="cpu", weights_only=False)
    source = dict(payload["model"])
    current = model.state_dict()
    adapted: dict[str, torch.Tensor] = {}
    resized: list[str] = []

    # 1. Adapt classification heads (91 -> 13 semantic ExDark rows + 72/8/20 train prior bias).
    total_count = sum(TRAIN_COUNTS_72820)
    idx = torch.tensor(SHT_ROWS, dtype=torch.long)
    for name, value in source.items():
        if "class_embed" in name and name.endswith((".weight", ".bias")):
            tensor = value.index_select(0, idx).clone()
            if name.endswith(".bias"):
                with torch.no_grad():
                    for c, count in enumerate(TRAIN_COUNTS_72820):
                        tensor[c] -= 0.10 * math.log((count / total_count) * 12.0)
            adapted[name] = tensor
            resized.append(name)
        else:
            adapted[name] = value.clone()

    # 2. Interpolate DINOv2 position_embeddings if resolution != 704 (pe_size != 44).
    if int(mc.positional_encoding_size) != 44:
        from rfdetr.models.weights import interpolate_position_embeddings

        interpolate_position_embeddings(adapted, int(mc.positional_encoding_size))

    # 3. Install variant-specific architecture adapters cleanly.
    if list(mc.projector_scale) == ["P3", "P4"]:
        adapted, remapped, fresh_new = remap_p4_to_p3_p4_state(adapted, current)
        model.load_state_dict(adapted, strict=False)
        for k, v in adapted.items():
            assert torch.equal(model.state_dict()[k].cpu(), v.cpu()), f"P3+P4 tensor load mismatch {k}"
        return {
            "author_sha256": AUTHOR_SHA256,
            "mode": cfg["mode"],
            "head_rows": SHT_ROWS,
            "prior_alpha": 0.10,
            "pe_size": int(mc.positional_encoding_size),
            "resized_tensors": sorted(resized),
            "p4_remapped_tensors": len(remapped),
            "fresh_p3_tensors": fresh_new,
            "strict_base_parity": True,
        }

    # Preserve deterministic empty schema buffers if upstream checkpoint omits them.
    missing = set(current) - set(adapted)
    assert all(k.endswith("_kp_active_mask") or (cfg["mode"] == "iter_ref" and "v4_iter_ref" in k) for k in missing), missing
    for k in missing:
        adapted[k] = current[k].clone()

    strict_flag = cfg["mode"] != "iter_ref"
    model.load_state_dict(adapted, strict=strict_flag)
    for k, v in adapted.items():
        if k in model.state_dict():
            assert torch.equal(model.state_dict()[k].cpu(), v.cpu()), f"initial tensor mismatch {k}"

    iter_ref_params: list[str] = []
    if cfg["mode"] == "iter_ref":
        iter_ref_params = install_iter_ref_on_model(model, hidden_dim=int(mc.hidden_dim))
        assert iter_ref_params, "V4IterRefDecoder installation yielded zero trainable parameters"

    return {
        "author_sha256": AUTHOR_SHA256,
        "mode": cfg["mode"],
        "head_rows": SHT_ROWS,
        "prior_alpha": 0.10,
        "pe_size": int(mc.positional_encoding_size),
        "resized_tensors": sorted(resized),
        "iter_ref_params": iter_ref_params,
        "strict_base_parity": True,
    }


def run(
    cfg: dict[str, Any],
    packed_train: str,
    packed_valid: str,
    audit_fn: Any = audit_model_integrity_and_convergence,
) -> dict[str, Any]:
    """Execute one strictly atomic ExDark Max-mAP training run on 72/8/20 split."""
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule
    import rfdetr.training as training
    import rfdetr.training.module_model as model_module

    workspace = Path("/kaggle/working")
    output = workspace / cfg["slug"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "frozen_plan.json", cfg)

    seed_everything(int(cfg.get("seed", 42)), workers=True)
    validate_custom_aug_config(cfg)
    dataset_dir, author_weights = prepare_holdout_72820_data(cfg, packed_train, packed_valid)

    mc, tc = build_model_and_train_configs(cfg, dataset_dir, output)
    original_builder = model_module.build_model_from_config
    model_module.build_model_from_config = build_without_backbone_download
    try:
        module = RFDETRModelModule(mc, tc)
    finally:
        model_module.build_model_from_config = original_builder

    init_info = initialize_holdout_model(module.model, author_weights, mc, cfg)
    initial_snapshot = {k: v.detach().cpu().clone() for k, v in module.model.state_dict().items()}
    write_json(output / "initialization_audit.json", init_info)
    write_json(output / "resolved_config.json", {"model": mc.model_dump(mode="json"), "train": tc.model_dump(mode="json")})

    data = RFDETRDataModule(mc, tc)
    _, reporter, _ = hook_standard_training_callbacks(
        log_interval=100,
        output_audit_path=str(output / "convergence_audit.json"),
        new_param_keyword=group_predicates(cfg),
    )
    trainer = training.build_trainer(tc, mc, accelerator="gpu", devices=1)
    integrity = MaxMapIntegrityCallback(cfg, output, audit_fn)
    trainer.callbacks.insert(0, integrity)
    trainer.num_sanity_val_steps = 0
    trainer.fit(module, data)

    expected_epochs = int(cfg["epochs"])
    assert len(reporter.history) == expected_epochs, f"Expected {expected_epochs} val rows, got {len(reporter.history)}"
    ema_scores = [row["ema_map"] / 100.0 for row in reporter.history]
    assert all(math.isfinite(v) for v in ema_scores), "non-finite EMA validation score"

    from rfdetr.training.callbacks.best_model import BestModelCallback

    best_cb = next(c for c in trainer.callbacks if isinstance(c, BestModelCallback))
    assert math.isfinite(float(best_cb._best_ema)) and float(best_cb._best_ema) > 0
    assert abs(float(best_cb._best_ema) - max(ema_scores)) < 1e-6, "EMA track mismatch"

    selected = output / "checkpoint_best_ema.pth"
    assert selected.is_file(), "missing checkpoint_best_ema.pth"
    dest_ckpt = workspace / f"{cfg['slug']}_best.pth"
    shutil.copy2(selected, dest_ckpt)
    payload = torch.load(dest_ckpt, map_location="cpu", weights_only=False)
    expected_epoch = max(range(expected_epochs), key=lambda i: ema_scores[i])
    assert payload.get("epoch") == expected_epoch, f"epoch mismatch: {payload.get('epoch')} != {expected_epoch}"

    # Verify strict reload parity on fresh target architecture.
    restored = build_without_backbone_download(mc, tc)
    if cfg["mode"] == "iter_ref":
        install_iter_ref_on_model(restored, hidden_dim=int(mc.hidden_dim))
    restored.load_state_dict(payload["model"], strict=True)
    for k, v in restored.state_dict().items():
        assert torch.equal(v.cpu(), payload["model"][k].cpu()), f"reload mismatch {k}"

    selected_groups = audit_selected_weights(restored, initial_snapshot, payload["model"], cfg)
    final_audit = json.loads((output / "convergence_audit.json").read_text(encoding="utf-8"))
    finite_r_change = bool(selected_groups) and all(
        math.isfinite(g["r_change_percent"]) for g in selected_groups.values()
    )
    if not finite_r_change:
        final_audit["reasons"].append("selected_checkpoint_nonfinite_r_change")
    final_audit["accepted"] = bool(final_audit.get("accepted", False) and finite_r_change)
    final_audit["selected_checkpoint"] = {
        "file": dest_ckpt.name,
        "sha256": sha(dest_ckpt),
        "source": "best_EMA_validation_bbox_map",
        "best_epoch": expected_epoch,
        "best_ema_val_map": float(best_cb._best_ema),
        "group_r_change": selected_groups,
        "r_change_finite": finite_r_change,
    }
    write_json(output / "convergence_audit.json", final_audit)

    summary = {
        "cohort": COHORT_72820,
        "exp_id": cfg["exp_id"],
        "hypothesis_id": cfg["hypothesis_id"],
        "experiment_id": cfg["experiment_id"],
        "slug": cfg["slug"],
        "mode": cfg["mode"],
        "delta": cfg["delta"],
        "best_epoch": expected_epoch,
        "best_ema_val_map": float(best_cb._best_ema),
        "val_history": reporter.history,
        "selected_checkpoint": final_audit["selected_checkpoint"],
        "convergence_pass": final_audit["accepted"],
    }
    write_json(workspace / f"{cfg['exp_id']}_acceptance.json", summary)
    print(f"TRAINING_COMPLETE {json.dumps(summary, default=str)}", flush=True)
    return summary
