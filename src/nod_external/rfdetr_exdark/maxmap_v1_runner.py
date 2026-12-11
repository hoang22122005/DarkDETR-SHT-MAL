# -*- coding: utf-8 -*-
"""Clean, strictly atomic ExDark Max-mAP V1 training runner for RF-DETR Large.

Enforces AGENTS.md scientific integrity constraints:
- 1 atomic mechanism = 1 HYP = 1 EXP (no bundled multi-mechanism changes).
- Clean ExDark split (3,000 train / 1,795 clean valid with 5 exact duplicates removed).
- Zero Held-out Test access or selection during training.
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
from pytorch_lightning import Callback, seed_everything

from .atomic_relaunch import (
    AUTHOR_SHA256,
    CLASSES,
    SHT_ROWS,
    AuditBundle,
    build_without_backbone_download,
    sha,
    write_json,
)
from .clean_soup_retrain import TRAIN_COUNTS, prepare_clean_data
from .preflight_auditor import audit_model_integrity_and_convergence
from .standard_callbacks import hook_standard_training_callbacks
from .v4_modules import V4IterRefBlock, V4IterRefDecoder

COHORT = "EXDARK-MAXMAP-V1"

AUG_LOWLIGHT: dict[str, dict[str, Any]] = {
    "HorizontalFlip": {"p": 0.5},
    "RandomBrightnessContrast": {"brightness_limit": 0.25, "contrast_limit": 0.25, "p": 0.6},
    "HueSaturationValue": {"hue_shift_limit": 10, "sat_shift_limit": 20, "val_shift_limit": 20, "p": 0.4},
    "CLAHE": {"clip_limit": 3.0, "tile_grid_size": (8, 8), "p": 0.35},
    "GaussianBlur": {"blur_limit": (3, 5), "p": 0.25},
}

DEFAULT_AUG: dict[str, dict[str, Any]] = {"HorizontalFlip": {"p": 0.5}}

EXDARK_MAXMAP_EXPERIMENTS: dict[str, dict[str, Any]] = {
    "exp00_control": {
        "hypothesis_id": "HYP-MAX-00",
        "experiment_id": "EXP-MAXMAP-V1-00-CONTROL",
        "title": "Matched Clean SHT Control Baseline",
        "slug": "rf-detr-exdark-maxmap-exp00-control-s42",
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
        "experiment_id": "EXP-MAXMAP-V1-01-LRENC",
        "title": "Unlock Backbone Encoder LR (5e-5 vs 1e-5)",
        "slug": "rf-detr-exdark-maxmap-exp01-lrenc5e5-s42",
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
        "experiment_id": "EXP-MAXMAP-V1-02-EP20",
        "title": "Extended Cosine Schedule (20 Epochs, 2 Warmup)",
        "slug": "rf-detr-exdark-maxmap-exp02-epochs20-s42",
        "mode": "epochs_20",
        "delta": "epochs=20, warmup_epochs=2.0 to finish E8-E10 unconverged plateau",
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
        "experiment_id": "EXP-MAXMAP-V1-03-RES896",
        "title": "High-Resolution Spatial Grid (896x896, PE=56)",
        "slug": "rf-detr-exdark-maxmap-exp03-res896-s42",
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
        "experiment_id": "EXP-MAXMAP-V1-04-AR",
        "title": "Aspect-Preserving Native Resize (square_resize_div_64=False)",
        "slug": "rf-detr-exdark-maxmap-exp04-aspect-s42",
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
        "experiment_id": "EXP-MAXMAP-V1-05-MSJIT",
        "title": "Multi-Scale Training + Scale Crop Jitter",
        "slug": "rf-detr-exdark-maxmap-exp05-multiscale-s42",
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
        "experiment_id": "EXP-MAXMAP-V1-06-LOWLIGHTAUG",
        "title": "Photometric Low-Light & Robustness Augmentations",
        "slug": "rf-detr-exdark-maxmap-exp06-lowlightaug-s42",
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
        "experiment_id": "EXP-MAXMAP-V1-07-P3P4",
        "title": "Dual-Scale Feature Pyramid [P3, P4] (Stride 8 + 16)",
        "slug": "rf-detr-exdark-maxmap-exp07-p3p4-s42",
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
    "exp08_iter_ref_decoder": {
        "hypothesis_id": "HYP-MAX-08",
        "experiment_id": "EXP-MAXMAP-V1-08-ITERREF",
        "title": "Clean Iterative Reference Point Refinement Decoder",
        "slug": "rf-detr-exdark-maxmap-exp08-iterref-s42",
        "mode": "iter_ref",
        "delta": "V4IterRefDecoder damped ref-box updates on clean Author COCO + SHT",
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
        "projector_scale": ["P4"],
        "aug_config": DEFAULT_AUG,
    },
}


def build_model_and_train_configs(cfg: dict[str, Any], dataset_dir: Path, output_dir: Path):
    """Build matched RFDETRLargeConfig and TrainConfig objects for training or evaluation."""
    from rfdetr.config import RFDETRLargeConfig, TrainConfig

    mc = RFDETRLargeConfig(
        num_classes=12,
        pretrain_weights=None,
        resolution=int(cfg["resolution"]),
        positional_encoding_size=int(cfg["pe_size"]),
        projector_scale=list(cfg["projector_scale"]),
        gradient_checkpointing=True,
        compile=False,
        cuda_graphs=False,
    )
    tc = TrainConfig(
        dataset_dir=str(dataset_dir),
        dataset_file="roboflow",
        output_dir=str(output_dir),
        epochs=int(cfg["epochs"]),
        batch_size=1,
        grad_accum_steps=8,
        num_workers=2,
        pack_targets=False,
        lr=float(cfg["lr"]),
        lr_encoder=float(cfg["lr_encoder"]),
        lr_component_decay=0.7,
        lr_vit_layer_decay=0.8,
        weight_decay=1e-4,
        optimizer="adamw",
        lr_scheduler="cosine",
        lr_scheduler_kwargs={"min_factor": 0.01},
        warmup_epochs=float(cfg["warmup_epochs"]),
        amp_dtype="fp16",
        seed=int(cfg.get("seed", 42)),
        square_resize_div_64=bool(cfg["square_resize_div_64"]),
        multi_scale=cfg["multi_scale"],
        expanded_scales=bool(cfg["expanded_scales"]),
        scale_jitter=bool(cfg["scale_jitter"]),
        use_ema=True,
        eval_base_model=True,
        compute_val_loss=True,
        log_per_class_metrics=True,
        best_model_metric="map",
        early_stopping=False,
        progress_bar=None,
        train_log_on_step=True,
        class_names=CLASSES,
        run_test=False,
        save_dataset_grids=False,
        augmentation_backend="albumentations",
        aug_config=dict(cfg["aug_config"]),
    )
    return mc, tc


def install_iter_ref_on_model(model: torch.nn.Module, hidden_dim: int = 256) -> list[str]:
    """Attach V4IterRefDecoder cleanly to model.transformer.decoder."""
    rng_cpu = torch.random.get_rng_state()
    try:
        decoder = model.transformer.decoder
        decoder.__class__ = V4IterRefDecoder
        decoder.v4_iter_ref = V4IterRefBlock(d_model=hidden_dim)
    finally:
        torch.random.set_rng_state(rng_cpu)
    return [n for n, p in model.named_parameters() if "v4_iter_ref" in n and p.requires_grad]


def remap_p4_to_p3_p4_state(
    source: dict[str, torch.Tensor],
    current: dict[str, torch.Tensor],
    n_heads: int = 16,
    n_points: int = 2,
) -> tuple[dict[str, torch.Tensor], list[str], list[str]]:
    """Map single-scale P4 state tensors into a dual-scale ['P3', 'P4'] model without losing P4 priors."""
    adapted: dict[str, torch.Tensor] = {}
    remapped_names: list[str] = []
    for key, value in source.items():
        if key.startswith("backbone.0.projector.stages.0."):
            target_key = "backbone.0.projector.stages.1." + key[len("backbone.0.projector.stages.0."):]
            assert target_key in current and current[target_key].shape == value.shape, (key, target_key)
            adapted[target_key] = value.clone()
            remapped_names.append(target_key)
        elif ".cross_attn.attention_weights." in key:
            tensor = current[key].clone()
            t_view = tensor.view(n_heads, 2, n_points, *tensor.shape[1:])
            v_view = value.view(n_heads, 1, n_points, *value.shape[1:])
            t_view[:, 1, ...].copy_(v_view[:, 0, ...])
            # Gentle active P3 softmax prior (~12% weight) so gradients flow at step 1 without disrupting P4.
            t_view[:, 0, ...].copy_(v_view[:, 0, ...] * 0.25 if key.endswith(".weight") else v_view[:, 0, ...] - 2.0)
            adapted[key] = tensor.view(current[key].shape)
            remapped_names.append(key)
        elif ".cross_attn.sampling_offsets." in key:
            tensor = current[key].clone()
            t_view = tensor.view(n_heads, 2, n_points, 2, *tensor.shape[1:])
            v_view = value.view(n_heads, 1, n_points, 2, *value.shape[1:])
            t_view[:, 1, ...].copy_(v_view[:, 0, ...])
            t_view[:, 0, ...].copy_(v_view[:, 0, ...])
            adapted[key] = tensor.view(current[key].shape)
            remapped_names.append(key)
        else:
            assert key in current and current[key].shape == value.shape, (key, value.shape)
            adapted[key] = value.clone()
    fresh_only = sorted(set(current) - set(adapted))
    allowed_prefixes = ("backbone.0.projector.stages.0.", "backbone.0.projector.stages_sampling.0.")
    assert fresh_only and all(k.startswith(allowed_prefixes) or k.endswith("_kp_active_mask") for k in fresh_only), fresh_only
    return adapted, sorted(remapped_names), [k for k in fresh_only if not k.endswith("_kp_active_mask")]


def initialize_maxmap_model(model: torch.nn.Module, author_path: Path, mc: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    """Initialize model identically from verified Author COCO + SHT + alpha=0.10 priors + atomic variant wiring."""
    payload = torch.load(author_path, map_location="cpu", weights_only=False)
    source = dict(payload["model"])
    current = model.state_dict()
    adapted: dict[str, torch.Tensor] = {}
    resized: list[str] = []

    # 1. Adapt classification heads (91 -> 13 semantic ExDark rows + train prior bias).
    total_count = sum(TRAIN_COUNTS)
    idx = torch.tensor(SHT_ROWS, dtype=torch.long)
    for name, value in source.items():
        if "class_embed" in name and name.endswith((".weight", ".bias")):
            tensor = value.index_select(0, idx).clone()
            if name.endswith(".bias"):
                with torch.no_grad():
                    for c, count in enumerate(TRAIN_COUNTS):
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


def validate_custom_aug_config(cfg: dict[str, Any]) -> None:
    """Fail closed if any Albumentations transform fails initialization (prevents silent skipping)."""
    aug_cfg = cfg["aug_config"]
    if set(aug_cfg.keys()) == {"HorizontalFlip"}:
        return
    from rfdetr.datasets.transforms import AlbumentationsWrapper

    built = AlbumentationsWrapper.from_config(aug_cfg, strict=True)
    assert len(built) == len(aug_cfg), f"Expected {len(aug_cfg)} Albumentations transforms, built {len(built)}"
    print(f"STRICT_ALBUMENTATIONS_VERIFIED count={len(built)} keys={list(aug_cfg.keys())}", flush=True)


def group_predicates(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build parameter-group predicates for convergence & selected checkpoint auditing."""
    mode = cfg["mode"]
    groups: dict[str, Any] = {
        "head": lambda n: "class_embed" in n,
        "backbone": lambda n: n.startswith("backbone.") and "projector" not in n,
        "projector": lambda n: "projector" in n and "projector.stages.0." not in n and "projector.stages_sampling.0." not in n
        if mode == "p3_p4_pyramid"
        else ("projector" in n),
    }
    if mode == "p3_p4_pyramid":
        groups["new"] = lambda n: "projector.stages.0." in n or "projector.stages_sampling.0." in n
    elif mode == "iter_ref":
        groups["new"] = lambda n: "v4_iter_ref" in n
    return groups


def audit_selected_weights(
    restored: torch.nn.Module,
    initial_state: dict[str, torch.Tensor],
    selected_state: dict[str, torch.Tensor],
    cfg: dict[str, Any],
) -> dict[str, dict[str, float]]:
    """Measure exact R_change per group on serialized selected EMA checkpoint vs initial state."""
    selected_groups: dict[str, dict[str, float]] = {}
    for group_name, pred in group_predicates(cfg).items():
        keys = [n for n, p in restored.named_parameters() if pred(n)]
        if not keys:
            continue
        norm0 = math.sqrt(sum(float(initial_state[n].float().norm()) ** 2 for n in keys))
        delta = math.sqrt(sum(float((selected_state[n].cpu().float() - initial_state[n].float()).norm()) ** 2 for n in keys))
        selected_groups[group_name] = {
            "initial_norm": norm0,
            "delta_norm": delta,
            "r_change_percent": 100.0 * delta / (norm0 + 1e-8),
            "tensor_count": len(keys),
        }
    return selected_groups


class MaxMapIntegrityCallback(Callback):
    """Cell-1 mandatory preflight (insertion, forward call-path, step-1 grad & update) + optimizer tracker."""

    def __init__(self, cfg: dict[str, Any], output: Path, audit_fn: Any) -> None:
        self.cfg = cfg
        self.output = Path(output)
        self.audit_fn = audit_fn
        self.real_optimizer_steps = 0

    def on_train_start(self, trainer: Any, module: Any) -> None:
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        rng = (torch.get_rng_state(), cuda_rng, random.getstate(), np.random.get_state())
        try:
            loader = trainer.datamodule.train_dataloader()
            dataset = loader.dataset
            example = next((dataset[i] for i in range(min(32, len(dataset))) if len(dataset[i][1]["labels"])), None)
            assert example is not None, "preflight requires a real non-empty ExDark training sample"
            batch = loader.collate_fn([example])
            samples, targets = module.transfer_batch_to_device(batch, module.device, 0)
            assert all(len(t["labels"]) and int(t["labels"].max()) < 12 for t in targets)

            optimizer = trainer.optimizers[0]
            sched = trainer.lr_scheduler_configs[0].scheduler
            names = {id(p): n for n, p in module.named_parameters()}
            groups = [
                {
                    "lr": float(g["lr"]),
                    "initial_lr": float(g.get("initial_lr", g["lr"])),
                    "weight_decay": float(g["weight_decay"]),
                    "tensor_count": len(g["params"]),
                    "sample_names": [names[id(p)] for p in g["params"][:4]],
                }
                for g in optimizer.param_groups
            ]
            expected_ids = {id(p) for p in module.model.parameters() if p.requires_grad}
            opt_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
            assert len(opt_ids) == len(set(opt_ids)), "duplicate parameter id in optimizer"
            assert expected_ids == set(opt_ids), "trainable model parameters mismatch optimizer groups"
            write_json(self.output / "optimizer_manifest.json", groups)
            print("OPTIMIZER_GROUPS " + json.dumps(groups), flush=True)

            mode = self.cfg["mode"]
            if mode == "p3_p4_pyramid":
                target_mod = "model.backbone.0.projector.stages.0"
                new_kw = ["model.backbone.0.projector.stages.0", "model.backbone.0.projector.stages_sampling.0"]
                is_ctrl = False
            elif mode == "iter_ref":
                target_mod = "model.transformer.decoder.v4_iter_ref"
                new_kw = ["model.transformer.decoder.v4_iter_ref"]
                is_ctrl = False
            else:
                target_mod = "model.class_embed"
                new_kw = ["model.class_embed.weight", "model.backbone.0.projector.stages.0.0.cv1.conv.weight"]
                is_ctrl = True

            bundle = AuditBundle(module.model, module.criterion)
            audit = self.audit_fn(
                model=bundle,
                dummy_input_fn=lambda: (samples, targets),
                new_param_keywords=new_kw,
                target_module_name=target_mod,
                loss_factory=lambda cloned: (lambda scalar: scalar),
                optimizer=optimizer,
                lr_scheduler=sched,
                is_control=is_ctrl,
                is_loss_only=False,
            )
            assert audit["call_count"] > 0
            assert all(math.isfinite(v) and v > 0 for v in audit["parameter_delta_norms"].values())
            audit["mode"] = mode
            audit["exp_id"] = self.cfg["exp_id"]
            audit["hypothesis_id"] = self.cfg["hypothesis_id"]
            write_json(self.output / "preflight_audit.json", audit)
            print("PREFLIGHT_PASSED " + json.dumps(audit), flush=True)

            def after_step(*_: Any) -> None:
                self.real_optimizer_steps += 1

            self.step_handle = optimizer.register_step_post_hook(after_step)
        finally:
            torch.set_rng_state(rng[0])
            if rng[1] is not None and torch.cuda.is_initialized():
                torch.cuda.set_rng_state_all(rng[1])
            random.setstate(rng[2])
            np.random.set_state(rng[3])

    def on_train_end(self, trainer: Any, module: Any) -> None:
        assert self.real_optimizer_steps > 0, "no successful optimizer steps"
        self.step_handle.remove()


def run(cfg: dict[str, Any], audit_fn: Any = audit_model_integrity_and_convergence) -> dict[str, Any]:
    """Execute one strictly atomic ExDark Max-mAP V1 training run without touching Held-out Test."""
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule
    import rfdetr.training as training
    import rfdetr.training.module_model as model_module

    workspace = Path("/kaggle/working")
    output = workspace / cfg["slug"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "frozen_plan.json", cfg)

    seed_everything(int(cfg.get("seed", 42)), workers=True)
    validate_custom_aug_config(cfg)
    dataset_dir, author_weights = prepare_clean_data(dict(cfg, mode="m1"))

    mc, tc = build_model_and_train_configs(cfg, dataset_dir, output)
    original_builder = model_module.build_model_from_config
    model_module.build_model_from_config = build_without_backbone_download
    try:
        module = RFDETRModelModule(mc, tc)
    finally:
        model_module.build_model_from_config = original_builder

    init_info = initialize_maxmap_model(module.model, author_weights, mc, cfg)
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
    final_audit["selected_checkpoint"] = {
        "file": dest_ckpt.name,
        "sha256": sha(dest_ckpt),
        "source": "best_EMA_validation_bbox_map",
        "epoch": payload.get("epoch"),
        "strict_reload_tensor_parity": True,
        "groups": selected_groups,
        "r_change_finite": finite_r_change,
        "accepted": bool(final_audit["accepted"] and finite_r_change),
    }
    final_audit["accepted"] = bool(final_audit["accepted"] and finite_r_change)

    write_json(output / "convergence_audit.json", final_audit)
    shutil.copy2(output / "convergence_audit.json", workspace / "convergence_audit.json")
    write_json(output / "validation_history.json", reporter.history)

    acceptance = {
        "cohort": cfg["cohort"],
        "exp_id": cfg["exp_id"],
        "hypothesis_id": cfg["hypothesis_id"],
        "experiment_id": cfg["experiment_id"],
        "mode": cfg["mode"],
        "slug": cfg["slug"],
        "seed": int(cfg["seed"]),
        "checkpoint": dest_ckpt.name,
        "checkpoint_sha256": sha(dest_ckpt),
        "raw_audit_accepted": bool(final_audit.get("accepted", False)),
        "r_change_finite": finite_r_change,
        "reasons": final_audit["reasons"],
        "selected_epoch": expected_epoch + 1,
        "best_ema_val_map": round(max(ema_scores) * 100.0, 4),
        "actual_optimizer_steps": integrity.real_optimizer_steps,
        "selected_groups": selected_groups,
        "validation_history": reporter.history,
        "config": {k: cfg[k] for k in ("mode", "epochs", "warmup_epochs", "lr", "lr_encoder", "resolution", "pe_size", "square_resize_div_64", "multi_scale", "expanded_scales", "scale_jitter", "projector_scale", "soup_compatible")},
        "test_evaluated": False,
        "author_sha256": AUTHOR_SHA256,
    }
    write_json(workspace / f"{cfg['exp_id']}_acceptance.json", acceptance)
    write_json(workspace / "run_summary.json", acceptance)
    print(f"TRAINING_FINISHED exp={cfg['exp_id']} best_val_ema_map={acceptance['best_ema_val_map']:.2f}% audit_pass={final_audit['accepted']} ckpt={dest_ckpt.name}", flush=True)
    return acceptance
