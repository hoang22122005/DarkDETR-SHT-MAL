# -*- coding: utf-8 -*-
"""Matched-Control Training Runner for EXDARK-HOLDOUT72820-ARCH-V1 (8 Atomic Modules).

Uses the exact matched `exp00_control` protocol on 72/8/20 (5,301 train / 589 val; zero Test access):
- Init: rf-detr-large-2026.pth (SHA-256 verified) + SHT rows + TRAIN_COUNTS_72820 prior bias
- Input/Feature: resolution=704, positional_encoding_size=44, square_resize_div_64=True, projector_scale=["P4"]
- Train/Opt: epochs=10, warmup_epochs=1, bs=1, grad_accum_steps=8, AdamW, cosine, lr=1e-4, lr_encoder=1e-5, wd=1e-4, fp16, seed=42
- Aug: DEFAULT_AUG (HorizontalFlip p=0.5), multi_scale=False, scale_jitter=False
- Model Selection: Best EMA mAP on Validation (`checkpoint_best_ema.pth`) + strict target reload parity check.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pytorch_lightning import Callback, seed_everything

from .arch_v2 import ARCH_V2_COHORT, ARCH_V2_EXPERIMENTS, install_arch_variant
from .atomic_relaunch import (
    AUTHOR_SHA256,
    CLASSES,
    AuditBundle,
    build_without_backbone_download,
    sha,
    write_json,
)
from .holdout_maxmap_v1_runner import (
    build_model_and_train_configs,
    initialize_holdout_model,
    prepare_holdout_72820_data,
)
from .maxmap_v1_runner import DEFAULT_AUG, validate_custom_aug_config
from .preflight_auditor import audit_model_integrity_and_convergence
from .standard_callbacks import hook_standard_training_callbacks


def build_matched_control_cfg(exp_id: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Construct exact matched `exp00_control` training config for a given atomic ARCH-V1 slot."""
    if exp_id not in ARCH_V2_EXPERIMENTS:
        raise ValueError(f"Unknown exp_id {exp_id!r}")
    spec = dict(ARCH_V2_EXPERIMENTS[exp_id])
    cfg: dict[str, Any] = {
        **spec,
        "exp_id": exp_id,
        "cohort": ARCH_V2_COHORT,
        "seed": 42,
        "resolution": 704,
        "pe_size": 44,
        "positional_encoding_size": 44,
        "square_resize_div_64": True,
        "projector_scale": ["P4"],
        "epochs": 10,
        "warmup_epochs": 1.0,
        "batch_size": 1,
        "grad_accum_steps": 8,
        "lr": 1e-4,
        "lr_encoder": 1e-5,
        "weight_decay": 1e-4,
        "lr_scheduler": "cosine",
        "lr_min_factor": 0.01,
        "amp_dtype": "fp16",
        "multi_scale": False,
        "expanded_scales": False,
        "scale_jitter": False,
        "aug_config": dict(DEFAULT_AUG),
    }
    if extra:
        cfg.update(extra)
    return cfg


def arch_group_predicates() -> dict[str, Any]:
    """Build parameter-group predicates isolating ARCH-V1 tensors alongside base groups."""
    return {
        "head": lambda n: "class_embed" in n and "arch_" not in n,
        "backbone": lambda n: n.startswith(("backbone.", "model.backbone.")) and "projector" not in n and "arch_" not in n,
        "projector": lambda n: "projector" in n and "arch_" not in n,
        "new": lambda n: "arch_" in n,
    }


def compute_arch_r_change(
    restored: torch.nn.Module,
    initial_state: dict[str, torch.Tensor],
    selected_state: dict[str, torch.Tensor],
) -> dict[str, dict[str, Any]]:
    """Measure exact R_change per parameter group on the serialized best EMA checkpoint."""
    groups: dict[str, dict[str, Any]] = {}
    for group_name, pred in arch_group_predicates().items():
        keys = [n for n, _ in restored.named_parameters() if pred(n) and n in initial_state and n in selected_state]
        if not keys:
            continue
        norm0 = math.sqrt(sum(float(initial_state[n].float().norm()) ** 2 for n in keys))
        delta = math.sqrt(
            sum(float((selected_state[n].cpu().float() - initial_state[n].float()).norm()) ** 2 for n in keys)
        )
        groups[group_name] = {
            "initial_norm": norm0,
            "delta_norm": delta,
            "r_change_percent": 100.0 * delta / (norm0 + 1e-8),
            "tensor_count": len(keys),
        }
    return groups


class ArchIntegrityCallback(Callback):
    """Cell-1 mandatory preflight on real training sample & live optimizer/LR scheduler."""

    def __init__(self, cfg: dict[str, Any], output_dir: Path, audit_fn: Any, tc: Any) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.audit_fn = audit_fn
        self.tc = tc
        self.real_optimizer_steps: int = 0
        self.preflight_result: dict[str, Any] = {}
        self.step_handle: Any = None

    def on_train_start(self, trainer: Any, module: Any) -> None:
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        rng = (torch.get_rng_state(), cuda_rng, random.getstate(), np.random.get_state())
        try:
            loader = trainer.datamodule.train_dataloader()
            dataset = loader.dataset
            example = next((dataset[i] for i in range(min(32, len(dataset))) if len(dataset[i][1]["labels"])), None)
            if example is None:
                raise RuntimeError("Preflight requires a real non-empty ExDark training sample.")
            batch = loader.collate_fn([example])
            samples, targets = module.transfer_batch_to_device(batch, module.device, 0)
            if not all(len(t["labels"]) > 0 and int(t["labels"].max()) < 12 for t in targets):
                raise RuntimeError("Preflight encountered invalid ExDark target labels.")

            optimizer = trainer.optimizers[0]
            sched = trainer.lr_scheduler_configs[0].scheduler
            names = {id(p): n for n, p in module.named_parameters()}
            opt_groups = [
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
            if len(opt_ids) != len(set(opt_ids)):
                raise RuntimeError("Duplicate parameter id detected in optimizer.")
            if expected_ids != set(opt_ids):
                raise RuntimeError("Trainable model parameters mismatch optimizer groups.")

            is_loss_only = bool(self.cfg["is_loss_only"])
            arch_param_names = [n for n, p in module.model.named_parameters() if "arch_" in n and p.requires_grad]
            target_lr = float(self.tc.lr)
            comp_decay = float(getattr(self.tc, "lr_component_decay", 0.7))
            encoder_lr = float(self.tc.lr_encoder)
            if not is_loss_only:
                if not arch_param_names:
                    raise RuntimeError(f"Expected trainable arch_ parameters for {self.cfg['mode']}, found 0.")
                id_to_lr = {id(p): float(g.get("initial_lr", g["lr"])) for g in optimizer.param_groups for p in g["params"]}
                name_to_id = {n: id(p) for n, p in module.model.named_parameters()}
                wrong_lr: dict[str, float] = {}
                for n in arch_param_names:
                    lr_val = id_to_lr.get(name_to_id[n], -1.0)
                    expected = target_lr * comp_decay if n.startswith("transformer.decoder.") else target_lr
                    if lr_val <= encoder_lr + 1e-8 or (abs(lr_val - expected) > 1e-7 and abs(lr_val - target_lr) > 1e-7):
                        wrong_lr[n] = lr_val
                if wrong_lr:
                    raise RuntimeError(f"arch_ params assigned unexpected LR (base={target_lr}, decay={comp_decay}): {wrong_lr}")

            write_json(self.output_dir / "optimizer_manifest.json", opt_groups)
            print("OPTIMIZER_GROUPS " + json.dumps(opt_groups), flush=True)

            target_name = str(self.cfg["target_module_name"])
            bundle = AuditBundle(module.model, module.criterion)
            audit = self.audit_fn(
                model=bundle,
                dummy_input_fn=lambda: (samples, targets),
                new_param_keywords=("arch_",) if not is_loss_only else (),
                target_module_name=target_name,
                loss_factory=lambda cloned: (lambda scalar: scalar),
                optimizer=optimizer,
                lr_scheduler=sched,
                is_control=False,
                is_loss_only=is_loss_only,
                allowed_zero_grad_step1=(),
            )
            calls = int(audit.get("call_count", 0))
            if calls <= 0:
                raise RuntimeError(f"Preflight target module {target_name!r} had call_count={calls} (silent bypass).")
            if str(audit.get("status", "")) != "PASSED":
                raise RuntimeError(f"Preflight audit failed for {target_name!r}: {audit}")

            if not is_loss_only:
                grad_norms = audit.get("gradient_norms", {})
                deltas = audit.get("parameter_delta_norms", {})
                prefixed_names = [f"model.{n}" for n in arch_param_names]
                bad_grads = {k: float(grad_norms.get(k, 0.0)) for k in prefixed_names if float(grad_norms.get(k, 0.0)) <= 0.0}
                bad_deltas = {k: float(deltas.get(k, 0.0)) for k in prefixed_names if float(deltas.get(k, 0.0)) <= 0.0}
                if bad_grads:
                    raise RuntimeError(f"Zero/invalid Step-1 gradients on arch_ params: {bad_grads}")
                if bad_deltas:
                    raise RuntimeError(f"Zero Step-1 weight updates on arch_ params: {bad_deltas}")

            audit["mode"] = self.cfg["mode"]
            audit["exp_id"] = self.cfg["exp_id"]
            audit["hypothesis_id"] = self.cfg["hypothesis_id"]
            self.preflight_result = audit
            write_json(self.output_dir / "preflight_audit.json", audit)
            print(
                f"ARCH_PREFLIGHT_PASS mode={self.cfg['mode']} calls={calls} "
                f"new_params={len(arch_param_names)} status={audit.get('status')}",
                flush=True,
            )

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
        if self.step_handle is not None:
            self.step_handle.remove()
        if self.real_optimizer_steps <= 0:
            raise RuntimeError("Training completed with zero optimizer steps.")


def run(
    cfg: dict[str, Any],
    packed_train: str,
    packed_valid: str,
    audit_fn: Any = audit_model_integrity_and_convergence,
) -> dict[str, Any]:
    """Execute one strictly atomic ARCH-V1 training run on 72/8/20 ExDark."""
    import rfdetr.training as training
    import rfdetr.training.module_model as model_module
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule
    from rfdetr.training.callbacks.best_model import BestModelCallback
    from rfdetr.utilities.tensors import nested_tensor_from_tensor_list

    t0 = time.time()
    cfg = build_matched_control_cfg(cfg["exp_id"], cfg)
    exp_id = cfg["exp_id"]
    mode = cfg["mode"]
    seed = int(cfg["seed"])

    work_dir = Path(os.environ.get("EXDARK_WORK_DIR", "/kaggle/working"))
    output_dir = work_dir / cfg["slug"]
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "frozen_plan.json", cfg)

    seed_everything(seed, workers=True)
    validate_custom_aug_config(cfg)
    dataset_dir, author_weights = prepare_holdout_72820_data(cfg, packed_train, packed_valid)

    mc, tc = build_model_and_train_configs(cfg, dataset_dir, output_dir)
    original_builder = model_module.build_model_from_config
    model_module.build_model_from_config = build_without_backbone_download
    try:
        module = RFDETRModelModule(mc, tc)
    finally:
        model_module.build_model_from_config = original_builder

    init_meta = initialize_holdout_model(module.model, author_weights, mc, cfg)
    install_meta = install_arch_variant(module.model, mode=mode, criterion=module.criterion, seed=seed)
    print(f"INSTALLED_ARCH_VARIANT: {json.dumps(install_meta)}", flush=True)

    initial_snapshot = {k: v.detach().cpu().clone() for k, v in module.model.state_dict().items()}
    write_json(output_dir / "initialization_audit.json", init_meta)
    write_json(output_dir / "install_audit.json", install_meta)
    write_json(
        output_dir / "resolved_config.json",
        {"model": mc.model_dump(mode="json"), "train": tc.model_dump(mode="json")},
    )

    datamodule = RFDETRDataModule(mc, tc)
    _, reporter, _ = hook_standard_training_callbacks(
        log_interval=100,
        class_names=CLASSES,
        output_audit_path=str(output_dir / "convergence_audit.json"),
        new_param_keyword=arch_group_predicates(),
    )
    trainer = training.build_trainer(tc, mc, accelerator="gpu", devices=1)
    integrity = ArchIntegrityCallback(cfg, output_dir, audit_fn, tc)
    trainer.callbacks.insert(0, integrity)
    trainer.num_sanity_val_steps = 0
    trainer.fit(module, datamodule)

    expected_epochs = int(cfg["epochs"])
    assert len(reporter.history) == expected_epochs, f"Expected {expected_epochs} val rows, got {len(reporter.history)}"
    ema_scores = [row["ema_map"] / 100.0 for row in reporter.history]
    assert all(math.isfinite(v) for v in ema_scores), "Non-finite EMA validation score"

    best_cb = next(c for c in trainer.callbacks if isinstance(c, BestModelCallback))
    assert math.isfinite(float(best_cb._best_ema)) and float(best_cb._best_ema) > 0.0
    assert abs(float(best_cb._best_ema) - max(ema_scores)) < 1e-6, "EMA track mismatch"

    best_ema_ckpt = output_dir / "checkpoint_best_ema.pth"
    assert best_ema_ckpt.is_file(), f"Missing best EMA checkpoint at {best_ema_ckpt}"
    exported_best = work_dir / f"{exp_id}_best.pth"
    exported_slug_best = work_dir / f"{cfg['slug']}_best.pth"
    shutil.copy2(best_ema_ckpt, exported_best)
    shutil.copy2(best_ema_ckpt, exported_slug_best)

    payload = torch.load(exported_best, map_location="cpu", weights_only=False)
    expected_epoch = max(range(expected_epochs), key=lambda i: ema_scores[i])
    assert payload.get("epoch") == expected_epoch, f"epoch mismatch: {payload.get('epoch')} != {expected_epoch}"

    # Strict restored model load parity check
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    restored = build_without_backbone_download(mc, tc)
    install_arch_variant(restored, mode=mode, criterion=None, seed=seed)
    restored.load_state_dict(state, strict=True)
    for k, t in restored.state_dict().items():
        if t.is_floating_point():
            assert torch.equal(t.cpu(), state[k].cpu()), f"Reload tensor mismatch at {k}"
    restored.eval()
    with torch.no_grad():
        dummy_eval = nested_tensor_from_tensor_list([torch.randn(3, 704, 704)])
        eval_out = restored(dummy_eval)
        assert torch.isfinite(eval_out["pred_logits"]).all() and torch.isfinite(eval_out["pred_boxes"]).all()

    selected_groups = compute_arch_r_change(restored, initial_snapshot, state)
    final_audit = json.loads((output_dir / "convergence_audit.json").read_text(encoding="utf-8"))
    finite_r_change = bool(selected_groups) and all(
        math.isfinite(g["r_change_percent"]) for g in selected_groups.values()
    )
    if not finite_r_change:
        final_audit.setdefault("reasons", []).append("selected_checkpoint_nonfinite_r_change")
    final_audit["accepted"] = bool(final_audit.get("accepted", False) and finite_r_change)
    final_audit["protocol_amendment"] = "2026-11-14-r-change-telemetry-only"
    final_audit["selected_checkpoint"] = {
        "file": exported_best.name,
        "sha256": sha(exported_best),
        "source": "best_EMA_validation_bbox_map",
        "best_epoch": expected_epoch,
        "best_ema_val_map": float(best_cb._best_ema),
        "group_r_change": selected_groups,
        "r_change_finite": finite_r_change,
    }
    write_json(output_dir / "convergence_audit.json", final_audit)
    shutil.copy2(output_dir / "convergence_audit.json", work_dir / f"{exp_id}_convergence_audit.json")
    write_json(output_dir / "validation_history.json", reporter.history)

    acceptance = {
        "cohort": ARCH_V2_COHORT,
        "exp_id": exp_id,
        "hypothesis_id": cfg["hypothesis_id"],
        "experiment_id": cfg["experiment_id"],
        "mode": mode,
        "slug": cfg["slug"],
        "delta": cfg["delta"],
        "seed": seed,
        "checkpoint": exported_best.name,
        "checkpoint_sha256": sha(exported_best),
        "init_meta": init_meta,
        "install_meta": install_meta,
        "preflight": {
            "status": integrity.preflight_result.get("status"),
            "call_count": integrity.preflight_result.get("call_count"),
        },
        "best_ema_mAP": round(max(ema_scores) * 100.0, 4),
        "selected_epoch": expected_epoch + 1,
        "real_optimizer_steps": int(integrity.real_optimizer_steps),
        "r_change_pct": selected_groups,
        "r_change_finite": finite_r_change,
        "convergence_pass": final_audit["accepted"],
        "validation_history": reporter.history,
        "elapsed_sec": round(time.time() - t0, 1),
        "strict_reload_parity": True,
        "run_test": False,
        "author_sha256": AUTHOR_SHA256,
    }
    write_json(work_dir / f"{exp_id}_acceptance.json", acceptance)
    write_json(work_dir / "run_summary.json", acceptance)
    print(
        f"TRAINING_COMPLETE exp={exp_id} best_val_ema_map={acceptance['best_ema_mAP']:.2f}% "
        f"audit_pass={final_audit['accepted']} ckpt={exported_best.name}",
        flush=True,
    )
    return acceptance
