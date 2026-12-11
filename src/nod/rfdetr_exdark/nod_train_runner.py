"""Decoupled NOD RGB/JPEG training runner (5,777 train / 721 val, 3 classes) initialized from frozen ExDark 72/8/20 checkpoints."""
from __future__ import annotations

import json
import math
import random
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pytorch_lightning import Callback, seed_everything

from .atomic_losses import install_atomic_criterion, loss_contract_tests
from .atomic_relaunch import (
    AuditBundle,
    build_without_backbone_download,
    sha,
    write_json,
)
from .preflight_auditor import audit_model_integrity_and_convergence
from .standard_callbacks import hook_standard_training_callbacks

NOD_CLASSES = ["person", "bicycle", "car"]
NOD_TRAIN_COUNTS = [25541, 7696, 4219]
# ExDark 0-based class indices for (People, Bicycle, Car) plus background row 12.
EXDARK_TO_NOD_ROWS = [10, 0, 4, 12]

CHECKPOINT_SPECS = {
    "m0": {
        "file": "m0.pth",
        "sha256": "6d79c094c3accd5a56fc881175b910126f400e6e2e809818e05df5bd619d82c2",
    },
    "sht": {
        "file": "sht.pth",
        "sha256": "1c63f8cb80e4eefd2a39cf0b31558d9f29349d626de9af801fb66e3163486cab",
    },
    "mal_sht": {
        "file": "mal.pth",
        "sha256": "bd97db66ef6561164b034fbac78972ed1b8b03f4ddbe9182a84f79a65450e304",
    },
    "dfm_sht": {
        "file": "dfm.pth",
        "sha256": "a9ed7fd5445f4c39cac9a4b3a34b42c45de6b284f730cd8be242123d4745c3e4",
    },
}


def _find_checkpoint(mode: str) -> Path:
    spec = CHECKPOINT_SPECS[mode]
    matches = [p for p in Path("/kaggle/input").rglob(spec["file"]) if p.is_file()]
    if not matches:
        raise RuntimeError(f"Missing ExDark source checkpoint {spec['file']} in /kaggle/input")
    for p in matches:
        if sha(p) == spec["sha256"]:
            return p
    raise RuntimeError(f"SHA mismatch for {spec['file']}: expected {spec['sha256']}")


def _build_image_index() -> dict[str, Path]:
    index: dict[str, Path] = {}
    for root in Path("/kaggle/input").iterdir():
        if not root.is_dir() or "nod-rgb-external-test-private" in root.name:
            continue
        for p in root.rglob("*.JPG"):
            if p.is_file():
                index[p.name] = p
    return index


def _extract_from_zips(needed: set[str], dest_dir: Path) -> dict[str, Path]:
    extracted: dict[str, Path] = {}
    for zname in ("Nikon750.zip", "Sony_RX100m7.zip"):
        for zp in Path("/kaggle/input").rglob(zname):
            with zipfile.ZipFile(zp) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    base = Path(info.filename).name
                    if base in needed and base not in extracted:
                        target = dest_dir / base
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info) as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        extracted[base] = target
    return extracted


def prepare_nod_dataset() -> Path:
    """Materialize NOD train (5,777) and valid (721) only; keep test isolated."""
    train_jsons = list(Path("/kaggle/input").rglob("NOD_Sony_Nikon_train.json"))
    val_jsons = list(Path("/kaggle/input").rglob("NOD_Sony_Nikon_val.json"))
    if not train_jsons or not val_jsons:
        raise RuntimeError("Missing NOD_Sony_Nikon_train.json or NOD_Sony_Nikon_val.json in /kaggle/input")

    work = Path("/kaggle/working/nod_coco_combined")
    work.mkdir(parents=True, exist_ok=True)
    raw_cache = work / "_zip_cache"
    raw_cache.mkdir(parents=True, exist_ok=True)

    docs = {
        "train": json.loads(train_jsons[0].read_text(encoding="utf-8-sig")),
        "valid": json.loads(val_jsons[0].read_text(encoding="utf-8-sig")),
    }
    if len(docs["train"]["images"]) != 5777 or len(docs["valid"]["images"]) != 721:
        raise RuntimeError("Unexpected NOD train/val image counts")

    needed = {im["file_name"] for split in ("train", "valid") for im in docs[split]["images"]}
    image_index = _build_image_index()
    missing = needed - set(image_index)
    if missing:
        image_index.update(_extract_from_zips(missing, raw_cache))
    still_missing = needed - set(image_index)
    if still_missing:
        raise RuntimeError(f"Missing {len(still_missing)} NOD train/val images: {sorted(still_missing)[:5]}")

    for split in ("train", "valid"):
        sdir = work / split
        sdir.mkdir(parents=True, exist_ok=True)
        doc = docs[split]
        for im in doc["images"]:
            dst = sdir / im["file_name"]
            if not dst.exists():
                dst.symlink_to(image_index[im["file_name"]])
        (sdir / "_annotations.coco.json").write_text(
            json.dumps(doc, separators=(",", ":"), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # Empty test marker: Test 721 images are never loaded or evaluated during training.
    tdir = work / "test"
    tdir.mkdir(parents=True, exist_ok=True)
    empty_test = {
        "info": {"description": "Isolated placeholder; real Test evaluated separately"},
        "images": [],
        "annotations": [],
        "categories": docs["train"]["categories"],
    }
    (tdir / "_annotations.coco.json").write_text(json.dumps(empty_test) + "\n", encoding="utf-8")
    print("NOD_TRAIN_DATASET_READY train=5777 valid=721 test=ISOLATED", flush=True)
    return work


def initialize_from_exdark(model: torch.nn.Module, ckpt_path: Path, mode: str) -> dict[str, Any]:
    """Load frozen ExDark 12-class weights and slice class_embed rows to 3 NOD classes."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_state = payload["model"]
    cur_state = model.state_dict()
    mapped: dict[str, torch.Tensor] = {}
    row_idx = torch.tensor(EXDARK_TO_NOD_ROWS, dtype=torch.long)

    sliced_keys = []
    for key, cur_val in cur_state.items():
        if key not in src_state:
            raise RuntimeError(f"Missing key in ExDark checkpoint: {key}")
        src_val = src_state[key]
        if src_val.shape == cur_val.shape:
            mapped[key] = src_val.clone()
        elif "class_embed" in key and src_val.shape[0] == 13 and cur_val.shape[0] == 4:
            mapped[key] = src_val[row_idx].clone()
            sliced_keys.append(key)
        else:
            raise RuntimeError(f"Incompatible shape for {key}: src={src_val.shape} cur={cur_val.shape}")

    model.load_state_dict(mapped, strict=True)
    if mode == "sht":
        total = sum(NOD_TRAIN_COUNTS)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "class_embed" in name and name.endswith(".bias"):
                    for i, count in enumerate(NOD_TRAIN_COUNTS):
                        param[i] -= 0.10 * math.log((count / total) * len(NOD_CLASSES))

    for key, val in model.state_dict().items():
        if key not in sliced_keys and not torch.equal(val.cpu(), mapped[key].cpu()):
            raise RuntimeError(f"Strict initialization parity failed on {key}")

    return {
        "source_checkpoint": ckpt_path.name,
        "source_sha256": sha(ckpt_path),
        "mode": mode,
        "exdark_to_nod_rows": EXDARK_TO_NOD_ROWS,
        "sliced_head_keys": sliced_keys,
        "sht_prior_calibration": mode == "sht",
    }


def _criterion_mode(mode: str) -> str:
    if mode in ("m0", "sht"):
        return "m0"
    if mode == "mal_sht":
        return "mal"
    if mode == "dfm_sht":
        return "dfm"
    raise ValueError(f"Unknown NOD mode: {mode}")


class NODIntegrityCallback(Callback):
    def __init__(self, cfg: dict[str, Any], output: Path):
        self.cfg, self.output = cfg, output
        self.real_optimizer_steps = 0
        self.effect_proof: list[float] = []
        self.step_handle = None

    def on_train_start(self, trainer, module):
        rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all(), random.getstate(), np.random.get_state())
        try:
            loader = trainer.datamodule.train_dataloader()
            dataset = loader.dataset
            example = None
            for idx in range(min(32, len(dataset))):
                cand = dataset[idx]
                if len(cand[1]["labels"]):
                    example = cand
                    break
            assert example is not None, "preflight requires a real nonempty NOD training example"
            batch = loader.collate_fn([example])
            samples, targets = module.transfer_batch_to_device(batch, module.device, 0)
            assert all(len(t["labels"]) and t["labels"].max() < len(NOD_CLASSES) for t in targets)

            optimizer = trainer.optimizers[0]
            sched = trainer.lr_scheduler_configs[0].scheduler
            assert module.model.class_embed.weight.requires_grad
            expected_ids = {id(p) for p in module.model.parameters() if p.requires_grad}
            if self.cfg.get("criterion_parameters", False):
                expected_ids |= {id(p) for p in module.criterion.parameters() if p.requires_grad}
            assert expected_ids == {id(p) for g in optimizer.param_groups for p in g["params"]}

            bundle = AuditBundle(module.model, module.criterion)
            crit_mode = _criterion_mode(self.cfg["mode"])

            def loss_factory(cloned):
                if crit_mode not in ("m0", "m1"):
                    cloned.criterion.audit_effect = True
                    cloned.criterion.effect_proof = self.effect_proof
                return lambda scalar: scalar

            target = "model.class_embed" if crit_mode in ("m0", "m1") else "criterion.intervention"
            audit = audit_model_integrity_and_convergence(
                model=bundle,
                dummy_input_fn=lambda: (samples, targets),
                new_param_keywords=["model.class_embed.weight"],
                target_module_name=target,
                loss_factory=loss_factory,
                optimizer=optimizer,
                lr_scheduler=sched,
                max_probe_updates=1,
                is_control=crit_mode in ("m0", "m1"),
                is_loss_only=crit_mode not in ("m0", "m1"),
            )
            if crit_mode not in ("m0", "m1"):
                assert self.effect_proof and all(v > 0 for v in self.effect_proof)
            audit["intervention_gradient_effect_norms"] = self.effect_proof
            write_json(self.output / "preflight_audit.json", audit)
            print("PREFLIGHT_PASSED " + json.dumps(audit), flush=True)

            def after_step(*_):
                self.real_optimizer_steps += 1

            self.step_handle = optimizer.register_step_post_hook(after_step)
        finally:
            torch.set_rng_state(rng[0])
            torch.cuda.set_rng_state_all(rng[1])
            random.setstate(rng[2])
            np.random.set_state(rng[3])

    def on_train_epoch_end(self, trainer, module):
        record = {"epoch": trainer.current_epoch + 1, "actual_optimizer_steps": self.real_optimizer_steps}
        if hasattr(module.criterion, "intervention"):
            assert module.criterion.intervention.calls > 0
            record["intervention_calls"] = module.criterion.intervention.calls
        write_json(self.output / "execution_audit.json", record)
        print("ACTUAL_UPDATES " + json.dumps(record), flush=True)

    def on_train_end(self, trainer, module):
        assert self.real_optimizer_steps > 0, "no successful optimizer steps"
        if self.step_handle is not None:
            self.step_handle.remove()


def run(cfg: dict[str, Any]) -> None:
    from rfdetr.config import RFDETRLargeConfig, TrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule
    import rfdetr.training as training
    import rfdetr.training.module_model as model_module

    mode = cfg["mode"]
    crit_mode = _criterion_mode(mode)
    output = Path("/kaggle/working") / cfg["slug"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "frozen_plan.json", cfg)
    print("LOSS_CONTRACT_TESTS " + json.dumps(loss_contract_tests()), flush=True)

    seed_everything(cfg.get("seed", 42), workers=True)
    data_dir = prepare_nod_dataset()
    ckpt_path = _find_checkpoint(mode)

    mc = RFDETRLargeConfig(
        num_classes=len(NOD_CLASSES),
        pretrain_weights=None,
        resolution=704,
        gradient_checkpointing=True,
        compile=False,
        cuda_graphs=False,
    )
    tc = TrainConfig(
        dataset_dir=str(data_dir),
        dataset_file="roboflow",
        output_dir=str(output),
        epochs=cfg.get("epochs", 10),
        batch_size=1,
        grad_accum_steps=8,
        num_workers=2,
        pack_targets=False,
        lr=cfg.get("lr", 5e-5),
        lr_encoder=cfg.get("lr_encoder", 1e-5),
        lr_component_decay=0.7,
        lr_vit_layer_decay=0.8,
        weight_decay=1e-4,
        optimizer="adamw",
        lr_scheduler="cosine",
        lr_scheduler_kwargs={"min_factor": 0.01},
        warmup_epochs=cfg.get("warmup_epochs", 1.0),
        amp_dtype="fp16",
        seed=cfg.get("seed", 42),
        multi_scale=False,
        scale_jitter=False,
        use_ema=True,
        eval_base_model=True,
        compute_val_loss=True,
        log_per_class_metrics=True,
        best_model_metric="map",
        early_stopping=False,
        progress_bar=None,
        train_log_on_step=True,
        class_names=NOD_CLASSES,
        run_test=False,
        save_dataset_grids=False,
        augmentation_backend="albumentations",
        aug_config={"HorizontalFlip": {"p": 0.5}},
    )

    orig_builder = model_module.build_model_from_config
    model_module.build_model_from_config = build_without_backbone_download
    try:
        module = RFDETRModelModule(mc, tc)
    finally:
        model_module.build_model_from_config = orig_builder

    init = initialize_from_exdark(module.model, ckpt_path, mode)
    module.criterion = install_atomic_criterion(module.criterion, crit_mode, num_classes=len(NOD_CLASSES))
    write_json(output / "initialization_audit.json", init)

    data = RFDETRDataModule(mc, tc)
    _, reporter, _ = hook_standard_training_callbacks(
        log_interval=100,
        output_audit_path=str(output / "convergence_audit.json"),
        new_param_keyword={"head": "class_embed"},
    )
    trainer = training.build_trainer(tc, mc, accelerator="gpu", devices=1)
    integrity = NODIntegrityCallback(cfg, output)
    trainer.callbacks.insert(0, integrity)
    trainer.num_sanity_val_steps = 0
    trainer.fit(module, data)

    assert len(reporter.history) == cfg.get("epochs", 10), "incomplete validation history"
    ema_scores = [r["ema_map"] / 100.0 for r in reporter.history]
    assert all(math.isfinite(v) for v in ema_scores), "missing/nonfinite EMA validation score"

    selected = output / "checkpoint_best_ema.pth"
    assert selected.is_file(), "missing best EMA checkpoint"
    dest = Path("/kaggle/working") / f"{cfg['slug']}_best.pth"
    shutil.copy2(selected, dest)
    payload = torch.load(dest, map_location="cpu", weights_only=False)
    restored = build_without_backbone_download(mc, tc)
    restored.load_state_dict(payload["model"], strict=True)

    write_json(output / "validation_history.json", reporter.history)
    write_json(
        "/kaggle/working/run_summary.json",
        {
            "mode": mode,
            "checkpoint": str(dest),
            "checkpoint_sha256": sha(dest),
            "actual_optimizer_steps": integrity.real_optimizer_steps,
            "best_ema_val_map": max(ema_scores),
            "test_evaluated": False,
        },
    )
    print(f"NOD_TRAINING_FINISHED mode={mode} checkpoint={dest} TEST_NOT_EVALUATED", flush=True)
