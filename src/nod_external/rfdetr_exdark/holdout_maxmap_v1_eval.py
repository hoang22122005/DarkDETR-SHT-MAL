# -*- coding: utf-8 -*-
"""Decoupled 72/8/20 Held-out Test (1,473 images) Evaluator for ExDark Max-mAP V1.

Follows AGENTS.md constraints:
- Evaluates strictly on the isolated 1,473-image 72/8/20 Test split
  (SHA-256: 22da1a959646f78e60914321209ede9de205508565eb1997184b3330efff38d8).
- Uses standard pycocotools COCOeval (maxDets=[1, 10, 100]) in FP32.
- Zero WBF / bounding-box late fusion; optional soup is strictly uniform Weight-Space averaging
  over compatible Val-selected checkpoints (zero coefficient search on Test).
"""
from __future__ import annotations

import gc
import json
import math
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pytorch_lightning import Callback

from .atomic_relaunch import CLASSES, build_without_backbone_download, sha, write_json
from .holdout_80_20 import dataset_root, materialize
from .holdout_maxmap_v1_runner import (
    COHORT_72820,
    HOLDOUT_MAXMAP_EXPERIMENTS,
    build_model_and_train_configs,
    install_iter_ref_on_model,
)

TEST_72820_SHA256 = "22da1a959646f78e60914321209ede9de205508565eb1997184b3330efff38d8"
METRICS = (
    "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
    "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large",
)


def materialize_holdout_test(packed_test: str, destination: Path) -> Path:
    """Materialize 1,473 test images into destination/test from packed payload."""
    source = dataset_root()
    folder = materialize("test", packed_test, TEST_72820_SHA256, source, destination)
    ann_path = folder / "_annotations.coco.json"
    assert sha(ann_path) == TEST_72820_SHA256, f"Test annotation SHA mismatch: {sha(ann_path)}"
    print(f"HOLDOUT_72820_TEST_MATERIALIZED count=1473 sha256={TEST_72820_SHA256}", flush=True)
    return ann_path


def resolve_artifact(filename: str, sources: dict[str, str], workspace: Path) -> Path | None:
    """Resolve artifact from /kaggle/working, /kaggle/input, or explicit SOURCES download map."""
    local = workspace / filename
    if local.is_file():
        return local
    matches = sorted(Path("/kaggle/input").rglob(filename))
    if matches:
        assert len(matches) == 1, f"Ambiguous artifact {filename}: {matches}"
        return matches[0]
    if filename in sources:
        dest = workspace / filename
        with urllib.request.urlopen(sources[filename], timeout=180) as resp, dest.open("wb") as out:
            shutil.copyfileobj(resp, out)
        return dest
    return None


def uniform_weight_soup(states: dict[str, dict[str, torch.Tensor]], members: list[str]) -> dict[str, torch.Tensor]:
    """Average compatible float tensors equally in weight space without post-merge training."""
    assert len(members) >= 2, "Need at least 2 members for uniform weight soup"
    ref = states[members[0]]
    for name in members[1:]:
        assert states[name].keys() == ref.keys(), f"Key mismatch between {members[0]} and {name}"
    weight = 1.0 / len(members)
    merged: dict[str, torch.Tensor] = {}
    for key, ref_tensor in ref.items():
        tensors = [states[name][key] for name in members]
        assert all(t.shape == ref_tensor.shape and t.dtype == ref_tensor.dtype for t in tensors), key
        if ref_tensor.is_floating_point():
            assert all(torch.isfinite(t).all() for t in tensors), f"Non-finite tensor at {key}"
            acc = torch.zeros_like(ref_tensor, dtype=torch.float32)
            for t in tensors:
                acc.add_(t.float(), alpha=weight)
            merged[key] = acc.to(ref_tensor.dtype)
            assert torch.isfinite(merged[key]).all(), f"Non-finite merged tensor at {key}"
        else:
            assert all(torch.equal(t, ref_tensor) for t in tensors), f"Non-float buffer mismatch at {key}"
            merged[key] = ref_tensor.clone()
    return merged


class TestCollector(Callback):
    """Collect postprocessed detections across all 1,473 official Held-out Test images."""

    def __init__(self) -> None:
        self.ids: list[int] = []
        self.predictions: list[dict[str, Any]] = []

    def on_test_batch_end(
        self, trainer: Any, module: Any, outputs: Any, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        assert isinstance(outputs, dict) and "results" in outputs
        results = outputs["results"]
        targets = batch[1]
        assert len(results) == len(targets)
        for res, tgt in zip(results, targets):
            image_id = int(tgt["image_id"].item())
            self.ids.append(image_id)
            boxes = res["boxes"].detach().cpu().tolist()
            scores = res["scores"].detach().cpu().tolist()
            labels = res["labels"].detach().cpu().tolist()
            for b, s, l in zip(boxes, scores, labels):
                x1, y1, x2, y2 = b
                self.predictions.append(
                    {
                        "image_id": image_id,
                        "category_id": int(l),
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "score": float(s),
                    }
                )


def run_pycocotools_eval(coco_gt: COCO, detections: list[dict[str, Any]]) -> dict[str, Any]:
    """Score detections against COCO ground truth using standard pycocotools."""
    if not detections:
        return {k: 0.0 for k in METRICS}
    coco_dt = coco_gt.loadRes(detections)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    stats = [float(v) for v in coco_eval.stats]
    return {k: stats[i] for i, k in enumerate(METRICS)}


def evaluate_checkpoint(
    state_dict: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    dataset_dir: Path,
    coco_gt: COCO,
) -> dict[str, Any]:
    """Instantiate fresh architecture, load weights strictly, and score over 1,473 test images."""
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule
    import rfdetr.training as training
    import rfdetr.training.module_model as model_module

    mc, tc = build_model_and_train_configs(cfg, dataset_dir, Path("/kaggle/working/eval_tmp"))
    original_builder = model_module.build_model_from_config
    model_module.build_model_from_config = build_without_backbone_download
    try:
        module = RFDETRModelModule(mc, tc)
    finally:
        model_module.build_model_from_config = original_builder

    if cfg["mode"] == "iter_ref":
        install_iter_ref_on_model(module.model, hidden_dim=int(mc.hidden_dim))

    # Match empty schema buffers if missing in loaded state.
    current = module.model.state_dict()
    missing = set(current) - set(state_dict)
    for k in missing:
        if k.endswith("_kp_active_mask"):
            state_dict[k] = current[k].clone()

    module.model.load_state_dict(state_dict, strict=True)
    module.model.eval()

    data = RFDETRDataModule(mc, tc)
    collector = TestCollector()
    trainer = training.build_trainer(tc, mc, accelerator="gpu", devices=1)
    trainer.callbacks = [collector]
    trainer.test(module, data)

    assert len(set(collector.ids)) == 1473, f"Expected 1473 test images, got {len(set(collector.ids))}"
    metrics = run_pycocotools_eval(coco_gt, collector.predictions)
    return {"metrics": metrics, "predictions_count": len(collector.predictions)}


def run(
    packed_test: str,
    exp_ids: list[str] | None = None,
    sources: dict[str, str] | None = None,
    evaluate_uniform_soup: bool = True,
) -> dict[str, Any]:
    """Execute complete decoupled Held-out Test evaluation on 1,473 images."""
    workspace = Path("/kaggle/working")
    sources = sources or {}
    exp_specs = HOLDOUT_MAXMAP_EXPERIMENTS
    if exp_ids is not None:
        exp_specs = {k: v for k, v in exp_specs.items() if k in exp_ids}

    test_data_dir = workspace / "holdout_72820_test_data"
    test_ann = materialize_holdout_test(packed_test, test_data_dir)
    coco_gt = COCO(str(test_ann))
    assert len(coco_gt.imgs) == 1473, f"Expected 1473 test images in COCO ground truth, got {len(coco_gt.imgs)}"

    individual_results: dict[str, Any] = {}
    compatible_states: dict[str, dict[str, torch.Tensor]] = {}
    val_map_by_exp: dict[str, float] = {}

    for exp_id, spec in exp_specs.items():
        ckpt_name = f"{spec['slug']}_best.pth"
        accept_name = f"{exp_id}_acceptance.json"
        ckpt_path = resolve_artifact(ckpt_name, sources, workspace)
        accept_path = resolve_artifact(accept_name, sources, workspace)
        if not ckpt_path:
            print(f"SKIPPING {exp_id}: checkpoint {ckpt_name} not found", flush=True)
            continue

        print(f"EVALUATING {exp_id} ({spec['hypothesis_id']}) from {ckpt_path}", flush=True)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = payload["model"]

        eval_res = evaluate_checkpoint(state, spec, test_data_dir, coco_gt)
        individual_results[exp_id] = {
            "hypothesis_id": spec["hypothesis_id"],
            "experiment_id": spec["experiment_id"],
            "slug": spec["slug"],
            "checkpoint_sha256": sha(ckpt_path),
            "test_metrics": eval_res["metrics"],
        }
        if accept_path and accept_path.is_file():
            acc_data = json.loads(accept_path.read_text(encoding="utf-8"))
            val_map = acc_data.get("best_ema_val_map", 0.0)
            val_map_by_exp[exp_id] = val_map
            individual_results[exp_id]["val_ema_map"] = val_map

        if spec.get("soup_compatible", False):
            compatible_states[exp_id] = state

        print(
            f"TEST_RESULT {exp_id} AP={eval_res['metrics']['AP']:.4f} "
            f"AP50={eval_res['metrics']['AP50']:.4f} AP75={eval_res['metrics']['AP75']:.4f}",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    soup_results: dict[str, Any] = {}
    if evaluate_uniform_soup and len(compatible_states) >= 2:
        sorted_members = sorted(
            compatible_states.keys(),
            key=lambda k: val_map_by_exp.get(k, 0.0),
            reverse=True,
        )
        for k in (2, 3, min(4, len(sorted_members))):
            if k > len(sorted_members):
                continue
            soup_members = sorted_members[:k]
            soup_name = f"uniform_soup_top{k}"
            print(f"EVALUATING {soup_name} with members {soup_members}", flush=True)
            soup_state = uniform_weight_soup(compatible_states, soup_members)
            soup_eval = evaluate_checkpoint(soup_state, exp_specs[soup_members[0]], test_data_dir, coco_gt)
            soup_results[soup_name] = {
                "members": soup_members,
                "weights": [1.0 / k] * k,
                "test_metrics": soup_eval["metrics"],
            }
            print(
                f"TEST_RESULT {soup_name} AP={soup_eval['metrics']['AP']:.4f} "
                f"AP50={soup_eval['metrics']['AP50']:.4f} AP75={soup_eval['metrics']['AP75']:.4f}",
                flush=True,
            )

    report = {
        "cohort": COHORT_72820,
        "test_annotation_sha256": TEST_72820_SHA256,
        "test_images_count": 1473,
        "individual_evaluations": individual_results,
        "uniform_weight_soup_evaluations": soup_results,
    }
    write_json(workspace / "holdout_72820_test_results.json", report)
    print(f"EVALUATION_REPORT_SAVED {workspace / 'holdout_72820_test_results.json'}", flush=True)
    return report
