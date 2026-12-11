"""Evaluate the three supervised 3-class checkpoints on NOD Test (721 images)."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import shutil
import zipfile
from pathlib import Path
from typing import Any

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pytorch_lightning import Callback

from .atomic_relaunch import build_without_backbone_download, sha, write_json

NOD_CLASSES = ["person", "bicycle", "car"]
MODEL_TO_NOD = {0: 1, 1: 2, 2: 3}
METRICS = (
    "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
    "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large",
)


def _prepare_test_bundle(expected_ann_sha: str) -> Path:
    test_jsons = list(Path("/kaggle/input").rglob("NOD_Sony_Nikon_test.json"))
    if not test_jsons:
        raise RuntimeError("Missing NOD_Sony_Nikon_test.json in /kaggle/input")
    ann_src = test_jsons[0]
    if sha(ann_src) != expected_ann_sha:
        raise RuntimeError(f"NOD Test annotation SHA mismatch: {sha(ann_src)}")
    doc = json.loads(ann_src.read_text(encoding="utf-8-sig"))
    if len(doc["images"]) != 721 or {c["id"]: c["name"] for c in doc["categories"]} != {1: "person", 2: "bicycle", 3: "car"}:
        raise RuntimeError("NOD Test image count or category mismatch")

    needed = {im["file_name"] for im in doc["images"]}
    image_index: dict[str, Path] = {}
    for p in Path("/kaggle/input").rglob("*.JPG"):
        if p.is_file() and p.name in needed:
            image_index[p.name] = p

    work = Path("/kaggle/working/nod_test_721")
    tdir = work / "test"
    tdir.mkdir(parents=True, exist_ok=True)
    missing = needed - set(image_index)
    if missing:
        cache = work / "_zip_cache"
        cache.mkdir(parents=True, exist_ok=True)
        for zname in ("Nikon750.zip", "Sony_RX100m7.zip"):
            for zp in Path("/kaggle/input").rglob(zname):
                with zipfile.ZipFile(zp) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        base = Path(info.filename).name
                        if base in missing and base not in image_index:
                            out_p = cache / base
                            with zf.open(info) as src, out_p.open("wb") as dst:
                                shutil.copyfileobj(src, dst)
                            image_index[base] = out_p
    still_missing = needed - set(image_index)
    if still_missing:
        raise RuntimeError(f"Missing {len(still_missing)} NOD Test images: {sorted(still_missing)[:5]}")

    for name, src_p in image_index.items():
        dst = tdir / name
        if not dst.exists():
            dst.symlink_to(src_p)
    shutil.copy2(ann_src, tdir / "_annotations.coco.json")

    for split in ("train", "valid"):
        sdir = work / split
        sdir.mkdir(parents=True, exist_ok=True)
        marker = {"info": {"description": f"Empty {split} marker"}, "images": [], "annotations": [], "categories": doc["categories"]}
        (sdir / "_annotations.coco.json").write_text(json.dumps(marker) + "\n", encoding="utf-8")

    print("NOD_TEST_BUNDLE_READY images=721 cameras=Nikon750:400,Sony_RX100m7:321", flush=True)
    return work


class NODTrainedCollector(Callback):
    def __init__(self) -> None:
        self.ids: list[int] = []
        self.predictions: list[dict] = []

    def on_test_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
        results = outputs["results"]
        targets = outputs.get("targets", batch[1])
        if len(results) != len(targets):
            raise RuntimeError("Prediction/target batch size mismatch")
        for res, target in zip(results, targets, strict=True):
            image_id = int(target["image_id"].item())
            self.ids.append(image_id)
            valid = []
            entries = zip(
                res["boxes"].detach().cpu().tolist(),
                res["scores"].detach().cpu().tolist(),
                res["labels"].detach().cpu().tolist(),
                strict=True,
            )
            for box, score, label in entries:
                if not math.isfinite(score) or any(not math.isfinite(x) for x in box):
                    raise RuntimeError("Non-finite NOD detection. Retry with --fp32.")
                if label not in MODEL_TO_NOD or score <= 0.001:
                    continue
                left, top, right, bottom = box
                if right > left and bottom > top:
                    valid.append((score, MODEL_TO_NOD[label], [left, top, right - left, bottom - top]))
            for score, category_id, xywh in sorted(valid, key=lambda x: x[0], reverse=True)[:100]:
                self.predictions.append({"image_id": image_id, "category_id": category_id, "bbox": xywh, "score": score})


def _metrics(gt: COCO, detections: list[dict], ids: list[int]) -> dict:
    wanted = set(ids)
    subset = [x for x in detections if x["image_id"] in wanted]
    if not subset:
        raise RuntimeError("No NOD detections in evaluation subset")
    dt = gt.loadRes(subset)
    ev = COCOeval(gt, dt, iouType="bbox")
    ev.params.imgIds = ids
    ev.params.catIds = [1, 2, 3]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    summary = {name: float(ev.stats[i]) for i, name in enumerate(METRICS)}
    precision = ev.eval["precision"][:, :, :, 0, 2]
    per_class = {}
    for i, cat_id in enumerate(ev.params.catIds):
        p = precision[:, :, i]
        valid = p[p >= 0]
        per_class[gt.cats[cat_id]["name"]] = float(valid.mean()) if valid.size else None
    return {"images": len(ids), "coco": summary, "per_class_ap": per_class}


def _evaluate_one(name: str, state: dict, data_dir: Path, gt: COCO, cameras: dict[str, list[int]], dest: Path,
                  *, fp32: bool) -> dict:
    from rfdetr.config import RFDETRLargeConfig, TrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule
    import rfdetr.training as training
    import rfdetr.training.module_model as model_module

    mc = RFDETRLargeConfig(num_classes=len(NOD_CLASSES), pretrain_weights=None, resolution=704, gradient_checkpointing=True, compile=False, cuda_graphs=False)
    tc = TrainConfig(
        dataset_dir=str(data_dir),
        dataset_file="roboflow",
        output_dir=str(dest / f"tmp_{name}"),
        epochs=1,
        batch_size=1,
        grad_accum_steps=8,
        num_workers=2,
        pack_targets=False,
        amp_dtype=None if fp32 else "fp16",
        compute_test_loss=False,
        multi_scale=False,
        scale_jitter=False,
        class_names=NOD_CLASSES,
        run_test=True,
        save_dataset_grids=False,
        progress_bar=None,
    )
    orig_builder = model_module.build_model_from_config
    model_module.build_model_from_config = build_without_backbone_download
    try:
        module = RFDETRModelModule(mc, tc)
    finally:
        model_module.build_model_from_config = orig_builder

    module.model.load_state_dict(state, strict=True)
    if any(not torch.equal(v.cpu(), state[k].cpu()) for k, v in module.model.state_dict().items()):
        raise RuntimeError(f"Strict reload parity mismatch: {name}")
    module.model.eval()

    data = RFDETRDataModule(mc, tc)
    collector = NODTrainedCollector()
    trainer = training.build_trainer(tc, mc, accelerator="gpu", devices=1)
    trainer.callbacks = [collector]
    trainer.test(module, data)

    expected = set(gt.imgs)
    if len(collector.ids) != 721 or set(collector.ids) != expected:
        raise RuntimeError(f"NOD Test coverage failure: {name} {len(set(collector.ids))}")

    canonical = json.dumps(collector.predictions, separators=(",", ":"), allow_nan=False).encode("utf-8")
    pred_path = dest / f"{name}_nod_trained_test_predictions.json.gz"
    with gzip.open(pred_path, "wb", compresslevel=5) as out:
        out.write(canonical)

    results = {"combined": _metrics(gt, collector.predictions, sorted(expected))}
    for cam, ids in cameras.items():
        results[cam] = _metrics(gt, collector.predictions, sorted(ids))

    print(
        f"NOD_TRAINED_TEST_RESULT name={name} AP={100*results['combined']['coco']['AP']:.4f}% "
        f"AP50={100*results['combined']['coco']['AP50']:.4f}% "
        f"Nikon={100*results['Nikon750']['coco']['AP']:.4f}% "
        f"Sony={100*results['Sony_RX100m7']['coco']['AP']:.4f}%",
        flush=True,
    )
    del collector, trainer, data, module
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "name": name,
        "test_images": 721,
        "prediction_count": len(collector.predictions) if False else len(json.loads(canonical)),
        "predictions_sha256": hashlib.sha256(canonical).hexdigest(),
        "results": results,
    }


def run(config: dict[str, Any], *, dataset: Path | None = None, checkpoints: Path | None = None,
        output: Path = Path("/kaggle/working"), fp32: bool = False) -> dict[str, Any]:
    data_dir = _prepare_test_bundle(config["annotation_sha256"]) if dataset is None else dataset.resolve()
    annotation = data_dir / "test/_annotations.coco.json"
    if sha(annotation) != config["annotation_sha256"]:
        raise RuntimeError("NOD Test annotation SHA mismatch")
    gt = COCO(str(data_dir / "test/_annotations.coco.json"))
    if len(gt.imgs) != 721 or any(not (data_dir / "test" / image["file_name"]).is_file() for image in gt.imgs.values()):
        raise RuntimeError("NOD Test image coverage mismatch")
    for split in ("train", "valid"):
        marker = json.loads((data_dir / split / "_annotations.coco.json").read_text(encoding="utf-8-sig"))
        if marker["images"] or marker["annotations"]:
            raise RuntimeError(f"{split} marker contains data")
    cameras = {"Nikon750": [], "Sony_RX100m7": []}
    for img_id, im in gt.imgs.items():
        cam = "Nikon750" if im["file_name"].startswith("DSC_") else "Sony_RX100m7"
        cameras[cam].append(img_id)

    states: dict[str, dict[str, torch.Tensor]] = {}
    ckpt_meta = {}
    for spec in config["sources"]:
        candidates = (checkpoints / spec["file"],) if checkpoints is not None else Path("/kaggle/input").rglob(spec["file"])
        matches = [path for path in candidates if path.is_file()]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one trained checkpoint {spec['file']}, found {len(matches)}")
        ckpt_p = matches[0]
        if sha(ckpt_p) != spec["sha256"]:
            raise RuntimeError(f"Checkpoint SHA-256 mismatch: {spec['name']}")
        payload = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        states[spec["name"]] = payload["model"]
        ckpt_meta[spec["name"]] = {"file": ckpt_p.name, "sha256": sha(ckpt_p), "epoch": payload.get("epoch")}
        print(f"NOD_CKPT_LOADED name={spec['name']} sha256={ckpt_meta[spec['name']]['sha256']} epoch={ckpt_meta[spec['name']]['epoch']}", flush=True)

    dest = output / config["slug"]
    dest.mkdir(parents=True, exist_ok=True)
    results = []
    for name in config["candidates"]:
        results.append(_evaluate_one(name, states[name], data_dir, gt, cameras, dest, fp32=fp32))
        write_json(dest / "results_partial.json", {"results": results})

    report = {
        "cohort": config["cohort"],
        "annotation_sha256": config["annotation_sha256"],
        "test_images": 721,
        "camera_images": {k: len(v) for k, v in cameras.items()},
        "checkpoints": ckpt_meta,
        "eval_precision": "fp32" if fp32 else "fp16",
        "results": results,
    }
    write_json(output / f"{config['slug']}_results.json", report)
    print(f"NOD_TRAINED_TEST_COMPLETE slug={config['slug']} models={len(results)}", flush=True)
    return report
