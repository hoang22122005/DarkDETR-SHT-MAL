"""Compare accepted individual checkpoints and the locked uniform soup."""
import gc
import json
import math
from pathlib import Path
import urllib.request

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pytorch_lightning import Callback
from rfdetr import RFDETRLarge
import rfdetr.training as training
import rfdetr.training.trainer as trainer_impl

from .atomic_relaunch import resolve_inputs, write_json
from .resplit_80_20 import MODES, RECIPE, TEST_SHA, digest, materialize

METRICS = ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
           "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large")


def artifact(name, sources, workspace):
    matches = list(Path("/kaggle/input").rglob(name))
    if matches:
        assert len(matches) == 1, f"Ambiguous input: {name}"
        return matches[0]
    assert name in sources, f"Attach the locked artifact: {name}"
    path = workspace / name
    with urllib.request.urlopen(sources[name], timeout=180) as response, path.open("wb") as out:
        import shutil
        shutil.copyfileobj(response, out)
    return path


def uniform_soup(states):
    reference = states["m1"]
    merged = {}
    for name in RECIPE:
        assert states[name].keys() == reference.keys()
    for key, ref in reference.items():
        tensors = [states[name][key] for name in RECIPE]
        assert all(t.shape == ref.shape and t.dtype == ref.dtype for t in tensors), key
        if ref.is_floating_point():
            assert all(torch.isfinite(t).all() for t in tensors), key
            acc = torch.zeros_like(ref, dtype=torch.float32)
            for name, weight in RECIPE.items():
                acc.add_(states[name][key].float(), alpha=weight)
            merged[key] = acc.to(ref.dtype)
            assert torch.isfinite(merged[key]).all(), key
        else:
            assert all(torch.equal(t, ref) for t in tensors), key
            merged[key] = ref.clone()
    return merged


class Collector(Callback):
    def __init__(self):
        self.ids = []
        self.predictions = []

    def collect(self, outputs):
        for res, target in zip(outputs["results"], outputs["targets"], strict=True):
            image_id = int(target["image_id"].item())
            self.ids.append(image_id)
            entries = zip(res["boxes"].cpu().tolist(), res["scores"].cpu().tolist(),
                          res["labels"].cpu().tolist(), strict=True)
            valid = []
            for box, score, label in entries:
                if not math.isfinite(score) or not all(map(math.isfinite, box)):
                    raise RuntimeError(f"Non-finite detection on image {image_id}. Retry with --fp32.")
                x, y, right, bottom = box
                if 0 <= label < 12 and right > x and bottom > y and score > 0.001:
                    valid.append((score, int(label), [x, y, right - x, bottom - y]))
            for score, label, box in sorted(valid, key=lambda row: row[0], reverse=True)[:100]:
                self.predictions.append(
                    {"image_id": image_id, "category_id": label + 1, "bbox": box, "score": score}
                )

    def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
        self.collect(outputs)

    def on_test_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
        self.collect(outputs)


def evaluate(path, expected, root, split, gt, predictions_path, *, fp32=False):
    collector = Collector()
    original_training, original_impl = training.build_trainer, trainer_impl.build_trainer

    def build(*args, **kwargs):
        trainer = original_impl(*args, **kwargs)
        trainer.callbacks.append(collector)
        return trainer

    training.build_trainer = trainer_impl.build_trainer = build
    try:
        model = RFDETRLarge(resolution=704, num_classes=12, pretrain_weights=str(path))
        restored = model.model.model.state_dict()
        assert restored.keys() == expected.keys()
        assert all(t.dtype == expected[k].dtype and torch.equal(t.cpu(), expected[k]) for k, t in restored.items())
        model.evaluate(split=split, dataset_dir=str(root), device="cuda:0", resolution=704,
                       batch_size=2, num_workers=2, log_per_class_metrics=False,
                       compute_test_loss=False, amp_dtype=None if fp32 else "auto")
        del model
    finally:
        training.build_trainer, trainer_impl.build_trainer = original_training, original_impl
    assert len(collector.ids) == len(gt.imgs) and set(collector.ids) == set(gt.imgs)
    assert collector.predictions, "No foreground predictions to score"
    write_json(predictions_path, collector.predictions)
    ev = COCOeval(gt, gt.loadRes(collector.predictions), "bbox")
    ev.params.imgIds = sorted(gt.imgs)
    ev.params.catIds = list(range(1, 13))
    ev.params.maxDets = [1, 10, 100]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    per_class = {}
    for index, cid in enumerate(ev.params.catIds):
        precision = ev.eval["precision"][:, :, index, 0, 2]
        valid = precision[precision > -1]
        per_class[gt.cats[cid]["name"]] = float(valid.mean()) if valid.size else None
    gc.collect()
    torch.cuda.empty_cache()
    return {"images_seen": len(collector.ids), "metrics": dict(zip(METRICS, map(float, ev.stats))),
            "per_class_AP": per_class, "prediction_sha256": digest(predictions_path)}


def run(cfg, phase, sources):
    root = Path("/kaggle/working")
    original, _ = resolve_inputs()
    spec = cfg["split"]
    states, paths, members, initial = {}, {}, {}, {}
    for mode in MODES:
        slug = f"rf-detr-exdark-r8020-{mode}-s42-10e"
        name = f"{slug}_best.pth"
        acceptance = json.loads(artifact(f"{mode}_acceptance.json", sources, root).read_bytes())
        assert acceptance["accepted"], (mode, acceptance["reasons"])
        assert acceptance["mode"] == mode and acceptance["cohort"] == cfg["cohort"]
        assert acceptance["annotation_sha256"] == spec["annotation_sha256"]
        assert not acceptance["test_evaluated"]
        initial[mode] = acceptance["initial_detector_sha256"]
        paths[mode] = artifact(name, sources, root)
        members[mode] = digest(paths[mode])
        assert members[mode] == acceptance["checkpoint_sha256"]
        states[mode] = torch.load(paths[mode], map_location="cpu", weights_only=False)["model"]
    assert len({initial[name] for name in RECIPE}) == 1 and initial["m0"] != initial["m1"]
    if phase == "validation":
        dataset = root / "development_80_20"
        materialize(original, dataset, spec)
        annotation = dataset / "valid/_annotations.coco.json"
        split = "val"
        assert digest(annotation) == spec["annotation_sha256"]["valid"]
        states["uniform_quad"] = uniform_soup(states)
        paths["uniform_quad"] = root / "uniform_quad.pth"
        torch.save({"model": states["uniform_quad"]}, paths["uniform_quad"])
    else:
        assert phase == "test"
        locked = json.loads(artifact("validation_report.json", sources, root).read_bytes())
        assert locked["phase"] == "validation" and locked["cohort"] == cfg["cohort"]
        assert locked["member_sha256"] == members and locked["recipe"] == RECIPE
        assert locked["annotation_sha256"] == spec["annotation_sha256"]["valid"]
        paths["uniform_quad"] = artifact("uniform_quad.pth", sources, root)
        assert digest(paths["uniform_quad"]) == locked["soup_sha256"]
        states["uniform_quad"] = torch.load(paths["uniform_quad"], map_location="cpu", weights_only=False)["model"]
        dataset = original
        annotation = dataset / "test/_annotations.coco.json"
        split = "test"
        assert digest(annotation) == TEST_SHA
        assert all(digest(dataset / "test" / row["file_name"]) == row["sha256"] for row in spec["pixels"]["test"])
    gt = COCO(str(annotation))
    assert len(gt.imgs) == (959 if phase == "validation" else 2563)
    report = {
        "cohort": cfg["cohort"], "phase": phase, "annotation_sha256": digest(annotation),
        "member_sha256": members, "recipe": RECIPE, "soup_sha256": digest(paths["uniform_quad"]),
        "historically_exposed_official_test": True, "results": {},
    }
    for mode, path in paths.items():
        report["results"][mode] = evaluate(path, states[mode], dataset, split, gt, root / f"{phase}_{mode}_predictions.json")
        print("EVALUATED", mode, report["results"][mode]["metrics"], flush=True)
    write_json(root / f"{phase}_report.json", report)
