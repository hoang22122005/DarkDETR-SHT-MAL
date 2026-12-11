"""Zero-shot ExDark detector evaluation on the locked NOD RGB/JPEG Test split."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
import zipfile

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pytorch_lightning import Callback

from .arch_v2_runner import build_matched_control_cfg
from .atomic_relaunch import build_without_backbone_download, sha, write_json
from .holdout_maxmap_v1_eval import uniform_weight_soup
from .holdout_maxmap_v1_runner import build_model_and_train_configs


NOD_TO_EXDARK = {1: 11, 2: 1, 3: 5}  # person->People, bicycle->Bicycle, car->Car
MODEL_TO_NOD = {10: 1, 0: 2, 4: 3}  # RF-DETR's zero-based labels
METRICS = ('AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large',
           'AR1', 'AR10', 'AR100', 'AR_small', 'AR_medium', 'AR_large')


def _bundle(config: dict) -> Path:
    matches = list(Path('/kaggle/input').rglob('nod_rgb_test_bundle.zip'))
    if len(matches) == 1:
        if sha(matches[0]) != config['bundle_sha256']:
            raise RuntimeError('NOD Test bundle SHA mismatch')
        out = Path('/kaggle/working/nod_rgb_test_bundle')
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(matches[0]) as archive:
            for entry in archive.infolist():
                parts = Path(entry.filename).parts
                if entry.filename.startswith('/') or '..' in parts or not parts:
                    raise RuntimeError(f'Unsafe archive entry: {entry.filename}')
            archive.extractall(out)
    elif len(matches) > 1:
        raise RuntimeError(f'Expected one private NOD Test bundle, found {matches}')
    else:
        ann_matches = [
            p for p in Path('/kaggle/input').rglob('test/_annotations.coco.json')
            if (p.parents[1] / 'checkpoints').is_dir()
        ]
        if len(ann_matches) != 1:
            raise RuntimeError(f'Expected one private NOD Test dataset root, found {ann_matches}')
        out = ann_matches[0].parents[1]
    return out


def _verify_dataset(out: Path, config: dict) -> None:
    ann = out / 'test/_annotations.coco.json'
    if sha(ann) != config['annotation_sha256']:
        raise RuntimeError('NOD Test annotation SHA mismatch')
    doc = json.loads(ann.read_text(encoding='utf-8'))
    if len(doc['images']) != 721 or {c['id']: c['name'] for c in doc['categories']} != {
            1: 'person', 2: 'bicycle', 3: 'car'}:
        raise RuntimeError('NOD Test image count or category mismatch')
    if sum(int(a['bbox'][2] <= 0 or a['bbox'][3] <= 0) for a in doc['annotations']) != 1:
        raise RuntimeError('Unexpected NOD Test degenerate box count')
    if any(not (out / 'test' / image['file_name']).is_file() for image in doc['images']):
        raise RuntimeError('NOD Test JPEG coverage mismatch')
    for split in ('train', 'valid'):
        marker = json.loads((out / split / '_annotations.coco.json').read_text(encoding='utf-8-sig'))
        if marker['images'] or marker['annotations']:
            raise RuntimeError(f'{split} marker contains data')
    print('NOD_BUNDLE_VERIFIED images=721 cameras=Nikon750:400,Sony_RX100m7:321 '
          'degenerate_gt=1 original_annotation_retained=True', flush=True)


def _state(root: Path, spec: dict) -> dict[str, torch.Tensor]:
    p = root / 'checkpoints' / f'{spec["name"]}.pth'
    if sha(p) != spec['checkpoint_sha256']:
        raise RuntimeError(f'Checkpoint SHA mismatch: {spec["name"]}')
    payload = torch.load(p, map_location='cpu', weights_only=False)
    if payload.get('epoch') != int(spec['selected_epoch']) - 1:
        raise RuntimeError(f'Checkpoint epoch mismatch: {spec["name"]}')
    state = payload['model']
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f'Empty checkpoint model: {spec["name"]}')
    print(f'NOD_SOURCE_VERIFIED name={spec["name"]} sha256={spec["checkpoint_sha256"]} '
          f'epoch={spec["selected_epoch"]}', flush=True)
    return state


class NODCollector(Callback):
    def __init__(self) -> None:
        self.ids: list[int] = []
        self.predictions: list[dict] = []

    def on_test_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
        results = outputs['results']
        targets = outputs.get('targets', batch[1])
        if len(results) != len(targets):
            raise RuntimeError('Prediction/target batch size mismatch')
        for res, target in zip(results, targets, strict=True):
            image_id = int(target['image_id'].item())
            self.ids.append(image_id)
            valid = []
            entries = zip(res['boxes'].detach().cpu().tolist(),
                          res['scores'].detach().cpu().tolist(),
                          res['labels'].detach().cpu().tolist(), strict=True)
            for box, score, label in entries:
                if not math.isfinite(score) or any(not math.isfinite(x) for x in box):
                    raise RuntimeError('Non-finite NOD detection. Retry with --fp32.')
                if label not in MODEL_TO_NOD or score <= 0.001:
                    continue
                left, top, right, bottom = box
                if right > left and bottom > top:
                    valid.append((score, MODEL_TO_NOD[label],
                                  [left, top, right-left, bottom-top]))
            for score, category_id, xywh in sorted(valid, key=lambda x: x[0], reverse=True)[:100]:
                self.predictions.append({'image_id': image_id, 'category_id': category_id,
                                         'bbox': xywh, 'score': score})


def _metrics(gt: COCO, detections: list[dict], ids: list[int]) -> dict:
    wanted = set(ids)
    subset = [x for x in detections if x['image_id'] in wanted]
    if not subset:
        raise RuntimeError('No NOD detections in evaluation subset')
    dt = gt.loadRes(subset)
    ev = COCOeval(gt, dt, iouType='bbox')
    ev.params.imgIds = ids
    ev.params.catIds = [1, 2, 3]
    ev.evaluate(); ev.accumulate(); ev.summarize()
    summary = {name: float(ev.stats[i]) for i, name in enumerate(METRICS)}
    precision = ev.eval['precision'][:, :, :, 0, 2]
    per_class = {}
    for i, cat_id in enumerate(ev.params.catIds):
        p = precision[:, :, i]
        valid = p[p >= 0]
        per_class[gt.cats[cat_id]['name']] = float(valid.mean()) if valid.size else None
    return {'images': len(ids), 'coco': summary, 'per_class_ap': per_class}


def _evaluate_one(name: str, state: dict, data_dir: Path, gt: COCO,
                  cameras: dict[str, list[int]], dest: Path, *, fp32: bool) -> dict:
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule
    import rfdetr.training as training
    import rfdetr.training.module_model as model_module

    cfg = build_matched_control_cfg('arch09_mpdiou', {'slug': f'nod-rgb-{name}'})
    mc, tc = build_model_and_train_configs(cfg, data_dir, dest / f'tmp_{name}')
    tc = tc.model_copy(update={'compute_test_loss': False, 'amp_dtype': None if fp32 else 'fp16'})
    old_builder = model_module.build_model_from_config
    model_module.build_model_from_config = build_without_backbone_download
    try:
        module = RFDETRModelModule(mc, tc)
    finally:
        model_module.build_model_from_config = old_builder
    state = dict(state)
    current = module.model.state_dict()
    for key in set(current) - set(state):
        if key.endswith('_kp_active_mask'):
            state[key] = current[key].clone()
    module.model.load_state_dict(state, strict=True)
    if any(not torch.equal(value.cpu(), state[key].cpu())
           for key, value in module.model.state_dict().items()):
        raise RuntimeError(f'Strict reload tensor mismatch: {name}')
    module.model.eval()
    data = RFDETRDataModule(mc, tc)
    collector = NODCollector()
    trainer = training.build_trainer(tc, mc, accelerator='gpu', devices=1)
    trainer.callbacks = [collector]
    trainer.test(module, data)
    expected = set(gt.imgs)
    if len(collector.ids) != 721 or set(collector.ids) != expected:
        raise RuntimeError(f'NOD Test coverage failure: {name} {len(set(collector.ids))}')
    canonical = json.dumps(collector.predictions, separators=(',', ':'), allow_nan=False).encode('utf-8')
    pred_path = dest / f'{name}_nod_rgb_test_predictions.json.gz'
    with gzip.open(pred_path, 'wb', compresslevel=5) as out:
        out.write(canonical)
    results = {'combined': _metrics(gt, collector.predictions, sorted(expected))}
    for camera, ids in cameras.items():
        results[camera] = _metrics(gt, collector.predictions, sorted(ids))
    answer = {'name': name, 'test_images': 721, 'prediction_count': len(collector.predictions),
              'predictions_sha256': hashlib.sha256(canonical).hexdigest(),
              'predictions_file': pred_path.name, 'results': results}
    print(f'NOD_RGB_RESULT name={name} AP={100*results["combined"]["coco"]["AP"]:.4f}% '
          f'Nikon={100*results["Nikon750"]["coco"]["AP"]:.4f}% '
          f'Sony={100*results["Sony_RX100m7"]["coco"]["AP"]:.4f}% images=721', flush=True)
    del collector, trainer, data, module
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return answer


def run(config: dict, *, dataset: Path | None = None, output: Path = Path('/kaggle/working'),
        fp32: bool = False) -> dict:
    if config['cohort'] != 'NOD-EXTERNAL-RGB-JPEG-TEST-20261114' or config['seed'] != 42:
        raise RuntimeError('NOD external protocol mismatch')
    allowed = {'m0', 'sht', 'mal', 'dfm', 'duo_mal_dfm'}
    if not config['candidates'] or any(x not in allowed for x in config['candidates']):
        raise RuntimeError('Invalid NOD candidate list')
    data_dir = _bundle(config) if dataset is None else dataset.resolve()
    _verify_dataset(data_dir, config)
    gt = COCO(str(data_dir / 'test/_annotations.coco.json'))
    if set(gt.cats) != {1, 2, 3} or len(gt.imgs) != 721:
        raise RuntimeError('NOD COCO ground truth mismatch')
    cameras = {'Nikon750': [], 'Sony_RX100m7': []}
    for image_id, image in gt.imgs.items():
        name = 'Nikon750' if image['file_name'].startswith('DSC_') else 'Sony_RX100m7'
        cameras[name].append(image_id)
    if {k: len(v) for k, v in cameras.items()} != {'Nikon750': 400, 'Sony_RX100m7': 321}:
        raise RuntimeError('NOD camera coverage mismatch')
    source_specs = {x['name']: x for x in config['sources']}
    required = set(config['candidates']) - {'duo_mal_dfm'}
    if 'duo_mal_dfm' in config['candidates']:
        required.update(('mal', 'dfm'))
    states = {name: _state(data_dir, source_specs[name]) for name in sorted(required)}
    if 'duo_mal_dfm' in config['candidates']:
        states['duo_mal_dfm'] = uniform_weight_soup(states, ['mal', 'dfm'])
        print('NOD_SOUP_VERIFIED members=mal,dfm weights=0.5,0.5 '
              f'tensors={len(states["duo_mal_dfm"])}', flush=True)
    dest = output / config['slug']
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / 'frozen_eval_plan.json', config)
    results = []
    for name in config['candidates']:
        results.append(_evaluate_one(name, states[name], data_dir, gt, cameras, dest, fp32=fp32))
        write_json(dest / 'results_partial.json', {'results': results})
    report = {'cohort': config['cohort'], 'annotation_sha256': config['annotation_sha256'],
              'bundle_sha256': config['bundle_sha256'], 'input_format': 'RGB/JPEG',
              'test_images': 721, 'camera_images': {k: len(v) for k, v in cameras.items()},
              'class_map_nod_to_exdark': NOD_TO_EXDARK, 'zero_area_gt_retained': 1,
              'no_nod_training_or_model_selection': True, 'eval_precision': 'fp32' if fp32 else 'fp16',
              'results': results}
    write_json(output / f'{config["slug"]}_results.json', report)
    print(f'NOD_RGB_SHARD_COMPLETE slug={config["slug"]} models={len(results)}', flush=True)
    return report
