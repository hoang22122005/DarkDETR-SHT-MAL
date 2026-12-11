"""One-cell, author-pretrain-only training runner. No Test evaluation."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from pytorch_lightning import Callback, seed_everything

from .atomic_losses import install_atomic_criterion, loss_contract_tests
from .preflight_auditor import audit_model_integrity_and_convergence
from .standard_callbacks import hook_standard_training_callbacks

AUTHOR_SHA256 = '0f4e20e19a99c0f8a62b5685f57f6c8b5c371c59081feda6752a0561a79ccf38'
AUTHOR_MD5 = '5cb72153541cbcb9aa6efa26222acc75'
AUTHOR_URL = 'https://storage.googleapis.com/rfdetr/rf-detr-large-2026.pth'
SHT_ROWS = [2,9,44,6,3,17,62,47,18,4,1,67,0]
CLASSES = ['Bicycle','Boat','Bottle','Bus','Car','Cat','Chair','Cup','Dog','Motorbike','People','Table']
SPLITS = {'train':(3000,'2046a3d4632b1e9c0269ed188aa606fc6c7f36b6f489146f5d8ff523542c8a77'),
          'valid':(1800,'cd3306d6c91cb49b7864f3d4e04816bd5fa46b0a565867a4ce1a74b44b9fb5ef')}


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=str), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def build_without_backbone_download(mc, tc):
    from rfdetr.models.lwdetr import build_model_from_config
    from rfdetr.models._defaults import MODEL_DEFAULTS
    return build_model_from_config(mc, tc, defaults=replace(MODEL_DEFAULTS, force_no_pretrain=True))


def resolve_inputs():
    train = list(Path('/kaggle/input').rglob('_annotations.coco.json'))
    train = [p for p in train if p.parent.name == 'train']
    if len(train) != 1:
        raise RuntimeError(f'expected unique train annotations, found {train}')
    root = train[0].parents[1]
    for split, (count, digest) in SPLITS.items():
        path = root / split / '_annotations.coco.json'
        assert sha(path) == digest, f'{split} annotation SHA mismatch'
        data = json.loads(path.read_text(encoding='utf-8'))
        assert len(data['images']) == count
        cats = sorted(data['categories'], key=lambda c:c['id'])
        # Roboflow annotations may include a supercategory row id0; require foreground1..12.
        foreground = [c for c in cats if c['id'] in range(1,13)]
        assert [c['name'].lower() for c in foreground] == [c.lower() for c in CLASSES], cats
        assert all(a['category_id'] in range(1,13) for a in data['annotations'])
        print(f'DATA_AUDIT {split} count={count} sha256={digest}', flush=True)
    # Test annotations/images are not opened in this training runner.
    candidates = list(Path('/kaggle/input').rglob('rf-detr-large-2026.pth'))
    if len(candidates) != 1:
        raise RuntimeError(f'expected one author checkpoint: {candidates}')
    weights = candidates[0]
    assert sha(weights) == AUTHOR_SHA256, 'author checkpoint SHA mismatch; no fallback'
    print(f'AUTHOR_PRETRAIN_VERIFIED sha256={AUTHOR_SHA256} path={weights}', flush=True)
    return root, weights


def load_author_state(model, path, mode):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    source = payload['model']
    current = model.state_dict()
    missing, extra = set(current)-set(source), set(source)-set(current)
    # New upstream keypoint schema buffer is empty for detection and absent in the
    # older official COCO checkpoint. Never permit an absent learned parameter.
    assert not extra and missing <= {'_kp_active_mask'}, f'author/model keys: missing={sorted(missing)}, extra={sorted(extra)}'
    assert not (missing & set(dict(model.named_parameters()))), 'missing author trainable tensor'
    assert all(current[n].numel() == 0 for n in missing), 'nonempty schema buffer is not an allowed exception'
    expected, resized = {n:current[n].clone() for n in missing}, []
    for name, value in source.items():
        target = current[name]
        if 'class_embed' in name and name.endswith(('.weight','.bias')):
            assert value.shape[0] == 91 and target.shape[0] == 13, (name,value.shape,target.shape)
            idx = torch.arange(13) if mode == 'm0' else torch.tensor(SHT_ROWS)
            expected[name] = value.index_select(0, idx).clone()
            resized.append(name)
        else:
            assert value.shape == target.shape, (name,value.shape,target.shape)
            expected[name] = value
    model.load_state_dict(expected, strict=True)
    for name, value in model.state_dict().items():
        assert torch.equal(value.cpu(), expected[name]), f'initial tensor mismatch {name}'
    assert model.class_embed.weight.shape == (13,256)
    assert len(resized) > 2, 'decoder and encoder heads must both be initialized'
    return {'author_sha256':AUTHOR_SHA256,'mode':mode,'head_rows':list(range(13)) if mode=='m0' else SHT_ROWS,
            'prior_bias_calibration':False,'resized_tensors':resized,'all_initial_tensors_verified':True,
            'deterministic_empty_schema_buffers':sorted(missing),
            'trainable_new_parameters':0,'new_parameter_audit':'not_applicable_stateless_loss_or_initialization'}


class AuditBundle(nn.Module):
    def __init__(self, model, criterion):
        super().__init__()
        self.model, self.criterion = model, criterion

    def forward(self, samples, targets):
        # FP32 preflight is deliberate; actual training uses the fixed fp16 policy.
        outputs = self.model(samples, targets)
        if getattr(self.criterion,'uses_image_context',False):
            self.criterion.input_images=getattr(samples,'tensors',samples)
        values = self.criterion(outputs, targets)
        return sum(values[k] * self.criterion.weight_dict[k] for k in values if k in self.criterion.weight_dict)


class IntegrityCallback(Callback):
    def __init__(self, cfg, output, audit_fn):
        self.cfg, self.output, self.audit_fn = cfg, Path(output), audit_fn
        self.real_optimizer_steps = 0
        self.effect_proof = []

    def on_train_start(self, trainer, module):
        rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all(), random.getstate(), np.random.get_state())
        try:
            # Same dataset/collator as training, deterministic first nonempty sample.
            loader = trainer.datamodule.train_dataloader()
            dataset = loader.dataset
            example = None
            for index in range(min(32,len(dataset))):
                candidate = dataset[index]
                if len(candidate[1]['labels']):
                    example = candidate
                    break
            assert example is not None, 'preflight requires a real nonempty training example'
            batch = loader.collate_fn([example])
            samples, targets = module.transfer_batch_to_device(batch, module.device, 0)
            assert all(len(t['labels']) and t['labels'].max() < 12 for t in targets)
            optimizer = trainer.optimizers[0]
            sched = trainer.lr_scheduler_configs[0].scheduler
            names = {id(p):n for n,p in module.named_parameters()}
            groups = [{'lr':float(g['lr']),'initial_lr':float(g.get('initial_lr',g['lr'])),
                       'weight_decay':float(g['weight_decay']), 'names':[names[id(p)] for p in g['params']]}
                      for g in optimizer.param_groups]
            assert module.model.class_embed.weight.requires_grad
            expected_ids={id(p) for p in module.model.parameters() if p.requires_grad}
            if self.cfg.get('criterion_parameters',False):
                expected_ids|={id(p) for p in module.criterion.parameters() if p.requires_grad}
            assert expected_ids == {id(p) for g in optimizer.param_groups for p in g['params']}
            write_json(self.output/'optimizer_manifest.json', groups)
            print('OPTIMIZER_GROUPS '+json.dumps([{k:v for k,v in g.items() if k!='names'} for g in groups]), flush=True)
            bundle = AuditBundle(module.model, module.criterion)
            def loss_factory(cloned):
                if self.cfg['mode'] not in ('m0','m1'):
                    cloned.criterion.audit_effect = True
                    cloned.criterion.effect_proof = self.effect_proof
                    cloned.criterion.audit_probe=self.cfg.get('faithful_losses',False)
                return lambda scalar: scalar
            target = 'model.class_embed' if self.cfg['mode'] in ('m0','m1') else 'criterion.intervention'
            audit = self.audit_fn(model=bundle, dummy_input_fn=lambda:(samples,targets),
                new_param_keywords=self.cfg.get('preflight_keywords',['model.class_embed.weight']), target_module_name=target,
                loss_factory=loss_factory, optimizer=optimizer, lr_scheduler=sched,
                max_probe_updates=self.cfg.get('preflight_probe_updates',1),
                allowed_zero_grad_step1=self.cfg.get('allowed_zero_grad_step1',[]),
                is_control=self.cfg['mode'] in ('m0','m1'), is_loss_only=self.cfg['mode'] not in ('m0','m1'))
            if self.cfg['mode'] not in ('m0','m1'):
                assert self.effect_proof and all(v > 0 for v in self.effect_proof)
            audit['intervention_gradient_effect_norms'] = self.effect_proof
            audit['new_parameter_requirement'] = ('learned original loss gates: insertion, gradient and update audited'
                if self.cfg.get('criterion_parameters',False) and self.cfg['mode'] in ('mal','o2m')
                else 'not_applicable; stateless loss or head-row initialization')
            audit['training_parameter_anchor'] = 'model.class_embed.weight'
            audit['precision'] = 'fp32 isolated audit; fp16 actual training'
            write_json(self.output/'preflight_audit.json', audit)
            print('PREFLIGHT_PASSED '+json.dumps(audit), flush=True)
            # Count successful optimizer.step calls, rather than microbatches or skipped scaler steps.
            def after_step(*_):
                self.real_optimizer_steps += 1
            self.step_handle = optimizer.register_step_post_hook(after_step)
        finally:
            torch.set_rng_state(rng[0]); torch.cuda.set_rng_state_all(rng[1])
            random.setstate(rng[2]); np.random.set_state(rng[3])

    def on_train_epoch_end(self, trainer, module):
        record={'epoch':trainer.current_epoch+1,'actual_optimizer_steps':self.real_optimizer_steps}
        if hasattr(module.criterion,'intervention'):
            assert module.criterion.intervention.calls > 0
            record['intervention_calls'] = module.criterion.intervention.calls
        write_json(self.output/'execution_audit.json', record)
        print('ACTUAL_UPDATES '+json.dumps(record), flush=True)

    def on_train_end(self, trainer, module):
        assert self.real_optimizer_steps > 0, 'no successful optimizer steps'
        self.step_handle.remove()


def run(cfg, audit_fn=audit_model_integrity_and_convergence, input_resolver=resolve_inputs,
        initializer=load_author_state,criterion_installer=install_atomic_criterion,
        contract_tests=loss_contract_tests,configure_module=None,extra_callbacks=()):
    from rfdetr.config import RFDETRLargeConfig, TrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule
    import rfdetr.training as training
    output = Path('/kaggle/working') / cfg['slug']
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'frozen_plan.json', cfg)
    print('LOSS_CONTRACT_TESTS '+json.dumps(contract_tests()), flush=True)
    seed_everything(cfg.get('seed',42), workers=True)
    root, weights = input_resolver()
    mc = RFDETRLargeConfig(num_classes=12, pretrain_weights=None, resolution=704,
                          gradient_checkpointing=True, compile=False, cuda_graphs=False)
    tc = TrainConfig(dataset_dir=str(root), dataset_file='roboflow', output_dir=str(output),
        epochs=cfg.get('epochs',10), batch_size=1, grad_accum_steps=8, num_workers=2, pack_targets=False,
        lr=cfg.get('lr',5e-5), lr_encoder=cfg.get('lr_encoder',1e-5), lr_component_decay=0.7, lr_vit_layer_decay=0.8,
        weight_decay=1e-4, optimizer='adamw', lr_scheduler='cosine', lr_scheduler_kwargs={'min_factor':0.01},
        warmup_epochs=cfg.get('warmup_epochs',1.0), amp_dtype='fp16', seed=cfg.get('seed',42), multi_scale=False, scale_jitter=False,
        use_ema=True, eval_base_model=True, compute_val_loss=True, log_per_class_metrics=True,
        best_model_metric='map', early_stopping=False, progress_bar=None, train_log_on_step=True,
        class_names=CLASSES, run_test=False, save_dataset_grids=False, augmentation_backend='albumentations',
        aug_config={'HorizontalFlip':{'p':0.5}})
    # Suppress implicit DINO downloading; EVERY tensor is then loaded and verified from author COCO.
    import rfdetr.training.module_model as model_module
    original_builder = model_module.build_model_from_config
    model_module.build_model_from_config = build_without_backbone_download
    try:
        module = RFDETRModelModule(mc, tc)
    finally:
        model_module.build_model_from_config = original_builder
    init = initializer(module.model, weights, cfg['mode'])
    module.criterion = criterion_installer(module.criterion, cfg['mode'])
    if configure_module is not None:configure_module(module,cfg)
    write_json(output/'initialization_audit.json', init)
    write_json(output/'resolved_config.json', {'model':mc.model_dump(mode='json'),'train':tc.model_dump(mode='json')})
    data = RFDETRDataModule(mc, tc)
    # Existing head and backbone measured separately; Theta_new is empty by design.
    _, reporter, convergence = hook_standard_training_callbacks(log_interval=100,
        output_audit_path=str(output/'convergence_audit.json'), new_param_keyword=cfg.get('convergence_groups',{'head':'class_embed'}))
    trainer = training.build_trainer(tc, mc, accelerator='gpu', devices=1)
    integrity = IntegrityCallback(cfg, output, audit_fn)
    trainer.callbacks.insert(0, integrity)
    trainer.callbacks.extend(extra_callbacks)
    trainer.num_sanity_val_steps = 0
    trainer.fit(module, data)
    # Selection is frozen to the best EMA validation bbox mAP, never Test or last arbitrary file.
    assert len(reporter.history) == cfg.get('epochs',10), 'incomplete validation history'
    ema_scores = [r['ema_map']/100.0 for r in reporter.history]
    assert all(math.isfinite(v) for v in ema_scores), 'missing/nonfinite EMA validation score'
    from rfdetr.training.callbacks.best_model import BestModelCallback
    best_callback = next(c for c in trainer.callbacks if isinstance(c,BestModelCallback))
    assert math.isfinite(float(best_callback._best_ema)) and float(best_callback._best_ema) > 0
    assert abs(float(best_callback._best_ema)-max(ema_scores)) < 1e-6, 'EMA track/history mismatch'
    selected = output/'checkpoint_best_ema.pth'
    assert selected.is_file(), 'missing best EMA checkpoint; no fallback'
    destination = Path('/kaggle/working') / (cfg['slug']+'_best.pth')
    shutil.copy2(selected, destination)
    payload = torch.load(destination, map_location='cpu', weights_only=False)
    expected_epoch = max(range(cfg.get('epochs',10)), key=lambda i:ema_scores[i])
    assert payload.get('epoch') == expected_epoch, 'serialized EMA selection epoch mismatch'
    restored = build_without_backbone_download(mc, tc)
    restored.load_state_dict(payload['model'], strict=True)
    assert all(torch.equal(v.cpu(),payload['model'][n]) for n,v in restored.state_dict().items())
    # Serialized selected weights get their OWN displacement audit against the frozen author start.
    fresh = build_without_backbone_download(mc, tc)
    initializer(fresh, weights, cfg['mode'])
    initial = fresh.state_dict()
    selected_groups = {}
    for group, test in [('head',lambda n:'class_embed' in n),('backbone',lambda n:n.startswith('backbone.'))]:
        keys=[n for n,p in restored.named_parameters() if test(n)]
        norm=math.sqrt(sum(float(initial[n].float().norm())**2 for n in keys))
        delta=math.sqrt(sum(float((payload['model'][n].cpu().float()-initial[n].float()).norm())**2 for n in keys))
        selected_groups[group]={'initial_norm':norm,'delta_norm':delta,'r_change_percent':100*delta/(norm+1e-8)}
    final_audit=json.loads((output/'convergence_audit.json').read_text())
    if cfg.get('strict_project_convergence',False):
        for name,group in final_audit['history'][-1]['groups'].items():
            if not 2 <= group['r_change_percent'] <= 40:
                final_audit['accepted']=False
                final_audit['reasons'].append(name+'_strict_project_r_change_outside_2_40_percent')
    selected_accepted=all(2 <= g['r_change_percent'] <= 40 for g in selected_groups.values())
    final_audit['selected_checkpoint']={'file':destination.name,'sha256':sha(destination),
        'source':'best_EMA_validation_bbox_map','epoch':payload.get('epoch'),
        'strict_reload_tensor_parity':True,'groups':selected_groups,'accepted':selected_accepted}
    final_audit['accepted']=bool(final_audit['accepted'] and selected_accepted)
    if not selected_accepted:
        final_audit['reasons'].append('selected_checkpoint_r_change_outside_2_40_percent')
    final_audit['theta_new']='empty: no new trainable parameters'
    write_json(output/'convergence_audit.json',final_audit)
    shutil.copy2(output/'convergence_audit.json','/kaggle/working/convergence_audit.json')
    write_json(output/'validation_history.json',reporter.history)
    write_json('/kaggle/working/run_summary.json',{'mode':cfg['mode'],'checkpoint':str(destination),
        'checkpoint_sha256':sha(destination),'actual_optimizer_steps':integrity.real_optimizer_steps,
        'accepted':final_audit['accepted'],'test_evaluated':False,'author_sha256':AUTHOR_SHA256})
    print(f'TRAINING_FINISHED checkpoint={destination} accepted={final_audit["accepted"]} TEST_NOT_EVALUATED',flush=True)
