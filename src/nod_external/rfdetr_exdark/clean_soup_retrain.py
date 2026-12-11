"""Clean-validation retraining lineage for the four historical Soup Quad members."""
from __future__ import annotations
import hashlib,json,math,os,shutil,urllib.request
from pathlib import Path
import torch
from . import atomic_relaunch as base

EXCLUDED_VALID=['2015_06550.jpg','2015_04079.jpg','2015_04082.jpg','2015_04798.png','2015_07203.jpg']
TRAIN_COUNTS=[463,530,654,333,1238,311,1138,864,335,490,3271,754]

def prepare_clean_data(cfg):
    original,author=base.resolve_inputs()
    clean=Path('/kaggle/working/clean_exdark');clean.mkdir(exist_ok=True)
    ann=json.loads((original/'valid/_annotations.coco.json').read_text())
    excluded_ids={im['id'] for im in ann['images'] if im['file_name'] in EXCLUDED_VALID}
    assert len(excluded_ids)==5
    ann['images']=[im for im in ann['images'] if im['id'] not in excluded_ids]
    ann['annotations']=[a for a in ann['annotations'] if a['image_id'] not in excluded_ids]
    assert len(ann['images'])==1795
    for split in ('train','valid'):
        dest=clean/split;dest.mkdir(exist_ok=True)
        src=json.loads((original/split/'_annotations.coco.json').read_text()) if split=='train' else ann
        for im in src['images']:
            p=dest/im['file_name'];p.parent.mkdir(parents=True,exist_ok=True)
            if not p.exists():p.symlink_to(original/split/im['file_name'])
        (dest/'_annotations.coco.json').write_text(json.dumps(src,separators=(',',':'),ensure_ascii=False)+'\n',encoding='utf-8')
    # Pixel-level exact duplicate check uses the fixed image manifest only; no Test labels/metrics.
    manifest=cfg['pixel_manifest'];observed={}
    for split in ('train','valid','test'):
        selected=[]
        for item in manifest[split]:
            if split=='valid' and item['file_name'] in EXCLUDED_VALID:continue
            path=original/split/item['file_name']
            digest=base.sha(path)
            assert digest==item['sha256'],f'image bytes changed: {split}/{item["file_name"]}'
            if digest in observed and observed[digest]!=split:
                raise RuntimeError('cross-split duplicate remains after fixed exclusion')
            observed[digest]=split;selected.append(item['file_name'])
        assert len(selected)=={'train':3000,'valid':1795,'test':2563}[split]
    base.write_json('/kaggle/working/data_integrity.json',{'train':3000,'valid':1795,'test_unchanged':2563,
        'excluded_valid':EXCLUDED_VALID,'exact_cross_split_disjoint':True,
        'limitations':['exact bytes only; near duplicates not ruled out','Test historically exposed'],
        'clean_valid_sha256':base.sha(clean/'valid/_annotations.coco.json')})
    if cfg['mode']=='m1':return clean,author
    parent=cfg['parent']
    target=Path('/kaggle/working/fresh_sht_parent.pth')
    with urllib.request.urlopen(parent['download_url'],timeout=180) as r:target.write_bytes(r.read())
    assert base.sha(target)==parent['sha256']
    return clean,target

def initialize(model,path,mode):
    if mode=='m1':
        info=base.load_author_state(model,path,'m1')
        # Preserve the actual historical SHT initialization: semantic rows plus alpha=.10 train priors.
        with torch.no_grad():
            for name,param in model.named_parameters():
                if 'class_embed' in name and name.endswith('.bias'):
                    for i,count in enumerate(TRAIN_COUNTS):param[i]-=.10*math.log((count/sum(TRAIN_COUNTS))*12)
        info['prior_bias_calibration']=True;info['prior_alpha']=.10
        return info
    payload=torch.load(path,map_location='cpu',weights_only=False)
    state=payload['model'];model.load_state_dict(state,strict=True)
    assert all(torch.equal(v.cpu(),state[k].cpu()) for k,v in model.state_dict().items())
    return {'initialization':'fresh_clean_SHT_selected_EMA','sha256':base.sha(path),
        'all_initial_tensors_verified':True,'trainable_new_parameters':0,'prior_bias_calibration':'inherited'}

def run(cfg,audit_fn):
    assert cfg['strict_project_convergence']
    return base.run(cfg,audit_fn=audit_fn,input_resolver=lambda:prepare_clean_data(cfg),initializer=initialize)
