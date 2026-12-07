"""Portable frozen-checkpoint inference for every reported model and control."""
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from torch.utils.data import DataLoader
from .io import ROOT,read,save,sha
from .data import Observations
from .graph import GraphConfig,prepare_graph
from .train import TrainConfig,seed_all,make_model
from .evidence_model import EvidenceMessageGNN,EvidenceCollator
from .fast_batch import FastCollator
from .batch import device_batch
from .metrics import evaluate


def registry():return read(ROOT/'artifacts/registry.json')


def load_model(key,device='cpu',checkpoint=None):
    meta=registry()['models'][key];path=Path(checkpoint) if checkpoint else ROOT/meta['file']
    if checkpoint is None and sha(path)!=meta['sha256']:raise ValueError('Checkpoint digest mismatch')
    cfg=replace(TrainConfig(**meta['config']),device=device,workers=1,threads=2)
    seed_all(cfg.seed);torch.set_num_threads(2)
    model=EvidenceMessageGNN(len(meta['features']),len(meta['classes']),cfg.width,cfg.heads,cfg.dropout) if meta['model_type']=='selected' else make_model(cfg,len(meta['features']),len(meta['classes']))
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model']);model.to(device);model.eval()
    return model,cfg,meta


def infer(entry,prepared_root=None,device='recorded',output=None,checkpoint=None):
    meta=registry()['models'][entry['model_key']]
    if device=='recorded':device=meta.get('evaluation_device',meta['config']['device'])
    if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('Recorded GPU mode requires CUDA; use --device cpu for CPU replay')
    model,cfg,meta=load_model(entry['model_key'],device,checkpoint)
    obs=Observations(Path(prepared_root or ROOT/'data/prepared')/entry['dataset']/'test')
    cache=prepare_graph(obs,GraphConfig(**entry.get('graph_config',{})))
    if meta['model_type']=='selected':collate=EvidenceCollator(cache)
    else:collate=FastCollator(cache,line_graph=cfg.model=='eresgat_adapted',topology_control=cfg.variant=='topology_control',temporal_control=cfg.variant=='temporal_control',proposal=cfg.model=='proposed')
    loader=DataLoader(range(len(cache)),batch_size=cfg.batch_size,shuffle=False,num_workers=1,collate_fn=collate,persistent_workers=True,generator=torch.Generator().manual_seed(cfg.seed+107))
    pieces=[]
    with torch.inference_mode():
        for raw in loader:pieces.append(model(device_batch(raw,device))['logits'].softmax(-1).cpu().numpy())
    probability=np.concatenate(pieces);metric,classes,cm=evaluate(obs.y,probability,obs.classes)
    reference=ROOT/'results/paper/source_data/predictions'/(entry['id']+'.npz')
    with np.load(reference) as expected:
        np.testing.assert_array_equal(obs.ids,expected['row_ids']);np.testing.assert_array_equal(obs.y,expected['y'])
        delta=float(np.max(np.abs(probability-expected['probability'])));same=bool(np.array_equal(probability.argmax(1),expected['probability'].argmax(1)))
    check={'id':entry['id'],'probability_max_abs_difference':delta,'same_native_predictions':same,'accuracy':metric['accuracy'],'weighted_f1':metric['weighted_f1'],'rows':len(obs),'device':device,'published_checkpoint':checkpoint is None}
    if output:
        out=Path(output)/entry['id'];out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'predictions.npz',y=obs.y,probability=probability,row_ids=obs.ids,class_names=np.array(obs.classes));save(out/'metrics.json',metric);save(out/'replay_check.json',check)
    return check
