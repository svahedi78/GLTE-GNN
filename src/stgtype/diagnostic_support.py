from torch.utils.data import DataLoader
from .runtime import load_model,registry
from .evidence_model import EvidenceCollator
from .io import ROOT
def load_candidate(path):
 key=next(k for k,m in registry()['models'].items() if ROOT/m['file']==path)
 model,cfg,meta=load_model(key,'cpu');return model,cfg,EvidenceCollator
def inference_loader(cache,cfg,C):
 import torch
 return DataLoader(range(len(cache)),batch_size=cfg.batch_size,shuffle=False,num_workers=1,collate_fn=C(cache),persistent_workers=True,generator=torch.Generator().manual_seed(cfg.seed+107))
