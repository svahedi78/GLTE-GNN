"""Canonical native multiclass observations; no experiment-specific paths."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .io import sha,read,save

def feature_families(names):
    groups = {}
    for i, name in enumerate(names):
        n = name.removeprefix('unsw_')
        if n.startswith('protocol_'): family='protocol'
        elif any(w in n for w in ['duration','iat','active','idle','jit','intpkt','rtt','synack','ackdat']): family='timing'
        elif 'flag' in n or n in ['fwd_psh_flags','bwd_psh_flags','fwd_urg_flags','bwd_urg_flags']: family='flags'
        elif any(w in n for w in ['win','ttl','min_seg']): family='transport'
        elif n=='trans_depth': family='application_count'
        else: family='volume_length_rate'
        groups.setdefault(family,[]).append(i)
    return groups

@dataclass
class Observations:
    folder: Path
    verify: bool=True

    def __post_init__(self):
        self.folder=Path(self.folder);self.meta=read(self.folder/'manifest.json')
        for name,item in self.meta['files'].items():
            p=self.folder/(name+'.npy')
            if self.verify and sha(p)!=item['sha256']: raise ValueError('Observation digest mismatch: '+str(p))
            setattr(self,name,np.load(p,mmap_mode='r',allow_pickle=False))
        self.classes=self.meta['classes'];self.features=self.meta['feature_names'];self.epsilon=self.meta['uncertainty_seconds']
        if len(self.classes) not in [9,10] or not self.meta['all_native_classes_present']: raise ValueError('Native taxonomy gate failed')
        if np.any(np.diff(self.times)<0): raise ValueError('Observations are not chronologically ordered')

    def __len__(self): return len(self.y)
