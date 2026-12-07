"""Type-evidence messages inside anonymous incidence/temporal neural graphs.

Every historical evidence vector is predicted from that event's own measured
flow fields. Annotation labels are not a forward argument or a message value.
"""
import numpy as np
import torch
from torch import nn
from numba import njit
from .model import SequenceTopologyGNN
from .event import EventEvidenceEncoder
from .fast_batch import FastCollator


@njit(cache=True, nogil=True)
def past_evidence_indices(indices, nodeptr, event_ids, src, dst):
    position=np.zeros((len(indices),4,32),dtype=np.int64)
    mask=np.zeros((len(indices),4,32),dtype=np.float32)
    offset=0
    for row in range(len(indices)):
        query=indices[row];a=nodeptr[query];z=nodeptr[query+1]
        for side in range(2):
            host=src[query] if side==0 else dst[query]
            count=0
            for j in range(z-2,a-1,-1):
                event=event_ids[j]
                if src[event]!=host and dst[event]!=host:continue
                for scale in range(2):
                    limit=8 if scale==0 else 32;group=scale*2+side
                    if count<limit:position[row,group,count]=offset+j-a;mask[row,group,count]=1.
                count+=1
                if count==32:break
        offset+=z-a
    return position,mask


class EvidenceCollator(FastCollator):
    def __call__(self,indices):
        b=super().__call__(indices);c=self.cache;o=self.obs
        index,mask=past_evidence_indices(np.asarray(indices,dtype=np.int64),c.nodeptr,c.event_ids,o.src,o.dst)
        b.update(evidence_index=torch.from_numpy(index),evidence_mask=torch.from_numpy(mask))
        return b


class EvidenceMessageGNN(nn.Module):
    def __init__(self,features=81,classes=9,width=32,heads=4,dropout=.1):
        super().__init__();self.features,self.classes=features,classes
        self.event=EventEvidenceEncoder(features,classes)
        # The 9 extra fields are internal learned evidence, not new raw inputs.
        self.graph=SequenceTopologyGNN(features+classes,classes,width,heads,dropout)
        self.correction=nn.Sequential(nn.Linear(width+features+classes+4*(2*classes+1),128),nn.LayerNorm(128),
            nn.GELU(),nn.Dropout(.1),nn.Linear(128,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,classes))
        nn.init.zeros_(self.correction[-1].weight);nn.init.zeros_(self.correction[-1].bias)

    def load_original_graph(self,original):
        state=self.graph.state_dict()
        for name,value in original.items():
            if name=='embedding.0.weight':
                state[name].zero_();state[name][:,:self.features]=value
            elif name.startswith('reconstruction.'):
                # Unused pretraining decoder cannot consume/produce posterior labels.
                continue
            else:
                if state[name].shape!=value.shape:raise ValueError('Parent architecture changed: '+name)
                state[name]=value
        self.graph.load_state_dict(state)

    def evidence(self,b):
        unique=self.event(b['unique_x']);event_logits=unique.index_select(0,b['event_to_unique'])
        probability=event_logits.softmax(-1)
        selected=probability.index_select(0,b['evidence_index'].flatten()).reshape(*b['evidence_index'].shape,self.classes)
        mask=b['evidence_mask'][...,None];count=mask.sum(2).clamp_min(1.)
        mean=(selected*mask).sum(2)/count
        variance=((selected-mean[:,:,None]).square()*mask).sum(2)/count
        std=(variance+1e-8).sqrt()*(b['evidence_mask'].sum(2,keepdim=True)>0)
        limits=probability.new_tensor([8.,8.,32.,32.])[None,:,None]
        moments=torch.cat((mean,std,b['evidence_mask'].sum(2,keepdim=True)/limits),-1).flatten(1)
        return unique,event_logits,probability,moments

    def from_encoded(self,z,query_x,query_logits,moments,base_logits=None):
        base=self.graph.classifier(z) if base_logits is None else base_logits
        features=torch.cat((z,query_x/20,query_logits.softmax(-1),moments),-1)
        return {'logits':base+self.correction(features),'binary':self.graph.binary(z).squeeze(-1),
            'event_logits':query_logits}

    def forward(self,b):
        unique,event_logits,probability,moments=self.evidence(b)
        augmented=dict(b,unique_x=torch.cat((b['unique_x'],unique.softmax(-1)),-1),
            x=torch.cat((b['x'],probability),-1))
        z=self.graph.encode(augmented)
        return self.from_encoded(z,b['x'].index_select(0,b['query']),event_logits.index_select(0,b['query']),moments)
