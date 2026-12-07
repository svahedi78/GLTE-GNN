"""Trainable spatial/temporal message passing and cross-view neural readout."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def segment_sum(value,index,size):
    return value.new_zeros((size,)+value.shape[1:]).index_add_(0,index,value)


def segment_mean(value,index,size):
    total=segment_sum(value,index,size)
    count=segment_sum(value.new_ones((len(index),1)),index,size)
    return total/count.clamp_min(1)



def edge_softmax(score,receiver,size):
    # No padding or all-masked rows: empty neighborhoods produce exactly zero.
    idx=receiver[:,None].expand_as(score)
    maximum=score.new_full((size,score.shape[1]),-torch.inf)
    maximum.scatter_reduce_(0,idx,score.detach(),reduce='amax',include_self=True)
    numerator=(score-maximum.index_select(0,receiver)).exp()
    denominator=segment_sum(numerator,receiver,size)
    return numerator/denominator.index_select(0,receiver).clamp_min(1e-12)


class GraphAttention(nn.Module):
    def __init__(self,width,heads,relations,dropout,time=False,uniform=False):
        super().__init__();self.width,self.heads=width,heads;self.depth=width//heads
        self.q=nn.Linear(width,width,bias=False);self.k=nn.Linear(width,width,bias=False);self.v=nn.Linear(width,width,bias=False)
        self.role_scale=nn.Parameter(torch.ones(relations,heads,self.depth))
        self.role_key=nn.Embedding(relations,width);self.role_value=nn.Embedding(relations,width)
        self.role_bias=nn.Embedding(relations,heads)
        self.time=nn.Sequential(nn.Linear(1,width),nn.GELU(),nn.Linear(width,width)) if time else None
        self.output=nn.Linear(width,width);self.drop=nn.Dropout(dropout);self.uniform=uniform
        self.norm=nn.LayerNorm(width);self.post=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Dropout(dropout),nn.Linear(2*width,width))

    def forward(self,send_state,receive_state,sender,receiver,roles,age=None):
        size=len(receive_state)
        if len(sender):
            basis=F.one_hot(roles,num_classes=self.role_key.num_embeddings).to(send_state.dtype)
            k=self.k(send_state).index_select(0,sender)+basis@self.role_key.weight
            v=self.v(send_state).index_select(0,sender)+basis@self.role_value.weight
            if self.time is not None:
                t=self.time(age[:,None]);k=k+t;v=v+t
            k=k.view(-1,self.heads,self.depth)*(basis@self.role_scale.reshape(self.role_key.num_embeddings,-1)).view(-1,self.heads,self.depth)
            q=self.q(receive_state).index_select(0,receiver).view(-1,self.heads,self.depth)
            scores=(k*q).sum(-1)/math.sqrt(self.depth)+basis@self.role_bias.weight
            if self.uniform:scores=scores*0
            alpha=self.drop(edge_softmax(scores,receiver,size))
            pooled=segment_sum(alpha[:,:,None]*v.view(-1,self.heads,self.depth),receiver,size).reshape(size,self.width)
            active=segment_sum(pooled.new_ones((len(receiver),1)),receiver,size)>0
            message=self.output(pooled)*active
        else:message=torch.zeros_like(receive_state)
        h=self.norm(receive_state+self.drop(message))
        return self.post(h+self.drop(self.ff(h)))


class SpatialEncoder(nn.Module):
    def __init__(self,width,heads,dropout,uniform=False):
        super().__init__();self.host_token=nn.Parameter(torch.zeros(1,width))
        self.to_host=nn.ModuleList([GraphAttention(width,heads,3,dropout,uniform=uniform) for _ in range(2)])
        # Endpoint readout uses the second host update. Its subsequent event
        # update has no consumer and is algebraically dead, so it is omitted.
        self.to_event=nn.ModuleList([GraphAttention(width,heads,3,dropout,uniform=uniform)])

    def forward(self,event,b):
        host=self.host_token.expand(b['host_count'],-1)
        if 'spatial_roots' in b:
            host=self.to_host[0](event,host,b['inc_event'],b['inc_host'],b['inc_role'])
            event=self.to_event[0](host,event,b['inc_host'],b['inc_event'],b['inc_role'])
            host=self.to_host[1](event,host.index_select(0,b['spatial_roots']),b['spatial_root_send'],b['spatial_root_recv'],b['spatial_root_role'])
            return host.index_select(0,b['spatial_source']),host.index_select(0,b['spatial_destination'])
        for depth,h in enumerate(self.to_host):
            host=h(event,host,b['inc_event'],b['inc_host'],b['inc_role'])
            if depth<len(self.to_event):
                event=self.to_event[depth](host,event,b['inc_host'],b['inc_event'],b['inc_role'])
        return host.index_select(0,b['source']),host.index_select(0,b['destination'])


class TemporalEncoder(nn.Module):
    def __init__(self,width,heads,dropout,uniform=False,time=True):
        super().__init__();self.layers=nn.ModuleList([GraphAttention(width,heads,6,dropout,time=time,uniform=uniform) for _ in range(2)])

    def forward(self,event,b):
        if 'temporal_permutation' in b:event=event.index_select(0,b['temporal_permutation'])
        if 'temporal_required' in b:
            if b.get('reuse_temporal',False) and 'shared_required' in b:
                state=self.layers[0](event,event.index_select(0,b['shared_required']),b['shared_first_send'],b['shared_first_recv'],b['shared_first_role'],b['shared_first_age'])
                return self.layers[1](state,state.index_select(0,b['shared_root_state']),b['shared_root_send'],b['temporal_root_recv'],b['temporal_root_role'],b['temporal_root_age'])
            state=self.layers[0](event,event.index_select(0,b['temporal_required']),b['temporal_first_send'],b['temporal_first_recv'],b['temporal_first_role'],b['temporal_first_age'])
            return self.layers[1](state,state.index_select(0,b['temporal_root_state']),b['temporal_root_send'],b['temporal_root_recv'],b['temporal_root_role'],b['temporal_root_age'])
        for layer in self.layers:
            event=layer(event,event,b['temporal_send'],b['temporal_recv'],b['temporal_role'],b['temporal_age'])
        return event.index_select(0,b['query'])


class SequenceTopologyGNN(nn.Module):
    def __init__(self,features,classes,width=64,heads=4,dropout=.1,variant='full'):
        super().__init__();self.variant=variant;self.width=width
        if width%heads:raise ValueError('Graph width must be divisible by head count')
        self.embedding=nn.Sequential(nn.Linear(features,width),nn.LayerNorm(width),nn.GELU(),nn.Dropout(dropout),nn.Linear(width,width))
        if variant!='no_spatial':self.spatial=SpatialEncoder(width,heads,dropout,variant=='uniform_spatial')
        if variant!='no_temporal':self.temporal=TemporalEncoder(width,heads,dropout,variant=='uniform_temporal',variant!='no_time')
        self.view_role=nn.Parameter(torch.zeros(3,width))
        if variant=='concat':self.fusion=nn.Sequential(nn.Linear(4*width,width),nn.GELU(),nn.Linear(width,width))
        else:self.fusion=nn.MultiheadAttention(width,heads,dropout=dropout,batch_first=True)
        self.fusion_norm=nn.LayerNorm(width);self.fusion_post=nn.LayerNorm(width)
        self.fusion_ff=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Dropout(dropout),nn.Linear(2*width,width))
        self.classifier=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Dropout(dropout),nn.Linear(width,classes))
        self.binary=nn.Linear(width,1)
        self.reconstruction=nn.Linear(width,features);self.protocol_reconstruction=nn.Linear(width,5)
        self.pretraining=False

    def encode(self,b):
        reuse=not self.pretraining and 'event_to_unique' in b
        if reuse:event=self.embedding(b['unique_x']).index_select(0,b['event_to_unique'])
        else:event=self.embedding(b['x'])
        b=dict(b,reuse_temporal=reuse)
        query=event.index_select(0,b['query'])
        source,destination=self.spatial(event,b) if hasattr(self,'spatial') else (torch.zeros_like(query),torch.zeros_like(query))
        temporal=self.temporal(event,b) if hasattr(self,'temporal') else torch.zeros_like(query)
        tokens=torch.stack([source,destination,temporal],1)+self.view_role
        if self.variant=='concat':context=self.fusion(torch.cat([query,source,destination,temporal],-1))
        else:context,_=self.fusion(query[:,None],tokens,tokens,need_weights=False);context=context[:,0]
        z=self.fusion_norm(query+context)
        return self.fusion_post(z+self.fusion_ff(z))

    def forward(self,b):
        z=self.encode(b)
        result={'logits':self.classifier(z),'binary':self.binary(z).squeeze(-1)}
        if self.pretraining:result.update(reconstruction=self.reconstruction(z),protocol_reconstruction=self.protocol_reconstruction(z))
        return result
