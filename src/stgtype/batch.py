"""Disjoint sparse graph batches; no batch-shared host state."""
import numpy as np
import torch


class Collator:
    def __init__(self,cache,line_graph=False,topology_control=False,temporal_control=False):
        self.cache,self.obs=cache,cache.obs
        self.line_graph=line_graph;self.topology_control=topology_control;self.temporal_control=temporal_control

    def __call__(self,indices):
        o=self.obs;store={k:[] for k in ['event_ids','event_graph','query','source','destination','inc_event','inc_host','inc_role',
            'temporal_send','temporal_recv','temporal_role','temporal_age','comm_src','comm_dst','comm_event','line_send','line_recv']}
        noff=0;hoff=0
        for group,i in enumerate(indices):
            ids,a,b,r=self.cache.one(int(i));ids=np.asarray(ids);n=len(ids)
            sources=o.src[ids].copy();targets=o.dst[ids].copy()
            if self.topology_control and n>2:
                # Deterministic within-query destination permutation. It preserves
                # the observed event set/time/features and the target query pair.
                sources[:-1]=np.roll(sources[:-1],1);targets[:-1]=np.roll(targets[:-1],2)
            hosts,inv=np.unique(np.concatenate([sources,targets]),return_inverse=True)
            src,dst=inv[:n],inv[n:];selfloop=src==dst
            ev=np.arange(n-1);other=ev[~selfloop[:-1]]
            store['inc_event'].append(np.concatenate([ev,other])+noff)
            store['inc_host'].append(np.concatenate([src[:-1],dst[other]])+hoff)
            store['inc_role'].append(np.concatenate([np.where(selfloop[:-1],2,0),np.ones(len(other),dtype=int)]))
            store['source'].append(np.array([src[-1]+hoff]));store['destination'].append(np.array([dst[-1]+hoff]))
            store['query'].append(np.array([noff+n-1]));store['event_ids'].append(ids)
            store['event_graph'].append(np.full(n,group))
            # The temporal control permutes predecessor VALUES inside this query
            # while retaining the legal temporal edge endpoints/cutoffs. The
            # resulting control is not passed off as a chronological graph.
            store['temporal_send'].append(a.astype(np.int64)+noff);store['temporal_recv'].append(b.astype(np.int64)+noff)
            store['temporal_role'].append(r.astype(np.int64))
            age=np.log1p(np.maximum(o.times[ids[b]]-o.times[ids[a]],0)).astype(np.float32)
            store['temporal_age'].append(age)
            all_e=np.arange(n);reverse=all_e[~selfloop]
            store['comm_src'].append(np.concatenate([src,dst[reverse]])+hoff)
            store['comm_dst'].append(np.concatenate([dst,src[reverse]])+hoff)
            store['comm_event'].append(np.concatenate([all_e,reverse])+noff)
            if self.line_graph:
                adjacent=((src[:,None]==src)|(src[:,None]==dst)|(dst[:,None]==src)|(dst[:,None]==dst))
                recv,send=np.nonzero(adjacent)
                store['line_send'].append(send+noff);store['line_recv'].append(recv+noff)
            noff+=n;hoff+=len(hosts)
        packed={}
        for name,parts in store.items():
            value=np.concatenate(parts) if parts else np.empty(0,dtype=np.int64)
            packed[name]=torch.from_numpy(value.astype(np.float32 if name=='temporal_age' else np.int64,copy=False))
        ids=packed.pop('event_ids').numpy()
        packed['x']=torch.from_numpy(np.array(o.x[ids],copy=True))
        packed['observed']=torch.from_numpy(np.array(o.observed[ids],copy=True))
        packed['protocol']=torch.from_numpy(np.array(o.protocol[ids],copy=True))
        packed['y']=torch.from_numpy(np.array(o.y[np.array(indices,dtype=int)],copy=True))
        packed['row_ids']=torch.from_numpy(np.array(o.ids[np.array(indices,dtype=int)],copy=True))
        packed['host_count']=hoff
        if self.temporal_control:
            permutation=np.arange(len(ids))
            for graph in range(len(indices)):
                selection=np.flatnonzero(packed['event_graph'].numpy()==graph)[:-1]
                permutation[selection]=np.roll(selection,1)
            packed['temporal_permutation']=torch.from_numpy(permutation)
        readout_dependencies(packed)
        shared_temporal_states(packed,ids,packed['x'].numpy())
        if self.line_graph:dense_line_batch(packed)
        return packed


def dense_line_batch(packed):
    ends=packed['query'].numpy()+1;starts=np.r_[0,ends[:-1]];lengths=ends-starts;width=int(lengths.max());batch=len(ends)
    index=starts[:,None]+np.arange(width)[None,:];valid=np.arange(width)[None,:]<lengths[:,None];index[~valid]=0
    mask=np.zeros((batch,width,width),dtype=bool)
    sender=packed['line_send'].numpy();receiver=packed['line_recv'].numpy();group=packed['event_graph'].numpy()[receiver]
    mask[group,receiver-starts[group],sender-starts[group]]=True
    # Padded rows attend only themselves; valid rows never receive padding.
    g,n=np.nonzero(~valid);mask[g,n,n]=True
    for name,value in {'line_dense_index':index,'line_dense_mask':mask,'line_dense_query':lengths-1}.items():packed[name]=torch.from_numpy(value)


def readout_dependencies(packed):
    """Exact two-round ancestor pruning; deletes no path reaching a query."""
    q=packed['query'].numpy();sender=packed['temporal_send'].numpy();receiver=packed['temporal_recv'].numpy()
    n=len(packed['x']);query_map=np.full(n,-1,dtype=np.int64);query_map[q]=np.arange(len(q))
    root_edges=query_map[receiver]>=0
    required=np.unique(np.concatenate([q,sender[root_edges]]))
    mapping=np.full(n,-1,dtype=np.int64);mapping[required]=np.arange(len(required));first_edges=mapping[receiver]>=0
    values={'temporal_required':required,'temporal_first_send':sender[first_edges],
        'temporal_first_recv':mapping[receiver[first_edges]],'temporal_first_role':packed['temporal_role'].numpy()[first_edges],
        'temporal_first_age':packed['temporal_age'].numpy()[first_edges],
        'temporal_root_send':mapping[sender[root_edges]],'temporal_root_recv':query_map[receiver[root_edges]],
        'temporal_root_role':packed['temporal_role'].numpy()[root_edges],'temporal_root_age':packed['temporal_age'].numpy()[root_edges],
        'temporal_root_state':mapping[q]}
    roots=np.unique(np.concatenate([packed['source'].numpy(),packed['destination'].numpy()]))
    hostmap=np.full(packed['host_count'],-1,dtype=np.int64);hostmap[roots]=np.arange(len(roots))
    chosen=hostmap[packed['inc_host'].numpy()]>=0
    values.update(spatial_roots=roots,spatial_root_send=packed['inc_event'].numpy()[chosen],
        spatial_root_recv=hostmap[packed['inc_host'].numpy()[chosen]],spatial_root_role=packed['inc_role'].numpy()[chosen],
        spatial_source=hostmap[packed['source'].numpy()],spatial_destination=hostmap[packed['destination'].numpy()])
    for name,value in values.items():packed[name]=torch.from_numpy(value.copy())


def shared_temporal_states(packed,ids,features):
    """Share only exactly identical two-hop subcomputations within a batch.

    Keys contain complete source identities and relation roles, not approximate
    hashes, labels, or features of an unavailable event. Pretraining bypasses the
    shared path because a query mask differs from its unmasked historical copy.
    """
    unique,inverse=np.unique(ids,return_inverse=True)
    first=np.unique(ids,return_index=True)[1]
    packed['unique_x']=torch.from_numpy(np.array(features[first],copy=True))
    packed['event_to_unique']=torch.from_numpy(inverse)
    if 'temporal_permutation' in packed:return
    receivers=packed['temporal_first_recv'].numpy();senders=packed['temporal_first_send'].numpy();roles=packed['temporal_first_role'].numpy()
    required=packed['temporal_required'].numpy();count=np.bincount(receivers,minlength=len(required));width=int(count.max(initial=0))
    order=np.argsort(receivers,kind='stable');offset=np.r_[0,np.cumsum(count)[:-1]];column=np.arange(len(order))-np.repeat(offset,count)
    keys=np.full((len(required),1+2*width),-1,dtype=np.int64);keys[:,0]=ids[required]
    keys[receivers[order],1+2*column]=ids[senders[order]];keys[receivers[order],2+2*column]=roles[order]
    _,representatives,mapping=np.unique(keys,axis=0,return_index=True,return_inverse=True)
    remap=np.full(len(required),-1,dtype=np.int64);remap[representatives]=np.arange(len(representatives));choose=remap[receivers]>=0
    for name,value in {'shared_required':required[representatives],'shared_first_send':senders[choose],
        'shared_first_recv':remap[receivers[choose]],'shared_first_role':roles[choose],
        'shared_first_age':packed['temporal_first_age'].numpy()[choose],
        'shared_root_send':mapping[packed['temporal_root_send'].numpy()],
        'shared_root_state':mapping[packed['temporal_root_state'].numpy()]}.items():packed[name]=torch.from_numpy(value.copy())


def device_batch(batch,device):
    return {k:v.to(device,non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
