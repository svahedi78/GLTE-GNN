"""Compiled packing of the same private graphs; no learned or target sampling."""
import numpy as np
import torch
from numba import njit
from .batch import readout_dependencies,shared_temporal_states


@njit(cache=True,nogil=True)
def pack(indices,nodeptr,edgeptr,event_ids,send,recv,roles,raw_src,raw_dst,times,line,rewire,reorder):
    batch=len(indices);nodes=0;edges=0;width=1
    for i in indices:
        n=nodeptr[i+1]-nodeptr[i];nodes+=n;edges+=edgeptr[i+1]-edgeptr[i]
        if line:width=max(width,n)
    ids=np.empty(nodes,np.int64);groups=np.empty(nodes,np.int64);permutation=np.arange(nodes)
    query=np.empty(batch,np.int64);source=np.empty(batch,np.int64);destination=np.empty(batch,np.int64)
    inc_event=np.empty(2*nodes,np.int64);inc_host=np.empty(2*nodes,np.int64);inc_role=np.empty(2*nodes,np.int64)
    comm_src=np.empty(2*nodes,np.int64);comm_dst=np.empty(2*nodes,np.int64);comm_event=np.empty(2*nodes,np.int64)
    ts=np.empty(edges,np.int64);tr=np.empty(edges,np.int64);rr=np.empty(edges,np.int64);age=np.empty(edges,np.float32)
    dense_index=np.zeros((batch,width),np.int64);dense_mask=np.zeros((batch,width,width),np.bool_);dense_query=np.empty(batch,np.int64)
    noff=0;hoff=0;ni=0;nc=0;ne=0
    for g in range(batch):
        i=indices[g];events=event_ids[nodeptr[i]:nodeptr[i+1]];n=len(events)
        src=raw_src[events].copy();dst=raw_dst[events].copy()
        if rewire and n>2:src[:-1]=np.roll(src[:-1],1);dst[:-1]=np.roll(dst[:-1],2)
        hosts=np.unique(np.concatenate((src,dst)));s=np.searchsorted(hosts,src);d=np.searchsorted(hosts,dst)
        source[g]=s[-1]+hoff;destination[g]=d[-1]+hoff;query[g]=noff+n-1;dense_query[g]=n-1
        for j in range(n):
            ids[noff+j]=events[j];groups[noff+j]=g
            if reorder and j<n-1:permutation[noff+j]=noff+(j-1)%(n-1)
        for j in range(n-1):
            inc_event[ni]=noff+j;inc_host[ni]=hoff+s[j];inc_role[ni]=2 if s[j]==d[j] else 0;ni+=1
        for j in range(n-1):
            if s[j]!=d[j]:inc_event[ni]=noff+j;inc_host[ni]=hoff+d[j];inc_role[ni]=1;ni+=1
        for j in range(n):
            comm_src[nc]=hoff+s[j];comm_dst[nc]=hoff+d[j];comm_event[nc]=noff+j;nc+=1
        for j in range(n):
            if s[j]!=d[j]:comm_src[nc]=hoff+d[j];comm_dst[nc]=hoff+s[j];comm_event[nc]=noff+j;nc+=1
        for k in range(edgeptr[i],edgeptr[i+1]):
            a=int(send[k]);b=int(recv[k]);ts[ne]=noff+a;tr[ne]=noff+b;rr[ne]=roles[k]
            age[ne]=np.log1p(max(times[events[b]]-times[events[a]],0.));ne+=1
        if line:
            for a in range(width):
                if a<n:
                    dense_index[g,a]=noff+a
                    for b in range(n):dense_mask[g,a,b]=(s[a]==s[b] or s[a]==d[b] or d[a]==s[b] or d[a]==d[b])
                else:dense_mask[g,a,a]=True
        noff+=n;hoff+=len(hosts)
    return ids,groups,query,source,destination,inc_event[:ni],inc_host[:ni],inc_role[:ni],ts,tr,rr,age,comm_src[:nc],comm_dst[:nc],comm_event[:nc],permutation,hoff,dense_index,dense_mask,dense_query


class FastCollator:
    def __init__(self,cache,line_graph=False,topology_control=False,temporal_control=False,proposal=True):
        self.cache=cache;self.obs=cache.obs;self.line_graph=line_graph;self.topology_control=topology_control;self.temporal_control=temporal_control
        self.proposal=proposal

    def __call__(self,indices):
        c=self.cache;o=self.obs;indices=np.asarray(indices,dtype=np.int64)
        # Fresh construction during profiling has no CSR; retain the equivalent
        # reference assembler for that explicit noncached measurement.
        if not hasattr(c,'nodeptr'):
            from .batch import Collator
            return Collator(c,self.line_graph,self.topology_control,self.temporal_control)(indices.tolist())
        values=pack(indices,c.nodeptr,c.edgeptr,c.event_ids,c.send,c.recv,c.roles,o.src,o.dst,o.times,self.line_graph,self.topology_control,self.temporal_control)
        names=['event_ids','event_graph','query','source','destination','inc_event','inc_host','inc_role','temporal_send','temporal_recv','temporal_role','temporal_age','comm_src','comm_dst','comm_event']
        b={name:torch.from_numpy(value) for name,value in zip(names,values[:15])};ids=b.pop('event_ids').numpy()
        b.update(x=torch.from_numpy(np.array(o.x[ids],copy=True)),observed=torch.from_numpy(np.array(o.observed[ids],copy=True)),
            protocol=torch.from_numpy(np.array(o.protocol[ids],copy=True)),y=torch.from_numpy(np.array(o.y[indices],copy=True)),
            row_ids=torch.from_numpy(np.array(o.ids[indices],copy=True)),host_count=values[16])
        if self.temporal_control:b['temporal_permutation']=torch.from_numpy(values[15])
        if self.line_graph:
            b.update(line_dense_index=torch.from_numpy(values[17]),line_dense_mask=torch.from_numpy(values[18]),line_dense_query=torch.from_numpy(values[19]))
        if self.proposal:
            readout_dependencies(b)
            shared_temporal_states(b,ids,b['x'].numpy())
        return b
