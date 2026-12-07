"""Bounded incidence multigraph plus strictly chronological event DAG.

Numba implements indexing only; graph values never contain labels or host codes.
Caches store global event indices and local relation indices, not learned states.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
import time
import numpy as np
from numba import njit

from .io import read,save,sha,identity,lock


@dataclass(frozen=True)
class GraphConfig:
    window: float=60.
    fanout: int=32
    peer_fanout: int=8
    event_cap: int=384
    predecessors: int=8

    def __post_init__(self):
        if self.window<=0 or min(self.fanout,self.event_cap,self.predecessors)<1 or self.peer_fanout<0 or self.event_cap>65534:
            raise ValueError('Invalid bounded graph specification')


@njit(cache=True)
def eligible(host,cut,lower,ptr,events,times,limit):
    left=ptr[host];right=ptr[host+1]
    lo=left;hi=right
    while lo<hi:
        mid=(lo+hi)//2
        if times[events[mid]]<cut:lo=mid+1
        else:hi=mid
    result=[]
    for j in range(lo-1,left-1,-1):
        e=events[j]
        if times[e]<lower:break
        result.append(e)
        if len(result)>=limit:break
    return result


@njit(cache=True)
def select_one(i,src,dst,times,epsilon,ptr,events,window,fanout,peer_fanout,cap):
    cut=times[i]-epsilon;lower=times[i]-window
    roots=set([src[i],dst[i]]);first=set()
    for host in roots:
        for e in eligible(host,cut,lower,ptr,events,times,fanout):first.add(e)
    one=np.array(list(first),dtype=np.int64)
    # Source event index is the stable time/row order established before caching.
    one=np.sort(one)[::-1]
    selected=list(one[:cap]);used=set(selected)
    if peer_fanout:
        peers=set()
        for e in one:
            if src[e] not in roots:peers.add(src[e])
            if dst[e] not in roots:peers.add(dst[e])
        extra=set()
        for host in peers:
            for e in eligible(host,cut,lower,ptr,events,times,peer_fanout):
                if e not in used:extra.add(e)
        more=np.sort(np.array(list(extra),dtype=np.int64))[::-1]
        for e in more:
            if len(selected)>=cap:break
            selected.append(e)
    return np.sort(np.array(selected,dtype=np.int32))


@njit(cache=True)
def temporal_edges(ids,src,dst,times,epsilon,limit):
    n=len(ids);maximum=n*(2*limit+1);used=0
    send=np.empty(maximum,dtype=np.uint16);recv=np.empty(maximum,dtype=np.uint16);roles=np.empty(maximum,dtype=np.uint8)
    for k in range(n):
        target=ids[k];hosts=[src[target]]
        if dst[target]!=src[target]:hosts.append(dst[target])
        for host in hosts:
            count=0
            for j in range(n-1,-1,-1):
                old=ids[j]
                if times[old]+epsilon>=times[target]:continue
                if src[old]!=host and dst[old]!=host:continue
                if src[old]==dst[old] or src[target]==dst[target]:r=4
                else:r=(0 if src[old]==host else 1)*2+(0 if src[target]==host else 1)
                send[used]=j;recv[used]=k;roles[used]=r;used+=1;count+=1
                if count>=limit:break
        send[used]=k;recv[used]=k;roles[used]=5;used+=1 # explicit identity edge
    return send[:used],recv[:used],roles[:used]


class GraphBuilder:
    def __init__(self,obs,cfg):
        self.obs,self.cfg=obs,cfg
        src,dst=obs.src,obs.dst;n=len(obs)
        ids=np.concatenate([np.arange(n),np.flatnonzero(src!=dst)])
        hosts=np.concatenate([src,dst[src!=dst]])
        order=np.lexsort((obs.ids[ids],obs.times[ids],hosts))
        self.events=ids[order].astype(np.int32)
        counts=np.bincount(hosts,minlength=int(max(src.max(),dst.max()))+1)
        self.ptr=np.concatenate([[0],counts.cumsum()]).astype(np.int64)

    def one(self,i):
        d,c=self.obs,self.cfg
        s=select_one(i,d.src,d.dst,d.times,d.epsilon,self.ptr,self.events,c.window,c.fanout,c.peer_fanout,c.event_cap)
        ids=np.concatenate([s,[i]]).astype(np.int32)
        a,b,r=temporal_edges(ids,d.src,d.dst,d.times,d.epsilon,c.predecessors)
        return ids,a,b,r


def prepare_graph(obs,cfg):
    recipe={'observations':sha(obs.folder/'manifest.json'),'graph':asdict(cfg),'code_sha256':sha(Path(__file__)),
            'tie_retention':'descending canonical event index, with time then recorded source-row ordering; tie is never precedence'}
    folder=obs.folder/'graphs'/identity(recipe)[:16];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'manifest.json').exists():
        cache=GraphCache(obs,folder)
        if not (folder/'audit.json').exists():verify_graph(cache)
        if not read(folder/'audit.json')['passed']:raise ValueError('Graph cache has not passed its full audit')
        return cache
    with lock(folder):
        builder=GraphBuilder(obs,cfg);n=len(obs)
        progress=read(folder/'progress.json') if (folder/'progress.json').exists() else {'next':0,'nodes':0,'edges':0}
        if (folder/'recipe.json').exists() and read(folder/'recipe.json')!=recipe:raise ValueError('Graph recipe changed')
        save(folder/'recipe.json',recipe)
        nodeptr=np.lib.format.open_memmap(folder/'node_ptr.npy',mode='r+' if progress['next'] else 'w+',dtype=np.int64,shape=(n+1,))
        edgeptr=np.lib.format.open_memmap(folder/'edge_ptr.npy',mode='r+' if progress['next'] else 'w+',dtype=np.int64,shape=(n+1,))
        nodeptr[0]=0;edgeptr[0]=0
        streams={}
        for name,dtype,size in [('event_ids',np.int32,progress['nodes']),('send',np.uint16,progress['edges']),('recv',np.uint16,progress['edges']),('roles',np.uint8,progress['edges'])]:
            p=folder/(name+'.bin');f=p.open('r+b' if p.exists() else 'w+b');f.truncate(size*np.dtype(dtype).itemsize);f.seek(0,2);streams[name]=f
        started=time.perf_counter();audit={'historical_future_or_uncertain':0,'historical_outside_window':0,'cross_capture':0,'temporal_future_or_uncertain':0,'nonincident_temporal':0,'query_to_history':0}
        # Structural failures are fatal, including on resumed chunks; audits are
        # additionally rerun over the entire completed cache by verify_graph.
        try:
            for start in range(progress['next'],n,1024):
                packs=[builder.one(i) for i in range(start,min(start+1024,n))]
                for i,(ids,a,b,r) in enumerate(packs,start):
                    nodeptr[i+1]=nodeptr[i]+len(ids);edgeptr[i+1]=edgeptr[i]+len(a)
                for name,index,dtype in [('event_ids',0,np.int32),('send',1,np.uint16),('recv',2,np.uint16),('roles',3,np.uint8)]:
                    np.concatenate([p[index] for p in packs]).astype(dtype).tofile(streams[name]);streams[name].flush()
                nodeptr.flush();edgeptr.flush()
                progress={'next':min(start+1024,n),'nodes':int(nodeptr[min(start+1024,n)]),'edges':int(edgeptr[min(start+1024,n)])}
                save(folder/'progress.json',progress)
                if start%20480==0:print('Graphs',obs.meta['partition'],progress['next'],'/',n,'seconds',round(time.perf_counter()-started),flush=True)
        finally:
            for f in streams.values():f.close()
        files={p.name:sha(p) for p in folder.glob('*.bin')};files.update({p.name:sha(p) for p in folder.glob('*ptr.npy')})
        save(folder/'manifest.json',{'recipe':recipe,'files':files,'rows':n,'nodes':progress['nodes'],'edges':progress['edges'],
             'graph_only_preparation_seconds_this_invocation':time.perf_counter()-started,'partition':obs.meta['partition'],'test_evaluated':False})
        cache=GraphCache(obs,folder);verify_graph(cache);return cache


class GraphCache:
    def __init__(self,obs,folder,verify=True):
        self.obs,self.folder=obs,Path(folder);self.meta=read(self.folder/'manifest.json')
        if self.meta['recipe']['observations']!=sha(obs.folder/'manifest.json'):raise ValueError('Graph belongs to another observation cohort')
        for name,digest in self.meta['files'].items():
            if verify and sha(self.folder/name)!=digest:raise ValueError('Graph cache digest mismatch')
        self.nodeptr=np.load(self.folder/'node_ptr.npy',mmap_mode='r');self.edgeptr=np.load(self.folder/'edge_ptr.npy',mmap_mode='r')
        for name,dtype in [('event_ids',np.int32),('send',np.uint16),('recv',np.uint16),('roles',np.uint8)]:
            setattr(self,name,np.memmap(self.folder/(name+'.bin'),mode='r',dtype=dtype))

    def one(self,i):
        n=slice(self.nodeptr[i],self.nodeptr[i+1]);e=slice(self.edgeptr[i],self.edgeptr[i+1])
        return self.event_ids[n],self.send[e],self.recv[e],self.roles[e]

    def __len__(self):return len(self.obs)


def verify_graph(cache):
    d=cache.obs;c=cache.meta['recipe']['graph'];bad=np.zeros(6,dtype=np.int64);sizes=[];edges=[];started=time.perf_counter()
    for i in range(len(d)):
        ids,a,b,r=cache.one(i);past=ids[:-1];sizes.append(len(past));edges.append(len(a))
        if ids[-1]!=i or len(set(ids))!=len(ids):raise ValueError('Repeated/lost query or parallel raw event identity')
        bad[0]+=np.count_nonzero(d.times[past]+d.epsilon>=d.times[i]);bad[1]+=np.count_nonzero(d.times[past]<d.times[i]-c['window'])
        bad[2]+=np.count_nonzero(d.capture[past]!=d.capture[i]);valid=r!=5
        old=ids[a[valid]];new=ids[b[valid]]
        bad[3]+=np.count_nonzero(d.times[old]+d.epsilon>=d.times[new]);bad[4]+=np.count_nonzero(~((d.src[old]==d.src[new])|(d.src[old]==d.dst[new])|(d.dst[old]==d.src[new])|(d.dst[old]==d.dst[new])))
        bad[5]+=np.count_nonzero((a==len(ids)-1)&(b!=len(ids)-1))
        if len(past)>c['event_cap']:raise ValueError('Graph observation budget exceeded')
    report={'passed':not bool(bad.any()),'threshold':0,'all_query_graphs_audited':len(d),
      'violations':dict(zip(['future_history','outside_window','cross_capture','future_DAG_edge','nonincident_DAG_edge','query_to_history'],bad.tolist())),
      'history_count_quantiles':np.percentile(sizes,[0,25,50,75,95,100]).tolist(),'temporal_edges_quantiles':np.percentile(edges,[0,50,95,100]).tolist(),
      'audit_seconds':time.perf_counter()-started,'statement':'Both graph views contain exactly the recorded query-local observation events; labels are not builder inputs.'}
    save(cache.folder/'audit.json',report)
    if not report['passed']:raise ValueError('Graph leakage audit failed: '+str(report))
    return report
