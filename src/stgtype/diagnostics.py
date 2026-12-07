"""Descriptive measurements of the frozen selected CIC model; no fitting."""
from pathlib import Path
import time,resource,platform,gc
import numpy as np
import torch
from .io import ROOT,read,save,sha,lock,environment
from .data import Observations
from .graph import GraphCache,GraphBuilder,GraphConfig,prepare_graph
from .batch import device_batch
from .diagnostic_support import load_candidate,inference_loader
from .metrics import evaluate

BASE=ROOT/'runs/paper_measurements'
REPAIR=ROOT/'artifacts'


def extract():
    out=BASE/'measurements';out.mkdir(parents=True,exist_ok=True)
    if (out/'EXTRACTION_COMPLETE.json').exists():return
    chosen=read(ROOT/'artifacts/selected.json');run=ROOT/chosen['file']
    if sha(run)!=chosen['sha256']:raise ValueError('Selected weights changed')
    model,cfg,C=load_candidate(run);model.eval();obs=Observations(ROOT/'data/prepared/cicddos/test');cache=prepare_graph(obs,GraphConfig())
    z=[];hidden=[];inputs=[];prob=[]
    hooks=[model.graph.fusion_post.register_forward_hook(lambda m,a,o:z.append(o.detach().numpy().copy())),
        model.correction[-1].register_forward_pre_hook(lambda m,a:hidden.append(a[0].detach().numpy().copy())),
        model.correction.register_forward_pre_hook(lambda m,a:inputs.append(a[0].detach().numpy().copy()))]
    with torch.inference_mode():
        for b in inference_loader(cache,cfg,C):prob.append(model(b)['logits'].softmax(-1).numpy())
    for h in hooks:h.remove()
    probability=np.concatenate(prob);z=np.concatenate(z);hidden=np.concatenate(hidden);inputs=np.concatenate(inputs)
    recorded=np.load(ROOT/'results/paper/source_data/predictions/cicddos__selected_gnn__full__development17.npz')['probability']
    delta=float(np.max(np.abs(probability-recorded)));np.testing.assert_allclose(probability,recorded,atol=2e-6,rtol=2e-5)
    np.savez_compressed(out/'selected_representations.npz',row_ids=obs.ids,y=obs.y,graph_z=z,
        decision_hidden=hidden,readout_inputs=inputs,probability=probability,class_names=np.array(obs.classes))
    # These are fixed-weight missing-input probes, not retrained component ablations.
    zt=torch.from_numpy(z);xt=torch.tensor(np.array(obs.x));qp=torch.from_numpy(inputs[:,32+81:32+81+9])
    qlog=qp.clamp_min(1e-30).log();mom=torch.from_numpy(inputs[:,-76:]);rows=[]
    with torch.inference_mode():
        baseline=model.graph.classifier(zt)
        for name in ['full','no_readout_residual','uniform_query_evidence','empty_past_evidence','zero_query_flow_in_readout','zero_graph_state_in_readout']:
            parts=[]
            for i in range(0,len(obs),4096):
                s=slice(i,i+4096);zz=zt[s];xx=xt[s];ll=qlog[s];mm=mom[s];bb=baseline[s]
                if name=='no_readout_residual':logits=bb
                else:
                    if name=='uniform_query_evidence':ll=torch.zeros_like(ll)
                    if name=='empty_past_evidence':mm=torch.zeros_like(mm)
                    if name=='zero_query_flow_in_readout':xx=torch.zeros_like(xx)
                    if name=='zero_graph_state_in_readout':zz=torch.zeros_like(zz)
                    logits=model.from_encoded(zz,xx,ll,mm,bb)['logits']
                parts.append(logits.softmax(-1).numpy())
            p=np.concatenate(parts);metric,_,_=evaluate(obs.y,p,obs.classes)
            if name=='full':np.testing.assert_allclose(p,recorded,atol=3e-6,rtol=3e-5)
            rows.append({'probe':name,**metric})
            np.savez_compressed(out/('probe_'+name+'.npz'),y=obs.y,probability=p,row_ids=obs.ids,class_names=np.array(obs.classes))
    save(out/'fixed_weight_readout_probes.json',{'scope':'CIC only; post hoc fixed-weight missing-input sensitivity, no retraining or model selection','rows':rows})
    # Capture actual cross-view attention, with deterministic class representatives.
    representatives=np.array([np.flatnonzero(obs.y==k)[0] for k in range(9)])
    b=C(cache)(representatives);attention=[]
    with torch.inference_mode():reference=model(b)['logits'].softmax(-1).numpy()
    def request(m,args,kwargs):return args,dict(kwargs,need_weights=True,average_attn_weights=False)
    h1=model.graph.fusion.register_forward_pre_hook(request,with_kwargs=True)
    h2=model.graph.fusion.register_forward_hook(lambda m,a,o:attention.append(o[1].detach().numpy()))
    with torch.inference_mode():actual=model(b)['logits'].softmax(-1).numpy()
    h1.remove();h2.remove();np.testing.assert_allclose(actual,reference,atol=2e-5,rtol=2e-4)
    np.savez_compressed(out/'cross_view_attention.npz',row_ids=obs.ids[representatives],y=obs.y[representatives],
        weights=attention[0][:,:,0,:],view_names=np.array(['Source','Destination','Temporal']),class_names=np.array(obs.classes))
    query=int(np.flatnonzero(obs.y==7)[len(np.flatnonzero(obs.y==7))//2]);ids,a,r,roles=cache.one(query)
    np.savez_compressed(out/'example_graph.npz',query_row_id=obs.ids[query],event_ids=obs.ids[ids],
        relative_seconds=obs.times[ids]-obs.times[query],source=obs.src[ids],destination=obs.dst[ids],send=a,recv=r,roles=roles)
    save(out/'EXTRACTION_COMPLETE.json',{'checkpoint_sha256':sha(run),'probability_max_difference':delta,
        'no_training':True,'fresh_blind_test_read':False,'only_dataset':'cicddos','probe_count':len(rows),
        'attention_is_descriptive_not_causal_importance':True,'attention_query_selection':'First canonical test row of each native class'})


class FreshCSR:
    """Construct only requested graphs; keep exact original global event indices."""
    def __init__(self,builder,indices):
        self.obs=builder.obs;n=len(self.obs);indices=np.asarray(indices,dtype=int)
        records=[builder.one(int(i)) for i in indices];nodes=np.zeros(n,np.int64);edges=np.zeros(n,np.int64)
        for i,v in zip(indices,records):nodes[i]=len(v[0]);edges[i]=len(v[1])
        self.nodeptr=np.r_[0,nodes.cumsum()];self.edgeptr=np.r_[0,edges.cumsum()]
        for k,name in enumerate(['event_ids','send','recv','roles']):setattr(self,name,np.concatenate([v[k] for v in records]))


def profile():
    out=BASE/'measurements';out.mkdir(parents=True,exist_ok=True)
    if (out/'profile_selected.json').exists():return
    run=ROOT/read(ROOT/'artifacts/selected.json')['file'];model,cfg,C=load_candidate(run);model.eval()
    obs=Observations(ROOT/'data/prepared/cicddos/test');cache=prepare_graph(obs,GraphConfig());collate=C(cache)
    started=time.perf_counter();builder=GraphBuilder(obs,GraphConfig());index_seconds=time.perf_counter()-started
    builder.one(len(obs)//2);rows=[]
    # Compile packing before measuring.
    with torch.inference_mode():model(collate([100]))
    for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
        model.to(device)
        for size in [1,32,256,1024]:
            ids=np.linspace(0,len(obs)-1,size,dtype=int)
            if device=='cpu' and size==1024:
                rows.append({'device':device,'batch_size':size,'status':'not_measured_host_budget'});continue
            def sync():
                if device=='cuda':torch.cuda.synchronize()
            try:
                b=device_batch(collate(ids),device)
                with torch.inference_mode():
                    for _ in range(3):model(b)
                    timings=[]
                    if device=='cuda':torch.cuda.reset_peak_memory_stats()
                    for _ in range(10):
                        sync();t=time.perf_counter();model(b);sync();timings.append(time.perf_counter()-t)
                    row={'device':device,'batch_size':size,'status':'measured','forward_repetitions':10,
                        'forward_p50_ms':1000*float(np.median(timings)),'forward_p95_ms':1000*float(np.percentile(timings,95)),
                        'forward_qps':size/float(np.median(timings))}
                    for name in ['cached_pipeline','fresh_graph_pipeline']:
                        values=[]
                        for _ in range(3):
                            sync();t=time.perf_counter()
                            local=cache if name=='cached_pipeline' else FreshCSR(builder,ids)
                            packed=device_batch(C(local)(ids),device);model(packed);sync();values.append(time.perf_counter()-t);del packed
                        row[name+'_p50_ms']=1000*float(np.median(values));row[name+'_p95_ms']=1000*float(np.percentile(values,95));row[name+'_qps']=size/float(np.median(values))
                    row['cuda_peak_allocated_bytes']=torch.cuda.max_memory_allocated() if device=='cuda' else None;rows.append(row)
                del b
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache();rows.append({'device':device,'batch_size':size,'status':'insufficient_GPU_memory'})
    model.cpu();gc.collect()
    save(out/'profile_selected.json',{'scope':'Forward excludes collation/transfer. Cached pipeline includes them; fresh pipeline also builds exact query graphs. Raw parsing, normalization fit and one-time host index excluded.',
        'index_seconds':index_seconds,'graph_index_bytes':builder.ptr.nbytes+builder.events.nbytes,
        'measurements':rows,'active_forward_parameters':sum(p.numel() for name,p in model.named_parameters() if 'reconstruction.' not in name),
        'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'rss_scope':'process lifetime high water, not model isolated',
        'hardware':environment(),'no_training':True,'fresh_blind_test_read':False})


def main():
    with lock(BASE/'measurements'):
        extract();profile()
        save(BASE/'MEASUREMENTS_COMPLETE.json',{'no_training':True,'UNSW_ablations_computed':False,'fresh_blind_test_read':False})


if __name__=='__main__':main()
