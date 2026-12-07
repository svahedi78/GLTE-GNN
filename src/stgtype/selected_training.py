"""Selected TRAIN-only event encoder and frozen-GNN residual training.

Only the selected architecture/settings are present; no unsuccessful repair
branches or development-trial orchestration is included.
"""
from pathlib import Path
from dataclasses import replace
import copy,csv,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from numba import njit
from .io import ROOT,read,save,sha,snapshot,environment,lock
from .train import TrainConfig,seed_all,quick_metrics,checkpoint,record_curve,rng_state,restore_rng,EpochOrder
from .metrics import evaluate
from .model import SequenceTopologyGNN
from .event import EventEvidenceEncoder
from .evidence_model import EvidenceMessageGNN,EvidenceCollator
from .data import Observations
from .graph import GraphConfig,prepare_graph

PLAN_SHA=sha(ROOT/'data/metadata/cicddos/schema.json')
EVENT_CONFIG={'quantile_intervals':16,'width':128,'dropout':.1,'max_epochs':60,'minimum_epochs':10,'patience':10,'batch_size':2048,'seed':17}
READOUT_CONFIG={'max_epochs':30,'minimum_epochs':8,'patience':8,'batch_size':1024}
PARENT=ROOT/'artifacts/models/cicddos__proposed_v1__full__seed29.pt'
EVENT=ROOT/'artifacts/components/event_encoder.pt'


def key(metric):return tuple(metric[k] for k in ['accuracy','weighted_f1','macro_f1'])


def initialize():
    seed_all(17);torch.set_num_threads(2)
    path=PARENT/'model.pt' if PARENT.is_dir() else PARENT
    saved=torch.load(path,map_location='cpu',weights_only=True)
    cfg=replace(TrainConfig(**saved['config']),seed=17,device='cpu',workers=1,threads=2,batch_size=256,sampling_block_size=8)
    model=EvidenceMessageGNN(len(saved['features']),len(saved['classes']),cfg.width,cfg.heads,cfg.dropout)
    model.load_original_graph(saved['model']);model.event.load_state_dict(torch.load(EVENT,map_location='cpu',weights_only=True)['model'])
    return model,cfg


def graph_loader(cache,cfg,shuffle=False):
    return DataLoader(range(len(cache)),batch_size=cfg.batch_size,shuffle=False,collate_fn=EvidenceCollator(cache),num_workers=cfg.workers,persistent_workers=cfg.workers>0,generator=torch.Generator().manual_seed(cfg.seed+107))


def predict(model,x,device='cpu',size=4096):
    model.eval();pieces=[]
    with torch.inference_mode():
        for i in range(0,len(x),size):pieces.append(model(x[i:i+size].to(device)).softmax(-1).cpu().numpy())
    return np.concatenate(pieces)

def save_predictions(out, model, obs, probability, phase, recipe):
    metric, perclass, cm = evaluate(obs.y, probability, obs.classes)
    np.savez_compressed(out/'development_predictions.npz', y=obs.y, probability=probability,
        row_ids=obs.ids, class_names=np.array(obs.classes), data_manifest_sha256=sha(obs.folder/'manifest.json'))
    save(out/'development_metrics.json', metric)
    with (out/'development_classwise.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(perclass[0]));writer.writeheader();writer.writerows(perclass)
    np.savetxt(out/'development_confusion.csv', cm, delimiter=',', fmt='%d')
    checkpoint(out/'model.pt', {'model':model.state_dict(), 'phase':phase, 'recipe':recipe, 'classes':obs.classes})
    return metric

def fit_event(train, development, output, lr, device='cpu'):
    out=Path(output);out.mkdir(parents=True, exist_ok=True)
    config=EVENT_CONFIG
    if train.meta['partition']!='train' or development.folder.name!='development':
        raise ValueError('Event fitting requires TRAIN and the registered fresh development cohort')
    recipe={'phase':'auxiliary_native_event_encoder_for_GNN', 'lr':lr, 'device':device,
        'config':config, 'plan_sha256':PLAN_SHA, 'train_manifest_sha256':sha(train.folder/'manifest.json'),
        'development_manifest_sha256':sha(development.folder/'manifest.json'),
        'quantile_fit':'TRAIN predictors only; cumulative linear intervals; no label-dependent knots',
        'loss':'unweighted native nine-class TRAIN cross entropy',
        'sampling':'each TRAIN row once per epoch in an independent random permutation',
        'selection':'fresh development accuracy, weighted F1, native Macro F1', 'test_used':False}
    with lock(out):
        if (out/'recipe.json').exists() and read(out/'recipe.json')!=recipe: raise ValueError('Recipe changed')
        snapshot(out);save(out/'recipe.json', recipe);save(out/'environment.json', environment())
        if (out/'COMPLETION.json').exists():return read(out/'development_metrics.json')
        seed_all(config['seed']);torch.set_num_threads(2)
        model=EventEvidenceEncoder(len(train.features),len(train.classes),config['quantile_intervals'],
            config['width'],config['dropout'])
        knots=np.quantile(train.x, np.linspace(0,1,config['quantile_intervals']+1),axis=0).T.astype(np.float32)
        model.knots.copy_(torch.from_numpy(knots));model.to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0001)
        x=torch.tensor(np.array(train.x),device=device);y=torch.tensor(np.array(train.y),device=device)
        dx=torch.tensor(np.array(development.x),device=device)
        epoch=0;trace=[];best=None;key=None;best_epoch=0;wait=0;elapsed=0.
        state_path=out/'state.pt'
        if state_path.exists():
            state=torch.load(state_path,map_location='cpu',weights_only=True)
            model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);epoch=state['epoch']
            trace=state['trace'];best=state['best'];key=state['key'];best_epoch=state['best_epoch'];wait=state['wait'];elapsed=state['seconds'];restore_rng(state['rng'])
        started=time.perf_counter();save(out/'STATUS.json',{'state':'fitting_TRAIN_event_encoder','fresh_test_scored':False})
        remaining=[] if epoch>=config['minimum_epochs'] and wait>=config['patience'] else range(epoch+1,config['max_epochs']+1)
        for epoch in remaining:
            model.train();order=torch.randperm(len(y),device=device);total=0.
            for start in range(0,len(y),config['batch_size']):
                ids=order[start:start+config['batch_size']];optimizer.zero_grad(set_to_none=True)
                loss=F.cross_entropy(model(x.index_select(0,ids)),y.index_select(0,ids))
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite event evidence loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=loss.item()*len(ids)
            p=predict(model,dx,device);metric=quick_metrics(development.y,p)
            new=tuple(metric[k] for k in ['accuracy','weighted_f1','macro_f1'])
            if key is None or new>key:key=new;best=copy.deepcopy(model.state_dict());best_epoch=epoch;wait=0
            else:wait+=1
            trace.append({'epoch':epoch,'training_objective':total/len(y),**{'development_'+k:v for k,v in metric.items()},
                'seconds_cumulative':elapsed+time.perf_counter()-started})
            record_curve(out/'learning_curve.csv',trace)
            checkpoint(state_path,{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'trace':trace,
                'best':best,'key':key,'best_epoch':best_epoch,'wait':wait,'seconds':elapsed+time.perf_counter()-started,'rng':rng_state()})
            save(out/'STATUS.json',{'state':'fitting_TRAIN_event_encoder','fresh_test_scored':False,**trace[-1]})
            print('TRAIN_EVENT',out.name,trace[-1],flush=True)
            if epoch>=config['minimum_epochs'] and wait>=config['patience']:break
        model.load_state_dict(best)
        metric=save_predictions(out,model,development,predict(model,dx,device),'event_encoder',recipe)
        save(out/'COMPLETION.json',{'epochs':epoch,'best_epoch':best_epoch,'best_selection':key,
            'seconds':elapsed+time.perf_counter()-started,'test_used':False,
            'this_is_an_internal_event_encoder_not_the_final_GNN':True})
        save(out/'STATUS.json',{'state':'completed_event_evidence_development','fresh_test_scored':False,**metric})
        return metric

@njit(cache=True,nogil=True)
def cached_moments(nodeptr,event_ids,src,dst,probability):
    n=len(src);classes=probability.shape[1];out=np.zeros((n,4*(2*classes+1)),np.float32)
    for query in range(n):
        for side in range(2):
            host=src[query] if side==0 else dst[query]
            for scale in range(2):
                limit=8 if scale==0 else 32;group=scale*2+side;offset=group*(2*classes+1)
                counts=0;total=np.zeros(classes,np.float64);squared=np.zeros(classes,np.float64)
                for j in range(nodeptr[query+1]-2,nodeptr[query]-1,-1):
                    i=event_ids[j]
                    if src[i]!=host and dst[i]!=host:continue
                    for c in range(classes):total[c]+=probability[i,c];squared[c]+=probability[i,c]**2
                    counts+=1
                    if counts==limit:break
                if counts:
                    for c in range(classes):
                        mean=total[c]/counts;variance=max(squared[c]/counts-mean**2,0.)
                        out[query,offset+c]=mean;out[query,offset+classes+c]=np.sqrt(variance+1e-8)
                    out[query,offset+2*classes]=counts/limit
    return out

def head_fit(train,development,cached,output,lr):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    budget=READOUT_CONFIG
    recipe={'phase':'GNN_type_evidence_readout_initialization','lr':lr,'budget':budget,'seed':17,
        'cached_evidence_sha256':sha(cached/'manifest.json'),'test_used':False,'plan_sha256':PLAN_SHA}
    with lock(out):
        if (out/'recipe.json').exists() and read(out/'recipe.json')!=recipe:raise ValueError('Head recipe changed')
        snapshot(out);save(out/'recipe.json',recipe)
        if (out/'COMPLETION.json').exists():return read(out/'development_metrics.json')
        model,cfg=initialize()
        for p in model.graph.parameters():p.requires_grad_(False)
        for p in model.event.parameters():p.requires_grad_(False)
        opt=torch.optim.AdamW(model.correction.parameters(),lr=lr,weight_decay=.0001)
        arrays={}
        for part,cache in [('train',train),('development',development)]:
            arrays[part]=[torch.from_numpy(np.load(cached/(part+'_'+name+'.npy'))) for name in ['z','event_logits','moments','base_logits']]
            arrays[part].extend([torch.tensor(np.array(cache.obs.x)),torch.tensor(np.array(cache.obs.y))])
        trace=[];epoch=0;best=None;best_key=None;best_epoch=0;wait=0;elapsed=0.;state_path=out/'state.pt'
        if state_path.exists():
            state=torch.load(state_path,map_location='cpu',weights_only=True);model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);epoch=state['epoch'];trace=state['trace'];best=state['best'];best_key=state['key'];best_epoch=state['best_epoch'];wait=state['wait'];elapsed=state['seconds'];restore_rng(state['rng'])
        @torch.inference_mode()
        def predict():
            model.eval();z,l,m,b,x,y=arrays['development'];parts=[]
            for i in range(0,len(y),4096):parts.append(model.from_encoded(z[i:i+4096],x[i:i+4096],l[i:i+4096],m[i:i+4096],b[i:i+4096])['logits'].softmax(-1).numpy())
            return np.concatenate(parts)
        started=time.perf_counter()
        remaining=[] if epoch>=budget['minimum_epochs'] and wait>=budget['patience'] else range(epoch+1,budget['max_epochs']+1)
        for epoch in remaining:
            model.train();model.graph.eval();model.event.eval();z,l,m,b,x,y=arrays['train'];order=torch.randperm(len(y));total=0.
            for i in range(0,len(y),1024):
                index=order[i:i+1024];opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(model.from_encoded(z[index],x[index],l[index],m[index],b[index])['logits'],y[index])
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite evidence readout loss')
                loss.backward();nn.utils.clip_grad_norm_(model.correction.parameters(),1.);opt.step();total+=loss.item()*len(index)
            p=predict();metric=quick_metrics(development.obs.y,p);new=key(metric)
            if best_key is None or new>best_key:best_key=new;best=copy.deepcopy(model.state_dict());best_epoch=epoch;wait=0
            else:wait+=1
            trace.append({'epoch':epoch,'training_objective':total/len(y),**{'development_'+k:v for k,v in metric.items()},'seconds_cumulative':elapsed+time.perf_counter()-started})
            record_curve(out/'learning_curve.csv',trace);checkpoint(state_path,{'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'trace':trace,'best':best,'key':best_key,'best_epoch':best_epoch,'wait':wait,'seconds':elapsed+time.perf_counter()-started,'rng':rng_state()})
            save(out/'STATUS.json',{'state':'fitting_type_evidence_GNN_readout','fresh_test_scored':False,**trace[-1]})
            print('TRAIN_READOUT',out.name,trace[-1],flush=True)
            if epoch>=budget['minimum_epochs'] and wait>=budget['patience']:break
        model.load_state_dict(best);metric=save_predictions(out,model,development.obs,predict(),'evidence_GNN_readout',recipe)
        save(out/'COMPLETION.json',{'epochs':epoch,'best_epoch':best_epoch,'seconds':elapsed+time.perf_counter()-started,
            'test_used':False,'frozen_graph_initialization':True,'graph_still_used_at_inference':True})
        return metric


def build_cached(train,development,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    parent_path=PARENT/'model.pt' if PARENT.is_dir() else PARENT
    recipe={'parent_sha256':sha(parent_path),'event_sha256':sha(EVENT),'source_sha256':sha(Path(__file__)),
        'graphs':{p:sha(c.folder/'manifest.json') for p,c in [('train',train),('development',development)]}}
    if (folder/'manifest.json').exists():
        m=read(folder/'manifest.json')
        if m['recipe']!=recipe:raise ValueError('Frozen encoder cache changed')
        for name,digest in m['files'].items():
            if sha(folder/name)!=digest:raise ValueError('Encoder cache digest changed')
        return folder
    model,cfg=initialize();model.eval();saved=torch.load(parent_path,map_location='cpu',weights_only=True)
    core=SequenceTopologyGNN(len(saved['features']),len(saved['classes']),cfg.width,cfg.heads,cfg.dropout)
    core.load_state_dict(saved['model']);core.eval()
    for part,cache in [('train',train),('development',development)]:
        logits=[]
        with torch.inference_mode():
            for i in range(0,len(cache),4096):logits.append(model.event(torch.from_numpy(np.array(cache.obs.x[i:i+4096],copy=True))).numpy())
        logits=np.concatenate(logits);np.save(folder/(part+'_event_logits.npy'),logits)
        p=np.exp(logits-logits.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        pool=cached_moments(cache.nodeptr,cache.event_ids,cache.obs.src,cache.obs.dst,p)
        np.save(folder/(part+'_moments.npy'),pool);z=[];base=[]
        with torch.inference_mode():
            for b in graph_loader(cache,cfg):
                if part=='train':h=core.encode(b);native=core.classifier(h)
                else:
                    augmented=dict(b,unique_x=torch.cat([b['unique_x'],torch.zeros(len(b['unique_x']),model.classes)],1),x=torch.cat([b['x'],torch.zeros(len(b['x']),model.classes)],1))
                    h=model.graph.encode(augmented);native=model.graph.classifier(h)
                z.append(h.numpy());base.append(native.numpy())
        np.save(folder/(part+'_z.npy'),np.concatenate(z));np.save(folder/(part+'_base_logits.npy'),np.concatenate(base))
    save(folder/'manifest.json',{'recipe':recipe,'files':{p.name:sha(p) for p in folder.glob('*.npy')},'test_used':False})
    return folder


def train_selected(prepared_root,output,parent_run=None,reuse_event=False):
    global PARENT,EVENT
    if parent_run:PARENT=Path(parent_run)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if output.resolve().is_relative_to((ROOT/'artifacts').resolve()):raise ValueError('Published checkpoints are read-only; write training to runs/')
    train=Observations(Path(prepared_root)/'cicddos/train');development=Observations(Path(prepared_root)/'cicddos/development')
    if train.classes!=development.classes:raise ValueError('Native class order differs')
    if not reuse_event:
        fit_event(train,development,output/'event',.001);EVENT=output/'event/model.pt'
    tr=prepare_graph(train,GraphConfig());dv=prepare_graph(development,GraphConfig())
    cached=build_cached(tr,dv,output/'encoded')
    result=head_fit(tr,dv,cached,output/'readout',.001)
    save(output/'selected_training_complete.json',{'development_metrics':result,'test_used':False,'core_encoder_frozen':True,'native_classes':9})
    return result
