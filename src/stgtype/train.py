"""Converged, resumable fits selected on validation; no test input to fitting."""
import copy
from dataclasses import dataclass,asdict,replace
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import random
import time
import csv
import shutil

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .io import ROOT,save,read,sha,snapshot,environment,lock,identity
from .model import SequenceTopologyGNN
from .baselines import PUBLISHED,create
from .batch import device_batch
from .fast_batch import FastCollator as Collator
from .metrics import evaluate


@dataclass
class TrainConfig:
    model: str='proposed'
    variant: str='full'
    seed: int=17
    width: int=64
    heads: int=4
    dropout: float=.1
    lr: float=.001
    weight_decay: float=.0001
    imbalance_alpha: float=0.
    batch_size: int=64
    max_epochs: int=100
    min_epochs: int=10
    patience: int=12
    pretrain_epochs: int=30
    pretrain_patience: int=5
    pretrain_min_epochs: int=5
    workers: int=2
    threads: int=2
    device: str='cuda'
    sampling_block_size: int=1
    cache_pretraining: bool=False
    pretrain_lr: float=.001
    pretrain_seed: int=17


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():torch.backends.cudnn.benchmark=False


def rng_state():
    n=np.random.get_state()
    return {'python':random.getstate(),'numpy':[n[0],n[1].tolist(),int(n[2]),int(n[3]),float(n[4])],
            'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(r):
    random.setstate(r['python']);n=r['numpy'];np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(r['torch'])
    if r['cuda']:torch.cuda.set_rng_state_all(r['cuda'])


def checkpoint(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.writing');torch.save(value,tmp);tmp.replace(path)


def make_model(cfg,features,classes):
    if cfg.model in PUBLISHED:return create(cfg.model,features,classes,cfg.width,cfg.heads,cfg.dropout)
    if cfg.model!='proposed':raise ValueError('Only the proposed GNN or registered published GNNs may be fitted')
    model=SequenceTopologyGNN(features,classes,cfg.width,cfg.heads,cfg.dropout,cfg.variant)
    # Removing an encoder branch changes constructor RNG consumption. Give
    # equal-width proposal ablations identical seed-matched decision heads.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(cfg.seed+104729).get_state())
        for module in model.classifier.modules():
            if isinstance(module,nn.Linear):module.reset_parameters()
        model.binary.reset_parameters()
    return model


def loader(cache,cfg,shuffle=False,indices=None):
    collate=Collator(cache,line_graph=cfg.model=='eresgat_adapted',topology_control=cfg.variant=='topology_control',temporal_control=cfg.variant=='temporal_control',proposal=cfg.model=='proposed')
    values=np.arange(len(cache)) if indices is None else np.asarray(indices)
    if shuffle and cfg.sampling_block_size>1:
        values=values[np.lexsort((cache.obs.ids[values],cache.obs.times[values],cache.obs.capture[values]))]
    order=EpochOrder(values,cfg.seed,cfg.sampling_block_size) if shuffle else values.tolist()
    isolated=torch.Generator().manual_seed(cfg.seed+107)
    return DataLoader(range(len(cache)),batch_size=cfg.batch_size,sampler=order,generator=isolated,
        num_workers=cfg.workers,collate_fn=collate,pin_memory=cfg.device.startswith('cuda'),persistent_workers=cfg.workers>0)


class EpochOrder:
    def __init__(self,values,seed,block_size=1):self.values,self.seed,self.epoch,self.block_size=values,seed,0,block_size
    def __iter__(self):
        rng=np.random.default_rng(self.seed+self.epoch*104729)
        if self.block_size==1:return iter(rng.permutation(self.values).tolist())
        blocks=[self.values[i:i+self.block_size] for i in range(0,len(self.values),self.block_size)]
        return iter(np.concatenate([blocks[j] for j in rng.permutation(len(blocks))]).tolist())
    def __len__(self):return len(self.values)


def weights(y,classes,alpha):
    count=np.bincount(y,minlength=classes)
    if (count==0).any():raise ValueError('Every native class must be in training')
    base=count.astype(float)**(-alpha);low=0.;high=1/base.min()*10
    for _ in range(100):
        mid=(low+high)/2
        if np.sum(np.minimum(10,mid*base)*count)/count.sum()<1:low=mid
        else:high=mid
    return np.minimum(10,(low+high)/2*base)


def quick_metrics(y,p):
    c=p.shape[1];pred=p.argmax(1);cm=np.bincount(c*y+pred,minlength=c*c).reshape(c,c)
    tp=np.diag(cm);support=cm.sum(1);precision=tp/np.maximum(cm.sum(0),1);recall=tp/np.maximum(support,1)
    f=2*precision*recall/np.maximum(precision+recall,1e-15)
    return {'accuracy':float(tp.sum()/len(y)),'weighted_f1':float((f*support).sum()/len(y)),
            'macro_f1':float(f.mean()),'log_loss':float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)).mean())}


def predict(model,cache,cfg,data_loader=None):
    model.eval();prob=[]
    with torch.inference_mode():
        for raw in data_loader if data_loader is not None else loader(cache,cfg):
            b=device_batch(raw,cfg.device);prob.append(model(b)['logits'].softmax(-1).cpu().numpy())
    return np.concatenate(prob)


def masks(batch,groups,epoch,fixed=False):
    names=list(groups);b=len(batch['query']);f=batch['x'].shape[1]
    if fixed:
        ids=batch['row_ids'].detach().cpu().numpy().astype(np.uint64)
        with np.errstate(over='ignore'):
            value=(ids[:,None]+np.arange(len(names),dtype=np.uint64)[None]*np.uint64(104729)+np.uint64(1931))*np.uint64(6364136223846793005)+np.uint64(1442695040888963407)
        chosen=torch.from_numpy((value%100<20)).to(batch['x'].device)
    else:chosen=torch.rand((b,len(names)),device=batch['x'].device)<.2
    empty=~chosen.any(1)
    if empty.any():chosen[empty,batch['row_ids'][empty].remainder(len(names))]=True
    out=torch.zeros((b,f),dtype=torch.bool,device=batch['x'].device)
    for j,name in enumerate(names):out[:,groups[name]]=chosen[:,j:j+1].expand(-1,len(groups[name]))
    return out


def pretraining_loss(model,b,groups,epoch,fixed=False):
    original=b['x'][b['query']].clone();observed=b['observed'][b['query']]
    mask=masks(b,groups,epoch,fixed);copyb=dict(b);copyb['x']=b['x'].clone();copyb['x'][b['query']]=original.masked_fill(mask,0)
    output=model(copyb);numeric=mask&observed
    proto=groups.get('protocol',[])
    if proto:numeric[:,proto]=False
    residual=F.smooth_l1_loss(output['reconstruction'],original,reduction='none')
    loss=(residual*numeric).sum()/numeric.sum().clamp_min(1)
    if proto:
        selected=mask[:,proto[0]]
        if selected.any():loss=loss+F.cross_entropy(output['protocol_reconstruction'][selected],b['protocol'][b['query']][selected])
    return loss


def record_curve(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def pretrain(model,train,cfg,out):
    if cfg.model!='proposed' or cfg.pretrain_epochs==0:return
    if not cfg.cache_pretraining:return uncached_pretrain(model,train,cfg,out)
    # A fixed train-only pretrained representation is reused for fine-tuning
    # replicates. Report their SD as conditional fine-tuning variability.
    variant='full' if cfg.variant=='no_binary' else cfg.variant
    pcfg=replace(cfg,variant=variant,seed=cfg.pretrain_seed,lr=cfg.pretrain_lr,cache_pretraining=False)
    recipe={'train_graph':sha(train.folder/'manifest.json'),'width':cfg.width,'heads':cfg.heads,'dropout':cfg.dropout,
        'seed':cfg.pretrain_seed,'variant':variant,'pretrain_lr':pcfg.lr,'weight_decay':cfg.weight_decay,'batch_size':cfg.batch_size,
        'epochs':cfg.pretrain_epochs,'min_epochs':cfg.pretrain_min_epochs,'patience':cfg.pretrain_patience,
        'sampling_block_size':cfg.sampling_block_size,'numerical_sources':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}}
    cached=ROOT/'runs/pretraining_cache'/identity(recipe)[:20];cached.mkdir(parents=True,exist_ok=True)
    state=rng_state();created=False
    try:
        with lock(cached):
            if (cached/'recipe.json').exists() and read(cached/'recipe.json')!=recipe:raise ValueError('Shared pretraining recipe drift')
            save(cached/'recipe.json',recipe)
            if not (cached/'pretraining.json').exists():
                seed_all(cfg.pretrain_seed);encoder=make_model(pcfg,len(train.obs.features),len(train.obs.classes)).to(cfg.device)
                snapshot(cached);uncached_pretrain(encoder,train,pcfg,cached);created=True;del encoder
            saved=torch.load(cached/'pretrained_encoder.pt',map_location=cfg.device,weights_only=True)
            current=model.state_dict();excluded=('classifier.','binary.','reconstruction.','protocol_reconstruction.')
            for name,value in saved['model'].items():
                if not name.startswith(excluded) and name in current and current[name].shape==value.shape:current[name]=value
            model.load_state_dict(current)
            metadata=read(cached/'pretraining.json');metadata.update(shared_pretraining_cache=str(cached.relative_to(ROOT)),
                shared_weight_sha256=sha(cached/'pretrained_encoder.pt'),cache_seconds=metadata['seconds'],
                seconds=metadata['seconds'] if created else 0.,cache_created_by_this_fit=created,
                pretraining_seed=cfg.pretrain_seed,seed_scope='fixed train-only pretraining per architecture; replicate SD measures fine-tuning randomness conditional on this representation')
            save(out/'pretraining.json',metadata)
            shutil.copy2(cached/'pretraining_curve.csv',out/'pretraining_curve.csv')
    finally:restore_rng(state)
    model.pretraining=False


def uncached_pretrain(model,train,cfg,out):
    if cfg.model!='proposed' or cfg.pretrain_epochs==0:return
    state_path=out/'pretraining_state.pt';model.pretraining=True
    for name,p in model.named_parameters():p.requires_grad_(not name.startswith(('classifier.','binary.')))
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg.lr,weight_decay=cfg.weight_decay)
    # Fixed train-only holdout. No article validation/test predictors enter pretraining.
    ids=np.asarray(train.obs.ids,dtype=np.uint64)
    with np.errstate(over='ignore'):held=(ids*np.uint64(11400714819323198485))%50==0
    val=np.flatnonzero(held);fit=np.flatnonzero(~held)
    if not len(val):raise ValueError('No train-only reconstruction holdout')
    fitloader=loader(train,cfg,True,fit);valloader=loader(train,cfg,False,val)
    epoch=0;trace=[];best=None;best_value=float('inf');wait=0;elapsed=0.
    if state_path.exists():
        state=torch.load(state_path,map_location='cpu',weights_only=True);model.load_state_dict(state['current']);opt.load_state_dict(state['optimizer'])
        epoch=state['epoch'];trace=state['trace'];best=state['best'];best_value=state['best_value'];wait=state['wait'];elapsed=state['seconds'];restore_rng(state['rng'])
    start=time.perf_counter()
    remaining=[] if epoch>=cfg.pretrain_min_epochs and wait>=cfg.pretrain_patience else range(epoch+1,cfg.pretrain_epochs+1)
    for epoch in remaining:
        fitloader.sampler.epoch=epoch
        model.train();total=0.;seen=0
        for step,raw in enumerate(fitloader):
            b=device_batch(raw,cfg.device);opt.zero_grad(set_to_none=True)
            loss=pretraining_loss(model,b,train.obs.meta['families'],epoch)
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite graph pretraining loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            total+=loss.item()*len(b['y']);seen+=len(b['y'])
            if step and step%1000==0:print('PRETRAIN',out.name,'epoch',epoch,'rows',seen,'/',len(fit),flush=True)
        model.eval();hold=0.;n=0
        with torch.inference_mode():
            for raw in valloader:
                b=device_batch(raw,cfg.device);value=pretraining_loss(model,b,train.obs.meta['families'],epoch,True)
                hold+=value.item()*len(b['y']);n+=len(b['y'])
        value=hold/n
        trace.append({'epoch':epoch,'train_masked_reconstruction':total/seen,'train_only_holdout_reconstruction':value,
                      'seconds_cumulative':elapsed+time.perf_counter()-start})
        if value<best_value:best_value=value;best=copy.deepcopy(model.state_dict());wait=0
        else:wait+=1
        record_curve(out/'pretraining_curve.csv',trace)
        checkpoint(state_path,{'epoch':epoch,'current':model.state_dict(),'best':best,'best_value':best_value,'wait':wait,
            'optimizer':opt.state_dict(),'trace':trace,'seconds':elapsed+time.perf_counter()-start,'rng':rng_state()})
        print('PRETRAIN',out.name,'epoch',epoch,'loss',round(value,6),'seconds',round(elapsed+time.perf_counter()-start),flush=True)
        if epoch>=cfg.pretrain_min_epochs and wait>=cfg.pretrain_patience:break
    model.load_state_dict(best);checkpoint(out/'pretrained_encoder.pt',{'model':best,'config':asdict(cfg)})
    save(out/'pretraining.json',{'epochs':epoch,'best_train_only_holdout_loss':best_value,'seconds':elapsed+time.perf_counter()-start,
         'fit_rows':len(fit),'holdout_rows':len(val),'holdout_ids_sha256':__import__('hashlib').sha256(train.obs.ids[val].tobytes()).hexdigest(),
         'no_external_validation_or_test_used':True,'mask_families':train.obs.meta['families']})
    model.pretraining=False


def fit(train,validation,cfg,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if cfg.model not in PUBLISHED|{'proposed'}:raise ValueError('Unregistered scientific model')
    if not(1<=cfg.min_epochs<=cfg.max_epochs) or cfg.patience<1:raise ValueError('Invalid convergence budget')
    if train.obs.classes!=validation.obs.classes:raise ValueError('Native label order differs')
    if train.obs.meta['partition']!='train' or validation.obs.meta['partition']!='validation':raise ValueError('A fitting API cannot receive test data')
    recipe={'config':asdict(cfg),'train_graph':sha(train.folder/'manifest.json'),'validation_graph':sha(validation.folder/'manifest.json'),
            'classes':train.obs.classes,'feature_names':train.obs.features,'selection':'validation accuracy, then weighted-F1, then fixed-native Macro-F1'}
    with lock(out):
        if (out/'recipe.json').exists() and read(out/'recipe.json')!=recipe:raise ValueError('Existing run specification changed')
        torch.set_num_threads(cfg.threads)
        snapshot(out);save(out/'recipe.json',recipe);save(out/'environment.json',environment())
        if (out/'STATUS.json').exists() and read(out/'STATUS.json')['state']=='completed_validation_only':return read(out/'validation_metrics.json')
        save(out/'STATUS.json',{'state':'pretraining_or_fitting','test_evaluated':False,'model':cfg.model,'variant':cfg.variant})
        seed_all(cfg.seed);torch.set_num_threads(cfg.threads)
        model=make_model(cfg,train.obs.x.shape[1],len(train.obs.classes)).to(cfg.device)
        state_path=out/'training_state.pt'
        if not state_path.exists():pretrain(model,train,cfg,out)
        if cfg.model=='proposed':
            model.pretraining=False
            for name,p in model.named_parameters():p.requires_grad_(not name.startswith(('reconstruction.','protocol_reconstruction.')))
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg.lr,weight_decay=cfg.weight_decay)
        classweights=weights(train.obs.y,len(train.obs.classes),cfg.imbalance_alpha)
        weight=torch.tensor(classweights,dtype=torch.float32,device=cfg.device);benign=train.obs.classes.index('BENIGN')
        epoch=0;trace=[];best_key=None;best_state=None;best_epoch=0;wait=0;elapsed=0.
        if state_path.exists():
            state=torch.load(state_path,map_location='cpu',weights_only=True);model.load_state_dict(state['current']);optimizer.load_state_dict(state['optimizer'])
            epoch=state['epoch'];trace=state['trace'];best_key=state['best_key'];best_state=state['best'];best_epoch=state['best_epoch'];wait=state['wait'];elapsed=state['seconds'];restore_rng(state['rng'])
        training_loader=loader(train,cfg,True);validation_loader=loader(validation,cfg)
        start=time.perf_counter()
        remaining=[] if epoch>=cfg.min_epochs and wait>=cfg.patience else range(epoch+1,cfg.max_epochs+1)
        for epoch in remaining:
            training_loader.sampler.epoch=epoch
            model.train();total=0.;seen=0
            for step,raw in enumerate(training_loader):
                b=device_batch(raw,cfg.device);optimizer.zero_grad(set_to_none=True);result=model(b)
                loss=F.cross_entropy(result['logits'],b['y'],weight=weight)
                if cfg.model=='proposed' and cfg.variant!='no_binary':
                    probability=result['logits'].softmax(-1);q=result['binary'].sigmoid()
                    loss=loss+.2*F.binary_cross_entropy_with_logits(result['binary'],(b['y']!=benign).float())+.1*(q-(1-probability[:,benign])).square().mean()
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite supervised loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=loss.item()*len(b['y']);seen+=len(b['y'])
                if step and step%1000==0:print('FIT',out.name,'epoch',epoch,'rows',seen,'/',len(train),'loss',round(total/seen,6),flush=True)
            p=predict(model,validation,cfg,validation_loader);metric=quick_metrics(validation.obs.y,p)
            key=(metric['accuracy'],metric['weighted_f1'],metric['macro_f1'])
            if best_key is None or key>best_key:best_key=key;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch;wait=0
            else:wait+=1
            trace.append({'epoch':epoch,'training_objective':total/seen,**{'validation_'+k:v for k,v in metric.items()},'seconds_cumulative':elapsed+time.perf_counter()-start})
            record_curve(out/'learning_curve.csv',trace)
            checkpoint(state_path,{'epoch':epoch,'current':model.state_dict(),'best':best_state,'best_key':best_key,'best_epoch':best_epoch,'wait':wait,
               'optimizer':optimizer.state_dict(),'trace':trace,'seconds':elapsed+time.perf_counter()-start,'rng':rng_state()})
            save(out/'progress.json',trace[-1]);print('VALIDATION',out.name,trace[-1],flush=True)
            if epoch>=cfg.min_epochs and wait>=cfg.patience:break
        model.load_state_dict(best_state);model.eval();p=predict(model,validation,cfg,validation_loader)
        metric,perclass,cm=evaluate(validation.obs.y,p,train.obs.classes)
        prediction=out/'validation_predictions.npz'
        np.savez_compressed(prediction,y=validation.obs.y,probability=p,row_ids=validation.obs.ids,class_names=np.array(train.obs.classes),
                            data_manifest_sha256=sha(validation.obs.folder/'manifest.json'),model=cfg.model,variant=cfg.variant,seed=cfg.seed)
        save(out/'validation_metrics.json',metric)
        with (out/'validation_classwise.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(perclass[0]));w.writeheader();w.writerows(perclass)
        np.savetxt(out/'validation_confusion.csv',cm,delimiter=',',fmt='%d')
        checkpoint(out/'model.pt',{'model':best_state,'config':asdict(cfg),'classes':train.obs.classes,'features':train.obs.features,'best_epoch':best_epoch})
        save(out/'fit.json',{'training_seconds_including_validation':elapsed+time.perf_counter()-start,'pretraining_seconds':read(out/'pretraining.json')['seconds'] if (out/'pretraining.json').exists() else 0.,
           'epochs_run':epoch,'best_epoch':best_epoch,'stop_reason':'validation_patience' if wait>=cfg.patience and epoch>=cfg.min_epochs else 'epoch_budget_exhausted',
           'selection':recipe['selection'],'class_weights_train_only':classweights,'trainable_parameters_supervised':sum(p.numel() for p in model.parameters() if p.requires_grad),
           'prediction_sha256':sha(prediction),'new_method_is_GNN':cfg.model=='proposed'})
        save(out/'STATUS.json',{'state':'completed_validation_only','test_evaluated':False,'model':cfg.model,'variant':cfg.variant,'seed':cfg.seed})
        return metric
