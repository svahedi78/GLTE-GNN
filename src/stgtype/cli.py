"""Explicit data preparation, training, inference and paper verification commands."""
import argparse,subprocess,sys
from pathlib import Path
from .io import ROOT,read,save


def main():
    parser=argparse.ArgumentParser(prog='stgtype');sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('verify-results');sub.add_parser('figures')
    data=sub.add_parser('prepare');data.add_argument('--dataset',choices=['cicddos','unsw'],required=True);data.add_argument('--raw-dir',type=Path,required=True);data.add_argument('--output',type=Path);data.add_argument('--parts',nargs='+',default=['train','validation','test']);data.add_argument('--cache-dir',type=Path)
    inf=sub.add_parser('infer');inf.add_argument('--id',default='all');inf.add_argument('--prepared-root',type=Path);inf.add_argument('--device',default='recorded',choices=['recorded','cpu','cuda']);inf.add_argument('--output',type=Path,default=ROOT/'runs/replay');inf.add_argument('--checkpoint',type=Path)
    train=sub.add_parser('train-core');train.add_argument('--model-key',required=True);train.add_argument('--prepared-root',type=Path,default=ROOT/'data/prepared');train.add_argument('--output',type=Path);train.add_argument('--device',default='cpu')
    selected=sub.add_parser('train-selected');selected.add_argument('--prepared-root',type=Path,default=ROOT/'data/prepared');selected.add_argument('--output',type=Path,default=ROOT/'runs/selected');selected.add_argument('--parent-run',type=Path);selected.add_argument('--reuse-event',action='store_true')
    args=parser.parse_args()
    if args.command in ['verify-results','figures']:
        extra=['--check'] if args.command=='verify-results' else []
        subprocess.run([sys.executable,'-B',str(ROOT/'results/paper/reproduce/regenerate.py'),*extra],check=True)
    elif args.command=='prepare':
        from .prepare import prepare
        prepare(args.dataset,args.raw_dir,args.output,tuple(args.parts),args.cache_dir)
    elif args.command=='infer':
        from .runtime import registry,infer
        rows=[e for e in registry()['evaluations'] if args.id in ['all',e['id']]]
        if not rows:raise ValueError('Unknown paper evaluation ID')
        if args.checkpoint and len(rows)!=1:raise ValueError('Checkpoint override requires a single evaluation ID')
        checks=[]
        for entry in rows:
            check=infer(entry,args.prepared_root,args.device,args.output,args.checkpoint);checks.append(check);save(args.output/'SUMMARY.json',checks);print(check,flush=True)
    elif args.command=='train-core':
        from dataclasses import replace
        from .runtime import registry
        from .data import Observations
        from .graph import prepare_graph,GraphConfig
        from .train import TrainConfig,fit
        meta=registry()['models'][args.model_key]
        if meta['model_type']=='selected':raise ValueError('Use train-selected for the evidence readout')
        cfg=replace(TrainConfig(**meta['config']),device=args.device)
        data=args.prepared_root/meta['dataset'];train=prepare_graph(Observations(data/'train'),GraphConfig());val=prepare_graph(Observations(data/'validation'),GraphConfig())
        target=args.output or ROOT/'runs'/args.model_key
        if target.resolve().is_relative_to((ROOT/'artifacts').resolve()):raise ValueError('Published checkpoints are read-only; write training to runs/')
        fit(train,val,cfg,target)
    elif args.command=='train-selected':
        from .selected_training import train_selected
        train_selected(args.prepared_root,args.output,args.parent_run,args.reuse_event)


if __name__=='__main__':main()
