"""Run --check to verify included metrics; omit it to redraw all figures."""
import sys,numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,f1_score
from dataset import ROOT,BASE,read,load
items=read(BASE/'entries.json');frame=pd.read_csv(BASE/'aggregate_metrics.csv')
assert not any(e['dataset']=='unsw' and e['scope']!='main' for e in items)
for entry in items:
 y,p,ids,classes=load(entry);row=frame[frame.id.eq(entry['id'])].iloc[0]
 assert p.shape==(len(y),len(classes)) and len(np.unique(ids))==len(ids)
 assert abs(accuracy_score(y,p.argmax(1))-row.accuracy)<1e-12
 assert abs(f1_score(y,p.argmax(1),labels=np.arange(len(classes)),average='weighted',zero_division=0)-row.weighted_f1)<1e-12
print('Verified',len(items),'fixed native multiclass evaluations; no UNSW ablation.')
if '--check' not in sys.argv:
 from figures import build
 classes=pd.read_csv(BASE/'CIC_class_metrics.csv');build(items,frame,classes)
 print('Regenerated publication figures.')
