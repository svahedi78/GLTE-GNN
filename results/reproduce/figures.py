"""Vector publication figures generated from actual fixed-model evidence."""
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from sklearn.metrics import roc_curve,precision_recall_curve
from sklearn.decomposition import PCA
from dataset import ROOT,read,save
from dataset import OUT,BASE,REPAIR,MODEL,PUBLISHED,ORDER,LABELS,SHORT,NATIVE,load,ABLATIONS

COLORS={MODEL:'#007F86','proposed_v1':'#798698','egraphsage_adapted':'#3366A3',
 'ne_gconv_flowview_adapted':'#D38B27','negat_supervised_adapted':'#9B5B8E','eresgat_adapted':'#BF5C45'}
CATALOG=[]


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
        'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
        'text.color':'#20364A','axes.labelcolor':'#20364A','axes.edgecolor':'#B4C3D0','xtick.color':'#405667',
        'ytick.color':'#405667','grid.color':'#E3EAF0','grid.linewidth':.6,'figure.facecolor':'white',
        'savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','legend.frameon':False,
        'legend.fontsize':8,'savefig.bbox':'tight'})


def export(fig,section,name,title,caption,reviewers=''):
    folder=OUT/section/'figures';folder.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','svg','png']:fig.savefig(folder/(name+'.'+ext),dpi=600 if ext=='png' else 150)
    plt.close(fig);CATALOG.append({'id':name,'section':section,'title':title,'caption':caption,'reviewer_items':reviewers,
        **{ext:str((folder/(name+'.'+ext)).relative_to(OUT)) for ext in ['pdf','svg','png']}})


def panel(ax,title,xlabel=None):
    ax.set_title(title,loc='left',pad=10)
    if xlabel:ax.set_xlabel(xlabel)
    ax.grid(axis='x',alpha=.7)


def node(ax,x,y,w,h,label,fc='#EDF5FA',font=9):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=.008,rounding_size=.012',fc=fc,ec='#9FB7C7',lw=.9))
    ax.text(x,y,label,ha='center',va='center',fontsize=font)


def arrow(ax,x,y,xx,yy):ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=11,color='#567184',lw=1))


def method_figures():
    fig,ax=plt.subplots(figsize=(7.4,8.0));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    node(ax,.5,.95,.89,.065,'Completed flow x ∈ R⁸¹ + anonymous, strictly past incident events')
    node(ax,.22,.825,.35,.095,'Neural event evidence\nTRAIN quantile encoding\n1377 → 128 → 128 → 9\nπ(x) = softmax(logits)','#E5F3EE',8.5)
    node(ax,.69,.825,.48,.095,'Shared event embedding\n[x, π(x)] ∈ R⁹⁰ → 32 → 32\nSelected graph inherits core weights\nSelected π columns remain zero',font=8.5)
    node(ax,.54,.65,.31,.11,'Spatial attention A_S\nhost ← event → host\nTwo host updates\nNo query-to-history edges','#EDF2FB',8.5)
    node(ax,.86,.65,.24,.11,'Temporal DAG A_T\nTwo role-aware layers\nSS / SD / DS / DD\nRelative age only','#EDF2FB',8)
    node(ax,.70,.485,.51,.10,'Cross-view attention A_F (4 heads)\nSource, destination, temporal tokens\nQuery residual + FFN → z ∈ R³²',font=8.5)
    node(ax,.20,.485,.32,.11,'Query + past type evidence\nQuery π₉; past k = 8, 32\nPast mean / std / fraction\nPast: 4 × (9 + 9 + 1) = 76','#E5F3EE',8)
    node(ax,.82,.30,.27,.075,'Native graph logits\n32 → 32 → 9',font=8.5)
    node(ax,.32,.30,.54,.105,'Neural residual readout\n[z₃₂, x₈₁/20, π₉, moments₇₆] = 198\n198 → 128 → 128 → 9','#FFF1DF',8.5)
    node(ax,.5,.135,.70,.075,'Add graph and residual logits → native 9-class argmax\nAuxiliary binary output does not gate native predictions','#E5F3EE',8.5)
    for a in [(.22,.91,.22,.88),(.69,.91,.69,.88),(.40,.825,.44,.825),(.60,.77,.55,.71),(.83,.77,.87,.71),
        (.55,.59,.60,.54),(.87,.59,.80,.54),(.22,.77,.20,.55),(.80,.43,.82,.345),(.49,.43,.45,.36),
        (.20,.425,.22,.36),(.82,.255,.63,.175),(.32,.24,.36,.175)]:arrow(ax,*a)
    ax.plot([.045,.012,.012],[.95,.95,.30],color='#567184',lw=.8);arrow(ax,.012,.30,.04,.30)
    ax.text(-.005,.54,'query flow x',rotation=90,ha='left',va='center',fontsize=8)
    ax.text(.5,.025,'All flow labels are targets only. Fixed selected inference; no true-label messages.',ha='center',fontsize=8)
    export(fig,'main','F01_selected_architecture','Selected GNN with graph-local type-evidence readout',
        'Exact selected inference path. The graph inherits the original seed29 core encoder; the event MLP and residual readout were TRAIN-supervised. The nine appended evidence columns remain zero in the selected graph embedding, so neural type evidence acts through the graph-local pooling/readout branch. This is native completed-flow typing, not future attack forecasting.','R1-01; R2-10; R2-11; R2-12; R2-29')
    fig,axes=plt.subplots(2,3,figsize=(7.4,5.7),constrained_layout=True)
    descriptions={MODEL:['Host–event incidence + event DAG','Spatial + temporal + cross-view attention','Native graph logits + type-evidence residual'],
        'proposed_v1':['Host–event incidence + event DAG','Spatial + temporal + cross-view attention','Native graph classifier'],
        PUBLISHED[0]:['Host communication multigraph','Two mean node–edge layers','Concatenated endpoint decision'],
        PUBLISHED[1]:['Host communication multigraph','Multiplicative node–edge messages','Two-depth endpoint readout'],
        PUBLISHED[2]:['Host communication multigraph','Edge-conditioned additive attention','Supervised endpoint classifier'],
        PUBLISHED[3]:['Flow line graph','Two residual GAT stages','Flow residual + native classifier']}
    for ax,model in zip(axes.flat,[MODEL,'proposed_v1']+PUBLISHED):
        ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1));ax.set_title('\n'.join(textwrap.wrap(LABELS[model],25)),fontsize=9)
        for y,label in zip([.79,.49,.19],descriptions[model]):node(ax,.5,y,.88,.20,'\n'.join(textwrap.wrap(label,25)),font=8)
        arrow(ax,.5,.68,.5,.60);arrow(ax,.5,.38,.5,.30)
    export(fig,'main','F02_graph_architecture_comparison','Graph structures and operators',
        'Implemented operators under the common bounded observation protocol. NE-GConv is a substantive flow-view adaptation; NEGAT is the supervised encoder, not full NEGSC. Published source/adaptation details are in Table T02.','R1-01; R2-01; R2-02; R2-19')


def overall(frame):
    chosen=frame[frame.dataset.eq('cicddos')&frame.model.isin(ORDER)&frame.scope.isin(['main','selected_single_development_run'])]
    fig,axes=plt.subplots(1,3,figsize=(7.4,3.8),sharey=True,constrained_layout=True)
    rng=np.random.default_rng(44)
    for ax,(key,title) in zip(axes,[('accuracy','Accuracy'),('weighted_f1','Weighted F1'),('macro_f1','Native Macro F1')]):
        for j,model in enumerate(ORDER):
            v=chosen[chosen.model.eq(model)][key].to_numpy()*100;mean=v.mean();sd=v.std(ddof=1) if len(v)>1 else None
            if sd is not None:ax.errorbar(mean,j,xerr=sd,fmt='none',ecolor=COLORS[model],capsize=3,lw=1.5)
            ax.scatter(v,j+rng.uniform(-.075,.075,len(v)),s=21,facecolor='white',edgecolor=COLORS[model],zorder=3)
            ax.scatter([mean],[j],s=63 if model==MODEL else 35,color=COLORS[model],marker='D' if model==MODEL else 'o',zorder=4)
            ax.annotate(f'{mean:.2f}',(mean,j),xytext=(0,-16),textcoords='offset points',ha='center',fontsize=8)
        ax.set_yticks(range(5),[SHORT[m] for m in ORDER]);ax.set_ylim(4.5,-.65);ax.set_xlim(35,91);panel(ax,title,'Score (%)')
    export(fig,'main','F03_CIC_main_comparison','CIC native multiclass comparison',
        'Diamonds: selected single development run. Published graph methods: mean ± sample SD and individual seeds17/29/43. Selected weights received additional development data; no seed SD is assigned to the singleton.','R2-02; R2-13; R2-15')
    for key,title,name in [('accuracy','UNSW overall accuracy','S01_UNSW_accuracy'),('weighted_f1','UNSW aggregate precision / recall / F1','S02_UNSW_overall_metrics')]:
        order=['proposed_v1']+PUBLISHED;g=frame[frame.dataset.eq('unsw')&frame.scope.eq('main')]
        fig,ax=plt.subplots(figsize=(7.2,3.3),constrained_layout=True)
        keys=[key] if key=='accuracy' else ['weighted_precision','weighted_recall','weighted_f1','macro_f1']
        offsets=np.linspace(-.27,.27,len(keys)) if len(keys)>1 else [0]
        for k,off in zip(keys,offsets):
            for j,m in enumerate(order):
                v=g[g.model.eq(m)][k].to_numpy()*100
                ax.errorbar(v.mean(),j+off,xerr=v.std(ddof=1),fmt=['o','s','D','^'][keys.index(k)],color=COLORS[m],capsize=2,ms=5,
                    label=k.replace('_',' ').title() if j==0 else None)
        ax.set_yticks(range(5),[SHORT[m] for m in order]);ax.set_ylim(4.5,-.6);panel(ax,title,'Score (%)');ax.set_xlim((94,98) if key=='accuracy' else (0,103))
        if len(keys)>1:
            handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.06),ncol=4,fontsize=8)
        export(fig,'supplementary_unsw',name,title,
            'Supplementary aggregate results only, mean ± sample SD across three seeds. The tested proposal is the core GNN; the CIC evidence extension was not fitted on UNSW. No UNSW ablation is shown.','R2-09; R2-13')


def class_figures(items,perclass):
    matrix=[];sd=[]
    for model in ORDER:
        g=perclass[perclass.model.eq(model)&perclass.scope.isin(['main','selected_single_development_run'])]
        matrix.append([g[g['class'].str.removeprefix('DrDoS_').eq(name)].f1.mean() for name in NATIVE])
        sd.append([g[g['class'].str.removeprefix('DrDoS_').eq(name)].f1.std() for name in NATIVE])
    matrix=np.array(matrix);fig,ax=plt.subplots(figsize=(7.4,3.6),constrained_layout=True)
    im=ax.imshow(matrix,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
    for i in range(5):
        for j in range(9):ax.text(j,i,f'{100*matrix[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if matrix[i,j]>.57 else '#20364A')
    ax.set(xticks=range(9),xticklabels=NATIVE,yticks=range(5),yticklabels=[SHORT[m] for m in ORDER]);ax.tick_params(axis='x',rotation=35)
    cb=fig.colorbar(im,ax=ax,shrink=.8);cb.set_label('Native class F1');ax.set_title('Attack-type performance on every native class',loc='left')
    export(fig,'main','F04_CIC_class_F1_comparison','Native class F1 comparison',
        'Every CIC class is retained. Baseline cells average the three independent fine-tuning seed results; selected GNN cells are one run. Support and seed-level values are supplied in the tables.','R2-07; R2-13; R2-26')
    selected=next(e for e in items if e['model']==MODEL);y,p,ids,classes=load(selected);pred=p.argmax(1);cm=np.bincount(y*9+pred,minlength=81).reshape(9,9)
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.8),constrained_layout=True)
    normalized=cm/np.maximum(cm.sum(1,keepdims=True),1)
    im=axes[0].imshow(normalized,vmin=0,vmax=1,cmap='Blues')
    for i in range(9):
        for j in range(9):
            if normalized[i,j]>=.01:axes[0].text(j,i,f'{100*normalized[i,j]:.0f}',ha='center',va='center',fontsize=6.9,color='white' if normalized[i,j]>.55 else '#20364A')
    axes[0].set(xticks=range(9),xticklabels=NATIVE,yticks=range(9),yticklabels=NATIVE,xlabel='Predicted type',ylabel='Native type');axes[0].tick_params(axis='x',rotation=55,labelsize=7.5);axes[0].tick_params(axis='y',labelsize=7.5);axes[0].set_title('(a) Row-normalized confusion (%)',loc='left',fontsize=9)
    error=cm.copy();np.fill_diagonal(error,0);pairs=np.dstack(np.unravel_index(np.argsort(error.ravel())[::-1][:8],error.shape))[0];values=[error[i,j] for i,j in pairs]
    axes[1].barh(range(8),values,color=['#D38B27' if i in [7,8] else '#3366A3' for i,j in pairs],height=.62)
    axes[1].set_yticks(range(8),[NATIVE[i]+' → '+NATIVE[j] for i,j in pairs],fontsize=8);axes[1].invert_yaxis();panel(axes[1],'(b) Largest observed error flows','Misclassified flows')
    export(fig,'main','F05_selected_confusion_and_errors','Selected-model confusion and dominant errors',
        'Confusion cells are percentages of each native true class; exact integer counts and all supports accompany the figure. Error bars list the eight largest ordered misclassification counts.','R2-07; R2-13; R2-26')
    fig,axes=plt.subplots(2,3,figsize=(7.4,6.6),constrained_layout=True)
    for ax,model in zip(axes.flat,ORDER):
        e=selected if model==MODEL else next(e for e in items if e['dataset']=='cicddos' and e['model']==model and e['seed']==17 and e['scope']=='main')
        yy,pp,_,_=load(e);cc=np.bincount(yy*9+pp.argmax(1),minlength=81).reshape(9,9);v=cc/cc.sum(1,keepdims=True);ax.imshow(v,vmin=0,vmax=1,cmap='Blues');ax.set_title(SHORT[model]+('' if model==MODEL else ' · seed17'),fontsize=9)
        ax.set(xticks=range(9),xticklabels=NATIVE,yticks=range(9),yticklabels=NATIVE);ax.tick_params(labelsize=6.3,axis='x',rotation=70);ax.tick_params(axis='y',labelsize=6.3)
    axes.flat[-1].axis('off')
    export(fig,'appendix_cic','C01_comparator_confusion_matrices','Prespecified comparator confusion matrices',
        'All rows normalized to the native true-class support. Comparator panels use the prespecified seed17, never a test-selected best seed. The full three-seed comparison remains Figure F03.','R2-02; R2-07')


def curves(items):
    selected=next(e for e in items if e['model']==MODEL);y,p,_,_=load(selected);truth=np.eye(9,dtype=int)[y]
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.6),constrained_layout=True)
    for model in ORDER:
        e=selected if model==MODEL else next(e for e in items if e['dataset']=='cicddos' and e['model']==model and e['seed']==17 and e['scope']=='main')
        yy,pp,_,_=load(e);t=np.eye(9,dtype=int)[yy];fpr,tpr,_=roc_curve(t.ravel(),pp.ravel());pr,re,_=precision_recall_curve(t.ravel(),pp.ravel())
        axes[0].plot(fpr,tpr,color=COLORS[model],lw=2 if model==MODEL else 1.3,label=SHORT[model]);axes[1].plot(re,pr,color=COLORS[model],lw=2 if model==MODEL else 1.3)
    axes[0].plot([0,1],[0,1],'--',color='#9CAAB5',lw=.8);axes[0].set(xlabel='False positive rate',ylabel='True positive rate',xlim=(0,1),ylim=(0,1.02));axes[1].set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.02));axes[0].set_title('(a) Micro one-vs-rest ROC',loc='left');axes[1].set_title('(b) Micro one-vs-rest precision–recall',loc='left');axes[1].legend(handles=axes[0].lines[:-1],labels=[SHORT[m] for m in ORDER],loc='lower left',fontsize=7.6)
    export(fig,'main','F06_multiclass_ROC_PR','Native multiclass discrimination',
        'Micro OvR curves flatten the nine-column native indicator and probability matrices. Published comparator curves use prespecified seed17. AP is average precision, not a separately trapezoid-integrated PR area. Native typing accuracy/F1 remain primary.','R2-02; R2-13')
    colors=plt.get_cmap('tab10').colors
    for kind in ['ROC','PR']:
        fig,axes=plt.subplots(3,3,figsize=(7.4,7.1),constrained_layout=True)
        for k,ax in enumerate(axes.flat):
            if kind=='ROC':a,b,_=roc_curve(truth[:,k],p[:,k]);ax.plot(a,b,color=colors[k],lw=1.8);ax.plot([0,1],[0,1],'--',color='#B9C5CF',lw=.8);ax.set(xlabel='FPR',ylabel='TPR')
            else:pr,re,_=precision_recall_curve(truth[:,k],p[:,k]);ax.plot(re,pr,color=colors[k],lw=1.8);ax.axhline(truth[:,k].mean(),ls='--',color='#B9C5CF',lw=.8);ax.set(xlabel='Recall',ylabel='Precision')
            ax.set(xlim=(0,1),ylim=(0,1.02));ax.set_title(NATIVE[k]+f' · n={truth[:,k].sum():,}',fontsize=9)
        export(fig,'appendix_cic','C02_native_ROC' if kind=='ROC' else 'C03_native_PR','Selected model: per-class '+kind,
            'Native one-vs-rest curves for every class, including low-support benign/attack types. Dashed ROC line is chance; dashed PR line is the class prevalence. No native class is discarded.','R2-07; R2-13')
    pred=p.argmax(1);confidence=p.max(1);correct=pred==y
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.4),constrained_layout=True)
    bins=np.linspace(0,1,16);xs=[];ys=[];counts=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        keep=(confidence>=lo)&(confidence<(hi if hi<1 else 1.00001))
        if keep.any():xs.append(confidence[keep].mean());ys.append(correct[keep].mean());counts.append(keep.sum())
    axes[0].plot([0,1],[0,1],'--',color='#ADBCC7');axes[0].scatter(xs,ys,s=20+np.sqrt(counts),color=COLORS[MODEL],alpha=.85);axes[0].set(xlim=(0,1),ylim=(0,1),xlabel='Mean maximum native probability',ylabel='Observed native accuracy');axes[0].set_title('(a) Reliability · 15 equal-width bins',loc='left',fontsize=9)
    axes[1].hist([confidence[correct],confidence[~correct]],bins=np.linspace(0,1,26),label=['Correct','Incorrect'],color=['#007F86','#D38B27'],histtype='step',density=True,lw=1.8);axes[1].set(xlabel='Maximum native probability',ylabel='Density');axes[1].legend();axes[1].set_title('(b) Confidence of correct / wrong decisions',loc='left',fontsize=9)
    export(fig,'appendix_cic','C04_calibration_confidence','Confidence and calibration',
        'Descriptive native reliability on the fixed exposed test, without post hoc probability calibration or threshold selection. Marker area reflects bin count; empty bins are omitted.','R2-13; R2-23')
    order=np.argsort(-confidence,kind='stable');coverage=np.arange(1,len(y)+1)/len(y);risk=1-np.cumsum(correct[order])/np.arange(1,len(y)+1)
    fig,ax=plt.subplots(figsize=(5.4,3.4),constrained_layout=True);ax.plot(coverage*100,risk*100,color=COLORS[MODEL],lw=2);ax.fill_between(coverage*100,0,risk*100,color=COLORS[MODEL],alpha=.10);ax.set(xlabel='Coverage retained by confidence (%)',ylabel='Native error rate (%)',xlim=(0,100));ax.grid(alpha=.6);ax.set_title('Descriptive risk–coverage profile',loc='left')
    export(fig,'appendix_cic','C05_risk_coverage','Selective-prediction diagnostic',
        'Rows are sorted by maximum native probability only. No rejection threshold is selected, and the reported primary accuracy uses 100% coverage. This plot does not replace full-cohort results.','R2-13; R2-23')


def training_and_controls(frame):
    curve=pd.read_csv(REPAIR/'readout_lr0001/learning_curve.csv');event=pd.read_csv(REPAIR/'event_lr0001/learning_curve.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.4),constrained_layout=True)
    for ax,data,title,best in [(axes[0],event,'(a) Native event-evidence encoder',17),(axes[1],curve,'(b) Selected residual readout',26)]:
        ax.plot(data.epoch,data.development_accuracy*100,color=COLORS[MODEL],lw=1.8,label='Development accuracy');ax.plot(data.epoch,data.development_weighted_f1*100,color='#3366A3',lw=1.3,label='Development weighted F1');ax.axvline(best,color='#D38B27',ls='--',lw=1,label='Selected epoch');ax.set(xlabel='Training epoch',ylabel='Fresh development score (%)');ax.set_title(title,loc='left',fontsize=9);ax.grid(alpha=.5)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.06),ncol=3,fontsize=8)
    export(fig,'main','F07_selected_training_curves','Learning and selected checkpoints',
        'Actual recorded curves for the selected TRAIN-supervised event encoder and residual readout; selection uses the fresh development cohort. Test scores are not training curves. The selected graph encoder was inherited from its earlier train-only pretrained core.','R2-03; R2-04')
    g=frame[frame.dataset.eq('cicddos')&((frame.scope.eq('v1_ablation'))|(frame.model.eq('proposed_v1')&frame.scope.eq('main')&frame.seed.eq(17)))].copy();g['label']=g.variant.map(ABLATIONS)
    fig,axes=plt.subplots(1,3,figsize=(7.4,5.8),sharey=True,constrained_layout=True)
    for ax,(key,title) in zip(axes,[('accuracy','Accuracy'),('weighted_f1','Weighted F1'),('macro_f1','Macro F1')]):
        base=float(g[g.variant.eq('full')][key].iloc[0])*100
        for j,(_,row) in enumerate(g.iterrows()):
            value=row[key]*100;ax.plot([base,value],[j,j],color='#C5D2DC',lw=1.2);ax.scatter(value,j,color=COLORS['proposed_v1'] if row.variant=='full' else ('#007F86' if value>=base else '#BF5C45'),s=33,zorder=3)
        ax.axvline(base,color='#798698',ls='--',lw=.8);ax.set_yticks(range(len(g)),g.label.tolist(),fontsize=8);ax.invert_yaxis();panel(ax,title,'Score (%)')
    export(fig,'main','F08_CIC_core_ablations','Retrained core-GNN component controls',
        'CIC only, seed17. Dashed line is the matched full core GNN, not the selected type-evidence extension. Every registered core component/control is shown, including variants that improve performance. Single-seed differences have no seed SD.','R2-14; R2-24')
    probes=pd.DataFrame(read(BASE/'measurements/fixed_weight_readout_probes.json')['rows']);full=probes[probes.probe.eq('full')].iloc[0]
    labels={'no_readout_residual':'No neural readout residual','uniform_query_evidence':'Uniform query evidence','empty_past_evidence':'Empty past type evidence','zero_query_flow_in_readout':'Zero query-flow readout block','zero_graph_state_in_readout':'Zero graph-state readout block'}
    g=probes[probes.probe.ne('full')];fig,ax=plt.subplots(figsize=(7.2,3.6),constrained_layout=True)
    for off,key,marker,color in [(-.12,'accuracy','o','#007F86'),(.12,'weighted_f1','s','#3366A3')]:
        ax.scatter(100*(g[key]-full[key]),np.arange(len(g))+off,marker=marker,color=color,label=key.replace('_',' ').title(),s=38)
    ax.axvline(0,color='#9CABBA',lw=1);ax.set_yticks(range(len(g)),[labels[n] for n in g.probe],fontsize=8.5);ax.invert_yaxis();panel(ax,'Frozen selected readout: missing-input probes','Change from full selected model (percentage points)')
    handles,legends=ax.get_legend_handles_labels();fig.legend(handles,legends,loc='lower center',bbox_to_anchor=(.5,-.06),ncol=2,fontsize=8)
    export(fig,'appendix_cic','C06_selected_readout_sensitivity','Fixed selected-model input sensitivity',
        'Post hoc fixed-weight missing-input probes, not retrained ablations. The native graph baseline is retained when a residual input block is zeroed. These scores are descriptive and never select model settings.','R2-14; R2-24')


def representations():
    z=np.load(BASE/'measurements/selected_representations.npz');rng=np.random.default_rng(20261201);y=z['y'];indices=np.concatenate([rng.choice(np.flatnonzero(y==k),min(250,int((y==k).sum())),replace=False) for k in range(9)])
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.8),constrained_layout=True);colors=plt.get_cmap('tab10').colors
    for ax,key,title in [(axes[0],'graph_z','(a) Graph representation (32D)'),(axes[1],'decision_hidden','(b) Residual decision representation (128D)')]:
        pca=PCA(n_components=2);points=pca.fit_transform(z[key][indices])
        for k in range(9):
            chosen=y[indices]==k;ax.scatter(points[chosen,0],points[chosen,1],s=7,alpha=.55,color=colors[k],label=NATIVE[k],rasterized=True)
        ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)');ax.set_title(title,loc='left',fontsize=9)
    handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.10),ncol=5,markerscale=2,fontsize=8)
    export(fig,'appendix_cic','C07_learned_representation_PCA','Actual learned representations',
        'Post hoc PCA of actual frozen-model activations, at most 250 fixed-seed randomly selected rows per class for readability. Class-balanced visualization does not change the full-cohort evaluation. Projection is descriptive, not a separability or generalization proof.','R2-10; R2-23; R2-24')
    a=np.load(BASE/'measurements/cross_view_attention.npz');fig,axes=plt.subplots(3,3,figsize=(7.4,6.3),constrained_layout=True)
    for k,ax in enumerate(axes.flat):
        value=a['weights'][k];ax.imshow(value,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
        for i in range(4):
            for j in range(3):ax.text(j,i,f'{value[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if value[i,j]>.58 else '#20364A')
        ax.set(xticks=range(3),xticklabels=['Source','Dest.','Time'],yticks=range(4),yticklabels=['H1','H2','H3','H4']);ax.set_title(NATIVE[k],fontsize=9)
    export(fig,'appendix_cic','C08_actual_cross_view_attention','Observed cross-view attention weights',
        'Actual four-head attention to source/destination/temporal tokens for the first canonical test row of each class, selected independently of prediction success. These describe the graph branch only; they are not causal explanations or importance weights for the additional residual head.','R2-10; R2-24')
    values=z['readout_inputs'];fig,axes=plt.subplots(1,2,figsize=(7.4,3.6),constrained_layout=True)
    for ax,mat,title in [(axes[0],values[:,113:122],'(a) Query learned-type probability'),(axes[1],values[:,-76:].reshape(-1,4,19)[:,2,:9],'(b) Source past-type mean (k=32)')]:
        means=np.array([mat[y==k].mean(0) for k in range(9)]);im=ax.imshow(means,vmin=0,vmax=1,cmap='YlGnBu');ax.set(xticks=range(9),xticklabels=NATIVE,yticks=range(9),yticklabels=NATIVE);ax.tick_params(axis='x',rotation=60,labelsize=7);ax.tick_params(axis='y',labelsize=7);ax.set_title(title,loc='left',fontsize=9)
    fig.colorbar(im,ax=axes,shrink=.75,label='Mean learned probability')
    export(fig,'appendix_cic','C09_query_and_past_evidence','Neural type evidence before the residual decision',
        'Actual predicted event probabilities, averaged by the true native class for descriptive analysis only. No true historical label is a model input; the past representation pools only predictions from available past flow features.','R2-10; R2-24')


def costs_and_data():
    profile=pd.read_csv(OUT/'main/tables/T07_computational_profile.csv');g=profile[profile.status.eq('measured')&profile.device.eq('cpu')&profile.batch_size.eq(256)&profile.model.isin(ORDER)]
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.6),constrained_layout=True)
    for model in ORDER:
        row=g[g.model.eq(model)].iloc[0];j=ORDER.index(model);axes[0].barh(j,row.active_parameters/1000,color=COLORS[model],height=.6)
        axes[1].scatter(row.cached_pipeline_p50_ms,j,color=COLORS[model],s=42);axes[1].plot([row.forward_p50_ms,row.fresh_graph_pipeline_p50_ms],[j,j],color=COLORS[model],lw=2,alpha=.6)
        axes[1].scatter([row.forward_p50_ms,row.fresh_graph_pipeline_p50_ms],[j,j],color=COLORS[model],s=24,marker='|')
    for ax in axes:ax.set_yticks(range(5),[SHORT[m] for m in ORDER],fontsize=8);ax.invert_yaxis();ax.grid(axis='x',alpha=.6)
    axes[0].set(xlabel='Forward-active parameters (thousands)',title='(a) Model size');axes[1].set(xlabel='CPU batch latency (ms) · batch256',title='(b) Forward → cached → fresh graph');axes[1].set_xscale('log')
    export(fig,'main','F09_measured_model_cost','Model size and measured inference cost',
        'Baseline seed17 representatives and selected singleton on the same recorded machine. Latency dots show cached pipeline medians; interval endpoints are forward-only and freshly built graph pipelines, not confidence intervals. Parsing and normalization are excluded.','R2-16; R2-30')
    p=profile[profile.model.eq(MODEL)&profile.status.eq('measured')];fig,axes=plt.subplots(1,2,figsize=(7.4,3.3),constrained_layout=True)
    for device,color in [('cpu','#007F86'),('cuda','#9B5B8E')]:
        q=p[p.device.eq(device)].sort_values('batch_size')
        if not len(q):continue
        axes[0].plot(q.batch_size,q.forward_qps,marker='o',label=device.upper()+' · forward',color=color)
        axes[0].plot(q.batch_size,q.cached_pipeline_qps,marker='s',ls='--',label=device.upper()+' · cached',color=color)
        axes[1].plot(q.batch_size,q.fresh_graph_pipeline_p50_ms/q.batch_size,marker='o',color=color,label=device.upper())
    for ax in axes:ax.set_xscale('log',base=2);ax.set_yscale('log');ax.grid(alpha=.5);ax.set_xlabel('Query batch size');ax.legend(fontsize=7.5)
    axes[0].set(ylabel='Queries per second',title='(a) Measured throughput');axes[1].set(ylabel='Fresh-pipeline milliseconds per query',title='(b) Amortized prediction cost')
    export(fig,'appendix_cic','C10_latency_scalability','Selected-model batch scaling',
        'Actual CPU/GPU measurements at available batch sizes; host-budget omissions/OOM remain absent. A cached or batch forward rate is not evidence of full-stream real-time deployment. Empirical timing repetition counts and p95 are in T07.','R2-16; R2-30')
    supports=pd.read_csv(OUT/'appendix_cic/tables/A04_CIC_class_supports.csv');fig,axes=plt.subplots(1,2,figsize=(7.4,3.5),constrained_layout=True)
    x=np.arange(9)
    for j,(role,color) in enumerate([('train','#007F86'),('validation','#3366A3'),('test','#D38B27')]):
        q=supports[supports.role.eq(role)];axes[0].bar(x+(j-1)*.25,q['count'],width=.23,color=color,label=role.title());axes[1].plot(x,q.fraction*100,marker=['o','s','D'][j],color=color,label=role.title())
    for ax in axes:ax.set_xticks(x,NATIVE,rotation=50,ha='right',fontsize=8);ax.grid(axis='y',alpha=.5)
    axes[0].set_yscale('log');axes[0].set(ylabel='Native class support (log)',title='(a) Exact support');axes[1].set(ylabel='Share of partition (%)',title='(b) Actual class composition');axes[0].legend(fontsize=7.5)
    export(fig,'appendix_cic','C11_native_support_and_composition','Native support and partition composition',
        'Original TRAIN/validation/test class counts and fractions; all nine classes are retained. The grouped protocol does not imply a stratified nominal 80/10/10 split.','R2-03; R2-07; R2-08; R2-17')
    rec=pd.read_csv(OUT/'appendix_cic/tables/A10_normalized_predictor_recurrence.csv');fig,axes=plt.subplots(1,2,figsize=(7.4,3.3),constrained_layout=True)
    for model in ORDER:
        q=rec[rec.model.eq(model)];axes[1].plot(q.normalized_decimals,q.accuracy*100,marker='o',color=COLORS[model],label=SHORT[model])
    q=rec[rec.model.eq(MODEL)];axes[0].plot(q.normalized_decimals,q.retention*100,'o-',color=COLORS[MODEL]);axes[0].set(xlabel='Normalized predictor rounding decimals',ylabel='Rows retained (%)',ylim=(0,103),title='(a) Diagnostic cohort retention');axes[1].set(xlabel='Normalized predictor rounding decimals',ylabel='Conditional native accuracy (%)',title='(b) Scores on the retained subset');axes[1].legend(fontsize=6.8)
    export(fig,'appendix_cic','C12_predictor_recurrence_sensitivity','Predictor-equality diagnostic',
        'Post hoc normalized/clipped predictor equality to TRAIN, with retained class supports in A10. These are diagnostic subsets, not replacement test results, and do not exhaust near-duplicate or graph-equivalence leakage.','R2-08')


def build(items,frame,perclass):
    style();method_figures();overall(frame);class_figures(items,perclass);curves(items)
    training_and_controls(frame);representations();costs_and_data();additional_evidence()
    save(OUT/'figure_catalog.json',CATALOG)
    return CATALOG


def additional_evidence():
    d=pd.read_csv(OUT/'appendix_cic/tables/A08_paired_block_differences.csv');fig,axes=plt.subplots(1,3,figsize=(7.4,3.8),sharey=True,constrained_layout=True)
    for ax,key,title in zip(axes,['accuracy','weighted_f1','macro_f1'],['Accuracy','Weighted F1','Macro F1']):
        g=d[d.metric.eq(key)]
        for j,(_,r) in enumerate(g.iterrows()):ax.plot([r.lower_95_pp,r.upper_95_pp],[j,j],color='#3366A3',lw=2);ax.scatter(r.difference_mean_pp,j,color='#007F86',s=36,zorder=3)
        ax.axvline(0,color='#9CABBA',ls='--',lw=.8);ax.set_yticks(range(4),g.reference.tolist(),fontsize=8);ax.invert_yaxis();panel(ax,title,'Paired difference (pp)')
    export(fig,'appendix_cic','C13_paired_temporal_block_intervals','Conditional paired temporal-block differences',
        'Selected GNN minus prespecified seed17 comparators, 2000 paired resamples of observed 60-second blocks. These are conditional descriptive intervals, not seed SD or independent-capture significance tests.','R2-15')
    g=np.load(BASE/'measurements/example_graph.npz');relative=g['relative_seconds'];src=g['source'];dst=g['destination'];n=len(src);hosts=np.unique(np.r_[src,dst]);mapping={v:i for i,v in enumerate(hosts)}
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.8),constrained_layout=True)
    ax=axes[0];ax.set_title('(a) Actual anonymous incidence graph',loc='left',fontsize=9);ax.axis('off');ax.set(xlim=(0,1),ylim=(-.1,1.1));event_y=np.linspace(.03,.97,n-1)
    host_y=np.linspace(.15,.85,len(hosts));positions={h:((.1 if (src[:-1]==h).sum()>=(dst[:-1]==h).sum() else .9),host_y[k]) for k,h in enumerate(hosts)}
    for k in range(n-1):
        sx,sy=positions[src[k]];dx,dy=positions[dst[k]]
        ax.plot([sx,.55],[sy,event_y[k]],color='#3366A3',lw=.6,alpha=.45)
        ax.plot([.55,dx],[event_y[k],dy],color='#D38B27',lw=.6,alpha=.45)
    ax.scatter(np.full(n-1,.55),event_y,s=11,color='#007F86',zorder=3)
    for k,h in enumerate(hosts):
        # A host is placed on its observed side; physical codes are never features.
        x,hy=positions[h];ax.scatter(x,hy,s=95,marker='s',color='#20364A',zorder=4);ax.text(x,hy+.065,'H'+str(k),ha='center',fontsize=8)
    ax.text(.55,1.04,f'{n-1} observed historical flows',ha='center',fontsize=8)
    ax=axes[1];ax.set_title('(b) Actual temporal readout ancestors',loc='left',fontsize=9)
    keep=np.arange(max(0,n-17),n);ys=np.arange(len(keep))%3;lookup={int(v):i for i,v in enumerate(keep)}
    for a,b,r in zip(g['send'],g['recv'],g['roles']):
        if a==b or int(a) not in lookup or int(b) not in lookup:continue
        ia,ib=lookup[int(a)],lookup[int(b)];ax.annotate('',xy=(relative[b]*1000,ys[ib]),xytext=(relative[a]*1000,ys[ia]),arrowprops=dict(arrowstyle='->',color='#A7B7C7',lw=.45,alpha=.35))
    ax.scatter(relative[keep[:-1]]*1000,ys[:-1],color='#3366A3',s=23,zorder=3);ax.scatter([0],[ys[-1]],marker='D',s=55,color='#D38B27',zorder=4,label='Query')
    ax.set(xlabel='Recorded availability relative to query (ms)',yticks=[],ylim=(-.4,2.6));ax.legend(loc='upper left',fontsize=7.5);ax.grid(axis='x',alpha=.4)
    export(fig,'appendix_cic','C14_actual_observation_graph','Actual bounded observation graph',
        'A deterministically selected middle SSDP query. Spatial panel uses every recorded past flow; temporal panel displays only the last17 event nodes for legibility and their actual retained edges. The query has incoming history only. Anonymous host codes determine incidence, never learned identity values.','R1-01; R2-05; R2-10')
