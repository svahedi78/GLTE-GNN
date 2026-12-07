"""Rebuild frozen native observations from pinned raw rows; never resplit by score."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from .io import ROOT,read,save,sha
from .data import feature_families,Observations

UNSW_COLS=('srcip sport dstip dsport proto state dur sbytes dbytes sttl dttl sloss dloss service sload dload '
 'spkts dpkts swin dwin stcpb dtcpb smeansz dmeansz trans_depth res_bdy_len sjit djit stime ltime sintpkt '
 'dintpkt tcprtt synack ackdat is_sm_ips_ports ct_state_ttl ct_flw_http_mthd is_ftp_login ct_ftp_cmd '
 'ct_srv_src ct_srv_dst ct_dst_ltm ct_src_ltm ct_src_dport_ltm ct_dst_sport_ltm ct_dst_src_ltm attack_cat binary_label').split()


def canonical(name):return re.sub(r'[^a-z0-9]+','_',str(name).lower()).strip('_')


def source_rows(source,wanted,raw_dir,cache_dir=None,fresh=False):
    wanted=np.asarray(wanted,dtype=np.int64);fingerprints=read(ROOT/'data/metadata/optional_cache_SHA256.json')
    if cache_dir is not None:
        cache_dir=Path(cache_dir)
        paths=[cache_dir/(str(source['ordinal'])+'.parquet')] if fresh else sorted(cache_dir.glob('input_*.parquet'))
        for path in paths:
            if not path.exists():continue
            key=('fresh/' if fresh else '')+path.name
            if key not in fingerprints or sha(path)!=fingerprints[key]:raise ValueError('Selected-row cache is not pinned: '+path.name)
            frame=pd.read_parquet(path)
            if not fresh and Path(frame.source_file.iloc[0]).name!=source['filename']:continue
            rows=frame.set_index('source_row').reindex(wanted)
            if rows.isna().all(axis=1).any():raise ValueError('Pinned cache lacks a frozen source row')
            return rows.reset_index()
        raise FileNotFoundError('Pinned cache not found for '+source['filename'])
    matches=list(Path(raw_dir).rglob(source['filename']))
    if len(matches)!=1:raise FileNotFoundError('Provide exactly one pinned raw '+source['filename'])
    path=matches[0]
    if sha(path)!=source['sha256']:raise ValueError('Raw SHA256 mismatch: '+path.name)
    order=np.argsort(wanted);sorted_rows=wanted[order];pieces=[];offset=0
    chunks=pd.read_csv(path,header=None,names=UNSW_COLS,dtype=str,chunksize=100000) if source['schema']=='unsw_raw49' else pd.read_csv(path,chunksize=100000,low_memory=False)
    for raw in chunks:
        left=np.searchsorted(sorted_rows,offset);right=np.searchsorted(sorted_rows,offset+len(raw))
        if right>left:
            frame=raw.iloc[sorted_rows[left:right]-offset].copy();frame['source_row']=sorted_rows[left:right];pieces.append(frame)
        offset+=len(raw)
    if offset!=source['raw_rows']:raise ValueError('Raw source-row indexing changed')
    frame=pd.concat(pieces,ignore_index=True);frame.columns=[canonical(c) for c in frame.columns]
    return frame.set_index('source_row').loc[wanted].reset_index()


def prepare(dataset,raw_dir,output=None,parts=('train','validation','test'),cache_dir=None):
    if dataset not in ['cicddos','unsw']:raise ValueError('Unknown dataset')
    meta=ROOT/'data/metadata'/dataset;schema=read(meta/'schema.json');features=schema['feature_names'];classes=schema['classes']
    fresh=parts==('development',)
    if 'development' in parts and not fresh:raise ValueError('Prepare fresh development in its own call')
    if fresh:
        if dataset!='cicddos':raise ValueError('The selected evidence extension is CIC only')
        rows=pd.read_csv(meta/'development_rows.csv.gz');rows['source_file']=[schema['sources'][int(i)]['filename'] for i in rows.source_ordinal];rows['capture_id']='01-12-shared-testbed';rows['partition']='development'
    else:
        rows=pd.read_csv(meta/'assignments.csv.gz');rows=rows[rows.partition.isin(parts)].reset_index(drop=True)
    matrix=np.full((len(rows),len(features)),np.nan);src=np.empty(len(rows),object);dst=np.empty(len(rows),object);labels=np.empty(len(rows),object);times=np.zeros(len(rows));starts=times.copy();seen=np.zeros(len(rows),bool)
    for source in schema['sources']:
        which=np.flatnonzero(rows.source_file.eq(source['filename']).to_numpy())
        if not len(which):continue
        f=source_rows(source,rows.source_row.to_numpy()[which],raw_dir,cache_dir,fresh)
        if dataset=='cicddos':
            f.columns=[canonical(c) for c in f.columns];native=f.label.astype('string').str.strip();proto=pd.to_numeric(f.protocol).to_numpy(int)
            a=f.source_ip.astype(str).str.strip().to_numpy();b=f.destination_ip.astype(str).str.strip().to_numpy()
            start=pd.to_datetime(f.timestamp,format='ISO8601',utc=True).astype('int64').to_numpy()/1e9
            end=start+pd.to_numeric(f.flow_duration).to_numpy(float)/1e6
        else:
            native=f.attack_cat.astype('string').str.strip().replace({'Backdoors':'Backdoor'}).where(pd.to_numeric(f.binary_label).eq(1),'BENIGN')
            proto=f.proto.astype('string').str.strip().str.lower().map({'icmp':1,'tcp':6,'udp':17}).fillna(255).to_numpy(int)
            a=f.srcip.astype(str).str.strip().to_numpy();b=f.dstip.astype(str).str.strip().to_numpy()
            start=pd.to_numeric(f.stime).to_numpy(float);end=pd.to_numeric(f.ltime).to_numpy(float)
        for j,name in enumerate(features):
            if name.startswith('protocol_'):
                suffix=name.removeprefix('protocol_');value=~np.isin(proto,[0,1,6,17]) if suffix=='other' else proto==int(suffix)
            else:
                rawname=name if dataset=='cicddos' else ('dur' if name=='flow_duration' else name.removeprefix('unsw_'))
                value=pd.to_numeric(f[rawname],errors='coerce').to_numpy(float)*(1e6 if dataset=='unsw' and name=='flow_duration' else 1)
            matrix[which,j]=value
        src[which]=a;dst[which]=b;labels[which]=native.to_numpy();times[which]=end;starts[which]=start;seen[which]=True
        print('Pinned source rows:',dataset,source['filename'],len(which),flush=True)
    if not seen.all():raise ValueError('Unreconstructed source rows')
    observed=np.isfinite(matrix)&(matrix>=0);matrix[~observed]=np.nan;z=np.log1p(matrix);tf=read(meta/'transform.json')
    z=np.where(np.isfinite(z),z,np.asarray(tf['median']));x=((z-np.asarray(tf['center']))/np.asarray(tf['scale'])).clip(-20,20).astype(np.float32)
    if not fresh and 'train' in parts:
        rawlog=np.log1p(matrix[rows.partition.eq('train').to_numpy()]);median=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in rawlog.T])
        filled=np.where(np.isfinite(rawlog),rawlog,median);center=np.median(filled,axis=0);scale=np.percentile(filled,75,axis=0)-np.percentile(filled,25,axis=0);scale[scale<1e-8]=1
        for actual,name in [(median,'median'),(center,'center'),(scale,'scale')]:np.testing.assert_allclose(actual,tf[name],atol=1e-10,rtol=1e-10)
    output=Path(output or ROOT/'data/prepared'/dataset);output.mkdir(parents=True,exist_ok=True)
    index=np.load(meta/('development_indices.npz' if fresh else 'canonical_indices.npz'))
    for part in parts:
        ids=index['ids' if fresh else part+'_ids'];local=rows.set_index('row_id').index.get_indexer(ids)
        if (local<0).any():raise ValueError('Canonical identity missing')
        r=rows.iloc[local];available=index['times' if fresh else part+'_times'];start=index['start' if fresh else part+'_start']
        np.testing.assert_allclose(times[local],available,rtol=0,atol=1e-6);np.testing.assert_allclose(starts[local],start,rtol=0,atol=1e-6)
        native=np.array([classes.index(s) for s in labels[local]],np.int64)
        if not fresh:np.testing.assert_array_equal(labels[local],r.label)
        ca=r.capture_id.to_numpy(str);hosts=np.r_[np.char.add(np.char.add(ca,'|'),src[local].astype(str)),np.char.add(np.char.add(ca,'|'),dst[local].astype(str))];_,codes=np.unique(hosts,return_inverse=True);n=len(ids)
        protoidx=[j for j,nm in enumerate(features) if nm.startswith('protocol_')]
        arrays={'x':x[local],'y':native,'ids':ids,'times':available,'start':start,'src':codes[:n].astype(np.int32),'dst':codes[n:].astype(np.int32),'capture':pd.factorize(ca)[0].astype(np.int32),'observed':observed[local],'protocol':np.argmax(matrix[local][:,protoidx],axis=1).astype(np.int64)}
        dest=output/part;dest.mkdir(exist_ok=True);expected=read(meta/'development_schema.json')['files'] if fresh else schema['expected_array_sha256'][part]
        files={}
        for name,value in arrays.items():
            p=dest/(name+'.npy');np.save(p,value,allow_pickle=False);digest=sha(p);target=expected[name]['sha256'] if fresh else expected[name]
            if digest!=target:raise ValueError('Canonical array does not reproduce: '+dataset+'/'+part+'/'+name)
            files[name]={'sha256':digest}
        save(dest/'manifest.json',{'recipe':{'frozen_schema_sha256':sha(meta/'schema.json'),'raw_sources_pinned':True,'optional_selected_cache_used':cache_dir is not None},'files':files,'rows':n,'classes':classes,'feature_names':features,'families':feature_families(features),'uncertainty_seconds':schema['uncertainty_seconds'],'partition':'validation' if fresh else part,'all_native_classes_present':len(set(native))==len(classes)})
        print('Canonical observations reproduced exactly:',dataset,part,n,flush=True)
    return output
