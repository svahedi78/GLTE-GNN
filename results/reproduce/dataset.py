from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT
BASE=ROOT/'source_data'
REPAIR=BASE/'training'
def read(path):return json.loads(Path(path).read_text())
def save(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+chr(10))
def load(entry):
 with np.load(BASE/'predictions'/(entry['id']+'.npz')) as a:return a['y'],a['probability'],a['row_ids'],a['class_names'].tolist()
MODEL='selected_gnn'
PUBLISHED=['egraphsage_adapted', 'ne_gconv_flowview_adapted', 'negat_supervised_adapted', 'eresgat_adapted']
ORDER=['selected_gnn', 'egraphsage_adapted', 'ne_gconv_flowview_adapted', 'negat_supervised_adapted', 'eresgat_adapted']
LABELS={'selected_gnn': 'Type-evidence GNN (selected)', 'proposed_v1': 'Core spatial–temporal GNN', 'egraphsage_adapted': 'E-GraphSAGE (adapted)', 'ne_gconv_flowview_adapted': 'NE-GConv (flow-view)', 'negat_supervised_adapted': 'NEGAT encoder (supervised)', 'eresgat_adapted': 'E-ResGAT (adapted)'}
SHORT={'selected_gnn': 'Selected GNN', 'proposed_v1': 'Core GNN', 'egraphsage_adapted': 'E-GraphSAGE', 'ne_gconv_flowview_adapted': 'NE-GConv', 'negat_supervised_adapted': 'NEGAT encoder', 'eresgat_adapted': 'E-ResGAT'}
NATIVE=['BENIGN', 'DNS', 'LDAP', 'MSSQL', 'NTP', 'NetBIOS', 'SNMP', 'SSDP', 'UDP']
ABLATIONS={'full': 'Full core GNN', 'no_spatial': 'Without spatial branch', 'no_temporal': 'Without temporal branch', 'uniform_spatial': 'Uniform spatial weights', 'uniform_temporal': 'Uniform temporal weights', 'no_time': 'Without relative-time encoding', 'concat': 'Concatenation fusion', 'no_pretrain': 'Without pretraining', 'no_binary': 'Without auxiliary detection', 'topology_control': 'Rewired topology control', 'temporal_control': 'Temporal order control'}
