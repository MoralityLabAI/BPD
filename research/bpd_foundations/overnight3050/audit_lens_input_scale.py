"""Replay saved L-to-z computations and root summaries from fixed lens weights."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    r=json.loads((a.capture/'report.json').read_text(encoding='utf8'));columns=json.loads((a.base/'r-input-columns.json').read_text(encoding='utf8'))
    if sha(a.capture/'states.npz')!=r['states_sha256'] or sha(a.original/'base.pt')!=r['base_sha256'] or sha(a.base/'r-input-columns.json')!=r['column_report_sha256']:raise ValueError('input mismatch')
    state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu')
    with np.load(a.capture/'states.npz',allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    if d['L'].shape!=(24,128,2,32) or d['z'].shape!=(24,128,4) or d['target_sign'].shape!=(24,128):raise ValueError('shape mismatch')
    errors=[];root_summaries={}
    for i,row in enumerate(r['roots']):
        if row['root']!=d['roots'][i] or row['cohort']!=d['cohort'][i]:raise ValueError('roster mismatch')
        l=torch.from_numpy(d['L'][i]);z=F.linear(l.reshape(128,64)/8,state['E.weight']).numpy()
        errors.append(float(np.max(np.abs(z.astype(np.float64)-d['z'][i].astype(np.float64)))))
        if not np.all(np.abs(d['target_sign'][i])==1):raise ValueError('target sign mismatch')
        rms=np.sqrt((z.astype(np.float64)**2).mean(axis=0));meanabs=np.abs(z).mean(axis=0).astype(np.float64)
        errors.extend(np.abs(rms-np.asarray(row['z_rms_per_coordinate'])));errors.extend(np.abs(meanabs-np.asarray(row['z_mean_abs_per_coordinate'])))
        total=float(np.sqrt(np.mean(z.astype(np.float64)**2)));errors.append(abs(total-row['z_overall_rms']))
        source=next(x for x in columns['cohorts'][row['cohort']]['roots'] if x['root']==row['root'])
        errors.extend([abs(source['target_global']-row['target_column_gradient_global']),abs(source['columns'][4]['within_R']-row['target_column_gradient_within_R'])])
        root_summaries.setdefault(row['cohort'],[]).append(total)
    for cohort,vals in root_summaries.items():errors.append(abs(float(np.mean(vals))-r['cohorts'][cohort]['mean_root_z_rms']))
    maximum=float(max(errors));assert maximum<1e-6
    out={'passed':True,'maximum_z_or_summary_error':maximum,'report_sha256':sha(a.capture/'report.json'),'states_sha256':sha(a.capture/'states.npz'),
         'method':'direct FP32 functional linear replay on saved L states and independent root aggregation',
         'scope':'saved synthetic teacher states only; no teacher rerun or causal attribution'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
