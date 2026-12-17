"""Describe fixed max-loss branch changes and saved upstream gradients."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from research.bpd_foundations.rlt_gpu01.gym import REV2
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--capture',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    rec=json.loads((a.capture/'report.json').read_text(encoding='utf8'));up=a.base/'r-upstream-dev';ua=json.loads((up/'audit.json').read_text(encoding='utf8'))
    if not rec['passed'] or not ua['passed'] or sha(a.capture/'branch_logits.npz')!=rec['branch_logits_sha256'] or sha(up/'upstream.npz')!=rec['upstream_sha256']:raise ValueError('input mismatch')
    with np.load(a.capture/'branch_logits.npz',allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    with np.load(up/'upstream.npz',allow_pickle=False) as z:u=z['upstream'].astype(np.float64);ur=z['roots'].copy()
    logits=torch.from_numpy(d['logits']);labels=torch.from_numpy(d['labels']);expected=labels[:,None].expand(-1,2,-1,-1)
    if logits.shape!=(192,2,8,20,11) or not np.array_equal(ur,d['roots']):raise ValueError('roster mismatch')
    ce=F.cross_entropy(logits.reshape(-1,11),expected.reshape(-1),reduction='none').reshape(192,2,8,20)[:,:,:,REV2].numpy()
    branches=np.argmax(ce,axis=3);sorted_ce=np.sort(ce,axis=3);margin=sorted_ce[:,:,:,-1]-sorted_ce[:,:,:,-2];switch=branches[:,0]!=branches[:,1]
    x=u[:,0];y=u[:,1];xn=np.linalg.norm(x,axis=2);yn=np.linalg.norm(y,axis=2)
    if np.any(xn<=1e-12) or np.any(yn<=1e-12):raise ValueError('zero per-example upstream gradient')
    cos=np.sum(x*y,axis=2)/(xn*yn);ratio=yn/xn;rows=[]
    for root in np.unique(d['roots']):
        ix=d['roots']==root;mask=switch[ix].reshape(-1);c=cos[ix].reshape(-1);r=ratio[ix].reshape(-1)
        categories={}
        for label,sel in [('switched',mask),('unchanged',~mask)]:
            categories[label]={'count':int(sel.sum()),'upstream_cosine':float(c[sel].mean()) if sel.any() else None,
                               'upstream_norm_ratio':float(r[sel].mean()) if sel.any() else None}
        rows.append({'root':int(root),'n_prefixes':len(mask),'switch_fraction':float(mask.mean()),
                     'mean_margin_1':float(margin[ix,0].mean()),'mean_margin_8':float(margin[ix,1].mean()),'categories':categories})
    if len(rows)!=12:raise ValueError('root count mismatch')
    summary={'switch_fraction':float(np.mean([r['switch_fraction'] for r in rows])),
             'mean_margin_1':float(np.mean([r['mean_margin_1'] for r in rows])),'mean_margin_8':float(np.mean([r['mean_margin_8'] for r in rows]))}
    for cat in ('switched','unchanged'):
        eligible=[r['categories'][cat] for r in rows if r['categories'][cat]['count']>0]
        summary[cat]={'n_roots':len(eligible),'upstream_cosine':float(np.mean([x['upstream_cosine'] for x in eligible])) if eligible else None,
                      'upstream_norm_ratio':float(np.mean([x['upstream_norm_ratio'] for x in eligible])) if eligible else None}
    a.out.mkdir(parents=True,exist_ok=False);np.savez(a.out/'witness.npz',ce=ce,branches=branches,margin=margin,switch=switch,upstream_cosine=cos,upstream_norm_ratio=ratio,roots=d['roots'])
    out={'scope':'post-result branch association on exposed roots; not causal or behavioral evidence','roots':rows,'equal_root_mean':summary,
         'logits_sha256':sha(a.capture/'branch_logits.npz'),'capture_report_sha256':sha(a.capture/'report.json'),'upstream_sha256':sha(up/'upstream.npz'),
         'witness_sha256':sha(a.out/'witness.npz'),'REV2':list(REV2),'source_sha256':sha(Path(__file__))}
    (a.out/'report.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(summary))
if __name__=='__main__':main()
