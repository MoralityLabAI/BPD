"""Describe fixed z-scale preactivations and R-gradient norm decomposition."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    capture=a.base/'lens-input-scale';cr=json.loads((capture/'report.json').read_text(encoding='utf8'));ca=json.loads((capture/'audit.json').read_text(encoding='utf8'))
    exp=a.base/'z-scale-dev';er=json.loads((exp/'export.json').read_text(encoding='utf8'));scores=json.loads((exp/'scores.json').read_text(encoding='utf8'));sa=json.loads((exp/'scores-audit.json').read_text(encoding='utf8'))
    if not ca['passed'] or sha(capture/'report.json')!=ca['report_sha256'] or sha(capture/'states.npz')!=cr['states_sha256'] or not sa['passed'] or sha(exp/'scores.json')!=sa['report_sha256'] or sha(exp/'gradients.npz')!=er['gradients_sha256'] or sha(a.original/'base.pt')!=cr['base_sha256'] or set(scores['cohorts'])!={'fresh_one_block'}:raise ValueError('audited input mismatch')
    state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu');weight=state['R.weight'].numpy().astype(np.float64)
    with np.load(capture/'states.npz',allow_pickle=False) as z:s={k:z[k].copy() for k in z.files}
    with np.load(exp/'gradients.npz',allow_pickle=False) as z:g=z['gradients'].astype(np.float64);groots=z['roots'].copy();gcoh=z['cohort'].copy()
    rows=[]
    for item in scores['cohorts']['fresh_one_block']['roots']:
        root=item['root'];si=np.flatnonzero((s['roots']==root)&(s['cohort']=='fresh_one_block'));gi=np.flatnonzero((groots==root)&(gcoh=='fresh_one_block'))
        if len(si)!=1 or len(gi)!=16:raise ValueError('fresh root mismatch')
        z=s['z'][si[0]].astype(np.float64);sign=s['target_sign'][si[0]].astype(np.float64)
        if not np.all(np.abs(sign)==1):raise ValueError('target sign mismatch')
        arms={}
        for j,scale in enumerate((1,8)):
            x=np.concatenate((scale*z,sign[:,None]),axis=1);pre=x@weight.T;deriv=1-np.tanh(pre)**2
            block=g[gi,j,512:532].reshape(16,4,5);target=np.linalg.norm(block[:,:,4],axis=1);latent=np.linalg.norm(block[:,:,:4].reshape(16,-1),axis=1)
            if np.any(latent<=1e-12):raise ValueError('zero latent R gradient')
            arms[str(scale)]={'mean_abs_preactivation':float(np.abs(pre).mean()),'mean_tanh_derivative':float(deriv.mean()),
                'fraction_abs_preactivation_gt_2':float((np.abs(pre)>2).mean()),'mean_target_gradient_norm':float(target.mean()),
                'mean_latent_gradient_norm':float(latent.mean()),'mean_chunk_target_to_latent_norm_ratio':float((target/latent).mean())}
        rows.append({'root':int(root),'n_prefixes':128,'n_chunks':16,'arms':arms})
    if len(rows)!=12:raise ValueError('fresh root count mismatch')
    metrics=tuple(rows[0]['arms']['1']);means={str(scale):{k:float(np.mean([r['arms'][str(scale)][k] for r in rows])) for k in metrics} for scale in (1,8)}
    out={'scope':'post-result fresh-cohort local numerical decomposition; not causal repair',
         'base_sha256':cr['base_sha256'],'states_sha256':sha(capture/'states.npz'),'input_scale_report_sha256':sha(capture/'report.json'),
         'gradient_sha256':sha(exp/'gradients.npz'),'score_sha256':sha(exp/'scores.json'),'roots':rows,'equal_root_mean':means,
         'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(means))
if __name__=='__main__':main()
