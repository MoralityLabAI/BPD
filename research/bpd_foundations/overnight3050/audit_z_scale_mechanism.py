"""Replay fresh-cohort local z-scale decomposition with explicit torch ops."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    report=json.loads(a.report.read_text(encoding='utf8'));capture=a.base/'lens-input-scale';exp=a.base/'z-scale-dev'
    if sha(a.original/'base.pt')!=report['base_sha256'] or sha(capture/'states.npz')!=report['states_sha256'] or sha(exp/'gradients.npz')!=report['gradient_sha256'] or sha(exp/'scores.json')!=report['score_sha256']:raise ValueError('input mismatch')
    state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu')
    with np.load(capture/'states.npz',allow_pickle=False) as z:s={k:z[k].copy() for k in z.files}
    with np.load(exp/'gradients.npz',allow_pickle=False) as z:g=torch.tensor(z['gradients'],dtype=torch.float64);roots=z['roots'].copy();coh=z['cohort'].copy()
    errors=[];latent_ix=[512+5*r+c for r in range(4) for c in range(4)];target_ix=[516,521,526,531]
    for row in report['roots']:
        root=row['root'];si=np.flatnonzero((s['roots']==root)&(s['cohort']=='fresh_one_block'));gi=np.flatnonzero((roots==root)&(coh=='fresh_one_block'))
        assert len(si)==1 and len(gi)==16
        L=torch.from_numpy(s['L'][si[0]]);z=F.linear(L.reshape(128,64)/8,state['E.weight']);errors.append(float(torch.max(torch.abs(z-torch.from_numpy(s['z'][si[0]])))))
        sign=torch.tensor(s['target_sign'][si[0]],dtype=torch.float64);z=z.double();weight=state['R.weight'].double()
        for j,scale in enumerate((1,8)):
            pre=F.linear(torch.cat((z*scale,sign[:,None]),dim=1),weight);deriv=1-torch.tanh(pre)**2
            target=torch.linalg.vector_norm(g[gi,j][:,target_ix],dim=1);latent=torch.linalg.vector_norm(g[gi,j][:,latent_ix],dim=1)
            vals={'mean_abs_preactivation':float(pre.abs().mean()),'mean_tanh_derivative':float(deriv.mean()),
                  'fraction_abs_preactivation_gt_2':float((pre.abs()>2).double().mean()),'mean_target_gradient_norm':float(target.mean()),
                  'mean_latent_gradient_norm':float(latent.mean()),'mean_chunk_target_to_latent_norm_ratio':float((target/latent).mean())}
            errors.extend(abs(value-row['arms'][str(scale)][key]) for key,value in vals.items())
    maximum=float(max(errors));assert maximum<1e-8
    out={'passed':True,'maximum_local_metric_error':maximum,'report_sha256':sha(a.report),'method':'independent saved-L linear replay and torch FP64 preactivation/coordinate sums',
         'scope':'fresh one-block cohort only; no causal repair or teacher rerun'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
