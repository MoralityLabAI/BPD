"""Replay parameter-block allocations with torch FP64 Gram eigenspaces."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from research.bpd_foundations.overnight3050.analyze_theta_subspace_overlap import ARMS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    r=json.loads(a.report.read_text(encoding='utf8'));fresh=a.base/'paired-one-block-dev'
    if sha(a.original/'base.pt')!=r['base_sha256'] or sha(a.original/'gradients.npz')!=r['original_gradients_sha256'] or sha(fresh/'gradients.npz')!=r['fresh_gradients_sha256']:raise ValueError('input hash mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=torch.tensor(z['fit_gradients'],dtype=torch.float64);fitroots=z['fit_roots'].copy();olddev=torch.tensor(z['dev_gradients'],dtype=torch.float64);oldroots=z['dev_roots'].copy()
    with np.load(fresh/'gradients.npz',allow_pickle=False) as z:newdev=torch.tensor(z['dev_gradients'],dtype=torch.float64);newroots=z['dev_roots'].copy()
    blocks={'D.weight':slice(0,256),'E.weight':slice(256,512),'R.weight':slice(512,532)};bases={}
    for name,folder in ARMS.items():
        with np.load(a.base/folder/'jacobian_raw.npz',allow_pickle=False) as z:j=torch.tensor(z['jacobian'],dtype=torch.float64)
        e,v=torch.linalg.eigh(j.T@j);bases[name]=(j@v)/torch.sqrt(e)[None,:]
    fit=torch.nn.functional.normalize(fit,dim=1);w=torch.cat([fit[np.flatnonzero(fitroots==k)]/np.sqrt(np.sum(fitroots==k)) for k in np.unique(fitroots)])
    e,v=torch.linalg.eigh(w@w.T);e=e[-16:];v=v[:,-16:];bases['pca']=(w.T@v)/torch.sqrt(e)[None,:]
    for seed in (801,802,803,804):
        m=torch.tensor(np.random.default_rng(seed).normal(size=(532,16)),dtype=torch.float64);bases[f'random_{seed}']=torch.linalg.svd(m,full_matrices=False)[0]
    errors=[]
    for name,q in bases.items():
        for key,sl in blocks.items():errors.append(abs(float((q[sl]**2).sum()/16)-r['basis_allocations'][name][key]))
    for name,grad,roots in [('original_dev',olddev,oldroots),('fresh_one_block',newdev,newroots)]:
        den=(grad**2).sum(1)
        for row in r['gradient_cohorts'][name]['roots']:
            idx=np.flatnonzero(roots==row['root']);assert len(idx)==row['n_chunks']
            for key,sl in blocks.items():errors.append(abs(float(((grad[:,sl]**2).sum(1)/den)[idx].mean())-row[key]))
    maximum=max(errors);assert maximum<1e-8
    out={'passed':True,'maximum_block_allocation_error':maximum,'report_sha256':sha(a.report),
         'method':'torch FP64 Gram eigendecomposition, random SVD, and independent per-root sums',
         'scope':'same exposed lens and roots; numerical replay only'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
