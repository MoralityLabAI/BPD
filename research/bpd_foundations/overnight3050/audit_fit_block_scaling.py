"""Replay fit-only block scales and root captures with torch FP64 bases."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from research.bpd_foundations.overnight3050.analyze_theta_subspace_overlap import ARMS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    r=json.loads(a.report.read_text(encoding='utf8'));fresh=a.base/'paired-one-block-dev'
    if sha(a.original/'gradients.npz')!=r['original_gradients_sha256'] or sha(fresh/'gradients.npz')!=r['fresh_gradients_sha256'] or sha(a.base/'lens-block-allocation.json')!=r['block_allocation_sha256']:raise ValueError('lineage mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=torch.tensor(z['fit_gradients'],dtype=torch.float64);fr=z['fit_roots'].copy();dev=torch.tensor(z['dev_gradients'],dtype=torch.float64);dr=z['dev_roots'].copy()
    with np.load(fresh/'gradients.npz',allow_pickle=False) as z:new=torch.tensor(z['dev_gradients'],dtype=torch.float64);nr=z['dev_roots'].copy()
    blocks={'D.weight':slice(0,256),'E.weight':slice(256,512),'R.weight':slice(512,532)};bases={};errors=[]
    for name,folder in ARMS.items():
        with np.load(a.base/folder/'jacobian_raw.npz',allow_pickle=False) as z:j=torch.tensor(z['jacobian'],dtype=torch.float64)
        e,v=torch.linalg.eigh(j.T@j);bases[name]=(j@v)/torch.sqrt(e)[None,:]
    fit=torch.nn.functional.normalize(fit,dim=1);w=torch.cat([fit[np.flatnonzero(fr==k)]/np.sqrt(np.sum(fr==k)) for k in np.unique(fr)])
    e,v=torch.linalg.eigh(w@w.T);bases['pca']=(w.T@v[:,-16:])/torch.sqrt(e[-16:])[None,:]
    for seed in (801,802,803,804):
        mat=torch.tensor(np.random.default_rng(seed).normal(size=(532,16)),dtype=torch.float64);bases[f'random_{seed}']=torch.linalg.svd(mat,full_matrices=False)[0]
    scale=torch.zeros(532,dtype=torch.float64)
    for key,sl in blocks.items():
        pf=float(np.mean([float((fit[np.flatnonzero(fr==k),sl]**2).sum(1).mean()) for k in np.unique(fr)]))
        pt=float((bases['translated'][sl]**2).sum()/16);factor=(pf/pt)**.5
        errors.extend([abs(pf-r['fit_block_fractions'][key]),abs(pt-r['translated_basis_block_fractions'][key]),abs(factor-r['block_factors'][key])]);scale[sl]=factor
    scaled={name:torch.linalg.svd(scale[:,None]*q,full_matrices=False)[0][:,:16] for name,q in bases.items()}
    for label,g,roots in [('original_dev',dev,dr),('fresh_one_block',new,nr)]:
        den=(g*g).sum(1)
        for row in r['cohorts'][label]['roots']:
            ix=np.flatnonzero(roots==row['root']);assert len(ix)==row['n_chunks']
            for name,q in bases.items():
                for arm,basis in [('unscaled',q),('scaled',scaled[name])]:
                    value=float((((g@basis)**2).sum(1)/den)[ix].mean());errors.append(abs(value-row['capture'][name][arm]))
    maximum=float(max(errors));assert maximum<1e-8
    out={'passed':True,'maximum_scaling_or_root_capture_error':maximum,'report_sha256':sha(a.report),
         'method':'torch FP64 Gram eigenspaces, independent block weights and scaled SVD',
         'scope':'same fit and development roots; numerical replay, not causal evidence'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
