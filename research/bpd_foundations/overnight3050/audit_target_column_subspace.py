"""Replay target-coordinate principal cosines using FP64 Gram eigenspaces."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from research.bpd_foundations.overnight3050.analyze_theta_subspace_overlap import ARMS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    r=json.loads(a.report.read_text(encoding='utf8'))
    if sha(a.original/'gradients.npz')!=r['original_gradients_sha256'] or sha(a.base/'r-block-rank-spectrum.json')!=r['rank_report_sha256'] or sha(a.base/'theta-subspace-overlap.json')!=r['theta_overlap_sha256']:raise ValueError('input mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=torch.tensor(z['fit_gradients'],dtype=torch.float64);roots=z['fit_roots'].copy()
    fit=torch.nn.functional.normalize(fit,dim=1);w=torch.cat([fit[np.flatnonzero(roots==k)]/np.sqrt(np.sum(roots==k)) for k in np.unique(roots)])
    e,v=torch.linalg.eigh(w[:,512:532].T@w[:,512:532]);bases={};q=torch.zeros((532,4),dtype=torch.float64);q[512:532]=v[:,-4:];bases['R_pca4']=q
    e,v=torch.linalg.eigh(w@w.T);bases['whole_pca16']=(w.T@v[:,-16:])/torch.sqrt(e[-16:])[None,:]
    for seed in (801,802,803,804):
        m=torch.tensor(np.random.default_rng(seed).normal(size=(20,16))[:,:4],dtype=torch.float64);q=torch.zeros((532,4),dtype=torch.float64);q[512:532]=torch.linalg.svd(m,full_matrices=False)[0];bases[f'R_random4_{seed}']=q
        m=torch.tensor(np.random.default_rng(seed).normal(size=(532,16)),dtype=torch.float64);bases[f'whole_random16_{seed}']=torch.linalg.svd(m,full_matrices=False)[0]
    for name,folder in ARMS.items():
        witness=a.base/folder/'jacobian_raw.npz'
        if sha(witness)!=r['theta_lineage'][name]['jacobian_sha256']:raise ValueError('Theta witness mismatch')
        with np.load(witness,allow_pickle=False) as z:j=torch.tensor(z['jacobian'],dtype=torch.float64)
        e,v=torch.linalg.eigh(j.T@j);bases[f'theta_{name}']=(j@v)/torch.sqrt(e)[None,:]
    target=torch.zeros((532,4),dtype=torch.float64);target[[516,521,526,531],torch.arange(4)]=1;errors=[]
    for name,q in bases.items():
        c=target.T@q;e=torch.linalg.eigvalsh(c@c.T).clamp(min=0).sqrt().flip(0).numpy();ref=r['results'][name]
        errors.extend(abs(e-np.asarray(ref['principal_cosines'])));errors.append(abs(float((e*e).sum()/4)-ref['target_fraction_captured']))
    maximum=float(max(errors));assert maximum<1e-8
    out={'passed':True,'maximum_principal_or_overlap_error':maximum,'report_sha256':sha(a.report),
         'method':'torch FP64 Gram eigenbases and target projector eigenspectra',
         'scope':'fixed coordinate overlap, numerical replay only'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
