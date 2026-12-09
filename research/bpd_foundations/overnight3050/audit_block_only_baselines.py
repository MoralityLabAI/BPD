"""Replay block-restricted baselines with torch Gram eigenspaces."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    report=json.loads(a.report.read_text(encoding='utf8'));fresh=a.base/'paired-one-block-dev'
    if sha(a.original/'gradients.npz')!=report['original_gradients_sha256'] or sha(fresh/'gradients.npz')!=report['fresh_gradients_sha256']:raise ValueError('input mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=torch.tensor(z['fit_gradients'],dtype=torch.float64);fr=z['fit_roots'].copy();dev=torch.tensor(z['dev_gradients'],dtype=torch.float64);dr=z['dev_roots'].copy()
    with np.load(fresh/'gradients.npz',allow_pickle=False) as z:new=torch.tensor(z['dev_gradients'],dtype=torch.float64);nr=z['dev_roots'].copy()
    fit=torch.nn.functional.normalize(fit,dim=1);w=torch.cat([fit[np.flatnonzero(fr==k)]/np.sqrt(np.sum(fr==k)) for k in np.unique(fr)])
    def basis(mat):
        e,v=torch.linalg.eigh(mat@mat.T);e=e[-16:];v=v[:,-16:]
        return (mat.T@v)/torch.sqrt(e)[None,:]
    bases={'whole_pca':basis(w)};blocks={'D.weight':slice(0,256),'E.weight':slice(256,512),'R.weight':slice(512,532)}
    for seed in (801,802,803,804):
        m=torch.tensor(np.random.default_rng(seed).normal(size=(532,16)),dtype=torch.float64);bases[f'whole_random_{seed}']=torch.linalg.svd(m,full_matrices=False)[0]
    for key,sl in blocks.items():
        dim=sl.stop-sl.start;q=torch.zeros((532,16),dtype=torch.float64);q[sl]=basis(w[:,sl]);bases[f'{key}_pca']=q
        for seed in (801,802,803,804):
            m=torch.tensor(np.random.default_rng(seed).normal(size=(dim,16)),dtype=torch.float64);q=torch.zeros((532,16),dtype=torch.float64)
            q[sl]=torch.linalg.svd(m,full_matrices=False)[0];bases[f'{key}_random_{seed}']=q
    errors=[]
    for name,g,roots in [('original_dev',dev,dr),('fresh_one_block',new,nr)]:
        total=(g*g).sum(1)
        for row in report['cohorts'][name]['roots']:
            ix=np.flatnonzero(roots==row['root']);assert len(ix)==row['n_chunks']
            for basis_name,q in bases.items():
                num=((g@q)**2).sum(1);glob=float((num/total)[ix].mean());errors.append(abs(glob-row['capture'][basis_name]['global']))
                block=report['basis_block'][basis_name]
                if block:
                    local=float((num/(g[:,blocks[block]]**2).sum(1))[ix].mean());errors.append(abs(local-row['capture'][basis_name]['within_block']))
                else:assert row['capture'][basis_name]['within_block'] is None
    maximum=float(max(errors));assert maximum<1e-8
    out={'passed':True,'maximum_root_capture_error':maximum,'report_sha256':sha(a.report),
         'method':'torch FP64 Gram eigenspaces and independent random SVD bases',
         'scope':'same fit and exposed one-block roots; numerical replay only'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
