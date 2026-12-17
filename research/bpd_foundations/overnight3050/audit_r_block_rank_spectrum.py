"""Independently replay nested R-block spans and root captures."""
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
    fit=torch.nn.functional.normalize(fit,dim=1);w=torch.cat([fit[np.flatnonzero(fr==k),512:532]/np.sqrt(np.sum(fr==k)) for k in np.unique(fr)])
    e,v=torch.linalg.eigh(w.T@w);e=e.flip(0);v=v.flip(1);errors=list(abs(torch.sqrt(torch.clamp(e,min=0)).numpy()-np.asarray(report['fit_singular_values'])))
    mats={seed:torch.tensor(np.random.default_rng(seed).normal(size=(20,16)),dtype=torch.float64) for seed in report['seeds']}
    for name,g,roots in [('original_dev',dev,dr),('fresh_one_block',new,nr)]:
        block=g[:,512:532];total=(g*g).sum(1);local=(block*block).sum(1)
        for rank in report['ranks']:
            bases={'pca':v[:,:rank],**{f'random_{seed}':torch.linalg.svd(m[:,:rank],full_matrices=False)[0] for seed,m in mats.items()}}
            for row in report['cohorts'][name][str(rank)]['roots']:
                ix=np.flatnonzero(roots==row['root']);assert len(ix)==row['n_chunks']
                for label,q in bases.items():
                    num=((block@q)**2).sum(1)
                    errors.extend([abs(float((num/total)[ix].mean())-row['capture'][label]['global']),
                                   abs(float((num/local)[ix].mean())-row['capture'][label]['within_R'])])
    maximum=float(max(errors));assert maximum<1e-8
    out={'passed':True,'maximum_singular_or_root_capture_error':maximum,'report_sha256':sha(a.report),
         'method':'torch FP64 R-block Gram eigendecomposition and nested random-column SVD',
         'scope':'same exposed roots and fixed rank roster; numerical replay only'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
