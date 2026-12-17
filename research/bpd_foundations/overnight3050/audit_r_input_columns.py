"""Replay R input-coordinate and rank-4 controls independently with torch."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    report=json.loads(a.report.read_text(encoding='utf8'));fresh=a.base/'paired-one-block-dev'
    if sha(a.original/'gradients.npz')!=report['original_gradients_sha256'] or sha(fresh/'gradients.npz')!=report['fresh_gradients_sha256'] or sha(a.base/'r-block-rank-spectrum.json')!=report['rank_spectrum_sha256']:raise ValueError('input mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=torch.tensor(z['fit_gradients'],dtype=torch.float64);fr=z['fit_roots'].copy();dev=torch.tensor(z['dev_gradients'],dtype=torch.float64);dr=z['dev_roots'].copy()
    with np.load(fresh/'gradients.npz',allow_pickle=False) as z:new=torch.tensor(z['dev_gradients'],dtype=torch.float64);nr=z['dev_roots'].copy()
    fit=torch.nn.functional.normalize(fit,dim=1);w=torch.cat([fit[np.flatnonzero(fr==k),512:532]/np.sqrt(np.sum(fr==k)) for k in np.unique(fr)])
    e,v=torch.linalg.eigh(w.T@w);pca=v[:,-4:];random={}
    for seed in (801,802,803,804):
        matrix=torch.tensor(np.random.default_rng(seed).normal(size=(20,16))[:,:4],dtype=torch.float64);random[f'random_{seed}']=torch.linalg.svd(matrix,full_matrices=False)[0]
    errors=[]
    for name,g,roots in [('original_dev',dev,dr),('fresh_one_block',new,nr)]:
        total=(g*g).sum(1);block=g[:,512:532];rnorm=(block*block).sum(1)
        for row in report['cohorts'][name]['roots']:
            ix=np.flatnonzero(roots==row['root']);assert len(ix)==row['n_chunks'];latent=0.
            for j,entry in enumerate(row['columns']):
                coords=[512+5*k+j for k in range(4)];num=(g[:,coords]**2).sum(1)
                glob=float((num/total)[ix].mean());within=float((num/rnorm)[ix].mean())
                errors.extend((abs(glob-entry['global']),abs(within-entry['within_R'])))
                if j<4:latent+=glob
            errors.append(abs(latent-row['latent_columns_global']))
            for label,q in [('pca4',pca),*random.items()]:
                num=((block@q)**2).sum(1);target=row['pca4'] if label=='pca4' else row['random4'][label]
                errors.extend((abs(float((num/total)[ix].mean())-target['global']),abs(float((num/rnorm)[ix].mean())-target['within_R'])))
    maximum=float(max(errors));assert maximum<1e-8
    out={'passed':True,'maximum_coordinate_or_root_error':maximum,'report_sha256':sha(a.report),
         'method':'explicit flattened-coordinate indexing, torch FP64 R Gram eigenspace and random SVD',
         'scope':'same exposed one-block roots; numerical replay only'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
