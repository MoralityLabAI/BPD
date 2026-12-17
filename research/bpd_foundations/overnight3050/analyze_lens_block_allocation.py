"""Describe fixed lens-block energy allocation in bases and gradients."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from research.bpd_foundations.overnight3050.analyze_theta_subspace_overlap import ARMS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    old=json.loads((a.original/'export.json').read_text(encoding='utf8'));state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu')
    keys=sorted(state);shapes=[list(state[k].shape) for k in keys];sizes=[state[k].numel() for k in keys]
    if keys!=['D.weight','E.weight','R.weight'] or shapes!=[[64,4],[4,64],[4,5]] or sizes!=[256,256,20] or sha(a.original/'base.pt')!=old['base_sha256'] or sha(a.original/'gradients.npz')!=old['gradients_sha256']:raise ValueError('lens or original export mismatch')
    fresh=a.base/'paired-one-block-dev';fr=json.loads((fresh/'export.json').read_text(encoding='utf8'));fa=json.loads((fresh/'audit.json').read_text(encoding='utf8'))
    if not fa['passed'] or fa['n_roots']!=12 or sha(fresh/'gradients.npz')!=fr['gradients_sha256'] or sha(fresh/'export.json')!=fa['export_sha256'] or fr['base_sha256']!=old['base_sha256']:raise ValueError('fresh one-block audit mismatch')
    overlap=a.base/'theta-subspace-overlap.json';oa=json.loads((a.base/'theta-subspace-overlap-audit.json').read_text(encoding='utf8'))
    if not oa['passed'] or sha(overlap)!=oa['report_sha256']:raise ValueError('overlap audit mismatch')
    overlap_rec=json.loads(overlap.read_text(encoding='utf8'))
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=z['fit_gradients'].astype(np.float64);fitroots=z['fit_roots'].copy();dev=z['dev_gradients'].astype(np.float64);devroots=z['dev_roots'].copy()
    with np.load(fresh/'gradients.npz',allow_pickle=False) as z:freshgrad=z['dev_gradients'].astype(np.float64);freshroots=z['dev_roots'].copy()
    ends=np.cumsum([0]+sizes);blocks={k:slice(int(ends[i]),int(ends[i+1])) for i,k in enumerate(keys)}
    bases={}
    for name,folder in ARMS.items():
        path=a.base/folder/'jacobian_raw.npz'
        if sha(path)!=overlap_rec['lineage'][name]['jacobian_sha256']:raise ValueError('Jacobian mismatch')
        with np.load(path,allow_pickle=False) as z:j=z['jacobian'].astype(np.float64)
        bases[name]=np.linalg.svd(j,full_matrices=False)[0][:,:16]
    unit=fit/np.linalg.norm(fit,axis=1,keepdims=True);weighted=np.vstack([unit[fitroots==r]/np.sqrt(np.sum(fitroots==r)) for r in np.unique(fitroots)])
    bases['pca']=np.linalg.svd(weighted.T,full_matrices=False)[0][:,:16]
    for seed in (801,802,803,804):bases[f'random_{seed}']=np.linalg.qr(np.random.default_rng(seed).normal(size=(532,16)),mode='reduced')[0]
    allocations={name:{k:float(np.sum(q[sl]**2)/16) for k,sl in blocks.items()} for name,q in bases.items()}
    cohorts={}
    for name,grad,roots in [('original_dev',dev,devroots),('fresh_one_block',freshgrad,freshroots)]:
        if grad.shape!=(192,532) or len(set(roots))!=12:raise ValueError('root roster mismatch')
        den=np.sum(grad**2,axis=1);per={k:np.sum(grad[:,sl]**2,axis=1)/den for k,sl in blocks.items()}
        root_rows=[{'root':int(r),'n_chunks':int(np.sum(roots==r)),**{k:float(per[k][roots==r].mean()) for k in keys}} for r in np.unique(roots)]
        cohorts[name]={'roots':root_rows,'equal_root_mean':{k:float(np.mean([row[k] for row in root_rows])) for k in keys}}
    if any(abs(sum(x.values())-1)>1e-10 for x in allocations.values()):raise ValueError('basis allocation does not sum to one')
    out={'scope':'exploratory fixed-base block energy and repeated gradient observations; not causal',
         'base_sha256':old['base_sha256'],'original_gradients_sha256':old['gradients_sha256'],
         'fresh_gradients_sha256':fr['gradients_sha256'],'fresh_audit_sha256':sha(fresh/'audit.json'),
         'overlap_report_sha256':sha(overlap),'blocks':{k:{'size':sizes[i],'random_expectation':sizes[i]/532} for i,k in enumerate(keys)},
         'basis_allocations':allocations,'gradient_cohorts':cohorts,'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps({'bases':allocations,'gradient_means':{k:v['equal_root_mean'] for k,v in cohorts.items()}}))
if __name__=='__main__':main()
