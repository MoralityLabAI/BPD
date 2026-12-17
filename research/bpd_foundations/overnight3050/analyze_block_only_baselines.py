"""Fit fixed rank-16 block-restricted PCA and random geometry baselines."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    old=json.loads((a.original/'export.json').read_text(encoding='utf8'));fresh=a.base/'paired-one-block-dev'
    fr=json.loads((fresh/'export.json').read_text(encoding='utf8'));fa=json.loads((fresh/'audit.json').read_text(encoding='utf8'))
    prior=a.base/'fit-block-scaling.json';audit=json.loads((a.base/'fit-block-scaling-audit.json').read_text(encoding='utf8'))
    if not audit['passed'] or sha(prior)!=audit['report_sha256'] or sha(a.original/'gradients.npz')!=old['gradients_sha256'] or not fa['passed'] or sha(fresh/'gradients.npz')!=fr['gradients_sha256'] or fr['base_sha256']!=old['base_sha256']:raise ValueError('input mismatch')
    if old['keys']!=['D.weight','E.weight','R.weight'] or old['shapes']!=[[64,4],[4,64],[4,5]]:raise ValueError('block schema mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=z['fit_gradients'].astype(np.float64);frts=z['fit_roots'].copy();dev=z['dev_gradients'].astype(np.float64);dr=z['dev_roots'].copy()
    with np.load(fresh/'gradients.npz',allow_pickle=False) as z:new=z['dev_gradients'].astype(np.float64);nr=z['dev_roots'].copy()
    blocks={'D.weight':slice(0,256),'E.weight':slice(256,512),'R.weight':slice(512,532)}
    unit=fit/np.linalg.norm(fit,axis=1,keepdims=True);w=np.vstack([unit[frts==r]/np.sqrt(np.sum(frts==r)) for r in np.unique(frts)])
    bases={'whole_pca':np.linalg.svd(w.T,full_matrices=False)[0][:,:16]};basis_block={'whole_pca':None}
    for seed in (801,802,803,804):bases[f'whole_random_{seed}']=np.linalg.qr(np.random.default_rng(seed).normal(size=(532,16)),mode='reduced')[0];basis_block[f'whole_random_{seed}']=None
    for key,sl in blocks.items():
        dim=sl.stop-sl.start;u,s,_=np.linalg.svd(w[:,sl].T,full_matrices=False)
        if len(s)<16 or s[15]<=1e-12:raise ValueError('insufficient block fit rank')
        q=np.zeros((532,16));q[sl]=u[:,:16];bases[f'{key}_pca']=q;basis_block[f'{key}_pca']=key
        for seed in (801,802,803,804):
            q=np.zeros((532,16));q[sl]=np.linalg.qr(np.random.default_rng(seed).normal(size=(dim,16)),mode='reduced')[0]
            bases[f'{key}_random_{seed}']=q;basis_block[f'{key}_random_{seed}']=key
    cohorts={}
    for name,g,roots in [('original_dev',dev,dr),('fresh_one_block',new,nr)]:
        if g.shape!=(192,532) or len(set(roots))!=12:raise ValueError('cohort mismatch')
        total=np.sum(g*g,axis=1);values={}
        for basis,q in bases.items():
            num=np.sum((g@q)**2,axis=1);key=basis_block[basis]
            if key:
                den=np.sum(g[:,blocks[key]]**2,axis=1)
                if np.any(den<=1e-20):raise ValueError('zero block gradient')
                local=num/den
            else:local=None
            values[basis]={'global':num/total,'within_block':local}
        rows=[]
        for root in np.unique(roots):
            mask=roots==root;caps={}
            for basis,m in values.items():caps[basis]={k:float(v[mask].mean()) if v is not None else None for k,v in m.items()}
            rows.append({'root':int(root),'n_chunks':int(mask.sum()),'capture':caps})
        means={basis:{arm:float(np.mean([r['capture'][basis][arm] for r in rows])) if values[basis][arm] is not None else None for arm in ('global','within_block')} for basis in bases}
        cohorts[name]={'roots':rows,'equal_root_mean':means}
    out={'scope':'post-result rank-16 block-restricted geometry; not native Theta or causal evidence',
         'base_sha256':old['base_sha256'],'original_gradients_sha256':old['gradients_sha256'],'fresh_gradients_sha256':fr['gradients_sha256'],
         'fit_block_scaling_report_sha256':sha(prior),'blocks':{k:{'dimension':s.stop-s.start,'within_random_reference':16/(s.stop-s.start)} for k,s in blocks.items()},
         'basis_block':basis_block,'cohorts':cohorts,'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps({'blocks':out['blocks'],'means':{k:v['equal_root_mean'] for k,v in cohorts.items()}}))
if __name__=='__main__':main()
