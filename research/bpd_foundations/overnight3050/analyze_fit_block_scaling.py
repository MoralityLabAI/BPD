"""Evaluate one fit-derived block-scaling counterfactual on frozen bases."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from research.bpd_foundations.overnight3050.analyze_theta_subspace_overlap import ARMS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    old=json.loads((a.original/'export.json').read_text(encoding='utf8'));fresh=a.base/'paired-one-block-dev'
    fr=json.loads((fresh/'export.json').read_text(encoding='utf8'));fa=json.loads((fresh/'audit.json').read_text(encoding='utf8'))
    block_path=a.base/'lens-block-allocation.json';blockaudit=json.loads((a.base/'lens-block-allocation-audit.json').read_text(encoding='utf8'))
    if not blockaudit['passed'] or sha(block_path)!=blockaudit['report_sha256'] or sha(a.original/'gradients.npz')!=old['gradients_sha256'] or not fa['passed'] or sha(fresh/'gradients.npz')!=fr['gradients_sha256'] or fr['base_sha256']!=old['base_sha256']:raise ValueError('input lineage mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=z['fit_gradients'].astype(np.float64);fitroots=z['fit_roots'].copy();dev=z['dev_gradients'].astype(np.float64);devroots=z['dev_roots'].copy()
    with np.load(fresh/'gradients.npz',allow_pickle=False) as z:new=z['dev_gradients'].astype(np.float64);newroots=z['dev_roots'].copy()
    blocks={'D.weight':slice(0,256),'E.weight':slice(256,512),'R.weight':slice(512,532)}
    unit=fit/np.linalg.norm(fit,axis=1,keepdims=True)
    pfit={key:float(np.mean([np.sum(unit[fitroots==r,sl]**2,axis=1).mean() for r in np.unique(fitroots)])) for key,sl in blocks.items()}
    weighted=np.vstack([unit[fitroots==r]/np.sqrt(np.sum(fitroots==r)) for r in np.unique(fitroots)])
    bases={}
    for name,folder in ARMS.items():
        path=a.base/folder/'jacobian_raw.npz';probe=json.loads((path.parent/'probe.json').read_text(encoding='utf8'))
        if sha(path)!=probe['jacobian_sha256'] or probe['base_sha256']!=old['base_sha256']:raise ValueError('Theta witness mismatch')
        with np.load(path,allow_pickle=False) as z:j=z['jacobian'].astype(np.float64)
        bases[name]=np.linalg.svd(j,full_matrices=False)[0][:,:16]
    bases['pca']=np.linalg.svd(weighted.T,full_matrices=False)[0][:,:16]
    for seed in (801,802,803,804):bases[f'random_{seed}']=np.linalg.qr(np.random.default_rng(seed).normal(size=(532,16)),mode='reduced')[0]
    ptheta={key:float(np.sum(bases['translated'][sl]**2)/16) for key,sl in blocks.items()}
    if any(not np.isfinite(pfit[k]) or not np.isfinite(ptheta[k]) or pfit[k]<=0 or ptheta[k]<=0 for k in blocks):raise ValueError('invalid block fractions')
    factors={key:float(np.sqrt(pfit[key]/ptheta[key])) for key in blocks};scale=np.zeros(532)
    for key,sl in blocks.items():scale[sl]=factors[key]
    scaled={name:np.linalg.qr(scale[:,None]*q,mode='reduced')[0] for name,q in bases.items()}
    cohorts={}
    for label,g,roots in [('original_dev',dev,devroots),('fresh_one_block',new,newroots)]:
        if g.shape!=(192,532) or len(set(roots))!=12:raise ValueError('cohort mismatch')
        denom=np.sum(g*g,axis=1);rows=[]
        values={name:{'unscaled':np.sum((g@q)**2,axis=1)/denom,'scaled':np.sum((g@scaled[name])**2,axis=1)/denom} for name,q in bases.items()}
        for root in np.unique(roots):
            mask=roots==root;rows.append({'root':int(root),'n_chunks':int(mask.sum()),'capture':{name:{arm:float(v[mask].mean()) for arm,v in m.items()} for name,m in values.items()}})
        means={name:{arm:float(np.mean([r['capture'][name][arm] for r in rows])) for arm in ('unscaled','scaled')} for name in bases}
        cohorts[label]={'roots':rows,'equal_root_mean':means}
    out={'scope':'fit-derived block-scaled counterfactual; scaled spaces are not native Theta',
         'fit_block_fractions':pfit,'translated_basis_block_fractions':ptheta,'block_factors':factors,
         'base_sha256':old['base_sha256'],'original_gradients_sha256':old['gradients_sha256'],'fresh_gradients_sha256':fr['gradients_sha256'],
         'block_allocation_sha256':sha(block_path),'cohorts':cohorts,'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps({'fit':pfit,'theta':ptheta,'factors':factors,'means':{k:v['equal_root_mean'] for k,v in cohorts.items()}}))
if __name__=='__main__':main()
