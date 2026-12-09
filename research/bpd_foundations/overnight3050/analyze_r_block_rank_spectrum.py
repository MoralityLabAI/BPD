"""Fixed nested-rank R-block fit-PCA and random gradient geometry."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
RANKS=(1,2,4,8,16);SEEDS=(801,802,803,804)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    old=json.loads((a.original/'export.json').read_text(encoding='utf8'));fresh=a.base/'paired-one-block-dev'
    fr=json.loads((fresh/'export.json').read_text(encoding='utf8'));fa=json.loads((fresh/'audit.json').read_text(encoding='utf8'))
    prior=a.base/'block-only-baselines.json';audit=json.loads((a.base/'block-only-baselines-audit.json').read_text(encoding='utf8'))
    if not audit['passed'] or sha(prior)!=audit['report_sha256'] or sha(a.original/'gradients.npz')!=old['gradients_sha256'] or not fa['passed'] or sha(fresh/'gradients.npz')!=fr['gradients_sha256'] or fr['base_sha256']!=old['base_sha256']:raise ValueError('input mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=z['fit_gradients'].astype(np.float64);fitroots=z['fit_roots'].copy();dev=z['dev_gradients'].astype(np.float64);devroots=z['dev_roots'].copy()
    with np.load(fresh/'gradients.npz',allow_pickle=False) as z:new=z['dev_gradients'].astype(np.float64);newroots=z['dev_roots'].copy()
    unit=fit/np.linalg.norm(fit,axis=1,keepdims=True);w=np.vstack([unit[fitroots==r,512:532]/np.sqrt(np.sum(fitroots==r)) for r in np.unique(fitroots)])
    pca,s,_=np.linalg.svd(w.T,full_matrices=False)
    if len(s)!=20 or s[15]<=1e-12:raise ValueError('insufficient fit rank')
    random={f'random_{seed}':np.linalg.qr(np.random.default_rng(seed).normal(size=(20,16)),mode='reduced')[0] for seed in SEEDS}
    cohorts={}
    for name,g,roots in [('original_dev',dev,devroots),('fresh_one_block',new,newroots)]:
        if g.shape!=(192,532) or len(set(roots))!=12:raise ValueError('cohort mismatch')
        block=g[:,512:532];total=np.sum(g*g,axis=1);local=np.sum(block*block,axis=1)
        if np.any(local<=1e-20):raise ValueError('zero R-block gradient')
        ranks={}
        for rank in RANKS:
            bases={'pca':pca[:,:rank],**{k:q[:,:rank] for k,q in random.items()}}
            vals={label:{'global':np.sum((block@q)**2,axis=1)/total,'within_R':np.sum((block@q)**2,axis=1)/local} for label,q in bases.items()}
            rows=[]
            for root in np.unique(roots):
                mask=roots==root;rows.append({'root':int(root),'n_chunks':int(mask.sum()),'capture':{label:{m:float(x[mask].mean()) for m,x in values.items()} for label,values in vals.items()}})
            means={label:{metric:float(np.mean([r['capture'][label][metric] for r in rows])) for metric in ('global','within_R')} for label in bases}
            ranks[str(rank)]={'isotropic_within_R_reference':rank/20,'roots':rows,'equal_root_mean':means}
        cohorts[name]=ranks
    p=(s*s)/(s@s);nz=p[p>0]
    out={'scope':'post-result nested-rank R-block geometry; not causal or a gate','ranks':list(RANKS),'seeds':list(SEEDS),
         'fit_singular_values':s.tolist(),'fit_entropy_effective_rank':float(np.exp(-np.sum(nz*np.log(nz)))),
         'fit_participation_ratio':float(1/np.sum(p*p)),'base_sha256':old['base_sha256'],
         'original_gradients_sha256':old['gradients_sha256'],'fresh_gradients_sha256':fr['gradients_sha256'],
         'block_baselines_sha256':sha(prior),'cohorts':cohorts,'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps({'singular_values':s.tolist(),'means':{k:{r:x['equal_root_mean'] for r,x in v.items()} for k,v in cohorts.items()}}))
if __name__=='__main__':main()
