"""Audit saved Theta geometry with Gram eigendecomposition and QR controls."""
import argparse,json
from pathlib import Path
import numpy as np
from research.bpd_foundations.theta01.probe import sha_stream

def audit(root):
    report=json.loads((root/'geometry.json').read_text());path=root/'geometry_input.npz'
    if sha_stream(path)!=report['input_sha256']:raise ValueError('geometry input hash mismatch')
    with np.load(path,allow_pickle=False) as z:
        j=z['jacobian'].astype(np.float64);fit=z['fit_gradients'].astype(np.float64);dev=z['dev_gradients'].astype(np.float64)
        fr=z['fit_roots'].copy();dr=z['dev_roots'].copy()
    if set(fr.tolist())&set(dr.tolist()) or not all(np.isfinite(x).all() for x in (j,fit,dev)):
        raise ValueError('invalid audit input')
    eig,vec=np.linalg.eigh(j.T@j);order=np.argsort(eig)[::-1];eig=eig[order];vec=vec[:,order]
    r=report['rank'];
    if r<1 or np.any(eig[:r]<=0):raise ValueError('nonpositive sampled eigenvalue')
    q=(j@vec[:,:r])/np.sqrt(eig[:r])[None,:]
    norms=np.linalg.norm(fit,axis=1);unit=fit/norms[:,None]
    weighted=np.vstack([unit[fr==x]/np.sqrt(np.sum(fr==x)) for x in np.unique(fr)])
    pe,pv=np.linalg.eigh(weighted@weighted.T);order=np.argsort(pe)[::-1];pe=pe[order];pv=pv[:,order]
    if np.any(pe[:r]<=0):raise ValueError('nonpositive PCA eigenvalue')
    pca=(weighted.T@pv[:,:r])/np.sqrt(pe[:r])[None,:]
    random=[np.linalg.qr(np.random.default_rng(seed).normal(size=(j.shape[0],r)),mode='reduced')[0] for seed in (801,802,803,804)]
    capture=lambda basis:np.sum((dev@basis)**2,axis=1)/np.sum(dev**2,axis=1)
    theta=capture(q);pc=capture(pca);shams=np.stack([capture(x) for x in random])
    update=(dev@j)@j.T;den=np.linalg.norm(update,axis=1)*np.linalg.norm(dev,axis=1)
    cosine=np.divide(np.sum(dev*update,axis=1),den,out=np.zeros_like(den),where=den>0)
    maximum=0.
    for row in report['root_rows']:
        mask=dr==int(row['root'])
        if int(mask.sum())!=row['n_cases']:raise ValueError('root count mismatch')
        checks=[(theta[mask].mean(),row['theta']),(pc[mask].mean(),row['pca']),(cosine[mask].mean(),row['kernel_cosine'])]
        checks.extend(zip(shams[:,mask].mean(axis=1),row['random']))
        maximum=max(maximum,*[abs(float(x)-float(y)) for x,y in checks])
    singular=np.sqrt(eig[:r]);weights=eig[:r]/eig[:r].sum()
    entropy_rank=float(np.exp(-np.sum(weights*np.log(weights))))
    participation=float(1/np.sum(weights**2))
    singular_error=float(np.max(np.abs(singular-np.asarray(report['singular_values']))))
    if maximum>1e-8 or singular_error>1e-8:raise ValueError('independent geometry mismatch')
    return {'status':'PASS','source_geometry_sha256':sha_stream(root/'geometry.json'),
            'input_sha256':sha_stream(path),'rank':r,'maximum_root_metric_error':maximum,
            'maximum_singular_value_error':singular_error,'sampled_entropy_effective_rank':entropy_rank,
            'sampled_participation_ratio':participation,
            'theta_root_mean':float(np.mean([x['theta'] for x in report['root_rows']])),
            'pca_root_mean':float(np.mean([x['pca'] for x in report['root_rows']])),
            'random_root_mean':float(np.mean([np.mean(x['random']) for x in report['root_rows']]))}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--direct',type=Path,required=True)
    p.add_argument('--shuffled',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result={'scope':'independent saved-geometry replay; no model rerun or behavioral inference',
            'direct':audit(a.direct),'shuffled':audit(a.shuffled),'source_sha256':sha_stream(Path(__file__))}
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
