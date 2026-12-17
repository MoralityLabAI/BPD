"""Recheck real target-store rows and independently replay family scores."""
import hashlib,json
from pathlib import Path
import numpy as np
from safetensors import safe_open

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--pairs-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    data=np.load(a.pairs_dir/'pairs.npz',allow_pickle=False)
    x=np.asarray(data['small'],dtype=np.float64);y=np.asarray(data['target'],dtype=np.float64)
    keys=data['keys'];family=data['family'];split=data['split']
    index={key:i for i,key in enumerate(json.loads((a.base/'inputs/theta/preprocessing/lape_index.json').read_text(encoding='utf8')))}
    with safe_open(str(a.base/'inputs/theta/preprocessing/lape.safetensors'),framework='np',device='cpu') as f:
        target=f.get_slice('embeddings')
        max_store_error=max(float(np.max(np.abs(target[index[key]:index[key]+1][0,:512].astype(np.float64)-y[i]))) for i,key in enumerate(keys))
    if max_store_error!=0:raise ValueError('paired targets do not match exact store rows')
    def normalize(z):return z/np.linalg.norm(z,axis=1,keepdims=True)
    x=normalize(x);y=normalize(y);fit=split=='fit';dev=split=='dev'
    def regress(z):
        groups=family[fit];names,counts=np.unique(groups,return_counts=True)
        w=np.array([1/(len(names)*counts[np.where(names==g)[0][0]]) for g in groups])
        xx=x[fit];xbar=(w[:,None]*xx).sum(0);ybar=(w[:,None]*z).sum(0)
        xc=xx-xbar;yc=z-ybar
        co=np.linalg.solve(xc.T@(xc*w[:,None])+.01*np.eye(x.shape[1]),xc.T@(yc*w[:,None]))
        return co,ybar-xbar@co
    co,b=regress(y[fit]);rng=np.random.default_rng(305001);cs,bs=regress(y[fit][rng.permutation(fit.sum())])
    names,counts=np.unique(family[fit],return_counts=True);weights=np.array([1/(len(names)*counts[np.where(names==g)[0][0]]) for g in family[fit]])
    mean=normalize((weights[:,None]*y[fit]).sum(0)[None])[0]
    prediction={'raw':x[dev],'ridge':normalize(x[dev]@co+b),'shuffled':normalize(x[dev]@cs+bs),'mean':np.repeat(mean[None],int(dev.sum()),axis=0)}
    scores={name:float(np.mean([np.mean(np.sum(prediction[name][family[dev]==g]*y[dev][family[dev]==g],axis=1)) for g in np.unique(family[dev])])) for name in prediction}
    report=json.loads((a.base/'family-bridge/report.json').read_text(encoding='utf8'))
    max_score_error=max(abs(scores[k]-report['scores'][k]) for k in scores)
    if max_score_error>1e-8:raise ValueError('independent family score replay mismatch')
    result={'passed':True,'exact_store_max_abs_error':max_store_error,'independent_scores':scores,
            'max_score_error':max_score_error,'pairs_sha256':sha(a.pairs_dir/'pairs.npz'),
            'bridge_report_sha256':sha(a.base/'family-bridge/report.json'),
            'scope':'target row and numerical score replay; not independent evidence of causality'}
    a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
