"""Evaluate a frozen bridge on two additional development architectures."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(x):
    x=np.asarray(x,dtype=np.float64);n=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(x).all() or np.any(n<=1e-12):raise ValueError('invalid embedding')
    return x/n
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    paired=a.base/'additional-family-pairs/pairs.npz';receipt=json.loads((paired.parent/'receipt.json').read_text(encoding='utf8'))
    bridge=a.base/'family-bridge/bridge.npz';br=json.loads((bridge.parent/'report.json').read_text(encoding='utf8'))
    if sha(paired)!=receipt['pairs_sha256'] or sha(bridge)!=receipt['bridge_sha256'] or sha(bridge)!=br['bridge_sha256']:raise ValueError('input lineage mismatch')
    with np.load(paired,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    with np.load(bridge,allow_pickle=False) as z:b={k:z[k].copy() for k in z.files}
    x=unit(d['small']);y=unit(d['target']);families=d['family'];keys=d['keys'];m=unit(b['mean'][None])[0]
    if x.shape!=(64,512) or y.shape!=x.shape or set(families)!={'family-14','family-15'} or len(set(keys))!=64:raise ValueError('unexpected paired input')
    predictions={'raw':x,'mean':np.repeat(m[None],64,axis=0),'ridge':unit(x@b['coef']+b['bias']),
                 'shuffled':unit(x@b['coef_shuffled']+b['bias_shuffled'])}
    results={};details=[]
    for name,pred in predictions.items():
        family_rows=[]
        for family in sorted(set(families.tolist())):
            ix=np.flatnonzero(families==family);pp=pred[ix];yy=y[ix];sim=pp@yy.T
            cosine=np.sum(pp*yy,axis=1);credit=[];res=[]
            for j,i in enumerate(ix):
                ties=np.flatnonzero(np.abs(sim[j]-sim[j].max())<=1e-12);score=1/len(ties) if j in ties else 0.
                yp=yy[j]-m;xp=pp[j]-m;den=np.linalg.norm(yp)*np.linalg.norm(xp)
                centered=float(yp@xp/den) if den>1e-12 else None
                credit.append(score)
                if centered is not None:res.append(centered)
                details.append({'family':family,'key':str(keys[i]),'arm':name,'cosine':float(cosine[j]),'top1_fractional':score,'residual_cosine':centered})
            family_rows.append({'family':family,'n':len(ix),'cosine':float(cosine.mean()),'top1_fractional':float(np.mean(credit)),
                                'residual_cosine':float(np.mean(res)) if res else None})
        results[name]={'families':family_rows,'cosine':float(np.mean([r['cosine'] for r in family_rows])),
                       'top1_fractional':float(np.mean([r['top1_fractional'] for r in family_rows])),
                       'residual_cosine':float(np.mean([r['residual_cosine'] for r in family_rows])) if all(r['residual_cosine'] is not None for r in family_rows) else None}
    margin=results['ridge']['cosine']-max(results[k]['cosine'] for k in ('raw','mean','shuffled'))
    out={'scope':'two additional development classes; descriptive, no new gate or confirmation',
         'pairs_sha256':sha(paired),'collector_receipt_sha256':sha(paired.parent/'receipt.json'),
         'bridge_sha256':sha(bridge),'source_sha256':sha(Path(__file__)),'results':results,'ridge_minus_strongest':margin,'rows':details}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8');print(json.dumps({'results':results,'ridge_minus_strongest':margin}),flush=True)
if __name__=='__main__':main()
