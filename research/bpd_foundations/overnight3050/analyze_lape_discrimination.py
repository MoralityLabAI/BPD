"""Post-result, descriptive centered alignment and within-family retrieval."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--pairs',type=Path,required=True);p.add_argument('--bridge',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with np.load(a.pairs,allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
    with np.load(a.bridge,allow_pickle=False) as z:params={k:z[k].copy() for k in z.files}
    mask=data['split']=='dev';x=unit(data['small'][mask].astype(np.float64));y=unit(data['target'][mask].astype(np.float64))
    families=data['family'][mask];keys=data['keys'][mask];m=unit(params['mean'][None])[0]
    preds={'raw':x,'mean':np.repeat(m[None],len(x),axis=0),'ridge':unit(x@params['coef']+params['bias']),
           'shuffled':unit(x@params['coef_shuffled']+params['bias_shuffled'])}
    results={};details=[]
    for name,pred in preds.items():
        families_out=[]
        for family in sorted(set(families.tolist())):
            ix=np.flatnonzero(families==family);yy=y[ix];pp=pred[ix]
            sim=pp@yy.T;metric=[];residual_cos=[];mse=[]
            for i,global_i in enumerate(ix):
                tied=np.flatnonzero(np.abs(sim[i]-np.max(sim[i]))<=1e-12)
                credit=(1/len(tied)) if i in tied else 0.
                yp=yy[i]-m;xp=pp[i]-m;den=np.linalg.norm(yp)*np.linalg.norm(xp)
                cos=float(yp@xp/den) if den>1e-12 else None
                err=float(np.mean((pp[i]-yy[i])**2));metric.append(credit);mse.append(err)
                if cos is not None:residual_cos.append(cos)
                details.append({'arm':name,'family':family,'key':str(keys[global_i]),'top1_fractional':credit,'residual_cosine':cos,'mse_per_coordinate':err})
            families_out.append({'family':family,'n':len(ix),'top1_fractional':float(np.mean(metric)),
                                 'residual_cosine':float(np.mean(residual_cos)) if residual_cos else None,
                                 'mse_per_coordinate':float(np.mean(mse))})
        results[name]={'families':families_out,'top1_fractional':float(np.mean([q['top1_fractional'] for q in families_out])),
                       'residual_cosine':float(np.mean([q['residual_cosine'] for q in families_out])) if all(q['residual_cosine'] is not None for q in families_out) else None,
                       'mse_per_coordinate':float(np.mean([q['mse_per_coordinate'] for q in families_out]))}
    out={'scope':'exploratory held-out descriptive diagnostic, not a new advancement gate',
         'pairs_sha256':sha(a.pairs),'bridge_sha256':sha(a.bridge),'source_sha256':sha(Path(__file__)),
         'results':results,'rows':details}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8');print(json.dumps(results),flush=True)
if __name__=='__main__':main()
