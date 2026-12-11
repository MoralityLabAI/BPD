"""Post-pilot dose diagnostic; same exposed roots, no confirmatory inference."""
import json
from pathlib import Path
import torch
from pilot import (T,K,NROOT,ROOT_SEED,FIT_SEEDS,fit,make_x,dct,project,patch,exact)

@torch.no_grad()
def evaluate(m):
    gen=torch.Generator().manual_seed(ROOT_SEED)
    signs=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]]).repeat(NROOT,1)
    noise=.35*torch.randn((NROOT,T),generator=gen).repeat_interleave(4,dim=0)
    donor=signs.clone();donor[:,1]*=-1
    x=make_x(signs,noise);xd=make_x(donor,noise)
    y=(signs+1)/2;yd=(donor+1)/2
    states=m.states(x);donors=m.states(xd);base=m(x);q=dct()
    random=[torch.linalg.qr(torch.randn(T,K,generator=gen)).Q.T for _ in range(3)]
    bases={'low':q[:K],'high':q[-K:],'random0':random[0],'random1':random[1],'random2':random[2]}
    results=[]
    for loop,(h,hd) in enumerate(zip(states,donors)):
        torch.testing.assert_close(m.resume(hd,loop),m(xd))
        for dose in (.25,.5,1.):
            row=dict(loop=loop,dose=dose,arms={})
            for name,basis in bases.items():
                hp,ok,actual=patch(h,project(hd-h,basis),dose)
                pred=m.resume(hp,loop)
                row['arms'][name]=dict(donor_correct=int((exact(pred,yd)&ok).sum()),clean_correct=int(exact(pred,y).sum()),global_correct=int(((pred[:,0]>0)==y[:,0].bool()).sum()),detail_correct=int(((pred[:,1]>0)==yd[:,1].bool()).sum()),delivery_failures=int((~ok).sum()),mean_relative_dose=float((actual/h.flatten(1).norm(dim=1)).mean()))
            results.append(row)
    return results

if __name__=='__main__':
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    out=[]
    for seed in FIT_SEEDS:
        m,_=fit(seed);out.append(dict(seed=seed,rows=evaluate(m)))
    Path('dose_results.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    for f in out:
        print('seed',f['seed'])
        for r in f['rows']:
            print(r['loop'],r['dose'],*[r['arms'][k]['donor_correct'] for k in ('low','high','random0','random1','random2')])
