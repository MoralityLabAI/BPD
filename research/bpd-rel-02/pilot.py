"""REL-02: fresh synthetic development only; operation-informed shared geometry."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import json, platform
from pathlib import Path
SEED=2026121200
W=64; N=128; M=48; T=4; D=16; R=8; K=64; O=8
REGIMES=('orthogonal','private','mixed','nonlinear')
ARMS=('raw','full_white','pca8','crosscov8','cca8','cca16','delta_cca8','op_mean8','sham_mean8a','sham_mean8b')
def unit(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def decomp(x):
    m=x.mean(0); z=x-m
    v,q=np.linalg.eigh(z.T@z/len(x)); ok=v>max(v.max()*1e-9,1e-12)
    return m,q[:,ok]/np.sqrt(v[ok]),q[:,ok]*np.sqrt(v[ok])
def delta(x): return np.diff(x.reshape(-1,T,x.shape[-1]),axis=1).reshape(-1,x.shape[-1])
def meanops(x,l): return np.stack([x[l==i].mean(0) for i in range(O)])
def paired_svd(a,b,r):
    u,_,vt=np.linalg.svd(a.T@b,full_matrices=False); return u[:,:r],vt.T[:,:r]
def ridge(a,b,lam=1e-3):
    return np.linalg.solve(a.T@a+lam*np.eye(a.shape[1]),a.T@b)
def retrieval(x,y):
    return float(np.mean(np.argmax(unit(x)@unit(y).T,axis=1)==np.arange(len(x))))
def acc(x,y,l,t): return float(np.mean(np.argmax(unit(y)@unit(meanops(x,l)).T,axis=1)==t))
def generate(rng,n,ops):
    s=rng.normal(size=(n,D)); seq=[s.copy()]; labs=[]
    for _ in range(T-1):
        l=rng.integers(O,size=n); labs.append(l)
        noise=rng.normal(size=(n,D))*np.r_[np.full(R,.12),np.full(D-R,.85)]
        s=.92*s+ops[l]+noise; seq.append(s.copy())
    return np.stack(seq,1).reshape(-1,D),np.stack(labs,1).reshape(-1)
def frames(a,b,l,shams):
    ma,wa,ia=decomp(a);mb,wb,ib=decomp(b)
    x=(a-ma)@wa;y=(b-mb)@wb
    p,q=paired_svd(x,y,R);p16,q16=paired_svd(x,y,D)
    pc,qc=paired_svd(a-ma,b-mb,R)
    pd,qd=paired_svd(delta(x),delta(y),R)
    po,qo=paired_svd(meanops(delta(x),l),meanops(delta(y),l),R)
    sa,sb=paired_svd(meanops(delta(x),shams[0]),meanops(delta(y),shams[0]),R)
    ta,tb=paired_svd(meanops(delta(x),shams[1]),meanops(delta(y),shams[1]),R)
    return ma,mb,{'raw':(np.eye(a.shape[1]),np.eye(b.shape[1])), 'full_white':(wa,wb),'pca8':(wa[:,-R:],wb[:,-R:]),'crosscov8':(pc,qc),'cca8':(wa@p,wb@q),'cca16':(wa@p16,wb@q16),'delta_cca8':(wa@pd,wb@qd),'op_mean8':(wa@po,wb@qo),'sham_mean8a':(wa@sa,wb@sb),'sham_mean8b':(wa@ta,wb@tb)}
def evaluate(a,b,x,y,l,t,ids,shams,truth,train_truth):
    ma,mb,fs=frames(a,b,l,shams); out={}
    for name,(pa,pb) in fs.items():
        aa=(a-ma)@pa;bb=(b-mb)@pb;xx=(x-ma)@pa;yy=(y-mb)@pb
        ra=unit(aa)@unit(aa[ids]).T; rb=unit(bb)@unit(bb[ids]).T
        rx=unit(xx)@unit(aa[ids]).T; ry=unit(yy)@unit(bb[ids]).T
        # Predict target task state from source fingerprints using only matched training targets.
        f=np.c_[ra,np.log1p(np.linalg.norm(aa,axis=1)),np.ones(len(ra))]
        g=np.c_[rx,np.log1p(np.linalg.norm(xx,axis=1)),np.ones(len(rx))]
        pred=g@ridge(f,train_truth)
        out[name]=[retrieval(rx[T-1::T],ry[T-1::T]),acc(delta(ra),delta(ry),l,t),float(np.linalg.norm(pred-truth)/np.linalg.norm(truth))]
    # Same source/target training pairs, same labels, direct dense transport comparator.
    A=np.c_[a,np.ones(len(a))];X=np.c_[x,np.ones(len(x))];bhat=X@ridge(A,b);bt=A@ridge(A,b)
    out['dense']=[retrieval(bhat[T-1::T],y[T-1::T]),acc(delta(bt),delta(y),l,t),float(np.linalg.norm(X@ridge(A,train_truth)-truth)/np.linalg.norm(truth))]
    out['target_native']=[1.,acc(delta(b),delta(y),l,t),float(np.linalg.norm(np.c_[y,np.ones(len(y))]@ridge(np.c_[b,np.ones(len(b))],train_truth)-truth)/np.linalg.norm(truth))]
    return out
def world(seed):
    rng=np.random.default_rng(seed);ops=np.c_[np.eye(R)*1.8,np.zeros((O,D-R))]
    a0,l=generate(rng,N,ops);x0,t=generate(rng,M,ops);ids=rng.permutation(len(a0))[:K];shams=[rng.permutation(l),rng.permutation(l)]
    qa=np.linalg.qr(rng.normal(size=(32,32)))[0];qb=np.linalg.qr(rng.normal(size=(40,40)))[0]
    sa=np.geomspace(.4,2,D);sb=np.geomspace(2,.4,D)
    results={}
    for reg in REGIMES:
        def encode(s,q,scale,other):
            n=len(s);d=q.shape[0]-D
            p=rng.normal(size=(n,d));noise=rng.normal(size=(n,D))
            if reg=='orthogonal': z=np.c_[s,np.zeros_like(p)]
            elif reg=='private': z=np.c_[s*scale,2*p]
            elif reg=='mixed': z=np.c_[(s+.8*noise)*scale,2*p]
            else: z=np.c_[np.tanh(s)*scale+.35*noise,2*p] if other else np.c_[s*scale,2*p]
            return z@q
        a=encode(a0,qa,sa,False);b=encode(a0,qb,sb,True);x=encode(x0,qa,sa,False);y=encode(x0,qb,sb,True)
        results[reg]=evaluate(a,b,x,y,l,t,ids,shams,x0,a0)
    return results
def main():
    rng=np.random.default_rng(7);a=rng.normal(size=(80,8));q=np.linalg.qr(rng.normal(size=(8,8)))[0]
    assert np.allclose(unit(a)@unit(a).T,unit(a@q)@unit(a@q).T)
    assert np.allclose(unit(a),unit(2*a))
    m,w,_=decomp(a);z=(a-m)@w;assert np.allclose(z.T@z/len(z),np.eye(8))
    assert R<=D and K<=N*T and M>O
    assert SEED>20261211+64
    rows=[world(SEED+i) for i in range(W)];assert all(len(w)==len(REGIMES) for w in rows)
    assert all(np.isfinite(v).all() for w in rows for reg in w.values() for v in reg.values())
    r=np.random.default_rng(42);idx=r.integers(W,size=(4000,W))
    def stats(x):
        x=np.asarray(x);return {'mean':x.mean(0).tolist(),'ci95':np.quantile(x[idx].mean(1),[.025,.975],axis=0).tolist()}
    summary={reg:{arm:stats([w[reg][arm] for w in rows]) for arm in rows[0][reg]} for reg in REGIMES}
    # Primary: operation transfer improvement over equal-rank ordinary CCA, mixed regime.
    effects=[w['mixed']['op_mean8'][1]-w['mixed']['cca8'][1] for w in rows]
    spec={'schema_version':1,'experiment_id':'BPD-REL-02-constructed','independent_unit':'fresh generator world','alpha':'0.05','scientific_min_effect':'0.08','target_effect':'0.20','measurement_resolution':str(1/(M*(T-1))),'sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':1,'confirm_units_planned':64,'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':True,'pilot':[{'unit_id':str(SEED+i),'paired_effect':str(e),'sham_effects':[str(w['mixed']['sham_mean8a'][1]-w['mixed']['sham_mean8b'][1])]} for i,(w,e) in enumerate(zip(rows,effects))]}
    d=Path(__file__).parent
    result={'evidence':'synthetic observational development','python':platform.python_version(),'numpy':np.__version__,'worlds':W,'train_roots':N,'test_roots':M,'visits':T,'seed':SEED,'metric_order':['terminal_retrieval','completed_operation_accuracy','shared_state_relative_l2'],'primary':stats(effects),'summary':summary,'world_results':rows,'assertions':7}
    (d/'results.json').write_text(json.dumps(result,indent=2)+'\n');(d/'preflight_input.json').write_text(json.dumps(spec,indent=2)+'\n')
    for reg,s in summary.items():
        print(reg);print('\n'.join(f'{k:15s} '+ ' '.join(f'{v:.5f}' for v in a['mean']) for k,a in s.items()))
    print('PRIMARY',result['primary'])
if __name__=='__main__':main()
