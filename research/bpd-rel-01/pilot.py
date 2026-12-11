"""BPD-REL-01: constructed CPU pilot; no pretrained models or sealed data."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import json, hashlib, platform, sys
from pathlib import Path
K=(16,32,64,128,256,512)
REGIMES=('isometry','anisotropy','private','nonlinear')
WORLDS=64
D=24
ROOTS_TRAIN=128
ROOTS_TEST=32
VISITS=4
SEED=20261211

def norm(x): return np.linalg.norm(x,axis=-1,keepdims=True)
def unit(x): return x/np.maximum(norm(x),1e-12)
def ridge(x,y,lam=1e-3):
    return np.linalg.solve(x.T@x+lam*np.eye(x.shape[1]),x.T@y)
def whitener(x):
    mu=x.mean(0); xc=x-mu
    v,q=np.linalg.eigh(xc.T@xc/len(xc)); keep=v>v.max()*1e-9
    return mu,q[:,keep]/np.sqrt(v[keep]),(q[:,keep]*np.sqrt(v[keep])).T

def trajectories(rng,n,ops):
    h=rng.normal(size=(n,D))*rng.lognormal(0,.35,(n,1)); seq=[h.copy()]; labels=[]
    for _ in range(VISITS-1):
        op=rng.integers(0,4,n); labels.append(op)
        h=.94*h+ops[op]; seq.append(h.copy())
    return np.stack(seq,1).reshape(-1,D),np.stack(labels,1).reshape(-1)

def lookup(x,y):
    return float(np.mean(np.argmax(unit(x)@unit(y).T,axis=1)==np.arange(len(x))))
def quality(pred,y):
    return [lookup(pred,y),float(np.linalg.norm(pred-y)/np.linalg.norm(y))]
def fingerprint(x,a): return unit(x)@unit(a).T

def encode_decode(a,b,x,y,ids,whiten=False):
    if whiten:
        ma,wa,_=whitener(a); mb,wb,ib=whitener(b)
        a,x=(a-ma)@wa,(x-ma)@wa; b,y=(b-mb)@wb,(y-mb)@wb
    ra,rb=fingerprint(x,a[ids]),fingerprint(y,b[ids]);
    # Reconstruct a target direction from its anchor inner products. Estimate target norm
    # from matched training norms only; test target norm is never provided to the decoder.
    rel=ra@np.linalg.pinv(unit(b[ids]).T,rcond=1e-8)
    scale=float(np.sum(norm(a)*norm(b))/np.sum(norm(a)**2))
    pred=rel*norm(x)*scale
    if whiten: pred,y=pred@ib+mb,y@ib+mb
    return [lookup(ra,rb),*quality(pred,y)]

def make_world(seed):
    rng=np.random.default_rng(seed)
    ops=unit(rng.normal(size=(4,D)))*2.5
    a0,la=trajectories(rng,ROOTS_TRAIN,ops); x0,lx=trajectories(rng,ROOTS_TEST,ops)
    qa=np.linalg.qr(rng.normal(size=(32,D)))[0].T
    qb=np.linalg.qr(rng.normal(size=(48,48)))[0].T
    bq=qb[:D]; pq=qb[D:2*D]
    a,x=a0@qa,x0@qa
    perm=rng.permutation(len(a)); results={}
    for regime in REGIMES:
        if regime=='isometry': b,y=a0@bq,x0@bq
        elif regime=='anisotropy':
            w=np.geomspace(.2,5,D); b,y=(a0*w)@bq,(x0*w)@bq
        elif regime=='private':
            b=a0@bq+.8*rng.normal(size=a0.shape)@pq
            y=x0@bq+.8*rng.normal(size=x0.shape)@pq
        else: b,y=np.tanh(a0)@bq,np.tanh(x0)@bq
        pred=x@ridge(a,b)
        # Thin rectangular Procrustes between training PCA subspaces of equal rank.
        _,_,va=np.linalg.svd(a,full_matrices=False); _,_,vb=np.linalg.svd(b,full_matrices=False)
        u,_,v=np.linalg.svd((a@va[:D].T).T@(b@vb[:D].T),full_matrices=False)
        pro=x@va[:D].T@u@v@vb[:D]
        r={'dense':quality(pred,y),'procrustes':quality(pro,y),'anchors':{}}
        for k in K:
            ids=perm[:k]
            r['anchors'][str(k)]={'cosine':encode_decode(a,b,x,y,ids),'whitened':encode_decode(a,b,x,y,ids,True)}
        # Fixed k=64 for operation decoding and matched anchor-shuffle controls.
        ids=perm[:64]
        ma,wa,_=whitener(a);mb,wb,_=whitener(b)
        aw,xw=(a-ma)@wa,(x-ma)@wa;bw,yw=(b-mb)@wb,(y-mb)@wb
        ra=fingerprint(xw,aw[ids]); rb=fingerprint(yw,bw[ids]);
        sh1=lookup(ra,rb[:,rng.permutation(len(ids))]);sh2=lookup(ra,rb[:,rng.permutation(len(ids))]);r['sham']=[sh1,sh2]
        # Label of the transition just taken, not a prediction of a future random label.
        def delta(z): return np.diff(z.reshape(-1,VISITS,z.shape[-1]),axis=1).reshape(-1,z.shape[-1])
        def classify(f,g):
            p=np.stack([f[la==i].mean(0) for i in range(4)])
            return float(np.mean(np.argmax(unit(g)@unit(p).T,axis=1)==lx))
        r['transition']={
            'cosine':classify(delta(fingerprint(a,a[ids])),delta(fingerprint(y,b[ids]))),
            'whitened':classify(delta(fingerprint(aw,aw[ids])),delta(fingerprint(yw,bw[ids]))),
            'native_upper':classify(delta(b),delta(y)),
            'dense':classify(delta(a@ridge(a,b)),delta(y)),
            'shuffled':classify(delta(fingerprint(aw,aw[ids])),delta(rb[:,rng.permutation(len(ids))]))}
        results[regime]=r
    return results

def main():
    # Exact invariance and radial collision unit tests, and split construction check.
    r=np.random.default_rng(19); x=r.normal(size=(12,D));a=r.normal(size=(64,D));q=np.linalg.qr(r.normal(size=(D,D)))[0]
    assert np.max(np.abs(fingerprint(x,a)-fingerprint(x@q,a@q)))<1e-12
    assert np.max(np.abs(fingerprint(x,a)-fingerprint(3*x,a)))<1e-12
    assert np.max(np.abs(norm(3*x)-3*norm(x)))<1e-12
    assert np.linalg.matrix_rank(unit(a[:16]))<=16
    assert ROOTS_TRAIN*VISITS>=max(K)
    assert len(set(range(ROOTS_TRAIN)).intersection(range(ROOTS_TRAIN,ROOTS_TRAIN+ROOTS_TEST)))==0
    worlds=[make_world(SEED+i) for i in range(WORLDS)]
    rng=np.random.default_rng(42)
    def summarise(v):
        v=np.asarray(v); bs=v[rng.integers(0,len(v),size=(2000,len(v)))].mean(1)
        return {'mean':np.mean(v,axis=0).tolist(),'ci95':np.quantile(bs,[.025,.975],axis=0).tolist()}
    summary={}
    for regime in REGIMES:
        rows=[w[regime] for w in worlds]; s={}
        for arm in ('dense','procrustes'):s[arm]=summarise([w[arm] for w in rows])
        s['anchors']={str(k):{arm:summarise([w['anchors'][str(k)][arm] for w in rows]) for arm in ('cosine','whitened')} for k in K}
        s['transition']={arm:summarise([w['transition'][arm] for w in rows]) for arm in rows[0]['transition']}
        s['sham']=summarise([w['sham'] for w in rows]);summary[regime]=s
    # Exploratory primary geometry contrast; no heldout confirmation and no native causal claim.
    rows=[w['anisotropy'] for w in worlds]; effects=[w['anchors']['64']['whitened'][0]-w['anchors']['64']['cosine'][0] for w in rows]
    primary=summarise(effects)
    spec={'schema_version':1,'experiment_id':'BPD-REL-01-constructed','independent_unit':'independent generator world (paired random encoders and fresh roots)','alpha':'0.05','scientific_min_effect':'0.08','target_effect':'0.20','measurement_resolution':'0.0078125','sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':48,'confirm_units_planned':64,'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':True,'pilot':[{'unit_id':str(SEED+i),'paired_effect':str(e),'sham_effects':[str(w['sham'][0]-w['sham'][1])]} for i,(w,e) in enumerate(zip(rows,effects))]}
    root=Path(__file__).parent
    result={'evidence':'constructed development only','seed':SEED,'numpy':np.__version__,'python':platform.python_version(),'worlds':WORLDS,'train_roots_per_world':ROOTS_TRAIN,'test_roots_per_world':ROOTS_TEST,'visits':VISITS,'latent_dim':D,'native_dims':[32,48],'assertions_passed':6,'metric_order':{'anchors':['fingerprint_retrieval','reconstruction_retrieval','relative_l2'],'dense/procrustes':['retrieval','relative_l2']},'primary':primary,'summary':summary,'world_results':worlds}
    (root/'results.json').write_text(json.dumps(result,indent=2)+'\n');(root/'preflight_input.json').write_text(json.dumps(spec,indent=2)+'\n')
    print('primary',primary)
    for reg,s in summary.items():
        print(reg,'dense',s['dense']['mean'],'proc',s['procrustes']['mean'],'k64', {k:v['mean'] for k,v in s['anchors']['64'].items()},'transition',{k:round(v['mean'],4) for k,v in s['transition'].items()})
        print('sweep',[(k,round(v['cosine']['mean'][0],4),round(v['whitened']['mean'][0],4)) for k,v in s['anchors'].items()])
if __name__=='__main__':main()
