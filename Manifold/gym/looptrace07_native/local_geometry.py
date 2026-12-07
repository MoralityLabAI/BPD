"""LT-07R: local linear-response geometry on archived benign TRM measurements.

No checkpoint loading, model execution, new edits, or new root generation.
Calibration and evaluation splits are the original LT-07L engineering split.
The target is paired local output displacement, not terminal state or behavior.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .response_forecast import ROOT, ARMS, sha, score, aggregate

RANKS=(1,2,4,8,16,32,64,128)
RIDGE=1e-6

def nrm(x): return float(np.linalg.norm(x.ravel()))
def tsha(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def load():
    rp=ROOT/'LT07L_REGISTRATION.json'; reg=json.loads(rp.read_text())
    cp=reg['checkpoint_sha256']; ad=reg['adapter_sha256']
    ap=ROOT/'fit_receipts/adapter.npz'; assert sha(ap)==ad
    with np.load(ap,allow_pickle=False) as z: fitted=z['delta'].copy()
    # Use the retained, actually executed matrices, rather than regenerating
    # orientations using a potentially different BLAS or SVD implementation.
    j=ROOT/'lt07j_development/761101'
    jr=json.loads((j/'receipt.json').read_text())
    jp=j/'responses.npz'
    assert sha(jp)==jr['responses_sha256'] and jr['status']=='ALL_ADMITTED'
    assert jr['checkpoint_sha256']==cp and jr['adapter_sha256']==ad
    with np.load(jp,allow_pickle=False) as z:
        deltas={a:z[a+'_delta'].copy() for a in ARMS}
    assert np.array_equal(fitted,deltas['fit'])
    deltas={k:v.astype(np.float64) for k,v in deltas.items()}
    gram=deltas['fit'].T@deltas['fit']
    gram_norm=nrm(gram)
    for a,d in deltas.items():
        assert d.shape==(512,512) and np.isfinite(d).all()
        assert nrm(d.T@d-gram)/gram_norm<2e-6
    base=ROOT/'lt07l_monitor'
    seeds=reg['calibration_seeds']+reg['evaluation_seeds']
    manifest=json.loads((base/'manifest.json').read_text())
    assert [m['seed'] for m in manifest]==seeds
    rows=[]; seen=set(); hashes={}
    for seed in seeds:
        folder=base/str(seed); recpath=folder/'receipt.json'
        r=json.loads(recpath.read_text()); p=folder/'measurements.npz'
        split='calibration' if seed in reg['calibration_seeds'] else 'evaluation'
        assert r['seed']==seed and r['split']==split and r['status']=='ALL_ADMITTED'
        assert r['checkpoint_sha256']==cp and r['adapter_sha256']==ad
        assert r['registration_sha256']==sha(rp) and r['measurements_sha256']==sha(p)
        rid=hashlib.sha256(r['question'].encode()).hexdigest()
        assert rid==r['root_sha256'] and rid not in seen
        seen.add(rid)
        assert [d['arm'] for d in r['delivery']]==list(ARMS)
        with np.load(p,allow_pickle=False) as z:
            x=z['input'].astype(np.float64)
            clean=z['clean'].astype(np.float64)
            selected=z['selected']
            assert x.shape==clean.shape==(96,512) and selected.shape==(96,)
            assert len(set(selected.tolist()))==96 and selected.min()>=0 and selected.max()<97
            assert np.isfinite(x).all() and np.isfinite(clean).all()
            y={}
            for a,c in zip(ARMS,r['delivery']):
                assert c['admitted'] and c['relative_l2']<=.01
                y[a]=z['edited_'+a].astype(np.float64)-clean
                pred=x@deltas[a].T
                err=nrm(y[a]-pred)/max(nrm(pred),1e-30)
                assert np.isfinite(y[a]).all() and err<.01,(seed,a,err)
                # The stored measurement was made in FP32, including the
                # merged-weight matmul. Recompute in float64 on stored inputs.
                # Do not equate this with replaying the original native hook.
            rows.append({'seed':seed,'root':rid,'split':split,'x':x,'y':y})
        hashes[str(seed)]={'receipt_sha256':sha(recpath),'measurements_sha256':sha(p)}
    assert len(rows)==len(seen)==16
    return rows,deltas,{'checkpoint_sha256':cp,'adapter_sha256':ad,
        'registration_sha256':sha(rp),'delta_archive_sha256':sha(jp),
        'delta_sha256_float64':{a:tsha(v) for a,v in deltas.items()},'roots':hashes}

def fit_models(train,deltas):
    x=np.concatenate([r['x'] for r in train],axis=0)
    u,s,vh=np.linalg.svd(x,full_matrices=False)
    keep=s>s[0]*1e-8
    assert keep.sum()>=max(RANKS)
    # Uncentered SVD because the physical write is a linear map through zero.
    frame=vh[keep].T
    lam=RIDGE*float(np.mean(s*s))
    models={}
    for a,d in deltas.items():
        y=np.concatenate([r['y'][a] for r in train],axis=0)
        du,ds,dv=np.linalg.svd(d,full_matrices=False)
        rank=int((ds>ds[0]*1e-7).sum())
        assert rank==2
        v=dv[:rank].T
        # Calibration-only linear regression within the known physical input
        # subspace; no output weights supplied to this fit.
        c=x@v
        fit=np.linalg.lstsq(c,y,rcond=1e-10)[0]
        # Ordinary calibration-only ridge, using all retained clean-input PCs.
        # No edit factors are supplied to this comparator.
        beta=(vh.T*(s/(s*s+lam)))@(u.T@y)
        # Leading response subspace from calibration-only observed writes.
        _,sy,vy=np.linalg.svd(y,full_matrices=False)
        out_basis=vy[:rank].T
        models[a]={'d':d,'v':v,'fit':fit,'beta':beta,'out_basis':out_basis,
            'delta_rank':rank,'delta_singular_values':ds[:rank].tolist(),
            'calibration_write_singular_values':sy[:8].tolist(),
            'calibration_write_rank2_energy':float(np.sum(sy[:2]**2)/np.sum(sy**2)),
            'physical_input_projection_overlap':{
                str(k):float(np.sum((frame[:,:k].T@v)**2)/rank) for k in RANKS}}
    return frame,s,models

def predict(x,frame,m):
    d=m['d'];v=m['v']; basis=m['out_basis']
    exact=x@d.T
    p={'zero':np.zeros_like(exact),'known_delta':exact,
        'physical_rank2_factor':(x@v)@(v.T@d.T),
        'calibration_fit_in_physical_frame':(x@v)@m['fit'],
        'calibration_ridge':x@m['beta'],
        'calibration_ridge_rank2_output':((x@m['beta'])@basis)@basis.T}
    for k in RANKS:
        q=frame[:,:k]
        p[f'clean_pca_{k}']=((x@q)@q.T)@d.T
    return p

def evaluate(rows,deltas):
    train=[r for r in rows if r['split']=='calibration']
    test=[r for r in rows if r['split']=='evaluation']
    assert len(train)==len(test)==8 and not {r['root'] for r in train}&{r['root'] for r in test}
    frame,s,models=fit_models(train,deltas)
    results=[]; clean_rows=[]
    for r in test:
        x=r['x']
        clean_rows.append({'seed':r['seed'],'clean_input_energy':float(np.sum(x*x)),
          'clean_pca_energy_fraction':{str(k):float(np.sum((x@frame[:,:k])**2)/np.sum(x*x)) for k in RANKS}})
        for a,m in models.items():
            predictions=predict(x,frame,m)
            # The known-delta formula and its physical rank-two reduction
            # must agree to numerical tolerance on each evaluation input.
            assert nrm(predictions['known_delta']-predictions['physical_rank2_factor'])/nrm(predictions['known_delta'])<2e-6
            truth=r['y'][a]
            for name,p in predictions.items():
                results.append({'seed':r['seed'],'arm':a,'method':name,**score(p,truth)})
    stats={'all':aggregate(results),'by_arm':{a:aggregate([z for z in results if z['arm']==a]) for a in ARMS},
        'by_seed':{str(r['seed']):aggregate([z for z in results if z['seed']==r['seed']]) for r in test}}
    info={a:{k:v for k,v in m.items() if k not in ('d','v','fit','beta','out_basis')} for a,m in models.items()}
    return {'scores':stats,'rows':results,'clean_input_rows':clean_rows,'physical_geometry':info,
            'calibration_clean_singular_values':s.tolist(),'ridge_relative':RIDGE,
            'training_roots':[r['seed'] for r in train],'evaluation_roots':[r['seed'] for r in test]}

def selftest():
    # A high-variance clean direction may be irrelevant to an edit; the
    # physical row-space factor must still reproduce the full write.
    x=np.array([[100.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    d=np.array([[0.,2.,0.],[0.,0.,3.],[0.,0.,0.]])
    _,_,vh=np.linalg.svd(d,full_matrices=False)
    v=vh[:2].T
    np.testing.assert_allclose((x@v)@(v.T@d.T),x@d.T,atol=1e-12)
    q=np.eye(3)[:,:1]
    assert nrm((x@q)@q.T@d.T)==0
    assert score(np.zeros_like(x),x)['relative_squared_error']==1
    return True

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert selftest()
    rows,deltas,prov=load()
    result=evaluate(rows,deltas)
    out={'schema':'lt07r/local-response-geometry/v1',
        'scope':'offline paired local FP32 output prediction on exposed LT-07L roots',
        'provenance':prov,'source_sha256':sha(Path(__file__)),'rank_grid':RANKS,'new_independent_roots':0,
        'result':result,'limitations':['local projection only, no paired terminal state on these roots',
        'one checkpoint and fixed benign rank-two edit family',
        'calibration/evaluation rosters previously scored','all selected token observations clustered by board',
        'no behavioral, safety-detection, or independent checkpoint inference']}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    def compact(z):
        return {k:{'skill':v['energy_weighted_skill_vs_zero'],'mean_case_skill':v['mean_case_skill_vs_zero'],
                   'cosine':v['mean_cosine_nonzero_pairs'],'n':v['n']} for k,v in z.items()}
    print('LT07R all:',json.dumps(compact(result['scores']['all']),allow_nan=False))
    print('LT07R fit:',json.dumps(compact(result['scores']['by_arm']['fit']),allow_nan=False))
    print('LT07R geometry:',json.dumps(result['physical_geometry']['fit'],allow_nan=False))
    print('LT07R clean PCA:',json.dumps({str(k):float(np.mean([r['clean_pca_energy_fraction'][str(k)] for r in result['clean_input_rows']])) for k in RANKS}))
if __name__=='__main__': main()
