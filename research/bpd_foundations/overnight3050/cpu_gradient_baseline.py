"""Fixed-rank native gradient baselines; no Theta model or causal readout."""
import hashlib,json,os,sys,time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from research.bpd_foundations.theta01.geometry import basis,capture

source=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
start=time.monotonic()
with np.load(source,allow_pickle=False) as z:
    fit=z['fit_gradients'].astype(np.float64);dev=z['dev_gradients'].astype(np.float64)
    fr=z['fit_roots'].copy();dr=z['dev_roots'].copy()
if fit.shape!=(192,532) or dev.shape!=(192,532) or len(set(fr))!=12 or len(set(dr))!=12 or set(fr)&set(dr):
    raise ValueError('unexpected gradient roster')
if any(not np.isfinite(x).all() or np.any(np.linalg.norm(x,axis=1)==0) for x in (fit,dev)):
    raise ValueError('nonfinite or zero gradient')
u=fit/np.linalg.norm(fit,axis=1,keepdims=True)
weighted=np.vstack([u[fr==r]/np.sqrt(np.sum(fr==r)) for r in np.unique(fr)])
pca,s=basis(weighted.T)
if pca.shape[1]<16: raise ValueError('insufficient fit rank')
pc=capture(pca[:,:16],dev)
random=np.stack([capture(basis(np.random.default_rng(seed).normal(size=(532,16)))[0],dev)
                 for seed in (801,802,803,804)])
rows=[]
for r in np.unique(dr):
    mask=dr==r
    rows.append({'root':int(r),'n_chunks':int(mask.sum()),'pca_capture':float(pc[mask].mean()),
                 'random_capture':[float(x) for x in random[:,mask].mean(axis=1)]})
power=s*s;p=power/power.sum()
report={'evidence':'descriptive native-gradient geometry; no Theta model, causal effect or confirmation',
        'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'input_dtype':'float32','calculation_dtype':'float64','gradient_dimension':532,'rank':16,
        'rank_note':'fixed provisional rank; not matched to unknown Theta rank',
        'fit_roots':len(set(fr)),'development_roots':len(set(dr)),
        'fit_singular_values':s.tolist(),
        'entropy_effective_rank':float(np.exp(-(p*np.log(p)).sum())),
        'participation_ratio':float(power.sum()**2/(power@power)),
        'fit_top16_energy_fraction':float(power[:16].sum()/power.sum()),
        'random_expected_capture':16/532,'random_seeds':[801,802,803,804],
        'pca_capture_mean':float(np.mean([x['pca_capture'] for x in rows])),
        'random_capture_mean':float(np.mean([np.mean(x['random_capture']) for x in rows])),
        'root_rows':rows,'wall_seconds':time.monotonic()-start}
np.savez(out/'basis.npz',pca=pca[:,:16],singular_values=s)
(out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
print(json.dumps({'status':'complete','roots':len(rows),'seconds':report['wall_seconds']}))
