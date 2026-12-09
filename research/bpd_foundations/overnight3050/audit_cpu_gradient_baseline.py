"""Recompute the fixed PCA projector via an independent Gram eigendecomposition."""
import json,os,sys
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np

source=Path(sys.argv[1]);out=Path(sys.argv[2])
with np.load(source,allow_pickle=False) as z:
    fit=z['fit_gradients'].astype(np.float64);dev=z['dev_gradients'].astype(np.float64)
    fr=z['fit_roots'].copy();dr=z['dev_roots'].copy()
report=json.loads((out/'report.json').read_text())
with np.load(out/'basis.npz',allow_pickle=False) as z:
    stored=z['pca'].copy();singular=z['singular_values'].copy()
unit=fit/np.linalg.norm(fit,axis=1,keepdims=True)
g=np.vstack([unit[fr==r]/np.sqrt(np.sum(fr==r)) for r in np.unique(fr)])
values,vectors=np.linalg.eigh(g@g.T)
order=np.argsort(values)[::-1][:16];vals=values[order];vectors=vectors[:,order]
q=(g.T@vectors)/np.sqrt(vals)[None,:]
projector_error=float(np.linalg.norm(stored@stored.T-q@q.T,ord='fro'))
spec_error=float(np.max(np.abs(np.sqrt(vals)-singular[:16])))
per=[]
for row in report['root_rows']:
    x=dev[dr==row['root']]
    val=float(np.mean(np.sum((x@q)**2,axis=1)/np.sum(x*x,axis=1)))
    per.append(abs(val-row['pca_capture']))
random_errors=[]
for j,seed in enumerate((801,802,803,804)):
    random_basis=np.linalg.qr(np.random.default_rng(seed).normal(size=(532,16)),mode='reduced')[0]
    for row in report['root_rows']:
        x=dev[dr==row['root']]
        value=float(np.mean(np.sum((x@random_basis)**2,axis=1)/np.sum(x*x,axis=1)))
        random_errors.append(abs(value-row['random_capture'][j]))
result={'status':'PASS' if max(per)<1e-8 and max(random_errors)<1e-8 and projector_error<1e-6 and spec_error<1e-8 else 'FAIL',
        'method':'independent Gram eigendecomposition','max_root_capture_abs_error':max(per),
        'random_method':'independent QR decomposition','max_random_capture_abs_error':max(random_errors),
        'projector_frobenius_error':projector_error,'max_singular_abs_error':spec_error}
(out/'independent-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
if result['status']!='PASS':raise SystemExit(1)
