"""Fixed rank-16 leave-one-fit-root-out gradient geometry sensitivity."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with np.load(a.input,allow_pickle=False) as z:
        fit=z['fit_gradients'].astype(np.float64);dev=z['dev_gradients'].astype(np.float64)
        fr=z['fit_roots'].copy();dr=z['dev_roots'].copy()
    fit_roots=np.unique(fr);dev_roots=np.unique(dr)
    assert len(fit_roots)==len(dev_roots)==12 and not set(fr).intersection(set(dr)) and fit.shape[1]==dev.shape[1]==532
    assert all(np.sum(fr==r)==16 for r in fit_roots) and all(np.sum(dr==r)==16 for r in dev_roots)
    fit=fit/np.linalg.norm(fit,axis=1,keepdims=True)
    def calc(kept):
        mat=np.vstack([fit[fr==r]/np.sqrt(np.sum(fr==r)) for r in kept])
        u,s,_=np.linalg.svd(mat.T,full_matrices=False);assert np.sum(s>1e-10)>=16
        cap=np.sum((dev@u[:,:16])**2,axis=1)/np.sum(dev**2,axis=1)
        vals=[float(cap[dr==r].mean()) for r in dev_roots]
        return vals
    full=calc(fit_roots);folds=[]
    for removed in fit_roots:
        vals=calc(fit_roots[fit_roots!=removed]);folds.append({'removed_fit_root':int(removed),'dev_root_capture':vals,'mean_capture':float(np.mean(vals))})
    random=[]
    for seed in (801,802,803,804):
        q=np.linalg.qr(np.random.default_rng(seed).normal(size=(532,16)),mode='reduced')[0]
        cap=np.sum((dev@q)**2,axis=1)/np.sum(dev**2,axis=1)
        random.append([float(cap[dr==r].mean()) for r in dev_roots])
    out={'scope':'post-result sensitivity only; no new roots or behavioral evidence','rank':16,
         'input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'dev_roots':[int(r) for r in dev_roots],'full_dev_root_capture':full,'full_mean':float(np.mean(full)),
         'random_dev_root_capture':random,'random_mean':float(np.mean(random)),'folds':folds,
         'fold_mean_min':float(min(x['mean_capture'] for x in folds)),'fold_mean_max':float(max(x['mean_capture'] for x in folds)),
         'fold_mean_average':float(np.mean([x['mean_capture'] for x in folds]))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps({k:out[k] for k in ('full_mean','random_mean','fold_mean_min','fold_mean_max','fold_mean_average')}))
if __name__=='__main__':main()
