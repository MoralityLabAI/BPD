"""Independently replay PCA sensitivity with torch Gram eigendecomposition."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2)
    with np.load(a.input,allow_pickle=False) as z:
        fit=torch.tensor(z['fit_gradients'],dtype=torch.float64);dev=torch.tensor(z['dev_gradients'],dtype=torch.float64)
        fr=z['fit_roots'].copy();dr=z['dev_roots'].copy()
    report=json.loads(a.report.read_text(encoding='utf8'));assert hashlib.sha256(a.input.read_bytes()).hexdigest()==report['input_sha256']
    fit=torch.nn.functional.normalize(fit,dim=1);roots=np.unique(fr);dev_roots=np.unique(dr)
    def scores(kept):
        w=torch.cat([fit[np.flatnonzero(fr==r)]/np.sqrt(np.sum(fr==r)) for r in kept])
        eig,vec=torch.linalg.eigh(w@w.T);eig=eig[-16:];vec=vec[:,-16:]
        q=(w.T@vec)/torch.sqrt(eig)[None,:]
        cap=((dev@q)**2).sum(1)/(dev**2).sum(1)
        return [float(cap[np.flatnonzero(dr==r)].mean()) for r in dev_roots]
    errors=[abs(x-y) for x,y in zip(scores(roots),report['full_dev_root_capture'])]
    for fold in report['folds']:
        vals=scores(roots[roots!=fold['removed_fit_root']]);errors.extend(abs(x-y) for x,y in zip(vals,fold['dev_root_capture']))
    maximum=max(errors);assert maximum<1e-9
    out={'passed':True,'method':'independent torch FP64 Gram eigendecomposition','maximum_root_capture_error':maximum,
         'report_sha256':hashlib.sha256(a.report.read_bytes()).hexdigest(),'scope':'same roots; numerical replay only'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
