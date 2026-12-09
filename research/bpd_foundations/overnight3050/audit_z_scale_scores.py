"""Replay all baseline chunks and rootwise z-scale metrics with torch FP64."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--export',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--fresh',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    report=json.loads(a.report.read_text(encoding='utf8'));rec=json.loads((a.export/'export.json').read_text(encoding='utf8'))
    if sha(a.export/'gradients.npz')!=report['gradients_sha256'] or sha(a.export/'audit.json')!=report['audit_sha256'] or sha(a.original/'gradients.npz')!=rec['old_gradients_sha256'] or sha(a.fresh/'gradients.npz')!=rec['fresh_gradients_sha256']:raise ValueError('input lineage mismatch')
    with np.load(a.export/'gradients.npz',allow_pickle=False) as z:g=torch.tensor(z['gradients'],dtype=torch.float64);roots=z['roots'].copy();cohorts=z['cohort'].copy()
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:old=z['dev_gradients'].copy();oldr=z['dev_roots'].copy()
    with np.load(a.fresh/'gradients.npz',allow_pickle=False) as z:new=z['dev_gradients'].copy();newr=z['dev_roots'].copy()
    original_audit=json.loads((a.export/'audit.json').read_text(encoding='utf8'));errors=[];base_error=0.
    for cohort in ('original_dev','fresh_one_block'):
        reference,refroots=(old,oldr) if cohort=='original_dev' else (new,newr)
        checks=[x for x in original_audit['results'] if x['cohort']==cohort]
        assert len(checks)==12
        eligible=max(x['absolute_error_h_0.003'] for x in checks)<=.001 and all(x['teacher_sha256_matches'] for x in checks)
        assert (cohort in report['cohorts'])==eligible and (cohort in report['skipped_cohorts'])!=eligible
        for root in np.unique(roots[cohorts==cohort]):
            ix=np.flatnonzero((roots==root)&(cohorts==cohort));ri=np.flatnonzero(refroots==root);assert len(ix)==len(ri)==16
            base_error=max(base_error,float(np.max(np.abs(g[ix,0].numpy()-reference[ri]))))
        if not eligible:continue
        for row in report['cohorts'][cohort]['roots']:
            ix=np.flatnonzero((roots==row['root'])&(cohorts==cohort));ri=np.flatnonzero(refroots==row['root']);assert len(ix)==len(ri)==16
            for j,scale in enumerate((1,8)):
                x=g[ix,j];total=(x*x).sum(1);r=(x[:,512:532]**2).sum(1);t=(x[:,[516,521,526,531]]**2).sum(1)
                vals={'mean_gradient_norm':float(torch.sqrt(total).mean()),'R_fraction_of_total':float((r/total).mean()),
                      'target_fraction_of_R':float((t/r).mean()),'target_fraction_of_total':float((t/total).mean())}
                errors.extend(abs(value-row['arms'][str(scale)][key]) for key,value in vals.items())
    maximum=float(max(errors));assert maximum<1e-8 and base_error<=1e-5
    out={'passed':True,'maximum_metric_error':maximum,'baseline_all_chunk_max_abs_error':base_error,
         'report_sha256':sha(a.report),'method':'independent torch FP64 coordinate sums and all baseline chunk replays',
         'scope':'fixed computational gradient counterfactual, no behavioral or gate claim'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
