"""Compare actual R gradients with a frozen-upstream algebraic reference."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(actual,reference):
    actual=actual.reshape(len(actual),-1);reference=reference.reshape(len(reference),-1)
    an=np.linalg.norm(actual,axis=1);rn=np.linalg.norm(reference,axis=1)
    if np.any(an<=1e-12) or np.any(rn<=1e-12) or not np.isfinite(actual).all() or not np.isfinite(reference).all():raise ValueError('zero/nonfinite gradient')
    return {'cosine':np.sum(actual*reference,axis=1)/(an*rn),'actual_to_reference_norm_ratio':an/rn,
            'relative_l2_error_to_actual':np.linalg.norm(actual-reference,axis=1)/an}
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    exp=a.base/'z-scale-dev';score=exp/'scores.json';sa=json.loads((exp/'scores-audit.json').read_text(encoding='utf8'))
    mech=a.base/'z-scale-mechanism.json';ma=json.loads((a.base/'z-scale-mechanism-audit.json').read_text(encoding='utf8'))
    report=json.loads(score.read_text(encoding='utf8'));rec=json.loads((exp/'export.json').read_text(encoding='utf8'))
    if not sa['passed'] or sha(score)!=sa['report_sha256'] or not ma['passed'] or sha(mech)!=ma['report_sha256'] or sha(exp/'gradients.npz')!=rec['gradients_sha256'] or set(report['cohorts'])!={'fresh_one_block'}:raise ValueError('audited input mismatch')
    with np.load(exp/'gradients.npz',allow_pickle=False) as z:g=z['gradients'].astype(np.float64);roots=z['roots'].copy();coh=z['cohort'].copy()
    rows=[]
    for prior in report['cohorts']['fresh_one_block']['roots']:
        root=prior['root'];ix=np.flatnonzero((roots==root)&(coh=='fresh_one_block'))
        if len(ix)!=16:raise ValueError('root roster mismatch')
        one=g[ix,0,512:532].reshape(16,4,5);eight=g[ix,1,512:532].reshape(16,4,5)
        ref=one.copy();ref[:,:,:4]*=8
        arms={'full_R':metrics(eight,ref),'target_column':metrics(eight[:,:,4],one[:,:,4]),'latent_columns':metrics(eight[:,:,:4],one[:,:,:4]*8)}
        rows.append({'root':int(root),'n_chunks':16,'comparisons':{label:{key:float(value.mean()) for key,value in vals.items()} for label,vals in arms.items()}})
    if len(rows)!=12:raise ValueError('root count mismatch')
    means={label:{key:float(np.mean([r['comparisons'][label][key] for r in rows])) for key in ('cosine','actual_to_reference_norm_ratio','relative_l2_error_to_actual')} for label in ('full_R','target_column','latent_columns')}
    out={'scope':'post-result algebraic frozen-upstream reference; not behavioral or causal evidence',
         'gradient_sha256':sha(exp/'gradients.npz'),'scores_sha256':sha(score),'mechanism_sha256':sha(mech),
         'roots':rows,'equal_root_mean':means,'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(means))
if __name__=='__main__':main()
