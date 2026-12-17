"""Summarize validated fixed z-scale gradient counterfactuals by root."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--export',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rec=json.loads((a.export/'export.json').read_text(encoding='utf8'));audit=json.loads((a.export/'audit.json').read_text(encoding='utf8'))
    if rec['smoke'] or not rec['baseline_replay_passed'] or audit['n_roots']!=24 or sha(a.export/'export.json')!=audit['export_sha256'] or sha(a.export/'gradients.npz')!=rec['gradients_sha256'] or sha(a.export/'gradients.npz')!=audit['gradients_sha256']:raise ValueError('audit or lineage mismatch')
    with np.load(a.export/'gradients.npz',allow_pickle=False) as z:g=z['gradients'].astype(np.float64);roots=z['roots'].copy();cohorts=z['cohort'].copy();mult=z['multipliers'].copy()
    if g.shape!=(384,2,532) or mult.tolist()!=[1,8] or set(cohorts)!={'original_dev','fresh_one_block'}:raise ValueError('gradient roster mismatch')
    result={};skipped={}
    for cohort in sorted(set(cohorts.tolist())):
        checks=[x for x in audit['results'] if x['cohort']==cohort]
        if len(checks)!=12 or len({x['seed'] for x in checks})!=12:raise ValueError('audit cohort mismatch')
        maximum=max(x['absolute_error_h_0.003'] for x in checks)
        if maximum>.001 or not all(x['teacher_sha256_matches'] for x in checks):
            skipped[cohort]={'reason':'prespecified cohort derivative audit failed','max_absolute_error_h_0.003':maximum}
            continue
        rows=[]
        for root in np.unique(roots[cohorts==cohort]):
            ix=(roots==root)&(cohorts==cohort)
            if int(ix.sum())!=16:raise ValueError('chunk roster mismatch')
            arms={}
            for j,scale in enumerate((1,8)):
                x=g[ix,j,:];s=x*x;total=s.sum(axis=1);r=s[:,512:532].reshape(-1,4,5);renergy=r.sum(axis=(1,2));target=r[:,:,4].sum(axis=1)
                if np.any(total<=1e-20) or np.any(renergy<=1e-20):raise ValueError('zero gradient energy')
                arms[str(scale)]={'mean_gradient_norm':float(np.sqrt(total).mean()),'R_fraction_of_total':float((renergy/total).mean()),
                                  'target_fraction_of_R':float((target/renergy).mean()),'target_fraction_of_total':float((target/total).mean())}
            rows.append({'root':int(root),'n_chunks':16,'arms':arms})
        if len(rows)!=12:raise ValueError('cohort root count mismatch')
        metrics=tuple(rows[0]['arms']['1']);means={str(scale):{k:float(np.mean([r['arms'][str(scale)][k] for r in rows])) for k in metrics} for scale in (1,8)}
        result[cohort]={'roots':rows,'equal_root_mean':means,'paired_mean_change_8_minus_1':{k:means['8'][k]-means['1'][k] for k in metrics}}
    out={'scope':'post-result fixed computational gradient sensitivity; not causal repair or a gate',
         'export_sha256':sha(a.export/'export.json'),'audit_sha256':sha(a.export/'audit.json'),'gradients_sha256':sha(a.export/'gradients.npz'),
         'cohorts':result,'skipped_cohorts':skipped,'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps({k:v['equal_root_mean'] for k,v in result.items()}))
if __name__=='__main__':main()
