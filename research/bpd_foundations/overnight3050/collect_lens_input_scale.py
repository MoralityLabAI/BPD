"""Reconstruct fixed teachers and capture pre-intervention lens input scales."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from research.bpd_foundations.rlt01.lens import Lens
from research.bpd_foundations.rlt_gpu01.gym import teacher as original_teacher,digest
from research.bpd_foundations.overnight3050.export_depth_transfer import configure
from research.bpd_foundations.overnight3050.export_depth_paired import teacher as fresh_teacher
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();configure()
    orig=json.loads((a.original/'export.json').read_text(encoding='utf8'));fresh=a.base/'paired-one-block-dev';fr=json.loads((fresh/'export.json').read_text(encoding='utf8'));fa=json.loads((fresh/'audit.json').read_text(encoding='utf8'))
    col=a.base/'r-input-columns.json';ca=json.loads((a.base/'r-input-columns-audit.json').read_text(encoding='utf8'))
    if sha(a.original/'base.pt')!=orig['base_sha256'] or sha(a.original/'gradients.npz')!=orig['gradients_sha256'] or not fa['passed'] or sha(fresh/'gradients.npz')!=fr['gradients_sha256'] or not ca['passed'] or sha(col)!=ca['report_sha256']:raise ValueError('source mismatch')
    colreport=json.loads(col.read_text(encoding='utf8'));state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu');lens=Lens().float().eval();lens.load_state_dict(state)
    source_roots={'original_dev':[r for r in orig['roots'] if r['group']=='dev'],'fresh_one_block':fr['roots']}
    if any(len(v)!=12 for v in source_roots.values()):raise ValueError('unexpected root roster')
    all_l=[];all_z=[];all_sign=[];all_roots=[];all_cohorts=[];results=[];start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    for cohort,items in source_roots.items():
        prior={r['root']:r for r in colreport['cohorts'][cohort]['roots']}
        for item in items:
            seed=item['seed']
            if cohort=='original_dev':model,tokens,_,(h,l,s),_,_,_=original_teacher(seed,128)
            else:model,tokens,(h,l,s),_,_,_=fresh_teacher(seed)
            if digest(model)!=item['teacher_sha256'] or len(s)!=128:raise ValueError('teacher reconstruction mismatch')
            target=1-s;sign=(2*target-1).float()
            with torch.no_grad():z=lens(l,target)[0]
            if z.shape!=(128,4) or not torch.isfinite(z).all() or not bool((sign.abs()==1).all()):raise ValueError('invalid inputs')
            znp=z.numpy();lnp=l.numpy();signnp=sign.numpy();meanabs=np.abs(znp).mean(axis=0);rms=np.sqrt((znp.astype(np.float64)**2).mean(axis=0))
            source=prior[seed];results.append({'cohort':cohort,'root':seed,'n_prefixes':128,'teacher_sha256':item['teacher_sha256'],
                'z_rms_per_coordinate':rms.tolist(),'z_mean_abs_per_coordinate':meanabs.astype(np.float64).tolist(),
                'z_overall_rms':float(np.sqrt(np.mean(znp.astype(np.float64)**2))),'z_max_abs':float(np.abs(znp).max()),
                'target_bit_abs_min':float(np.abs(signnp).min()),'target_bit_abs_max':float(np.abs(signnp).max()),
                'target_column_gradient_global':source['target_global'],'target_column_gradient_within_R':source['columns'][4]['within_R']})
            all_l.append(lnp);all_z.append(znp);all_sign.append(signnp);all_roots.append(seed);all_cohorts.append(cohort)
            print(json.dumps({'cohort':cohort,'root_completed':seed,'count':len(results),'of':24}),flush=True)
            del model
    if not all(torch.equal(lens.state_dict()[k],v) for k,v in state.items()):raise ValueError('lens base changed')
    np.savez(a.out/'states.npz',L=np.stack(all_l),z=np.stack(all_z),target_sign=np.stack(all_sign),roots=np.asarray(all_roots),cohort=np.asarray(all_cohorts))
    summaries={}
    for cohort in source_roots:
        rr=[r for r in results if r['cohort']==cohort]
        summaries[cohort]={'n_roots':len(rr),'mean_root_z_rms':float(np.mean([r['z_overall_rms'] for r in rr])),
            'mean_root_z_rms_per_coordinate':np.mean([r['z_rms_per_coordinate'] for r in rr],axis=0).tolist(),
            'max_abs_z_across_roots':max(r['z_max_abs'] for r in rr),
            'mean_target_gradient_within_R':float(np.mean([r['target_column_gradient_within_R'] for r in rr]))}
    out={'scope':'pre-intervention lens input scale, not causal attribution or behavioral evidence','roots':results,'cohorts':summaries,
         'base_sha256':orig['base_sha256'],'old_export_sha256':sha(a.original/'export.json'),'fresh_export_sha256':sha(fresh/'export.json'),
         'column_report_sha256':sha(col),'states_sha256':sha(a.out/'states.npz'),'source_sha256':sha(Path(__file__)),
         'wall_seconds':time.monotonic()-start}
    (a.out/'report.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
