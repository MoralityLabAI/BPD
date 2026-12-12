import argparse,json,sys,hashlib,subprocess
from pathlib import Path
from mechinterp.bpd.experiments.probabilistic_recurrence.parity_supervisor import run
parser=argparse.ArgumentParser(); parser.add_argument('--freeze',type=Path,default=Path(__file__).with_name('PARITY_FREEZE.json')); parser.add_argument('--checkpoint',required=True); parser.add_argument('--out-dir',type=Path,required=True); a=parser.parse_args()
root=Path('mechinterp/bpd/experiments/probabilistic_recurrence'); freeze=json.loads(a.freeze.read_text()); out=a.out_dir; out.mkdir(parents=True,exist_ok=False)
p=a.checkpoint
records=[]
for seed in freeze['runtime']['validation_seeds']:
 cmd=[sys.executable,'-m','mechinterp.bpd.experiments.probabilistic_recurrence.native_calibration','--checkpoint',p,'--threads','4','--seed',str(seed),'--input','random']
 if freeze['runtime']['backend_derivatives']=='native_cpu_flash': cmd.append('--native-flash')
 r=run(cmd,timeout=120); (out/f'root_{seed}.json').write_text(json.dumps(r,indent=2)+'\n'); records.append(r)
 print(seed,r['status'],r.get('wall_seconds'),flush=True)
 if r['status']!='completed': break
reasons=[]; g=freeze['engineering_gate']
for i,r in enumerate(records):
 if r['status']!='completed': reasons.append(f'root {i}: {r["status"]}'); continue
 try: d=json.loads(r['stdout'])
 except Exception as e: reasons.append(f'root {i}: invalid output {e}'); continue
 checks={'backend':d.get('jvp_backend','math')==freeze['runtime']['backend_derivatives'],'math_primal_exact':d['math_primal_exact'],'zero_edit_exact':d['zero_edit_exact'],'zero_tangent':d['zero_tangent_norm']==0,'linearity':d['linearity_abs_l2']/max(d['jvp_norm'],1e-30)<=g['linearity_relative_l2_max'],'state':d['default_math_state_max_abs']<=g['default_math_state_max_abs'],'logit':d['default_math_logit_max_abs']<=g['default_math_logit_max_abs'],'adjoint':d['adjoint_norm_scaled']<=g['adjoint_norm_scaled_max'],'jvp_nondegenerate':d['jvp_norm']>=g['require_nondegenerate_jvp_norm_min'],'fd':all(next(x for x in d['fd_sweep'] if x['epsilon']==e)['relative_l2_error']<=g['fd_relative_l2_max'] for e in g['fd_required_neighbor_eps']),'decision':d['decision_mismatches']==0,'no_near_ties':d['near_tie_count_2x_logit_error']==0,'checkpoint':d['checkpoint_sha256']==freeze['checkpoint_sha256'],'runtime':d['torch_version']==freeze['runtime']['torch'] and d['threads']==freeze['runtime']['threads'] and d['dtype']==freeze['runtime']['dtype'] and d['model_eval'],'memory':r['working_set_flags']&4!=0 and r['job_commit_limit_bytes']==6442450944 and r['hard_working_set_limit_bytes']==6442450944}
 for k,v in checks.items():
  if not v: reasons.append(f'root {d["seed"]}: {k}')
if len(records)!=len(freeze['runtime']['validation_seeds']): reasons.append('incomplete assigned validation')
summary={'status':'PASS' if not reasons else 'FAIL','failure_reasons':reasons,'assigned_seeds':freeze['runtime']['validation_seeds'],'completed_count':len(records),'freeze_sha256':hashlib.sha256(a.freeze.read_bytes()).hexdigest(),'freeze_git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'description':'Fresh unscored engineering only; task-level numerical floor remains conditional on per-assigned-root backend certificates.'}
(out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary),flush=True)

if reasons: sys.exit(1)
