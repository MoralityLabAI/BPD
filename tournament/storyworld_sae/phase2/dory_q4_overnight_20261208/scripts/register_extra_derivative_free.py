"""Register an adaptive finite-difference lens pilot after the STE gate failure."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
source=root.parent/'outputs/q4-datagoblin-extra'
old=root.parent/'outputs/q4-extra-gym-crossfit'
site=root.parent/'outputs/q4-extra-site-gradient'
out=root.parent/'outputs/q4-extra-derivative-free'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
forward=json.loads((site/'torch-full-head-parity.json').read_text()); gate=json.loads((site/'result.json').read_text()); capture=json.loads((source/'capture-result.json').read_text())
if forward['status']!='passed' or gate['surrogate_finite_gate']!='failed' or capture['status']!='complete': raise ValueError('unexpected prerequisite state')
if sha(source/'fit-captures.jsonl')!=capture['fit_captures_sha256'] or sha(site/'native.jsonl')!=forward['native_receipts_sha256']: raise ValueError('source receipt changed')
prior=json.loads((old/'registration.json').read_text()); folds=old/'folds.json'
if sha(folds)!=prior['folds_sha256']: raise ValueError('fixed folds changed')
out.mkdir(parents=True,exist_ok=False)
plan={'schema':'q4-extra-derivative-free-pilot-v1','roots':15,'folds_sha256':sha(folds),
 'model_sha256':json.loads((root.parent/'outputs/q4-cpu-native-head/q8k-result.json').read_text())['model_sha256'],
 'cases_sha256':sha(source/'cases.jsonl'),'capture_result_sha256':sha(source/'capture-result.json'),
 'fit_captures_sha256':sha(source/'fit-captures.jsonl'),'site_plan_sha256':sha(site/'plan.json'),
 'failed_ste_gate_sha256':sha(site/'result.json'),'site_forward_parity_sha256':sha(site/'torch-full-head-parity.json'),
 'token_ids':prior['token_ids'],'sites':prior['sites'],'steps_per_arm':512,'seed':615217,
 'epsilon':0.015,'learning_rate':0.003,'displacement_bound':0.2,
 'method':'No backpropagation. A small activation-only residual lens uses the same 16 fixed output-head directions for every case. Parameters are updated from symmetric finite differences of the full-vocabulary Q8_K head loss. True-label and within-family root-rotated sham arms share initialization, samples and perturbations. Per-family majority uses training roots only.',
 'feasibility':'On three already-exposed source-gym states selected for the failed gate, test eight fixed symmetric parameter directions; require at least two states to admit a repeatable loss reduction of 0.0001 or more. This is a basic forward-optimization check, not independent validation.',
 'scope':'Adaptive post-selection CPU-native Q4 development pilot after the STE site gate failed. Previously exposed roots, only 15 total, mixed family sizes, unseen test labels in several folds, sham degeneracy and tied COG actions. Not native model backpropagation, causal evidence, sealed evaluation or BF16 transfer.'}
(out/'registration.json').write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps({'roots':15,'steps_per_arm':512,'epsilon':plan['epsilon'],'failed_ste_gate_preserved':True}))
