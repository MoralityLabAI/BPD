"""Register an adaptive extended retry of the previously capped Q4 inverse case."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
source=root.parent/'outputs/q4-lens-engineering'
pre=root.parent/'outputs/q4-long-boolean-cpu-preflight-v2'
out=root.parent/'outputs/q4-long-boolean-cpu'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads((pre/'result.json').read_text()); s=json.loads((source/'registration.json').read_text())
cases=json.loads((source/'cases.json').read_text()); case=cases[3]
if p['status']!='passed' or p['cases_sha256']!=sha(source/'cases.json') or p['model_sha256']!=s['checkpoint_sha256'] or (case['family'],case['variant'])!=('boolean_affine','inverse'):
    raise ValueError('preflight or source case mismatch')
if sha(root/'q4_long_boolean_cpu')!=p['new_binary_sha256'] or sha(root/'q4_long_boolean_cpu.cpp')!=p['new_source_sha256']: raise ValueError('journalled runtime changed')
out.mkdir(parents=True,exist_ok=False)
(out/'case.json').write_text(json.dumps(case,indent=2)+'\n')
spec={'schema':'q4-long-boolean-cpu-v1','case_sha256':sha(out/'case.json'),'source_cases_sha256':p['cases_sha256'],
 'source_gpu_result_sha256':sha(source/'result-03.json'),'preflight_sha256':sha(pre/'result.json'),
 'model_sha256':p['model_sha256'],'binary_sha256':p['new_binary_sha256'],'source_sha256':p['new_source_sha256'],
 'template_sha256':s['template_sha256'],'loops':2,'context':4096,'generation_cap':3800,'cpu_threads':2,
 'runner_sha256':sha(root/'run_long_boolean_cpu.py'),
 'scope':'Adaptive longer retry of an exposed Boolean-affine inverse engineering case previously capped at 2048 on CUDA. CPU-native Q4 backend and 4096 context differ; no BF16 or same-backend equivalence claim. Capped output is unresolved.'}
(out/'registration.json').write_text(json.dumps(spec,indent=2)+'\n')
print(json.dumps({'case':case['variant'],'context':4096,'generation_cap':3800}))
