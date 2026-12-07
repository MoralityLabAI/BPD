"""Prepare the same exposed engineering prompts for a CPU-native Q4 retry."""
import hashlib,json,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
src=root.parent/'outputs/q4-four-loop-engineering'
out=root.parent/'outputs/q4-four-loop-cpu-engineering'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((src/'registration.json').read_text())
if sha(src/'cases.json')!=old['cases_sha256']: raise ValueError('source cases changed')
code=(root/'q4_four_loop_engineering.py').read_text()
def repl(a,b):
    global code
    if code.count(a)!=1: raise ValueError('source changed: '+a)
    code=code.replace(a,b)
repl("DEST = ROOT.parent / 'outputs' / 'q4-four-loop-engineering'","DEST = ROOT.parent / 'outputs' / 'q4-four-loop-cpu-engineering'")
repl("native.SAMPLED = work / 'campaign_dec06' / 'four_seats_native'","native.SAMPLED = work / 'campaign_dec06' / 'four_seats_native_cpu'")
repl("with native.NativeRPC(4, 'runtime-'+uuid4().hex[:10]+'.log', gpu_layers=113, context_limit=3072) as worker:",
     "with native.NativeRPC(4, 'runtime-'+uuid4().hex[:10]+'.log', gpu_layers=0, context_limit=3072, environment_overrides={'CUDA_VISIBLE_DEVICES':'-1'}) as worker:")
runner=root/'q4_four_loop_cpu_engineering.py'; runner.write_text(code,encoding='utf8',newline='\n')
out.mkdir(parents=True,exist_ok=False); shutil.copyfile(src/'cases.json',out/'cases.json')
if sha(out/'cases.json')!=old['cases_sha256']: raise ValueError('case copy changed')
old.update({'schema':'dory-q4-four-loop-cpu-engineering-v1','runner_sha256':sha(runner),'gpu_layers_requested':0,
 'source_four_loop_registration_sha256':sha(src/'registration.json'),
 'scope':'Same exposed engineering prompts on CPU-native Q4 runtime, four loops; adaptive comparison only. CPU versus CUDA inference backend is an additional confound, and no independent confirmation is claimed.',
 'decode':'greedy full-vocabulary, CPU-native Q4, same prompts and cap as prior GPU reasoning retry'})
(out/'registration.json').write_text(json.dumps(old,indent=2)+'\n')
print(json.dumps({'cases':old['cases'],'loops':old['loops'],'gpu_layers':0,'cases_sha256':old['cases_sha256']}))
