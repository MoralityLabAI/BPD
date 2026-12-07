"""Create a separately recorded mixed-backend continuation of the fixed folds."""
import hashlib,json,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
base=root.parent/'outputs/q4-more-gym-crossfit'
out=root.parent/'outputs/q4-more-gym-crossfit-cpu'
gate=root.parent/'outputs/q4-cpu-head-preflight/result.json'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
pre=json.loads(gate.read_text()); reg=json.loads((base/'registration.json').read_text())
if pre['status']!='passed' or pre['model_sha256']!=reg['model_sha256']: raise ValueError('CPU preflight did not pass')
if (base/'summary.json').exists(): raise ValueError('GPU cross-fit has already completed')
completed=sorted(int(p.name.split('-')[1]) for p in base.glob('fold-*-result.json'))
if completed!=[0,1,2]: raise ValueError('GPU completed-fold prefix changed')
code=(root/'train_multigym_crossfit.py').read_text()
def replace(old,new):
    global code
    if code.count(old)!=1: raise ValueError('unexpected original code: '+old)
    code=code.replace(old,new)
replace("OUT=ROOT.parent/'outputs/q4-more-gym-crossfit'","OUT=ROOT.parent/'outputs/q4-more-gym-crossfit-cpu'")
replace("    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')\n    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False\n    device=torch.device('cuda:0'); sites=source['sites']; roster=source['global_semantic_token_roster']",
        "    torch.set_num_threads(2)\n    device=torch.device('cpu'); sites=source['sites']; roster=source['global_semantic_token_roster']\n    if sha(ROOT.parent/'outputs/q4-cpu-head-preflight/result.json')!=reg['cpu_head_preflight_sha256']: raise ValueError('CPU head preflight identity changed')\n    if json.loads((ROOT.parent/'outputs/q4-cpu-head-preflight/result.json').read_text())['status']!='passed': raise ValueError('CPU head preflight failed')\n    for name,digest in reg['preserved_gpu_files'].items():\n        if sha(OUT/name)!=digest: raise ValueError('copied GPU receipt changed: '+name)")
replace("            torch.manual_seed(731046+fold); torch.cuda.manual_seed_all(731046+fold)","            torch.manual_seed(731046+fold)")
replace("                if step%128==0 or step==steps:","                if step%32==0 or step==steps:")
runner=root/'train_multigym_crossfit_cpu.py'; runner.write_text(code,encoding='utf8',newline='\n')
out.mkdir(parents=True,exist_ok=False)
names=['folds.json']
for fold in completed:
    names.append(f'fold-{fold}-result.json')
    for arm in ('forward','swap_consistency'):
        names.extend((f'fold-{fold}-{arm}-scores.json',f'fold-{fold}-{arm}-checkpoint.pt'))
hashes={}
for name in names:
    a=base/name; b=out/name; digest=sha(a); shutil.copyfile(a,b)
    if sha(b)!=digest: raise ValueError('copy changed: '+name)
    hashes[name]=digest
reg.update({'runner_sha256':sha(runner),'cpu_head_preflight_sha256':sha(gate),'preserved_gpu_files':hashes,
 'source_gpu_registration_sha256':sha(base/'registration.json'),
 'device_custody':'Original folds 0–2 are preserved GPU results; folds 3–4 restart from their original fixed seeds and schedules on CPU, both matched arms on CPU. The partially trained original GPU fold 3 is retained separately and not used.',
 'scope':'Post-selection exploratory cross-validation on previously exposed roots. Folds 0–2 use CUDA and folds 3–4 use CPU, so backend and fold are confounded. Tinker and Hypergame selected actions can have ties. Six sites are not independent.'})
(out/'registration.json').write_text(json.dumps(reg,indent=2)+'\n')
print(json.dumps({'preserved_folds':completed,'cpu_folds':[3,4],'verified_files':len(hashes),'source_gpu_results_unchanged':True}))
