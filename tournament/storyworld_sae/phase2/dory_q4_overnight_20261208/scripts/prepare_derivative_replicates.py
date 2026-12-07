"""Fix three optimization seeds before inspecting the completed pilot results."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
outputs=root.parent/'outputs'; base=outputs/'q4-extra-derivative-free'
if (base/'summary.json').exists(): raise ValueError('base results already completed; do not claim prospective seeds')
reg=json.loads((base/'registration.json').read_text()); gate=json.loads((base/'feasibility.json').read_text()); binding=json.loads((base/'feasibility-link.json').read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
if gate['status']!='passed' or sha(base/'feasibility.json')!=binding['feasibility_sha256'] or sha(base/'registration.json')!=binding['registration_sha256']:
    raise ValueError('base feasibility changed')
code=(root/'train_extra_derivative_free.py').read_text()
def replace(a,b,count=1):
    global code
    if code.count(a)!=count: raise ValueError('unexpected source text: '+a)
    code=code.replace(a,b)
replace("OUT=ROOT.parent/'outputs/q4-extra-derivative-free'",
        "BASE=ROOT.parent/'outputs/q4-extra-derivative-free'\nSEED=os.environ['Q4_REP_SEED']\nif SEED not in ('183901','183902','183903'): raise ValueError('unregistered replication seed')\nOUT=ROOT.parent/'outputs'/('q4-extra-derivative-rep-'+SEED)")
replace("    if mode=='run':\n        link=json.loads((OUT/'feasibility-link.json').read_text()); gate=json.loads((OUT/'feasibility.json').read_text())\n        if sha(OUT/'feasibility.json')!=link['feasibility_sha256'] or sha(OUT/'registration.json')!=link['registration_sha256'] or gate['status']!='passed':\n            raise ValueError('derivative-free feasibility gate did not pass')",
        "    if mode!='run': raise ValueError('replication only supports run')\n    link=json.loads((BASE/'feasibility-link.json').read_text()); gate=json.loads((BASE/'feasibility.json').read_text())\n    if sha(BASE/'feasibility.json')!=link['feasibility_sha256'] or sha(BASE/'registration.json')!=link['registration_sha256'] or gate['status']!='passed' or reg['base_feasibility_sha256']!=link['feasibility_sha256'] or reg['base_registration_sha256']!=link['registration_sha256'] or int(SEED)!=reg['seed']:\n        raise ValueError('base feasibility or registered replication seed changed')")
replace("sha(OUT/'feasibility.json')","sha(BASE/'feasibility.json')",count=2)
runner=root/'train_extra_derivative_replicates.py'; runner.write_text(code,encoding='utf8',newline='\n')
planroot=outputs/'q4-extra-derivative-replication'; planroot.mkdir(parents=True,exist_ok=False)
seeds=(183901,183902,183903)
for seed in seeds:
    out=outputs/f'q4-extra-derivative-rep-{seed}'; out.mkdir(parents=True,exist_ok=False)
    item={**reg,'seed':seed,'runner_sha256':sha(runner),'base_feasibility_sha256':sha(base/'feasibility.json'),
          'base_registration_sha256':sha(base/'registration.json'),
          'scope':reg['scope']+' Replication seed fixed before base pilot completion; repeated optimization seeds share the same roots and are not independent data.'}
    (out/'registration.json').write_text(json.dumps(item,indent=2)+'\n')
plan={'seeds':list(seeds),'base_registration_sha256':sha(base/'registration.json'),'base_feasibility_sha256':sha(base/'feasibility.json'),
      'runner_sha256':sha(runner),'scope':'Fixed optimization-seed robustness check, not new independent roots or a sealed final evaluation.'}
(planroot/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps({'seeds':seeds,'base_pilot_complete':False}))
