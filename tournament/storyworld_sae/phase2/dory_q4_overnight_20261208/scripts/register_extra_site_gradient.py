"""Fix a small Q8_K finite-check panel on actual extra-gym hidden sites."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
src=root.parent/'outputs/q4-datagoblin-extra'; out=root.parent/'outputs/q4-extra-site-gradient'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
reg=json.loads((src/'registration.json').read_text()); cases=[json.loads(s) for s in (src/'cases.jsonl').read_text().splitlines()]
if sha(src/'cases.jsonl')!=reg['cases_sha256']: raise ValueError('cases changed')
chosen=[('extra-00','l_out-25'),('extra-05','l_out-55'),('extra-11','l_out-95')]
by={c['id']:c for c in cases}; families=[by[x]['family'] for x,_ in chosen]
if len(set(families))!=3: raise ValueError('fixed selection no longer covers all families')
out.mkdir(parents=True,exist_ok=False)
plan={'selections':[{'id':i,'site':s,'family':by[i]['family'],'root':by[i]['root'],'target_code':by[i]['target_code']} for i,s in chosen],
      'seed':703821,'relative_radii':[.03,.1],
      'criterion':'At least two of three fixed site/direction pairs have a sign-correct central loss secant at either radius with signal >= 0.0001 and relative error <= 0.35; full-vocabulary replay max <= 0.0001 and RMS <= 0.00001.',
      'scope':'Prospective small engineering check on three fixed source-train activations, one per extra family. Not native model backpropagation, causal evidence or BF16 transfer.'}
(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps({'sites':chosen,'families':families,'plan_sha256':sha(out/'plan.json')}))
