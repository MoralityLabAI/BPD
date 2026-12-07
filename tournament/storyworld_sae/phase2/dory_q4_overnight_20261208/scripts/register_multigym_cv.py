"""Freeze exploratory stratified root folds after the in-sample pilots."""
import collections,hashlib,json,random
from pathlib import Path
root=Path(__file__).resolve().parent
src=root.parent/'outputs/q4-more-lens-pilot'
out=root.parent/'outputs/q4-more-gym-crossfit'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
spec=json.loads((src/'registration.json').read_text())
data=src/'fit-captures.jsonl'
if sha(data)!=spec['cases_sha256']: raise ValueError('fit data changed')
groups=collections.defaultdict(set)
for line in data.read_text().splitlines():
    r=json.loads(line); groups[r['family']].add(r['root'])
assert sum(map(len,groups.values()))==45
rng=random.Random(847231); folds=[[] for _ in range(5)]
for family,roots in sorted(groups.items()):
    roots=sorted(roots); rng.shuffle(roots); offset=rng.randrange(5)
    for i,r in enumerate(roots): folds[(i+offset)%5].append([family,r])
if any(not f for f in folds): raise ValueError('empty fold')
out.mkdir(parents=True,exist_ok=False)
plan={'folds':folds,'seed':847231,'family_root_counts':{k:len(v) for k,v in groups.items()}}
(out/'folds.json').write_text(json.dumps(plan,indent=2)+'\n')
registration={'schema':'q4-adaptive-multigym-root-crossfit-v1','folds':5,'roots':45,'steps_per_arm':1024,
 'fit_data_sha256':sha(data),'folds_sha256':sha(out/'folds.json'),'runner_sha256':sha(root/'train_multigym_crossfit.py'),
 'source_registration_sha256':sha(src/'registration.json'),'head_gate_sha256':sha(root.parent/'outputs/q4-head-gradient/result.json'),
 'model_sha256':'7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab',
 'plan':'Each held-out root is evaluated exactly once; train-only per-site normalization; frozen native-replayed Q4 head; raw, matched forward and paired-consistency lenses, same seed and training schedule within fold. Aggregate by family and root.',
 'scope':'Post-selection exploratory cross-validation on previously exposed roots, not a sealed final test. Hypergame and Tinker selected actions can have ties. Repeated sites are not independent.'}
(out/'registration.json').write_text(json.dumps(registration,indent=2)+'\n')
print(json.dumps({'fold_root_counts':[len(x) for x in folds],'roots':45}))
