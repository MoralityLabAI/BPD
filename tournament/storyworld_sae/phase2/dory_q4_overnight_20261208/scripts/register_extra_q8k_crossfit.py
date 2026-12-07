"""Fix exploratory extra-panel root folds and sham plan before capture completes."""
import collections,hashlib,json,random
from pathlib import Path
root=Path(__file__).resolve().parent
src=root.parent/'outputs/q4-datagoblin-extra'
out=root.parent/'outputs/q4-extra-gym-crossfit'
head=root.parent/'outputs/q4-cpu-native-head/q8k-result.json'
grad=root.parent/'outputs/q4-cpu-q8k-gradient/result.json'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
source=json.loads((src/'registration.json').read_text()); vocab=json.loads((src/'vocab-preflight.json').read_text())
if sha(src/'cases.jsonl')!=source['cases_sha256'] or vocab['status']!='passed': raise ValueError('source identity changed')
g=json.loads(grad.read_text()); h=json.loads(head.read_text())
if h['status']!='passed' or g['forward_gate']!='passed' or g['surrogate_finite_gate']!='passed': raise ValueError('CPU Q8_K gate failed')
cases=[json.loads(s) for s in (src/'cases.jsonl').read_text().splitlines()]
groups=collections.defaultdict(list)
for c in cases: groups[c['family']].append(c['root'])
if len(cases)!=15 or any(len(v)!=len(set(v)) for v in groups.values()): raise ValueError('unexpected roots')
rng=random.Random(30751); folds=[[] for _ in range(3)]
for family,roots in sorted(groups.items()):
    roots=sorted(roots); rng.shuffle(roots); offsets=sorted(range(3),key=lambda i:(len(folds[i]),i))
    for j,r in enumerate(roots): folds[offsets[j%3]].append([family,r])
if set(map(tuple,sum(folds,[])))!={(c['family'],c['root']) for c in cases}: raise ValueError('fold coverage')
out.mkdir(parents=True,exist_ok=False)
(out/'folds.json').write_text(json.dumps({'seed':30751,'folds':folds},indent=2)+'\n')
spec={'schema':'q4-cpu-extra-gym-crossfit-v1','folds':3,'roots':15,'steps_per_arm':1024,
 'runner_sha256':sha(root/'train_extra_q8k_crossfit.py'),'folds_sha256':sha(out/'folds.json'),
 'cases_sha256':sha(src/'cases.jsonl'),'model_sha256':h['model_sha256'],
 'head_gate_sha256':sha(head),'gradient_gate_sha256':sha(grad),
 'sites':['l_out-25','l_out-45','l_out-55','l_out-65','l_out-85','l_out-95'],
 'token_ids':vocab['token_ids'],
 'plan':'Three root-disjoint folds, train-only site mean and RMS, same initialization and schedule for true labels and deterministic within-family root-rotated label sham. Full-vocabulary CE, fixed 16-token conditional readout, 1024 steps each. Majority baseline uses training roots only.',
 'scope':'Adaptive exploratory development on 15 previously exposed source-train roots. Q8_K straight-through surrogate; finite check covers one prompt and three directions. BSAR-09 is single-label so its sham is degenerate; COG useful actions may tie. No sealed final, causal or BF16 transfer claim.'}
(out/'registration.json').write_text(json.dumps(spec,indent=2)+'\n')
print(json.dumps({'fold_root_counts':[len(f) for f in folds],'families':{k:len(v) for k,v in groups.items()}}))
