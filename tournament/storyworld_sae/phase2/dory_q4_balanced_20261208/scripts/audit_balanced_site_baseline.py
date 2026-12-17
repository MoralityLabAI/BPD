"""Reconcile post-hoc intermediate-site raw-head and residual-lens scores."""
from collections import defaultdict
import hashlib,json
from pathlib import Path
OUT=Path('D:/Codex/q4-balanced-boolean-agn02-20261208')
load=lambda p:json.loads((OUT/p).read_text())
rows=lambda p:[json.loads(s) for s in (OUT/p).read_text().splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(x):return sum(x)/len(x)
base=load('site-baseline-result.json');res=load('df-result.json');rr=rows('site-baseline-scores.jsonl')
assert base['status']=='complete' and base['native_selected_logit_max_error']<=.0001 and sha(OUT/'site-baseline-scores.jsonl')==base['scores_sha256']
key=lambda x:(x['family'],x['root'],x['id'],x['site'])
b={key(x):x for x in rr};assert len(b)==192
groups=defaultdict(list)
for x in rr:groups[(x['family'],x['root'])].append(x['correct'])
assert len(groups)==8 and all(len(v)==24 for v in groups.values())
assert abs(mean([mean(v) for v in groups.values()])-base['equal_root_accuracy'])<1e-10
comparisons={}
for arm in ('forward','sham'):
    data=load(f'df-{arm}-scores.json')['rows'];other={key(x):x for x in data}
    assert set(b)==set(other) and len(other)==192
    pairs=defaultdict(list)
    for k,x in other.items():
        assert x['target']==b[k]['target']
        pairs[k[:2]].append(x['conditional_top1']-b[k]['correct'])
    diffs={k:mean(v) for k,v in pairs.items()}
    comparisons[arm]={'equal_root_mean_difference':mean(list(diffs.values())),
      'roots_positive':sum(x>0 for x in diffs.values()),'roots_negative':sum(x<0 for x in diffs.values()),
      'roots_tied':sum(x==0 for x in diffs.values()),
      'by_family':{f:mean([v for (family,_),v in diffs.items() if family==f]) for f in sorted({k[0] for k in diffs})}}
out={'status':'passed','site_baseline_sha256':sha(OUT/'site-baseline-result.json'),'comparisons':comparisons,
     'scope':'Post-hoc descriptive root-matched differences over eight development roots; sites and prompt variants are repeated observations.'}
path=OUT/'site-baseline-audit.json'
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
