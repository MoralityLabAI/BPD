"""Audit root custody and site coverage for the registered exploratory folds."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent.parent/'outputs'
out=root/'q4-more-gym-crossfit'
plan=json.loads((out/'folds.json').read_text())['folds']
rows=[json.loads(s) for s in (root/'q4-more-lens-pilot/fit-captures.jsonl').read_text().splitlines()]
sites=set(json.loads((root/'q4-more-lens-pilot/registration.json').read_text())['sites'])
ident=lambda r:(r['family'],r['root'])
roots={ident(r) for r in rows}; seen=set(); audit=[]
for i,fold in enumerate(plan):
    test={tuple(x) for x in fold}; train=roots-test
    assert not (seen&test) and not (train&test) and test<=roots and train
    seen|=test
    for s in sites: assert any(ident(r) in train and r['site']==s for r in rows)
    for r in test: assert {x['site'] for x in rows if ident(x)==r}==sites
    audit.append({'fold':i,'train_roots':len(train),'test_roots':len(test),
                  'train_rows':sum(ident(r) in train for r in rows),'test_rows':sum(ident(r) in test for r in rows)})
assert seen==roots
(out/'fold-audit.json').write_text(json.dumps({'all_roots_tested_once':True,'no_root_leakage':True,'all_sites_covered':True,'folds':audit},indent=2)+'\n')
print(json.dumps(audit))
