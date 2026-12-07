"""Verify the predeclared root-rotation sham preserves each family's label counts."""
import collections,json
from pathlib import Path
root=Path(__file__).resolve().parent.parent/'outputs'
src=root/'q4-datagoblin-extra'; out=root/'q4-extra-gym-crossfit'
cases=[json.loads(s) for s in (src/'cases.jsonl').read_text().splitlines()]
folds=json.loads((out/'folds.json').read_text())['folds']
labels={(c['family'],c['root']):c['target_code'] for c in cases}; roots=set(labels)
audit=[]
for i,fold in enumerate(folds):
    train=sorted(roots-{tuple(x) for x in fold}); stats={}
    for family in sorted({k[0] for k in train}):
        keys=[k for k in train if k[0]==family]; truth=[labels[k] for k in keys]; sham=truth[1:]+truth[:1]
        if collections.Counter(truth)!=collections.Counter(sham): raise ValueError('sham label multiset changed')
        stats[family]={'train_roots':len(keys),'changed_roots':sum(a!=b for a,b in zip(truth,sham)),
                       'degenerate':truth==sham,'label_counts':dict(collections.Counter(truth))}
    audit.append({'fold':i,'families':stats})
(out/'sham-plan-audit.json').write_text(json.dumps({'folds':audit,'scope':'Training-root label rotation only; does not use held-out labels to choose the sham.'},indent=2)+'\n')
print(json.dumps(audit))
