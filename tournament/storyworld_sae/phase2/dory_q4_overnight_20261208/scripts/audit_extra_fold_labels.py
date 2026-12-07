"""Record per-family train/test label overlap without changing fixed folds."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent.parent/'outputs'
src=root/'q4-datagoblin-extra'; out=root/'q4-extra-gym-crossfit'
cases=[json.loads(s) for s in (src/'cases.jsonl').read_text().splitlines()]
folds=json.loads((out/'folds.json').read_text())['folds']
roots={(c['family'],c['root']) for c in cases}
labels={(c['family'],c['root']):c['target_code'] for c in cases}
audits=[]
for i,fold in enumerate(folds):
    test={tuple(x) for x in fold}; train=roots-test; families={}
    for f in sorted({k[0] for k in roots}):
        train_labels={labels[k] for k in train if k[0]==f}; test_labels={labels[k] for k in test if k[0]==f}
        families[f]={'train_labels':sorted(train_labels),'test_labels':sorted(test_labels),
                     'test_labels_absent_from_training':sorted(test_labels-train_labels)}
    audits.append({'fold':i,'families':families})
result={'folds':audits,'scope':'Descriptive class-coverage audit of fixed exploratory folds; no fold assignment changed.'}
(out/'label-coverage-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(audits))
