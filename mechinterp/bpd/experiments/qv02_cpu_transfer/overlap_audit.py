"""Posthoc overlap audit, same eight development roots; no confirmation."""
import json
from pathlib import Path
import torch
import experiment as e

original=e.evaluate
prior=json.loads(Path('results.json').read_text())['roots']
rows=[]
for old in prior:
    seed=old['seed'];perm=torch.tensor(old['world']);g=e.gen(seed+30);train=set();tables=set()
    for _ in range(100):
        x,t,_=e.examples(g,perm,3,48,4)
        train.update((int(z),tuple(a.tolist())) for z,a in zip(x,t));tables.update(tuple(a.tolist()) for a in t)
    unseen=[];seen_count=0;table_count=0
    x,t,y=e.examples(e.gen(seed+500),perm,3,512,16)
    mask=torch.tensor([(int(z),tuple(a.tolist())) not in train for z,a in zip(x,t)])
    table_count=sum(tuple(a.tolist()) in tables for a in t)
    calls=[]
    def audited(p,ref,data,b):
        full=original(p,ref,data,b);sub=original(p,ref,tuple(d[mask] for d in data),b);calls.append(sub);return full
    e.evaluate=audited
    new=e.root(seed,100)
    assert new==old,(seed,'replay differences')
    rows.append({'seed':seed,'seen_input_count':512-int(mask.sum()),'seen_table_count':table_count,'unseen_input_count':int(mask.sum()),'arms':dict(zip(new['arms'],calls))})
    e.evaluate=original
    print(seed, 'unseen',int(mask.sum()),'exact receipt replay',flush=True)
Path('overlap_audit.json').write_text(json.dumps(rows,indent=2)+'\n')
