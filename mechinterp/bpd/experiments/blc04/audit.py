"""Post-exposure structural shortcut and overlap audit; no new fits."""
import itertools,json
from fractions import Fraction
from pathlib import Path
import numpy as np
from experiment import N,L,ROOTS,SEED,TRAIN,IID,EDIT,ARMS,pairs,solve,encode
out=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (out/'roots.jsonl').read_text().splitlines()]
assert len(rows)==ROOTS
assert [r['seed'] for r in rows]==list(range(SEED,SEED+ROOTS))
# Uniform second-layer table, ignoring path, modal output is Bayes optimal.
mode_sum=sum(max(np.bincount(g,minlength=N)) for g in itertools.product(range(N),repeat=N))
mode_expect=Fraction(int(mode_sum),N**(N+1))
checks=[]
for r in rows:
    rng=np.random.default_rng(r['seed']); x,y=pairs(rng,TRAIN); ex,ey=pairs(rng,EDIT)
    train={a.tobytes() for a in x.reshape(-1,x.shape[-1])}
    correct=0; overlaps=0; edit_overlaps=sum(a.tobytes() in train for a in ex.reshape(-1,ex.shape[-1]))
    for _ in range(IID):
        g=rng.integers(N,size=(L,N)); s=int(rng.integers(N)); a=encode(g,s)
        correct+=int(np.bincount(g[-1],minlength=N).argmax()==solve(g,s))
        overlaps+=a.tobytes() in train
    early=r['early_iid']; assert Fraction(r['paired_effect'])==Fraction(early['decision_delta']-max(early['kd'],early['weighted_endpoint']),IID*2)
    assert Fraction(r['sham_effects'][0])==Fraction(early['sham1']-early['sham2'],IID*2)
    checks.append(dict(seed=r['seed'],mode_correct=correct,iid_train_overlap=overlaps,edit_train_overlap=edit_overlaps))
a=np.array([float(Fraction(r['paired_effect'])) for r in rows]); rng=np.random.default_rng(1941)
boot=np.quantile(a[rng.integers(ROOTS,size=(10000,ROOTS))].mean(1),[.025,.975]).tolist()
receipt=dict(exact_mode_expected=str(mode_expect),iid_mode_accuracy=sum(x['mode_correct'] for x in checks)/(ROOTS*IID),iid_train_overlap=sum(x['iid_train_overlap'] for x in checks),edit_train_overlap=sum(x['edit_train_overlap'] for x in checks),iid_n=ROOTS*IID,edit_endpoints=ROOTS*EDIT*4,primary_descriptive_bootstrap95=boot,root_audit=checks)
(out/'audit.json').write_text(json.dumps(receipt,indent=2)+'\n'); print(json.dumps({k:v for k,v in receipt.items() if k!='root_audit'},indent=2))
