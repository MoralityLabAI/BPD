"""Independent NumPy score audit of a completed FDN-07 run (no model imports)."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def check(path):
    r = json.loads((path/'receipt.json').read_text())
    smoke = r['scope']=='engineering smoke only'
    assert r['budgets']==([8,2,2] if smoke else [128,32,32])
    assert [x['seed'] for x in r['roots']]==([1261299] if smoke else list(range(1261201,1261213)))
    words = [(i,) for i in range(4)]+list(itertools.product(range(4),repeat=2))
    rev = [i for i,w in enumerate(words) if all(o<2 for o in w)]
    reset = [i for i in range(len(words)) if i not in rev]
    arms = {'clean','scalar','mean6','maximin6','meanIX','shuffled6','sham0','sham1','sham2','sham3','full_donor','privileged6'}
    endpoints = 0
    for root in r['roots']:
        f = path/f"raw-{root['seed']}.npz"
        assert hashlib.sha256(f.read_bytes()).hexdigest()==r['raw_sha256'][f.name]
        with np.load(f,allow_pickle=False) as z:
            tokens = z['tokens']; s = z['state']
            assert tokens.tolist()==root['tokens'] and len(set(tokens.tolist()))==6
            expected=[]
            for start in range(2):
                for word in itertools.product(range(4),repeat=3):
                    b=start
                    for op in word: b=(b,1-b,0,1)[op]
                    expected.append(b)
            assert s.tolist()==expected
            def labels(start):
                cols=[]
                for word in words:
                    b=start.copy()
                    for op in word:
                        if op==1: b=1-b
                        elif op==2: b=np.zeros_like(b)
                        elif op==3: b=np.ones_like(b)
                    cols.append(tokens[b])
                return np.stack(cols,1)
            gold,cf=labels(s),labels(1-s)
            assert np.array_equal(gold,z['gold']) and np.array_equal(cf,z['counterfactual'])
            assert set(root['arms'])==arms
            hit={}
            for name in arms:
                m=root['arms'][name]; x=z[name+'_logits']
                assert x.shape==(128,20,11) and np.isfinite(x).all()
                hit[name]=x.argmax(-1)==cf; a=hit[name]; endpoints+=a.size
                expected=dict(ix=int(a[:,:2].sum()),both=int(a[:,:2].all(1).sum()),rev=int(a[:,rev].sum()),rev_all=int(a[:,rev].all(1).sum()),reset=int(a[:,reset].sum()),reset_all=int(a[:,reset].all(1).sum()),full=int(a.all(1).sum()),per_word=a.sum(0).tolist())
                assert all(m[k]==v for k,v in expected.items()),(root['seed'],name)
                if name!='full_donor': assert max(m['certificate'].values())<=1e-4
            for name in arms:
                m=root['arms'][name]; a=hit[name][:,reset]; b=hit['clean'][:,reset]
                assert m['reset_recovered']==int((a&~b).sum()) and m['reset_corrupted']==int((~a&b).sum())
            a=hit['maximin6'][:,rev].all(1); b=hit['mean6'][:,rev].all(1)
            assert root['primary']==(int(a.sum())-int(b.sum()))/128
            assert root['paired_gain']==int((a&~b).sum()) and root['paired_loss']==int((~a&b).sum())
            score=lambda name:int(hit[name][:,rev].all(1).sum())
            shams=[(score(f'sham{j}')-score('clean'))/128 for j in range(4)]+[(score(f'sham{j}')-score(f'sham{j+1}'))/128 for j in (0,2)]
            assert root['shams']==shams
    return dict(scope=r['scope'],roots=len(r['roots']),audited_endpoints=endpoints,receipt_sha256=hashlib.sha256((path/'receipt.json').read_bytes()).hexdigest(),geometry='recorded certificates checked; model states not recomputed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run',type=Path); a=p.parse_args(); print(json.dumps(check(a.run),indent=2))
