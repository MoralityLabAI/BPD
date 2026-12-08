"""Independent raw-logit and finite-label audit; no neural model imports."""
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np


def check(path):
    r=json.loads((path/'receipt.json').read_text())
    words=[(o,) for o in range(4)]+list(itertools.product(range(4),repeat=2))
    rev=[i for i,w in enumerate(words) if max(w)<2]
    reset=[i for i in range(20) if i not in rev]
    arms=('direct_adamw','direct_muon','rectified_adamw','rectified_muon')
    keys=('clean4','clean2','clean8','noise0','noise1')
    def op(s,o): return (s,1-s,0,1)[o]
    def final(s,w):
        for o in w: s=op(s,o)
        return s
    roster=[final(s,w) for s in range(2) for w in itertools.product(range(4),repeat=3)]
    seeds=[1261699] if r['scope']=='smoke' else list(range(1261601,1261609))
    assert len(r['roots'])==len(seeds)
    rows=0; results=[]
    for seed,root in zip(seeds,r['roots']):
        assert set(root)==set(arms) and len({a['initial'] for a in root.values()})==1
        assert len({tuple(a['tokens']) for a in root.values()})==1
        root_scores={}
        for name in arms:
            a=root[name]; assert a['seed']==seed and a['arm']==name
            assert len(a['losses'])==(2 if r['scope']=='smoke' else 64)
            assert np.isfinite(a['losses']).all()
            f=path/f'{seed}-{name}.npz'
            assert hashlib.sha256(f.read_bytes()).hexdigest()==r['raw_sha256'][f.name]
            t=a['tokens']; assert len(t)==len(set(t))==6 and all(1<=x<=10 for x in t)
            gold=np.array([[t[final(s,w)] for w in words] for s in roster]); root_scores[name]={}
            with np.load(f,allow_pickle=False) as raw:
                assert set(raw.files)==set(keys)|{'gold'} and np.array_equal(raw['gold'],gold)
                for key in keys:
                    z=raw[key].astype(np.float64); assert z.shape==(128,20,11) and np.isfinite(z).all()
                    hit=z.argmax(-1)==gold; target=np.take_along_axis(z,gold[...,None],-1)[...,0]
                    oth=z.copy(); np.put_along_axis(oth,gold[...,None],-np.inf,-1)
                    m=target-oth.max(-1); mx=z.max(-1)
                    nll=(mx+np.log(np.exp(z-mx[...,None]).sum(-1))-target).mean()
                    expected=dict(all6=int(hit[:,rev].all(1).sum()),all20=int(hit.all(1).sum()),reset=int(hit[:,reset].sum()),correct=int(hit.sum()))
                    got=a['metrics'][key]
                    assert all(got[k]==v for k,v in expected.items()),(seed,name,key)
                    assert abs(got['nll']-nll)<2e-6 and abs(got['mean_worst_margin']-m[:,rev].min(1).mean())<2e-6
                    if key.startswith('noise'): assert got['dose_error']<1e-4 and np.isfinite(got['state_amplification'])
                    root_scores[name][key]=expected['all6']; rows+=hit.size
        results.append(root_scores)
    return dict(scope=r['scope'],roots=len(seeds),arms=len(arms),audited_endpoints=rows,all6=results,receipt_sha256=hashlib.sha256((path/'receipt.json').read_bytes()).hexdigest(),scope_limit='raw logits and exact labels audited; recorded perturbation dose/amplification checked for range only, states not rerun')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('run',type=Path); a=p.parse_args(); print(json.dumps(check(a.run),indent=2))
