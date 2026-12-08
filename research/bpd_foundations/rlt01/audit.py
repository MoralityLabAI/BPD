"""Independent finite score and geometry audit of raw development receipts."""
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np


def expected(s, tokens, flip=False):
    out=[]
    for w in [(i,) for i in range(4)]+list(itertools.product(range(4),repeat=2)):
        b=1-s if flip else s.copy()
        for op in w:
            if op==1: b=1-b
            elif op>=2: b=np.full_like(b,op-2)
        out.append(tokens[b])
    return np.stack(out,axis=1)


def audit(path):
    rec=json.loads((path/'receipt.json').read_text()); endpoints=0; max_error=0.; rows=[]
    assert [r['seed'] for r in rec['roots']]==list(range(1261301,1261313))
    for r in rec['roots']:
        f=path/f"raw-{r['seed']}.npz"
        assert hashlib.sha256(f.read_bytes()).hexdigest()==rec['raw_sha256'][f.name]
        with np.load(f,allow_pickle=False) as a:
            s,t=a['state'],a['tokens']; gold,cf=expected(s,t),expected(s,t,True)
            assert np.array_equal(gold,a['gold']) and np.array_equal(cf,a['counterfactual'])
            reset=(gold==cf).all(axis=0); rev=~reset
            assert reset.sum()==14 and rev.sum()==6
            base=a['clean_logits'].argmax(-1)==gold
            both={}; l=a['L']; radius=np.linalg.norm(l,axis=-1)
            for name,scores in r['arms'].items():
                logits=a[name+'_logits']; assert logits.shape==(128,20,11) and np.isfinite(logits).all()
                pred=logits.argmax(-1); hit=pred==cf; correct=pred==gold
                both[name]=hit[:,:2].all(1)
                checks=dict(ix=hit[:,:2].sum(),both=both[name].sum(),rev_all=hit[:,rev].all(1).sum(),full=hit.all(1).sum(),reset=correct[:,reset].sum(),clean_ix=correct[:,:2].sum(),reset_corrupted=(base[:,reset]&~correct[:,reset]).sum(),reset_recovered=(~base[:,reset]&correct[:,reset]).sum())
                assert all(scores[k]==v for k,v in checks.items()),(r['seed'],name)
                ll=a[name+'_L']; err=max(float(np.abs(np.linalg.norm(ll,axis=-1)-radius).max()),float(np.abs(np.linalg.norm(ll-l,axis=-1)-(0 if name=='clean' else radius)).max()))
                assert err<1e-4 and scores['certificate']['h_equal'] and scores['certificate']['head']==0
                max_error=max(max_error,err); endpoints+=pred.size
            assert (both['D'].sum()-both['B'].sum())/128==r['primary']
            assert (both['D']&~both['B']).sum()==r['paired_gain'] and (~both['D']&both['B']).sum()==r['paired_loss']
            rows.append(r['seed'])
    return dict(roots=rows,logit_endpoints=endpoints,max_independent_radius_chord_error=max_error,scope='independent raw score/radius/chord audit; recorded H parity not independently reconstructed')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('path',type=Path); a=p.parse_args(); print(json.dumps(audit(a.path),indent=2))
