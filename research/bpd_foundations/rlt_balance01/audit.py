"""Independent NumPy audit of saved RLT-BALANCE-01 endpoint and dose records."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

WORDS = [(i,) for i in range(4)] + list(itertools.product(range(4), repeat=2))
REV2 = [i for i,w in enumerate(WORDS) if len(w)==2 and max(w)<2]
REV = [i for i,w in enumerate(WORDS) if max(w)<2]
RESET = [i for i,w in enumerate(WORDS) if max(w)>=2]
TRAINED = ('direct','scaled8','compensated8','lr8_equivalent','target4','state16','pca16','random16')
ARMS = ('clean',*TRAINED,'wrong_scaled8','scalar','sham0','sham1','sham2','sham3')
TARGET = [512+5*i+4 for i in range(4)]
STATE = [512+5*i+j for i in range(4) for j in range(4)]


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def labels(s,tokens):
    out=[]
    for w in WORDS:
        x=s.copy()
        for op in w:
            if op==1: x=1-x
            elif op>=2: x=np.full_like(x,op-2)
        out.append(tokens[x])
    return np.stack(out,axis=1)


def audit(path):
    rec=json.loads((path/'receipt.json').read_text()); smoke=rec['scope']=='engineering smoke'
    assert rec['scope'] in ('engineering smoke','fresh development')
    roots=rec['roots']; assert [r['seed'] for r in roots]==([1263199] if smoke else list(range(1263101,1263113)))
    assert sha(path/'basis.npz')==json.loads((path/'basis.json').read_text())['sha256']
    with np.load(path/'basis.npz',allow_pickle=False) as z:
        g=z['gradients'].astype(np.float64); ids=z['fit_roots']; q=z['q']; w=z['base']; s=z['s']
    assert set(ids)==set([1263197,1263198] if smoke else range(1263001,1263013))
    assert q.shape==(532,16) and np.isfinite(g).all() and np.all(np.linalg.norm(g,axis=1)>0)
    np.testing.assert_allclose(q.T@q,np.eye(16),atol=1e-9)
    g/=np.linalg.norm(g,axis=1,keepdims=True); g=np.concatenate([g[ids==r]/np.sqrt((ids==r).sum()) for r in np.unique(ids)])
    # Verify the reported principal subspace via independent Gram residual and spectrum.
    gram=g.T@g; eig=np.linalg.eigvalsh(gram)[::-1]; rayleigh=q.T@gram@q
    np.testing.assert_allclose(np.linalg.eigvalsh(rayleigh)[::-1],eig[:16],rtol=1e-7,atol=1e-10)
    np.testing.assert_allclose(gram@q,q@rayleigh,atol=1e-9)
    max_error=0.; counts=0; effects=[]; veto=[]
    for r in roots:
        f=path/f"raw-{r['seed']}.npz"; assert sha(f)==r['raw_sha256']
        with np.load(f,allow_pickle=False) as z:
            assert np.array_equal(z['initial'],w)
            l=z['L'].astype(np.float64); state=z['state']; tokens=z['tokens']; gold=labels(state,tokens); cf=labels(1-state,tokens)
            assert l.shape==(128,2,32) and set(state)=={0,1} and len(set(tokens))==6
            clean=z['clean_logits'].argmax(-1)==gold; hits={}
            for name in ARMS:
                p=z[name+'_logits']; edit=z[name+'_L0'].astype(np.float64)
                assert p.shape[:2]==(128,20) and np.isfinite(p).all() and np.isfinite(edit).all()
                radius=np.linalg.norm(l,axis=-1); chord=np.linalg.norm(edit-l,axis=-1)
                err=max(np.max(np.abs(np.linalg.norm(edit,axis=-1)-radius)),np.max(np.abs(chord-(0 if name=='clean' else radius))))
                assert err<=1e-4; max_error=max(max_error,float(err))
                hit=p.argmax(-1)==cf; correct=p.argmax(-1)==gold; hits[name]=hit[:,REV2].all(1)
                check=dict(ix=int(hit[:,:2].sum()),rev2=int(hits[name].sum()),rev_all=int(hit[:,REV].all(1).sum()),full2=int(hit[:,4:].all(1).sum()),full=int(hit.all(1).sum()),reset=int(correct[:,RESET].sum()),reset_corrupted=int((clean[:,RESET]&~correct[:,RESET]).sum()),reset_recovered=int((~clean[:,RESET]&correct[:,RESET]).sum()),per_word=hit.sum(0).tolist())
                a=r['arms'][name]; assert all(a[k]==v for k,v in check.items()); assert a['certificate']['h_equal'] and a['certificate']['head']==0
                counts+=hit.size
            for name,idx in [('target4',TARGET),('state16',STATE)]:
                fixed=np.setdiff1d(np.arange(532),idx); assert np.array_equal(z[name+'_weights'][fixed],w[fixed])
            delta=z['pca16_weights'].astype(np.float64)-w
            np.testing.assert_allclose(delta,q@(q.T@delta),atol=1e-6)
            np.testing.assert_allclose(z['direct_weights'],z['compensated8_weights'],rtol=2e-5,atol=2e-6)
            assert np.array_equal(hits['direct'],hits['compensated8'])
            np.testing.assert_allclose(z['scaled8_weights'],z['lr8_equivalent_weights'],rtol=2e-5,atol=2e-6)
            assert np.array_equal(hits['scaled8'],hits['lr8_equivalent'])
            e=float(hits['scaled8'].mean()-hits['direct'].mean()); effects.append(e); assert e==r['primary']
            assert r['paired_gain']==int((hits['scaled8']&~hits['direct']).sum()) and r['paired_loss']==int((~hits['scaled8']&hits['direct']).sum())
            assert r['shams']==[float(hits['sham0'].mean()-hits['sham1'].mean()),float(hits['sham2'].mean()-hits['sham3'].mean())]
            veto.append(dict(seed=r['seed'],full2=r['arms']['scaled8']['full2']-r['arms']['direct']['full2'],reset_corruption=r['arms']['scaled8']['reset_corrupted']/(128*len(RESET)),control_counts={k:r['arms'][k]['rev2'] for k in ARMS}))
    return dict(scope=rec['scope'],n_roots=len(roots),n_endpoints=counts,primary_mean=float(np.mean(effects)),max_geometry_error=max_error,roots=veto,limitations='H/head parity read from runner certificates; native model not replayed by NumPy audit',confirmation_authorized=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('path',type=Path); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    with a.out.open('x') as f: json.dump(audit(a.path),f,indent=2,allow_nan=False); f.write('\n')
