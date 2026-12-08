"""Independent NumPy audit of raw logits, allocation, geometry and selection."""
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np

WORDS=[(i,) for i in range(4)]+list(itertools.product(range(4),repeat=2)); REV=[i for i,w in enumerate(WORDS) if len(w)==2 and max(w)<2]; RESET=[i for i,w in enumerate(WORDS) if max(w)>=2]
MODES=('L_only','fixed','adaptive','allocation_only')
def norm(x): return np.linalg.norm(x.astype(np.float64),axis=-1,keepdims=True)
def bit(s,w):
    for o in w: s=(s,1-s,0,1)[o]
    return s
def worst(z,y):
    a=np.take_along_axis(z,y[...,None],-1)[...,0]; q=z.copy(); np.put_along_axis(q,y[...,None],-np.inf,-1)
    return (a-q.max(-1))[:,REV].min(1)
def check(path):
    r=json.loads((path/'receipt.json').read_text()); smoke=r['scope']=='engineering smoke'; roots=[]; endpoints=0; error=0.
    assert [a['seed'] for a in r['roots']]==([1268499] if smoke else list(range(1268401,1268405)))
    for a in r['roots']:
        p=path/f"{a['seed']}.npz"; assert hashlib.sha256(p.read_bytes()).hexdigest()==r['raw_sha256'][p.name]
        with np.load(p,allow_pickle=False) as z:
            s=np.array([bit(b,w) for b in range(2) for w in itertools.product(range(4),repeat=3)]); assert np.array_equal(s,z['state'])
            tokens=z['tokens']; assert len(set(tokens.tolist()))==6 and all(1<=v<=10 for v in tokens)
            y=np.array([[tokens[bit(1-b,w)] for w in WORDS] for b in s]); assert np.array_equal(y,z['target'])
            H,L,W,Q=(z[k] for k in ('H','L','W','basis')); assert H.shape==L.shape==(128,2,32) and W.shape==(11,32)
            assert np.max(np.abs(Q@Q.T-np.eye(len(Q))))<1e-8 and np.max(np.abs(W-(W@Q.T)@Q))<1e-8
            rh,rl=norm(H-(H@Q.T)@Q),norm(L); B=1.5*rl; lim=np.arcsin(np.clip(rh/rl,0,1)); t0=np.divide(np.minimum(lim,np.pi/4),lim,out=np.zeros_like(lim),where=lim>0)
            assert np.max(np.abs(t0-z['fixed_fraction']))<1e-8
            clean=z['clean'].argmax(-1)==y; hits={}; names={'clean'}|{m+k for m in MODES for k in ('','_restart0','_restart1')}|{m+f'_sham{j}' for m in ('fixed','adaptive') for j in range(2)}
            assert set(a['metrics'])==names
            for name,v in a['metrics'].items():
                logits=z['clean'] if name=='clean' else z[name+'_logits']; assert logits.shape==(128,20,11) and np.isfinite(logits).all()
                hit=logits.argmax(-1)==y; wm=worst(logits,y); hits[name]=hit[:,REV].all(1); endpoints+=hit.size
                expected=dict(rev4=int(hits[name].sum()),full2=int(hit[:,4:].all(1).sum()),full20=int(hit.all(1).sum()),reset=int(hit[:,RESET].sum()),reset_corrupt=int((clean[:,RESET]&~hit[:,RESET]).sum()),positive_margin=int((wm>0).sum()))
                assert all(v[k]==n for k,n in expected.items()) and abs(v['mean_worst']-wm.astype(np.float64).mean())<2e-6
                if name=='clean': continue
                h,l,t=z[name+'_H'].astype(np.float64),z[name+'_L'].astype(np.float64),z[name+'_t']; assert ((t>=0)&(t<=1)).all()
                if name.startswith('L_only'): assert np.array_equal(t,np.zeros_like(t))
                if name.startswith('fixed'): assert np.max(np.abs(t-t0))<1e-8
                if '_sham' in name: assert np.array_equal(t,z[name.rsplit('_',1)[0]+'_t'])
                ch,cl=B*np.sin(t*lim),B*np.cos(t*lim); dh,dl=norm(h-H),norm(l-L)
                e=max(float(np.max(np.abs(q))) for q in ((h-H)@W.T,norm(h)-norm(H),norm(l)-norm(L),dh-ch,dl-cl,np.sqrt(dh*dh+dl*dl)-B))
                assert e<=1e-4 and v['geometry']<=1e-4 and abs(v['H_energy']-np.mean(ch*ch/(B*B)))<1e-8; error=max(error,e)
                if name in MODES:
                    pool=np.stack([z[name+f'_restart{j}_logits'] for j in range(2)]); choose=np.stack([worst(q,y) for q in pool]).argmax(0); assert np.array_equal(choose,z[name+'_choice'])
                    for k in ('logits','H','L','t'):
                        q=np.stack([z[name+f'_restart{j}_'+k] for j in range(2)]); assert np.array_equal(q[choose,np.arange(128)],z[name+'_'+k])
                    assert np.isfinite(z[name+'_traces']).all()
            p,n=hits['adaptive'],hits['fixed']; assert a['primary']==(int(p.sum())-int(n.sum()))/128
            assert a['shams']==[(int(hits[f'adaptive_sham{j}'].sum())-int(hits[f'fixed_sham{j}'].sum()))/128 for j in range(2)]
            roots.append(dict(seed=a['seed'],gain=int((p&~n).sum()),loss=int((n&~p).sum()),union=int(np.logical_or.reduce([hits[k] for k in MODES]).sum()),counts={k:int(v.sum()) for k,v in hits.items()}))
    return dict(scope=r['scope'],roots=roots,audited_endpoints=endpoints,max_geometry_error=error,receipt_sha256=hashlib.sha256((path/'receipt.json').read_bytes()).hexdigest(),limit='Raw geometry, scores and restart selection audited; native recurrence not independently re-executed.')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('run',type=Path); a=p.parse_args(); print(json.dumps(check(a.run),indent=2))
