"""Independent audit of saved states, labels, scores and absolute allocation."""
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np

WORDS=[(i,) for i in range(4)]+list(itertools.product(range(4),repeat=2))
REV=[i for i,w in enumerate(WORDS) if len(w)==2 and max(w)<2]
RESET=[i for i,w in enumerate(WORDS) if max(w)>=2]
MODES=('common_H','common_L','common_joint','large_L','large_joint')

def norm(x): return np.linalg.norm(x.astype(np.float64),axis=-1,keepdims=True)
def bit(b,w):
    for op in w: b=(b,1-b,0,1)[op]
    return b

def worst(z,y):
    v=np.take_along_axis(z,y[...,None],-1)[...,0]; a=z.copy(); np.put_along_axis(a,y[...,None],-np.inf,-1)
    return (v-a.max(-1))[:,REV].min(1)

def check(path):
    r=json.loads((path/'receipt.json').read_text()); smoke=r['scope']=='engineering smoke'
    assert [a['seed'] for a in r['roots']]==([1268399] if smoke else list(range(1268301,1268305)))
    endpoints=0; err=0.; roots=[]
    for a in r['roots']:
        p=path/f"{a['seed']}.npz"; assert hashlib.sha256(p.read_bytes()).hexdigest()==r['raw_sha256'][p.name]
        with np.load(p,allow_pickle=False) as z:
            s=np.array([bit(b,w) for b in range(2) for w in itertools.product(range(4),repeat=3)]); assert np.array_equal(s,z['state'])
            t=z['tokens']; assert len(set(t.tolist()))==6 and all(1<=v<=10 for v in t)
            y=np.array([[t[bit(1-b,w)] for w in WORDS] for b in s]); assert np.array_equal(y,z['target'])
            H,L,W,Q=(z[k] for k in ('H','L','W','basis')); assert H.shape==L.shape==(128,2,32) and W.shape==(11,32)
            assert np.max(np.abs(Q@Q.T-np.eye(len(Q))))<1e-8
            assert np.max(np.abs(W-(W@Q.T)@Q))<1e-8
            rh=norm(H-(H@Q.T)@Q); rl=norm(L); B=1.5*np.minimum(rh,rl); C=1.5*rl; q=np.minimum(C/np.sqrt(2),1.5*rh)
            expected={'common_H':(B,0*B),'common_L':(0*B,B),'common_joint':(B/np.sqrt(2),B/np.sqrt(2)),'large_L':(0*C,C),'large_joint':(q,np.sqrt(np.maximum(0,C*C-q*q)))}
            clean=z['clean'].argmax(-1)==y; hits={}
            names={'clean'}|{m+suffix for m in MODES for suffix in ('','_scalar','_sham0','_sham1','_restart0','_restart1')}; assert set(a['metrics'])==names
            for name,metric in a['metrics'].items():
                logits=z['clean'] if name=='clean' else z[name+'_logits']; assert logits.shape==(128,20,11) and np.isfinite(logits).all()
                hit=logits.argmax(-1)==y; wm=worst(logits,y); hits[name]=hit[:,REV].all(1); endpoints+=hit.size
                actual=dict(rev4=int(hits[name].sum()),full2=int(hit[:,4:].all(1).sum()),full20=int(hit.all(1).sum()),reset=int(hit[:,RESET].sum()),reset_corrupt=int((clean[:,RESET]&~hit[:,RESET]).sum()),positive_margin=int((wm>0).sum()))
                assert all(metric[k]==v for k,v in actual.items()) and abs(metric['mean_worst']-wm.astype(np.float64).mean())<2e-6,(name,actual)
                if name=='clean': continue
                mode=next(m for m in MODES if name==m or name.startswith(m+'_')); dh,dl=expected[mode]
                assert np.max(np.abs(z[mode+'_dose']-np.concatenate((dh,dl),-1)))<1e-8
                A=z[name+'_H'].astype(np.float64); b=z[name+'_L'].astype(np.float64); e0=norm(A-H); e1=norm(b-L)
                e=max(float(np.max(np.abs(v))) for v in ((A-H)@W.T,norm(A)-norm(H),norm(b)-norm(L),e0-dh,e1-dl,np.sqrt(e0*e0+e1*e1)-np.sqrt(dh*dh+dl*dl)))
                assert e<=1e-4 and metric['geometry']<=1e-4,(name,e); err=max(err,e)
                assert abs(metric['mean_joint_chord']-np.sqrt(e0*e0+e1*e1).mean())<1e-8
                if name==mode:
                    pool=np.stack([z[name+f'_restart{j}_logits'] for j in range(2)])
                    choose=np.stack([worst(p,y) for p in pool]).argmax(0); assert np.array_equal(choose,z[name+'_choice'])
                    for key in ('logits','H','L'):
                        p=np.stack([z[name+f'_restart{j}_'+key] for j in range(2)]); assert np.array_equal(z[name+'_'+key],p[choose,np.arange(128)])
                    assert np.isfinite(z[name+'_traces']).all()
            p=hits['large_joint']; n=hits['large_L']; primary=(int(p.sum())-int(n.sum()))/128
            assert a['primary']==primary and a['shams']==[(int(hits['large_joint_sham'+str(j)].sum())-int(hits['large_L_sham'+str(j)].sum()))/128 for j in range(2)]
            roots.append(dict(seed=a['seed'],gain=int((p&~n).sum()),loss=int((n&~p).sum()),common_union=int(np.logical_or.reduce([hits[m] for m in MODES[:3]]).sum()),large_union=int((p|n).sum()),counts={k:int(v.sum()) for k,v in hits.items()}))
    return dict(scope=r['scope'],roots=roots,audited_endpoints=endpoints,max_geometry_error=err,receipt_sha256=hashlib.sha256((path/'receipt.json').read_bytes()).hexdigest(),limit='Raw state geometry and score/selection audited; native recurrence not re-executed.')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('run',type=Path); a=p.parse_args(); print(json.dumps(check(a.run),indent=2))
