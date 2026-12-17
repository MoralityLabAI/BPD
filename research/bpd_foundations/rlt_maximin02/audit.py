"""Audit RLT-MAXIMIN-02 raw logits, geometry and restart selection without model imports."""
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np

DOSES=(.5,1.,1.5,1.9)
WORDS=[(i,) for i in range(4)]+list(itertools.product(range(4),repeat=2))
REV=[i for i,w in enumerate(WORDS) if len(w)==2 and max(w)<2]
RESET=[i for i,w in enumerate(WORDS) if max(w)>=2]
def norm(x): return np.linalg.norm(x.astype(np.float64),axis=-1,keepdims=True)
def bit(s,w):
    for op in w: s=(s,1-s,0,1)[op]
    return s
def margins(z,y):
    t=np.take_along_axis(z,y[...,None],-1)[...,0]
    q=z.copy(); np.put_along_axis(q,y[...,None],-np.inf,-1)
    return t-q.max(-1)
def check(path):
    r=json.loads((path/'receipt.json').read_text())
    seeds=[1268299] if r['scope']=='engineering smoke' else list(range(1268201,1268205))
    assert [a['seed'] for a in r['roots']]==seeds
    all6=0; max_error=0.; envelopes=[]; roots=[]
    for a in r['roots']:
        f=path/f"{a['seed']}.npz"; assert hashlib.sha256(f.read_bytes()).hexdigest()==r['raw_sha256'][f.name]
        with np.load(f,allow_pickle=False) as raw:
            s=np.array([bit(b,w) for b in range(2) for w in itertools.product(range(4),repeat=3)])
            assert np.array_equal(raw['state'],s)
            t=raw['tokens']; assert len(set(t.tolist()))==6 and all(1<=v<=10 for v in t)
            y=np.array([[t[bit(1-b,w)] for w in WORDS] for b in s]); assert np.array_equal(y,raw['target'])
            l=raw['L']; clean=raw['clean'].argmax(-1)==y
            hits={}; scores={}
            for name,metric in a['metrics'].items():
                z=raw['clean'] if name=='clean' else raw[name+'_logits']
                assert z.shape==(128,20,11) and np.isfinite(z).all()
                hit=z.argmax(-1)==y; worst=margins(z,y)[:,REV].min(1); hits[name]=hit[:,REV].all(1); all6+=hit.size
                actual=dict(rev4=int(hits[name].sum()),full2=int(hit[:,4:].all(1).sum()),full20=int(hit.all(1).sum()),
                    reset=int(hit[:,RESET].sum()),reset_corrupt=int((clean[:,RESET]&~hit[:,RESET]).sum()),positive_margin=int((worst>0).sum()))
                assert all(metric[k]==v for k,v in actual.items()),(a['seed'],name)
                assert abs(metric['mean_worst']-worst.astype(np.float64).mean())<2e-6
                scores[name]=actual['rev4']
                if name=='clean': continue
                dose=float(name.split('_')[0]); repeat=name.split('_')[1]=='repeat'
                ll,b,bb=(raw[name+'_'+k] for k in ('L0','L1','L1_edit'))
                e0=norm(ll-l); e1=norm(bb-b); path_r=norm(l)*dose
                first=path_r/2 if repeat else path_r
                second=np.tile(first,(4,1,1)) if repeat else 0.
                e=max(float(np.max(np.abs(v))) for v in (norm(ll)-norm(l),norm(bb)-norm(b),e0-first,e1-second,np.tile(e0,(4,1,1))+e1-np.tile(path_r,(4,1,1))))
                assert e<1e-4 and metric['geometry']<1e-4,(name,e)
                max_error=max(max_error,e)
                if name+'_choice' in raw:
                    zpool=np.stack([raw[name+f'_restart{j}_logits'] for j in range(2)])
                    choice=np.stack([margins(q,y)[:,REV].min(1) for q in zpool]).argmax(0)
                    assert np.array_equal(choice,raw[name+'_choice'])
                    assert np.array_equal(z,zpool[choice,np.arange(128)])
                    for key in ('L0','L1','L1_edit'):
                        pool=np.stack([raw[name+f'_restart{j}_'+key] for j in range(2)])
                        selected=pool[choice,np.arange(128)] if key=='L0' else pool.reshape(2,4,128,*l.shape[1:])[choice,:,np.arange(128)].transpose(1,0,2,3).reshape(-1,*l.shape[1:])
                        assert np.array_equal(selected,raw[name+'_'+key])
                    assert np.isfinite(raw[name+'_traces']).all()
            expected={'clean'}|{f'{d:g}_{s}_{arm}' for d in DOSES for s in ('once','repeat') for arm in ('scalar','sham0','sham1','margin_restart0','margin_restart1','margin')}|{'1_once_ce_restart0','1_once_ce_restart1','1_once_ce'}
            assert set(hits)==expected
            assert a['primary']==(scores['1_once_margin']-scores['1_once_ce'])/128
            shams=[(scores['1_once_sham0']-scores['clean'])/128,(scores['1_once_sham1']-scores['clean'])/128,(scores['1_once_sham0']-scores['1_once_sham1'])/128]
            assert a['shams']==shams
            env={}
            for sched in ('once','repeat'):
                union=hits['clean'].copy(); env[sched]=[]
                for d in DOSES:
                    # All explicit witnesses, including scalar/shams and final optimized restarts.
                    names=[k for k in hits if k.startswith(f'{d:g}_{sched}_')]
                    for k in names: union|=hits[k]
                    env[sched].append(int(union.sum()))
            envelopes.append(env); roots.append(dict(seed=a['seed'],counts=scores))
    return dict(scope=r['scope'],roots=roots,audited_endpoints=all6,max_independent_geometry_error=max_error,cap_witness_envelopes=envelopes,receipt_sha256=hashlib.sha256((path/'receipt.json').read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('run',type=Path); a=p.parse_args()
    print(json.dumps(check(a.run),indent=2))
