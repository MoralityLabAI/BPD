"""Independent train-only oracle, target support, held-score and geometry audit."""
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np
from research.bpd_foundations.rlt01.audit import expected

LEARNED=tuple(f'{m}_{s}' for s in ('once','repeat') for m in ('ce','distill','shuffle'))
REPEATED={'ce_repeat','distill_repeat','shuffle_repeat','wrong_distill_repeat'}
ARMS=set(LEARNED)|{'clean','scalar','fixed','wrong_distill_once','wrong_distill_repeat','nearest_once',*[f'sham{j}' for j in range(4)]}


def row_ids(k):
    return [(s,*w,*([-1]*(3-k))) for s in (0,1) for w in itertools.product(range(4),repeat=k)]


def final_state(rows):
    out=rows[:,0].copy()
    for op in rows[:,1:].T: out=np.where(op==1,1-out,np.where(op>=2,op-2,out))
    return out


def tangent(x,d):
    u=x/np.linalg.norm(x,axis=-1,keepdims=True); q=d-(d*u).sum(-1,keepdims=True)*u
    return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)


def geometry(l,l0,l1,e1,repeat,clean=False):
    rad=np.linalg.norm(l,axis=-1); rad4=np.tile(rad,(4,1)); d0=np.linalg.norm(l0-l,axis=-1); d1=np.linalg.norm(e1-l1,axis=-1)
    e=max(float(x.max()) for x in (np.abs(np.linalg.norm(l0,axis=-1)-rad),np.abs(np.linalg.norm(e1,axis=-1)-np.linalg.norm(l1,axis=-1)),np.abs(d0-rad*(0 if clean else .5 if repeat else 1)),np.abs(d1-rad4*(.5 if repeat else 0)),np.abs(np.tile(d0,(4,1))+d1-(0 if clean else rad4))))
    assert e<=1e-4; return e


def check_score(v,p,gold,cf,base,rev,rev2,reset):
    hit=p.argmax(-1)==cf; correct=p.argmax(-1)==gold; h=hit[:,rev2].all(1)
    checks=dict(ix=hit[:,:2].sum(),rev2=h.sum(),rev_all=hit[:,rev].all(1).sum(),full2=hit[:,4:].all(1).sum(),full=hit.all(1).sum(),reset=correct[:,reset].sum(),reset_corrupted=(base[:,reset]&~correct[:,reset]).sum(),reset_recovered=(~base[:,reset]&correct[:,reset]).sum(),per_word=hit.sum(0).tolist())
    assert all(v[k]==x for k,x in checks.items()),checks; return h


def audit(path,partial=False):
    if partial:
        rows=[json.loads(f.read_text()) for f in sorted(path.glob('root-*.json'))]; rec=dict(scope='partial development',roots=[x['root'] for x in rows],raw_sha256={f"raw-{x['root']['seed']}.npz":x['raw_sha256'] for x in rows})
    else: rec=json.loads((path/'receipt.json').read_text())
    smoke=rec['scope']=='engineering smoke'; steps=2 if smoke else 96; restarts=1 if smoke else 4
    seeds=[1261999] if smoke else list(range(1261901,1261901+(len(rec['roots']) if partial else 12)))
    assert 0<len(seeds)<=12 and [r['seed'] for r in rec['roots']]==seeds
    n=0; worst=0.; max_loss=0.; effects=[]; cover=[]
    for r in rec['roots']:
        f=path/f"raw-{r['seed']}.npz"; assert hashlib.sha256(f.read_bytes()).hexdigest()==rec['raw_sha256'][f.name]
        with np.load(f,allow_pickle=False) as a:
            s,t,ts=a['state'],a['tokens'],a['train_state']; gold,cf=expected(s,t),expected(s,t,True); tg,tc=expected(ts,t),expected(ts,t,True)
            for k,v in [('gold',gold),('counterfactual',cf),('train_gold',tg),('train_cf',tc),('train_ids',row_ids(1)+row_ids(2)),('held_ids',row_ids(3))]: assert np.array_equal(a[k],v),k
            assert np.array_equal(final_state(a['train_ids']),ts) and np.array_equal(final_state(a['held_ids']),s)
            assert len(set(map(tuple,a['train_ids']))&set(map(tuple,a['held_ids'])))==0
            reset=(gold==cf).all(0); rev=~reset; rev2=rev.copy(); rev2[:4]=False; reset2=reset.copy();reset2[:4]=False
            assert reset.sum()==14 and rev2.sum()==4 and set(r['arms'])==ARMS
            assert a['teacher_loss_history'].shape==(8 if smoke else 128,) and float(a['teacher_loss_history'][-1])==r['teacher_loss']
            for suffix in ('once','repeat'):
                def x(k): return a[f'oracle_{suffix}_{k}']
                ps,ls,ix=x('restart_logits'),x('restart_loss'),x('index'); assert ps.shape==(restarts,40,20,11) and ls.shape==(restarts,40) and x('train_loss').shape==(restarts,steps,40)
                assert all(np.isfinite(v).all() for v in (ps,ls,x('train_loss'),x('restart_d0')))
                success=(ps.argmax(-1)==tc)[:,:,rev2].all(2); valid=success|~success.any(0,keepdims=True); assert np.array_equal(ix,np.where(valid,ls,np.inf).argmin(0))
                p=x('logits'); assert np.allclose(ps[ix,np.arange(40)],p,atol=2e-4,rtol=2e-4)
                for j in range(restarts):
                    z=ps[j]-ps[j].max(-1,keepdims=True); ce=np.log(np.exp(z).sum(-1))-np.take_along_axis(z,tc[...,None],-1)[...,0]; e=float(np.abs((ce[:,rev2].max(1)+ce[:,reset2].mean(1))/2-ls[j]).max()); assert e<=2e-4; max_loss=max(max_loss,e)
                good=(p.argmax(-1)==tc)[:,rev2].all(1); mask=np.zeros(40,dtype=bool); perm=np.arange(40)
                for bit in (0,1):
                    ids=np.flatnonzero((1-ts==bit)&good)
                    if len(ids)>=2: mask[ids]=True; perm[ids]=np.roll(ids,1)
                assert np.array_equal(good,x('success')) and np.array_equal(mask,x('eligible')) and np.array_equal(perm,x('perm'))
                meta=r['oracles'][suffix]; assert meta['success']==good.sum() and meta['eligible']==mask.sum() and meta['certificate']['h_equal'] and meta['certificate']['head']==0
                cover.append(int(mask.sum())); repeat=suffix=='repeat'; tl=a['train_L']
                worst=max(worst,geometry(tl,x('L0'),x('L1'),x('L1_edit'),repeat)); assert np.allclose(tangent(tl,x('restart_d0')[ix,np.arange(40)]),x('q0'),atol=2e-5,rtol=2e-5)
                if repeat: assert np.allclose(tangent(x('L1'),x('restart_d1')[np.tile(ix,4),np.arange(160)]),x('q1'),atol=2e-5,rtol=2e-5)
                for mode in ('ce','distill','shuffle'):
                    name=mode+'_'+suffix; tr=a[name+'_train_loss']; assert tr.shape==(steps,4) and np.isfinite(tr).all()
                    if mode=='ce' or not mask.any(): assert np.all(tr[:,3]==0)
                    check_score(r['fits'][name]['train'],a[name+'_train_logits'],tg,tc,a['train_clean_correct'],rev,rev2,reset)
            assert a['fixed_train_loss'].shape==(steps,) and np.isfinite(a['fixed_train_loss']).all()
            # Neighbor policy uses only successful same-target training rows, never held future logits.
            for i,j in enumerate(a['nearest_index']):
                eligible=np.flatnonzero((ts==s[i])&a['oracle_once_success']); dist=np.linalg.norm((a['train_L']-a['L'][i]).reshape(40,-1),axis=1)
                if len(eligible): assert j in eligible and dist[j]<=dist[eligible].min()+1e-4
                else: assert j==-1
            base=a['clean_logits'].argmax(-1)==gold; hits={}
            for k,v in r['arms'].items():
                p=a[k+'_logits']; assert p.shape==(128,20,11) and np.isfinite(p).all(); hits[k]=check_score(v,p,gold,cf,base,rev,rev2,reset)
                worst=max(worst,geometry(a['L'],a[k+'_L0'],a[k+'_L1'],a[k+'_L1_edit'],k in REPEATED,k=='clean')); assert v['certificate']['h_equal'] and v['certificate']['head']==0; n+=128*20
            x,y=hits['distill_once'],hits['ce_once']; delta=float(x.mean()-y.mean()); assert delta==r['primary']; effects.append(delta)
            assert (x&~y).sum()==r['paired_gain'] and (~x&y).sum()==r['paired_loss']; assert r['shams']==[float(hits[f'sham{j}'].mean()-hits[f'sham{j+1}'].mean()) for j in (0,2)]
    return dict(roots=len(seeds),held_endpoints=n,max_path_geometry_error=worst,max_restart_loss_error=max_loss,eligible_counts=cover,primary_mean=float(np.mean(effects)),scope='raw scores, split, teacher selections, shuffle support, train tangent targets, neighbor indices and L path; H/head certificates from runner')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--partial',action='store_true');a=p.parse_args();print(json.dumps(audit(a.path,a.partial),indent=2))
