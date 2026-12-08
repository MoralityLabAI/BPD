"""Independent margin, restart, score and path-budget audit."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from research.bpd_foundations.rlt01.audit import expected

LEARNED=('ce_once','ce_repeat','margin_once','margin_repeat')
REPEATED={'ce_repeat','margin_repeat','wrong_margin_repeat','priv_repeat',*[f'sham{j}' for j in range(4)]}
ARMS=REPEATED|{'clean','ce_once','margin_once','scalar','fixed','priv_once'}


def margin(p,y,rev):
    target=np.take_along_axis(p,y[...,None],-1)[...,0]
    other=np.where(np.eye(p.shape[-1],dtype=bool)[y],-np.inf,p).max(-1)
    return (target-other)[:,rev].min(1)


def check_score(v,p,gold,cf,base,rev,rev2,reset):
    hit=p.argmax(-1)==cf; correct=p.argmax(-1)==gold; h=hit[:,rev2].all(1); m=margin(p,cf,rev2)
    assert np.all(h[m>0])
    checks=dict(ix=hit[:,:2].sum(),rev2=h.sum(),rev_all=hit[:,rev].all(1).sum(),full2=hit[:,4:].all(1).sum(),full=hit.all(1).sum(),reset=correct[:,reset].sum(),reset_corrupted=(base[:,reset]&~correct[:,reset]).sum(),reset_recovered=(~base[:,reset]&correct[:,reset]).sum(),per_word=hit.sum(0).tolist(),positive_margin=(m>0).sum(),zero_hinge=(m>=.25).sum(),near_zero=(np.abs(m)<=1e-6).sum())
    assert all(v[k]==x for k,x in checks.items()),checks
    assert abs(v['mean_min_margin']-float(m.mean()))<1e-5
    return h


def audit(path,partial=False):
    if partial:
        rows=[json.loads(f.read_text()) for f in sorted(path.glob('root-*.json'))]
        rec=dict(scope='partial development',roots=[x['root'] for x in rows],raw_sha256={f"raw-{x['root']['seed']}.npz":x['raw_sha256'] for x in rows})
    else: rec=json.loads((path/'receipt.json').read_text())
    smoke=rec['scope']=='engineering smoke'; steps=2 if smoke else 96; restarts=1 if smoke else 4
    seeds=[1261899] if smoke else list(range(1261801,1261801+(len(rec['roots']) if partial else 12)))
    assert 0<len(seeds)<=12 and [r['seed'] for r in rec['roots']]==seeds
    n=0; worst=0.; restart_error=0.; effects=[]
    for r in rec['roots']:
        f=path/f"raw-{r['seed']}.npz"; assert hashlib.sha256(f.read_bytes()).hexdigest()==rec['raw_sha256'][f.name]
        with np.load(f,allow_pickle=False) as a:
            s,t=a['state'],a['tokens']; gold,cf=expected(s,t),expected(s,t,True); assert np.array_equal(gold,a['gold']) and np.array_equal(cf,a['counterfactual'])
            reset=(gold==cf).all(0); rev=~reset; rev2=rev.copy(); rev2[:4]=False; assert reset.sum()==14 and rev2.sum()==4 and set(r['arms'])==ARMS
            assert a['teacher_loss_history'].shape==(8 if smoke else 128,) and float(a['teacher_loss_history'][-1])==r['teacher_loss']
            for name in LEARNED:
                assert a[name+'_train_loss'].shape==(steps,4) and np.isfinite(a[name+'_train_loss']).all()
                check_score(r['fits'][name]['train'],a[name+'_train_logits'],a['train_gold'],a['train_cf'],a['train_clean_correct'],rev,rev2,reset)
            assert a['fixed_train_loss'].shape==(steps,) and np.isfinite(a['fixed_train_loss']).all()
            base=a['clean_logits'].argmax(-1)==gold; rad=np.linalg.norm(a['L'],axis=-1); rad4=np.tile(rad,(4,1)); hits={}
            for k,v in r['arms'].items():
                p=a[k+'_logits']; assert p.shape==(128,20,11) and np.isfinite(p).all(); hits[k]=check_score(v,p,gold,cf,base,rev,rev2,reset)
                l0=a[k+'_L0']; l1=a[k+'_L1']; e1=a[k+'_L1_edit']; d0=np.linalg.norm(l0-a['L'],axis=-1); d1=np.linalg.norm(e1-l1,axis=-1)
                e=max(float(x.max()) for x in (np.abs(np.linalg.norm(l0,axis=-1)-rad),np.abs(np.linalg.norm(e1,axis=-1)-np.linalg.norm(l1,axis=-1)),np.abs(d0-rad*(0 if k=='clean' else .5 if k in REPEATED else 1)),np.abs(d1-rad4*(.5 if k in REPEATED else 0)),np.abs(np.tile(d0,(4,1))+d1-(0 if k=='clean' else rad4))))
                assert e<=1e-4 and v['certificate']['h_equal'] and v['certificate']['head']==0; worst=max(worst,e); n+=128*20
            for k in ('priv_once','priv_repeat'):
                ix=a[k+'_index']; ls=a[k+'_losses']; pl=a[k+'_restart_logits']; tr=a[k+'_train_loss']; assert ls.shape==(restarts,128) and tr.shape==(restarts,steps,128) and pl.shape==(restarts,128,20,11) and all(np.isfinite(x).all() for x in (ls,tr,pl))
                assert np.array_equal(ix,ls.argmin(0)); assert np.allclose(pl[ix,np.arange(128)],a[k+'_logits'],atol=2e-4,rtol=2e-4)
                for j in range(restarts):
                    p=pl[j]; x=p-p.max(-1,keepdims=True); ce=np.log(np.exp(x).sum(-1))-np.take_along_axis(x,cf[...,None],-1)[...,0]; reset2=reset.copy();reset2[:4]=False
                    cost=(np.maximum(0,.25-margin(p,cf,rev2))+ce[:,reset2].mean(1))/2
                    err=float(np.abs(cost-ls[j]).max()); assert err<=2e-4; restart_error=max(restart_error,err)
            x,y=hits['margin_repeat'],hits['ce_repeat']; delta=float(x.mean()-y.mean()); assert delta==r['primary']; effects.append(delta)
            assert (x&~y).sum()==r['paired_gain'] and (~x&y).sum()==r['paired_loss']; assert r['shams']==[float(hits[f'sham{j}'].mean()-hits[f'sham{j+1}'].mean()) for j in (0,2)]
    return dict(roots=len(seeds),endpoints=n,max_path_geometry_error=worst,max_restart_loss_error=restart_error,primary_mean=float(np.mean(effects)),scope='raw score, margin, geometry and restart audit; H/head certificates from runner')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--partial',action='store_true');a=p.parse_args();print(json.dumps(audit(a.path,a.partial),indent=2))
