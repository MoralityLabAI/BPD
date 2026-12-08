"""Audit raw continuation outcomes and per-token cumulative chord independently."""
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np
from research.bpd_foundations.rlt01.audit import expected

REPEATED={'repeat','once_reused','wrong_repeat',*[f'sham{j}' for j in range(4)]}
ARMS=REPEATED|{'clean','once','repeat_once','scalar','fixed','privileged'}


def read_partial(path):
    completed=[json.loads(f.read_text()) for f in sorted(path.glob('root-*.json'))]
    assert 0<len(completed)<=12, 'no completed development roots or too many roots'
    return dict(scope='partial development', roots=[record['root'] for record in completed],
                raw_sha256={f"raw-{record['root']['seed']}.npz": record['raw_sha256'] for record in completed})


def audit(path, partial=False):
    rec=read_partial(path) if partial else json.loads((path/'receipt.json').read_text()); n=0; worst=0.; effects=[]
    smoke=rec['scope']=='engineering smoke'
    seeds=[1261599] if smoke else list(range(1261501,1261501+(len(rec['roots']) if partial else 12)))
    assert [r['seed'] for r in rec['roots']]==seeds
    for r in rec['roots']:
        f=path/f"raw-{r['seed']}.npz"; assert hashlib.sha256(f.read_bytes()).hexdigest()==rec['raw_sha256'][f.name]
        with np.load(f,allow_pickle=False) as a:
            steps=2 if smoke else 96
            restart_shape=(1 if smoke else 4,steps,128)
            traces=[]
            if 'once_train_loss' in a:
                traces.extend([('once_train_loss',(steps,2)),('repeat_train_loss',(steps,2)),
                               ('fixed_train_loss',(steps,)),('privileged_train_loss',restart_shape)])
            if 'once_loss_history' in a:
                traces.extend([('once_loss_history',(steps,)),('repeat_loss_history',(steps,)),
                               ('fixed_loss_history',(steps,)),('privileged_loss_history',restart_shape)])
            if 'teacher_loss_history' in a:
                traces.append(('teacher_loss_history',(8 if smoke else 128,)))
                assert float(a['teacher_loss_history'][-1])==r['teacher_loss']
            for key,shape in traces:
                assert a[key].shape==shape and np.isfinite(a[key]).all(), key
            s,t=a['state'],a['tokens']; gold,cf=expected(s,t),expected(s,t,True)
            assert np.array_equal(gold,a['gold']) and np.array_equal(cf,a['counterfactual'])
            reset=(gold==cf).all(0); rev=~reset; rev2=rev.copy(); rev2[:4]=False
            assert reset.sum()==14 and rev.sum()==6 and rev2.sum()==4 and set(r['arms'])==ARMS
            base=a['clean_logits'].argmax(-1)==gold; hits={}; rad=np.linalg.norm(a['L'],axis=-1); rad4=np.tile(rad,(4,1))
            for k,v in r['arms'].items():
                p=a[k+'_logits']; assert p.shape==(128,20,11) and np.isfinite(p).all(); hit=p.argmax(-1)==cf; correct=p.argmax(-1)==gold; hits[k]=hit[:,rev2].all(1)
                checks=dict(ix=hit[:,:2].sum(),rev2=hits[k].sum(),rev_all=hit[:,rev].all(1).sum(),full2=hit[:,4:].all(1).sum(),full=hit.all(1).sum(),reset=correct[:,reset].sum(),reset_corrupted=(base[:,reset]&~correct[:,reset]).sum(),reset_recovered=(~base[:,reset]&correct[:,reset]).sum(),per_word=hit.sum(0).tolist())
                assert all(v[j]==x for j,x in checks.items()),(k,checks,v)
                l0=a[k+'_L0']; l1=a[k+'_L1']; e1=a[k+'_L1_edit']; d0=np.linalg.norm(l0-a['L'],axis=-1); d1=np.linalg.norm(e1-l1,axis=-1)
                target0=rad*(0 if k=='clean' else .5 if k in REPEATED else 1); target1=rad4*(.5 if k in REPEATED else 0)
                errors=[np.abs(np.linalg.norm(l0,axis=-1)-rad),np.abs(np.linalg.norm(e1,axis=-1)-np.linalg.norm(l1,axis=-1)),np.abs(d0-target0),np.abs(d1-target1),np.abs(np.tile(d0,(4,1))+d1-(0 if k=='clean' else rad4))]
                e=max(float(x.max()) for x in errors); assert e<=1e-4 and v['certificate']['h_equal'] and v['certificate']['head']==0; worst=max(worst,e); n+=hit.size
            assert np.array_equal(a['privileged_index'],a['privileged_losses'].argmin(0)) and a['privileged_losses'].shape==(1 if smoke else 4,128)
            delta=float(hits['repeat'].mean()-hits['once'].mean()); assert delta==r['primary']; effects.append(delta)
            assert (hits['repeat']&~hits['once']).sum()==r['paired_gain'] and (~hits['repeat']&hits['once']).sum()==r['paired_loss']
            shams=[float(hits[f'sham{j}'].mean()-hits['clean'].mean()) for j in range(4)]+[float(hits[f'sham{j}'].mean()-hits[f'sham{j+1}'].mean()) for j in (0,2)]
            assert shams==r['shams']
    return dict(roots=len(seeds),endpoints=n,max_path_geometry_error=worst,primary_mean=float(np.mean(effects)),scope='raw label, score, L path and restart selection audit; H/head parity relies on runner')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--partial',action='store_true');a=p.parse_args();print(json.dumps(audit(a.path,a.partial),indent=2))
