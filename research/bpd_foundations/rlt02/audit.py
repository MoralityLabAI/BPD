import argparse, hashlib, json
from pathlib import Path
import numpy as np
from research.bpd_foundations.rlt01.audit import expected

def audit(path):
    rec=json.loads((path/'receipt.json').read_text()); endpoints=0; geo=0.; update=0.
    assert [r['seed'] for r in rec['roots']]==list(range(1261401,1261413))
    for r in rec['roots']:
        f=path/f"raw-{r['seed']}.npz"; assert hashlib.sha256(f.read_bytes()).hexdigest()==rec['raw_sha256'][f.name]
        with np.load(f,allow_pickle=False) as a:
            s,t=a['state'],a['tokens']; gold,cf=expected(s,t),expected(s,t,True)
            assert np.array_equal(gold,a['gold']) and np.array_equal(cf,a['counterfactual'])
            reset=(gold==cf).all(0); rev=~reset; assert reset.sum()==14 and rev.sum()==6
            base=a['clean_logits'].argmax(-1)==gold; hits={}; l=a['L']; rad=np.linalg.norm(l,axis=-1)
            for name,v in r['arms'].items():
                p=a[name+'_logits']; assert p.shape==(128,20,11) and np.isfinite(p).all()
                hit=p.argmax(-1)==cf; correct=p.argmax(-1)==gold; hits[name]=hit[:,rev].all(1)
                checks=dict(ix=hit[:,:2].sum(),both=hit[:,:2].all(1).sum(),rev_all=hits[name].sum(),full=hit.all(1).sum(),reset=correct[:,reset].sum(),clean_ix=correct[:,:2].sum(),reset_corrupted=(base[:,reset]&~correct[:,reset]).sum(),reset_recovered=(~base[:,reset]&correct[:,reset]).sum(),per_word=hit.sum(0).tolist())
                assert all(v[k]==x for k,x in checks.items()),(r['seed'],name)
                ll=a[name+'_L']; err=max(float(np.abs(np.linalg.norm(ll,axis=-1)-rad).max()),float(np.abs(np.linalg.norm(ll-l,axis=-1)-(0 if name=='clean' else rad)).max()))
                assert err<1e-4 and v['certificate']['h_equal'] and v['certificate']['head']==0
                geo=max(geo,err); endpoints+=hit.size
            err=float(np.abs(a['MC_trace'][:,1,:]-a['A2_trace'][:,1,:]).max()); assert err<1e-7; update=max(update,err)
            assert (hits['MC'].sum()-hits['M0'].sum())/128==r['primary']
            assert (hits['MC']&~hits['M0']).sum()==r['paired_gain'] and (~hits['MC']&hits['M0']).sum()==r['paired_loss']
    return dict(roots=len(rec['roots']),endpoints=endpoints,max_radius_chord_error=geo,max_update_RMS_error=update,scope='raw score and L geometry audit; H/head parity and RMS traces rely on runner instrumentation')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('path',type=Path); a=p.parse_args(); print(json.dumps(audit(a.path),indent=2))
