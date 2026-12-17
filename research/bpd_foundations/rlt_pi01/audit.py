"""Independent label, paired-score, raw hash and geometry audit."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from research.bpd_foundations.rlt01.audit import expected


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def audit(path, prior):
    r=json.loads((path/'receipt.json').read_text()); old=json.loads((prior/'receipt.json').read_text())
    assert sha(prior/'receipt.json')==r['prior_receipt_sha256']
    assert [x['seed'] for x in r['roots']]==list(range(1261401,1261413))
    geo=upd=0.; n=0; gain=loss=mg=ml=0
    for x,y in zip(r['roots'],old['roots']):
        f=f"raw-{x['seed']}.npz"; assert x['seed']==y['seed'] and x['teacher_sha256']==y['teacher_sha256']
        assert sha(path/f)==r['raw_sha256'][f] and sha(prior/f)==old['raw_sha256'][f]==x['prior_raw_sha256']
        with np.load(path/f,allow_pickle=False) as a, np.load(prior/f,allow_pickle=False) as b:
            for k in ('H','L','state','tokens','gold','counterfactual'): assert np.array_equal(a[k],b[k])
            s,t=a['state'],a['tokens']; gold,cf=expected(s,t),expected(s,t,True)
            assert np.array_equal(gold,a['gold']) and np.array_equal(cf,a['counterfactual'])
            reset=(gold==cf).all(0); rev=~reset; assert reset.sum()==14 and rev.sum()==6
            base=b['clean_logits'].argmax(-1)==gold; l=a['L']; rad=np.linalg.norm(l,axis=-1); hits={}
            for name,v in x['arms'].items():
                p=a[name+'_logits']; assert p.shape==(128,20,11) and np.isfinite(p).all()
                hit=p.argmax(-1)==cf; correct=p.argmax(-1)==gold; hits[name]=hit[:,rev].all(1)
                checks=dict(ix=hit[:,:2].sum(),both=hit[:,:2].all(1).sum(),rev_all=hits[name].sum(),full=hit.all(1).sum(),reset=correct[:,reset].sum(),clean_ix=correct[:,:2].sum(),reset_corrupted=(base[:,reset]&~correct[:,reset]).sum(),reset_recovered=(~base[:,reset]&correct[:,reset]).sum(),per_word=hit.sum(0).tolist())
                assert all(v[k]==j for k,j in checks.items()),(x['seed'],name)
                ll=a[name+'_L']; err=max(float(np.abs(np.linalg.norm(ll,axis=-1)-rad).max()),float(np.abs(np.linalg.norm(ll-l,axis=-1)-rad).max())); assert err<1e-4 and v['certificate']['h_equal'] and v['certificate']['head']==0; geo=max(geo,err); n+=hit.size
            for name in ('M0','MC'): hits[name]=(b[name+'_logits'].argmax(-1)==cf)[:,rev].all(1)
            assert x['primary']==(hits['PI'].sum()-hits['M0'].sum())/128
            g=int((hits['PI']&~hits['M0']).sum()); z=int((~hits['PI']&hits['M0']).sum()); assert (g,z)==(x['paired_gain'],x['paired_loss']); gain+=g; loss+=z
            g=int((hits['PIMC']&~hits['MC']).sum()); z=int((~hits['PIMC']&hits['MC']).sum()); assert (g,z)==(x['matched_gain'],x['matched_loss']); mg+=g; ml+=z
            e=float(np.abs(a['PIMC_trace'][:,1,:]-b['A2_trace'][:,1,:]).max()); assert e<1e-7; upd=max(upd,e)
    return dict(roots=12,new_endpoints=n,max_geometry_error=geo,max_matched_RMS_error=upd,primary_gains=gain,primary_losses=loss,matched_gains=mg,matched_losses=ml,scope='raw labels/scores/L geometry and archived RMS traces; H/head certificates checked by runner')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('prior',type=Path);a=p.parse_args();print(json.dumps(audit(a.path,a.prior),indent=2))
