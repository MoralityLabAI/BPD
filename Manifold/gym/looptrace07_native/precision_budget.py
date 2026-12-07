"""LT-07U: precision error budget for fixed benign local requests.

Diagnostic only. Never changes requested edit, dose, monitor or threshold.
The nearest representable result is a mathematical lower bound on
storage error, not a modified intervention or a native BF16 outcome.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from .checkpoint_monitor import ROOT,REG,sha,roots,native_family
from .checkpoint_monitor_replay import audit_model

LOCK=ROOT/'LT07U_REGISTRATION.json'

def norm(a):return float(a.double().norm())

def nearest_bf16_error(base,target):
    # Input target is FP64 sum of represented base and fixed FP32 request.
    # Check immediate adjacent BF16 values in FP64 as an independent guard
    # against double rounding in the direct conversion implementation.
    c=target.to(torch.bfloat16)
    assert torch.isfinite(c).all()
    lo=torch.nextafter(c,torch.full_like(c,-float('inf'))).double()
    hi=torch.nextafter(c,torch.full_like(c,float('inf'))).double()
    e=(c.double()-target).abs()
    el=(lo-target).abs(); eh=(hi-target).abs()
    best=torch.minimum(e,torch.minimum(el,eh))
    return best

def budget(clean,request,gate):
    assert clean.shape==request.shape and torch.isfinite(clean).all() and torch.isfinite(request).all()
    b=clean.bfloat16(); b64=b.double()
    q=request.double(); n=norm(q);assert n>0
    target=b64+q
    q16=request.bfloat16()
    ordinary=(b+q16).double()
    # Request-only cast error, then storage error for represented operands.
    e_req=q16.double()-q
    e_store=ordinary-b64-q16.double()
    e_total=ordinary-target
    assert norm(e_req+e_store-e_total)<1e-12*max(n,1.)
    best=nearest_bf16_error(b,target)
    fp32=(b.float()+request.float()).double()
    result={'request_l2':n,'base_l2':norm(b64),'request_cast_error_relative':norm(e_req)/n,
        'addition_storage_error_relative':norm(e_store)/n,
        'ordinary_bf16_relative':norm(e_total)/n,
        'nearest_bf16_lower_bound_relative':norm(best)/n,
        'fp32_accumulation_relative':norm(fp32-target)/n,
        'ordinary_unchanged_fraction':float((ordinary==b64).double().mean()),
        'cast_storage_cross_term_relative_squared':float(2*(e_req*e_store).sum())/n**2}
    assert result['nearest_bf16_lower_bound_relative']<=result['ordinary_bf16_relative']+1e-12
    for key in ('ordinary_bf16','nearest_bf16_lower_bound','fp32_accumulation'):
        result[key+'_pass']=bool(result[key+'_relative']<=gate)
    return result

def selftest():
    # At a base of 1 the next representable positive BF16 is 1+1/128.
    base=torch.ones(4)
    req=torch.tensor([2**-10,2**-9,2**-8,2**-7])
    z=budget(base,req,.01)
    assert z['nearest_bf16_lower_bound_relative']>0
    assert z['ordinary_bf16_relative']>=z['nearest_bf16_lower_bound_relative']
    assert z['fp32_accumulation_relative']==0
    r=budget(torch.ones(2),torch.full((2,),2**-7),.01)
    assert r['nearest_bf16_lower_bound_relative']==r['ordinary_bf16_relative']==0
    return True

def archived(reg,lock):
    raw,source=native_family(reg)
    old=ROOT/'LT07L_REGISTRATION.json';oldreg=json.loads(old.read_text())
    rows=[];prov={}
    for seed,r in roots(reg).items():
        folder=ROOT/'lt07l_monitor'/str(seed);p=folder/'measurements.npz';rp=folder/'receipt.json'
        d=json.loads(rp.read_text())
        assert d['registration_sha256']==sha(old) and d['checkpoint_sha256']==oldreg['checkpoint_sha256']
        assert d['adapter_sha256']==oldreg['adapter_sha256'] and d['status']=='ALL_ADMITTED'
        assert d['root_sha256']==r['root_sha256'] and sha(p)==d['measurements_sha256']
        with np.load(p,allow_pickle=False) as f:
            x=torch.from_numpy(f['input'].copy());clean=torch.from_numpy(f['clean'].copy())
            for name,c in zip(reg['arms'],d['delivery']):
                assert c['arm']==name and c['admitted']
                request=F.linear(x,raw[name]);actual=torch.from_numpy(f['edited_'+name].copy())-clean
                assert norm(actual-request)/norm(request)<=lock['gate']
                rows.append({'seed':seed,'split':r['split'],'arm':name,**budget(clean,request,lock['gate'])})
        prov[str(seed)]={'receipt_sha256':sha(rp),'measurement_sha256':sha(p)}
    return {'rows':rows,'source_delta_archive_sha256':source,'roots':prov}

def fixture(runs,reg,lock):
    models={}
    for name in lock['fixture_models']:
        path=runs/name
        ident,receipts,error=audit_model(path,name,reg,roots(reg),True)
        with np.load(path/'frame.npz',allow_pickle=False) as f:
            ds={k:torch.from_numpy(f[k].copy()) for k in reg['arms']}
        rows=[]
        for r in receipts:
            p=path/str(r['seed'])/'measurements.npz'
            with np.load(p,allow_pickle=False) as f:
                x=torch.from_numpy(f['input'].copy());clean=torch.from_numpy(f['clean'].copy())
                for k in reg['arms']:
                    q=F.linear(x,ds[k])
                    rows.append({'seed':r['seed'],'split':r['split'],'arm':k,
                                 'measurement_sha256':sha(p),**budget(clean,q,lock['gate'])})
        models[name]={'identity':ident,'rows':rows,'original_score_replay_error':error}
    return models

def summary(rows):
    result={'arms':len(rows)}
    for key in ('ordinary_bf16','nearest_bf16_lower_bound','fp32_accumulation'):
        a=np.array([r[key+'_relative'] for r in rows])
        result[key]={'passes':sum(r[key+'_pass'] for r in rows),'min':float(a.min()),
                     'median':float(np.median(a)),'max':float(a.max())}
    result['median_request_cast_error']=float(np.median([r['request_cast_error_relative'] for r in rows]))
    result['median_addition_storage_error']=float(np.median([r['addition_storage_error_relative'] for r in rows]))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture-runs',type=Path)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);assert selftest()
    reg=json.loads(REG.read_text());lock=json.loads(LOCK.read_text())
    sets={'archived_native_l':archived(reg,lock)}
    if a.fixture_runs:sets.update(fixture(a.fixture_runs,reg,lock))
    result={'schema':lock['schema'],'scope':lock['scope'],'source_sha256':sha(Path(__file__)),
      'registration_sha256':sha(LOCK),'new_independent_roots':0,
      'limitations':['fixed local requests on exposed arrays','BF16 rounded FP32 base; not a native BF16 trajectory',
        'nearest-lattice error is a representability bound only','no causal or behavioral claims'],
      'datasets':{k:{**v,'summary':summary(v['rows'])} for k,v in sets.items()}}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('LT07U precision:',json.dumps({k:v['summary'] for k,v in result['datasets'].items()}))
if __name__=='__main__':main()
