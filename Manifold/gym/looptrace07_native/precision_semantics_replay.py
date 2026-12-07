"""LT-07V: independent array/receipt verification and precision-drift summary."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .checkpoint_monitor import REG,sha,tsha
from .precision_semantics import LOCK,ROOT,exposed,drift,norm,relative

def equal_json(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal_json(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(equal_json(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)) and not isinstance(a,bool):
        return isinstance(b,(float,int)) and abs(a-b)<=1e-7*max(1.,abs(a),abs(b))
    return a==b

def audit(folder,model,seed,mode,lock,reg,fixture):
    p=folder/'responses.npz';r=json.loads((folder/'receipt.json').read_text())
    assert r['registration_sha256']==sha(LOCK) and r['source_sha256']==sha(ROOT/'precision_semantics.py')
    assert r['model']==model and r['mode']==mode and r['root']==exposed(seed,lock)
    assert r['identity']['checkpoint_sha256']==(None if fixture else reg['native_models'][model])
    assert r['status']=='PROMOTED_DELIVERY_PASSED' and r['responses_sha256']==sha(p)
    with np.load(p,allow_pickle=False) as f:
        assert all(np.isfinite(f[k]).all() for k in f.files)
        d=torch.from_numpy(f['delta'].copy());assert tsha(d.numpy())==r['delta_sha256']
        all_a={k:torch.from_numpy(f[k].copy()) for k in f.files if not k.endswith('_input')}
        for dtype in lock['precisions']:
            x=r['precision_rows'][dtype];prefix=dtype+'_'
            assert x['zero_full_head_coupled_trajectory_parity']
            for key in ('trace','head'):
                assert torch.equal(all_a[prefix+'clean_'+key],all_a[prefix+'zero_'+key])
            assert all_a[prefix+'clean_trace'].shape[0]==22
            assert all_a[prefix+'clean_head'].shape==(1,97,11)
            assert [c['visit'] for c in x['calls']]==list(range(21))
            active=[c for c in x['calls'] if c['active']]
            assert [c['visit'] for c in active]==([20] if mode=='pulse' else list(range(21)))
            assert len(x['zero_calls'])==21 and all(c['zero_exact'] and c['admitted'] for c in x['zero_calls'])
            for c in active:
                k=prefix+f"v{c['visit']:02d}_"
                inp=torch.from_numpy(f[k+'input'].copy())
                q=all_a[k+'request'];base=all_a[k+'base'];added=all_a[k+'added'];result=all_a[k+'result']
                assert relative(F.linear(inp,d),q)<2e-5
                actual=result-base
                if dtype=='bf16':
                    expected=(base.bfloat16()+added.bfloat16()).float()
                    recompute=F.linear(inp.bfloat16(),d.bfloat16()).float()
                    assert torch.equal(base,base.bfloat16().float())
                    assert torch.equal(added,added.bfloat16().float())
                    assert relative(recompute,added)<2e-5
                else:
                    expected=base+added
                    assert relative(added,q)<2e-5
                assert torch.equal(expected,result)
                err=relative(actual,q)
                assert equal_json(norm(q),c['requested_l2']) and equal_json(norm(actual),c['actual_l2'])
                assert equal_json(err,c['relative_error']) and c['admitted']==(err<=lock['delivery_gate'])
            assert x['delivery_pass']==all(c['admitted'] for c in x['calls'])
        b0,b1,f0,f1=[all_a[k] for k in ('bf16_clean_trace','bf16_edited_trace','promoted_fp32_clean_trace','promoted_fp32_edited_trace')]
        y0,y1,z0,z1=[all_a[k] for k in ('bf16_clean_head','bf16_edited_head','promoted_fp32_clean_head','promoted_fp32_edited_head')]
        metrics={'terminal_coupled':drift(b0[-1],b1[-1],f0[-1],f1[-1]),
            'full_head':drift(y0,y1,z0,z1),'visits':[{'boundary':i,**drift(b0[i],b1[i],f0[i],f1[i])} for i in range(22)],
            'clean_digit_argmax_disagreements':int((y0[:,16:,2:11].argmax(-1)!=z0[:,16:,2:11].argmax(-1)).sum())}
        assert equal_json(metrics,r['metrics'])
    if not fixture:
        resource=json.loads((folder.parent/(folder.name+'.resource.json')).read_text())
        assert resource['exit_code']==0 and resource['limit_exceeded'] is None
        assert resource['elapsed_seconds']<=25.5 and resource['sampled_peak_rss_bytes']<=6*1024**3
    return r

def summarize(rows):
    result={'cases':len(rows),'precisions':{}}
    for key in ('bf16','promoted_fp32'):
        cs=[c for r in rows for c in r['precision_rows'][key]['calls'] if c['active']]
        result['precisions'][key]={'active_visits':len(cs),'admitted_visits':sum(c['admitted'] for c in cs),
           'all_visit_pass_cases':sum(r['precision_rows'][key]['delivery_pass'] for r in rows),
           'max_delivery_error':max(c['relative_error'] for c in cs)}
    for key in ('terminal_coupled','full_head'):
        x=[r['metrics'][key] for r in rows]
        vals=[v['clean_gap_over_promoted_edit_l2'] for v in x if v['clean_gap_over_promoted_edit_l2'] is not None]
        result[key]={'median_clean_gap_over_promoted_edit':float(np.median(vals)) if vals else None,
            'clean_gap_exceeds_promoted_edit_cases':sum(v>1 for v in vals),'nonzero_reference_cases':len(vals)}
    result['clean_digit_argmax_disagreements']=[r['metrics']['clean_digit_argmax_disagreements'] for r in rows]
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true')
    p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);reg=json.loads(REG.read_text());lock=json.loads(LOCK.read_text())
    models=lock['models'] if a.fixture else lock['native_models'];rows=[];failures=[]
    for model in models:
        for seed in lock['seeds']:
            for mode in lock['modes']:
                folder=a.runs/model/f'{seed}-{mode}'
                try:rows.append(audit(folder,model,seed,mode,lock,reg,a.fixture))
                except Exception as e:failures.append({'model':model,'seed':seed,'mode':mode,'reason':f'{type(e).__name__}: {e}'})
    result={'scope':lock['scope'],'fixture':a.fixture,'registration_sha256':sha(LOCK),'rows':rows,
        'failures':failures,'new_independent_roots':0}
    if not failures:
        for model in models:
            r=[x for x in rows if x['model']==model]
            assert len({z['represented_state_sha256'] for z in r})==1
            assert len({z['delta_sha256'] for z in r})==1
        result['summary']=summarize(rows)
        result['by_mode']={m:summarize([r for r in rows if r['mode']==m]) for m in lock['modes']}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if failures:print(json.dumps(failures));raise SystemExit(2)
    print('LT07V parity:',json.dumps({'summary':result['summary'],'by_mode':result['by_mode']}))
if __name__=='__main__':main()
