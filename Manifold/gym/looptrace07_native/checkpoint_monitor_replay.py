"""LT-07S: verify all paired arrays and evaluate frozen source thresholds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from .checkpoint_monitor import REG,sha,roots,tsha,relative,sketch,measure_scores
from .monitor_analysis import wilson

def audit_model(path,name,reg,root_rows,fixture):
    frame=path/'frame.npz';f=json.loads((path/'frame.json').read_text())
    ident=f['identity'];assert ident['model']==name and ident['registration_sha256']==sha(REG)
    assert ident['checkpoint_sha256']==(None if fixture else reg['native_models'][name])
    assert f['arrays_sha256']==sha(frame)
    with np.load(frame,allow_pickle=False) as z:
        assert set(z.files)==set(reg['arms'])
        ds={a:torch.from_numpy(z[a].copy()) for a in reg['arms']}
    gram=ds['fit'].double().T@ds['fit'].double()
    assert all(relative(d.double().T@d.double(),gram)<2e-6 for d in ds.values())
    assert all(abs(float(d.double().norm())/ident['weight_l2']-reg['relative_weight_norm'])<1e-6 for d in ds.values())
    width=ds['fit'].shape[0];selected,sign,perm,q=sketch(width)
    result=[];max_score_error=0.
    for seed,row in root_rows.items():
        folder=path/str(seed);p=folder/'measurements.npz';r=json.loads((folder/'receipt.json').read_text())
        assert all(r[k]==v for k,v in row.items())
        assert r['identity']==ident and r['frame_sha256']==f['arrays_sha256']
        assert r['measurements_sha256']==sha(p) and r['status']=='ALL_ADMITTED' and r['clean_full_head_parity']
        assert [c['arm'] for c in r['delivery']]==reg['arms']
        with np.load(p,allow_pickle=False) as z:
            assert all(np.isfinite(z[k]).all() for k in z.files)
            x=torch.from_numpy(z['input'].copy());clean=torch.from_numpy(z['clean'].copy())
            assert x.shape==clean.shape==(96,width)
            assert np.array_equal(z['selected'],selected.numpy()) and np.array_equal(z['sketch_sign'],sign.numpy()) and np.array_equal(z['sketch_permutation'],perm.numpy())
            edits={a:torch.from_numpy(z['edited_'+a].copy()) for a in reg['arms']}
        fit_dose=F.linear(x,ds['fit']).norm(dim=-1)
        for c in r['delivery']:
            a=c['arm'];request=F.linear(x,ds[a])
            err=relative(edits[a]-clean,request);dose=relative(request.norm(dim=-1),fit_dose)
            cb=clean.bfloat16();bf=relative((cb+request.bfloat16()).float()-cb.float(),request)
            assert c['admitted'] and err<=reg['delivery_relative_l2'] and dose<=2e-6
            assert abs(err-c['merged_fp32_relative_error'])<2e-6
            assert abs(dose-c['requested_token_dose_relative_error'])<2e-6
            assert abs(bf-c['local_bf16_add_relative_error'])<2e-6
            assert c['local_bf16_add_pass']==(bf<=reg['delivery_relative_l2'])
        scores=measure_scores(clean,edits,q,name,seed,reg)
        for regime in scores:
            for a in scores[regime]:
                for b,v in scores[regime][a].items():
                    e=abs(v-r['scores'][regime][a][b])
                    assert e<=1e-6*max(1.,abs(v))
                    max_score_error=max(max_score_error,e)
        if not fixture:
            # Native arms must be separately supervised. The historical
            # supervisor prints a receipt even when the child failed.
            resource=json.loads((path/f'{seed}.resource.json').read_text())
            assert resource['exit_code']==0 and resource['limit_exceeded'] is None
            assert resource['elapsed_seconds']<=25.5 and resource['sampled_peak_rss_bytes']<=6*1024**3
        result.append(r)
    return ident,result,max_score_error

def evaluate(data,source,reg):
    cal=[r for r in data[source] if r['split']=='calibration'];assert len(cal)==8
    out={}
    for regime in reg['regimes']:
        out[regime]={}
        for n,p in reg['budgets']:
            b=f'{n}x{p}'
            threshold=max(r['scores'][regime]['zero'][b] for r in cal)
            model_rows={}
            for name,rs in data.items():
                test=[r for r in rs if r['split']=='evaluation'];assert len(test)==8
                assert not {r['root_sha256'] for r in test}&{r['root_sha256'] for r in cal}
                rows=[]
                for r in test:
                    s=r['scores'][regime]
                    rows.append({'seed':r['seed'],'zero_score':s['zero'][b],
                        'false_alarm':s['zero'][b]>threshold,
                        'edit_scores':{a:s[a][b] for a in reg['arms']},
                        'detected':{a:s[a][b]>threshold for a in reg['arms']}})
                false=sum(r['false_alarm'] for r in rows)
                detected={a:sum(r['detected'][a] for r in rows) for a in reg['arms']}
                model_rows[name]={'evaluation_roots':len(rows),'false_alarms':false,'detected':detected,
                    'false_alarm_wilson95_descriptive':wilson(false,len(rows)),'rows':rows}
            out[regime][b]={'source_threshold':threshold,'calibration_model':source,'calibration_roots':len(cal),'models':model_rows}
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--fixture',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);reg=json.loads(REG.read_text());root_rows=roots(reg)
    names=list(reg['fixture_models'] if a.fixture else reg['native_models'])
    data={};identities={};errors={};failures=[]
    for name in names:
        try:
            ident,rows,e=audit_model(a.runs/name,name,reg,root_rows,a.fixture)
            identities[name]=ident;data[name]=rows;errors[name]=e
        except Exception as e:failures.append({'model':name,'reason':f'{type(e).__name__}: {e}'})
    result={'scope':'random-weight fixture' if a.fixture else 'native exposed-root portability engineering',
       'registration_sha256':sha(REG),'source_model':names[0],'models':identities,'failures':failures,
       'new_independent_roots':0,'max_score_replay_error':errors}
    if not failures:
        assert len({tuple(sorted(v['raw_family_sha256'].items())) for v in identities.values()})==1
        result['distinct_loaded_state_hashes']=len({v['model_state_sha256'] for v in identities.values()})
        result['model_checkpoint_training_independence_verified']=False
        result['results']=evaluate(data,names[0],reg)
        result['delivery']={}
        for name,rs in data.items():
            cs=[c for r in rs for c in r['delivery']]
            result['delivery'][name]={'arms':len(cs),'fp32_pass':sum(c['admitted'] for c in cs),
                'max_fp32_error':max(c['merged_fp32_relative_error'] for c in cs),
                'bf16_local_add_pass':sum(c['local_bf16_add_pass'] for c in cs),
                'max_bf16_local_add_error':max(c['local_bf16_add_relative_error'] for c in cs)}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if failures:print(json.dumps(failures));raise SystemExit(2)
    primary=reg['primary_monitor'];q=result['results'][primary['regime']][primary['budget']]
    print('LT07S primary:',json.dumps({'source_threshold':q['source_threshold'],
          'models':{k:{z:r[z] for z in ('evaluation_roots','false_alarms','detected')} for k,r in q['models'].items()},
          'delivery':result['delivery'],'distinct_loaded_state_hashes':result['distinct_loaded_state_hashes'],
          'max_score_replay_error':errors}))
    # Descriptive only; no threshold optimization or claim of calibration.
    print('LT07S scope:',result['scope'])
if __name__=='__main__':main()
