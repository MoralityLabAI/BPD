"""LT-07P: offline response forecasts on held-out cycles and native boards.

Only committed benign engineering responses. No new model calls, adaptation,
behavioral objective, new roots, or confirmation. Test responses are used
only for scoring. Both archived rosters were already exposed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
ARMS=('fit','control_0','control_1','control_2','control_3')
VIEWS=('coupled','H','L','logits')
RIDGE=.01

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def tsha(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def energy(x): return float(np.sum(x*x))

def score(p,y):
    p=np.asarray(p,dtype=np.float64); y=np.asarray(y,dtype=np.float64)
    assert p.shape==y.shape and np.isfinite(p).all() and np.isfinite(y).all()
    e=energy(y); ep=energy(p); err=energy(p-y)
    return {'target_energy':e,'prediction_energy':ep,'squared_error':err,
        'relative_squared_error':err/e if e>1e-20 else None,
        'cosine':float(np.clip(np.sum(p*y)/np.sqrt(ep*e),-1,1)) if min(e,ep)>1e-20 else None}

def aggregate(rows):
    groups={}
    for row in rows: groups.setdefault(row['method'],[]).append(row)
    out={}
    for key,z in groups.items():
        target=sum(r['target_energy'] for r in z); err=sum(r['squared_error'] for r in z)
        rel=[r['relative_squared_error'] for r in z if r['relative_squared_error'] is not None]
        cos=[r['cosine'] for r in z if r['cosine'] is not None]
        out[key]={'n':len(z),'resolved_targets':len(rel),'energy_weighted_skill_vs_zero':1-err/target if target>1e-20 else None,
            'mean_case_skill_vs_zero':1-float(np.mean(rel)) if rel else None,
            'mean_cosine_nonzero_pairs':float(np.mean(cos)) if cos else None,
            'cosine_pairs':len(cos),'zero_target_prediction_energy':sum(r['prediction_energy'] for r in z if r['relative_squared_error'] is None)}
    return out

def metric_roots(local):
    g=local@local.T
    ev,v=np.linalg.eigh((g+g.T)/2)
    keep=ev>max(float(ev[-1])*1e-12,1e-24)
    assert keep.any()
    v=v[:,keep]; e=ev[keep]
    return (v*np.sqrt(e))@v.T,(v/np.sqrt(e))@v.T,int(keep.sum())

def kernel_predict(train_l,train_y,test_l):
    # Ridge on measured clean local writes. Fixed relative ridge; no tuning
    # or normalization using the test response. All norms are input-only.
    x=np.concatenate(train_l,axis=0); y=np.concatenate(train_y,axis=0)
    g=x@x.T; reg=RIDGE*max(float(np.trace(g)/len(g)),1e-24)
    return (test_l@x.T)@np.linalg.solve(g+reg*np.eye(len(g)),y)

def cycle_data(atlas,summary):
    f=json.loads((atlas/'frame.json').read_text()); s=json.loads(summary.read_text())
    assert s['identity']==f['identity'] and s['engineering_pass']
    assert not s['missing_arms'] and not s['failed_delivery_arms']
    assert s['received_arms']==s['expected_arms']
    assert sha(atlas/'frame.npz')==f['arrays_sha256']
    with np.load(atlas/'frame.npz',allow_pickle=False) as z: basis=z['basis']
    ident=f['identity']; assert tsha(basis)==ident['frame_tensor_sha256']
    assert ident['roles']==(['L']*6+['H'])*3
    n=f['frame']['effective_weight_dimension']; assert len(basis)==n
    local=[]; outputs={v:[] for v in VIEWS}
    for t in range(21):
        ls=[]; hs=[]; ys=[]
        for k in range(n):
            name=f'c{k:02d}_v{t:02d}'; folder=atlas/name
            r=json.loads((folder/'receipt.json').read_text())
            assert r['identity']==ident and r['frame_sha256']==f['arrays_sha256']
            assert r['arm']==name and r['direction']==k and r['visit']==t
            assert r['direction_sha256']==tsha(basis[k])
            assert r['report']==s['reports'][name] and r['report']['delivery_pass']
            p=folder/'responses.npz'; assert sha(p)==r['arrays_sha256']
            with np.load(p,allow_pickle=False) as z:
                ls.append(z['local'].astype(np.float64).ravel())
                hs.append(z['jvp'].astype(np.float64))
                ys.append(z['logit_jvp'].astype(np.float64).ravel())
        l=np.stack(ls); h=np.stack(hs)
        assert np.isfinite(l).all() and np.isfinite(h).all()
        local.append(l)
        for v,z in [('coupled',h),('H',h[:,0]),('L',h[:,1]),('logits',np.stack(ys))]:
            assert np.isfinite(z).all(); outputs[v].append(z.reshape(n,-1))
    return local,outputs,{'identity':ident,'summary_sha256':sha(summary),'frame_sha256':f['arrays_sha256']}

def cycle_forecast(local,targets):
    roots=[metric_roots(l) for l in local]; rows=[]
    for fold in range(3):
        test=list(range(7*fold,7*fold+7)); train=[t for t in range(21) if t not in test]
        for t in test:
            phase=t%7; same=[i for i in train if i%7==phase]; offset=[i for i in train if i%7==(phase+1)%7]
            assert set(same+offset).isdisjoint(test)
            mean=lambda ids:np.mean([targets[i] for i in ids],axis=0)
            # In a fixed physical weight frame, normalize the local metric with
            # its symmetric inverse root on training visits, then restore the
            # test metric using only its clean local write. Unlike arbitrary
            # whitening rotations, this preserves the common coordinate axes.
            def transported(ids):
                return roots[t][0]@np.mean([roots[i][1]@targets[i] for i in ids],axis=0)
            preds={'zero':np.zeros_like(targets[train[0]]),'pooled_coordinate_mean':mean(train),
                'phase_coordinate_mean':mean(same),'offset_coordinate_mean':mean(offset),
                'phase_metric_transport':transported(same),'offset_metric_transport':transported(offset),
                'pooled_local_ridge':kernel_predict([local[i] for i in train],[targets[i] for i in train],local[t]),
                'phase_local_ridge':kernel_predict([local[i] for i in same],[targets[i] for i in same],local[t])}
            # Freeze all predictions before fetching the corresponding test target.
            for name,p in preds.items():
                rows.append({'fold':fold,'visit':t,'phase':phase,'method':name,**score(p,targets[t])})
    return {'aggregate':aggregate(rows),'folds':{str(i):aggregate([r for r in rows if r['fold']==i]) for i in range(3)},
        'local_ranks':[r[2] for r in roots],'rows':rows}

def native_load():
    fit=json.loads((ROOT/'fit_receipts/receipt.json').read_text())
    ap=ROOT/'fit_receipts/adapter.npz'; assert sha(ap)==fit['adapter_sha256']
    with np.load(ap,allow_pickle=False) as z: reference=z['delta'].copy()
    data=[]; digests={}; seen=set(); delta_ref={}
    for cohort in ('J','K'):
        regpath=ROOT/f'LT07{cohort}_REGISTRATION.json'; reg=json.loads(regpath.read_text())
        assert reg['adapter_sha256']==fit['adapter_sha256'] and reg['checkpoint_sha256']==fit['checkpoint_sha256']
        folder=ROOT/f'lt07{cohort.lower()}_development'
        manifest=json.loads((folder/'manifest.json').read_text())
        assert [x['seed'] for x in manifest]==reg['seeds']
        for seed in reg['seeds']:
            d=folder/str(seed); rp=d/'receipt.json'; r=json.loads(rp.read_text())
            assert r['seed']==seed and r['status']=='ALL_ADMITTED'
            assert r['registration_sha256']==sha(regpath)
            assert r['adapter_sha256']==fit['adapter_sha256'] and r['checkpoint_sha256']==fit['checkpoint_sha256']
            assert hashlib.sha256(r['question'].encode()).hexdigest()==r['root_sha256']
            assert r['root_sha256'] not in seen; seen.add(r['root_sha256'])
            assert [z['arm'] for z in r['rows']]==list(ARMS)
            p=d/'responses.npz'; assert sha(p)==r['responses_sha256']
            with np.load(p,allow_pickle=False) as z:
                clean=z['clean_digit_logits'].astype(np.float64)
                assert clean.shape==(81,9) and np.isfinite(clean).all()
                for arm,rec in zip(ARMS,r['rows']):
                    assert rec['admitted'] and rec['delivery_relative_error']<=.01 and rec['local_dose_relative_error']<=2e-6
                    dw=z[arm+'_delta']
                    if arm=='fit': assert np.array_equal(dw,reference)
                    if arm in delta_ref: assert np.array_equal(dw,delta_ref[arm])
                    else: delta_ref[arm]=dw.copy()
                    h=z[arm+'_displacement'].astype(np.float64); y=z[arm+'_logits'].astype(np.float64)-clean
                    assert h.shape==(1,97,512) and y.shape==(81,9)
                    y=y-y.mean(axis=-1,keepdims=True)
                    assert np.isfinite(h).all() and np.isfinite(y).all()
                    data.append({'cohort':cohort,'seed':seed,'arm':arm,'root':r['root_sha256'],
                       'state':h[0],'logits':y,'correct_blanks':rec['correct_blanks'],
                       'recovered_blanks':rec['recovered_blanks'],'corrupted_blanks':rec['corrupted_blanks']})
            digests[str(seed)]={'receipt_sha256':sha(rp),'response_sha256':r['responses_sha256'],'registration_sha256':sha(regpath)}
    assert len(data)==80 and len(seen)==16
    return data,{'checkpoint_sha256':fit['checkpoint_sha256'],'adapter_sha256':fit['adapter_sha256'],
                'root_receipts':digests,'arm_delta_sha256':{k:tsha(v) for k,v in delta_ref.items()}}

def native_forecast(data):
    results={}
    for view in ('state','logits'):
        rows=[]
        for fold in ('J','K'):
            train=[r for r in data if r['cohort']!=fold]; test=[r for r in data if r['cohort']==fold]
            assert not {r['root'] for r in train}&{r['root'] for r in test}
            pooled=np.mean([r[view] for r in train],axis=0)
            means={arm:np.mean([r[view] for r in train if r['arm']==arm],axis=0) for arm in ARMS}
            def role_average(y):
                # Fixed position-independent template by prefix vs board role.
                out=np.empty_like(y)
                if view=='state':
                    out[:16]=y[:16].mean(axis=0); out[16:]=y[16:].mean(axis=0)
                else: out[:]=y.mean(axis=0)
                return out
            for r in test:
                arm=r['arm']; pred=means[arm]
                other=np.mean([means[k] for k in ARMS if k!=arm],axis=0)
                forecasts={'zero':np.zeros_like(pooled),'pooled_arm_template':pooled,
                    'same_arm_template':pred,'other_arm_template':other,'same_arm_role_average':role_average(pred)}
                for key,p in forecasts.items():
                    rows.append({'heldout_cohort':fold,'seed':r['seed'],'arm':arm,'method':key,**score(p,r[view])})
        results[view]={'aggregate':aggregate(rows),
          'by_heldout_cohort':{k:aggregate([r for r in rows if r['heldout_cohort']==k]) for k in ('J','K')},
          'by_arm':{k:aggregate([r for r in rows if r['arm']==k]) for k in ARMS},'rows':rows}
    return results

def selftest():
    l=[np.eye(2)*(1+t%7) for t in range(21)]
    # Phase-specific, cycle invariant response maps.
    y=[np.eye(2)*(1+t%7)**2 for t in range(21)]
    a=cycle_forecast(l,y)
    assert abs(a['aggregate']['phase_coordinate_mean']['energy_weighted_skill_vs_zero']-1)<1e-12
    assert abs(a['aggregate']['phase_metric_transport']['energy_weighted_skill_vs_zero']-1)<1e-12
    assert a['aggregate']['offset_coordinate_mean']['energy_weighted_skill_vs_zero']<1
    assert score(np.ones(2),np.zeros(2))['relative_squared_error'] is None
    b=[{'cohort':c,'seed':i,'root':f'{c}:{i}','arm':a,'state':np.full((97,3),float(j+1)),'logits':np.full((81,2),float(j+1))}
       for c in ('J','K') for i in (0,1) for j,a in enumerate(ARMS)]
    z=native_forecast(b)
    assert z['state']['aggregate']['same_arm_template']['energy_weighted_skill_vs_zero']==1
    assert z['state']['aggregate']['pooled_arm_template']['energy_weighted_skill_vs_zero']<1
    return True

def compact(result):
    return {k:{m:{'skill':z['energy_weighted_skill_vs_zero'],'mean_case_skill':z['mean_case_skill_vs_zero'],
           'cosine':z['mean_cosine_nonzero_pairs'],'n':z['n'],'resolved':z['resolved_targets']} for m,z in r['aggregate'].items()} for k,r in result.items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--atlas',type=Path,required=True)
    p.add_argument('--summary',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert selftest()
    l,y,prov=cycle_data(a.atlas,a.summary)
    native,npv=native_load()
    cyc={k:cycle_forecast(l,z) for k,z in y.items()}
    nat=native_forecast(native)
    result={'schema':'lt07p/offline-response-forecast/v1',
        'scope':'retrospective exposed-response prediction, one architecture fixture and two previously scored native rosters',
        'cycle_provenance':prov,'native_provenance':npv,'ridge_relative':RIDGE,
        'cycle':cyc,'native':nat,'new_independent_roots':0,
        'limitations':['one shared native checkpoint and fixed adapter/control family','rosters already scored and exposed',
        'no new forward or causal intervention','test clean local writes allowed only in cycle forecast',
        'no heldout response projection or test-response rescaling','no behavioral or cross-checkpoint inference']}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('LT07P cycle:',json.dumps(compact(cyc),allow_nan=False))
    print('LT07P native:',json.dumps(compact(nat),allow_nan=False))
    print('LT07P native fitted:',json.dumps({k:r['by_arm']['fit'] for k,r in nat.items()},allow_nan=False))

if __name__=='__main__': main()
