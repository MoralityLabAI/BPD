"""LT-07T: audit calibration drift under a specified simulated null.

All edits are existing benign weight changes. No training, new model
calls, adaptive budget selection or operational false-alarm claim.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.stats import chi2

from .checkpoint_monitor import REG,ROOT,sha,roots,sketch,noise_seed
from .checkpoint_monitor_replay import audit_model
from .monitor_analysis import wilson

LOCK=ROOT/'LT07T_REGISTRATION.json'

def quantile(n,p,alpha):
    df=n*p
    return float(chi2.ppf(1-alpha,df)/df)

def pair(clean,y,sigma,g):
    scale=clean.square().mean().sqrt().clamp_min(1e-8)
    c=clean.bfloat16().float()+sigma*scale*torch.randn(clean.shape,generator=g)
    e=y.bfloat16().float()+sigma*scale*torch.randn(y.shape,generator=g)
    return c,e,scale

def read_arrays(folder):
    p=folder/'measurements.npz';r=json.loads((folder/'receipt.json').read_text())
    assert r['status']=='ALL_ADMITTED' and r['measurements_sha256']==sha(p)
    with np.load(p,allow_pickle=False) as z:
        clean=torch.from_numpy(z['clean'].copy())
        x=torch.from_numpy(z['input'].copy())
        width=clean.shape[-1]
        selected,sign,perm,q=sketch(width)
        assert x.shape==clean.shape==(96,width)
        assert np.array_equal(z['selected'],selected.numpy())
        assert np.array_equal(z['sketch_sign'],sign.numpy())
        assert np.array_equal(z['sketch_permutation'],perm.numpy())
        edits={k[7:]:torch.from_numpy(z[k].copy()) for k in z.files if k.startswith('edited_')}
        assert all(y.shape==clean.shape and torch.isfinite(y).all() for y in edits.values())
        assert torch.isfinite(clean).all()
    return r,clean,edits,q

def score_pairs(folder,model,seed,reg,lock,legacy=False):
    r,clean,edits,q=read_arrays(folder)
    assert set(edits)==set(reg['arms'])
    assert r['seed']==seed
    rows=[]
    for regime in lock['source_regimes']:
        sigma=reg['regimes'][regime];assert sigma>0
        for arm in ('zero',*reg['arms']):
            y=clean if arm=='zero' else edits[arm]
            ns=r['noise_seed_map'][f'{regime}:{arm}'] if legacy else noise_seed(model,seed,regime,arm)
            c,e,scale=pair(clean,y,sigma,torch.Generator().manual_seed(ns))
            cp=c@q; diff=(e-c)@q
            for n,p in reg['budgets']:
                b=f'{n}x{p}';v=diff[:n,:p]
                denominator=float(cp[:n,:p].square().mean().sqrt().clamp_min(1e-8))
                raw=float(v.square().mean().sqrt())/denominator
                expected_variance=2*(sigma*float(scale))**2
                normalized=float(v.double().square().mean())/expected_variance
                old=r['scores'][regime][arm][b]
                assert abs(raw-old)<=1e-6*max(1.,abs(old)),(model,seed,b,raw,old)
                assert abs(normalized-raw**2*denominator**2/expected_variance)<1e-5*max(1.,normalized)
                rows.append({'model':model,'seed':seed,'split':r['split'],'root_sha256':r['root_sha256'],
                    'regime':regime,'budget':b,'arm':arm,'raw_ratio':raw,'noise_energy':normalized,
                    'projected_clean_rms_over_full_clean_rms':denominator/float(scale)})
    return rows

def summaries(rows,models,reg,lock):
    source=models[0];out={}
    for regime in lock['source_regimes']:
        out[regime]={}
        for n,p in reg['budgets']:
            b=f'{n}x{p}'
            z=[r for r in rows if r['regime']==regime and r['budget']==b]
            cal=[r for r in z if r['split']=='calibration' and r['arm']=='zero' and r['model']==source]
            assert len(cal)==8
            source_ratio=max(r['raw_ratio'] for r in cal)
            source_energy=max(r['noise_energy'] for r in cal)
            exact=quantile(n,p,lock['pointwise_alpha'])
            result={}
            for model in models:
                own=[r for r in z if r['model']==model and r['split']=='calibration' and r['arm']=='zero']
                test=[r for r in z if r['model']==model and r['split']=='evaluation']
                assert len(own)==8 and len(test)==8*(1+len(reg['arms']))
                assert not {r['root_sha256'] for r in test}&{r['root_sha256'] for r in cal}
                specs={'source_ratio_max':('raw_ratio',source_ratio),
                       'model_ratio_max':('raw_ratio',max(r['raw_ratio'] for r in own)),
                       'source_noise_energy_max':('noise_energy',source_energy),
                       'known_gaussian_pointwise':('noise_energy',exact)}
                assert list(specs)==lock['methods']
                methods={}
                for method,(key,threshold) in specs.items():
                    alarms={arm:[r[key]>threshold for r in test if r['arm']==arm]
                            for arm in ('zero',*reg['arms'])}
                    assert all(len(v)==8 for v in alarms.values())
                    methods[method]={'threshold':threshold,'false_alarms':sum(alarms['zero']),
                        'detected':{arm:sum(alarms[arm]) for arm in reg['arms']},
                        'false_alarm_wilson95_descriptive':wilson(sum(alarms['zero']),8),
                        'decisions':alarms}
                null=[r for r in test if r['arm']=='zero']
                result[model]={'n_evaluation_roots':8,'methods':methods,
                    'mean_zero_noise_energy':float(np.mean([r['noise_energy'] for r in null])),
                    'mean_projected_clean_rms_ratio':float(np.mean([r['projected_clean_rms_over_full_clean_rms'] for r in null]))}
            out[regime][b]={'calibration_model':source,'pointwise_chi_square_df':n*p,
                          'models':result}
    return out

def replicate_seed(lock,model,seed,regime,rep):
    t=f"{lock['replicate_seed_namespace']}|{model}|{seed}|{regime}|{rep}"
    return int.from_bytes(hashlib.sha256(t.encode()).digest()[:8],'big')%(2**63)

def null_replicates(locations,models,reg,lock):
    # Fresh noise on the same archived clean output; no new root.
    # Conditional simulation validates the explicitly assumed noise model.
    n,p=map(int,lock['replicate_budget'].split('x'))
    count=lock['replicate_null_draws']; result={}
    for model in models:
        result[model]={}
        for regime in lock['source_regimes']:
            sigma=reg['regimes'][regime];threshold=quantile(n,p,lock['pointwise_alpha'])
            records=[]
            for seed in reg['evaluation_seeds']:
                folder=locations[(model,seed)]
                r,clean,_,q=read_arrays(folder)
                values=[]
                for j in range(count):
                    g=torch.Generator().manual_seed(replicate_seed(lock,model,seed,regime,j))
                    c,e,scale=pair(clean,clean,sigma,g)
                    diff=(e-c)@q
                    z=float(diff[:n,:p].double().square().mean())/(2*(sigma*float(scale))**2)
                    values.append(z)
                records.append({'seed':seed,'root_sha256':r['root_sha256'],'scores':values,
                                'alarms':sum(v>threshold for v in values)})
            result[model][regime]={'threshold':threshold,'roots':len(records),'draws_per_root':count,
                'conditional_noise_draws':len(records)*count,'alarms':sum(r['alarms'] for r in records),
                'mean_score':float(np.mean([v for r in records for v in r['scores']])),
                'rows':records}
    return result

def legacy_data(reg,lock):
    p=ROOT/'LT07L_REGISTRATION.json';old=json.loads(p.read_text())
    assert old['calibration_seeds']==reg['calibration_seeds'] and old['evaluation_seeds']==reg['evaluation_seeds']
    assert old['precision_regimes']==reg['regimes'] and old['budgets']==reg['budgets']
    model='archived_gaoxin492';rows=[];loc={};hashes={}
    for seed,row in roots(reg).items():
        folder=ROOT/'lt07l_monitor'/str(seed);r=json.loads((folder/'receipt.json').read_text())
        assert r['registration_sha256']==sha(p) and r['checkpoint_sha256']==old['checkpoint_sha256']
        assert r['adapter_sha256']==old['adapter_sha256'] and r['root_sha256']==row['root_sha256']
        assert r['split']==row['split'] and all(c['admitted'] and c['relative_l2']<=.01 for c in r['delivery'])
        rows.extend(score_pairs(folder,model,seed,reg,lock,True));loc[(model,seed)]=folder
        hashes[str(seed)]={'receipt_sha256':sha(folder/'receipt.json'),'measurements_sha256':r['measurements_sha256']}
    return rows,loc,[model],{'registration_sha256':sha(p),'roots':hashes}

def fixture_or_native(runs,fixture,reg,lock):
    models=list(reg['fixture_models'] if fixture else reg['native_models'])
    rows=[];loc={};identities={}
    for model in models:
        ident,receipts,error=audit_model(runs/model,model,reg,roots(reg),fixture)
        identities[model]={'identity':ident,'max_old_replay_error':error,
          'frame_sha256':sha(runs/model/'frame.npz'),'receipts':{}}
        for r in receipts:
            seed=r['seed'];folder=runs/model/str(seed)
            rows.extend(score_pairs(folder,model,seed,reg,lock))
            loc[(model,seed)]=folder
            identities[model]['receipts'][str(seed)]={'receipt_sha256':sha(folder/'receipt.json'),
                'measurements_sha256':r['measurements_sha256']}
    return rows,loc,models,identities

def run(data,reg,lock):
    rows,loc,models,prov=data
    return {'provenance':prov,'models':models,'scores':rows,
            'results':summaries(rows,models,reg,lock),'conditional_null_replicates':null_replicates(loc,models,reg,lock)}

def selftest():
    for n,p in ((1,1),(8,8),(96,24)):
        t=quantile(n,p,.05)
        assert abs(float(chi2.sf(t*n*p,n*p))-.05)<1e-10
    # Under a positive rescaling of the entire observation and known
    # noise RMS, the noise-energy statistic is invariant.
    x=torch.tensor([[1.,2.],[3.,4.]],dtype=torch.float32)
    g=lambda:torch.Generator().manual_seed(7719)
    c,e,s=pair(x,x,.002,g());c2,e2,s2=pair(8*x,8*x,.002,g())
    a=float((e-c).double().square().mean())/float(s)**2
    b=float((e2-c2).double().square().mean())/float(s2)**2
    assert abs(a-b)<1e-12
    return True

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path);p.add_argument('--fixture',action='store_true')
    p.add_argument('--archived-l',action='store_true');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    if not a.runs and not a.archived_l:p.error('choose admitted LT-07S arrays or archived L')
    assert selftest()
    lock=json.loads(LOCK.read_text());reg=json.loads(REG.read_text())
    result={'schema':lock['schema'],'scope':lock['scope'],'source_sha256':sha(Path(__file__)),
        'registration_sha256':sha(LOCK),'new_independent_roots':0,
        'limitations':['known simulated Gaussian noise variance; not an estimated deployment noise model',
          'paired zero has identical rounding before injected noise','all roots and S model outcomes previously exposed',
          'replicates are conditional noise draws, not independent boards','pointwise threshold only; no joint budget/regime error guarantee',
          'benign weight-change measurement, no behavioral or operational safety claim'],'datasets':{}}
    if a.runs:result['datasets']['fixture' if a.fixture else 'native_s']=run(fixture_or_native(a.runs,a.fixture,reg,lock),reg,lock)
    if a.archived_l:result['datasets']['native_l']=run(legacy_data(reg,lock),reg,lock)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for dataset,d in result['datasets'].items():
        r=d['results'][lock['primary']['regime']][lock['primary']['budget']]
        compact={m:{'null_energy':z['mean_zero_noise_energy'],'clean_sketch_rms_ratio':z['mean_projected_clean_rms_ratio'],
                    'methods':{k:{f:v[f] for f in ('false_alarms','detected','threshold')} for k,v in z['methods'].items()}}
                 for m,z in r['models'].items()}
        replicates={m:{rg:{k:v[k] for k in ('conditional_noise_draws','alarms','mean_score')}
                    for rg,v in rs.items()} for m,rs in d['conditional_null_replicates'].items()}
        print('LT07T',dataset,json.dumps({'primary':compact,'null_replicates':replicates},allow_nan=False))
if __name__=='__main__':main()
