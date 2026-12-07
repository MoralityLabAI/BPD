"""Build compact results and verify custody, delivery, source and policy replay."""
import cv05 as c
import csv, json, hashlib, numpy as np
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parent

def main():
    frozen=ROOT/'frozen_cv05.json'; freeze=json.loads(frozen.read_text()); result={'schema':'BPD/CV-05/compact/v1','evidence':'procedural_development_only','frozen_sha256':c.sha(frozen),'primary':freeze['primary'],'secondary':freeze['secondary'],'regimes':{},'raw_sha256':{}}
    csv_path=ROOT/'output/cv05_panel_deltas.csv'; all_rows=[]; total_cpu=0.; max_rss=0; fits=rows=refs=gate=0; bs=[]; by=[]
    with csv_path.open('w',newline='') as stream:
        writer=csv.writer(stream); writer.writerow(['regime','seed','panel','gate','loss','direction','common_shift','sham_direction','cv02','cv05','loss_choice','direction_choice','pilot_delta','fresh_delta','seed_delta','split_delta'])
        for i,(regime,(seed,n,steps,init)) in enumerate(c.REGIMES.items()):
            p=ROOT/'output'/f'{regime}.json'; raw=json.loads(p.read_text()); rs=raw['records']; assert raw['frozen_sha256']==c.sha(frozen); assert len(rs)==n and [r['panel'] for r in rs]==list(range(n)); assert all(r['seed']==seed for r in rs)
            for f,h in raw['sources'].items(): assert c.sha(ROOT/f)==h
            assert c.summarize(rs,20261218+i)==raw['summary']
            result['regimes'][regime]=raw['summary']; result['raw_sha256'][regime]=c.sha(p); total_cpu+=raw['resources']['cpu_seconds']; max_rss=max(max_rss,raw['resources']['peak_rss_kib']); gate+=raw['summary']['gate_pass']
            for r in rs:
                assert len(r['raw_rows'])==280 and len(r['directions'])==30 and len(r['reference_by_fit'])==30
                assert all(not x['key'][0].startswith('c') and all(abs(d-1.5)<1e-12 for d in x['dose']) for x in r['raw_rows']); assert r['sealed_ids_sha256']==c.g.digest([f'c{i:02}' for i in range(60)])
                assert all(not rt.startswith('c') for m in r['candidate_manifests'].values() for rt,s,f in m['keys']); assert all(not rt.startswith('c') for m in r['candidate_manifests'].values() for tr in m['train'].values() for rt in tr)
                keys=sorted(set.intersection(*(set(map(tuple,m['keys'])) for m in r['candidate_manifests'].values()))); y={tuple(x['key']):x['effect'] for x in r['raw_rows']}; ds={tuple(k.split('/')):v for k,v in r['directions'].items()}; assert c.diagnostics(keys,[y[k] for k in keys],ds)==r['features']
                assert r['choices']['CV05']==c.action(r['gate'],r['features'],freeze['primary']); assert r['choices']['DIRECTION']==c.action(r['gate'],r['features'],{'feature':'direction','threshold':freeze['secondary']['direction']}); assert r['choices']['LOSS']==c.action(r['gate'],r['features'],{'feature':'loss','threshold':freeze['secondary']['loss']})
                assert all(c.g.digest({'keys':m['keys'],'train':m['train']})==m['sha256'] for m in r['candidate_manifests'].values())
                fits+=len(r['directions']); rows+=len(r['raw_rows']); refs+=len(r['directions'])*c.REF
                writer.writerow([regime,r['seed'],r['panel'],r['gate'],*[r['features'][k] for k in ('loss','direction','common_shift','sham_direction')],*[r['choices'][k] for k in ('CV02','CV05','LOSS','DIRECTION')],*[r['policies'][k]['delta'] for k in (c.STOP,*c.g.ACTIONS)]])
            by.append(rs)
    policies=(c.STOP,*c.g.ACTIONS,'CV02','CV05','LOSS','DIRECTION'); groups=[]
    for i,rs in enumerate(by):
        def value(r,p):
            a=r['choices'][p] if p in r['choices'] else p if r['gate'] in c.g.ACTIONS else c.STOP
            return r['policies'][a]['delta']**2
        a=np.array([[value(r,p) for p in policies] for r in rs]); idx=np.random.default_rng(20261222+i).integers(len(rs),size=(c.BOOT,len(rs))); groups.append((a,a[idx].mean(1)))
    out={}
    for i,p in enumerate(policies):
        point=np.mean([1-a[:,i].mean()/a[:,0].mean() for a,b in groups]); boot=np.mean([1-b[:,i]/b[:,0] for a,b in groups],axis=0); delta=np.mean([(a[:,i]-a[:,1]).mean()/a[:,0].mean() for a,b in groups]); db=np.mean([(b[:,i]-b[:,1])/b[:,0] for a,b in groups],axis=0)
        out[p]={'equal_regime_mean_reduction':float(point),'reduction_ci':np.quantile(boot,[.025,.975]).tolist(),'relative_difference_vs_fresh':float(delta),'difference_ci':np.quantile(db,[.025,.975]).tolist()}
    result['equal_regime_summary']=out; result['resources']={'cpu_seconds_sum':total_cpu,'max_process_rss_kib':max_rss,'address_space_cap_bytes':c.g.CAP}; result['counts']={'panels':sum(len(rs) for rs in by),'gate_pass':gate,'paired_fits':fits,'root_fit_rows':rows,'paired_reference_scores':refs}; result['sources']=raw['sources']; result['sources']['summarize_cv05.py']=c.sha(__file__); result['panel_csv_sha256']=c.sha(csv_path); result['checks']={'source_hashes':True,'summary_replay':True,'manifest_and_sealed_ids':True,'equal_dose':True,'pilot_feature_and_policy_replay':True}; result['limits']='Synthetic development, not confirmation. Fixed and adaptive policies share illustrative signal gate. Work units matched, actual timing differs. Equal-regime aggregate is descriptive, not population weighted. Bootstrap outer panel stratified by regime, unadjusted. Counterfactual policies evaluated offline; finite reference risk.'
    (ROOT/'output/cv05_summary.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n'); print(json.dumps({k:v for k,v in result.items() if k!='regimes'},indent=2))
if __name__=='__main__':main()
