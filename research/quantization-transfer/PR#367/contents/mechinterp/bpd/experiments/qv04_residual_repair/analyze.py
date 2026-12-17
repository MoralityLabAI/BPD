"""Score all registered development arms at independent model-root level."""
import csv,json,sys
from pathlib import Path
import numpy as np

p=Path(sys.argv[1] if len(sys.argv)>1 else 'results.json');r=json.loads(p.read_text())['roots'];arms=list(r[0]['arms']);D=[1,2,4,8,16];rng=np.random.default_rng(2604101);idx=rng.integers(len(r),size=(50000,len(r)))
a={k:np.array([z['arms'][k]['correct'] for z in r])/np.array([z['n'] for z in r])[:,None] for k in arms}
def compare(k,b):
    d=a[k][:,-1]-a[b][:,-1];return {'mean':float(d.mean()),'sd':float(d.std(ddof=1)),'ci':np.quantile(d[idx].mean(1),[.025,.975]).tolist(),'signs':[int((d>0).sum()),int((d<0).sum()),int((d==0).sum())]}
for z in r:
    sets=[set(map(tuple,x)) for x in z['splits']];assert sum(map(len,sets))==len(set.union(*sets))==483
    assert z['dose_spread']<2e-6 and z['jvp_error']<2e-5
    assert z['budget']==len(z['rows']) and z['selection'][str(z['budget'])]<=z['selection']['0']
    b=z['arms']['ptq']
    for k,v in z['arms'].items():
        for i,n in enumerate(v['correct']):
            g=np.unpackbits(np.frombuffer(bytes.fromhex(v['bits'][i]),dtype=np.uint8))[:z['n']].astype(bool);h=np.unpackbits(np.frombuffer(bytes.fromhex(b['bits'][i]),dtype=np.uint8))[:z['n']].astype(bool)
            assert int(g.sum())==n and int((g&~h).sum())==v['recovery'][i] and int((~g&h).sum())==v['corruption'][i]
        if k in z['delivery']:assert sum(z['delivery'][k]['moves'])==z['budget']
    assert all(np.allclose(v['row_norms'],z['delivery']['residual']['row_norms'],rtol=2e-6,atol=2e-6) for v in z['delivery'].values())
summary={'roots':len(r),'cases':sum(z['n'] for z in r),'budget':[z['budget'] for z in r],'max_dose_spread':max(z['dose_spread'] for z in r),'max_jvp_error':max(z['jvp_error'] for z in r),'arms':{k:{'depths':a[k].mean(0).tolist(),'mean':float(a[k].mean()),'drift16':float(np.mean([z['arms'][k]['drift'][-1] for z in r])),'recovery16':sum(z['arms'][k]['recovery'][-1] for z in r),'corruption16':sum(z['arms'][k]['corruption'][-1] for z in r)} for k in arms},'contrasts':{k+'-'+b:compare(k,b) for k,b in [('donor','residual'),('residual','ptq'),('nonlinear','ptq'),('nonlinear_donor','nonlinear'),('nonlinear','residual'),('donor','ptq'),('prior_only','residual'),('nonlinear','qat')]}}
Path('summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with open('counts.csv','w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['seed','n','budget',*arms]);w.writerows([[z['seed'],z['n'],z['budget'],*['/'.join(map(str,z['arms'][k]['correct'])) for k in arms]] for z in r])
with open('root_audit.csv','w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['seed','budget','dose_norm','dose_spread','jvp_error','selected_rows','selection_ptq_loss','selection_residual_loss','fit_residual_loss','fit_nonlinear_loss','fit_donor_loss','fit_nonlinear_donor_loss']);w.writerows([[z['seed'],z['budget'],z['delivery']['residual']['norm'],z['dose_spread'],z['jvp_error'],'/'.join(map(str,z['rows'])),z['selection']['0'],z['selection'][str(z['budget'])],*[z['cal_fit'][k] for k in ['residual','nonlinear','donor','nonlinear_donor']]] for z in r])
with open('arm_receipts.csv','w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['seed','arm','depth','correct','recovery','corruption','drift','logit_drift','fp_agreement','radius']);w.writerows([[z['seed'],k,d,*[v[m][i] for m in ('correct','recovery','corruption','drift','logit_drift','fp_agreement','radius')]] for z in r for k,v in z['arms'].items() for i,d in enumerate(D)])
pilot=dict(schema_version=1,experiment_id='BPD-QV-04-development',independent_unit='independent model root (init, relabel, partition, fit); shared generator family',alpha='0.05',scientific_min_effect='0.08',target_effect='0.12',measurement_resolution='1/2208',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=60,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(z['seed']),paired_effect=f"{z['arms']['donor']['correct'][-1]-z['arms']['residual']['correct'][-1]}/{z['n']}",sham_effects=[f"{z['arms'][f'sham{i}']['correct'][-1]-z['arms']['residual']['correct'][-1]}/{z['n']}" for i in range(4)]) for z in r])
Path('pilot.json').write_text(json.dumps(pilot,indent=2)+'\n');print(json.dumps(summary,indent=2))
