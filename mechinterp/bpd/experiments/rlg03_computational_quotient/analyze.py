"""Rebuild strict EvalMath inputs, descriptive effects, and integer root receipts."""
import json,sys,subprocess,statistics,csv
from pathlib import Path
from fractions import Fraction as F
import numpy as np

def process(task):
    j=json.loads(Path(task+'.json').read_text()); a=json.loads(Path('audit_'+task+'.json').read_text()); rs=j['roots']; n=len(rs); i=j['depths'].index(64); rows=[]; train=[]; effect=[]; shams=[]; counts=[]
    for r,s in zip(rs,a['roots']):
        assert r['seed']==s['seed']; e=r['n']; d=r['edits']; assert r['max_head_error']==0
        net=lambda name:F(d[name][i-1][0]-d[name][i-1][1],e)
        sham1=(net('random1+')+net('random1-'))/2; sham2=(net('random2+')+net('random2-'))/2
        x=net('target')-(sham1+sham2)/2; z=sham1-sham2
        rows.append(dict(unit_id=str(r['seed']),paired_effect=str(x),sham_effects=[str(z)])); effect.append(float(x)); shams.append(float(z)); train.append((r['arms']['transition']['counts'][i]-r['arms']['direct']['counts'][i])/e)
        for arm,v in r['arms'].items(): counts.append([task,r['seed'],e,'train',arm,','.join(map(str,v['counts']))])
        counts.append([task,r['seed'],e,'oracle','oracle',','.join(map(str,r['oracle']))])
        for name,v in d.items(): counts.append([task,r['seed'],e,'edit',name,';'.join(','.join(map(str,z)) for z in v)])
        for arm,ms in s['projections'].items():
            for mode,v in ms.items(): counts.append([task,r['seed'],e,'projection',arm+'_'+mode,','.join(map(str,v['counts']))])
    spec=dict(schema_version=1,experiment_id='BPD-RLG-03-'+task+'-state-edit',independent_unit='independent teacher/init/data root',alpha='0.05',scientific_min_effect='0.08',target_effect='0.20',measurement_resolution=str(F(1,4*rs[0]['n'])),sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=24,confirm_units_planned=64,pilot=rows,pilot_from_development_only=True,heldout_sealed=False,units_independent=True)
    Path('pilot_'+task+'.json').write_text(json.dumps(spec,indent=2)+'\n'); rc=subprocess.call([sys.executable,'preflight.py','--pilot','pilot_'+task+'.json','--report','--strict','--out','preflight_'+task+'.json']); assert rc==2
    pf=json.loads(Path('preflight_'+task+'.json').read_text()); print(task,'preflight',pf['verdict'],pf['reasons'])
    rng=np.random.default_rng(41); ids=rng.integers(0,n,(10000,n))
    for label,vals in [('training',train),('causal',effect)]:
        v=np.array(vals); print(label,'mean pp',100*v.mean(),'descriptive bootstrap interval',100*np.quantile(v[ids].mean(1),[.025,.975]),'root W/L/T',sum(v>0),sum(v<0),sum(v==0))
    print('worst sham pp',100*max(map(abs,shams)))
    print('max dose error',max(r['max_dose_error'] for r in rs),'max head error',max(r['max_head_error'] for r in rs))
    return counts
if __name__=='__main__':
    rows=process('rotation')+process('pointer')
    with open('root_counts.tsv','w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['task','seed','n','family','arm','counts']);w.writerows(rows)
    print('root-count rows',len(rows))
