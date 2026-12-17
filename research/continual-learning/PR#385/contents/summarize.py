"""Aggregate completed development shards; never generate confirmation roots."""
import json, math, hashlib, random, statistics
from pathlib import Path
from gym import ARMS, BUDGETS
p=Path(__file__).resolve().parent
files=[p/'run.json',p/'run_tail.json']
shards=[json.loads(f.read_text()) for f in files]
rows=[r for s in shards for r in s['rows']]
assert [r['root'] for r in rows]==list(range(64))
assert len({r['seed'] for r in rows})==64
assert all(r['parameters']==4140 and r['bank_rank']==4 and len(r['tasks'])==12 for r in rows)
assert all(math.isfinite(r['prior_mse']) and r['max_dose_error']<=1e-5*max(1,r['dose']) for r in rows)
for r in rows:
    assert [(t['phase'],t['task']) for t in r['tasks']]==[(i,j) for i in range(3) for j in range(4)]
    for t in r['tasks']:
        assert set(t['scores'])==set(map(str,BUDGETS))
        for b in t['scores'].values():
            assert tuple(b)==ARMS
            assert all(0<=s['correct']<=s['den']==128 and math.isfinite(s['sse']) and s['sse']>=0 for s in b.values())
        assert set(t['adapter'])==({'warm','cold'} if t['task']==0 else set())
        assert all(0<=a['correct']<=a['den']==128 and math.isfinite(a['delta_norm']) and math.isfinite(a['sse']) for a in t['adapter'].values())
    assert r['primary']==[sum(t['scores']['16'][a]['correct'] for t in r['tasks'] if t['phase']==0) for a in ('warm','sham0','sham1','sham2','sham3')]

def agg(vals):
    vals=list(vals)
    return {'correct':sum(v['correct'] for v in vals),'den':sum(v['den'] for v in vals),'sse':sum(v['sse'] for v in vals)}

def report(ph):
    tasks=[t for r in rows for t in r['tasks'] if t['phase']==ph]
    grid={str(b):{a:agg(t['scores'][str(b)][a] for t in tasks) for a in ARMS} for b in BUDGETS}
    reach={}
    for a in ARMS:
        counts={str(b):0 for b in BUDGETS}; counts['unreached']=0
        for t in tasks:
            found=next((str(b) for b in BUDGETS if t['scores'][str(b)][a]['correct']>=116),'unreached')
            counts[found]+=1
        reach[a]=counts
    adapters={a:{'trained':agg(t['adapter'][a] for t in tasks if t['task']==0),'frozen':agg(t['scores']['32'][a] for t in tasks if t['task']==0),'mean_delta':statistics.mean(t['adapter'][a]['delta_norm'] for t in tasks if t['task']==0)} for a in ('warm','cold')}
    return {'phase':ph,'grid':grid,'reach90':reach,'adapter':adapters}
primary=[r['primary'] for r in rows]
effects=[(a[0]-a[1])/512 for a in primary]
g=random.Random(27007); boot=sorted(statistics.mean(g.choices(effects,k=64)) for _ in range(10000))
summary={'schema':'KCCL-07/summary-v1','roots':64,'tasks':768,'parameters':4140,'prior_unique_labels_per_root':4096,'prior_presentations_per_root':131072,'prior_forward_dense_macs_per_root':256*64*(24*48+2*48*48+48*12+12*8),'prior_mse_mean':statistics.mean(r['prior_mse'] for r in rows),'max_dose_error':max(r['max_dose_error'] for r in rows),'mean_dose':statistics.mean(r['dose'] for r in rows),'primary_counts':[sum(a[i] for a in primary) for i in range(5)],'primary_den':32768,'primary_effect':statistics.mean(effects),'positive_roots':sum(e>0 for e in effects),'bootstrap95':[boot[250],boot[9750]],'phases':[report(ph) for ph in range(3)]}
pilot={'schema_version':1,'experiment_id':'KCCL-07','independent_unit':'independently seeded synthetic world and trained neural trunk','alpha':'0.05','scientific_min_effect':'0.08','target_effect':'0.20','measurement_resolution':'1/512','sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':1,'confirm_units_planned':64,'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':True,'pilot':[{'unit_id':f'dev-{i}','paired_effect':f'{a[0]-a[1]}/512','sham_effects':[f'{x-a[1]}/512' for x in a[2:]]} for i,a in enumerate(primary)]}
for n,x in [('summary.json',summary),('pilot.json',pilot),('primary_counts.json',primary)]: (p/n).write_text(json.dumps(x,indent=2)+'\n')
print('KCCL07_LEDGER_PASS', len(rows))
