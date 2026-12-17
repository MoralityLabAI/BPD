"""Audit and aggregate only the registered KCCL-08 development roots."""
import csv, hashlib, json, math, random, statistics
from pathlib import Path
from gym import BUDGETS, NAMES0, NAMES1
P=Path(__file__).resolve().parent
parts=[(0,4),(4,19),(19,34),(34,49),(49,64)]
rows=[]
for a,b in parts:
    doc=json.loads((P/f'part_{a}_{b}.json').read_text())
    assert [r['root'] for r in doc['rows']]==list(range(a,b))
    rows.extend(doc['rows'])
assert [r['root'] for r in rows]==list(range(64))
assert len({r['seed'] for r in rows})==64
for r in rows:
    assert r['seed']==28008000+1009*r['root']
    assert len(r['fit_mse'])==5 and all(math.isfinite(v) and v>=0 for v in r['fit_mse'])
    assert len(r['digests'])==5 and all(len(s)==64 for s in r['digests'])
    assert r['dose']>=0 and 0<=r['dose_error']<=1e-6*max(1,r['dose'])
    assert [(t['phase'],t['task']) for t in r['tasks']]==[(i,j) for i in range(3) for j in range(4)]
    for t in r['tasks']:
        names=NAMES0 if t['phase']==0 else NAMES1
        assert len(t['scores'])==len(BUDGETS)
        for b in t['scores']:
            assert len(b)==len(names)
            for c,s in b: assert isinstance(c,int) and 0<=c<=128 and math.isfinite(s) and s>=0
    assert r['primary']==[sum(t['scores'][1][i][0] for t in r['tasks'] if t['phase']==1) for i in (0,6,7,8,9)]
    assert len(r['retention'])==4
    for j,(before,arms) in enumerate(r['retention']):
        assert before==r['tasks'][j]['scores'][3][0][0]
        assert len(arms)==10
        for i,(after,corr,rec,err) in enumerate(arms):
            assert 0<=corr<=before and 0<=rec<=128-before and after==before-corr+rec
            assert math.isfinite(err) and err>=0
            if i in (0,4,5,6,7,8,9): assert [after,corr,rec,err]==[before,0,0,0.0]
    assert len(r['cold_task'])==3 and all(0<=c<=128 and math.isfinite(s) for c,s in r['cold_task'])

def phase(ph):
    tasks=[t for r in rows for t in r['tasks'] if t['phase']==ph]; names=NAMES0 if ph==0 else NAMES1
    arms={}
    for i,name in enumerate(names):
        grid={}
        for j,n in enumerate(BUDGETS):
            v=[t['scores'][j][i] for t in tasks]
            grid[str(n)]={'correct':sum(x[0] for x in v),'den':128*len(v),'sse':math.fsum(x[1] for x in v),'fidelity90_tasks':sum(x[0]>=116 for x in v)}
        reach={str(n):0 for n in BUDGETS};reach['unreached']=0
        for t in tasks:
            b=next((str(n) for j,n in enumerate(BUDGETS) if t['scores'][j][i][0]>=116),'unreached');reach[b]+=1
        arms[name]={'grid':grid,'reach90':reach}
    return {'phase':ph,'arms':arms}
phases=[phase(i) for i in range(3)]
ret=[]
for i,name in enumerate(NAMES1[:10]):
    entries=[(b,rs[i]) for r in rows for b,rs in r['retention']]
    ret.append(dict(arm=name,before=sum(b for b,_ in entries),after=sum(a[0] for _,a in entries),corruption=sum(a[1] for _,a in entries),recovery=sum(a[2] for _,a in entries),max_prediction_delta=max(a[3] for _,a in entries),den=len(entries)*128))
primary=[r['primary'] for r in rows]; effects=[(a[0]-a[1])/512 for a in primary]; g=random.Random(28008)
bs=sorted(statistics.mean(g.choices(effects,k=64)) for _ in range(10000))
fit_names=['warm','protected','joint','replay','cold_shift']
fid=sum(phases[i]['arms']['warm' if i==0 else 'protected']['grid']['64']['fidelity90_tasks'] for i in range(3))
summary=dict(schema='KCCL-08/summary-v1',roots=64,tasks=768,primary_counts=[sum(a[i] for a in primary) for i in range(5)],primary_den=32768,mean_effect=statistics.mean(effects),positive_roots=sum(e>0 for e in effects),tied_roots=sum(e==0 for e in effects),bootstrap95=[bs[250],bs[9750]],mean_dose=statistics.mean(r['dose'] for r in rows),max_dose_error=max(r['dose_error'] for r in rows),fit_mse={n:statistics.mean(r['fit_mse'][i] for r in rows) for i,n in enumerate(fit_names)},phases=phases,retention=ret,cold_end_to_end=[dict(phase=j,correct=sum(r['cold_task'][j][0] for r in rows),den=8192,sse=math.fsum(r['cold_task'][j][1] for r in rows)) for j in range(3)],gates={'fidelity90_at_64':fid,'total_tasks':768,'fidelity_pass':fid>=math.ceil(.8*768),'retention_pass':(ret[0]['before']-ret[0]['after'])/ret[0]['den']<=.01},label_ledger={'prior_unique':512*8,'prior_presentations':512*128*8,'expansion_unique':256*6,'expansion_presentations':384*128*6,'replay_extra_presentations':384*128*8,'support_per_task_at_64':64})
pilot=dict(schema_version=1,experiment_id='KCCL-08',independent_unit='independently seeded synthetic world and fitted component bank',alpha='0.05',scientific_min_effect='0.08',target_effect='0.20',measurement_resolution='1/512',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=f'dev-{i}',paired_effect=f'{a[0]-a[1]}/512',sham_effects=[f'{v-a[1]}/512' for v in a[2:]]) for i,a in enumerate(primary)])
for n,v in [('summary.json',summary),('pilot.json',pilot),('primary_counts.json',primary)]: (P/n).write_text(json.dumps(v,indent=2)+'\n')
# Compact full integer and SSE aggregate grid; no manually transcribed decimals.
with (P/'grid.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['phase','arm','labels','correct','den','sse','fidelity90_tasks'])
    for ph in phases:
        for n,a in ph['arms'].items():
            for b,v in a['grid'].items():w.writerow([ph['phase'],n,b,v['correct'],v['den'],format(v['sse'],'.17g'),v['fidelity90_tasks']])
print('KCCL08_LEDGER_PASS',len(rows))
print(json.dumps({k:v for k,v in summary.items() if k!='phases'},indent=2))
for ph in phases:
    print('phase',ph['phase'])
    for n,a in ph['arms'].items():
        print(n,*[round(100*a['grid'][str(b)]['correct']/32768,3) for b in BUDGETS],a['grid']['64']['fidelity90_tasks'],'reach',256-a['reach90']['unreached'])
