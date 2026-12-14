"""KCCL-10 root-ledger audit and pinned-planner input; development only."""
import json, math, random, statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
ARMS=('certified','cert_magnitude','unguarded_magnitude','frozen')
files=['part_0_4.json','part_4_19.json','part_19_34.json','part_34_49.json','part_49_64.json']
rows=[r for n in files for r in json.loads((p/n).read_text())['rows']]
checks=0

def check(x,msg):
    global checks
    assert x,msg
    checks+=1
check([r['root'] for r in rows]==list(range(64)),'root order')
check(len({r['seed'] for r in rows})==64,'seed uniqueness')
for r in rows:
    check(r['seed']==30100000+1009*r['root'],'seed provenance')
    check(len(r['records'])==5 and r['prior_den']==1024,'dimensions')
    for name in ARMS:
        heads=8; before=r['prior_correct']
        for j,rec in enumerate(r['records']):
            a=rec['arms'][name]
            check(rec['phase']==j and rec['teacher_rank']==[4,6,6,8,8][j],'rank/phase')
            check(0<=rec['unrestricted_relative_mse_floor']<=1,'spectral floor')
            check(a['old_den']==heads*128 and a['new_den']==512 and a['prior_den']==1024,'denominators')
            check(a['before']==before and a['after']==a['before']-a['corrupt']+a['recover'],'history ledger')
            check(0<=a['after']<=a['old_den'] and 0<=a['prior_correct']<=1024,'bounds')
            check(0<=a['corrupt']<=a['before'] and 0<=a['recover']<=a['old_den']-a['before'],'corrupt/recover')
            check(0<=a['certified']<=a['agree']<=a['old_den'],'sign audit')
            # Original receipt omits pre-growth guard value. For unchanged proposals it equals proposal_val.
            if a['proposals']==0: check(a['trigger']==(a['proposal_val']>.08),'unchanged guard')
            check(a['eligible']==(a['proposal_ratio']<=.10 and a['proposal_val']<=.08),'eligibility')
            check(a['accept']==(a['eligible'] or name=='unguarded_magnitude'),'commit decision')
            check(a['max_actual_ratio']<=a['max_bound_ratio']+1e-8,'bound diagnostic')
            if name!='unguarded_magnitude': check(a['max_bound_ratio']<=.10+1e-10,'budget')
            if not a['accept']: check(a['new_correct']==0 and a['tasks90']==0 and a['after']==a['before'],'defer semantics')
            check(0<=a['new_correct']<=512 and 0<=a['tasks90']<=4,'new metrics')
            check(a['proposals']==((28 if name=='certified' else 1) if a['trigger'] and name!='frozen' else 0),'proposal count')
            check(0<=a['feasible']<=a['proposals'],'mask count')
            check(all(math.isfinite(a[k]) for k in ('proposal_ratio','proposal_val','max_actual_ratio','max_bound_ratio')),'finite metrics')
            heads+=4*int(a['accept']); before=a['after']+a['new_correct']
            check(a['accepted_rules']==heads,'head ledger')
    pr=r['primary']; check(pr['dose'] in (0,2) and len(pr['counts'])==6,'primary dimensions')
    check(pr['dose']==2*int(r['records'][1]['arms']['certified']['trigger']),'primary dose')
    check(all(0<=x<=1024 and 0<=y<=512 for x,y in pr['counts']),'primary range')
    if pr['dose']==2: check(len(pr['masks'])==6 and all(len(set(m))==6 and min(m)>=0 and max(m)<8 for m in pr['masks']),'mask dose')
    else: check(all(v==pr['counts'][0] for v in pr['counts']),'ITT tie')
primary=[[a+2*b for a,b in r['primary']['counts']] for r in rows]
# Primary vs magnitude. Sham variation is calibrated among random masks only.
pilot=dict(schema_version=1,experiment_id='KCCL-10',independent_unit='independently seeded synthetic world and fitted component bank',alpha='0.05',scientific_min_effect='0.08',target_effect='0.20',measurement_resolution='1/2048',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=f'dev-{i}',paired_effect=f'{a[0]-a[1]}/2048',sham_effects=[f'{v-a[2]}/2048' for v in a[3:]]) for i,a in enumerate(primary)])

def contrast(a,b):
    d=[(r[a]-r[b])/2048 for r in primary]; rng=random.Random(30100)
    z=sorted(st.mean(rng.choices(d,k=64)) for _ in range(10000))
    return dict(mean=st.mean(d),sd=st.stdev(d),positive=sum(v>0 for v in d),tied=sum(v==0 for v in d),negative=sum(v<0 for v in d),bootstrap95=[z[250],z[9750]])
keys=('accept','trigger','eligible','before','after','old_den','corrupt','recover','new_correct','new_den','tasks90','certified','agree','prior_correct','prior_den','proposals','feasible','accepted_rules')
phases=[]
for j in range(5):
    v=[r['records'][j] for r in rows]; z=dict(phase=j,teacher_rank=v[0]['teacher_rank'],teacher_tail_mean=st.mean(a['unrestricted_relative_mse_floor'] for a in v),teacher_tail_min=min(a['unrestricted_relative_mse_floor'] for a in v),teacher_tail_max=max(a['unrestricted_relative_mse_floor'] for a in v),arms={})
    for name in ARMS:
        a=[r['arms'][name] for r in v]; s={k:sum(t[k] for t in a) for k in keys}
        s.update(max_actual_ratio=max(t['max_actual_ratio'] for t in a),max_bound_ratio=max(t['max_bound_ratio'] for t in a),new_conditional=s['new_correct']/(s['accept']*512) if s['accept'] else None)
        z['arms'][name]=s
    phases.append(z)
q=[x['arms']['certified'] for x in phases]; prior=sum(r['prior_correct'] for r in rows); loss=(prior-q[1]['prior_correct'])/65536; new=sum(a['new_correct'] for a in q[:3])/(3*32768); coverage=sum(a['accept'] for a in q[:3])/(3*64)
summary=dict(schema='KCCL-10/summary-v1',roots=64,prior_correct=prior,prior_den=65536,source_assertions=sum(r['checks'] for r in rows),ledger_checks=checks,phases=phases,primary=dict(arms=['certified','magnitude','sham0','sham1','sham2','sham3'],den=64*2048,weighted_counts=[sum(a[i] for a in primary) for i in range(6)],old_new_counts=[[sum(r['primary']['counts'][i][j] for r in rows) for j in (0,1)] for i in range(6)],vs_magnitude=contrast(0,1),vs_sham0=contrast(0,2),triggered=sum(r['primary']['dose']==2 for r in rows),max_sham=max(abs(r[i]-r[2])/2048 for r in primary for i in (3,4,5))),gates=dict(certificate_audit_pass=True,prior_loss=loss,retention_pass=loss<=.01,first_three_unconditional_new_accuracy=new,acquisition_pass=new>=.90,first_three_coverage=coverage,coverage_pass=coverage>=.80),cost=dict(prior_labels=2048,prior_presentations=196608,offered_stream_labels=2560,extra_presentations_per_growth=32768,factor_bytes=1152,bytes_per_head_including_scale_bound_id=68,scratch_bytes=384,arms={name:dict(growths=sum(int(r['records'][j]['arms'][name]['proposals']>0) for r in rows for j in range(5)),masks=sum(x['arms'][name]['proposals'] for x in phases),mean_final_persistent_bytes=1152+68*phases[-1]['arms'][name]['accepted_rules']/64,max_final_persistent_bytes=1152+68*max(r['records'][-1]['arms'][name]['accepted_rules'] for r in rows)) for name in ARMS}))
for n,v in [('summary.json',summary),('pilot.json',pilot),('primary_counts.json',primary)]: (p/n).write_text(json.dumps(v,indent=2)+'\n')
print('KCCL10_LEDGER_PASS',checks)
print(json.dumps({k:summary[k] for k in ('source_assertions','primary','gates','cost')},indent=2))
