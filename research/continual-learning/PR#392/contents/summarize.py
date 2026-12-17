"""Audit and aggregate KCCL-09 development receipts. No confirmation generator."""
import csv,json,math,random,statistics as st
from pathlib import Path
from gym import ARMS,MASKS
p=Path(__file__).resolve().parent
shards=['part_0_32.json','part_32_64.json','part_37_64.json']
rows=[r for n in shards for r in json.loads((p/n).read_text())['rows']]
assert [r['root'] for r in rows]==list(range(64))
assert len({r['seed'] for r in rows})==64
assert json.loads((p/'smoke.json').read_text())['rows'][0]==rows[0]
checks=0
def check(cond,msg):
    global checks
    assert cond,msg
    checks+=1
for row in rows:
    check(len(row['records'])==5,'phases')
    check(row['prior']['den']==1024,'prior count')
    for j,rec in enumerate(row['records']):
        check(rec['phase']==j and tuple(rec['arms'])==ARMS,'arm order')
        for name,a in rec['arms'].items():
            check(a['old_den']==(8+4*j)*128 and a['new']['den']==512,'denominators')
            check(a['after']==a['before']-a['corrupt']+a['recover'],'retention ledger')
            check(0<=a['before']<=a['old_den'] and 0<=a['after']<=a['old_den'],'bounds')
            check(0<=a['corrupt']<=a['before'] and 0<=a['recover']<=a['old_den']-a['before'],'corrupt/recover bounds')
            check(0<=a['new']['correct']<=512 and 0<=a['tasks90']<=4 and math.isfinite(a['guard']) and math.isfinite(a['new']['mse']),'new metrics')
            check(a['trigger']==(a['guard']>.08)==row['guard_flags'][name][j],'trigger parity')
            if a['mask'] is not None: check(tuple(a['mask']) in MASKS and a['trigger'],'mask cardinality')
    pr=row['primary']; a=row['records'][1]['arms']['functional']
    check(pr['old_den']==1536 and pr['new_den']==512 and len(pr['counts'])==6,'primary dimensions')
    check(pr['counts'][0]==[a['after'],a['new']['correct']],'primary candidate parity')
    check(pr['dose_sq']==(2 if a['trigger'] else 0),'primary dose')
    if a['trigger']:
        check(len(pr['masks'])==6 and all(tuple(m) in MASKS for m in pr['masks']),'matched gate dose')
        check(len(pr['objective'])==28 and tuple(pr['masks'][0])==MASKS[min(range(28),key=lambda i:pr['objective'][i])],'projection argmin')
    else: check(all(c==pr['counts'][0] for c in pr['counts']),'ITT tie')
    check(all(0<=c[0]<=1536 and 0<=c[1]<=512 for c in pr['counts']),'primary bounds')

primary=[[c[0]+3*c[1] for c in r['primary']['counts']] for r in rows]
pilot=dict(schema_version=1,experiment_id='KCCL-09',independent_unit='independently seeded synthetic world and fitted component bank',alpha='0.05',scientific_min_effect='0.08',target_effect='0.20',measurement_resolution='1/3072',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=f'dev-{i}',paired_effect=f'{a[0]-a[1]}/3072',sham_effects=[f'{v-a[1]}/3072' for v in a[2:5]]) for i,a in enumerate(primary)])

def contrast(a,b):
    d=[(r[a]-r[b])/3072 for r in primary]; g=random.Random(29009)
    boot=sorted(st.mean(g.choices(d,k=64)) for _ in range(10000))
    return dict(mean=st.mean(d),sd=st.stdev(d),positive=sum(v>0 for v in d),tied=sum(v==0 for v in d),negative=sum(v<0 for v in d),bootstrap95=[boot[250],boot[9750]])
phases=[]
for j in range(5):
    q={'phase':j,'arms':{}}
    for name in ARMS:
        a=[r['records'][j]['arms'][name] for r in rows]
        q['arms'][name]={k:sum(v[k] for v in a) for k in ('trigger','before','after','old_den','corrupt','recover','tasks90')}
        q['arms'][name].update(new_correct=sum(v['new']['correct'] for v in a),new_den=sum(v['new']['den'] for v in a),mean_new_mse=st.mean(v['new']['mse'] for v in a),mean_guard=st.mean(v['guard'] for v in a))
    for name in ('raw','oracle'):
        a=[r['records'][j][name] for r in rows];q[name]=dict(correct=sum(v['correct'] for v in a),den=sum(v['den'] for v in a),mean_mse=st.mean(v['mse'] for v in a))
    phases.append(q)
func=[q['arms']['functional'] for q in phases]
newacc=sum(q['new_correct'] for q in func[:3])/sum(q['new_den'] for q in func[:3])
retloss=(func[1]['before']-func[1]['after'])/func[1]['old_den']
summary=dict(schema='KCCL-09/summary-v1',roots=64,prior_correct=sum(r['prior']['correct'] for r in rows),prior_den=65536,ledger_checks=checks,phases=phases,primary=dict(arms=['functional','sham0','sham1','sham2','sham3','magnitude'],weighted_counts=[sum(a[i] for a in primary) for i in range(6)],den=64*3072,old_new_counts=[[sum(r['primary']['counts'][i][j] for r in rows) for j in range(2)] for i in range(6)],triggered=sum(r['primary']['dose_sq']==2 for r in rows),vs_sham0=contrast(0,1),vs_magnitude=contrast(0,5),worst_sham=max(abs(a[i]-a[1])/3072 for a in primary for i in range(2,5))),gates=dict(feasible_new_accuracy=newacc,feasible_new_pass=newacc>=.90,first_expansion_old_accuracy_loss=retloss,retention_pass=retloss<=.01),cost=dict(prior_unique_scalar_labels=2048,prior_scalar_presentations=384*64*8,stream_unique_scalar_labels=5*128*4,persistent_factor_bytes=2*12*6*4,final_head_bytes=6*28*8,temporary_factor_bytes=2*12*2*4,triggered_training_scalar_presentations_per_update=160*64*4,mean_triggers={name:sum(q['arms'][name]['trigger'] for q in phases)/64 for name in ARMS}))
for name,obj in [('summary.json',summary),('pilot.json',pilot),('primary_counts.json',primary)]: (p/name).write_text(json.dumps(obj,indent=2)+'\n')
print('KCCL09_LEDGER_PASS',checks,'checks')
print('primary',summary['primary']);print('gates',summary['gates']);print('cost',summary['cost'])
