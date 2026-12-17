"""Aggregate complete root receipts and prepare strict EvalMath planning inputs."""
import gzip,json,pathlib,statistics as st,math
H=pathlib.Path(__file__).resolve().parent
DIMS=[64,128,256,512,1024]
rows=[json.load(gzip.open(H/'roots'/f'{d}_{i}.json.gz','rt')) for d in DIMS for i in range(12)]
assert [r['id'] for r in rows]==[f'sda09-{d}-{i}' for d in DIMS for i in range(12)]
mean=st.mean;summary={};comp=[];writes=tests=0
for r in rows:
 for arms in r['regimes'].values():
  for a,z in arms.items():
   assert len(z['write_losses'])==(2048 if r['d']<=128 else 4096) and len(z['test_losses'])==64
   assert abs(mean(z['test_losses'])-z['nmse'])<1e-12
   assert all(math.isfinite(v) for v in z['write_losses']+z['test_losses'])
   writes+=len(z['write_losses']);tests+=len(z['test_losses'])
   for e in z['events']:assert 0<=e['coverage']<=1 and 0<=e['recall']<=1 and e['discarded']>=0
for d in DIMS:
 rr=[r for r in rows if r['d']==d];out={}
 for g in [*rr[0]['regimes'],'all']:
  out[g]={}
  for a in rr[0]['regimes']['local']:
   zs=[r['regimes'][j][a] for r in rr for j in (r['regimes'] if g=='all' else [g])];ev=[e for z in zs for e in z['events']]
   o={k:mean(z[k] for z in zs) for k in ('nmse','train_ms','regroup_ms','persistent','workspace')}
   o['total_bytes']=o['persistent']+o['workspace']
   if ev:o.update(accept_rate=mean(e['accept'] for e in ev),mean_discarded=mean(e['discarded'] for e in ev),coverage_by_epoch=[mean(z['events'][i]['coverage'] for z in zs) for i in range(7)],final_coverage=mean(z['final_coverage'] for z in zs),final_recall=mean(z['final_recall'] for z in zs))
   out[g][a]=o
 summary[str(d)]=out
for r in rows:
 def s(a):return mean(1/(1+z[a]['nmse']) for z in r['regimes'].values())
 b=s('uniform24');comp.append({'unit_id':r['id'],'paired_effect':str(s('projection12')-b),'sham_effects':[str(s(a)-b) for a in ('sham0','sham1')]})
spec=dict(schema_version=1,experiment_id='SDA-BPD-09',independent_unit='dimension-stratified fresh synthetic root; five nested regimes',alpha='0.05',scientific_min_effect='0.02',target_effect='0.05',measurement_resolution='0',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=comp)
(H/'preflight_input.json').write_text(json.dumps(spec,indent=2)+'\n')
res={'schema':'sda-bpd-09-dev-v1','n_roots':len(rows),'write_losses':writes,'test_losses':tests,'summary':summary,'pilot':comp,'roots':[{'id':r['id'],'d':r['d'],'regimes':{g:{a:{k:v for k,v in z.items() if k not in ('write_losses','test_losses')} for a,z in aa.items()} for g,aa in r['regimes'].items()}} for r in rows]}
(H/'summary.json').write_text(json.dumps(res,separators=(',',':'))+'\n')
print(writes,tests)
for d,out in summary.items():
 print(d, 'mean', {a:round(z['nmse'],6) for a,z in out['all'].items()},'gate accept',out['all']['projection_gate']['accept_rate'])
a=[float(x['paired_effect']) for x in comp];print('primary',mean(a),st.stdev(a),sum(v>0 for v in a),sum(v<0 for v in a),sum(v==0 for v in a))
