"""Validate all 32 development root receipts and reproduce aggregates."""
import gzip,json,pathlib,statistics as st,math
H=pathlib.Path(__file__).resolve().parent; DIMS=(64,256,512,1024)
rows=[json.load(gzip.open(H/'roots'/f'{d}_{i}.json.gz','rt')) for d in DIMS for i in range(8)]
assert [r['id'] for r in rows]==[f'sda10-{d}-{i}' for d in DIMS for i in range(8)]
mean=st.mean;summary={};writes=tests=0
for r in rows:
 n=max(2048,8*r['d'],4096 if r['d']>=256 else 0)
 for arms in r['regimes'].values():
  for a,z in arms.items():
   assert len(z['write_losses'])==n and len(z['test_losses'])==64 and abs(mean(z['test_losses'])-z['mse'])<1e-12
   assert all(math.isfinite(v) for v in z['write_losses']+z['test_losses']);writes+=n;tests+=64
   for e in z['events']:assert e['discarded']>=0 and e['dose_error']>=0 and 0<=e['coverage']<=1
for d in DIMS:
 rr=[r for r in rows if r['d']==d];out={}
 for g in [*rr[0]['regimes'],'all']:
  out[g]={}
  for a in sorted(rr[0]['regimes']['local']):
   zs=[r['regimes'][j][a] for r in rr for j in (r['regimes'] if g=='all' else [g])];ev=[e for z in zs for e in z['events']];accepted=[e for e in ev if e['accept']]
   o={k:mean(z[k] for z in zs) for k in ('mse','train_ms','regroup_ms','persistent','workspace')};o.update(total_bytes=o['persistent']+o['workspace'],total_ms=o['train_ms']+o['regroup_ms'])
   if ev:o.update(accept_rate=mean(e['accept'] for e in ev),mean_discarded=mean(e['discarded'] for e in ev),mean_accepted_dose_error=mean(e['dose_error'] for e in accepted) if accepted else None,relative_dose_error=sum(e['dose_error'] for e in accepted)/max(sum(e['proposed_discarded'] for e in accepted),1e-30),sketch_samples_per_run=mean(sum(e['sketch_samples'] for e in z['events']) for z in zs),projection_slots_per_run=mean(sum(e['projection_slots'] for e in z['events']) for z in zs),final_coverage=mean(z['final_coverage'] for z in zs),final_recall=mean(z['final_recall'] for z in zs))
   out[g][a]=o
 summary[str(d)]=out
for d in DIMS:
 rr=[r for r in rows if r['d']==d];out=summary[str(d)]['all'];b=out['gate_full'];a=out['gate_stride4'];effects=[mean(z['gate_stride4']['mse']-z['gate_full']['mse'] for z in r['regimes'].values()) for r in rr];summary[str(d)]['primary']={'gap':a['mse']-b['mse'],'cost_ratio':a['total_ms']/b['total_ms'],'positive_gap_roots':sum(x>0 for x in effects),'root_gap_sd':st.stdev(effects),'passes':a['mse']-b['mse']<=.02 and a['total_ms']/b['total_ms']<=.8}
res={'schema':'sda-bpd-10-dev-v1','n_roots':len(rows),'write_losses':writes,'test_losses':tests,'summary':summary,'roots':[{'id':r['id'],'d':r['d'],'regimes':{g:{a:{k:v for k,v in z.items() if k not in ('write_losses','test_losses')} for a,z in aa.items()} for g,aa in r['regimes'].items()}} for r in rows]}
(H/'summary.json').write_text(json.dumps(res,separators=(',',':'))+'\n')
print(writes,tests)
for d,out in summary.items():
 print(d,'primary',out['primary']);print('  ',[(a,round(z['mse'],5),round(z['total_ms'],2),round(z['total_bytes']),round(z.get('relative_dose_error',0),4)) for a,z in out['all'].items()])
 print('  moving',[(a,round(z['mse'],5),round(z.get('final_coverage',0),4)) for a,z in out['moving'].items()])
