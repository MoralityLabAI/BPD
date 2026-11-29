"""Validate main and diagnostic receipts and reproduce development aggregates."""
import gzip,json,pathlib,statistics as st,math
H=pathlib.Path(__file__).resolve().parent
rows=[json.load(gzip.open(H/'roots'/f'{d}_{i}.json.gz','rt')) for d in (256,1024) for i in range(8)]
assert [r['id'] for r in rows]==[f'sda11-{d}-{i}' for d in (256,1024) for i in range(8)]
summary={};writes=tests=route_parity=route_count=0;max_error=0.
for r in rows:
 for a in r['regimes'].values():
  assert a['full']['events']==a['legacy']['events'] and a['full']['test_losses']==a['legacy']['test_losses'] and a['full']['write_losses']==a['legacy']['write_losses']
  route_count+=len(a['full']['events']);route_parity+=sum(x['route']==y['route'] for x,y in zip(a['full']['events'],a['fp32']['events']))
  max_error=max(max_error,abs(a['full']['mse']-a['fp32']['mse']))
  for z in a.values():
   assert len(z['write_losses'])==max(4096,8*r['d']) and len(z['test_losses'])==64 and abs(st.mean(z['test_losses'])-z['mse'])<1e-12
   assert all(math.isfinite(v) for v in z['write_losses']+z['test_losses']);writes+=len(z['write_losses']);tests+=len(z['test_losses'])
for d in (256,1024):
 rr=[r for r in rows if r['d']==d];s={}
 for g in [*rr[0]['regimes'],'all']:
  s[g]={}
  for a in sorted(rr[0]['regimes']['local']):
   zs=[r['regimes'][j][a] for r in rr for j in (r['regimes'] if g=='all' else [g])]
   z={k:st.mean(v[k] for v in zs) for k in ('mse','train_ms','regroup_ms','persistent','workspace','final_recall','final_coverage')};z.update(total_ms=z['train_ms']+z['regroup_ms'],total_bytes=z['persistent']+z['workspace']);s[g][a]=z
 a,b=s['all']['edge4'],s['all']['full'];gaps=[st.mean(z['edge4']['mse']-z['full']['mse'] for z in r['regimes'].values()) for r in rr]
 s['primary']={'mse_gap':a['mse']-b['mse'],'time_ratio':a['total_ms']/b['total_ms'],'passes':a['mse']-b['mse']<=.02 and a['total_ms']/b['total_ms']<=.8,'root_gaps':gaps,'roots_with_gap_le_margin':sum(x<=.02 for x in gaps),'root_gap_sd':st.stdev(gaps),'worst_regime_gap':max(s[g]['edge4']['mse']-s[g]['full']['mse'] for g in rr[0]['regimes'])}
 summary[str(d)]=s
z=json.load(open(H/'DIAGNOSTICS.json'));diag={}
for d in (256,1024):
 q=[x for x in z['forks'] if x['d']==d];m=[x for x in q if x['status']=='matched'];assert len(q)==8 and all(x['dose_gap']<=.05*x['informed_lost']+1e-12 for x in m)
 diag[str(d)]={'matched':len(m),'attempted':len(q),'wins':sum(x['informed']['mse']<x['null']['mse'] for x in m),'means':{a:st.mean(x[a]['mse'] for x in m) for a in ('informed','null','hold')},'max_relative_dose_gap':max(x['dose_gap']/x['informed_lost'] for x in m),'profile':{a:{'median_stage_ms':[st.median(x['stage_ms'][i] for x in z['profile'] if x['d']==d and x['arm']==a) for i in range(3)],'median_regroup_ms':st.median(x['regroup_ms'] for x in z['profile'] if x['d']==d and x['arm']==a)} for a in ('legacy','full','edge4')}}
res={'schema':'sda-bpd-11-dev-v1','roots':len(rows),'write_losses':writes,'test_losses':tests,'fp32_route_exact':route_parity,'route_count':route_count,'fp32_max_root_regime_mse_gap':max_error,'summary':summary,'diagnostics':diag,'root_aggregates':[{'id':r['id'],'d':r['d'],'regimes':{g:{a:{k:v for k,v in z.items() if k not in ('events','write_losses','test_losses')} for a,z in aa.items()} for g,aa in r['regimes'].items()}} for r in rows]}
(H/'SUMMARY.json').write_text(json.dumps(res,separators=(',',':'))+'\n')
print(json.dumps({k:v for k,v in res.items() if k not in ('summary','root_aggregates')},indent=2))
for d,s in summary.items():print(d,s['primary'],[(g,round(v['edge4']['mse']-v['full']['mse'],6)) for g,v in s.items() if g not in ('primary','all')])
