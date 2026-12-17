"""Aggregate restartable root receipts; reject missing or wrong root IDs."""
import gzip,json,pathlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
rows=[json.load(gzip.open(HERE/'roots'/f'{i}.json.gz','rt')) for i in range(1000,1064)]
assert [r['id'] for r in rows]==[f'sda08-dev-{i}' for i in range(1000,1064)]
gs=list(rows[0]['regimes']);arms=list(rows[0]['regimes'][gs[0]])
fields=['nmse','train_ms','route_ms','state_bytes','scratch_bytes','final_offmass','peak_edges','peak_pair_edges'];summary={}
for g in gs:
    summary[g]={}
    for a in arms:
        z=[r['regimes'][g][a] for r in rows];summary[g][a]={f:float(np.mean([v[f] for v in z])) for f in fields if f in z[0]}
        if z[0]['route_events']:
            summary[g][a]['mean_discarded_energy']=float(np.mean([v['discarded_energy'] for x in z for v in x['route_events']]))
            summary[g][a]['offmass_by_epoch']=np.mean([[e['offmass'] for e in x['route_events']] for x in z],axis=0).tolist()
        for v in z:assert len(v['write_losses'])==2048 and len(v['test_losses'])==64 and abs(np.mean(v['test_losses'])-v['nmse'])<1e-12
pilot=[]
for r in rows:
    z=r['regimes']['moving'];score=lambda a:1/(1+z[a]['nmse']);b=score('prefix')
    pilot.append({'unit_id':r['id'],'paired_effect':str(float(score('target')-b)),'sham_effects':[str(float(score(f'sham{i}')-b)) for i in range(4)]})
compact=[{'id':row['id'],'regimes':{g:{a:{k:v for k,v in x.items() if k not in ('test_losses','write_losses')} for a,x in z.items()} for g,z in row['regimes'].items()}} for row in rows]
result={'schema':'sda-bpd-08-summary-v1','n_roots':len(rows),'regimes':gs,'arms':arms,'summary':summary,'pilot':pilot,'roots':compact,'write_losses':len(rows)*len(gs)*len(arms)*2048,'test_losses':len(rows)*len(gs)*len(arms)*64}
print(json.dumps(result,separators=(',',':')))
