"""Pack every root/arm's integer outcome ledger for portable independent audit."""
import gzip,json
from pathlib import Path
from gym import ARMS
p=Path(__file__).resolve().parent
shards=['part_0_32.json','part_32_64.json','part_37_64.json']
rows=[r for n in shards for r in json.loads((p/n).read_text())['rows']]
keys=['trigger','before','after','old_den','corrupt','recover','tasks90']
payload={'schema':'KCCL-09/count-ledger-v1','arms':list(ARMS),'count_columns':keys+['new_correct','new_den'],'primary_arms':['functional','sham0','sham1','sham2','sham3','magnitude'],'rows':[{'root':r['root'],'seed':r['seed'],'prior':[r['prior']['correct'],r['prior']['den']],'primary':r['primary']['counts'],'dose_sq':r['primary']['dose_sq'],'masks':r['primary']['masks'],'phases':[[[int(rec['arms'][a][k]) for k in keys]+[rec['arms'][a]['new']['correct'],rec['arms'][a]['new']['den']] for a in ARMS]+[[rec[b]['correct'],rec[b]['den']] for b in ('raw','oracle')] for rec in r['records']]} for r in rows]}
raw=(json.dumps(payload,separators=(',',':'))+'\n').encode()
(p/'count_ledger.json.gz').write_bytes(gzip.compress(raw,mtime=0))
print(len(raw),(p/'count_ledger.json.gz').stat().st_size)
