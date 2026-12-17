"""Audit published primary data and summary counts, without training."""
import json,subprocess,sys
from pathlib import Path
p=Path(__file__).resolve().parent
read=lambda n:json.loads((p/n).read_text())
rows=read('primary_mask_counts.json')['rows']
primary=read('primary_counts.json')
pilot=read('pilot.json')['pilot']
s=read('summary.json')
assert len(rows)==len(primary)==len(pilot)==64
for i,(dose,counts) in enumerate(rows):
    assert dose in (0,2) and len(counts)==6
    assert all(0<=x<=1536 and 0<=y<=512 for x,y in counts)
    if dose==0: assert all(c==counts[0] for c in counts)
    a=[x+3*y for x,y in counts]; assert a==primary[i]
    assert pilot[i]==dict(unit_id=f'dev-{i}',paired_effect=f'{a[0]-a[1]}/3072',sham_effects=[f'{v-a[1]}/3072' for v in a[2:5]])
assert s['primary']['weighted_counts']==[sum(r[i] for r in primary) for i in range(6)]
assert s['primary']['triggered']==sum(dose==2 for dose,_ in rows)
assert s['primary']['old_new_counts']==[[sum(r[1][i][j] for r in rows) for j in range(2)] for i in range(6)]
for j,ph in enumerate(s['phases']):
    assert ph['phase']==j
    for a in ph['arms'].values():
        assert a['old_den']==64*(8+4*j)*128 and a['new_den']==32768
        assert a['after']==a['before']-a['corrupt']+a['recover']
proc=subprocess.run([sys.executable,str(p/'preflight.py'),'--pilot',str(p/'pilot.json'),'--strict','--report'],capture_output=True)
assert proc.returncode==2 and proc.stdout==(p/'preflight.json').read_bytes()
print('KCCL09_PUBLISHED_PRIMARY_AGGREGATE_AND_PREFLIGHT_PASS')
