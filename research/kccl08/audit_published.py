"""Verify the published primary and aggregate data, without raw archive access."""
import csv, hashlib, json, subprocess, sys
from pathlib import Path
p=Path(__file__).resolve().parent
read=lambda n: json.loads((p/n).read_text())
m=read('PROVENANCE.json')
for name,h in m['sha256'].items():
    f=p/name
    if not f.exists():
        assert name in m['archive_only'], name
        continue
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h,name
c=read('primary_counts.json'); pilot=read('pilot.json'); s=read('preflight.json')
assert len(c)==len(pilot['pilot'])==64
for i,a in enumerate(c):
    assert len(a)==5 and all(isinstance(v,int) and 0<=v<=512 for v in a)
    assert pilot['pilot'][i]==dict(unit_id=f'dev-{i}',paired_effect=f'{a[0]-a[1]}/512',sham_effects=[f'{v-a[1]}/512' for v in a[2:]])
assert [sum(a[i] for a in c) for i in range(5)]==[32724,22912,22921,22661,23022]
with (p/'grid.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==216
by={(int(r['phase']),r['arm'],int(r['labels'])):r for r in rows}
assert len(by)==216
for r in rows:
    assert int(r['den'])==32768 and 0<=int(r['correct'])<=32768 and 0<=int(r['fidelity90_tasks'])<=256
assert all(int(by[ph,arm,64]['fidelity90_tasks'])==256 for ph,arm in [(0,'warm'),(1,'protected'),(2,'protected')])
assert [int(by[1,arm,16]['correct']) for arm in ['protected','sham0','sham1','sham2','sham3']]==[sum(a[i] for a in c) for i in range(5)]
proc=subprocess.run([sys.executable,str(p/'preflight.py'),'--pilot',str(p/'pilot.json'),'--strict','--report'],capture_output=True)
assert proc.returncode==2 and proc.stdout==(p/'preflight.json').read_bytes()
assert s['statistical_gate']=='BLOCKED' and s['verdict']=='SEAL_FRESH_CONFIRMATION'
print('KCCL08_PUBLISHED_HASH_LEDGER_PREFLIGHT_PASS')
