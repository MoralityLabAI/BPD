"""KCCL-04 standalone receipt/hash audit and optional CLI replay."""
import json, hashlib, math, subprocess, sys
from pathlib import Path
p = Path(__file__).resolve().parent
read = lambda f: json.loads((p/f).read_text())
m = read('PROVENANCE.json')
for f, h in m['sha256'].items():
    assert hashlib.sha256((p/f).read_bytes()).hexdigest() == h, f
for f, h in m['git_blobs'].items():
    b = (p/f).read_bytes()
    assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest() == h, f
s = read('summary.json')
rows = sum((read(f'receipts/roots_{i}_{i+7}.json') for i in range(0,64,8)), [])
pilot = read('pilot.json')['pilot']
assert len(rows) == len(pilot) == len({r['seed'] for r in rows}) == 64
for i,r in enumerate(rows):
    assert r['root'] == i
    for j,q in enumerate(r['phases']):
        assert q['trials'] == [12,24,24][j]
        assert q['den'] == 48*q['trials'] and q['new_den'] == 2*q['trials']
        for a in q['stats']:
            assert a['old'] == q['before'] - a['corrupt'] + a['recover']
            assert 0 <= a['new'] <= q['new_den']
    a = r['phases'][1]['stats']
    assert pilot[i] == dict(unit_id=f'dev-{i}',paired_effect=f"{a[0]['old']-a[1]['old']}/1152",sham_effects=[f"{v['old']-a[1]['old']}/1152" for v in a[2:5]])
for j,q in enumerate(s['phases']):
    for k in ('trials','den','new_den','before'):
        assert q[k] == sum(r['phases'][j][k] for r in rows)
    for i,a in enumerate(q['stats']):
        for k in ('old','new','corrupt','recover'):
            assert a[k] == sum(r['phases'][j]['stats'][i][k] for r in rows)
        for k in ('dose','ratio'):
            assert math.isclose(a[k],sum(r['phases'][j]['stats'][i][k] for r in rows),rel_tol=1e-12,abs_tol=1e-12)
for arm,v in s['costs'].items():
    for stage in ('maintenance','direction'):
        for k in ('arithmetic','special'):
            assert v[stage][k] == sum(r['cost'][arm][stage][k] for r in rows)
assert s['checks'] == 972544
assert s['maxDose'] < 1e-8 and s['maxDelivery'] < 1e-8 and s['maxInverse'] < 1e-7
if '--replay' in sys.argv:
    actual = json.loads(subprocess.check_output(['node',str(p/'gym.js')]))
    # Exact JSON value replay. Different math libraries can alter trig roundoff;
    # a failure must be reported as a portability limitation, not silently ignored.
    assert actual.pop('rows') == rows, 'root replay differs'
    assert actual == s, 'summary replay differs'
    proc = subprocess.run([sys.executable,str(p/'preflight.py'),'--pilot',str(p/'pilot.json'),'--strict','--report'],capture_output=True,check=False)
    assert proc.returncode == 2
    assert proc.stdout == (p/'preflight.json').read_bytes()
print('KCCL04_LEDGER_HASH_PASS' + ('_REPLAY_PASS' if '--replay' in sys.argv else ''))
