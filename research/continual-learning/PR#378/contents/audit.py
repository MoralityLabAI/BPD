"""Verify the root ledger, pilot derivation, and pinned byte hashes."""
import hashlib, json, subprocess, sys
from pathlib import Path

base = Path(__file__).resolve().parent
manifest = json.loads((base / 'PROVENANCE.json').read_text())
for name, sha in manifest['sha256'].items():
    assert hashlib.sha256((base / name).read_bytes()).hexdigest() == sha, name
for name, sha in manifest['git_blobs'].items():
    data = (base / name).read_bytes()
    assert hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() == sha, name
r = json.loads((base / 'receipt.json').read_text())
p = json.loads((base / 'pilot.json').read_text())
assert len(r['rows']) == len(p['pilot']) == 64
assert len({row['seed'] for row in r['rows']}) == 64
for i, row in enumerate(r['rows']):
    assert row['root'] == i
    assert [x['n'] for x in row['phases']] == [8,16,24]
    for phase in row['phases']:
        assert phase['old_den'] == 16 * (phase['n']-1) * 4
        assert phase['new_den'] == 64
        assert len(phase['stats']) == 10
        for s in phase['stats']:
            assert s['old_correct'] == phase['before'] - s['corrupt'] + s['recover']
            assert 0 <= s['new_correct'] <= phase['new_den']
            assert 0 <= s['corrupt'] <= phase['before']
            assert 0 <= s['recover'] <= phase['old_den'] - phase['before']
    a = row['phases'][1]['stats']
    assert p['pilot'][i] == dict(unit_id=f'dev-{i}', paired_effect=f"{a[0]['old_correct']-a[1]['old_correct']}/960", sham_effects=[f"{v['old_correct']-a[1]['old_correct']}/960" for v in a[2:5]])
for j, phase in enumerate(r['phases']):
    worlds = [row['phases'][j] for row in r['rows']]
    for key in ('old_den','new_den','before'):
        assert phase[key] == sum(v[key] for v in worlds)
    for i,s in enumerate(phase['stats']):
        for key in ('old_correct','new_correct','corrupt','recover'):
            assert s[key] == sum(v['stats'][i][key] for v in worlds)
assert r['checks'] == 228608
assert max(r['maxDose'],r['maxResponse'],r['maxIdentity']) < 1e-8
if '--replay' in sys.argv:
    out = subprocess.check_output(['node',str(base/'gym.js')])
    assert out == (base/'receipt.json').read_bytes(), 'Node receipt mismatch'
    cmd = [sys.executable,str(base/'preflight.py'),'--pilot',str(base/'pilot.json'),'--strict','--report']
    proc = subprocess.run(cmd,capture_output=True,check=False)
    assert proc.returncode == 2
    assert proc.stdout == (base/'preflight.json').read_bytes(), 'preflight mismatch'
print('KCCL03_HASH_LEDGER_AND_REPLAY_PASS' if '--replay' in sys.argv else 'KCCL03_HASH_AND_LEDGER_PASS')
