"""KCCL-06 development ledger audit; optional full Node replay."""
import hashlib, json, subprocess, sys
from pathlib import Path
p = Path(__file__).resolve().parent
read = lambda n: json.loads((p/n).read_text())
manifest = read('PROVENANCE.json')
for name, sha in manifest['sha256'].items():
    assert hashlib.sha256((p/name).read_bytes()).hexdigest() == sha, name
rows = []
for i in range(0,64,8):
    name = f'receipts/roots_{i}_{i+7}.json'
    shard = read(name)
    assert len(shard) == 8
    rows.extend(shard)
    if '--replay' in sys.argv:
        actual = json.loads(subprocess.check_output(['node',str(p/'gym.js'),str(i),str(i+8)]))
        assert actual['rows'] == shard, name
assert len({r['seed'] for r in rows}) == 64
pilot = read('pilot.json')['pilot']
for i,r in enumerate(rows):
    assert r['root'] == i and r['initialRank'] == 8 and r['finalRank'] == 12
    assert r['primary']['den'] == 1024 and len(r['ledger']) == 48
    c = r['primary']['correct']
    assert pilot[i] == dict(unit_id=f'dev-{i}',paired_effect=f'{c[0]-c[1]}/1024',sham_effects=[f'{v-c[1]}/1024' for v in c[2:]])
    for j,ph in enumerate(r['phases']):
        tasks = [v for v in r['ledger'] if v['phase'] == j]
        assert len(tasks) == 16
        for k,a in enumerate(ph['arms']):
            t = [v['arms'][k] for v in tasks]
            assert a['den'] == 1024
            for key in ('correct','labels','bits','query_bits','fallback','accepted','false_accept','uncertified_full'):
                assert a[key] == sum(v[key] for v in t)
            assert a['exact_rules'] == sum(v['exact_rule'] for v in t)
            assert a['fidelity95'] == sum(v['correct'] >= 61 for v in t)
proc = subprocess.run([sys.executable,str(p/'preflight.py'),'--pilot',str(p/'pilot.json'),'--strict','--report'],capture_output=True)
assert proc.returncode == 2 and proc.stdout == (p/'preflight.json').read_bytes()
print('KCCL06_LEDGER_AND_PREFLIGHT_PASS' + ('_REPLAY_PASS' if '--replay' in sys.argv else ''))
