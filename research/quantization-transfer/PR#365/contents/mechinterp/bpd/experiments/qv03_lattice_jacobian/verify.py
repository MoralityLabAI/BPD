"""Verify integer accuracy ledger and matched delivery of an experiment replay."""
import csv,json,sys
from pathlib import Path
base=Path(__file__).parent
with (base/'counts.csv').open() as f: expected={int(r['seed']):r for r in csv.DictReader(f)}
actual=json.loads(Path(sys.argv[1] if len(sys.argv)>1 else 'results.json').read_text())['roots']
assert len(actual)==len(expected)
for root in actual:
    row=expected[root['seed']];assert root['n']==int(row['n']);assert root['dose_spread']<2e-6;assert root['jvp_error']<2e-5
    for k,a in root['arms'].items():
        assert '/'.join(map(str,a['correct']))==row[k],(root['seed'],k)
        for i,n in enumerate(a['correct']):assert n-root['arms']['ptq']['correct'][i]==a['recovery'][i]-a['corruption'][i]
    assert not set(map(tuple,root['train_maps']))&set(map(tuple,root['dev_maps']))
print('All 840 root/arm/depth counts, split and delivery checks agree')
