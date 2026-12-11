import csv,json,sys
from pathlib import Path
base=Path(__file__).parent
with (base/'counts.csv').open() as f: expected={int(r['seed']):r for r in csv.DictReader(f)}
actual=json.loads(Path(sys.argv[1] if len(sys.argv)>1 else 'results.json').read_text())['roots']
assert len(actual)==len(expected)
for root in actual:
    for k,row in root['arms'].items():
        assert '/'.join(str(round(v*512)) for v in row['acc'])==expected[root['seed']][k],(root['seed'],k)
print('All root/arm/depth counts agree')
