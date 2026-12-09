"""Audit archived masks, counts, pairing, and repeatability from replay receipts."""
import json
from pathlib import Path
import numpy as np
import pilot as p

root = Path(__file__).resolve().parent
r = json.loads((root/'receipt.json').read_text())
rr = json.loads((root/'repeat_receipt.json').read_text())
old = p.OLD[:,0] == p.TR[:,0]
valid = failed = repeat = 0

def check(a):
    full, hit = [np.unpackbits(np.frombuffer(bytes.fromhex(x),dtype=np.uint8)).astype(bool) for x in a[4:]]
    assert len(full) == len(hit) == p.K and np.all(~full | hit)
    assert a[:4] == [int(full.sum()),int(hit.sum()),int((hit & ~old).sum()),int((~hit & old).sum())]

assert len(r['rows']) == len(rr) == p.R
for i, (world, rep) in enumerate(zip(r['rows'],rr)):
    assert [z['geo'] for z in world] == list(p.GEO) and len({z['regime'] for z in world}) == 1
    for z in world:
        assert len(z['arms']) == 35
        for name,a in z['arms'].items():
            if name in z['failed']:
                assert a == [-1,-1,-1,-1,'','']; failed += 1
            else:
                check(a); valid += 1
        for j in range(4): assert z['arms'][f'sham{j}'] == z['arms']['geometry']
    wide = world[2]
    assert rep['root'] == i and rep['ref'] == [wide['arms']['hard_32_20'],wide['arms']['gate_32_20'],wide['gate']['32_20']]
    assert len(rep['rep']) == 4
    for a,b,use in [rep['ref'], *rep['rep']]:
        check(a); check(b); repeat += 2
        assert b == (a if use else wide['arms']['geometry'])
assert p.summarize(r) == json.loads((root/'summary.json').read_text())
assert p.planner(r) == json.loads((root/'planner_input.json').read_text())
print(f'PASS: {valid} valid arm-world masks, {failed} recorded failures, {repeat} repeat/ref masks, summary and planner reconstructed')
