"""Decode the immutable paired outcomes, verify counts and planning inputs."""
import base64, hashlib, itertools, json, lzma
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
ARMS='anchor_only anchored direct joint noop oracle sham0 sham1 sham2 sham3 sham4 shuffle via'.split()
RAW_SHA='1bc2882f60229f6fe470d7f3a402bbc9ba0d51bbb29bbc1991138497f4abe75e'
raw=lzma.decompress(base64.b64decode(''.join((P/f'paired_bits_{i}.b64').read_text().strip() for i in range(3)),validate=True))
assert hashlib.sha256(raw).hexdigest()==RAW_SHA and len(raw)==24960
bits=np.unpackbits(np.frombuffer(raw,dtype=np.uint8)).reshape(80,len(ARMS),2,96).astype(bool)
assert np.all(~bits[:,:,0,:]|bits[:,:,1,:])
wrong=np.tile(np.array([0 in c for c in itertools.combinations(range(4),2)]),16)
assert wrong.sum()==48
assert np.all(bits[:,ARMS.index('oracle')])
assert np.all(~bits[:,ARMS.index('noop'),0]) and np.all(bits[:,ARMS.index('noop'),1]==~wrong)
counts=np.stack([bits[:,:,0].sum(axis=-1),bits[:,:,1].sum(axis=-1),(bits[:,:,1]&wrong).sum(axis=-1),(~bits[:,:,1]&~wrong).sum(axis=-1)],axis=-1)
plan=json.loads((P/'planner_input.json').read_text())
for i,z in enumerate(plan['pilot']):
    c=counts[i,:,0]; get=lambda name:int(c[ARMS.index(name)])
    assert z['unit_id']==str(i) and z['paired_effect']==f"{get('anchored')-get('joint')}/96"
    assert z['sham_effects']==[f"{get(f'sham{k}')-get('sham0')}/96" for k in range(1,5)]
summary=json.loads((P/'summary.json').read_text())
regimes=np.array([('exchange' if np.random.default_rng(s).integers(2)==0 else 'sign') if i<64 else 'distinct' for i,s in enumerate(np.random.SeedSequence(410902).spawn(80))])
for tag in ('primary','exchange','sign','distinct'):
    idx=np.arange(80)<64 if tag=='primary' else regimes==tag
    assert int(idx.sum())==summary[tag]['n']
    assert {a:counts[idx,k].sum(axis=0).tolist() for k,a in enumerate(ARMS)}==summary[tag]['counts']
if (P/'receipt.json').exists():
    r=json.loads((P/'receipt.json').read_text())
    assert raw==b''.join(bytes.fromhex(z['arms'][a][k]) for z in r['rows'] for a in ARMS for k in (4,5))
print('PASS: 199680 outcome bits; all 80 roots, 13 arms, aggregate counts, oracle/noop and 64 planner rows verified')
