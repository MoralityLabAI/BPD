"""Replay compact receipt accounting and pinned EvalMath gate; no fitting."""
import json, hashlib
from pathlib import Path
from fractions import Fraction
from preflight import preflight
P=Path(__file__).resolve().parent
r=json.loads((P/'compact_receipt.json').read_text())
s=r['result']; p=r['pilot_spec_without_rows']; rows=[]
assert hashlib.sha256((P/'pilot.py').read_bytes()).hexdigest()==s['source_sha256']
for regime,c in s['causal'].items():
    raw=c['root_bits_hex']; b,a,m=(bytes.fromhex(raw[k]) for k in ('baseline','flow','mlp')); hs=[bytes.fromhex(z) for z in raw['shams']]
    assert all(len(z)==64 for z in [b,a,m,*hs])
    total=lambda z:sum(v.bit_count() for v in z)
    assert (total(b),total(a),total(m),[total(z) for z in hs])==(c['baseline'],c['flow'],c['mlp_matched'],c['sham'])
    for v,name in [(a,'flow'),(m,'mlp')]:
        assert sum((x&~y).bit_count() for x,y in zip(v,b))==c[name+'_recovery']
        assert sum((y&~x).bit_count() for x,y in zip(v,b))==c[name+'_corruption']
    if regime=='False':
        for i in range(64):
            effect=lambda x,y:str(Fraction(x.bit_count()-y.bit_count(),8))
            rows.append(dict(unit_id=f'dev-{i:03}',paired_effect=effect(a[i],m[i]),sham_effects=[effect(h[i],b[i]) for h in hs]))
p['pilot']=rows
assert preflight(p)==r['preflight']
assert len(s['arms'])==8 and len(s['composition'])==6 and s['exact_erasure_collision_roots']==64
print('PASS: source hash, 7168 paired outcome bits, all recovery/corruption counts and pinned EvalMath decision')
