"""Audit all 7168 matched outcome bits and the strict planning result."""
import hashlib,json,sys
from pathlib import Path
from fractions import Fraction
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from preflight import preflight
r=json.loads((P/'receipt.json').read_text()); m=r['matched']
assert hashlib.sha256((P/'pilot_b.py').read_bytes()).hexdigest()==r['source_sha256']
assert hashlib.sha256((P.parent/'pilot.py').read_bytes()).hexdigest()==r['teacher_sha256']
def unpack(s):
    assert len(s)==256
    return [int(s[i:i+4],16) for i in range(0,len(s),4)]
b,a,c,*h=map(unpack,[m['baseline'],m['flow'],m['pair'],*m['shams']])
pop=lambda z:sum(x.bit_count() for x in z)
assert [pop(x) for x in (b,a,c,*h)]==[412,980,849,293,317,297,328]
assert r['arms']['flow']['all_signs']==pop(a)
rows=[]
for i in range(64):
    effect=lambda x,y:str(Fraction(x.bit_count()-y.bit_count(),16))
    rows.append(dict(unit_id=f'b-{i:03}',paired_effect=effect(a[i],c[i]),sham_effects=[effect(t[i],b[i]) for t in h]))
assert preflight(dict(r['spec'],pilot=rows))==r['preflight']
assert r['exact_lift_max']<2e-6 and r['roundtrip_max']<1e-4
assert r['params']=={'flow':1500,'pair':1454}
print('PASS: source hashes, 7168 matched outcome bits, exact lift and roundtrip receipt, pinned EvalMath decision')
