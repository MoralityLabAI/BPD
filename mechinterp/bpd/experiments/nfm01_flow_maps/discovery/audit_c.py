"""Audit all exact outcome masks and recompute pinned EvalMath preflight."""
import base64,hashlib,sys,json
from fractions import Fraction
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from preflight import preflight
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P/'pilot_c.py')=='e8f389d6e56feaede4e40556aa807184d2642ffccc51d5b54964d39931078026'
assert sha(P/'basis_check.py')=='abfa8002c21cd77a0cc248464b21bc4c275576b3e0a159027567b801ae7b0ed5'
assert sha(P.parent/'preflight.py')=='c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494'
def masks(name,digest,n):
    b=base64.b64decode((P/name).read_text().strip(),validate=True)
    assert len(b)==32*n and hashlib.sha256(b).hexdigest()==digest
    return [int.from_bytes(b[i:i+32],'big') for i in range(0,len(b),32)]
m=masks('masks.b64','0d2bf646076da5be9b6e8fe8f5ca41d2662ddd1d0f1b4e1118e9bbcbda3ee26a',108)
a=masks('basis_masks.b64','c757f9711e97aeef71f726546cbc52fedc71355473ba001afa516f9cbcebcbca',12)
rows=[];counts=[0]*9;rc=[0]*4
for w in range(12):
    b,f,c,*rest=m[9*w:9*w+9];h=rest[:4]
    for i,v in enumerate(m[9*w:9*w+9]):counts[i]+=v.bit_count()
    for i,v in enumerate((f&~b,b&~f,c&~b,b&~c)):rc[i]+=v.bit_count()
    assert f.bit_count()<c.bit_count() and a[w].bit_count()>f.bit_count()
    effect=lambda x,y:str(Fraction(x.bit_count()-y.bit_count(),256))
    rows.append(dict(unit_id=f'world-{w:02}',paired_effect=effect(f,c),sham_effects=[effect(t,b) for t in h]))
assert counts==[1363,1731,2053,1081,1082,1089,1125,2170,1919]
assert rc==[644,276,865,175] and sum(v.bit_count() for v in a)==2709
spec=dict(schema_version=1,experiment_id='NFM-01C',independent_unit='independent synthetic rotation, training inputs and fit seeds per world',alpha='0.05',scientific_min_effect='0.08',target_effect='0.16',measurement_resolution='0.00390625',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
p=preflight(spec)
assert p['decision']=='REDESIGN_OR_PILOT_ONLY' and p['mean_pilot_effect']==-0.10481770833333333
assert p['upper_sham_quantile'] is None and p['observed_worst_sham']==0.16015625
print(json.dumps(p,indent=2));print('PASS: 30720 archived sign bits, exact totals, recovery/corruption, source hashes and gate')
