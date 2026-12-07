"""Replay exact sign outcomes and EvalMath without torch."""
import base64,hashlib,json,sys
from pathlib import Path
from fractions import Fraction
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from preflight import preflight
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P/'pilot_e.py')=='2779fffbafc0876f4d5f385b06cd65ab5513329e25653bc88adfd2e2426c57e4'
for n,h in {'pilot.py':'0cdedf381ec351d2c26da09f7aac6b96adbbfc47a6c8f6d9b994faaffa5c476a','preflight.py':'c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494','lift/pilot_b.py':'a706080a3a8e108c353ad8c6e957bdf1d56f0225201b6ede57493963a7df1106','discovery/pilot_c.py':'e8f389d6e56feaede4e40556aa807184d2642ffccc51d5b54964d39931078026','mixing/pilot_d.py':'d50c8176cae1e6c23599d6fe291edc104a3e0697fb332030b585f1152f633ccf'}.items():assert sha(P.parent/n)==h
b=base64.b64decode((P/'masks.b64').read_text().strip(),validate=True)
assert len(b)==4992 and hashlib.sha256(b).hexdigest()=='94cbcee549a03d6f27a94bd39500d43751a925fbf26bf99dc35fe2b0016ea8dd'
m=[int.from_bytes(b[i:i+32],'big') for i in range(0,len(b),32)]
counts=[0]*13;rc=[0]*4;wins=[0]*7;ties=0;rows=[]
for w in range(12):
    z=m[13*w:13*w+13];bl,sv,ra,ident,jf,jl,al,ml,mm,*hs=z
    for i,v in enumerate(z):counts[i]+=v.bit_count()
    for i,v in enumerate((jl&~bl,bl&~jl,mm&~bl,bl&~mm)):rc[i]+=v.bit_count()
    for i,v in enumerate((sv,ra,ident,jf,al,ml,mm)):wins[i]+=jl.bit_count()>v.bit_count()
    ties+=jl.bit_count()==mm.bit_count()
    eff=lambda a,b:str(Fraction(a.bit_count()-b.bit_count(),256))
    rows.append(dict(unit_id=f'world-{w:02}',paired_effect=eff(jl,mm),sham_effects=[eff(h,bl) for h in hs]))
assert counts==[1330,1705,1516,1901,2566,2620,2687,2218,2202,1028,993,997,1041]
assert rc==[1396,106,1066,194] and wins==[12,12,12,8,7,11,11] and ties==1
spec=dict(schema_version=1,experiment_id='NFM-01E',independent_unit='fresh rotation, train and dev samples and fit seeds per synthetic world',alpha='0.05',scientific_min_effect='0.08',target_effect='0.16',measurement_resolution='0.00390625',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
p=preflight(spec)
assert p['decision']=='REDESIGN_OR_PILOT_ONLY' and p['mean_pilot_effect']==418/3072 and p['upper_sham_quantile'] is None and p['observed_worst_sham']==.171875
if (P/'receipt.json').exists():
    r=json.loads((P/'receipt.json').read_text());assert r['preflight']==p and r['source_sha256']==sha(P/'pilot_e.py')
    expected=b''.join(bytes.fromhex(v) for t in r['worlds'] for v in [t['linear'],*[t['arms'][k]['bits'] for k in ('svd','random','identity','jac_fixed','jac_learned','aligned','mlp')],t['matched']['mlp'],*t['matched']['shams']]);assert b==expected
print(json.dumps(p,indent=2));print('PASS: 39936 exact archived sign bits, outcomes, recovery/corruption, world wins, source/dependency hashes and pinned gate')
