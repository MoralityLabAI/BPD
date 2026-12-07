"""Replay exact calibration outcomes, geometry counts and pinned planner (stdlib)."""
import base64,gzip,hashlib,json,math,random,statistics,sys
from pathlib import Path
from fractions import Fraction
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from preflight import preflight
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
locks={'pilot_f.py':'fbf51c052a005e8c68c8f137b8d7c626ca2dd4c290599aa79d64cb437f5938c6','geometry_replay.py':'6d400643990f52c1684fc4c22b77d0dd488e57f1ab3a0abb36d602d23809a04a','../pilot.py':'0cdedf381ec351d2c26da09f7aac6b96adbbfc47a6c8f6d9b994faaffa5c476a','../preflight.py':'c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494','../lift/pilot_b.py':'a706080a3a8e108c353ad8c6e957bdf1d56f0225201b6ede57493963a7df1106','../discovery/pilot_c.py':'e8f389d6e56feaede4e40556aa807184d2642ffccc51d5b54964d39931078026','../mixing/pilot_d.py':'d50c8176cae1e6c23599d6fe291edc104a3e0697fb332030b585f1152f633ccf','../structure/pilot_e.py':'2779fffbafc0876f4d5f385b06cd65ab5513329e25653bc88adfd2e2426c57e4'}
for n,h in locks.items():assert sha(P/n)==h,(n,sha(P/n))
b=gzip.decompress(base64.b64decode(''.join((P/f'masks.{i:02}.gz.b64').read_text().strip() for i in range(5)),validate=True))
assert len(b)==16384 and hashlib.sha256(b).hexdigest()=='046b6d55b9eb3337081cfb479e33ddfaf2183d5d900325b46471d898ec9c2379'
m=[int.from_bytes(b[i:i+32],'big') for i in range(0,len(b),32)]
counts=[0]*8;rc=[0]*4;rows=[];effects=[]
for w in range(64):
    z=m[8*w:8*w+8];bl,f,raw,mm,*hs=z
    for i,v in enumerate(z):counts[i]+=v.bit_count()
    for i,v in enumerate((f&~bl,bl&~f,mm&~bl,bl&~mm)):rc[i]+=v.bit_count()
    eff=lambda a,b:Fraction(a.bit_count()-b.bit_count(),256)
    effects.append(float(eff(f,mm)));rows.append(dict(unit_id=f'world-{w:02}',paired_effect=str(eff(f,mm)),sham_effects=[str(eff(h,bl)) for h in hs]))
assert counts==[7155,13686,11797,11908,5388,5282,5328,5431] and rc==[7143,612,5813,1060]
win=sum(x>0 for x in effects);loss=sum(x<0 for x in effects);assert (win,loss)==(58,5)
p=min(1.,2*sum(math.comb(win+loss,i) for i in range(min(win,loss)+1))/2**(win+loss));assert p==1.6623508125590547e-12
rng=random.Random(261036999);boots=sorted(statistics.mean(rng.choices(effects,k=64)) for _ in range(10000));assert [boots[250],boots[9749]]==[.08831787109375,.12872314453125]
spec=dict(schema_version=1,experiment_id='NFM-01F',independent_unit='fresh rotation, train and dev draws and fit seeds within one synthetic teacher family',alpha='0.05',scientific_min_effect='0.08',target_effect='0.16',measurement_resolution='0.00390625',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
pf=preflight(spec);assert pf['decision']=='REDESIGN_OR_PILOT_ONLY' and pf['mean_pilot_effect']==1778/16384 and pf['upper_sham_quantile']==.1953125 and pf['order_statistic_rank']==64
for name,first,starts in [('G',31,379),('G2',27,371)]:
    c=json.loads((P/'geometry_compact.json').read_text())[name]
    assert int(c['fixed_pass'],16).bit_count()==first and int(c['bounded_pass'],16).bit_count()==56
    assert c['fixed_pass']==c['fixed_objective_pass'] and c['bounded_pass']==c['bounded_objective_pass']
    assert len(c['starts'])==64 and sum(c['starts'])==starts and all(3<=x<=12 for x in c['starts'])
    assert c['seed_start']==(261026000 if name=='G' else 261046000)
# Audit raw files if present; the standalone GitHub audit needs only compact receipts.
rawlocks={'geometry.json':'0c1e0deb96c5e1ed6acfc5a3d987ce6dc650bbd94f6a1e3f7e6aea48be3e7efe','geometry_replay.json':'12b4f984d57d75e659fae0864f876ff5a766af2ab90e7e3de190b1215a64e58f','calibration.json':'fa7e636db6aa51925797ac29e1a7cc33e3ce9630c36e2810987a941d3edbd303'}
for name,h in rawlocks.items():
    if (P/name).exists():assert sha(P/name)==h
if (P/'calibration.json').exists():
    w=json.loads((P/'calibration.json').read_text())['worlds'];assert [r['seed'] for r in w]==[261036000+100*i for i in range(64)]
    assert b==b''.join(bytes.fromhex(v) for r in w for v in [r['linear'],r['arms']['flow']['bits'],r['arms']['mlp']['bits'],r['matched']['mlp'],*r['matched']['shams']])
print(json.dumps(pf,indent=2));print('PASS: 131072 exact scored bits, counts, recovery/corruption, world inference, two geometry cohorts, source locks and pinned gate')
