"""Stdlib audit of both G gates, exact masks, geometry, and diagnostic arms."""
import base64,gzip,hashlib,json,math,random,statistics,sys
from fractions import Fraction
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from preflight import preflight
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
locks={'pilot_g.py':'1031cbdf38819e027cde1e45b503620696559205ad7aded554e182eef11d6a7e','baseline_check.py':'2eb4fd28da6194e7ad0ca9e6a1be41cc36050a6f0cc070a347ad2be1922cb85c','REGISTRATION.md':'ced92ca2cc56c6c29e78b2a309e08569fdb3986d83161395163f5e6caf057894','DIAGNOSTIC_PROTOCOL.md':'8558d1a830d1e9cfd139c0e51c1a3b2d57d8e6ff507904df20c1ff19323ff3d5','../calibration/pilot_f.py':'fbf51c052a005e8c68c8f137b8d7c626ca2dd4c290599aa79d64cb437f5938c6','../discovery/pilot_c.py':'e8f389d6e56feaede4e40556aa807184d2642ffccc51d5b54964d39931078026','../lift/pilot_b.py':'a706080a3a8e108c353ad8c6e957bdf1d56f0225201b6ede57493963a7df1106','../mixing/pilot_d.py':'d50c8176cae1e6c23599d6fe291edc104a3e0697fb332030b585f1152f633ccf','../pilot.py':'0cdedf381ec351d2c26da09f7aac6b96adbbfc47a6c8f6d9b994faaffa5c476a','../preflight.py':'c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494','../structure/pilot_e.py':'2779fffbafc0876f4d5f385b06cd65ab5513329e25653bc88adfd2e2426c57e4'}
for n,h in locks.items():assert sha(P/n)==h,(n,sha(P/n))
def decode(prefix,n,h):
    b=gzip.decompress(base64.b64decode(''.join(f.read_text().strip() for f in sorted(P.glob(prefix+'.*.gz.b64'))),validate=True))
    assert len(b)==n and hashlib.sha256(b).hexdigest()==h
    return b,[int.from_bytes(b[i:i+32],'big') for i in range(0,n,32)]
b,m=decode('masks',26624,'1e2302f131f7cdabbbeb7bf80797c987d615bbc4398801e58ddf6602afc497d1')
db,dm=decode('baseline_masks',12288,'046d204bccd63bbcf29f5fd45e9d02a3c0a3bba4f515f5c9c810c91de0933d49')
names=('linear','flow','mlp_raw','mlp_matched','fixed3','iso0','iso1','iso2','iso3','dir0','dir1','dir2','dir3')
counts=[0]*13;dc=[0]*6;rc=[0]*6;rows={'directional':[],'historical':[]};effects=[];wins=[0]*3;losses=[0]*3;adaptive=[]
for w in range(64):
    z=m[13*w:13*w+13];bl,f,raw,mm,fixed,*hs=z
    for i,v in enumerate(z):counts[i]+=v.bit_count()
    for i,v in enumerate((f&~bl,bl&~f,mm&~bl,bl&~mm,f&~mm,mm&~f)):rc[i]+=v.bit_count()
    eff=lambda a,b:Fraction(a.bit_count()-b.bit_count(),256)
    effects.append(float(eff(f,mm)));adaptive.append(float(eff(f,fixed)))
    for gate,base,sh in [('directional',mm,hs[4:]),('historical',bl,hs[:4])]:rows[gate].append(dict(unit_id=f'world-{w:02}',paired_effect=str(eff(f,mm)),sham_effects=[str(eff(h,base)) for h in sh]))
    a=dm[6*w:6*w+6]
    for i,v in enumerate(a):dc[i]+=v.bit_count()
    for i,v in enumerate(a[1::2]):wins[i]+=f.bit_count()>v.bit_count();losses[i]+=f.bit_count()<v.bit_count()
assert counts==[7209,14561,10389,10489,13437,5404,5356,5345,5378,9687,9662,9718,9704]
assert dc==[11619,11815,10271,10321,12335,12482] and wins==[63,64,63] and losses==[1,0,1]
assert rc==[7737,385,4714,1434,4621,549] and all(x>0 for x in effects)
assert statistics.mean(effects)==.24853515625 and statistics.stdev(effects)==.04943754123144589
assert statistics.mean(adaptive)*100==6.8603515625 and sum(x>0 for x in adaptive)==35 and sum(x<0 for x in adaptive)==4
rng=random.Random(261106999);boots=sorted(statistics.mean(rng.choices(effects,k=64)) for _ in range(10000));assert [boots[250],boots[9749]]==[.236328125,.25994873046875]
for k,floor,reasons in [('directional',.13671875,['heldout_unsealed']),('historical',.19921875,['heldout_unsealed','target_below_mechanistic_variation_floor','confirmation_underpowered'])]:
    spec=dict(schema_version=1,experiment_id='NFM-01G-'+k,independent_unit='fresh rotation, train and dev draws and fit seeds within one synthetic teacher family',alpha='0.05',scientific_min_effect='0.08',target_effect='0.16',measurement_resolution='0.00390625',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows[k]);pf=preflight(spec)
    assert pf['upper_sham_quantile']==floor and pf['order_statistic_rank']==64 and pf['decision']=='REDESIGN_OR_PILOT_ONLY' and pf['reasons']==reasons
    print(k,json.dumps(pf,sort_keys=True))
    if (P/f'pilot_{k}.json').exists():assert json.loads((P/f'pilot_{k}.json').read_text())==spec
# Raw archive checks only when available.
if (P/'receipt.json').exists():
    assert sha(P/'receipt.json')=='133723d3c1ca8373a6e2e7cc5ef5adc5a9a75d567dc404b7e9ddd0a42cba3668'
    w=json.loads((P/'receipt.json').read_text())['worlds'];assert [r['seed'] for r in w]==[261100000+100*i for i in range(64)]
    assert b==b''.join(bytes.fromhex(r['masks'][k]) for r in w for k in names)
    assert sum(r['structure']['fixed']['max_angle']<=.1 for r in w)==22 and sum(r['structure']['adaptive']['max_angle']<=.1 for r in w)==54
    assert sum(r['structure']['adaptive']['starts'] for r in w)==423
if (P/'baseline_receipt.json').exists():
    assert sha(P/'baseline_receipt.json')=='9d6906b7b4e297bc0fc10f6274fd0e339df6c0ed9f867c22086dc74013ca3993'
    a=json.loads((P/'baseline_receipt.json').read_text())['worlds'];assert all(int(r['flow'],16)==m[13*i+1] for i,r in enumerate(a))
    assert db==b''.join(bytes.fromhex(r['arms'][n][k]) for r in a for n in ('plain','fixed','long') for k in ('raw','matched'))
print('PASS: 311296 exact bits, all registered and diagnostic counts, recovery/corruption, world inference, pinned gates and source locks')
