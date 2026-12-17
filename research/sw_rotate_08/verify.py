"""Verify compact family-level receipts and optional full regenerated action rows."""
import base64, hashlib, json, struct, sys, zlib
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT if (ROOT/'summary.json').exists() else ROOT/'results'
summary=json.loads((SOURCE/'summary.json').read_text())
pilot=json.loads((SOURCE/'pilot.json').read_text())
raw=zlib.decompress(base64.b64decode((ROOT/'root_contrasts.zlib.b64').read_text()))
assert len(raw)==128*9*4
rows=list(struct.iter_unpack('<9i',raw))
keys=['R6-R3','R6-U6','R6-P6','R6-fixed','R6-entropy','R6-R3-query','R6-freeze','R6-shams']
for i,key in enumerate(keys):
    vs=[r[i] for r in rows[:64]]; s=summary['effects'][key]
    assert abs(mean(vs)/1e6-s['mean'])<=0.500001e-6,key
    # Exact outcome counts can differ if a nonzero effect rounds to zero.
    assert sum(v>0 for v in vs)<=s['win'] and sum(v<0 for v in vs)<=s['loss'],key
for i,(r,p) in enumerate(zip(rows[:64],pilot['pilot'])):
    assert p['unit_id']==str(82001+i)
    assert p['paired_effect']==f'{r[0]}/1000000'
    assert p['sham_effects']==[f'{r[8]}/1000000',f'{-r[8]}/1000000']
assert pilot['external_sham_floor']==f'{max(abs(r[8]) for r in rows[64:])}/1000000'
print('PASS: 128 family rows, eight registered contrasts, primary and paired sham receipts, calibration maximum')
path=Path(sys.argv[1]) if len(sys.argv)>1 else SOURCE/'rows.json'
if path.exists():
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='1ff5ecb6a1b3ef4ea6d5d4a3ba10f3f49f7629b8e590ce3c61ca8f7ba4292fff'
    full=json.loads(path.read_text()); seeds=(801,802,803)
    def v(r,a,d,k='reward'):return mean(r['models'][a+str(s)][k][d-1] for s in seeds)
    def sh(r,j):return mean(r['models']['R'+str(s)]['shams'][j]['reward'] for s in seeds)
    def enc(r):
        z=v(r,'R',6);a=z-v(r,'R',3)
        return tuple(round(x*1e6) for x in [a,z-v(r,'U',6),z-v(r,'P',6),z-r['fixed'],z-r['entropy'],v(r,'R',6,'query_only')-v(r,'R',3,'query_only'),a,z-(sh(r,0)+sh(r,1))/2,sh(r,0)-sh(r,1)])
    assert [enc(r) for split in ('dev','calibration') for r in full[split]]==rows
    assert len(full['dev'])==len(full['calibration'])==64
    for split in ('dev','calibration'):
        for r in full[split]:
            assert len(r['models'])==9
            for m in r['models'].values():
                assert len(m['actions'])==6 and all(len(a)==8 for a in m['actions'])
    for a in ('R','U','P'):
        for k in ('recovery','corruption','optimal3','optimal6','changed_branches'):
            assert sum(r['models'][a+str(s)][k] for r in full['dev'] for s in seeds)==summary['summary']['routing'][a][k]
    print('PASS: full action rows SHA-256, all 128x9x6x8 policy records, recovery and corruption receipts')
else:
    print('Full action rows not present; run.py regenerates them, then supply path as argument.')
