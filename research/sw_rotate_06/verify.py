"""Reconstruct and verify archived policies and teacher exports without fitting models."""
import ast, base64, hashlib, itertools as it, json, random, zlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results' if (ROOT/'results'/'summary.json').exists() else ROOT
OUT=ROOT/'decoded'; OUT.mkdir(exist_ok=True)
# The locked runner defines the generator; execute only its two pure functions.
P=list(it.permutations(range(4)))
tree=ast.parse((ROOT/'run.py').read_text())
ns=dict(P=P,random=random)
for node in tree.body:
    if isinstance(node,ast.FunctionDef) and node.name in ('family','inputs'):
        exec(compile(ast.Module(body=[node],type_ignores=[]),'run.py','exec'),ns)
family,inputs=ns['family'],ns['inputs']
roster=list(range(576)); random.Random(60601).shuffle(roster)
assert len(set(roster[:512]))==512
families=[family(i) for i in roster[:512]]
splits={'train':families[:384],'dev':families[384:448],'calibration':families[448:512]}
raw=zlib.decompress(base64.b64decode((RESULTS/'actions.zlib.b64').read_text()))
assert len(raw)==128*36
keys=['R6101','FF6101','R6102','FF6102','R6103','FF6103']
def reward(f,js):
    assert all(f['eligible'][j] for j in js)
    return 512+sum(f['score'][y][j] for y,j in enumerate(js))
rows={};offset=0
for split in ('dev','calibration'):
    rows[split]=[]
    for f in splits[split]:
        x=int.from_bytes(raw[offset:offset+36],'big'); offset+=36
        actions=[(x>>(3*(95-i)))&7 for i in range(96)]
        sel={k:[actions[16*i+4*d:16*i+4*d+4] for d in range(4)] for i,k in enumerate(keys)}
        rr={k:[reward(f,v) for v in vs] for k,vs in sel.items()}
        shuffled=reward(f,[f['labels'][(y+1)%4] for y in range(4)])
        entropy=reward(f,[max((j for j in range(8) if f['eligible'][j]),key=lambda j:f['quality'][j])]*4)
        rnd=512+sum(sum(v for v in s if v>=0)/sum(f['eligible']) for s in f['score'])
        rows[split].append(dict(id=f['id'],actions=sel,rewards=rr,teacher=f['teacher'],full=f['full'],fixed=f['fixed'],shuffled=shuffled,entropy=entropy,random=rnd,labels=f['labels']))
(OUT/'rows.json').write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
for split,fs in splits.items():
    with (OUT/f'{split}_teacher.jsonl').open('w') as o:
        for f in fs:
            for y in range(4):o.write(json.dumps({'family':f,'report':y,'x':inputs(f,y),'label':f['labels'][y],'values':f['score'][y]},separators=(',',':'))+'\n')
expected={'rows.json':'9114071480f77d7a18ae45c06c6d0e2823656366c89593354c79db1f0cab8d2c','train_teacher.jsonl':'c8bde977aa748ab5ec346c45c3db898f3471b7c3f8740bbac9508e6f4380feef','dev_teacher.jsonl':'f1d96c44806ba304f273913d2d1df182aa39c11bc9cebcb7124ec15a840d5b9a','calibration_teacher.jsonl':'9ac5c7b20e71e37ce6b6b0e05a9b3c483063f1060e4cc1606c72180e62972d51'}
for name,digest in expected.items():
    assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==digest,name
pilot=json.loads((RESULTS/'pilot.json').read_text())
def v(r,m,d):return sum(r['rewards'][m+str(s)][d-1] for s in [6101,6102,6103])
def sham(r):return [(r['rewards']['R'+str(s)][3]-r['rewards']['R6101'][3])*3 for s in [6102,6103]]
assert len(pilot['pilot'])==64
for r,p in zip(rows['dev'],pilot['pilot']):
    assert p==dict(unit_id=str(r['id']),paired_effect=f'{v(r,"R",4)-v(r,"FF",4)}/3072',sham_effects=[f'{s}/3072' for s in sham(r)])
assert pilot['external_sham_floor']==f'{max(abs(x) for r in rows["calibration"] for x in sham(r))}/3072'
print('PASS: 128 family receipts, 12,288 decisions, 2,048 teacher histories, 64 primary pairs and calibration sham floor; byte-identical row and teacher exports')
