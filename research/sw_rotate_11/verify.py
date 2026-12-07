"""Audit compact decision receipts; optional full deterministic replay digest check."""
import ast,base64,hashlib,itertools as it,json,sys,zlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
read=lambda n:json.loads((ROOT/n).read_text())
summary=read('summary.json');pilot=read('pilot.json')
N=8;X=256;E=10;SEEDS=(1101,1102,1103)
STATES=np.arange(X);Z=1.-2.*((STATES[:,None]>>np.arange(N))&1)
BASE=[240,204,170,15,240<<8,204<<8,170<<8,15<<8]
LOW=[sum(1<<j for j in c) for k in (1,2,3) for c in it.combinations(range(16),k)]
# Load only pure public graph generation functions from the locked runner.
tree=ast.parse((ROOT/'run.py').read_text());ns=globals().copy()
for node in tree.body:
    if isinstance(node,ast.FunctionDef) and node.name in ('code','law','family'):
        exec(compile(ast.Module(body=[node],type_ignores=[]),'run.py','exec'),ns)
family=ns['family']
keys=sorted(['BP1','BP2','BP4','BP8','J','M','direct','fixed','path']+[f'{m}{s}_{d}' for m in 'PRU' for s in SEEDS for d in range(1,5)])
raw=zlib.decompress(base64.b64decode((ROOT/'actions.zlib.b64').read_text()))
assert len(keys)==45 and len(raw)==46080 and hashlib.sha256(raw).hexdigest()=='6a821769f19596cd87008bda5ad290e6340d5f9532a1cc18e5792fd22e515448'
arr=np.frombuffer(raw,dtype=np.uint8).reshape(128,len(keys),N);assert arr.max()<24
rows=[]
for i,seed in enumerate([*range(113001,113065),*range(114001,114065)]):
    f=family(seed);C=f['C'];a=2*f['qr']-1;q=arr[i]//3;s=arr[i].astype(int)%3-1
    true=C[np.arange(N)[None,:],q];r=.5+.5*a[q]*s*true;qo=.5+.5*a[q]*abs(true)
    assert np.max(abs(r[keys.index('J')]-(.5+.5*np.max(abs(C*a[None,:]),axis=1))))<1e-12
    assert np.all(r[keys.index('M')]==.5)
    assert abs(r[keys.index('fixed')].mean()-max(np.mean(.5+.5*a[j]*abs(C[:,j])) for j in range(N)))<1e-12
    rows.append(dict(seed=seed,reward=dict(zip(keys,r)),query=dict(zip(keys,qo))))
D,C=rows[:64],rows[64:]
def val(r,k,field='reward'):
    if k[0] in 'RUP' and len(k)==2:return np.mean([r[field][f'{k[0]}{s}_{k[1]}'].mean() for s in SEEDS])
    return r[field][k].mean()
for k,v in summary['summary'].items():
    assert abs(np.mean([val(r,k) for r in D])-v['mean'])<1e-12,k
    assert abs(np.mean([val(r,k,'query') for r in D])-v['qmean'])<1e-12,k
for k,v in summary['effects'].items():
    a,b=k.split('-');x=np.array([val(r,a)-val(r,b) for r in D])
    assert abs(x.mean()-v['mean'])<1e-12 and int(sum(x>1e-10))==v['win'] and int(sum(abs(x)<=1e-10))==v['tie'] and int(sum(x< -1e-10))==v['loss'],k
sh=lambda r:[r['reward'][f'R{s}_4'].mean()-r['reward']['R1101_4'].mean() for s in SEEDS[1:]]
frac=lambda x:f'{round(x*1e6)}/1000000'
for r,p in zip(D,pilot['pilot']):
    assert p['unit_id']==str(r['seed']) and p['paired_effect']==frac(val(r,'R4')-val(r,'BP4')) and p['sham_effects']==[frac(x) for x in sh(r)]
assert pilot['external_sham_floor']==frac(max(abs(x) for r in C for x in sh(r)))
route={k:dict(recovery=0,corruption=0,optimal0=0,optimal1=0) for k in ('R4-BP4','R4-R2')}
for r in D:
    j=r['reward']['J']
    for s in SEEDS:
        post=abs(r['reward'][f'R{s}_4']-j)<1e-10
        for k,b in [('R4-BP4','BP4'),('R4-R2',f'R{s}_2')]:
            pre=abs(r['reward'][b]-j)<1e-10;v=route[k];v['recovery']+=int(sum(~pre&post));v['corruption']+=int(sum(pre&~post));v['optimal0']+=int(sum(pre));v['optimal1']+=int(sum(post))
assert route==summary['routing']
print('PASS: 128 families, 46080 action receipts, every reward and query-only aggregate, eight contrasts, recovery/corruption and all preflight pairs; MAE/weights require full replay.')
if len(sys.argv)>1:
    expected={'summary.json':'077808798174f8d83adf307e9f9bb4cf5a175500ce01b4a3060c95b75b666a17','pilot.json':'fb6833db90f97f40ead1789ac87d28a770a8cee911c85266eb765c117e50b9b2','rows.json':'91b7dd80eef5493864f4aca3dcfa7518af980e8a6daf4197c550630c647ab084','weights.json':'487ff51cc872d3097e5d2ab945ff691f97eb6a546be78716691f6961347c4ce5'}
    for n,h in expected.items():assert hashlib.sha256((Path(sys.argv[1])/n).read_bytes()).hexdigest()==h,n
    print('PASS: full replay bytes including MAEs, public graphs, raw rewards, and weights')
