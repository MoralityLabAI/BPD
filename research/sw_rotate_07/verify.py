"""Reconstruct the original per-family receipts without training a model."""
import csv, hashlib, json
from pathlib import Path
P=Path(__file__).resolve().parent
rows={'calibration':[],'dev':[]}
for line in csv.DictReader((P/'compact.csv').open()):
    f={k:int(v) for k,v in line.items()}; t=f['teacher']; tr=[f['trunc_reward'],f['trunc_correct']]; rot=[f['rotated_reward'],f['rotated_correct']]
    arms={k+str(s):dict(depth=[[t,8]]*6,trunc=tr,identity=tr,rotated=rot,shams=[[t,8]]*2 if k=='R' else [],recovery=8-tr[1],corruption=0) for k in 'PRU' for s in [711,712,713]}
    rows['dev' if f['seed']<73000 else 'calibration'].append(dict(seed=f['seed'],teacher=t,fixed=f['fixed'],entropy=f['entropy'],arms=arms))
assert [r['seed'] for r in rows['dev']]==list(range(72001,72065))
assert [r['seed'] for r in rows['calibration']]==list(range(73001,73065))
raw=(json.dumps(rows,sort_keys=True,separators=(',',':'))+'\n').encode()
assert hashlib.sha256(raw).hexdigest()=='00f380e9d93b5968c5a5a590c58755bb57af6706a76ff8e4e3fb09b317f1a1a2'
(P/'decoded_rows.json').write_bytes(raw)
meta=json.loads((P/'summary.json').read_text()); pilot=json.loads((P/'pilot.json').read_text())
rr=rows['dev']; s=meta['summary']; den=64*4096
for k in ['teacher','fixed','entropy']:assert sum(r[k] for r in rr)/den==s[k]
for field in ['trunc','identity','rotated']:assert sum(r['arms']['R711'][field][0] for r in rr)/den==s[field]
assert sum(r['arms']['R711']['recovery'] for r in rr)*3==s['recovery']
assert s['corruption']==0
for k in 'PRU':assert s[k]==[dict(accuracy=1.,reward=s['teacher'])]*6
for r,p in zip(rr,pilot['pilot']):
    assert p==dict(unit_id=str(r['seed']),paired_effect=f'{3*(r["teacher"]-r["arms"]["R711"]["trunc"][0])}/12288',sham_effects=['0/12288']*2)
assert pilot['external_sham_floor']=='0/12288'
for name,e in meta['effects'].items():
    if name in ('R3-P3','R3-U3','R6-P6','R6-U6'):ds=[0]*64
    elif name in ('R6-fixed','R6-entropy'):ds=[r['teacher']-r[name.split('-')[1]] for r in rr]
    else:ds=[r['teacher']-r['arms']['R711']['trunc'][0] for r in rr]
    assert e==dict(mean=sum(ds)/den,win=sum(x>0 for x in ds),tie=sum(x==0 for x in ds),loss=sum(x<0 for x in ds))
print('PASS: 128 families, nine fits, six depths, all registered effects and shams; exact original row SHA-256')
