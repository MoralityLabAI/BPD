#!/usr/bin/env python3
import hashlib,json
from pathlib import Path
from summarize import summarize
from calibrate import build,header
base=Path(__file__).resolve().parent
manifest=json.loads((base/'manifest.json').read_text())
def verify(p,md):
 b=p.read_bytes()
 assert len(b)==md['bytes'],p
 assert hashlib.sha256(b).hexdigest()==md['sha256'],p
 assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==md['git_blob'],p
for n,md in manifest['files'].items():verify(base/n,md)
prior=base.parent/'ldt29_native_verification'
verify(prior/'bench.cpp',manifest['prior_native_source'])
cal=build([prior/'receipts/xeon_8k.csv',prior/'receipts/xeon_64k.csv'])
assert json.dumps(cal,indent=2)+'\n'==(base/'calibration.json').read_text()
assert header(cal)==(base/'calibration.h').read_text()
s=summarize(base/'receipts/native.csv',4,5,24)
assert s==json.loads((base/'summary.json').read_text())
c=s['checks']
assert manifest['exit_status']==0
assert manifest['stderr']==f"coverage_checks={c['coverage_checks']} proof_checks={c['proof_checks']} support_checks={c['support_checks']}"
assert c==dict(rows=2560,proof_checks=61440,coverage_checks=277770240,support_checks=18432)
print(json.dumps({'verified':True,**c}))
