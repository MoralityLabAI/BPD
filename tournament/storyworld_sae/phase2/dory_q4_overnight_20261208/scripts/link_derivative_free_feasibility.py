"""Bind the passed exact-forward feasibility check to the fixed pilot registration."""
import hashlib,json
from pathlib import Path
out=Path(__file__).resolve().parent.parent/'outputs/q4-extra-derivative-free'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
gate=json.loads((out/'feasibility.json').read_text())
if gate['status']!='passed' or gate['registration_sha256']!=sha(out/'registration.json'): raise ValueError('feasibility or registration mismatch')
path=out/'feasibility-link.json'
if path.exists(): raise FileExistsError('feasibility already linked')
path.write_text(json.dumps({'feasibility_sha256':sha(out/'feasibility.json'),'registration_sha256':sha(out/'registration.json')},indent=2)+'\n')
print('Derivative-free feasibility linked.')
