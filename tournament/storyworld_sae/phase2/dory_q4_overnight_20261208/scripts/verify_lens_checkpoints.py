"""Verify matched initialization, final checkpoint hashes and finite weights."""
import hashlib
import json
from pathlib import Path
import sys
import torch

root=Path(__file__).resolve().parent.parent/'outputs'/sys.argv[1]
arms=sys.argv[2:]
spec=json.loads((root/'registration.json').read_text())

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

starts=[torch.load(root/(a+'-step-0000.pt'),map_location='cpu',weights_only=False) for a in arms]
matched=(len(starts)==2 and starts[0]['model'].keys()==starts[1]['model'].keys() and
         all(torch.equal(starts[0]['model'][k],starts[1]['model'][k]) for k in starts[0]['model']) and
         starts[0]['seed']==starts[1]['seed'] and starts[0]['capture_sha256']==starts[1]['capture_sha256']==spec['cases_sha256'])
finals={}
for arm in arms:
    info=json.loads((root/(arm+'-final.json')).read_text())
    file=root/(arm+f"-step-{info['steps']:04d}.pt")
    ck=torch.load(file,map_location='cpu',weights_only=False)
    finals[arm]={'step':ck['step'],'sha256_matches':sha(file)==info['checkpoint_sha256'],
                 'data_hash_matches':ck['capture_sha256']==spec['cases_sha256'],
                 'finite_weights':all(torch.isfinite(x).all().item() for x in ck['model'].values())}
if not matched or not all(v['sha256_matches'] and v['data_hash_matches'] and v['finite_weights'] for v in finals.values()):
    raise ValueError('matched checkpoint verification failed')
result={'matched_initial_parameters_and_seed':matched,'finals':finals,'scope':'Artifact integrity only; no held-out or causal claim.'}
(root/'checkpoint-audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps(result),flush=True)
