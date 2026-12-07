"""Inspect checkpoint integrity and physical translator displacement on fit captures."""
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

root=Path(__file__).resolve().parent.parent/'outputs'/'q4-expanded-lens-pilot'
spec=json.loads((root/'registration.json').read_text())
rows=[json.loads(s) for s in (root/'fit-captures.jsonl').read_text().splitlines()]
X=torch.tensor(np.asarray([r['state'] for r in rows],dtype=np.float32))
sites=torch.tensor([spec['sites'].index(r['site']) for r in rows])
inputs=torch.cat((X,F.one_hot(sites,num_classes=6).float()),dim=1)
report={}
for arm in ('forward','swap_consistency'):
    ck=torch.load(root/(arm+'-step-1024.pt'),map_location='cpu',weights_only=False)
    if ck['step']!=1024 or ck['capture_sha256']!=spec['cases_sha256']:
        raise ValueError('checkpoint provenance mismatch')
    state=ck['model']
    if not all(torch.isfinite(v).all() for v in state.values()): raise ValueError('nonfinite weights')
    with torch.no_grad():
        hidden=F.gelu(F.linear(inputs,state['inp.weight'],state['inp.bias']))
        raw=F.linear(hidden,state['out.weight'],state['out.bias'])
        delta=(.2/math.sqrt(2560))*torch.tanh(raw)
        ratio=(torch.linalg.vector_norm(delta,dim=1)/torch.linalg.vector_norm(X,dim=1)).numpy()
        sat=(raw.abs()>1.83178).float().mean(dim=1).numpy()  # abs(tanh(raw)) > .95
    by_family=defaultdict(list)
    for row,r,s in zip(rows,ratio,sat): by_family[row['family']].append((float(r),float(s)))
    report[arm]={'median_displacement_over_state_norm':float(np.median(ratio)),
                 'max_displacement_over_state_norm':float(np.max(ratio)),
                 'mean_saturated_coordinate_fraction':float(np.mean(sat)),
                 'by_family':{k:{'median_displacement_over_state_norm':float(np.median([z[0] for z in vals])),
                                 'mean_saturated_coordinate_fraction':float(np.mean([z[1] for z in vals]))} for k,vals in by_family.items()}}
(root/'displacement-audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print(json.dumps(report),flush=True)
