"""Inspect a stopped probe's partial CPU/CUDA parity arrays, without a pass claim."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
with np.load(a.input,allow_pickle=False) as z:
    pairs=[(z['cpu_z'],z['cuda_z']),(z['cpu_decode0'],z['cuda_decode0']),(z['cpu_decode1'],z['cuda_decode1'])]
    finite=all(np.isfinite(x).all() and np.isfinite(y).all() for x,y in pairs)
    close=finite and all(np.allclose(x,y,atol=2e-4,rtol=2e-4) for x,y in pairs)
    maximum=max(float(np.max(np.abs(x-y))) for x,y in pairs) if finite else None
r={'finite':finite,'allclose':close,'max_abs':maximum,'atol':2e-4,'rtol':2e-4,
   'input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),
   'scope':'partial witness only; stopped probe did not finish or write a complete receipt'}
a.out.write_text(json.dumps(r,indent=2)+'\n',encoding='utf8');print(json.dumps(r))
