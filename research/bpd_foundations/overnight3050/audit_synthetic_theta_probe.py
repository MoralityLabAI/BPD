"""Recompute saved finite-difference and VJP errors for the synthetic Theta smoke."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

root=Path(sys.argv[1]);report=json.loads((root/'probe.json').read_text())
path=root/'jacobian_raw.npz'
assert hashlib.sha256(path.read_bytes()).hexdigest()==report['jacobian_sha256']
with np.load(path,allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
assert all(np.isfinite(x).all() for x in a.values())
fine=a['jacobian'].astype(np.float64);coarse=a['coarse'].astype(np.float64)
vjp=a['vjp'].astype(np.float64);fd=a['finite_difference'].astype(np.float64)
half=float(np.linalg.norm(coarse-fine)/max(np.linalg.norm(fine),1e-12))
error=float(np.linalg.norm(vjp-fd)/max(np.linalg.norm(vjp),1e-12))
directions=a['directions'].reshape(16,-1).astype(np.float64)
ortho=float(np.max(np.abs(directions@directions.T-np.eye(16))))
assert abs(half-report['half_step_relative_error'])<1e-6
assert abs(error-report['vjp_relative_error'])<1e-6
assert half<=.05 and error<=.05 and ortho<1e-5
result={'status':'PASS','scope':'recomputation from saved random-model numerical witnesses; no model replay',
        'half_step_relative_error':half,'vjp_relative_error':error,
        'direction_orthogonality_max_abs_error':ortho,'jacobian_sha256':report['jacobian_sha256']}
if report.get('cpu_cuda_parity') is not None:
    parity=report['cpu_cuda_parity']; parity_path=root/'parity_raw.npz'
    assert hashlib.sha256(parity_path.read_bytes()).hexdigest()==parity['raw_sha256']
    with np.load(parity_path,allow_pickle=False) as z: values={k:z[k].copy() for k in z.files}
    pairs=[(values['cpu_z'],values['cuda_z']),(values['cpu_decode0'],values['cuda_decode0']),
           (values['cpu_decode1'],values['cuda_decode1'])]
    assert all(np.isfinite(a).all() and np.isfinite(b).all() and
               np.allclose(a,b,atol=parity['atol'],rtol=parity['rtol']) for a,b in pairs)
    maximum=max(float(np.max(np.abs(a-b))) for a,b in pairs)
    assert abs(maximum-parity['max_abs'])<1e-9
    result['parity_raw_sha256']=parity['raw_sha256'];result['cpu_cuda_max_abs_error']=maximum
(root/'independent-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
