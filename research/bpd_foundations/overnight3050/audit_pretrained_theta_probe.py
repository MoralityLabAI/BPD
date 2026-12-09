"""Independently recompute numerical witnesses from a saved pretrained Theta probe."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--probe',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();report=json.loads((a.probe/'probe.json').read_text())
    if report['theta_parameter_count']!=216198784 or not report['engineering_pass'] or not report['exact_residual_init']:
        raise ValueError('unexpected pretrained probe or failed gate')
    path=a.probe/'jacobian_raw.npz'
    if sha(path)!=report['jacobian_sha256']:raise ValueError('Jacobian hash mismatch')
    with np.load(path,allow_pickle=False) as z:values={k:z[k].copy() for k in z.files}
    if not all(np.isfinite(x).all() for x in values.values()):raise ValueError('nonfinite witness')
    fine=values['jacobian'].astype(np.float64);coarse=values['coarse'].astype(np.float64)
    vjp=values['vjp'].astype(np.float64);fd=values['finite_difference'].astype(np.float64)
    half=float(np.linalg.norm(coarse-fine)/max(np.linalg.norm(fine),1e-12))
    error=float(np.linalg.norm(vjp-fd)/max(np.linalg.norm(vjp),1e-12))
    directions=values['directions'].reshape(16,-1).astype(np.float64)
    orthogonality=float(np.max(np.abs(directions@directions.T-np.eye(16))))
    if (abs(half-report['half_step_relative_error'])>=1e-6 or abs(error-report['vjp_relative_error'])>=1e-6 or
        half>.05 or error>.05 or orthogonality>=1e-5):raise ValueError('finite-difference/VJP witness mismatch')
    parity=report['cpu_cuda_parity'];parity_path=a.probe/'parity_raw.npz'
    if not parity or not parity['passed'] or sha(parity_path)!=parity['raw_sha256']:raise ValueError('parity receipt mismatch')
    with np.load(parity_path,allow_pickle=False) as z:stored={k:z[k].copy() for k in z.files}
    pairs=[(stored['cpu_z'],stored['cuda_z']),(stored['cpu_decode0'],stored['cuda_decode0']),
           (stored['cpu_decode1'],stored['cuda_decode1'])]
    if not all(np.isfinite(x).all() and np.isfinite(y).all() and np.allclose(x,y,atol=parity['atol'],rtol=parity['rtol']) for x,y in pairs):
        raise ValueError('CPU/CUDA witness mismatch')
    maximum=max(float(np.max(np.abs(x-y))) for x,y in pairs)
    if abs(maximum-parity['max_abs'])>=1e-9:raise ValueError('parity maximum mismatch')
    result={'status':'PASS','scope':'saved pretrained-Theta numerical witnesses; no model rerun or behavioral inference',
            'half_step_relative_error':half,'vjp_relative_error':error,'direction_orthogonality_max_abs_error':orthogonality,
            'cpu_cuda_max_abs_error':maximum,'jacobian_sha256':sha(path),'parity_raw_sha256':sha(parity_path),
            'probe_receipt_sha256':sha(a.probe/'probe.json'),'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
