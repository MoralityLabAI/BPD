"""Recheck CPU-only pretrained Theta numerical witnesses without claiming parity."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--probe',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--partial-parity',type=Path);a=p.parse_args()
    r=json.loads((a.probe/'probe.json').read_text(encoding='utf8'))
    assert r['theta_parameter_count']==216198784 and r['device']=='cpu' and r['engineering_pass'] and r['exact_residual_init'] and r['cpu_cuda_parity'] is None
    path=a.probe/'jacobian_raw.npz';assert sha(path)==r['jacobian_sha256']
    with np.load(path,allow_pickle=False) as z:values={k:z[k].copy() for k in z.files}
    assert all(np.isfinite(v).all() for v in values.values())
    fine=values['jacobian'].astype(np.float64);coarse=values['coarse'].astype(np.float64)
    back=values['vjp'].astype(np.float64);fd=values['finite_difference'].astype(np.float64)
    half=float(np.linalg.norm(coarse-fine)/max(np.linalg.norm(fine),1e-12))
    vjp=float(np.linalg.norm(back-fd)/max(np.linalg.norm(back),1e-12))
    directions=values['directions'].reshape(16,-1).astype(np.float64)
    orth=float(np.max(np.abs(directions@directions.T-np.eye(16))))
    assert abs(half-r['half_step_relative_error'])<1e-6 and abs(vjp-r['vjp_relative_error'])<1e-6 and half<=.05 and vjp<=.05 and orth<1e-5
    partial=None
    if a.partial_parity:
        with np.load(a.partial_parity,allow_pickle=False) as z:partial=float(np.max(np.abs(values['z0']-z['cpu_z'])))
    output={'status':'PASS_CPU_WITNESSES','half_step_relative_error':half,'vjp_relative_error':vjp,
            'direction_orthogonality_max_abs_error':orth,'partial_cpu_latent_max_abs_error':partial,
            'jacobian_sha256':sha(path),'probe_receipt_sha256':sha(a.probe/'probe.json'),
            'scope':'CPU numerical witnesses only; this run has no CUDA parity receipt'}
    a.out.write_text(json.dumps(output,indent=2)+'\n',encoding='utf8');print(json.dumps(output))
if __name__=='__main__':main()
