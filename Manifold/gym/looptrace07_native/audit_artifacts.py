"""Checkpoint-free replay of committed LT-07 adapter and state-response artifacts."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from .matched_controls import matched_output_controls
ROOT=Path(__file__).resolve().parent
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def relative(a,b): return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def main():
    torch.set_num_threads(1)
    fit=json.loads((ROOT/'fit_receipts/receipt.json').read_text())
    probe=json.loads((ROOT/'probe_receipts/receipt.json').read_text())
    ap=ROOT/'fit_receipts/adapter.npz'; rp=ROOT/'probe_receipts/responses.npz'
    assert digest(ap)==fit['adapter_sha256']==probe['adapter_sha256']
    assert digest(rp)==probe['response_sha256']
    assert fit['checkpoint_sha256']==probe['checkpoint_sha256']
    assert fit['fixture_sha256']==probe['fixture_sha256']
    with np.load(ap,allow_pickle=False) as a, np.load(rp,allow_pickle=False) as p:
        for pack in (a,p):
            assert all(np.isfinite(pack[k]).all() for k in pack.files)
        d=a['delta'].astype(np.float64)
        rebuilt=a['u_sigma'].astype(np.float64)@np.einsum('i,ijk->jk',a['coordinates'].astype(np.float64),a['projection'].astype(np.float64))@a['vh'].astype(np.float64)
        factor_error=relative(rebuilt,d); assert factor_error<2e-6
        sv=np.linalg.svd(d,compute_uv=False)
        assert np.sum(sv>sv[0]*1e-7)==fit['rank_bound']
        assert np.allclose(sv[:2],probe['direction_singular_values'],rtol=2e-6,atol=1e-8)
        fd=(p['fd_plus'].astype(np.float64)-p['fd_minus'].astype(np.float64))/(2*probe['fd_radius'])
        error=relative(fd,p['jvp'].astype(np.float64))
        assert abs(error-probe['jvp_relative_fd_error'])<1e-6
        for name,row in probe['rows'].items():
            assert abs(float(np.linalg.norm(p[name]))-row['displacement_l2'])<1e-5
        # No checkpoint inputs in the archive. Verify dose identities on independent
        # deterministic synthetic inputs, never claim a native control run.
        x=torch.randn(64,d.shape[1],generator=torch.Generator().manual_seed(70704),dtype=torch.float64)
        a0=torch.from_numpy(d); ref=(x@a0.T).norm(dim=-1)
        controls=[]
        for z,rec in matched_output_controls(a0.float()):
            v=(x@z.double().T).norm(dim=-1)
            err=float((v-ref).norm()/ref.norm())
            assert err<2e-6
            controls.append({**rec,'synthetic_per_input_dose_relative_error':err})
    corrected=json.loads((ROOT/'lt07b_fd_corrected/receipt.json').read_text())
    assert not corrected['derivative']['pass'] and not corrected['derivative']['resolved_signal']
    print(json.dumps({'scope':'archived artifact replay; synthetic dose checks only',
      'adapter_sha256':digest(ap),'responses_sha256':digest(rp),'factor_reconstruction_relative_error':factor_error,
      'state_jvp_relative_fd_error':error,'state_response_norms_verified':len(probe['rows']),
      'scalar_loss_gate':'unresolved','controls':controls},indent=2))
if __name__=='__main__': main()
