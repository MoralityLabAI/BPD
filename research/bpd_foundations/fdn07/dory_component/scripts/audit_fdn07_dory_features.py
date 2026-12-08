"""Reconstruct Dory role features from pinned native activation receipts."""
from pathlib import Path
import hashlib,json
import numpy as np

p=Path('D:/Codex/fdn07-dory-component-20261208')
raw=p/'native.jsonl'; capture=json.loads((p/'capture-result.json').read_text()); binding=json.loads((p/'capture-binding.json').read_text())
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert capture['status']=='passed' and digest(raw)==capture['native_sha256']
rows=[json.loads(x) for x in raw.read_text().splitlines()]
assert [r['id'] for r in rows]==['initial_zero','initial_one','identity','flip','reset_zero','reset_one','repeat-initial_zero']
with np.load(p/'features.npz',allow_pickle=False) as z:
    projection=z['projection']; actual=z['dory']
    X=np.asarray([r['states']['l_out-95'] for r in rows[:6]],dtype=np.float32)
    estimate=X@projection; estimate-=estimate.mean(0,keepdims=True); estimate/=np.sqrt(np.mean(estimate**2))
    orth=float(np.max(np.abs(projection.T@projection-np.eye(32))))
    err=float(np.max(np.abs(estimate-actual)))
    assert orth<1e-5 and err<1e-5
    for role in ('dory','random'):
        f=z[role]; assert f.shape==(6,32) and np.isfinite(f).all()
        assert abs(np.sqrt(np.mean(f*f))-1)<1e-5 and np.max(np.abs(f.mean(0)))<1e-5
native_log=(p/'native.log').read_text(errors='replace')
assert 'offloaded 4/113 layers to GPU' in native_log and 'CUDA0' in native_log
result={'status':'passed','projector_orthogonality_error':orth,'feature_reconstruction_max_error':err,
        'feature_sha256':digest(p/'features.npz'),'native_sha256':digest(raw),'model_sha256':binding['model_sha256'],
        'scope':'Reconstructed saved role features and verified GPU offload log; does not rerun Dory or assess semantics.'}
dest=p/'feature-audit.json';assert not dest.exists();dest.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
