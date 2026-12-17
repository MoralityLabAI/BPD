"""Independent directional check of the recorded first chunk of each smoke root."""
import json, sys
from pathlib import Path
import numpy as np
import torch
from torch.func import functional_call
from research.bpd_foundations.rlt01.lens import Lens
from research.bpd_foundations.rlt_gpu01.gym import teacher, rollout, labels, losses, digest

torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
root = Path(sys.argv[1]); steps = int(sys.argv[2]) if len(sys.argv)>2 else 8
rec = json.loads((root/'export.json').read_text())
state = torch.load(root/'base.pt', weights_only=True, map_location='cpu')
model = Lens().float().eval(); model.load_state_dict(state)
keys = sorted(state); shapes = [state[k].shape for k in keys]
sizes = [state[k].numel() for k in keys]
base = torch.cat([state[k].flatten() for k in keys])
gen = torch.Generator().manual_seed(91821)
direction = torch.randn(base.shape, generator=gen); direction /= direction.norm()
with np.load(root/'gradients.npz', allow_pickle=False) as data:
    groups = {k:data[k].copy() for k in data.files}
results=[]
for item in rec['roots']:
    seed = item['seed']; group = item['group']
    m, tokens, _, (h,l,s), _, _, _ = teacher(seed, steps)
    assert digest(m)==item['teacher_sha256']
    h,l,s=h[:8],l[:8],s[:8]; target=1-s
    def objective(vector):
        pieces=vector.split(sizes); params={k:p.reshape(shape) for k,p,shape in zip(keys,pieces,shapes)}
        logits=rollout(m,h,l,tokens,target,lambda x,y,j:functional_call(model,params,(x,y))[-1],False)
        return float(losses(logits,labels(target,tokens)).mean().detach())
    rows=np.flatnonzero(groups[group+'_roots']==seed); assert len(rows)==(2 if steps==8 else 16)
    projected=float(groups[group+'_gradients'][rows[0]] @ direction.numpy())
    fd={str(step):(objective(base+step*direction)-objective(base-step*direction))/(2*step) for step in (.03,.01,.003)}
    results.append({'seed':seed,'group':group,'teacher_hash_matches':True,'gradient_dot_direction':projected,'central_differences':fd,'absolute_error_h_0.01':abs(fd['0.01']-projected)})
report={'scope':'first gradient chunk per root; engineering audit, not a behavioral result','teacher_steps':steps,'results':results,'max_absolute_error_h_0.01':max(x['absolute_error_h_0.01'] for x in results)}
print(json.dumps(report,indent=2))
if report['max_absolute_error_h_0.01'] > 0.001: raise SystemExit(1)
