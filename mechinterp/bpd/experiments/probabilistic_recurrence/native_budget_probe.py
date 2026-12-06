"""Unscored rank-four engineering budget probe, not a development root."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM
from mechinterp.bpd.experiments.probabilistic_recurrence.native_ops import transition_jvp
p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); a=p.parse_args()
sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
if sha!='932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3': raise ValueError('checkpoint SHA mismatch')
torch.set_num_threads(1); torch.manual_seed(7)
m=PureSudokuTRM.from_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=False),dtype=torch.float32)
for param in m.parameters(): param.requires_grad_(False)
x=m.encode_inputs(torch.ones((1,81),dtype=torch.long)); state=m.init_states(1)
step=lambda h,l:m.act_step(h,l,x,grad_last_only=False)
print('READY '+json.dumps({'phase':'start','checkpoint_sha256':sha,'scope':'unscored engineering','rank':4}),flush=True)
t0=time.monotonic()
with torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=False):
    for i in range(4):
        tangent=tuple(torch.randn_like(s)/s.numel()**.5 for s in state)
        _,dy=transition_jvp(step,state,tangent)
        print(json.dumps({'completed_jvps':i+1,'elapsed_seconds':time.monotonic()-t0}),flush=True)
