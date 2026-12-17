"""Unscored rank-four engineering budget probe, not a development root."""
import argparse,hashlib,json,os,time
from pathlib import Path
os.environ['OMP_NUM_THREADS']='4'; os.environ['MKL_NUM_THREADS']='4'
import torch
from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM
from mechinterp.bpd.experiments.probabilistic_recurrence.native_ops import transition_jvp, hadamard_factor
p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--rank',type=int,choices=(4,8,16),default=4); a=p.parse_args()
sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
if sha!='932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3': raise ValueError('checkpoint SHA mismatch')
torch.set_num_threads(4); torch.manual_seed(7)
m=PureSudokuTRM.from_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=False),dtype=torch.float32)
for param in m.parameters(): param.requires_grad_(False)
x=m.encode_inputs(torch.ones((1,81),dtype=torch.long)); state=m.init_states(1)
step=lambda h,l:m.act_step(h,l,x,grad_last_only=False)
print('READY '+json.dumps({'phase':'start','checkpoint_sha256':sha,'scope':'unscored engineering','rank':a.rank,'threads':4,'factor':'signed_hadamard'}),flush=True)
t0=time.monotonic()
factor=hadamard_factor(sum(s.numel() for s in state),a.rank,seed=7,dtype=state[0].dtype)
cut=state[0].numel()
with torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=False):
    for i in range(a.rank):
        tangent=(factor[:cut,i].reshape_as(state[0]),factor[cut:,i].reshape_as(state[1]))
        _,dy=transition_jvp(step,state,tangent)
        print(json.dumps({'completed_jvps':i+1,'elapsed_seconds':time.monotonic()-t0}),flush=True)
