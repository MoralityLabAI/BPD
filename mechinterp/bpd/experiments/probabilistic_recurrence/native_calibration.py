"""Independent, unscored native numerical calibration; never reads task roots."""
import argparse, hashlib, json, math, os, platform, sys, time
from pathlib import Path
from contextlib import nullcontext
p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--threads',type=int,default=1); p.add_argument('--seed',type=int,default=4130); p.add_argument('--input',choices=['blank','pattern','random'],default='blank'); p.add_argument('--native-flash',action='store_true'); a=p.parse_args()
os.environ['OMP_NUM_THREADS']=str(a.threads); os.environ['MKL_NUM_THREADS']=str(a.threads)
t0=time.perf_counter(); import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM
from mechinterp.bpd.experiments.probabilistic_recurrence.native_ops import transition_jvp, transition_vjp
from mechinterp.bpd.experiments.probabilistic_recurrence.native_attention import NativeAttentionJVP

def push(step, state, tangent):
    with NativeAttentionJVP() if a.native_flash else nullcontext():
        return transition_jvp(step,state,tangent)

phases={'import_seconds':time.perf_counter()-t0}; torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
t=time.perf_counter(); h=hashlib.sha256()
with a.checkpoint.open('rb') as f:
    for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
sha=h.hexdigest(); phases['sha_seconds']=time.perf_counter()-t
if sha!='932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3': raise ValueError('checkpoint hash mismatch')
t=time.perf_counter(); m=PureSudokuTRM.from_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=False),dtype=torch.float32).eval()
for p in m.parameters(): p.requires_grad_(False)
phases['load_seconds']=time.perf_counter()-t
t=time.perf_counter(); inputs=(torch.ones((1,81),dtype=torch.long) if a.input=='blank' else ((torch.arange(81).reshape(1,81)%10)+1 if a.input=='pattern' else torch.randint(1,11,(1,81),generator=torch.Generator().manual_seed(a.seed+910000))))
x=m.encode_inputs(inputs); state=m.init_states(1); step=lambda h,l:m.act_step(h,l,x,grad_last_only=False)
tan=tuple(torch.randn_like(s) for s in state); cot=tuple(torch.randn_like(s) for s in state)
def norm(xs): return math.sqrt(sum(float(x.double().square().sum()) for x in xs))
tan=tuple(v/norm(tan) for v in tan); cot=tuple(v/norm(cot) for v in cot)
phases['encode_seconds']=time.perf_counter()-t
with torch.no_grad():
    t=time.perf_counter(); default=step(*state); phases['default_seconds']=time.perf_counter()-t
with nullcontext() if a.native_flash else sdpa_kernel(SDPBackend.MATH):
    t=time.perf_counter()
    with torch.no_grad(): reference=step(*state); zero=step(*(v+torch.zeros_like(v) for v in state))
    phases['baseline_and_zero_seconds']=time.perf_counter()-t
    t=time.perf_counter(); primal,dy=push(step,state,tan); phases['jvp_seconds']=time.perf_counter()-t
    t=time.perf_counter(); _,back=transition_vjp(step,state,cot); phases['vjp_seconds']=time.perf_counter()-t
    t=time.perf_counter(); _,zero_jvp=push(step,state,tuple(torch.zeros_like(v) for v in state)); _,scaled_jvp=push(step,state,tuple(2*v for v in tan)); phases['linearity_seconds']=time.perf_counter()-t
    sweep=[]; t=time.perf_counter()
    with torch.no_grad():
        for eps in (0.1,0.03,0.01,0.003,0.001,0.0003):
            plus=step(*(v+eps*d for v,d in zip(state,tan))); minus=step(*(v-eps*d for v,d in zip(state,tan)))
            fd=tuple((u-v)/(2*eps) for u,v in zip(plus,minus)); error=norm(tuple(u-v for u,v in zip(fd,dy)))
            actual=norm(tuple((v+eps*d)-v for v,d in zip(state,tan)))
            sweep.append({'epsilon':eps,'delivered_state_norm':actual,'absolute_l2_error':error,'relative_l2_error':error/max(norm(dy),1e-30)})
    phases['finite_difference_seconds']=time.perf_counter()-t
lhs=sum(float((u*v).sum()) for u,v in zip(dy,cot)); rhs=sum(float((u*v).sum()) for u,v in zip(tan,back))
log_a=m.digit_logits(default[0]); log_b=m.digit_logits(reference[0]); top=log_a.topk(2,dim=-1).values; margin=top[...,0]-top[...,1]
delta=float((log_a-log_b).abs().max()); mismatch=(log_a.argmax(-1)!=log_b.argmax(-1))
result={'schema':'PF-BPD-01/calibration/v1','jvp_backend':'native_cpu_flash' if a.native_flash else 'math','checkpoint_sha256':sha,'torch_version':torch.__version__,'python':sys.version,'cpu':platform.processor(),'threads':a.threads,'dtype':'float32','model_eval':not m.training,'seed':a.seed,'input':a.input,'state_order':['z_h','z_l'],'phases':phases,'math_primal_exact':all(torch.equal(u,v) for u,v in zip(reference,primal)),'zero_edit_exact':all(torch.equal(u,v) for u,v in zip(reference,zero)),'default_math_state_max_abs':max(float((u-v).abs().max()) for u,v in zip(default,reference)),'default_math_logit_max_abs':delta,'decision_mismatches':int(mismatch.sum()),'near_tie_count_2x_logit_error':int((margin<=2*delta).sum()),'minimum_top_margin':float(margin.min()),'jvp_norm':norm(dy),'zero_tangent_norm':norm(zero_jvp),'linearity_abs_l2':norm(tuple(x-2*y for x,y in zip(scaled_jvp,dy))),'adjoint_lhs':lhs,'adjoint_rhs':rhs,'adjoint_relative_original':abs(lhs-rhs)/max(abs(lhs),abs(rhs),1e-30),'adjoint_norm_scaled':abs(lhs-rhs)/(norm(dy)*norm(cot)+norm(tan)*norm(back)+1e-30),'fd_sweep':sweep}
print(json.dumps(result,sort_keys=True),flush=True)
