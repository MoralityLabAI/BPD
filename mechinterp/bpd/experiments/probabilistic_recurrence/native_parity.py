"""Native parity gate: externally enforce resources before using results scientifically."""
import argparse, hashlib, json, time
from pathlib import Path
import torch
from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM
from mechinterp.bpd.experiments.probabilistic_recurrence.native_ops import transition_jvp, transition_vjp


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); args=p.parse_args()
    digest=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != '932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3':
        raise ValueError('checkpoint SHA mismatch')
    torch.set_num_threads(1); torch.manual_seed(4021)
    m=PureSudokuTRM.from_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=False),dtype=torch.float32)
    for p in m.parameters(): p.requires_grad_(False)
    inputs=torch.ones((1,81),dtype=torch.long)
    x=m.encode_inputs(inputs); state=m.init_states(1)
    tangent=tuple(torch.randn_like(s) / s.numel()**.5 for s in state)
    cotangent=tuple(torch.randn_like(s) / s.numel()**.5 for s in state)
    step=lambda h,l:m.act_step(h,l,x,grad_last_only=False)
    start=time.perf_counter()
    with torch.no_grad(): reference=step(*state)
    with torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=False):
        with torch.no_grad():
            math_reference=step(*state)
            zero_replay=step(*(s + torch.zeros_like(s) for s in state))
        y,dy=transition_jvp(step,state,tangent)
        _,back=transition_vjp(step,state,cotangent)
        eps=.01
        plus=step(*(s+eps*t for s,t in zip(state,tangent)))
        minus=step(*(s-eps*t for s,t in zip(state,tangent)))
    baseline=max(float((a-b).abs().max()) for a,b in zip(reference,y))
    num=sum(float(((a-b)/(2*eps)-d).square().sum()) for a,b,d in zip(plus,minus,dy))**.5
    den=sum(float(d.square().sum()) for d in dy)**.5
    lhs=sum(float((a*b).sum()) for a,b in zip(dy,cotangent)); rhs=sum(float((a*b).sum()) for a,b in zip(tangent,back))
    result={'checkpoint_sha256':digest,'backend_state_max_abs':baseline,'math_primal_bitwise_equal':all(torch.equal(a,b) for a,b in zip(math_reference,y)),'zero_edit_bitwise_equal':all(torch.equal(a,b) for a,b in zip(math_reference,zero_replay)),'backend_logit_max_abs':float((m.digit_logits(reference[0])-m.digit_logits(y[0])).abs().max()),'jvp_fd_relative_l2':num/max(den,1e-30),'adjoint_relative_error':abs(lhs-rhs)/max(abs(lhs),abs(rhs),1e-30),'seconds':time.perf_counter()-start,'state_order':['z_h','z_l'],'evidence':'parity only; all-blank engineering input, not a Sudoku root'}
    print(json.dumps(result),flush=True)

if __name__=='__main__': main()
