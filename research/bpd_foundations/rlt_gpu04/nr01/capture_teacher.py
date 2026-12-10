"""CPU-only capture of the original GPU01 teacher used by GPU04."""
import argparse
import inspect
import os
from pathlib import Path
import subprocess
import sys

from diagnose import Capture, PIN, ROOTS, SOURCE, fingerprint

CHECKPOINTS = (1,2,4,8,16,32,64,96,128)


def capture_teacher(teacher, torch, seed, steps):
    """Trace the pinned function at its original lines; optimizer is unmodified."""
    cap=Capture(); handles=[]; lines,start=inspect.getsourcelines(teacher)
    def anchor(prefix):
        found=[start+i for i,line in enumerate(lines) if line.strip().startswith(prefix)]
        if len(found)!=1: raise ValueError('unexpected teacher source: '+prefix)
        return found[0]
    init=anchor('m=PureSudokuTRM(')
    opt=anchor('opt=torch.optim.AdamW(')
    loop=anchor('for _ in range(steps):')
    wanted=tuple(i for i in CHECKPOINTS if i<=steps)
    def local(frame,event,arg):
        if event=='line':
            v=frame.f_locals
            if frame.f_lineno==init:
                cap.add('00_identity',tokens=v['tokens'],cpu_rng=torch.get_rng_state())
            if frame.f_lineno==opt: cap.model('01_teacher_init',v['m'])
            if frame.f_lineno==loop and not handles:
                handles.append(cap.watch('02_teacher_step',v['m'],v['opt'],wanted))
        return local
    def trace(frame,event,arg):
        return local if event=='call' and frame.f_code is teacher.__code__ else None
    if sys.gettrace() is not None: raise RuntimeError('existing tracer; refusing to replace')
    sys.settrace(trace)
    try: m,tokens,tr,dev,lens,loss,history=teacher(seed,steps)
    finally:
        sys.settrace(None)
        for handle in handles: handle.remove()
    cap.add('03_teacher_final',history=history)
    cap.model('03_teacher_final',m)
    for name,rows in (('train',tr),('held',dev)):
        cap.add('04_prefix_states',**dict(zip((name+'_H',name+'_L',name+'_state'),rows)))
    cap.model('05_lens_init',lens)
    cap.add('05_lens_init',cpu_rng=torch.get_rng_state())
    plan=['00_identity','01_teacher_init',*(f'02_teacher_step/{i:03d}' for i in wanted),'03_teacher_final','04_prefix_states','05_lens_init']
    return cap,plan


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--checkout',required=True,type=Path); p.add_argument('--root',type=int,choices=ROOTS,default=1262410); p.add_argument('--out',required=True,type=Path); a=p.parse_args()
    checkout=a.checkout.resolve()
    if subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()!=PIN: p.error('checkout must be pinned execution commit')
    if subprocess.check_output(['git','-C',str(checkout),'status','--porcelain','--untracked-files=no'],text=True).strip(): p.error('pinned checkout has tracked modifications')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path.insert(0,str(checkout))
    import torch
    from research.bpd_foundations.rlt_gpu04.gym import source_digest
    from research.bpd_foundations.rlt_gpu01.gym import teacher
    if source_digest()!=SOURCE: p.error('execution source digest mismatch')
    if not Path(inspect.getfile(teacher)).resolve().is_relative_to(checkout): p.error('teacher imported outside pinned checkout')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_math_sdp(True); torch.backends.cuda.enable_cudnn_sdp(False)
    cap,plan=capture_teacher(teacher,torch,a.root,8 if a.root==1262499 else 128)
    cap.save(a.out,a.root,fingerprint(torch),SOURCE,plan)


if __name__=='__main__': main()
