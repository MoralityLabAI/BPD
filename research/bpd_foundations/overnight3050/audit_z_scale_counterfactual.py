"""Reconstruct teachers and audit fixed z-times-eight first-chunk derivatives."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.func import functional_call
from research.bpd_foundations.rlt01.lens import Lens
from research.bpd_foundations.rlt_gpu01.gym import teacher as old_teacher,digest,rollout,labels,losses
from research.bpd_foundations.overnight3050.export_depth_transfer import configure
from research.bpd_foundations.overnight3050.export_depth_paired import teacher as fresh_teacher
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--export',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();configure()
    rec=json.loads((a.export/'export.json').read_text(encoding='utf8'))
    if not rec['baseline_replay_passed'] or rec['baseline_max_abs_replay_error']>1e-5 or sha(a.export/'gradients.npz')!=rec['gradients_sha256'] or sha(a.original/'base.pt')!=rec['base_sha256']:raise ValueError('input mismatch')
    state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu');lens=Lens().float().eval();lens.load_state_dict(state);lens.E.register_forward_hook(lambda module,args,out:out*8)
    keys=sorted(state);sizes=[state[k].numel() for k in keys];shapes=[state[k].shape for k in keys]
    base=torch.cat([state[k].flatten() for k in keys]);gen=torch.Generator().manual_seed(91821);direction=torch.randn(base.shape,generator=gen);direction/=direction.norm()
    with np.load(a.export/'gradients.npz',allow_pickle=False) as z:g=z['gradients'].copy();roots=z['roots'].copy();cohorts=z['cohort'].copy();mult=z['multipliers'].copy()
    if mult.tolist()!=[1,8]:raise ValueError('multiplier mismatch')
    results=[]
    for item in rec['roots']:
        cohort=item['cohort'];seed=item['seed']
        if cohort=='original_dev':model,tokens,_,(h,l,s),_,_,_=old_teacher(seed,128)
        else:model,tokens,(h,l,s),_,_,_=fresh_teacher(seed)
        if digest(model)!=item['teacher_sha256']:raise ValueError('teacher digest mismatch')
        h,l,s=h[:8],l[:8],s[:8];target=1-s
        def objective(vector):
            pieces=vector.split(sizes);params={k:q.reshape(shape) for k,q,shape in zip(keys,pieces,shapes)}
            logits=rollout(model,h,l,tokens,target,lambda x,y,j:functional_call(lens,params,(x,y))[-1],False)
            return float(losses(logits,labels(target,tokens)).mean().detach())
        ix=np.flatnonzero((roots==seed)&(cohorts==cohort))
        if len(ix)!=16:raise ValueError('root chunk mismatch')
        projection=float(g[ix[0],1]@direction.numpy());fd={str(h):(objective(base+h*direction)-objective(base-h*direction))/(2*h) for h in (.03,.01,.003)}
        results.append({'cohort':cohort,'seed':seed,'teacher_sha256_matches':True,'projection':projection,'central_differences':fd,
                        'absolute_error_h_0.003':abs(fd['0.003']-projection)})
        print(json.dumps({'cohort':cohort,'root_audited':seed,'count':len(results)}),flush=True);del model
    maximum=max(x['absolute_error_h_0.003'] for x in results);passed=maximum<=.001
    out={'passed':passed,'scope':'one fixed multiplier-8 gradient direction per reconstructed root; no behavior','n_roots':len(results),
         'max_absolute_error_h_0.003':maximum,'results':results,'export_sha256':sha(a.export/'export.json'),
         'gradients_sha256':sha(a.export/'gradients.npz'),'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    if not passed:raise ValueError('multiplier-8 directional audit failed; witness retained')
if __name__=='__main__':main()
