"""Diagnose max-loss branch changes and local derivatives on all fixed roots."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.func import functional_call
from research.bpd_foundations.rlt01.lens import Lens
from research.bpd_foundations.rlt_gpu01.gym import digest,rollout,labels,losses,REV2
from research.bpd_foundations.overnight3050.export_depth_transfer import configure,teacher,DEV
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--export',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();configure()
    rec=json.loads((a.export/'export.json').read_text(encoding='utf8'));old_audit=json.loads((a.export/'audit.json').read_text(encoding='utf8'))
    if rec['smoke'] or old_audit['passed'] or [r['seed'] for r in rec['roots']]!=list(DEV):raise ValueError('unexpected failure or root roster')
    if sha(a.export/'gradients.npz')!=rec['gradients_sha256'] or sha(a.original/'base.pt')!=rec['base_sha256']:raise ValueError('input mismatch')
    state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu');lens=Lens().double().eval();lens.load_state_dict(state)
    keys=sorted(state);sizes=[state[k].numel() for k in keys];shapes=[state[k].shape for k in keys]
    base=torch.cat([state[k].flatten() for k in keys]).double();gen=torch.Generator().manual_seed(91821)
    d32=torch.randn(base.shape,generator=gen);d32/=d32.norm();direction=d32.double()
    with np.load(a.export/'gradients.npz',allow_pickle=False) as z:grads=z['dev_gradients'].copy();roots=z['dev_roots'].copy()
    results=[]
    for item in rec['roots']:
        seed=item['seed'];model,tokens,(h,l,s),history,fidelity=teacher(seed)
        if digest(model)!=item['teacher_sha256']:raise ValueError('teacher hash mismatch')
        model.double();h,l,s=h[:8].double(),l[:8].double(),s[:8];target=1-s;gold=labels(target,tokens)
        def objective(vector):
            pieces=vector.split(sizes);params={k:q.reshape(shape) for k,q,shape in zip(keys,pieces,shapes)}
            logits=rollout(model,h,l,tokens,target,lambda x,y,j:functional_call(lens,params,(x,y))[-1],False)
            ce=F.cross_entropy(logits.transpose(1,2),gold,reduction='none')
            values=ce[:,REV2];top=torch.topk(values,k=2,dim=1).values
            active=values.argmax(dim=1);gap=top[:,0]-top[:,1]
            return losses(logits,gold).mean(),active.detach().tolist(),gap.detach().tolist()
        vector=base.clone().requires_grad_(True);value,active,gaps=objective(vector)
        exact=float(torch.autograd.grad(value,vector)[0]@direction)
        idx=np.flatnonzero(roots==seed);assert len(idx)==16
        original=float(grads[idx[0]]@d32.numpy());steps={}
        for step in (.01,.003,.001,.0003,.0001):
            with torch.no_grad():
                plus,ap,_=objective(base+step*direction);minus,am,_=objective(base-step*direction)
            steps[str(step)]={'central_difference':float((plus-minus)/(2*step)),'plus_active':ap,'minus_active':am,
                              'active_unchanged':ap==active and am==active}
        local=steps['0.0003'];fp_error=abs(original-exact);fd_error=abs(local['central_difference']-exact)
        passed=fp_error<=.0001 and fd_error<=.0001 and local['active_unchanged']
        results.append({'seed':seed,'teacher_hash_matches':True,'fp32_projection':original,'fp64_autograd_projection':exact,
                        'fp32_vs_fp64_abs_error':fp_error,'fd64_at_0.0003_abs_error':fd_error,
                        'base_active':active,'base_top_gap':gaps,'steps':steps,'local_check_passed':passed})
        print(json.dumps({'root_checked':seed,'count':len(results),'of':len(DEV),'local_check_passed':passed}),flush=True)
    passed=all(r['local_check_passed'] for r in results)
    out={'passed':passed,'scope':'post-failure supplemental local derivative check; original h=0.01 audit remains failed',
         'n_roots':len(results),'results':results,'export_sha256':sha(a.export/'export.json'),
         'failed_audit_sha256':sha(a.export/'audit.json'),'gradients_sha256':sha(a.export/'gradients.npz'),
         'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    if not passed:raise ValueError('supplemental local derivative check failed; witness retained')
if __name__=='__main__':main()
