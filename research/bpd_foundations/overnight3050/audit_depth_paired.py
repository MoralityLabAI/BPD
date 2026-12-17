"""Audit paired shared initialization and sampled first-chunk gradients."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.func import functional_call
from research.bpd_foundations.rlt01.lens import Lens
from research.bpd_foundations.rlt_gpu01.gym import digest,rollout,labels,losses
from research.bpd_foundations.overnight3050.export_depth_transfer import configure,DEV,SMOKE
from research.bpd_foundations.overnight3050.export_depth_paired import teacher
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--export',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();configure()
    rec=json.loads((a.export/'export.json').read_text(encoding='utf8'));expected=SMOKE if rec['smoke'] else DEV
    if [x['seed'] for x in rec['roots']]!=list(expected) or sha(a.export/'gradients.npz')!=rec['gradients_sha256'] or sha(a.original/'base.pt')!=rec['base_sha256']:raise ValueError('input mismatch')
    state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu');lens=Lens().float().eval();lens.load_state_dict(state)
    keys=sorted(state);sizes=[state[k].numel() for k in keys];shapes=[state[k].shape for k in keys]
    base=torch.cat([state[k].flatten() for k in keys]);generator=torch.Generator().manual_seed(91821)
    direction=torch.randn(base.shape,generator=generator);direction/=direction.norm()
    with np.load(a.export/'gradients.npz',allow_pickle=False) as z:grad=z['dev_gradients'].copy();roots=z['dev_roots'].copy()
    results=[]
    for item in rec['roots']:
        seed=item['seed'];model,tokens,(h,l,s),history,fidelity,shared=teacher(seed)
        if digest(model)!=item['teacher_sha256'] or tokens.tolist()!=item['tokens'] or shared!=item['shared_initial_sha256']:raise ValueError('paired teacher or initialization mismatch')
        h,l,s=h[:8],l[:8],s[:8];target=1-s
        def objective(vector):
            pieces=vector.split(sizes);params={k:q.reshape(shape) for k,q,shape in zip(keys,pieces,shapes)}
            logits=rollout(model,h,l,tokens,target,lambda x,y,j:functional_call(lens,params,(x,y))[-1],False)
            return float(losses(logits,labels(target,tokens)).mean().detach())
        ix=np.flatnonzero(roots==seed)
        if len(ix)!=16:raise ValueError('chunk count mismatch')
        proj=float(grad[ix[0]]@direction.numpy());fd={str(h):(objective(base+h*direction)-objective(base-h*direction))/(2*h) for h in (.03,.01,.003)}
        results.append({'seed':seed,'teacher_sha256_matches':True,'shared_initial_sha256_matches':True,'gradient_dot_direction':proj,
                        'central_differences':fd,'absolute_error_h_0.01':abs(fd['0.01']-proj),
                        'absolute_error_h_0.003':abs(fd['0.003']-proj),'fidelity_matches':fidelity==item['held_prefix_classifier_accuracy']})
        print(json.dumps({'paired_root_audited':seed,'count':len(results),'of':len(expected)}),flush=True)
    maximum=max(x['absolute_error_h_0.003'] for x in results);passed=maximum<=.001 and all(x['fidelity_matches'] for x in results)
    out={'passed':passed,'scope':'shared initial state, reconstructed teachers and first gradient direction only',
         'n_roots':len(expected),'max_absolute_error_h_0.003':maximum,
         'max_absolute_error_h_0.01':max(x['absolute_error_h_0.01'] for x in results),'results':results,
         'export_sha256':sha(a.export/'export.json'),'gradients_sha256':sha(a.export/'gradients.npz'),'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    if not passed:raise ValueError('paired directional audit failed; complete witness retained')
if __name__=='__main__':main()
