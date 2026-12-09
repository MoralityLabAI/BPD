"""Compute baseline and fixed z-times-eight lens gradients on saved roots."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from research.bpd_foundations.rlt01.lens import Lens
from research.bpd_foundations.rlt_gpu01.gym import teacher as old_teacher,digest,rollout,labels,losses
from research.bpd_foundations.overnight3050.export_depth_transfer import configure
from research.bpd_foundations.overnight3050.export_depth_paired import teacher as fresh_teacher
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();configure()
    old=json.loads((a.original/'export.json').read_text(encoding='utf8'));fresh=a.base/('paired-one-block-smoke' if a.smoke else 'paired-one-block-dev')
    fr=json.loads((fresh/'export.json').read_text(encoding='utf8'));fa=json.loads((fresh/'audit.json').read_text(encoding='utf8'))
    if sha(a.original/'base.pt')!=old['base_sha256'] or sha(a.original/'gradients.npz')!=old['gradients_sha256'] or not fa['passed'] or sha(fresh/'gradients.npz')!=fr['gradients_sha256'] or fr['base_sha256']!=old['base_sha256'] or fr['smoke']!=a.smoke:raise ValueError('input lineage mismatch')
    roots={'fresh_one_block':fr['roots']}
    if not a.smoke:roots={'original_dev':[x for x in old['roots'] if x['group']=='dev'],**roots}
    expected=2 if a.smoke else 12
    if any(len(x)!=expected for x in roots.values()):raise ValueError('root roster mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:oldg=z['dev_gradients'].copy();oldr=z['dev_roots'].copy()
    with np.load(fresh/'gradients.npz',allow_pickle=False) as z:newg=z['dev_gradients'].copy();newr=z['dev_roots'].copy()
    state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu');lenses=[]
    for scale in (1,8):
        lens=Lens().float().eval();lens.load_state_dict(state)
        if scale==8:lens.E.register_forward_hook(lambda module,args,out:out*8)
        lenses.append(lens)
    keys=sorted(dict(lenses[0].named_parameters()));params=[tuple(dict(lens.named_parameters())[k] for k in keys) for lens in lenses]
    if keys!=old['keys'] or sum(x.numel() for x in params[0])!=532:raise ValueError('lens schema mismatch')
    allg=[];allroots=[];allcohorts=[];records=[];maximum=0.;start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    for cohort,items in roots.items():
        refg,refr=(oldg,oldr) if cohort=='original_dev' else (newg,newr)
        for item in items:
            seed=item['seed']
            if cohort=='original_dev':model,tokens,_,(h,l,s),_,_,_=old_teacher(seed,128)
            else:model,tokens,(h,l,s),_,_,_=fresh_teacher(seed)
            if digest(model)!=item['teacher_sha256'] or len(s)!=128:raise ValueError('teacher mismatch')
            ix=np.flatnonzero(refr==seed)
            if len(ix)!=16:raise ValueError('saved gradient roster mismatch')
            root_g=[];root_err=0.
            for j,i in enumerate(range(0,128,8)):
                sl=slice(i,i+8);target=1-s[sl];both=[]
                for lens,pa in zip(lenses,params):
                    logits=rollout(model,h[sl],l[sl],tokens,target,lambda x,y,k:lens(x,y)[-1],False)
                    loss=losses(logits,labels(target,tokens)).mean();grad=torch.cat([v.detach().flatten() for v in torch.autograd.grad(loss,pa)])
                    if not torch.isfinite(grad).all() or grad.norm()==0:raise ValueError('nonfinite/zero gradient')
                    both.append(grad.numpy())
                err=float(np.max(np.abs(both[0]-refg[ix[j]])));root_err=max(root_err,err);root_g.append(np.stack(both))
            if digest(model)!=item['teacher_sha256']:raise ValueError('teacher changed')
            maximum=max(maximum,root_err);allg.extend(root_g);allroots.extend([seed]*16);allcohorts.extend([cohort]*16)
            records.append({'cohort':cohort,'seed':seed,'teacher_sha256':item['teacher_sha256'],'baseline_max_abs_replay_error':root_err})
            print(json.dumps({'cohort':cohort,'root_completed':seed,'count':len(records)}),flush=True);del model
    if not all(all(torch.equal(lens.state_dict()[k],v) for k,v in state.items()) for lens in lenses):raise ValueError('lens weights changed')
    np.savez(a.out/'gradients.npz',gradients=np.stack(allg),roots=np.asarray(allroots),cohort=np.asarray(allcohorts),multipliers=np.asarray([1,8]))
    passed=maximum<=1e-5
    rec={'scope':'fixed pre-intervention gradient counterfactual; no training or behavior','smoke':a.smoke,'roots':records,'baseline_replay_passed':passed,
         'baseline_max_abs_replay_error':maximum,'base_sha256':old['base_sha256'],'old_gradients_sha256':old['gradients_sha256'],
         'fresh_gradients_sha256':fr['gradients_sha256'],'gradients_sha256':sha(a.out/'gradients.npz'),'source_sha256':sha(Path(__file__)),
         'wall_seconds':time.monotonic()-start}
    (a.out/'export.json').write_text(json.dumps(rec,indent=2)+'\n',encoding='utf8')
    if not passed:raise ValueError('baseline gradient replay failed; witnesses retained')
if __name__=='__main__':main()
