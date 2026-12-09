"""Capture R inputs and preactivation gradients on fixed fresh teachers."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from research.bpd_foundations.rlt01.lens import Lens
from research.bpd_foundations.rlt_gpu01.gym import digest,rollout,labels,losses
from research.bpd_foundations.overnight3050.export_depth_transfer import configure
from research.bpd_foundations.overnight3050.export_depth_paired import teacher
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();configure()
    exp=a.base/('z-scale-smoke' if a.smoke else 'z-scale-dev');rec=json.loads((exp/'export.json').read_text(encoding='utf8'));audit=json.loads((exp/'audit.json').read_text(encoding='utf8'))
    checks=[r for r in audit['results'] if r['cohort']=='fresh_one_block'];expected=2 if a.smoke else 12
    if rec['smoke']!=a.smoke or not rec['baseline_replay_passed'] or len(checks)!=expected or any(x['absolute_error_h_0.003']>.001 or not x['teacher_sha256_matches'] for x in checks) or sha(exp/'gradients.npz')!=rec['gradients_sha256'] or sha(a.original/'base.pt')!=rec['base_sha256']:raise ValueError('source audit mismatch')
    with np.load(exp/'gradients.npz',allow_pickle=False) as z:saved=z['gradients'].copy();roots=z['roots'].copy();coh=z['cohort'].copy()
    state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu');lenses=[];caches=[]
    for scale in (1,8):
        lens=Lens().float().eval();lens.load_state_dict(state);cache={}
        if scale==8:lens.E.register_forward_hook(lambda module,args,out:out*8)
        def capture(module,args,out,cache=cache):cache['input']=args[0];cache['pre']=out
        lens.R.register_forward_hook(capture);lenses.append(lens);caches.append(cache)
    inputs=[];upstreams=[];outroots=[];records=[];max_product=0.;max_input=0.;start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    for item in [x for x in rec['roots'] if x['cohort']=='fresh_one_block']:
        seed=item['seed'];model,tokens,(h,l,s),_,_,_=teacher(seed)
        if digest(model)!=item['teacher_sha256']:raise ValueError('teacher digest mismatch')
        indices=np.flatnonzero((roots==seed)&(coh=='fresh_one_block'))
        if len(indices)!=16:raise ValueError('root chunks mismatch')
        rooterr=0.
        for k,i in enumerate(range(0,128,8)):
            sl=slice(i,i+8);target=1-s[sl];xs=[];ds=[]
            for j,(lens,cache) in enumerate(zip(lenses,caches)):
                cache.clear();logits=rollout(model,h[sl],l[sl],tokens,target,lambda x,y,v:lens(x,y)[-1],False)
                loss=losses(logits,labels(target,tokens)).mean();delta=torch.autograd.grad(loss,cache['pre'])[0]
                x=cache['input'].detach();product=delta.detach().T@x
                expected_grad=torch.from_numpy(saved[indices[k],j,512:532].reshape(4,5))
                err=float((product-expected_grad).abs().max());rooterr=max(rooterr,err)
                xs.append(x.numpy());ds.append(delta.detach().numpy())
            input_err=max(float(np.max(np.abs(xs[1][:,:4]-8*xs[0][:,:4]))),float(np.max(np.abs(xs[1][:,4]-xs[0][:,4]))))
            max_input=max(max_input,input_err);inputs.append(np.stack(xs));upstreams.append(np.stack(ds));outroots.append(seed)
        max_product=max(max_product,rooterr);records.append({'seed':seed,'teacher_sha256':item['teacher_sha256'],'max_R_product_error':rooterr})
        print(json.dumps({'root_completed':seed,'count':len(records),'of':expected}),flush=True);del model
    if len(records)!=expected or not all(all(torch.equal(lens.state_dict()[k],v) for k,v in state.items()) for lens in lenses):raise ValueError('root/lens mismatch')
    np.savez(a.out/'upstream.npz',inputs=np.stack(inputs),upstream=np.stack(upstreams),roots=np.asarray(outroots),multipliers=np.asarray([1,8]))
    passed=max_product<=1e-5 and max_input<=1e-6
    out={'passed':passed,'scope':'fresh-cohort chain-rule capture; no lens fitting or behavioral claim','smoke':a.smoke,'roots':records,
         'max_R_product_error':max_product,'max_scaled_input_error':max_input,'base_sha256':rec['base_sha256'],
         'source_gradients_sha256':rec['gradients_sha256'],'source_export_sha256':sha(exp/'export.json'),
         'source_audit_sha256':sha(exp/'audit.json'),'upstream_sha256':sha(a.out/'upstream.npz'),
         'source_sha256':sha(Path(__file__)),'wall_seconds':time.monotonic()-start}
    (a.out/'report.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    if not passed:raise ValueError('chain-rule product or input check failed; witness retained')
if __name__=='__main__':main()
