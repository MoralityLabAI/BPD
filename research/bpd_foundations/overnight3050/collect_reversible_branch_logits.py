"""Recreate fixed z-scale logits and bind inputs to upstream witnesses."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from research.bpd_foundations.rlt01.lens import Lens
from research.bpd_foundations.rlt_gpu01.gym import digest,rollout,labels
from research.bpd_foundations.overnight3050.export_depth_transfer import configure
from research.bpd_foundations.overnight3050.export_depth_paired import teacher
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();configure()
    upstream=a.base/'r-upstream-dev';ur=json.loads((upstream/'report.json').read_text(encoding='utf8'));ua=json.loads((upstream/'audit.json').read_text(encoding='utf8'))
    old=json.loads((a.original/'export.json').read_text(encoding='utf8'))
    if not ur['passed'] or not ua['passed'] or ua['n_roots']!=12 or sha(upstream/'report.json')!=ua['capture_report_sha256'] or sha(upstream/'upstream.npz')!=ur['upstream_sha256'] or sha(a.original/'base.pt')!=old['base_sha256']:raise ValueError('source mismatch')
    with np.load(upstream/'upstream.npz',allow_pickle=False) as z:source_inputs=z['inputs'].copy();source_roots=z['roots'].copy()
    state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu');lenses=[];caches=[]
    for scale in (1,8):
        lens=Lens().float().eval();lens.load_state_dict(state);cache={}
        if scale==8:lens.E.register_forward_hook(lambda module,args,out:out*8)
        def capture(module,args,out,cache=cache):cache['input']=args[0]
        lens.R.register_forward_hook(capture);lenses.append(lens);caches.append(cache)
    all_logits=[];all_labels=[];outroots=[];records=[];maximum=0.;start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    for item in ur['roots']:
        root=item['seed'];model,tokens,(h,l,s),_,_,_=teacher(root)
        if digest(model)!=item['teacher_sha256']:raise ValueError('teacher digest mismatch')
        ix=np.flatnonzero(source_roots==root)
        if len(ix)!=16:raise ValueError('source root mismatch')
        rooterr=0.
        for k,i in enumerate(range(0,128,8)):
            sl=slice(i,i+8);target=1-s[sl];target_labels=labels(target,tokens);pair=[]
            with torch.no_grad():
                for j,(lens,cache) in enumerate(zip(lenses,caches)):
                    cache.clear();logits=rollout(model,h[sl],l[sl],tokens,target,lambda x,y,v:lens(x,y)[-1],False)
                    err=float(np.max(np.abs(cache['input'].numpy()-source_inputs[ix[k],j])));rooterr=max(rooterr,err);pair.append(logits.numpy())
            all_logits.append(np.stack(pair));all_labels.append(target_labels.numpy());outroots.append(root)
        maximum=max(maximum,rooterr);records.append({'seed':root,'teacher_sha256':item['teacher_sha256'],'max_R_input_error':rooterr})
        print(json.dumps({'root_completed':root,'count':len(records),'of':12}),flush=True);del model
    if len(records)!=12:raise ValueError('root count mismatch')
    np.savez(a.out/'branch_logits.npz',logits=np.stack(all_logits),labels=np.stack(all_labels),roots=np.asarray(outroots))
    passed=maximum<=1e-6
    out={'passed':passed,'scope':'fixed exposed fresh-root branch logits; no lens fitting or behavioral comparison',
         'roots':records,'max_R_input_error':maximum,'upstream_sha256':sha(upstream/'upstream.npz'),
         'upstream_report_sha256':sha(upstream/'report.json'),'base_sha256':old['base_sha256'],
         'branch_logits_sha256':sha(a.out/'branch_logits.npz'),'source_sha256':sha(Path(__file__)),'wall_seconds':time.monotonic()-start}
    (a.out/'report.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    if not passed:raise ValueError('recreated R inputs differ; witness retained')
if __name__=='__main__':main()
