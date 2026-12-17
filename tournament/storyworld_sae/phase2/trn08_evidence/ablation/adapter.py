"""Post-freeze feature ablations using the checkpoint's original native head."""
import hashlib,json,os,sys,time,traceback,types
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import numpy as np,torch
from safetensors import safe_open
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopRMSNorm,Inkling2LoopSoftcap
from phase2.loop_lens_native import load_clean,score_stream
from phase2.lens_tournament import load_suite,reload_lens
OLD=Path(r'C:\Users\patri\Documents\Codex\2026-12-04\deadline-saturday-dec-5-7-59')
RUN=Path(r'C:\Users\patri\Documents\Codex\2026-12-05\files-pasted-by-the-user-trn\work\trn08-tournament-direct')
OUT=Path(r'C:\Users\patri\Documents\Codex\2026-12-05\files-pasted-by-the-user-trn\work\trn08-ablation-retry')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,o):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(o,indent=2,allow_nan=False))
    for attempt in range(100):
        try:t.replace(p);break
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
def beat(stage,**kw):dump(OUT/'heartbeat.json',{'stage':stage,'time':time.time(),'cuda_allocated':torch.cuda.memory_allocated(),'cuda_reserved':torch.cuda.memory_reserved(),**kw})
def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    snap=OLD/'work/bpd-site17/snapshot/model.safetensors';beat('hashing_head_source')
    if sha(snap)!='efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5':raise ValueError('snapshot hash mismatch')
    class NativeHead(torch.nn.Module):
        def __init__(self,n,w):
            super().__init__();self.norm=Inkling2LoopRMSNorm(2304,1e-6).to(dtype=torch.bfloat16,device='cuda');self.norm.weight=torch.nn.Parameter(n,requires_grad=False)
            self.unembed=torch.nn.Linear(2304,200058,bias=False,dtype=torch.bfloat16,device='cuda');self.unembed.weight=torch.nn.Parameter(w,requires_grad=False);self.cap=Inkling2LoopSoftcap(30.)
        def forward(self,h):return self.cap(self.unembed(self.norm(h)).float())[:,:200058]
    beat('loading_head')
    with safe_open(snap,framework='pt',device='cpu') as f:n=f.get_tensor('model.llm.norm.weight').to('cuda');w=f.get_tensor('model.llm.unembed.weight')[:200058].to('cuda')
    head=NativeHead(n,w).eval();identity=json.loads((RUN/'identity.json').read_text());identity.pop('head_sha256');identity.pop('visits');f=load_suite(RUN/'frozen',head,identity)
    m,a=load_clean(RUN/'evaluation/manifest.json','evaluation');gold=json.loads((RUN/'evaluation-labels.json').read_text());y=np.asarray([gold[x['case_id']] for x in m['rows']],np.int64)
    outcomes={}
    for budget in (8,32):
        for arm in ('joint_bpd__learned','joint_random_source__learned'):
            key=f'{budget}-111-{arm}'
            for mode in ('unaltered','descriptor_zero','all_atlas_features_zero'):
                beat('scoring',key=key,mode=mode);lens=reload_lens(RUN/'frozen',f,key,device='cuda');original=lens.features
                if mode!='unaltered':
                    d=lens.mean.shape[-1];r=lens.Q.shape[-1];n=lens.C.shape[-1]
                    def features(self,h,t):
                        z=original(h,t).clone();z[:,d+r:d+r+n]=0
                        if mode=='all_atlas_features_zero':z[:,d:d+r]=0
                        return z
                    lens.features=types.MethodType(features,lens)
                score,data=score_stream(lens,head,a['states'],y,m['rows'],device='cuda',head_dtype=torch.bfloat16,batch=4)
                keymode=key+'-'+mode;np.savez_compressed(OUT/(keymode+'.npz'),**data);score['arrays_sha256']=sha(OUT/(keymode+'.npz'));outcomes[keymode]=score;dump(OUT/'partial.json',outcomes);del lens
    dump(OUT/'results.json',{'scope':'post-freeze feature-zeroing; no retraining','frozen_fit_sha256':sha(RUN/'frozen/fit.json'),'eval_manifest_sha256':sha(RUN/'evaluation/manifest.json'),'scores':outcomes,'peak_cuda_allocated':torch.cuda.max_memory_allocated(),'peak_cuda_reserved':torch.cuda.max_memory_reserved()});beat('cleanup_complete')
if __name__=='__main__':
    try:main()
    except BaseException as e:OUT.mkdir(parents=True,exist_ok=True);dump(OUT/'failure.json',{'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise
