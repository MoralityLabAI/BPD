"""Matched retraining with atlas inputs zeroed; frozen maps and budgets retained."""
import hashlib,json,os,time,traceback
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import numpy as np,torch
from safetensors import safe_open
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopRMSNorm,Inkling2LoopSoftcap
from phase2.loop_lens_native import load_clean,score_stream
from phase2.lens_tournament import load_suite,TournamentLens,fit_arm
from phase2.constrained_lens import centered_effect_bank
from phase2.transport import weights
OLD=Path(r'C:\Users\patri\Documents\Codex\2026-12-04\deadline-saturday-dec-5-7-59');RUN=Path(r'C:\Users\patri\Documents\Codex\2026-12-05\files-pasted-by-the-user-trn\work\trn08-tournament-direct');OUT=Path(r'C:\Users\patri\Documents\Codex\2026-12-05\files-pasted-by-the-user-trn\work\trn08-retraining')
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
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;snap=OLD/'work/bpd-site17/snapshot/model.safetensors';beat('hashing_head_source')
    if sha(snap)!='efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5':raise ValueError('snapshot mismatch')
    class Head(torch.nn.Module):
        def __init__(self,n,w):
            super().__init__();self.norm=Inkling2LoopRMSNorm(2304,1e-6).to(dtype=torch.bfloat16,device='cuda');self.norm.weight=torch.nn.Parameter(n,requires_grad=False);self.unembed=torch.nn.Linear(2304,200058,bias=False,dtype=torch.bfloat16,device='cuda');self.unembed.weight=torch.nn.Parameter(w,requires_grad=False);self.cap=Inkling2LoopSoftcap(30.)
        def forward(self,h):return self.cap(self.unembed(self.norm(h)).float())[:,:200058]
    beat('loading_head')
    with safe_open(snap,framework='pt',device='cpu') as f:n=f.get_tensor('model.llm.norm.weight').to('cuda');w=f.get_tensor('model.llm.unembed.weight')[:200058].to('cuda')
    head=Head(n,w).eval();identity=json.loads((RUN/'identity.json').read_text());identity.pop('head_sha256');identity.pop('visits');frozen=load_suite(RUN/'frozen',head,identity)
    mm,bank,E,audit=centered_effect_bank(RUN/'map/manifest.json',frozen['monitor_ids']);tm,train=load_clean(RUN/'lens_train/manifest.json','lens_train');em,ev=load_clean(RUN/'evaluation/manifest.json','evaluation');train_labels=json.loads((RUN/'lens_train-labels.json').read_text());eval_labels=json.loads((RUN/'evaluation-labels.json').read_text());Y=np.asarray([train_labels[r['case_id']] for r in tm['rows']],np.int64);EY=np.asarray([eval_labels[r['case_id']] for r in em['rows']],np.int64)
    outcomes={};original=TournamentLens.features
    def no_atlas(self,h,t):
        z=original(self,h,t).clone();d=self.mean.shape[-1];r=self.Q.shape[-1];m=self.C.shape[-1];z[:,d:d+r+m]=0;return z
    TournamentLens.features=no_atlas
    try:
        for budget in (8,32):
            for arm in ('joint_bpd__learned','joint_random_source__learned'):
                key=f'{budget}-111-{arm}';original_receipt=frozen['fits'][key];selected=set(original_receipt['root_ids']);idx=np.array([r['root_id'] in selected for r in tm['rows']]);rows=[r for r,k in zip(tm['rows'],idx) if k]
                with np.load(RUN/'frozen/maps'/(arm+'.npz'),allow_pickle=False) as z:spec={k:z[k] for k in z.files}
                beat('fit_start',key=key);lens,receipt=fit_arm(spec,head,train['states'][idx],Y[idx],bank['clean'],bank['response'],E,arm=arm,monitor_count=len(frozen['monitor_ids']),width=frozen['capacity'][arm]['width'],steps=120,seed=111,batch=4,clean_weights=weights(rows),causal_weights=weights(mm['rows']),device='cuda',head_dtype=torch.bfloat16)
                path=OUT/(key+'.pt');torch.save(lens.state_dict(),path);score,data=score_stream(lens,head,ev['states'],EY,em['rows'],device='cuda',head_dtype=torch.bfloat16,batch=4);np.savez_compressed(OUT/(key+'.npz'),**data)
                receipt.update(checkpoint_sha256=sha(path),score=score,active_input_scalars_removed=(lens.Q.shape[-1]+lens.C.shape[-1])*receipt['width']);outcomes[key]=receipt;dump(OUT/'partial.json',outcomes);beat('fit_complete',key=key);del lens
    finally:TournamentLens.features=original
    dump(OUT/'results.json',{'scope':'paired retraining with zero atlas inputs; same optimizer budget and stored capacity, fewer active input weights','original_frozen_sha256':sha(RUN/'frozen/fit.json'),'map_audit':audit,'fits':outcomes,'peak_cuda_allocated':torch.cuda.max_memory_allocated(),'peak_cuda_reserved':torch.cuda.max_memory_reserved()});beat('cleanup_complete')
if __name__=='__main__':
    try:main()
    except BaseException as e:OUT.mkdir(parents=True,exist_ok=True);dump(OUT/'failure.json',{'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise
