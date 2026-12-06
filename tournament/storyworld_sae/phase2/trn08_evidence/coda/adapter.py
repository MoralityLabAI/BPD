"""Local full-sequence coda and coda/logit blend on frozen evaluation roots."""
import hashlib,json,os,sys,time,traceback
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
import numpy as np
import psutil,torch
from transformers.masking_utils import create_causal_mask,create_sliding_window_causal_mask
from phase2.trn08_direct_weights import DirectWeights
from phase2.loop_lens_native import load_clean
OLD=Path(r'C:\Users\patri\Documents\Codex\2026-12-04\deadline-saturday-dec-5-7-59')
RUN=Path(r'C:\Users\patri\Documents\Codex\2026-12-05\files-pasted-by-the-user-trn\work\trn08-tournament-direct')
OUT=Path(r'C:\Users\patri\Documents\Codex\2026-12-05\files-pasted-by-the-user-trn\work\trn08-coda-retry')
sys.path[:0]=[str(OLD/'work/gpu-research-packages'),str(OLD/'outputs/LoopedTransformers')]
from research_gym.inkling_routing_01 import checkpoint as ck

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
    OUT.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<14*1024**3 or psutil.virtual_memory().available<8*1024**3:raise RuntimeError('insufficient initial resources')
    frozen=json.loads((RUN/'frozen/fit.json').read_text());assert frozen['complete']
    manifest,bank=load_clean(RUN/'evaluation/manifest.json','evaluation');cases={r['case_id']:r for r in json.loads((RUN/'case_plan.json').read_text())}
    shard=Path('D:/models/inkling-2-mini')/ck.WEIGHTS;snapshot=OLD/'work/bpd-site17/snapshot';beat('hashing_checkpoint')
    if sha(shard)!=ck.FILE_HASHES[ck.WEIGHTS] or sha(snapshot/'model.safetensors')!='efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5':raise ValueError('checkpoint mismatch')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;beat('loading_model');started=time.monotonic()
    with DirectWeights(shard) as weights:
        model,n=ck.load_model(snapshot,weights,'cuda');assert n==176
        def lens(h):return model.lm_head(model.model.norm(h)).float()[:,:200058]
        def coda(state):
            core=model.model;pos=torch.arange(state.shape[1],device=state.device).unsqueeze(0);kw={'config':core.config,'inputs_embeds':state,'attention_mask':None,'cache':None,'position_ids':pos}
            masks={'full_attention':create_causal_mask(**kw),'sliding_attention':create_sliding_window_causal_mask(**kw)}
            dist=pos[0,:,None]-pos[0,None,:];bank=state.new_empty((*state.shape[:-1],0,state.shape[-1]))
            for layer in core.layers[18:24]:
                new=layer(state,bank,attention_mask=masks[layer.attention_type],relative_distance=dist,conv_mask=None,cache=None,position_ids=pos)
                if layer.is_block_boundary:bank=torch.cat((bank,state.unsqueeze(-2)),dim=-2)
                state=new
            final=core.final_input(bank,state)[0][:,-1].to(state.dtype);return lens(final)[0].float().cpu().numpy()
        results=[];continuity=[]
        with torch.inference_mode():
            tm,tb=load_clean(RUN/'lens_train/manifest.json','lens_train')
            for i in (0,10):
                row=tm['rows'][i];case=cases[row['case_id']];saved=[];count=[0]
                def replay_hook(_m,args,kwargs):
                    call=count[0];count[0]+=1
                    if call in (1,2):saved.append((args[0] if args else kwargs['hidden_states'])[0,-1].float().cpu().numpy().copy())
                handle=model.model.layers[17].register_forward_pre_hook(replay_hook,with_kwargs=True)
                try:
                    beat('training_replay_start',case_id=row['case_id']);ids=torch.tensor([case['token_ids']],device='cuda');model.model(ids,attention_mask=torch.ones_like(ids),use_cache=False)
                finally:handle.remove()
                if count[0]!=3 or len(saved)!=2:raise ValueError('training replay visit mismatch')
                err=float(np.max(np.abs(np.stack(saved)-tb['states'][i])))
                if err>1e-5:raise ValueError('pre-resume training capture replay mismatch')
                continuity.append({'case_id':row['case_id'],'max_abs_error':err})
            dump(OUT/'training-replay.json',continuity)
            for i,row in enumerate(manifest['rows']):
                case=cases[row['case_id']];states=[];count=[0]
                def hook(_m,args,kwargs):
                    call=count[0];count[0]+=1
                    if call in (1,2):states.append((args[0] if args else kwargs['hidden_states']).detach().clone())
                handle=model.model.layers[17].register_forward_pre_hook(hook,with_kwargs=True)
                try:
                    beat('forward_start',case_id=row['case_id']);ids=torch.tensor([case['token_ids']],device='cuda');model.model(ids,attention_mask=torch.ones_like(ids),use_cache=False)
                finally:handle.remove()
                if count[0]!=3 or len(states)!=2:raise ValueError('visit capture mismatch')
                maxerr=max(float(np.max(abs(states[t][0,-1].float().cpu().numpy()-bank['states'][i,t]))) for t in range(2))
                if maxerr>1e-5:raise ValueError('fresh capture differs from frozen evaluation bank')
                for t,state in enumerate(states):
                    beat('coda_start',case_id=row['case_id'],visit=[29,41][t]);direct=lens(state[:,-1])[0].float().cpu().numpy();cod=coda(state)
                    def logprob(z):
                        z=z.astype(np.float64);m=z.max();return z-m-np.log(np.exp(z-m).sum())
                    combo=np.logaddexp(logprob(direct),logprob(cod))-np.log(2.); gold=case['label_id']
                    for name,z in [('ordinary_logit',direct),('coda',cod),('coda_logit_blend',combo)]:
                        z=z.astype(np.float64);o=np.argsort(-z,kind='stable')[:10];mx=z.max();nll=float(np.log(np.exp(z-mx).sum())+mx-z[gold])
                        results.append({'case_id':row['case_id'],'root_id':row['root_id'],'family':row['family'],'visit':[29,41][t],'arm':name,'gold':gold,'top10':o.tolist(),'top1':bool(o[0]==gold),'top10_hit':bool(gold in o),'nll':nll,'capture_max_abs_error':maxerr})
                dump(OUT/'results-partial.json',results);beat('case_complete',case_id=row['case_id'])
        dump(OUT/'results.json',{'rows':results,'frozen_fit_sha256':sha(RUN/'frozen/fit.json'),'eval_manifest_sha256':sha(RUN/'evaluation/manifest.json'),'capture_parity_atol':1e-5,'blend':'equal weighted softmax probabilities of uncapped coda and logit readouts','seconds':time.monotonic()-started,'peak_cuda_allocated':torch.cuda.max_memory_allocated(),'peak_cuda_reserved':torch.cuda.max_memory_reserved()})
    beat('cleanup_complete')
if __name__=='__main__':
    try:main()
    except BaseException as e:OUT.mkdir(parents=True,exist_ok=True);dump(OUT/'failure.json',{'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise

