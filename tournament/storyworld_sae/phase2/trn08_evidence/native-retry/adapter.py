"""TRN-08 local native source-to-residual pilot; no model downloads."""
import hashlib,json,os,sys,time,traceback
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
import numpy as np
import psutil
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer
from gym.atlas import factor_bank
from phase2.transport_native import collect_panel
from phase2.response_controls import archive_raw

OLD=Path(r'C:\Users\patri\Documents\Codex\2026-12-04\deadline-saturday-dec-5-7-59')
BASE=Path(r'C:\Users\patri\Documents\Codex\2026-12-05\files-pasted-by-the-user-trn\work\trn08-native-retry')
sys.path[:0]=[str(OLD/'work/gpu-research-packages'),str(OLD/'outputs/LoopedTransformers')]
from research_gym.inkling_routing_01 import checkpoint as ck

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def beat(stage,**extra):
    dump(BASE/'heartbeat.json',{'stage':stage,'time':time.time(),'cuda_allocated':torch.cuda.memory_allocated(),'cuda_reserved':torch.cuda.memory_reserved(),**extra})

def main():
    BASE.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available()
    free,total=torch.cuda.mem_get_info()
    if free<14*1024**3 or psutil.virtual_memory().available<8*1024**3:raise RuntimeError('insufficient starting RAM/VRAM')
    shard=Path('D:/models/inkling-2-mini')/ck.WEIGHTS; snap=OLD/'work/bpd-site17/snapshot'; factor=OLD/'work/native-optimizer-fit/fit.safetensors'
    beat('hashing_checkpoint'); h=sha(shard)
    if h!=ck.FILE_HASHES[ck.WEIGHTS]:raise ValueError('checkpoint digest mismatch')
    if sha(snap/'model.safetensors')!='efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5':raise ValueError('snapshot digest mismatch')
    if sha(factor)!='c7f1049f5964ce3c7e03127e5dafd6ffb81e2201d6d9c74defc989b9cd7747d3':raise ValueError('factor digest mismatch')
    choices=list(Path(r'C:\Users\patri\.cache\huggingface\hub\models--thinkingmachines--Inkling-2-Mini\snapshots').glob('*/tokenizer.json'))
    tokenfile=next((x for x in choices if sha(x)==ck.FILE_HASHES['tokenizer.json']),None)
    if tokenfile is None: raise RuntimeError('pinned tokenizer missing')
    tok=Tokenizer.from_file(str(tokenfile)); prompt='Relay audit: Ava and Bea have different switch states. Bea and Cora have the same switch state. Bea is observed ON. The state of Ava is'
    tokens=tok.encode(prompt).ids; label_ids=tok.encode(' OFF',add_special_tokens=False).ids
    if len(label_ids)!=1:raise ValueError('intended label is not one native token')
    # The two stated relations exactly imply Ava=OFF and Cora=ON.
    worlds=[(a,b,c) for a in (0,1) for b in (0,1) for c in (0,1) if a!=b and b==c and b==1]
    if worlds!=[(0,1,1)]:raise ValueError('oracle mismatch')
    f=load_file(factor,device='cpu'); stem='model.layers.17.self_attn.q_proj.linear.'
    v=f[stem+'V'].float().numpy();u=f[stem+'U'].float().numpy()
    beat('loading_native_model',n_tokens=len(tokens)); started=time.monotonic()
    with safe_open(shard,framework='pt',device='cpu') as weights:
        model,n=ck.load_model(snap,weights,'cuda')
        if n!=176:raise ValueError('packed tensor count mismatch')
        source=model.model.layers[17].self_attn.q_proj.linear; target=model.model.layers[17]
        weight=source.weight.detach().float().cpu().numpy(); bias=np.zeros(weight.shape[0],dtype=np.float32) if source.bias is None else source.bias.detach().float().cpu().numpy()
        bank,digest=factor_bank(weight,v,u,bias); logits=[]; calls=[0]
        def forward():
            calls[0]+=1;beat('forward_start',call=calls[0]); ids=torch.tensor([tokens],device='cuda')
            hidden=model.model(ids,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state
            result=model.logit_softcap(model.lm_head(hidden[:,-1]).float())[0,:200058]
            logits.append(result.detach().float().cpu().numpy().copy());beat('forward_complete',call=calls[0]);return result
        beat('panel_start'); report,traces=collect_panel(source,target,forward,position=len(tokens)-1,source_call=0,target_calls=[1,2],component=3,dose=8.,seed=111,bank=bank,tangent_fraction=.5,parity_atol=1e-5)
        order=['clean','sham','component_plus','component_small_plus','component_minus','component_small_minus','random_plus','random_small_plus','random_minus','random_small_minus']
        if len(logits)==len(order):
            for name,l in zip(order,logits):
                if name in traces:traces[name]['logits']=l
        raw=archive_raw(BASE/'raw','panel-000.npz',traces)
        report.update(raw,case_id='relay-smoke-000',root_id='trn08-relay-smoke-000',split='train',prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),token_ids_sha256=hashlib.sha256(np.asarray(tokens,dtype=np.int64).tobytes()).hexdigest(),dose=8.,model_sha256=h,factor_source_sha256=sha(factor),factor_digest=digest,tokenizer_sha256=sha(tokenfile),adapter_sha256=sha(Path(__file__)),prompt=prompt,token_ids=tokens,intermediate_token=label_ids[0],oracle_states=worlds,visits=[29,41],runtime_seconds=time.monotonic()-started,peak_cuda_allocated=torch.cuda.max_memory_allocated(),peak_cuda_reserved=torch.cuda.max_memory_reserved(),scope='repair on same exposed engineering root; component selected using measured support; no scientific claim')
        dump(BASE/'panel-000.json',report);beat('panel_saved',eligible=report['eligible']);print(json.dumps({'eligible':report['eligible'],'reason':report.get('reason'),'forwards':calls[0],'raw_sha256':raw['raw_sha256'],'peak_cuda_allocated':report['peak_cuda_allocated']}),flush=True)
    beat('cleanup_complete')

if __name__=='__main__':
    try:main()
    except BaseException as e:
        BASE.mkdir(parents=True,exist_ok=True);dump(BASE/'failure.json',{'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise



