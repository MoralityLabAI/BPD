"""Excluded-root native arithmetic probe for a post-MLP residual write."""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_PROGRESS_BARS='1')
import numpy as np
import psutil
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'inkling_routing'))
from gg_bpd08a_engineering import (PROMPT, EXPECTED_WEIGHT_HASH, EXPECTED_TOKEN_HASH,
                                   EXPECTED_SOURCE_BLOB, sha, blob)


def main():
    p = argparse.ArgumentParser()
    for s in ('weights', 'snapshot', 'tokenizer', 'research-packages', 'looped-repo', 'bpd-repo', 'out'):
        p.add_argument('--' + s, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    def beat(stage):
        (a.out/'heartbeat.json').write_text(json.dumps({'stage':stage,'time':time.time(),
            'cuda_allocated':torch.cuda.memory_allocated(),'cuda_reserved':torch.cuda.memory_reserved()}))
    def save(name,x): (a.out/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    try:
        torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 14*1024**3 or psutil.virtual_memory().available < 8*1024**3:
            raise RuntimeError('insufficient starting resources')
        beat('hashing')
        if sha(a.weights)!=EXPECTED_WEIGHT_HASH or sha(a.tokenizer)!=EXPECTED_TOKEN_HASH:
            raise RuntimeError('checkpoint or tokenizer hash mismatch')
        if blob(a.research_packages/'transformers/models/inkling2_loop/modeling_inkling2_loop.py')!=EXPECTED_SOURCE_BLOB:
            raise RuntimeError('transformers source mismatch')
        if sha(a.snapshot/'model.safetensors')!='efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5':
            raise RuntimeError('snapshot mismatch')
        if sha(a.looped_repo/'research_gym/inkling_routing_01/checkpoint.py')!='62752d07695129126dadb5579a652d495fb294fedc2555987893740e1e951cee':
            raise RuntimeError('loader source mismatch')
        if sha(a.bpd_repo/'tournament/storyworld_sae/phase2/trn08_direct_weights.py')!='1179fd9fbe00fbd2ab3126b59e0fcae69902ca3cf234f6a2879613b2f840601c':
            raise RuntimeError('direct reader source mismatch')
        sys.path[:0]=[str(a.research_packages),str(a.looped_repo),str(a.bpd_repo/'tournament/storyworld_sae')]
        from research_gym.inkling_routing_01 import checkpoint as ck
        from phase2.trn08_direct_weights import DirectWeights
        tok=Tokenizer.from_file(str(a.tokenizer)); ids=tok.encode(PROMPT).ids
        beat('loading_model'); started=time.monotonic()
        with DirectWeights(a.weights) as weights:
            model,n=ck.load_model(a.snapshot,weights,'cuda')
            if n!=176: raise RuntimeError('packed model mismatch')
            layer=model.model.layers[17]; conv=layer.post_mlp_convolution; attn=layer.post_attention_convolution
            if layer.is_block_boundary: raise RuntimeError('wrong residual site')
            saved={}; counts={'layer':0,'attn':0,'conv':0,'reader':0}
            def layer_pre(m,args,kwargs):
                if counts['layer']==0:
                    h=args[0] if args else kwargs['hidden_states']
                    saved['layer_input']=h.detach().clone()
                counts['layer']+=1
            def attn_out(m,args,out):
                if counts['attn']==0: saved['attention_write']=out.detach().clone()
                counts['attn']+=1
            def conv_out(m,args,out):
                if counts['conv']==0:
                    saved['conv_input']=args[0].detach().clone();saved['conv_output']=out.detach().clone()
                counts['conv']+=1
            def reader_pre(m,args):
                if counts['reader']==0:
                    saved['block2']=args[0].detach().clone();saved['block3']=args[1].detach().clone()
                counts['reader']+=1
            hooks=[layer.register_forward_pre_hook(layer_pre,with_kwargs=True),attn.register_forward_hook(attn_out),
                   conv.register_forward_hook(conv_out),model.model.message_input.register_forward_pre_hook(reader_pre)]
            try:
                beat('clean_forward')
                with torch.inference_mode():
                    x=torch.tensor([ids],device='cuda')
                    model.model(x,attention_mask=torch.ones_like(x),use_cache=False)
            finally:
                for h in hooks: h.remove()
            if counts!={'layer':3,'attn':3,'conv':3,'reader':24}: raise RuntimeError('incomplete native call coverage')
            k=conv.conv_kernel_size; x=saved['conv_input'].float(); weight=conv.conv1d.weight.detach().float()
            with torch.inference_mode():
                ref=torch.nn.functional.conv1d(x.transpose(1,2),weight,padding=k-1,groups=x.shape[-1])[:,:,:x.shape[1]].transpose(1,2)
                ref=((ref+x)/np.sqrt(k+1)).to(saved['conv_output'].dtype)
                conv_err=(ref.float()-saved['conv_output'].float()).abs().max().item()
                bcalc=(saved['layer_input'].float()+saved['attention_write'].float()+saved['conv_output'].float()).to(saved['block3'].dtype)
                block_err=(bcalc.float()-saved['block3'].float()).abs().max().item()
            np.savez_compressed(a.out/'captured.npz', **{k:v.detach().cpu().float().numpy() for k,v in saved.items()},
                                conv_weight=weight.cpu().numpy())
            receipt={'status':'PASS' if conv_err==0 and block_err==0 else 'FAIL', 'counts':counts,
                'conv_kernel_size':k,'writer_dtype':str(saved['conv_output'].dtype),'block_dtype':str(saved['block3'].dtype),
                'conv_reference_max_abs':conv_err,'boundary_reference_max_abs':block_err,
                'elapsed_seconds':time.monotonic()-started,'peak_cuda_allocated':torch.cuda.max_memory_allocated(),
                'peak_cuda_reserved':torch.cuda.max_memory_reserved(),'native_forwards':1}
            save('probe.json',receipt);beat('complete')
            if receipt['status']!='PASS': raise RuntimeError('independent native arithmetic failed exact closure')
    except Exception as e:
        save('failure.json',{'type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()})
        raise

if __name__=='__main__': main()
