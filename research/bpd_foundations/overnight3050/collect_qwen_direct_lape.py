"""Generate direct small-Qwen lens conditioning, without target embeddings."""
import argparse,json,os,time
from pathlib import Path
import torch
from research.bpd_foundations.overnight3050.collect_pairs import (PROMPT,parse,calibration_keys,keys_hash,
    validate_tokens,validate_qwen_tokenizer,validate_parity_receipt)
from research.bpd_foundations.theta01.probe import sha_stream,verify_checkpoint,check_cuda_lease

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','qwen','qwen-manifest','layers-manifest','parity-receipt','out','vramorama'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--lease-id',required=True);a=p.parse_args()
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    from transformers import AutoModel,AutoTokenizer
    from theta.lape import LAYER_PROMPT,layer_string
    if LAYER_PROMPT!=PROMPT:raise ValueError('upstream prompt mismatch')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rec=json.loads((a.inputs/'export.json').read_text());state_path=a.inputs/'base.pt'
    if sha_stream(state_path)!=rec['base_sha256']:raise ValueError('native lens state hash mismatch')
    state=torch.load(state_path,map_location='cpu',weights_only=True);keys=sorted(state)
    if keys!=rec['keys'] or [list(state[k].shape) for k in keys]!=rec['shapes'] or keys!=['D.weight','E.weight','R.weight']:
        raise ValueError('unexpected native lens schema')
    if not all(torch.is_tensor(state[k]) and state[k].is_floating_point() and torch.isfinite(state[k]).all() for k in keys):
        raise ValueError('invalid native tensor values')
    qwen_hash=verify_checkpoint(a.qwen,a.qwen_manifest)
    calibration,_,split=parse(json.loads(a.layers_manifest.read_text(encoding='utf8')))
    parity=json.loads(a.parity_receipt.read_text(encoding='utf8'))
    here=Path(__file__)
    validate_parity_receipt(parity,sha_stream(a.layers_manifest),qwen_hash,
        keys_hash(calibration_keys(calibration,split)),sha_stream(here.with_name('qwen_parity.py')),
        sha_stream(here.with_name('collect_pairs.py')),'cuda')
    check_cuda_lease(a.lease_id,a.vramorama)
    start=time.monotonic();tok=AutoTokenizer.from_pretrained(str(a.qwen.resolve()),local_files_only=True,
        padding_side='left',trust_remote_code=False);terminal=validate_qwen_tokenizer(tok)
    model=AutoModel.from_pretrained(str(a.qwen.resolve()),local_files_only=True,trust_remote_code=False,
        torch_dtype=torch.float16,attn_implementation='eager').eval().requires_grad_(False).to('cuda')
    prompts=[PROMPT+layer_string(k,tuple(state[k].shape)) for k in keys];vectors=[]
    with torch.inference_mode():
        for i in range(0,len(prompts),2):
            inputs=tok(prompts[i:i+2],padding=True,return_tensors='pt',truncation=False).to('cuda')
            validate_tokens(inputs,terminal)
            h=model(**inputs,use_cache=False).last_hidden_state[:,-1,:512].float()
            if h.shape[1]!=512 or not torch.isfinite(h).all() or not bool((h.norm(dim=1)>1e-12).all()):
                raise ValueError('invalid Qwen vector')
            vectors.extend(torch.nn.functional.normalize(h,dim=1).cpu().unbind())
    torch.cuda.synchronize();a.out.mkdir(parents=True,exist_ok=False)
    direct={k:v.contiguous() for k,v in zip(keys,vectors)}
    shuffled={k:direct[keys[(i+1)%len(keys)]].clone() for i,k in enumerate(keys)}
    for name,data in [('direct.pt',direct),('shuffled-key.pt',shuffled)]:torch.save(data,a.out/name)
    receipt={'scope':'direct small-Qwen lens conditioning only; not aligned 8B targets or behavior',
        'keys':keys,'shuffled_sources':{k:keys[(i+1)%len(keys)] for i,k in enumerate(keys)},'dtype':'float32','dimension':512,
        'base_sha256':sha_stream(state_path),'export_receipt_sha256':sha_stream(a.inputs/'export.json'),
        'qwen_manifest_sha256':qwen_hash,'layers_manifest_sha256':sha_stream(a.layers_manifest),
        'parity_receipt_sha256':sha_stream(a.parity_receipt),'source_sha256':sha_stream(here),
        'outputs':{n:sha_stream(a.out/n) for n in ('direct.pt','shuffled-key.pt')},
        'lease_id':a.lease_id,'peak_allocated':torch.cuda.max_memory_allocated(),
        'peak_reserved':torch.cuda.max_memory_reserved(),'wall_seconds':time.monotonic()-start}
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'keys':keys,'seconds':receipt['wall_seconds']}))
if __name__=='__main__':main()
