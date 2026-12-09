"""Local, leased 16-prompt CPU-FP32/CUDA-FP16 Qwen engineering parity."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
import torch
from research.bpd_foundations.overnight3050.collect_pairs import PROMPT,parse,validate_tokens,validate_qwen_tokenizer,calibration_keys,keys_hash
from research.bpd_foundations.theta01.probe import check_cuda_lease,sha_stream,verify_checkpoint

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','qwen','qwen-manifest','out','vramorama'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--lease-id',required=True);args=p.parse_args()
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    qwen_hash=verify_checkpoint(args.qwen,args.qwen_manifest)
    keys,_,split=parse(json.loads(args.manifest.read_text()))
    selected=calibration_keys(keys,split)
    check_cuda_lease(args.lease_id,args.vramorama)
    tok=AutoTokenizer.from_pretrained(str(args.qwen.resolve()),local_files_only=True,padding_side='left',trust_remote_code=False)
    terminal_token_id=validate_qwen_tokenizer(tok)
    model=AutoModel.from_pretrained(str(args.qwen.resolve()),local_files_only=True,trust_remote_code=False,
                                   torch_dtype=torch.float32,attn_implementation='eager').eval().requires_grad_(False)
    start=time.monotonic();encoded=[]
    for key in selected:
        item=tok([PROMPT+key],padding=True,return_tensors='pt',truncation=False)
        validate_tokens(item,terminal_token_id);encoded.append(item)
    def run(device):
        rows=[]
        with torch.inference_mode():
            for item in encoded:
                x={k:v.to(device) for k,v in item.items()}
                y=model(**x,use_cache=False).last_hidden_state[:,-1,:512].float()
                rows.append(torch.nn.functional.normalize(y,dim=1).cpu())
        return torch.cat(rows)
    cpu=run('cpu')
    if not torch.isfinite(cpu).all(): raise ValueError('nonfinite CPU embeddings')
    gpu_error=None
    try:
        model.to(device='cuda',dtype=torch.float16)
        cuda=run('cuda');torch.cuda.synchronize()
        finite=bool(torch.isfinite(cuda).all())
    except Exception as exc:
        gpu_error=repr(exc);finite=False;cuda=torch.full_like(cpu,float('nan'))
    cosine=(cpu*cuda).sum(1) if finite else torch.full((16,),float('nan'))
    passed=finite and bool((cosine>=.995).all())
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez(args.out/'vectors.npz',cpu=cpu.numpy(),cuda=cuda.numpy(),cosine=cosine.numpy())
    report=dict(n_prompts=16,cpu_finite=True,cuda_finite=finite,passed=passed,gpu_error=gpu_error,
                minimum_cosine=float(cosine.min()) if finite else None,eos_token_id=tok.eos_token_id,terminal_token_id=terminal_token_id,
                calibration_keys_sha256=keys_hash(selected),metadata_sha256=sha_stream(args.manifest),
                qwen_manifest_sha256=qwen_hash,source_sha256=sha_stream(Path(__file__)),
                collector_source_sha256=sha_stream(Path(__file__).with_name('collect_pairs.py')),
                vectors_sha256=sha_stream(args.out/'vectors.npz'),lease_id=args.lease_id,
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                wall_seconds=time.monotonic()-start)
    (args.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if not passed: raise SystemExit('FP32/FP16 parity failed; CPU fallback only')
if __name__=='__main__': main()
