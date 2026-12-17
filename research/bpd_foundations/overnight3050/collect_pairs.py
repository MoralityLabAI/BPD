"""Collect local Qwen3-0.6B LAPE pairs from the Theta bundled target store."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

# Exact LAPE prompt and formatting from Theta source pin 4c77ccff.
PROMPT = ('Instruct: Represent the functional role of this PyTorch parameter tensor '
          'in its neural network (e.g. convolution weight, normalization bias, '
          'running statistic, attention projection, classifier) and its position in '
          'the architecture. Framework-specific wrapper names, naming-style '
          'differences and numeric indices are unimportant.\nQuery:')


def parse(rows):
    keys, families, splits = [], [], []
    for r in rows:
        k, sh, f, s = r['key'], r['shape'], r['family'], r['split']
        if not isinstance(k, str) or not k or not isinstance(f, str) or not f or s not in ('fit', 'dev', 'custom') or not isinstance(sh, list) or any(type(v) is not int or v <= 0 for v in sh):
            raise ValueError('invalid metadata row')
        keys.append(f'name: {k}, shape: {tuple(sh)}'); families.append(f); splits.append(s)
    if len(keys) != len(set(keys)) or not 0 < len(keys) <= 2048:
        raise ValueError('duplicate canonical string or invalid count')
    for i, a in enumerate(('fit', 'dev', 'custom')):
        for b in ('fit', 'dev', 'custom')[i+1:]:
            if {f for f,s in zip(families,splits) if s==a} & {f for f,s in zip(families,splits) if s==b}:
                raise ValueError('family leakage')
    return np.array(keys), np.array(families), np.array(splits)

def validate_qwen_tokenizer(tokenizer):
    """Check the pinned Qwen tokenizer's distinct conversation EOS and terminal token."""
    if (not getattr(tokenizer,'is_fast',False) or tokenizer.eos_token_id!=151645 or
        tokenizer.pad_token_id!=151643 or
        tokenizer.convert_tokens_to_ids('<|im_end|>')!=151645 or
        tokenizer.convert_tokens_to_ids('<|endoftext|>')!=151643):
        raise ValueError('unexpected Qwen tokenizer special-token configuration')
    return 151643

def validate_tokens(inputs, terminal_token_id):
    ids, mask = inputs['input_ids'], inputs['attention_mask']
    if (ids.shape != mask.shape or ids.shape[1] > 256 or
        not bool(mask[:, -1].all()) or terminal_token_id is None or
        not bool((ids[:, -1] == terminal_token_id).all())):
        raise ValueError('prompt too long, invalid padding, or missing attended terminal token')

def calibration_keys(keys, split):
    selected=sorted(str(k) for k,s in zip(keys,split) if s=='fit')[:16]
    if len(selected)!=16: raise ValueError('16 fit metadata prompts required for parity')
    return selected

def keys_hash(keys):
    return hashlib.sha256(json.dumps(keys,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def validate_parity_receipt(parity, metadata_sha, qwen_manifest_sha, calibration_sha, source_sha, collector_sha, device):
    if (parity.get('metadata_sha256')!=metadata_sha or
        parity.get('qwen_manifest_sha256')!=qwen_manifest_sha or
        parity.get('calibration_keys_sha256')!=calibration_sha or
        parity.get('source_sha256')!=source_sha or
        parity.get('collector_source_sha256')!=collector_sha or
        parity.get('eos_token_id')!=151645 or parity.get('terminal_token_id')!=151643 or
        parity.get('n_prompts')!=16 or parity.get('cpu_finite') is not True):
        raise ValueError('missing or mismatched real Qwen parity receipt')
    if device=='cuda' and (parity.get('passed') is not True or
        parity.get('cuda_finite') is not True or
        not isinstance(parity.get('minimum_cosine'),(int,float)) or
        not math.isfinite(parity['minimum_cosine']) or
        parity['minimum_cosine'] < .995):
        raise ValueError('FP32/FP16 parity failed; CUDA use prohibited')


def selftest():
    a = dict(key='E.weight', shape=[4,64], family='rlt', split='custom')
    b = dict(key='D.weight', shape=[64,4], family='rlt', split='custom')
    assert parse([a,b])[0].tolist() == ['name: E.weight, shape: (4, 64)', 'name: D.weight, shape: (64, 4)']
    for rows in ([a,a], [a,dict(b,split='dev')], [dict(a,shape=[0])]):
        try: parse(rows)
        except ValueError: pass
        else: raise AssertionError('invalid manifest accepted')
    print('PASS: canonical metadata, duplicate and family leakage rejection, invalid shape')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selftest', action='store_true'); p.add_argument('--manifest', type=Path); p.add_argument('--qwen', type=Path); p.add_argument('--store', type=Path); p.add_argument('--out', type=Path)
    p.add_argument('--qwen-manifest',type=Path);p.add_argument('--store-manifest',type=Path);p.add_argument('--parity-receipt',type=Path);p.add_argument('--family-provenance',type=Path)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu'); p.add_argument('--lease-id'); p.add_argument('--vramorama', type=Path); p.add_argument('--batch', type=int, default=4)
    a = p.parse_args()
    if a.selftest: selftest(); return
    if not all((a.manifest,a.qwen,a.store,a.out,a.qwen_manifest,a.store_manifest,a.parity_receipt,a.family_provenance)) or not 1 <= a.batch <= 4 or not a.qwen.is_dir() or not a.store.is_dir(): p.error('local directories, SHA manifests, parity receipt, family provenance, metadata and output required; batch must be 1..4')
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch
    from safetensors import safe_open
    from transformers import AutoModel, AutoTokenizer
    from theta.lape import LAYER_PROMPT, layer_string
    from research.bpd_foundations.theta01.probe import verify_checkpoint,sha_stream
    from research.bpd_foundations.overnight3050.architecture_provenance import verify_family_provenance
    assert PROMPT == LAYER_PROMPT and layer_string('E.weight',(4,64)) == 'name: E.weight, shape: (4, 64)'
    keys,family,split = parse(json.loads(a.manifest.read_text()))
    architecture_provenance=verify_family_provenance(a.manifest,a.family_provenance)
    qwen_hash=verify_checkpoint(a.qwen,a.qwen_manifest)
    store_hash=verify_checkpoint(a.store,a.store_manifest)
    parity=json.loads(a.parity_receipt.read_text())
    parity_source=Path(__file__).with_name('qwen_parity.py')
    validate_parity_receipt(parity,sha_stream(a.manifest),qwen_hash,
                            keys_hash(calibration_keys(keys,split)),sha_stream(parity_source),
                            sha_stream(Path(__file__)),a.device)
    paired = split != 'custom'
    index = {k:i for i,k in enumerate(json.loads((a.store/'lape_index.json').read_text()))}
    if not all(k in index for k in keys[paired]): raise ValueError('missing real bundled target')
    with safe_open(str(a.store/'lape.safetensors'), framework='pt', device='cpu') as f:
        mat=f.get_slice('embeddings')
        y=np.stack([mat[index[k]:index[k]+1].float().numpy()[0,:512] for k in keys[paired]]) if paired.any() else np.empty((0,512),np.float32)
    torch.set_num_threads(2); device=torch.device(a.device)
    if device.type=='cuda':
        if not a.lease_id or not a.vramorama: p.error('actual external lease and VRAMorama executable required')
        from research.bpd_foundations.theta01.probe import check_cuda_lease
        check_cuda_lease(a.lease_id,a.vramorama)
    tok=AutoTokenizer.from_pretrained(str(a.qwen.resolve()), local_files_only=True, padding_side='left', trust_remote_code=False)
    terminal_token_id=validate_qwen_tokenizer(tok)
    model=AutoModel.from_pretrained(str(a.qwen.resolve()), local_files_only=True, trust_remote_code=False, torch_dtype=torch.float16 if device.type=='cuda' else torch.float32, attn_implementation='eager').eval().requires_grad_(False).to(device)
    start=time.monotonic(); chunks=[]
    with torch.inference_mode():
        for i in range(0,len(keys),a.batch):
            inputs=tok([PROMPT+k for k in keys[i:i+a.batch]],padding=True,return_tensors='pt',truncation=False).to(device)
            validate_tokens(inputs, terminal_token_id)
            h=model(**inputs,use_cache=False).last_hidden_state[:,-1,:512].float()
            if h.shape[1]!=512 or not torch.isfinite(h).all() or not bool((h.norm(dim=1)>1e-12).all()): raise ValueError('invalid embedding')
            chunks.append(torch.nn.functional.normalize(h,dim=1).cpu().numpy())
    if device.type=='cuda': torch.cuda.synchronize()
    x=np.concatenate(chunks); a.out.mkdir(parents=True,exist_ok=False)
    if paired.any(): np.savez(a.out/'pairs.npz',small=x[paired],target=y,keys=keys[paired],family=family[paired],split=split[paired])
    if (~paired).any(): np.savez(a.out/'custom.npz',small=x[~paired],keys=keys[~paired],family=family[~paired],tensor_keys=np.array([r['key'] for r,k in zip(json.loads(a.manifest.read_text()),paired) if not k]))
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    receipt=dict(device=str(device),dtype=str(next(model.parameters()).dtype),torch=str(torch.__version__),lease_id=a.lease_id,n_pairs=int(paired.sum()),n_custom=int((~paired).sum()),seconds=time.monotonic()-start,peak_allocated=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,manifest_sha256=sha(a.manifest),family_provenance_sha256=sha(a.family_provenance),architecture_provenance=architecture_provenance,architecture_provenance_source_sha256=sha(Path(__file__).with_name('architecture_provenance.py')),qwen_manifest_sha256=qwen_hash,store_manifest_sha256=store_hash,parity_receipt_sha256=sha(a.parity_receipt),outputs={f.name:sha(f) for f in a.out.glob('*.npz')},source_sha256=sha(Path(__file__)))
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__': main()
