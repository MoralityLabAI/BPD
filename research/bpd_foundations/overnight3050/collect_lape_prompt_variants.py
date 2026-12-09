"""Collect fixed wrapper/index perturbations with local CPU Qwen only."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import torch
    from transformers import AutoModel,AutoTokenizer
    from theta.lape import LAYER_PROMPT,layer_string
    from research.bpd_foundations.theta01.probe import verify_checkpoint
    from research.bpd_foundations.overnight3050.collect_pairs import PROMPT,parse,validate_qwen_tokenizer,validate_tokens,calibration_keys,keys_hash,validate_parity_receipt
    from research.bpd_foundations.overnight3050.architecture_provenance import verify_family_provenance
    if PROMPT!=LAYER_PROMPT:raise ValueError('upstream prompt mismatch')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    metadata=a.base/'additional-family-frozen/layers.json';provenance=a.base/'additional-family-frozen/family-provenance.json'
    rows=json.loads(metadata.read_text(encoding='utf8'));keys,families,_=parse(rows);verify_family_provenance(metadata,provenance)
    paired=a.base/'additional-family-pairs/pairs.npz';previous=json.loads((paired.parent/'receipt.json').read_text(encoding='utf8'))
    if sha(paired)!=previous['pairs_sha256'] or sha(metadata)!=previous['metadata_sha256'] or sha(provenance)!=previous['family_provenance_sha256']:raise ValueError('original metadata/pairs mismatch')
    with np.load(paired,allow_pickle=False) as z:original=z['small'].copy();saved_keys=z['keys'].copy();saved_families=z['family'].copy()
    if len(rows)!=64 or original.shape!=(64,512) or not np.array_equal(keys,saved_keys) or not np.array_equal(families,saved_families):raise ValueError('roster mismatch')
    qwen=a.base/'inputs/qwen';qmanifest=a.base/'receipts/qwen/checkpoint-manifest.json';qhash=verify_checkpoint(qwen,qmanifest)
    old=a.base/'family-frozen/layers.json';okeys,_,osplit=parse(json.loads(old.read_text(encoding='utf8')))
    parity_path=a.base/'family-parity/report.json';parity=json.loads(parity_path.read_text(encoding='utf8'));src=Path(__file__).parent
    validate_parity_receipt(parity,sha(old),qhash,keys_hash(calibration_keys(okeys,osplit)),sha(src/'qwen_parity.py'),sha(src/'collect_pairs.py'),'cpu')
    names=[];numeric=[];changed=[]
    for row in rows:
        name=row['key'];n='.'.join('0' if part.isdigit() else part for part in name.split('.'))
        names.append(layer_string('wrapper.'+name,tuple(row['shape'])));numeric.append(layer_string(n,tuple(row['shape'])));changed.append(n!=name)
    prompts=names+[numeric[i] for i in range(64) if changed[i]]
    tok=AutoTokenizer.from_pretrained(str(qwen.resolve()),local_files_only=True,padding_side='left',trust_remote_code=False);terminal=validate_qwen_tokenizer(tok)
    lengths=[len(tok(PROMPT+k,truncation=False)['input_ids']) for k in prompts]
    if max(lengths)>256:raise ValueError('prompt exceeds limit')
    model=AutoModel.from_pretrained(str(qwen.resolve()),local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32,attn_implementation='eager').eval().requires_grad_(False).to('cpu')
    def embed(batch):
        items=tok([PROMPT+k for k in batch],padding=True,return_tensors='pt',truncation=False);validate_tokens(items,terminal)
        h=model(**items,use_cache=False).last_hidden_state[:,-1,:512].float()
        if not torch.isfinite(h).all() or not bool((h.norm(dim=1)>1e-12).all()):raise ValueError('invalid embedding')
        return torch.nn.functional.normalize(h,dim=1).numpy()
    start=time.monotonic();vectors=[]
    with torch.inference_mode():
        replay=embed([str(keys[0])])[0];replay_cos=float(np.dot(replay,original[0]))
        if replay_cos<.99999:raise ValueError('original CPU embedding replay mismatch')
        for i in range(0,len(prompts),2):vectors.extend(embed(prompts[i:i+2]))
    arr=np.stack(vectors);wrap=arr[:64];normed=original.copy();normed[np.asarray(changed)]=arr[64:];seconds=time.monotonic()-start
    a.out.mkdir(parents=True,exist_ok=False)
    np.savez(a.out/'variants.npz',keys=keys,family=families,wrapper=wrap,numeric_zero=normed,changed=np.asarray(changed),
             wrapper_keys=np.asarray(names),numeric_keys=np.asarray(numeric))
    receipt={'scope':'fixed wrapper and numeric-name perturbations on two exposed development classes',
             'device':'cpu','dtype':'torch.float32','n_original':64,'n_numeric_changed':int(sum(changed)),
             'n_variant_embeddings':len(prompts),'prompt_min_tokens':min(lengths),'prompt_max_tokens':max(lengths),
             'original_first_replay_cosine':replay_cos,'inference_seconds':seconds,'metadata_sha256':sha(metadata),
             'family_provenance_sha256':sha(provenance),'original_pairs_sha256':sha(paired),
             'qwen_manifest_sha256':qhash,'parity_receipt_sha256':sha(parity_path),'variants_sha256':sha(a.out/'variants.npz'),
             'source_sha256':sha(Path(__file__))}
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8');print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
