"""Collect 64 new exact-store pairs with the frozen CPU Qwen inference path."""
import argparse,gc,hashlib,json,os,time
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
    from safetensors import safe_open
    from transformers import AutoModel,AutoTokenizer
    from theta.lape import LAYER_PROMPT,layer_string
    from research.bpd_foundations.theta01.probe import verify_checkpoint
    from research.bpd_foundations.overnight3050.collect_pairs import PROMPT,parse,validate_qwen_tokenizer,validate_tokens,calibration_keys,keys_hash,validate_parity_receipt
    from research.bpd_foundations.overnight3050.architecture_provenance import verify_family_provenance
    assert PROMPT==LAYER_PROMPT and layer_string('E.weight',(4,64))=='name: E.weight, shape: (4, 64)'
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    old=a.base/'family-frozen/layers.json';new=a.base/'additional-family-frozen/layers.json'
    provenance=a.base/'additional-family-frozen/family-provenance.json'
    keys,family,split=parse(json.loads(new.read_text(encoding='utf8')))
    oldkeys,_,oldsplit=parse(json.loads(old.read_text(encoding='utf8')))
    if len(keys)!=64 or set(family)!={'family-14','family-15'} or any(sum(family==f)!=32 for f in set(family)) or any(split!='dev') or set(keys)&set(oldkeys):raise ValueError('additional family roster mismatch')
    families=verify_family_provenance(new,provenance)
    qwen_manifest=a.base/'receipts/qwen/checkpoint-manifest.json';store_manifest=a.base/'receipts/theta/store-manifest.json'
    qwen_hash=verify_checkpoint(a.base/'inputs/qwen',qwen_manifest)
    store_hash=verify_checkpoint(a.base/'inputs/theta/preprocessing',store_manifest)
    parity_path=a.base/'family-parity/report.json';parity=json.loads(parity_path.read_text(encoding='utf8'))
    src=Path(__file__).parent
    validate_parity_receipt(parity,sha(old),qwen_hash,keys_hash(calibration_keys(oldkeys,oldsplit)),sha(src/'qwen_parity.py'),sha(src/'collect_pairs.py'),'cpu')
    bridge=a.base/'family-bridge/bridge.npz';report=json.loads((a.base/'family-bridge/report.json').read_text(encoding='utf8'))
    if sha(bridge)!=report['bridge_sha256'] or sha(a.base/'family-pairs-cpu/pairs.npz')!=report['input_sha256'] or sha(src/'lape_bridge.py')!=report['source_sha256'] or report['geometry_gate'] is not True:raise ValueError('frozen bridge lineage mismatch')
    store=a.base/'inputs/theta/preprocessing';idx={key:i for i,key in enumerate(json.loads((store/'lape_index.json').read_text(encoding='utf8')))}
    if any(key not in idx for key in keys):raise ValueError('target string absent from exact store')
    with safe_open(str(store/'lape.safetensors'),framework='pt',device='cpu') as f:
        matrix=f.get_slice('embeddings');targets=np.stack([matrix[idx[k]:idx[k]+1].float().numpy()[0,:512] for k in keys])
    del idx,matrix;gc.collect()
    tok=AutoTokenizer.from_pretrained(str((a.base/'inputs/qwen').resolve()),local_files_only=True,padding_side='left',trust_remote_code=False)
    terminal=validate_qwen_tokenizer(tok)
    model=AutoModel.from_pretrained(str((a.base/'inputs/qwen').resolve()),local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32,attn_implementation='eager').eval().requires_grad_(False).to('cpu')
    start=time.monotonic();vectors=[]
    with torch.inference_mode():
        for i in range(0,len(keys),2):
            encoded=tok([PROMPT+k for k in keys[i:i+2]],padding=True,return_tensors='pt',truncation=False)
            validate_tokens(encoded,terminal);h=model(**encoded,use_cache=False).last_hidden_state[:,-1,:512].float()
            if not torch.isfinite(h).all() or not bool((h.norm(dim=1)>1e-12).all()):raise ValueError('invalid embedding')
            vectors.append(torch.nn.functional.normalize(h,dim=1).numpy())
    seconds=time.monotonic()-start;a.out.mkdir(parents=True,exist_ok=False)
    np.savez(a.out/'pairs.npz',small=np.concatenate(vectors),target=targets,keys=keys,family=family,split=split)
    receipt={'device':'cpu','dtype':'torch.float32','n_pairs':len(keys),'n_families':len(families),'inference_seconds':seconds,
             'metadata_sha256':sha(new),'family_provenance_sha256':sha(provenance),'original_metadata_sha256':sha(old),
             'qwen_manifest_sha256':qwen_hash,'store_manifest_sha256':store_hash,'parity_receipt_sha256':sha(parity_path),
             'bridge_sha256':sha(bridge),'bridge_report_sha256':sha(a.base/'family-bridge/report.json'),
             'pairs_sha256':sha(a.out/'pairs.npz'),'source_sha256':sha(Path(__file__)),
             'scope':'two additional development classes; no confirmation or behavioral evidence'}
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8');print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
