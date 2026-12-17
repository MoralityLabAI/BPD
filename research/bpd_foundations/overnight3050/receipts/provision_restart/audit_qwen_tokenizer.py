"""Inspect the actual verified local Qwen tokenizer without loading weights."""
import hashlib,json,os
from pathlib import Path
from transformers import AutoTokenizer
from research.bpd_foundations.overnight3050.collect_pairs import validate_tokens,validate_qwen_tokenizer

base=Path(os.environ['PROVISION_ROOT']);root=base/'inputs/qwen'
manifest=json.loads((base/'receipts/qwen/checkpoint-manifest.json').read_text())
expected={x['path']:x['sha256'] for x in manifest['files']}
for name in ('tokenizer.json','tokenizer_config.json','config.json'):
    got=hashlib.sha256((root/name).read_bytes()).hexdigest()
    if got!=expected[name]:raise ValueError('tokenizer input hash mismatch: '+name)
tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,padding_side='left',trust_remote_code=False)
texts=['Instruct: Represent a parameter tensor.\nQuery:name: E.weight, shape: (4, 64)',
       'Instruct: Represent a parameter tensor in a neural network.\nQuery:name: R.weight, shape: (4, 5)']
items=tok(texts,padding=True,truncation=False,return_tensors='pt')
terminal=validate_qwen_tokenizer(tok);validate_tokens(items,terminal)
if bool(items['attention_mask'][:,0].all()):raise ValueError('expected a left-padded test batch')
print(json.dumps({'scope':'real tokenizer only; no model weights loaded','is_fast':tok.is_fast,
    'configured_eos_token':tok.eos_token,'configured_eos_id':tok.eos_token_id,
    'pad_token':tok.pad_token,'pad_id':tok.pad_token_id,
    'last_ids':items['input_ids'][:,-1].tolist(),'last_tokens':[tok.convert_ids_to_tokens(int(x)) for x in items['input_ids'][:,-1]],
    'last_attention':items['attention_mask'][:,-1].tolist(),
    'tokenizer_json_sha256':expected['tokenizer.json'],'tokenizer_config_sha256':expected['tokenizer_config.json']}))
