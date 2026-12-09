"""Build and query a source-linked Qwen index of shareable atlas metadata."""
import argparse,json,os,re,time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from research.bpd_foundations.overnight3050.collect_pairs import (
    parse,calibration_keys,keys_hash,validate_parity_receipt,validate_tokens,validate_qwen_tokenizer)
from research.bpd_foundations.theta01.probe import verify_checkpoint,sha_stream

FIELDS=('objective','physical_constraints','activation_geometry','weight_geometry','model_checkpoint','optimizer','controls')
QUERY_INSTRUCTION='Retrieve source-locked BPD research summaries by mechanism and evidence scope.'
def document(row):
    identifier=row.get('id');source=row.get('source',{})
    commit=source.get('commit');path=source.get('path');blob=source.get('git_blob_sha1');url=source.get('url')
    if (not isinstance(identifier,str) or not identifier.strip() or
        not isinstance(commit,str) or not re.fullmatch(r'[0-9a-f]{40}',commit) or
        not isinstance(blob,str) or not re.fullmatch(r'[0-9a-f]{40}',blob) or
        not isinstance(path,str) or not path or path.startswith('/') or '\\' in path or '..' in Path(path).parts or
        url!='https://github.com/MoralityLabAI/BPD/blob/'+commit+'/'+path):
        raise ValueError('invalid source-locked atlas row')
    lines=['id: '+identifier]
    for key in FIELDS:
        if row.get(key) is not None:
            lines.append(key+': '+json.dumps(row[key],ensure_ascii=False,sort_keys=True,separators=(',',':')))
    return {'id':identifier,'source':source,'text':'\n'.join(lines)}

def rank_embeddings(matrix, query, records, top_k):
    x=np.asarray(matrix,dtype=np.float32);q=np.asarray(query,dtype=np.float32)
    if (x.ndim!=2 or q.shape!=(x.shape[1],) or len(records)!=len(x) or
        not 1<=top_k<=len(x) or not np.isfinite(x).all() or not np.isfinite(q).all()):
        raise ValueError('invalid retrieval inputs')
    norms=np.linalg.norm(x,axis=1);qn=np.linalg.norm(q)
    if np.any(norms<=1e-12) or qn<=1e-12:raise ValueError('zero retrieval vector')
    scores=(x/norms[:,None])@(q/qn)
    order=np.argsort(-scores,kind='stable')[:top_k]
    return [{'id':records[i]['id'],'source':records[i]['source'],'score':float(scores[i])} for i in order]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('atlas','qwen','qwen-manifest','layers-manifest','parity-receipt','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--lease-id')
    p.add_argument('--vramorama',type=Path);p.add_argument('--batch',type=int,default=2)
    p.add_argument('--query',action='append',default=[]);p.add_argument('--top-k',type=int,default=5)
    a=p.parse_args()
    if not 1<=a.batch<=4:p.error('batch must be 1..4')
    rows=[json.loads(line) for line in a.atlas.read_text(encoding='utf8').splitlines() if line.strip()]
    records=[document(row) for row in rows]
    if (not records or len({r['id'] for r in records})!=len(records) or a.top_k<1 or
        (a.query and a.top_k>len(records))):
        p.error('atlas IDs must be unique and top-k in range')
    qwen_hash=verify_checkpoint(a.qwen,a.qwen_manifest)
    keys,_,split=parse(json.loads(a.layers_manifest.read_text(encoding='utf8')))
    parity=json.loads(a.parity_receipt.read_text(encoding='utf8'))
    source=Path(__file__).with_name('qwen_parity.py');collector=Path(__file__).with_name('collect_pairs.py')
    validate_parity_receipt(parity,sha_stream(a.layers_manifest),qwen_hash,
        keys_hash(calibration_keys(keys,split)),sha_stream(source),sha_stream(collector),a.device)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if a.device=='cuda':
        if not a.lease_id or not a.vramorama:p.error('actual CUDA lease and VRAMorama executable required')
        from research.bpd_foundations.theta01.probe import check_cuda_lease
        check_cuda_lease(a.lease_id,a.vramorama)
    start=time.monotonic()
    tok=AutoTokenizer.from_pretrained(str(a.qwen.resolve()),local_files_only=True,padding_side='left',trust_remote_code=False)
    terminal_token_id=validate_qwen_tokenizer(tok)
    model=AutoModel.from_pretrained(str(a.qwen.resolve()),local_files_only=True,trust_remote_code=False,
        torch_dtype=torch.float16 if a.device=='cuda' else torch.float32,attn_implementation='eager').eval().requires_grad_(False).to(a.device)
    load_seconds=time.monotonic()-start
    def embed(texts):
        chunks=[];counts=[]
        with torch.inference_mode():
            for i in range(0,len(texts),a.batch):
                batch=texts[i:i+a.batch]
                counts.extend(len(tok(t,add_special_tokens=True,truncation=False)['input_ids']) for t in batch)
                inputs=tok(batch,padding=True,truncation=True,max_length=256,return_tensors='pt').to(a.device)
                validate_tokens(inputs,terminal_token_id)
                hidden=model(**inputs,use_cache=False).last_hidden_state[:,-1,:].float()
                if hidden.shape!=(len(batch),1024) or not torch.isfinite(hidden).all() or not bool((hidden.norm(dim=1)>1e-12).all()):
                    raise ValueError('invalid Qwen index embedding')
                chunks.append(torch.nn.functional.normalize(hidden,dim=1).cpu().numpy())
        if a.device=='cuda':torch.cuda.synchronize()
        return np.concatenate(chunks).astype(np.float32),counts
    begin=time.monotonic();matrix,counts=embed([r['text'] for r in records])
    for record,n in zip(records,counts):record.update(token_count=n,truncated=n>256)
    query_results=[]
    if a.query:
        prompts=['Instruct: '+QUERY_INSTRUCTION+'\nQuery:'+q for q in a.query]
        vectors,query_counts=embed(prompts)
        query_results=[{'query':q,'token_count':n,'truncated':n>256,
                        'matches':rank_embeddings(matrix,v,records,a.top_k)}
                       for q,n,v in zip(a.query,query_counts,vectors)]
    elapsed=time.monotonic()-begin
    a.out.mkdir(parents=True,exist_ok=False)
    np.savez(a.out/'embeddings.npz',embeddings=matrix,ids=np.array([r['id'] for r in records]),
             urls=np.array([r['source']['url'] for r in records]))
    (a.out/'records.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in records),encoding='utf8')
    (a.out/'queries.json').write_text(json.dumps(query_results,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
    receipt={'evidence':'retrieval index only; not labels, independent roots or behavioral evidence',
             'atlas_sha256':sha_stream(a.atlas),'qwen_manifest_sha256':qwen_hash,
             'layers_manifest_sha256':sha_stream(a.layers_manifest),'parity_receipt_sha256':sha_stream(a.parity_receipt),
             'source_sha256':sha_stream(Path(__file__)),'document_fields':list(FIELDS),
             'n_documents':len(records),'n_queries':len(a.query),'dimension':1024,'dtype':'float32',
             'device':a.device,'lease_id':a.lease_id,'load_seconds':load_seconds,'inference_seconds':elapsed,
             'peak_allocated':torch.cuda.max_memory_allocated() if a.device=='cuda' else None,
             'peak_reserved':torch.cuda.max_memory_reserved() if a.device=='cuda' else None,
             'outputs':{x.name:sha_stream(x) for x in (a.out/'embeddings.npz',a.out/'records.jsonl',a.out/'queries.json')}}
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({'documents':len(records),'queries':len(a.query),'seconds':elapsed}))
if __name__=='__main__':main()
