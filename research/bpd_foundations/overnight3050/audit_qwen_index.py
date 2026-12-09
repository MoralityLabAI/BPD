"""Audit stored Qwen index vectors, source bindings and retrieval ordering."""
import argparse,json,math,subprocess
from pathlib import Path
import numpy as np
from research.bpd_foundations.overnight3050.semantic_index import document
from research.bpd_foundations.theta01.probe import sha_stream

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--atlas',type=Path,required=True)
    p.add_argument('--index',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    receipt=json.loads((a.index/'receipt.json').read_text());
    if sha_stream(a.atlas)!=receipt['atlas_sha256']:raise ValueError('atlas hash mismatch')
    for name,wanted in receipt['outputs'].items():
        if sha_stream(a.index/name)!=wanted:raise ValueError('output hash mismatch: '+name)
    rows=[json.loads(x) for x in a.atlas.read_text(encoding='utf8').splitlines() if x.strip()]
    records=[json.loads(x) for x in (a.index/'records.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
    if len(rows)!=len(records) or len(rows)!=receipt['n_documents']:raise ValueError('record count mismatch')
    for row,stored in zip(rows,records):
        expected=document(row)
        if any(stored[k]!=expected[k] for k in ('id','source','text')):raise ValueError('document mismatch')
    with np.load(a.index/'embeddings.npz',allow_pickle=False) as z:
        matrix=z['embeddings'];ids=z['ids'];urls=z['urls']
        if (matrix.shape!=(len(rows),1024) or matrix.dtype!=np.float32 or not np.isfinite(matrix).all() or
            ids.tolist()!=[r['id'] for r in records] or urls.tolist()!=[r['source']['url'] for r in records]):
            raise ValueError('index vector or metadata mismatch')
        max_norm_error=float(np.max(np.abs(np.linalg.norm(matrix,axis=1)-1)))
        if max_norm_error>1e-5:raise ValueError('index vectors not normalized')
    queries=json.loads((a.index/'queries.json').read_text());by_id={r['id']:r['source'] for r in records};checked=[]
    for query in queries:
        scores=[]
        for match in query['matches']:
            if match['id'] not in by_id or match['source']!=by_id[match['id']]:raise ValueError('retrieval source mismatch')
            score=match['score']
            if not isinstance(score,(int,float)) or not math.isfinite(score) or not -1.00001<=score<=1.00001:raise ValueError('invalid score')
            scores.append(score);src=match['source']
            blob=subprocess.check_output(['git','rev-parse',src['commit']+':'+src['path']],text=True).strip()
            if blob!=src['git_blob_sha1']:raise ValueError('retrieved source blob mismatch')
            checked.append({'id':match['id'],'blob':blob})
        if scores!=sorted(scores,reverse=True):raise ValueError('retrieval ordering mismatch')
    result={'status':'PASS','scope':'saved index integrity and pinned retrieval sources; no model rerun',
            'documents':len(rows),'queries':len(queries),'retrieved_source_checks':checked,
            'truncated_documents':[r['id'] for r in records if r['truncated']],
            'maximum_vector_norm_error':max_norm_error,'ranking_numeric_replay':'not available: query vector was not saved',
            'source_sha256':sha_stream(Path(__file__)),'index_receipt_sha256':sha_stream(a.index/'receipt.json')}
    a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result))
if __name__=='__main__':main()
