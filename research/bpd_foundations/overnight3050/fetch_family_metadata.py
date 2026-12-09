"""Fetch only frozen public model configuration metadata, never model weights."""
import hashlib,json,time,urllib.request
from pathlib import Path

MODELS=['google-bert/bert-base-uncased','albert/albert-base-v2',
 'FacebookAI/roberta-base','distilbert/distilbert-base-uncased',
 'google/electra-small-discriminator','microsoft/deberta-v3-small',
 'openai-community/gpt2','facebook/bart-base','google-t5/t5-small',
 'google/vit-base-patch16-224','google/mobilebert-uncased',
 'facebook/convnext-tiny-224','microsoft/beit-base-patch16-224',
 'microsoft/swin-tiny-patch4-window7-224','facebook/wav2vec2-base',
 'openai/clip-vit-base-patch32']

def get(url):
    req=urllib.request.Request(url,headers={'User-Agent':'BPD-family-schema-audit/1.0'})
    with urllib.request.urlopen(req,timeout=40) as response: return response.read()

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False); result=[]
    for i,model in enumerate(MODELS):
        entry={'order':i,'model':model}
        try:
            info=json.loads(get('https://huggingface.co/api/models/'+model))
            revision=info['sha']
            if len(revision)!=40 or any(c not in '0123456789abcdef' for c in revision):raise ValueError('invalid revision')
            listing=json.loads(get(f'https://huggingface.co/api/models/{model}/tree/{revision}'))
            source=next(x for x in listing if x.get('path')=='config.json')
            raw=get(f'https://huggingface.co/{model}/resolve/{revision}/config.json')
            blob=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
            if blob!=source['oid']:raise ValueError('publisher Git blob mismatch')
            folder=a.out/f'{i:02d}';folder.mkdir();(folder/'config.json').write_bytes(raw)
            entry.update(status='ok',revision=revision,publisher_git_blob=blob,sha256=hashlib.sha256(raw).hexdigest(),size=len(raw))
        except Exception as exc:entry.update(status='error',error=f'{type(exc).__name__}: {exc}')
        result.append(entry);(a.out/'download-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(entry),flush=True)
    if len(result)!=len(MODELS):raise RuntimeError('incomplete receipt')
if __name__=='__main__':main()
