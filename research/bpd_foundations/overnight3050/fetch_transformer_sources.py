"""Verify installed architecture implementation bytes against an immutable release."""
import hashlib,json,urllib.request
from pathlib import Path

REVISION='753d61104116eefc8ffc977327b441ee0c8d599f'
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--schemas',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    data=json.loads((a.schemas/'schema-receipt.json').read_text(encoding='utf8'))
    selected=set(data['eligible_order'][:12]);out=[]
    for row in data['candidate_results']:
        if row['model'] not in selected:continue
        path='src/'+row['module'].replace('.','/')+'.py'
        url=f'https://raw.githubusercontent.com/huggingface/transformers/{REVISION}/{path}'
        record={'model':row['model'],'module':row['module'],'url':url,'revision':REVISION}
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'BPD-family-schema-audit/1.0'})
            with urllib.request.urlopen(req,timeout=40) as response:raw=response.read()
            sha=hashlib.sha256(raw).hexdigest()
            record.update(sha256=sha,installed_sha256=row['source_sha256'],identical=sha==row['source_sha256'])
            (a.out/f"{row['order']:02d}-modeling.py").write_bytes(raw)
        except Exception as exc:record.update(identical=False,error=f'{type(exc).__name__}: {exc}')
        out.append(record);(a.out/'source-audit.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(record),flush=True)
    if len(out)!=12 or not all(x['identical'] for x in out):raise SystemExit('source verification incomplete')
if __name__=='__main__':main()
