"""Freeze deterministic engineering-only Qwen parity metadata from the index."""
import argparse,ast,hashlib,json,re
from pathlib import Path
from research.bpd_foundations.overnight3050.collect_pairs import parse

PIN='b654ac413a57ae8324119bc1677ed066efb83c6dc8bc9f43325d25a91784d535'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--index',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if sha(a.index)!=PIN:raise ValueError('publisher index hash mismatch')
    with a.index.open(encoding='utf8') as f:text=f.read(65536)
    if not text.startswith('['):raise ValueError('unexpected index format')
    decoder=json.JSONDecoder();pos=1;rows=[]
    while len(rows)<16:
        while pos<len(text) and text[pos] in ' \r\n\t,':pos+=1
        item,pos=decoder.raw_decode(text,pos)
        match=re.fullmatch(r'name: (.+), shape: (\(.+\))',item)
        if not match:raise ValueError('invalid canonical layer string')
        shape=ast.literal_eval(match.group(2))
        if not isinstance(shape,tuple):raise ValueError('invalid layer shape')
        rows.append({'key':match.group(1),'shape':list(shape),'family':'engineering_parity_only','split':'fit'})
    keys,_,_=parse(rows)
    if len(keys)!=16:raise ValueError('invalid calibration roster')
    a.out.mkdir(parents=True,exist_ok=False)
    path=a.out/'layers.json';path.write_text(json.dumps(rows,indent=2)+'\n',encoding='utf8')
    receipt={'scope':'engineering parity only; not architecture-family provenance or held-out LAPE',
             'source_index_sha256':PIN,'metadata_sha256':sha(path),'source_sha256':sha(Path(__file__)),'count':16}
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'count':len(rows),'metadata_sha256':receipt['metadata_sha256']}))
if __name__=='__main__':main()
