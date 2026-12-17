"""Download only a publisher-pinned inventory, verify each byte, and retain receipts."""
import argparse,hashlib,json,os,time,urllib.parse,urllib.request
from pathlib import Path

def sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def verify(path,entry):
    if path.stat().st_size!=entry['bytes']:raise ValueError('publisher size mismatch: '+entry['path'])
    if entry.get('lfs_sha256'):
        digest=sha_file(path)
        if digest!=entry['lfs_sha256']:raise ValueError('publisher LFS hash mismatch: '+entry['path'])
    else:
        h=hashlib.sha1(('blob %d\0'%entry['bytes']).encode())
        with path.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        if h.hexdigest()!=entry['git_blob']:raise ValueError('publisher Git blob mismatch: '+entry['path'])
        digest=sha_file(path)
    return digest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inventory',type=Path,required=True)
    p.add_argument('--repository',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
    data=json.loads(a.inventory.read_text(encoding='utf8'));spec=next(x for x in data if x['repo']==a.repository)
    a.out.mkdir(parents=True,exist_ok=True);a.receipt.mkdir(parents=True,exist_ok=True)
    root=a.out.resolve();records=[];start=time.monotonic()
    for entry in spec['files']:
        if time.time()>=a.deadline:raise TimeoutError('provisioning deadline')
        rel=Path(entry['path']);target=(root/rel).resolve()
        if rel.is_absolute() or '..' in rel.parts or not target.is_relative_to(root):raise ValueError('unsafe inventory path')
        target.parent.mkdir(parents=True,exist_ok=True);partial=target.with_name(target.name+'.part')
        if target.exists():
            digest=verify(target,entry);records.append({'path':entry['path'],'sha256':digest,'bytes':entry['bytes']});continue
        offset=partial.stat().st_size if partial.exists() else 0
        if offset>entry['bytes']:raise ValueError('partial exceeds publisher size')
        if offset<entry['bytes']:
            quoted=urllib.parse.quote(entry['path'],safe='/')
            url='https://huggingface.co/'+spec['repo']+'/resolve/'+spec['revision']+'/'+quoted+'?download=true'
            headers={'User-Agent':'BPD-local-provisioning/1.0'}
            if offset:headers['Range']='bytes=%d-'%offset
            req=urllib.request.Request(url,headers=headers)
            print(json.dumps({'file':entry['path'],'offset':offset,'bytes':entry['bytes']}),flush=True)
            with urllib.request.urlopen(req,timeout=90) as response:
                if offset and response.status!=206:raise ValueError('server did not honor resume range')
                with partial.open('ab' if offset else 'xb') as out:
                    sofar=offset;last=offset
                    while True:
                        if time.time()>=a.deadline:raise TimeoutError('provisioning deadline')
                        b=response.read(4*1024*1024)
                        if not b:break
                        out.write(b);sofar+=len(b)
                        if sofar>entry['bytes']:raise ValueError('download exceeded publisher size')
                        if sofar-last>=128*1024*1024:
                            print(json.dumps({'file':entry['path'],'downloaded':sofar}),flush=True);last=sofar
        digest=verify(partial,entry);partial.replace(target)
        records.append({'path':entry['path'],'sha256':digest,'bytes':entry['bytes']})
    expected={x['path'] for x in spec['files']}
    actual={x.relative_to(root).as_posix() for x in root.rglob('*') if x.is_file()}
    if actual!=expected:raise ValueError('unexpected extra checkpoint files')
    manifest={'files':[{'path':x['path'],'sha256':x['sha256']} for x in records]}
    (a.receipt/'checkpoint-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    receipt={'repository':spec['repo'],'revision':spec['revision'],'input_directory':str(root),
             'publisher_inventory_sha256':sha_file(a.inventory),'files':records,
             'total_bytes':sum(x['bytes'] for x in records),'wall_seconds':time.monotonic()-start,
             'source_sha256':sha_file(Path(__file__)),'status':'VERIFIED'}
    (a.receipt/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'status':'VERIFIED','repository':spec['repo'],'total_bytes':receipt['total_bytes']}),flush=True)
if __name__=='__main__':main()
