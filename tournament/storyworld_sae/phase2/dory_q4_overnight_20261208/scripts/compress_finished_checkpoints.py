"""Compress completed checkpoints transparently, preserving and checking content."""
import hashlib,json,shutil,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent.parent/'outputs'
files=sorted(root.rglob('*.pt'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
before=shutil.disk_usage(root).free; records=[]
for p in files:
    h=sha(p)
    subprocess.run(['compact.exe','/c','/i','/q',str(p)],check=True,capture_output=True)
    if sha(p)!=h: raise ValueError(f'content changed: {p}')
    records.append({'path':str(p.relative_to(root)),'sha256':h})
result={'free_bytes_before':before,'free_bytes_after':shutil.disk_usage(root).free,'verified_checkpoints':len(records),'files':records}
(root/'checkpoint-compression-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='files'}))
