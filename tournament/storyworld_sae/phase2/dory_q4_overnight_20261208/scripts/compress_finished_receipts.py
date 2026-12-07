"""Apply transparent NTFS compression to finished receipts and verify every hash."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

root=Path(__file__).resolve().parent.parent/'outputs'
files=[root/'q4-boolean-semantic-gym/native.jsonl',root/'q4-boolean-semantic-gym/fit-captures.jsonl',
       root/'q4-boolean-lens-pilot/fit-captures.jsonl',root/'q4-boolean-normalized-lens-pilot/fit-captures.jsonl',
       root/'q4-head-gradient/perturbed-native.jsonl',root/'q4-expanded-lens-pilot/fit-captures.jsonl',
       root/'q4-radius-lens-pilot/fit-captures.jsonl']

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

before=shutil.disk_usage(root).free
records=[]
for file in files:
    prior=sha(file)
    result=subprocess.run(['compact.exe','/c','/i','/q',str(file)],capture_output=True,text=True,check=False)
    after=sha(file)
    records.append({'path':str(file.relative_to(root)),'sha256':prior,'unchanged':prior==after,'compact_exit':result.returncode})
    if result.returncode or prior!=after: raise RuntimeError('compression or verification failed: '+str(file))
summary={'scope':'Transparent NTFS compression of completed task receipts; paths and contents retained.',
         'free_bytes_before':before,'free_bytes_after':shutil.disk_usage(root).free,'files':records}
(root/'receipt-compression-audit.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
print(json.dumps({'free_bytes_before':before,'free_bytes_after':summary['free_bytes_after'],'verified_files':len(records)}))
