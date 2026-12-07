"""Losslessly compress completed immutable receipts with verified contents."""
import hashlib,json,shutil,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent.parent/'outputs'
paths=[
 'q4-boolean-semantic-gym/native.jsonl','q4-boolean-semantic-gym/fit-captures.jsonl',
 'q4-boolean-lens-pilot/fit-captures.jsonl','q4-boolean-normalized-lens-pilot/fit-captures.jsonl',
 'q4-head-gradient/perturbed-native.jsonl','q4-boolean-final-views/native.jsonl',
 'q4-boolean-final-views/view-captures.jsonl','q4-boolean-exploratory-views/native.jsonl',
 'q4-boolean-exploratory-views/view-captures.jsonl','q4-expanded-lens-pilot/fit-captures.jsonl',
 'q4-more-lens-pilot/fit-captures.jsonl','q4-more-normalized-lens-pilot/fit-captures.jsonl']
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
before=shutil.disk_usage(root).free; records=[]
for name in paths:
    p=root/name; h=sha(p)
    r=subprocess.run(['compact.exe','/c','/f','/i','/q',str(p)],capture_output=True,text=True)
    after=sha(p)
    records.append({'path':name,'sha256':h,'unchanged':h==after,'compact_exit':r.returncode})
    if h!=after or r.returncode: raise RuntimeError(f'compression failed: {name} {r.stdout} {r.stderr}')
result={'free_bytes_before':before,'free_bytes_after':shutil.disk_usage(root).free,'files':records}
(root/'receipt-ntfs-compression-restoration-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'free_bytes_before':before,'free_bytes_after':result['free_bytes_after'],'verified_files':len(records)}))
