import hashlib, json, shutil, subprocess
from pathlib import Path

root = Path(__file__).resolve().parent.parent / 'outputs'
files = [root / 'q4-boolean-final-views' / x for x in ('native.jsonl', 'view-captures.jsonl')]
files += [root / p for p in ('q4-archived-lens-pilot/fit-captures.jsonl',
    'q4-head-parity/native.jsonl', 'q4-datagoblin-breadth/native.jsonl',
    'q4-datagoblin-breadth/fit-captures.jsonl', 'q4-head-gradient/initial-native.jsonl')]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20), b''): h.update(b)
    return h.hexdigest()
before=shutil.disk_usage(root).free
records=[]
for p in files:
    original=sha(p)
    subprocess.run(['compact.exe','/c','/i','/q',str(p)],check=True,capture_output=True)
    assert sha(p)==original, p
    records.append({'path':str(p.relative_to(root)),'sha256':original,'unchanged':True})
result={'free_bytes_before':before,'free_bytes_after':shutil.disk_usage(root).free,'files':records}
(root/'receipt-compression-audit-additional.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
