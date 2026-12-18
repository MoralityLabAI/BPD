"""Check that true/wrong live Dory prompts produce distinct native states."""
from pathlib import Path
import hashlib,json,math,statistics
p=Path('D:/Codex/fdn07-live-dory-20261208');raw=p/'live-dory.jsonl'
rows=[json.loads(x) for x in raw.read_text().splitlines()];lookup={x['id']:x for x in rows}
differences=[]
for key,row in lookup.items():
    if key.startswith('dory-'):
        other=lookup['wrong-'+key[5:]]
        a=row['states']['l_out-95'];b=other['states']['l_out-95']
        differences.append(math.sqrt(sum((x-y)**2 for x,y in zip(a,b))))
assert len(differences)==40 and all(x>1e-6 for x in differences)
result={'status':'passed','pairs':40,'nonidentical':sum(x>1e-6 for x in differences),
        'l2_difference_min':min(differences),'l2_difference_median':statistics.median(differences),
        'l2_difference_max':max(differences),'native_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),
        'scope':'Recorded native states differ for paired true and wrong textual histories; no claim of semantic correctness.'}
dest=p/'sensitivity-audit.json';assert not dest.exists();dest.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
