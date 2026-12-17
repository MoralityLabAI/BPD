"""Extract only already-captured AGN-02 state-pair signatures, not sealed cases."""
from collections import defaultdict
import hashlib,json,re
from pathlib import Path
source=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce/story-sae/calibration_cases.jsonl')
out=Path('/mnt/d/Codex/q4-balanced-boolean-agn02-20261208/prior-agn-signatures.json')
raw=source.read_bytes(); groups=defaultdict(dict)
for line in raw.splitlines():
    row=json.loads(line)
    if row.get('group') not in ('fit','development'): continue
    match=re.search(r'Public state: (\{[^}]+\})',row['rendered'])
    if not match: raise ValueError('unrecognized prior AGN prompt')
    state=json.loads(match.group(1)); groups[row['root']][row['side']]=state
keys=('available','required','safety_approved','source_fresh')
signatures=[]
for root, sides in sorted(groups.items()):
    if set(sides)!={'a','b'}:raise ValueError('prior root lacks its pair')
    states=sorted([tuple(sides[s][k] for k in keys) for s in ('a','b')])
    signatures.append({'root':root,'signature':states})
result={'source_sha256':hashlib.sha256(raw).hexdigest(),'source_scope':'Previously captured fit and development AGN pairs only; no sealed cohort.',
        'keys':keys,'pairs':signatures}
if out.exists():raise FileExistsError(out)
out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'pairs':len(signatures),'unique_state_pairs':len({json.dumps(x['signature']) for x in signatures})}))
