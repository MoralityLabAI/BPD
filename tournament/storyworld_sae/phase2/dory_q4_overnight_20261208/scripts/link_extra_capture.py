"""Bind completed CPU-native captures to the predeclared exploratory folds."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent.parent/'outputs'
src=root/'q4-datagoblin-extra'; out=root/'q4-extra-gym-crossfit'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
reg=json.loads((out/'registration.json').read_text()); capture=json.loads((src/'capture-result.json').read_text())
if capture['status']!='complete' or capture['roots']!=15 or capture['rows']!=90: raise ValueError('capture incomplete')
if sha(src/'cases.jsonl')!=reg['cases_sha256'] or sha(src/'fit-captures.jsonl')!=capture['fit_captures_sha256']:
    raise ValueError('capture identity mismatch')
if capture['token_ids']!=reg['token_ids'] or capture['sites']!=reg['sites']: raise ValueError('token or site roster changed')
path=out/'capture-link.json'
if path.exists(): raise FileExistsError('capture is already linked')
result={'capture_result_sha256':sha(src/'capture-result.json'),'fit_captures_sha256':sha(src/'fit-captures.jsonl'),
        'native_receipts_sha256':capture['native_sha256'],'roots':capture['roots'],'rows':capture['rows']}
path.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result))
