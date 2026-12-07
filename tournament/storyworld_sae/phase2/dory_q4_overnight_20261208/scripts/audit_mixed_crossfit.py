"""Verify root custody, receipt identity, and checkpoint hashes for mixed-backend folds."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent.parent/'outputs'
out=root/'q4-more-gym-crossfit-cpu'; src=root/'q4-more-lens-pilot'; gpu=root/'q4-more-gym-crossfit'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
reg=json.loads((out/'registration.json').read_text()); plan=json.loads((out/'folds.json').read_text())['folds']
if sha(out/'folds.json')!=reg['folds_sha256'] or sha(src/'fit-captures.jsonl')!=reg['fit_data_sha256']: raise ValueError('source changed')
for name,h in reg['preserved_gpu_files'].items():
    if sha(out/name)!=h or sha(gpu/name)!=h: raise ValueError('preserved GPU artifact changed: '+name)
rows=[json.loads(s) for s in (src/'fit-captures.jsonl').read_text().splitlines()]
identity=lambda r:(r['family'],r['root'],r['site'],r['target_token'])
roots={(r['family'],r['root']) for r in rows}; seen=set(); audit=[]
for i,fold in enumerate(plan):
    test={tuple(x) for x in fold}; path=out/f'fold-{i}-result.json'
    if not path.exists(): continue
    if seen&test: raise ValueError('test root repeated')
    seen|=test; result=json.loads(path.read_text())
    if result['fold']!=i or {tuple(x) for x in result['heldout_roots']}!=test or result['train_roots']!=len(roots-test): raise ValueError('fold custody changed')
    expected={identity(r) for r in rows if (r['family'],r['root']) in test}
    if len(expected)!=sum((r['family'],r['root']) in test for r in rows): raise ValueError('duplicate row identity')
    for arm,scored in result['rows'].items():
        if {identity(r) for r in scored}!=expected or len(scored)!=len(expected): raise ValueError('heldout score roster mismatch')
        if arm!='raw':
            receipt=json.loads((out/f'fold-{i}-{arm}-scores.json').read_text())
            if receipt['rows']!=scored or sha(out/f'fold-{i}-{arm}-checkpoint.pt')!=receipt['checkpoint_sha256']: raise ValueError('checkpoint/score mismatch')
    audit.append({'fold':i,'backend':'GPU' if i<3 else 'CPU','test_roots':len(test),'test_rows':len(expected),'verified':True})
complete=len(audit)==len(plan)
if complete and seen!=roots: raise ValueError('root coverage mismatch')
result={'complete':complete,'verified_folds':audit,'verified_roots':len(seen),'total_roots':len(roots),
 'scope':'Checks custody and artifact integrity; does not establish causal semantics or scientific generalization.'}
(out/'custody-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'complete':complete,'verified_folds':len(audit),'verified_roots':len(seen)}))
