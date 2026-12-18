"""Measure Dory's recorded response to true versus wrong TRM state writes."""
from pathlib import Path
import hashlib,json,statistics
import numpy as np

out=Path('D:/Codex/fdn07-trained-dory-bridge-20261208');responses={}
with (out/'dory-responses.jsonl').open(encoding='utf8') as f:
    for line in f:
        x=json.loads(line)
        if x['id'].startswith(('train-','test-')) and x['id'].endswith(('-true','-wrong')):
            responses[x['id']]={'state':np.asarray(x['states']['l_out-95'],dtype=np.float32),'head':x['full_head_fingerprint']}
summary={}
for phase in ('train','test'):
    diffs=[];heads=0
    for key,value in responses.items():
        if key.startswith(phase+'-') and key.endswith('-true'):
            other=responses[key[:-4]+'wrong'];diffs.append(float(np.linalg.norm(value['state']-other['state'])))
            heads+=int(value['head']!=other['head'])
    assert len(diffs)==40
    summary[phase]={'pairs':40,'different_states':sum(x>1e-8 for x in diffs),'different_head_fingerprints':heads,
                    'state_l2_median':statistics.median(diffs),'state_l2_min':min(diffs),'state_l2_max':max(diffs)}
r=json.loads((out/'results.json').read_text());rows=r['records']
summary['heldout_trm']={'true_vs_wrong_prediction_changes':sum(x['arms']['true']['prediction']!=x['arms']['wrong']['prediction'] for x in rows),
    'true_vs_wrong_logit_max_difference':max(max(abs(a-b) for a,b in zip(x['arms']['true']['logits'],x['arms']['wrong']['logits'])) for x in rows)}
result={'status':'passed','summary':summary,'response_sha256':hashlib.sha256((out/'dory-responses.jsonl').read_bytes()).hexdigest(),
        'scope':'Differences in recorded native states and logits; not a semantics, causal specificity, or generalization test.'}
dest=out/'sensitivity-audit.json';assert not dest.exists();dest.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
