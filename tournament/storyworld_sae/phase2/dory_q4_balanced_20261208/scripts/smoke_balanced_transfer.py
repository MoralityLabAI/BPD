"""Exercise the transfer pipeline on the separate synthetic fixture."""
import hashlib,json,os
from pathlib import Path
import train_balanced_transfer as runner
out=Path('/mnt/d/Codex/q4-balanced-boolean-agn02-20261208/smoke-fixture')
if not (out/'readout-result.json').exists():raise ValueError('run synthetic readout smoke first')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
support={'Boolean-4bit':[f'synthetic-0-{i:02d}' for i in range(4)],
         'AGN-02':[f'synthetic-1-{i:02d}' for i in range(4)]}
plan={'source_registration_sha256':sha(out/'registration.json'),'readout_plan_sha256':sha(out/'readout-plan.json'),
      'seed':826422,'target_support_roots':support,'pretrain_steps':4,'adapt_steps':4,'batch':16,
      'checkpoint_interval':2,'learning_rate':0.001,'gradient_clip':1.0,'arms':['target_only','source_true','source_sham']}
(out/'transfer-plan.json').write_text(json.dumps(plan))
runner.OUT=out;os.environ['Q4_CAPTURE_HEARTBEAT']=str(out/'transfer-heartbeat.json');runner.main()
report=json.loads((out/'transfer-result.json').read_text())
assert report['status']=='complete' and len(report['directions'])==2
for direction in report['directions'].values():
    assert direction['target_support_roots']==4 and direction['development_roots']==4
    assert set(direction['arms'])==set(plan['arms'])
    assert direction['arms']['target_only']['source_checkpoint_sha256'] is None
    assert all(len(v['by_root'])==4 for v in direction['arms'].values())
assert len((out/'transfer-scores.jsonl').read_text().splitlines())==2*3*96
print(json.dumps({'transfer_integration':'passed','synthetic_only':True,'directions':2}))
