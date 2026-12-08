"""Register equal-target-budget cross-family adaptation before score inspection."""
import hashlib,json
from pathlib import Path
OUT=Path('D:/Codex/q4-balanced-boolean-agn02-20261208')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
roots=json.loads((OUT/'roots.json').read_text()); support={}
for family in ('Boolean-4bit','AGN-02'):
    train=[r['root'] for r in roots if r['family']==family and r['split']=='train']
    train.sort(key=lambda x:hashlib.sha256(('q4-transfer-support-826422/'+x).encode()).hexdigest())
    if len(train)!=8:raise ValueError('unexpected training roots')
    support[family]=train[:4]
plan={'schema':'q4-balanced-cross-family-transfer-v1','seed':826422,
      'source_registration_sha256':sha(OUT/'registration.json'),'readout_plan_sha256':sha(OUT/'readout-plan.json'),
      'directions':['Boolean-4bit→AGN-02','AGN-02→Boolean-4bit'],
      'target_support_roots':support,'source_roots_per_direction':8,'target_support_roots_per_direction':4,
      'target_development_roots_per_direction':4,'pretrain_steps':512,'adapt_steps':256,'batch':16,'checkpoint_interval':64,
      'learning_rate':0.001,'gradient_clip':1.0,'architecture':'2566→16 GELU→2, all parameters adapted; reset output head identically before target adaptation',
      'arms':['target_only','source_true','source_sham'],
      'preprocessing':'per-site mean and scalar RMS fitted on source training roots plus target support only; shared identically by all arms',
      'sham':'source-family root flips from readout plan; same initialization, source schedule and source compute as source_true',
      'contrast':'equal target support and target adaptation budget; source-pretrained arms have extra source pretraining compute, explicitly reported',
      'metric':'target-family per-root conditional A/B accuracy; all positions and six sites repeat within root',
      'scope':'Small developmental transfer diagnostic, not zero-shot, confirmation, causal evidence, or BF16 transfer.'}
path=OUT/'transfer-plan.json'
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps({'support_roots_per_family':4,'source_roots_per_family':8,'plan_sha256':sha(path)}))
