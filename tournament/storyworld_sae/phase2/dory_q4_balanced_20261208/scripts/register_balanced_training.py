"""Register bounded observational classifier arms before seeing pilot captures."""
import hashlib,json,random
from pathlib import Path
OUT=Path('D:/Codex/q4-balanced-boolean-agn02-20261208')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
reg=json.loads((OUT/'registration.json').read_text()); audit=json.loads((OUT/'case-audit.json').read_text())
if audit['status']!='passed':raise ValueError('case audit failed')
roots=json.loads((OUT/'roots.json').read_text()); flips={}
for fam in ('Boolean-4bit','AGN-02'):
    train=sorted(r['root'] for r in roots if r['family']==fam and r['split']=='train')
    if len(train)!=8:raise ValueError('unexpected training root count')
    train.sort(key=lambda x:hashlib.sha256(('q4-balanced-sham-826422/'+x).encode()).hexdigest())
    flips[fam]=train[:4]
plan={'schema':'q4-balanced-readout-training-v1','source_registration_sha256':sha(OUT/'registration.json'),
      'case_audit_sha256':sha(OUT/'case-audit.json'),'seed':826422,'steps':512,'checkpoint_interval':64,
      'batch_per_family':16,'learning_rate':0.001,'optimizer':'Adam','gradient_clip':1.0,
      'activation_preprocessing':'per-site training-only mean and scalar RMS; six-site one-hot input',
      'families':['Boolean-4bit','AGN-02'],'sites':['l_out-25','l_out-45','l_out-55','l_out-65','l_out-85','l_out-95'],
      'arms':['shared_true','shared_sham','separate_true','separate_sham','prompt_only','prompt_only_sham','raw','majority'],
      'parameterization':'shared trunk 2566→16 with family-specific 2-way heads; separate 2566→8 trunk and 2-way head for each family; both total about 41k trainable parameters',
      'sham_flip_roots':flips,'sham':'flip A/B target on all four prompts of half the training roots within each family',
      'prompt_only':'512 deterministic hash bins over lowercase word and adjacent-word tokens; two family-specific linear heads; train on same examples/schedule',
      'metrics':'A/B conditional accuracy and log loss, per root and family; root is the aggregation unit; six sites and four prompts repeat within a root',
      'scope':'Development pilot, not sealed final or causal; no gradient through the Q4 head; derivative-free vocabulary lens is a separate optional arm.'}
path=OUT/'readout-plan.json'
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps({'arms':plan['arms'],'sham_changed_roots':{k:len(v) for k,v in flips.items()},'plan_sha256':sha(path)}))
