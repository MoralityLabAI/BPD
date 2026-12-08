"""Register a bounded exact-forward vocabulary-lens arm before pilot readout."""
import hashlib,json
from pathlib import Path
OUT=Path('D:/Codex/q4-balanced-boolean-agn02-20261208')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
cases=[json.loads(s) for s in (OUT/'cases.jsonl').read_text().splitlines()]
train=[c for c in cases if c['split']=='train']
selected=[]
for family,site in (('Boolean-4bit','l_out-25'),('AGN-02','l_out-25'),('Boolean-4bit','l_out-85')):
    case=next(c for c in train if c['family']==family)
    selected.append({'id':case['id'],'site':site})
plan={'schema':'q4-balanced-derivative-free-v1','readout_plan_sha256':sha(OUT/'readout-plan.json'),
      'registration_sha256':sha(OUT/'registration.json'),'seed':826422,'steps':512,'checkpoint_interval':32,
      'epsilon':0.015,'learning_rate':0.003,'displacement_bound':0.2,'directions':'two fixed normalized output-head directions for A/B',
      'features':'two native-reconstructed A/B scores, six-site onehot, two-family onehot, bias',
      'arms':['forward','sham'],'training':'full-vocabulary cross-entropy; symmetric finite-difference SPSA; no differentiation through Q4 head or model',
      'selection':selected,'full_vocab_parity':'all three selected train-site states must match native Q8_K full logits with max abs <= 1e-4 and RMS <= 1e-5',
      'feasibility':'on each of the same three training states, eight fixed symmetric directions; repeated base loss difference <= 1e-7 and at least two states with improvement >= 1e-4',
      'sham':'reuse the preregistered within-family root label flips',
      'scope':'Small development-only observational Q4 vocabulary residual. Failed STE gate remains failed; no native model updates, causal or BF16 claims.'}
path=OUT/'df-plan.json'
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps({'selection':selected,'plan_sha256':sha(path)}))
