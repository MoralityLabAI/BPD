"""Freeze a larger fit-only Q4 panel after the breadth captures pass."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUTPUTS=ROOT.parent/'outputs'
OLD=OUTPUTS/'q4-archived-lens-pilot'
NEW=OUTPUTS/'q4-datagoblin-breadth'
OUT=OUTPUTS/'q4-expanded-lens-pilot'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    old=json.loads((OLD/'registration.json').read_text())
    fresh=json.loads((NEW/'capture-result.json').read_text())
    tokens=json.loads((NEW/'tokenizer-result.json').read_text())['token_ids']
    if fresh['status']!='complete' or sha(OLD/'fit-captures.jsonl')!=old['cases_sha256'] or sha(NEW/'fit-captures.jsonl')!=fresh['fit_captures_sha256']:
        raise ValueError('source capture integrity failure')
    data=[]
    for path in (OLD/'fit-captures.jsonl',NEW/'fit-captures.jsonl'):
        with path.open(encoding='utf8') as f:
            data.extend(json.loads(line) for line in f if line.strip())
    roots={(row['family'],row['root']) for row in data}
    families=Counter(family for family,root in roots)
    if len(roots)!=32 or len(data)!=288: raise ValueError('unexpected root or capture count')
    roster=list(tokens)
    for token in old['global_semantic_token_roster']:
        if token not in roster: roster.append(token)
    if not all(row['target_token'] in roster for row in data): raise ValueError('global target roster incomplete')
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/'fit-captures.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for row in data: f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    spec={'schema':'dory-q4-expanded-lens-engineering-v1','model_sha256':old['model_sha256'],
          'roots':len(roots),'roots_by_family':dict(families),'captured_rows':len(data),
          'cases_sha256':sha(OUT/'fit-captures.jsonl'),'source_capture_sha256':{'archived':old['cases_sha256'],'breadth':fresh['fit_captures_sha256']},
          'sites':old['sites'],'global_semantic_token_roster':roster,
          'arms':['full_vocab_forward_ce','full_vocab_ce_plus_presentation_swap_kl'],
          'loss_policy':'Full-vocabulary cross entropy on every example. Conditional swap KL only on archived root pairs with a verified label swap; added single cases contribute CE to both arms.',
          'sampling':'One root/site unit per step, uniformly; pairs contribute their two matched examples and singles contribute one.',
          'parameterization':'shared 2560-to-32-to-2560 residual translator with six-site address; frozen Q6_K head; Q8_1 forward and straight-through surrogate',
          'optimizer':'Adam, learning rate 0.001, gradient clip 1.0; same initialization and schedule; 1024 steps per arm; KL weight 0.1',
          'checkpoint_steps':[0,1,2,4,8,16,32,64,128,256,512,1024],
          'seed':731046,'runner_sha256':sha(ROOT/'train_expanded_lens.py'),
          'head_gate_sha256':sha(OUTPUTS/'q4-head-gradient/result.json'),
          'eval_policy':'All data are previously exposed train roots; only in-sample descriptive outcomes. No final LENS evaluation or BF16 transfer claim.'}
    (OUT/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'roots':len(roots),'rows':len(data),'families':dict(families),'roster_size':len(roster)}))

if __name__=='__main__': main()
