"""Combine only verified training captures for the next matched Q4 lens fit."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUTPUTS=ROOT.parent/'outputs'
OLD=OUTPUTS/'q4-expanded-lens-pilot'
NEW=OUTPUTS/'q4-datagoblin-more'
OUT=OUTPUTS/'q4-more-lens-pilot'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    old=json.loads((OLD/'registration.json').read_text())
    fresh=json.loads((NEW/'capture-result.json').read_text())
    if fresh['status']!='complete' or sha(OLD/'fit-captures.jsonl')!=old['cases_sha256'] or sha(NEW/'fit-captures.jsonl')!=fresh['fit_captures_sha256']:
        raise ValueError('source capture integrity failure')
    if fresh['token_ids']!=old['global_semantic_token_roster'][:16]: raise ValueError('global semantic token roster changed')
    data=[]
    for file in (OLD/'fit-captures.jsonl',NEW/'fit-captures.jsonl'):
        with file.open(encoding='utf8') as f: data.extend(json.loads(line) for line in f if line.strip())
    roots={(r['family'],r['root']) for r in data}; families=Counter(f for f,r in roots)
    if len(roots)!=45 or len(data)!=378: raise ValueError('unexpected source roster')
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/'fit-captures.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for row in data: f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    spec={**old,'schema':'dory-q4-more-gym-lens-engineering-v1','roots':len(roots),'roots_by_family':dict(families),
          'captured_rows':len(data),'cases_sha256':sha(OUT/'fit-captures.jsonl'),
          'source_capture_sha256':{'previous':old['cases_sha256'],'more':fresh['fit_captures_sha256']},
          'runner_sha256':sha(ROOT/'train_more_lens.py'),'head_gate_sha256':sha(OUTPUTS/'q4-head-gradient/result.json'),
          'optimizer':'Adam, learning rate 0.001, gradient clip 1.0; same initialization and root/site schedule; 2048 steps per arm; KL weight 0.1',
          'checkpoint_steps':[0,1,2,4,8,16,32,64,128,256,512,1024,2048],
          'source_caveat':'Tinker and Hypergame targets are source-verified selected actions and may have ties. They are not unique ground truth.',
          'eval_policy':'All roots are previously exposed train roots; in-sample description only. Final LENS evaluation and BF16 transfer remain unopened.'}
    (OUT/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'roots':len(roots),'rows':len(data),'families':dict(families)}))

if __name__=='__main__': main()
