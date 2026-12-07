"""Register a selection-exposed radius diagnostic using the identical fit panel."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUTPUTS=ROOT.parent/'outputs'
SOURCE=OUTPUTS/'q4-expanded-lens-pilot'
OUT=OUTPUTS/'q4-radius-lens-pilot'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    previous=json.loads((SOURCE/'registration.json').read_text())
    audit=json.loads((SOURCE/'displacement-audit.json').read_text())
    if sha(SOURCE/'fit-captures.jsonl')!=previous['cases_sha256']:
        raise ValueError('expanded fit panel changed')
    OUT.mkdir(parents=True,exist_ok=False)
    src=SOURCE/'fit-captures.jsonl'; dst=OUT/'fit-captures.jsonl'
    with src.open('rb') as r,dst.open('xb') as w:
        for b in iter(lambda:r.read(8<<20),b''): w.write(b)
    spec={**previous,'schema':'dory-q4-radius-selection-exposed-engineering-v1',
          'cases_sha256':sha(dst),'runner_sha256':sha(ROOT/'train_radius_lens.py'),
          'radius':0.4,'parent_radius':0.2,'parent_registration_sha256':sha(SOURCE/'registration.json'),
          'selection_rationale':'After observing fit performance, the 0.2 bound showed approximately 58% coordinate saturation; test a 0.4 bound on the same fit roots.',
          'selection_exposure':'This radius was selected after looking at these training results. The comparison is in-sample, hypothesis-generating only.',
          'gradient_scope':'The Q8 straight-through gradient was finitely checked near one native state up to radius 0.1; larger-radius behavior is not thereby qualified.',
          'parent_median_displacement':{arm:value['median_displacement_over_state_norm'] for arm,value in audit.items()}}
    (OUT/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'roots':spec['roots'],'rows':spec['captured_rows'],'radius':spec['radius']}))

if __name__=='__main__': main()
