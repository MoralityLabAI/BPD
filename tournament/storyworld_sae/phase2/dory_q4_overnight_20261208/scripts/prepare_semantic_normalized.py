"""Register a selection-exposed train-only normalization comparison."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUTPUTS=ROOT.parent/'outputs'
SOURCE=OUTPUTS/'q4-boolean-lens-pilot'
OUT=OUTPUTS/'q4-boolean-normalized-lens-pilot'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    previous=json.loads((SOURCE/'registration.json').read_text())
    if sha(SOURCE/'fit-captures.jsonl')!=previous['cases_sha256']: raise ValueError('Boolean fit panel changed')
    OUT.mkdir(parents=True,exist_ok=False)
    src=SOURCE/'fit-captures.jsonl'; dst=OUT/'fit-captures.jsonl'
    with src.open('rb') as r,dst.open('xb') as w:
        for b in iter(lambda:r.read(8<<20),b''): w.write(b)
    spec={**previous,'schema':'dory-q4-boolean-normalization-selection-exposed-v1',
          'cases_sha256':sha(dst),'runner_sha256':sha(ROOT/'train_semantic_normalized.py'),
          'parent_registration_sha256':sha(SOURCE/'registration.json'),
          'normalization':'Unsupervised per-site training-state mean and scalar RMS; frozen buffers. Both arms use the same normalization and optimizer schedule.',
          'selection_exposure':'Selected after inspecting poor in-sample state accuracy of the first forward fit; same roots are reused. No independent generalization claim.',
          'eval_policy':'Simplified engineering grammar; training and metrics are in-sample, and final LENS evaluation remains unopened.'}
    (OUT/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'roots':spec['roots'],'rows':spec['captured_rows'],'normalization':'per-site train mean/RMS'}))

if __name__=='__main__': main()
