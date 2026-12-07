"""Register a selection-exposed 4-loop repeat of the exact Q4 engineering cases."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUTPUTS=ROOT.parent/'outputs'
SOURCE=OUTPUTS/'q4-reasoning-engineering'
OUT=OUTPUTS/'q4-four-loop-engineering'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    old=json.loads((SOURCE/'registration.json').read_text())
    if sha(SOURCE/'cases.json')!=old['cases_sha256']: raise ValueError('source case roster changed')
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'cases.json').write_bytes((SOURCE/'cases.json').read_bytes())
    spec={'schema':'dory-q4-four-loop-engineering-v1','checkpoint_sha256':old['checkpoint_sha256'],
          'template_sha256':old['template_sha256'],'cases_sha256':sha(OUT/'cases.json'),'cases':old['cases'],
          'source_registration_sha256':sha(SOURCE/'registration.json'),'runner_sha256':sha(ROOT/'q4_four_loop_engineering.py'),
          'loops':4,'gpu_layers_requested':113,'context':3072,'completion_cap':2048,
          'decode':'greedy full-vocabulary, same prompt, Q4 checkpoint and cap as the 2-loop reasoning retry',
          'scope':'Same exposed engineering roots and prompts; adaptive engineering comparison only, not independent confirmation.',
          'admission':'All six native end-of-generation responses pass the exact original oracle and final-line format; capped responses remain unresolved.'}
    (OUT/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'cases':spec['cases'],'loops':4,'source_cases_sha256':spec['cases_sha256']}))

if __name__=='__main__': main()
