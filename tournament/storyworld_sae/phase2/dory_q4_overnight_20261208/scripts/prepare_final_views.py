"""Register unspoken-state reads on final-answer prompts from the same engineering roots."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'outputs'/'q4-boolean-semantic-gym'
OUT=ROOT.parent/'outputs'/'q4-boolean-final-views'
WORK=Path('/mnt/c/Users/patri/Documents/Codex/2026-11-28/get-dor/work')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    spec=json.loads((SOURCE/'registration.json').read_text())
    if sha(SOURCE/'roots.json')!=spec['roots_sha256']: raise ValueError('semantic roots changed')
    roots=json.loads((SOURCE/'roots.json').read_text())
    sys.path.insert(0,str(WORK)); import dory_bench_native as native
    info=json.loads((WORK/'storyworld_live/model_info.json').read_text()); template=native.template(info)
    codebook=' '.join(f'{chr(65+i)}={i:03b}' for i in range(8))
    cases=[]; requests=[]
    for root in roots:
        maps=[root['library'][i] for i in root['word']]
        defs='\n'.join(f'{i+1}. {text}' for i,text in enumerate(root['definitions']))
        word=', '.join(str(i+1) for i in root['word'])
        for start in range(8):
            states=[]; current=start
            for mapping in maps:
                current=mapping[current]; states.append(current)
            prompt=(f'Bit 0 is rightmost. Each numbered program contains one XOR edit.\n{defs}\n'
                    f'Start at {start:03b}. Apply programs {word} in order. '
                    f'Give the final state after all operations. Encode the three-bit state with this fixed codebook: {codebook}. '
                    'Reply with ANSWER: followed by the one-letter code.')
            ident=f'{root["root_id"]}:{start}:final'
            cases.append({'id':ident,'root':root['root_id'],'start':start,'semantic_states':states})
            requests.append({'id':ident,'rendered':native.render(template,prompt)+'\nANSWER:', 'options':list('ABCDEFGH')})
    OUT.mkdir(parents=True,exist_ok=False)
    for filename,rows in (('cases.jsonl',cases),('native-input.jsonl',requests)):
        with (OUT/filename).open('x',encoding='utf8',newline='\n') as f:
            for row in rows: f.write(json.dumps(row,separators=(',',':'))+'\n')
    registration={'schema':'dory-q4-boolean-unspoken-engineering-v1','roots':len(roots),'prompts':len(cases),
                  'cases_sha256':sha(OUT/'cases.jsonl'),'requests_sha256':sha(OUT/'native-input.jsonl'),
                  'source_roots_sha256':spec['roots_sha256'],'scope':'Alternate final-answer prompts on the same training roots; no independent generalization or model behavior claim.',
                  'readout_plan':'For each frozen forward and reversible lens, report full-vocabulary target mass and top-1, plus conditional eight-state accuracy, for each of the three semantic states at all six sites. No site selection.',
                  'relationship':'Intermediate tick-1 and tick-2 labels are not present in the final-answer prompt; their correspondence to physical layers is not assumed.'}
    (OUT/'registration.json').write_text(json.dumps(registration,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'roots':len(roots),'prompts':len(cases),'cases_sha256':registration['cases_sha256']}),flush=True)

if __name__=='__main__': main()
