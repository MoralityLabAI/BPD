"""Register simplified, train-only Boolean-affine prefix pairs for Dory Q4."""
import hashlib
import json
from pathlib import Path
import random
import secrets
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs'/'q4-boolean-semantic-gym'
WORK=Path('/mnt/c/Users/patri/Documents/Codex/2026-11-28/get-dor/work')
sys.path.insert(0,str(ROOT/'BPD-lens/tournament/storyworld_sae'))
from phase2.lens_native_semantics import bit_orders, canonical_library, digest, inverse

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8<<20),b''): h.update(part)
    return h.hexdigest()

def main():
    # Reserve only root identities; do not pass any earlier evaluation prompt to the model.
    reserved=set()
    prior=ROOT.parent/'outputs/q4-lens-engineering'
    for name in ('discovery','lens_train','calibration','loop_update','final_dev','retention_long_heldout','hosted_engineering'):
        for row in json.loads((prior/(name+'.json')).read_text(encoding='utf8')): reserved.add(row['root_id'])
    operations=[]
    for target in range(3):
        mapping=tuple(x^(1<<target) for x in range(8))
        operations.append((f'bit {target} XOR= 1',mapping))
        for source in range(3):
            if target!=source:
                mapping=tuple(x^(((x>>source)&1)<<target) for x in range(8))
                operations.append((f'bit {target} XOR= bit {source}',mapping))
    if len(operations)!=9 or any(inverse(table)!=table for _,table in operations):
        raise ValueError('invalid elementary XOR operator roster')
    seed=secrets.randbits(128); rng=random.Random(seed)
    roots=[]
    for _ in range(10000):
        chosen=rng.sample(operations,3)
        library=[op[1] for op in chosen]
        key=digest(['boolean_affine',canonical_library(library,bit_orders())])
        if key in reserved: continue
        reserved.add(key)
        word=[rng.randrange(3) for _ in range(3)]
        roots.append({'root_id':key,'family':'boolean_affine_single_edit_engineering',
                      'definitions':[op[0] for op in chosen],'library':library,'word':word})
        if len(roots)==16: break
    if len(roots)!=16: raise ValueError('not enough distinct canonical Boolean libraries')
    sys.path.insert(0,str(WORK)); import dory_bench_native as native
    info=json.loads((WORK/'storyworld_live/model_info.json').read_text())
    template=native.template(info)
    codebook=' '.join(f'{chr(65+i)}={i:03b}' for i in range(8))
    cases=[]; requests=[]
    for root in roots:
        maps=[root['library'][i] for i in root['word']]
        transition=maps[1]
        if sorted(transition)!=list(range(8)) or any(inverse(transition)[transition[x]]!=x for x in range(8)):
            raise ValueError('semantic transition failed invertibility')
        defs='\n'.join(f'{i+1}. {text}' for i,text in enumerate(root['definitions']))
        word=', '.join(str(i+1) for i in root['word'])
        for start in range(8):
            state1=maps[0][start]; state2=maps[1][state1]
            if transition[state1]!=state2: raise ValueError('transition target mismatch')
            for tick,target in ((1,state1),(2,state2)):
                prompt=(f'Bit 0 is rightmost. Each numbered program contains one XOR edit.\n{defs}\n'
                        f'Start at {start:03b}. Apply programs {word} in order. '
                        f'Give the state after exactly {tick} operations. Encode the three-bit state with this fixed codebook: {codebook}. '
                        'Reply with ANSWER: followed by the one-letter code.')
                ident=f'{root["root_id"]}:{start}:{tick}'
                cases.append({'id':ident,'root':root['root_id'],'start':start,'tick':tick,
                              'semantic_state':target,'target_code':chr(65+target),'transition':transition})
                requests.append({'id':ident,'rendered':native.render(template,prompt)+'\nANSWER:',
                                 'options':list('ABCDEFGH')})
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'roots.json').write_text(json.dumps(roots,indent=2)+'\n',encoding='utf8')
    for filename,rows in (('cases.jsonl',cases),('native-input.jsonl',requests)):
        with (OUT/filename).open('x',encoding='utf8',newline='\n') as f:
            for row in rows: f.write(json.dumps(row,separators=(',',':'))+'\n')
    spec={'schema':'dory-q4-boolean-semantic-engineering-v1','seed':seed,'roots':len(roots),'starts_per_root':8,
          'semantic_ticks':[1,2],'prompts':len(cases),'roots_sha256':sha(OUT/'roots.json'),
          'cases_sha256':sha(OUT/'cases.jsonl'),'requests_sha256':sha(OUT/'native-input.jsonl'),
          'codebook':codebook,'semantics':'Three elementary Boolean XOR programs; exact verifier transition is program at word position two.',
          'custody':'Fresh canonical libraries, excluding registered earlier root identities; training-only engineering panel.',
          'scope':'Simplified engineering grammar after failed competence gates; no final evaluation, native backprop, or BF16 claim.'}
    (OUT/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'roots':len(roots),'prompts':len(cases),'cases_sha256':spec['cases_sha256']}),flush=True)

if __name__=='__main__': main()
