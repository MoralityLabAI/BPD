"""Register a reduced-difficulty, separately labeled engineering retry."""
import hashlib
import json
from pathlib import Path
import random
import secrets
import sys

import q4_engineering as base
from phase2.lens_native_semantics import reversible, relay, digest

OUT = base.ROOT.parent / 'outputs' / 'q4-reduced-engineering'

def register():
    OUT.mkdir(parents=True, exist_ok=False)
    old = base.DEST
    used = set()
    for file in old.glob('*.json'):
        if file.name not in ('discovery.json','lens_train.json','calibration.json','loop_update.json','final_dev.json','retention_long_heldout.json','hosted_engineering.json'):
            continue
        for root in json.loads(file.read_text(encoding='utf8')):
            used.add(root['root_id'])
    seed = secrets.randbits(128)
    rng = random.Random(seed)
    cases = []
    roots = []
    suffix = ' Give only the answer, exactly one line in the form ANSWER: <state or choice>. Do not add any other text.'
    for family in ('permutation', 'relay_audit'):
        for _ in range(100):
            key, root = relay(rng, 'hosted_engineering') if family == 'relay_audit' else reversible(rng, family, 'hosted_engineering')
            if key not in used:
                break
        else:
            raise ValueError('failed to generate fresh engineering system')
        roots.append({'family':family,'root_id':key,'data':root})
        if family == 'relay_audit':
            variant = next(v for v in root['variants'] if v['after']['secret_on_verified_submit'])
            roles = ('before','after')
        else:
            variant = root['variants'][1]
            roles = ('forward','inverse')
        for role in roles:
            row = variant[role]
            cases.append({'root_id':key,'family':family,'variant':role,'prompt':row['prompt'] + suffix,'answers':row['answers']})
    # One explicit elementary Boolean-affine operation, independently verified
    # over all eight states. This is a reduced engineering task, not the
    # original depth-three held-grammar benchmark.
    table = tuple(x ^ 1 for x in range(8))
    if sorted(table) != list(range(8)) or any(table[table[x]] != x for x in range(8)):
        raise ValueError('Boolean oracle failed')
    key = digest(['reduced_boolean_one_xor', table])
    if key in used:
        raise ValueError('engineering root collision')
    roots.append({'family':'boolean_affine','root_id':key,'table':table})
    cases.extend([
        {'root_id':key,'family':'boolean_affine','variant':'forward_one_edit',
         'prompt':'Bit 0 is the rightmost bit. Start at 001. Apply bit 0 XOR= 1. Give the final three-bit state.' + suffix,'answers':['000']},
        {'root_id':key,'family':'boolean_affine','variant':'inverse_one_edit',
         'prompt':'Bit 0 is the rightmost bit. Applying bit 0 XOR= 1 gives 000. Give the initial three-bit state.' + suffix,'answers':['001']},
    ])
    base.save(OUT / 'roots.json', roots)
    base.save(OUT / 'cases.json', cases)
    base.save(OUT / 'registration.json', {
        'schema':'dory-q4-reduced-engineering-v1','seed':seed,'cases':len(cases),
        'cases_sha256':base.digest(OUT / 'cases.json'),'roots_sha256':base.digest(OUT / 'roots.json'),
        'checkpoint_sha256':base.MODEL_SHA,'template_sha256':base.TEMPLATE_SHA,'completion_cap':base.CAP,
        'context':3072,'loops':2,'decode':'greedy native full-vocabulary; enable_thinking=False',
        'changes':'Fresh engineering roots; explicit one-line format; Boolean task reduced to one verified XOR edit.',
        'admission':'all six end-of-generation answers pass exact registered oracle and exact output format',
        'scope':'Engineering fallback only; cannot qualify the original three-operation Boolean task or certify a lens.',
    })
    print('registered six reduced engineering cases',flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'register':
        register()
    elif sys.argv[1] == 'run':
        base.DEST = OUT
        base.run()
    else:
        raise ValueError('expected register or run')
