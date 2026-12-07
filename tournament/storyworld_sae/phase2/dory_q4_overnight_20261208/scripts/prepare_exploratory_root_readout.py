"""Make a small adaptive development panel of new Boolean library identities.

This panel was proposed after observing training-root results; it is not a
sealed final evaluation. It is never used for fitting the frozen lenses.
"""
import hashlib, json, random, secrets, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-boolean-exploratory-roots'
sys.path.insert(0,str(ROOT/'BPD-lens/tournament/storyworld_sae'))
from phase2.lens_native_semantics import bit_orders, canonical_library, digest, inverse

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    existing=json.loads((ROOT.parent/'outputs/q4-boolean-semantic-gym/roots.json').read_text())
    reserved={r['root_id'] for r in existing}
    prior=ROOT.parent/'outputs/q4-lens-engineering'
    for name in ('discovery','lens_train','calibration','loop_update','final_dev','retention_long_heldout','hosted_engineering'):
        reserved.update(r['root_id'] for r in json.loads((prior/(name+'.json')).read_text()))
    operations=[]
    for target in range(3):
        operations.append((f'bit {target} XOR= 1',tuple(x^(1<<target) for x in range(8))))
        for source in range(3):
            if target!=source:
                operations.append((f'bit {target} XOR= bit {source}',tuple(x^(((x>>source)&1)<<target) for x in range(8))))
    assert all(inverse(table)==table for _,table in operations)
    seed=secrets.randbits(128); rng=random.Random(seed); roots=[]
    for _ in range(10000):
        chosen=rng.sample(operations,3); lib=[x[1] for x in chosen]
        key=digest(['boolean_affine',canonical_library(lib,bit_orders())])
        if key in reserved: continue
        reserved.add(key)
        roots.append({'root_id':key,'family':'boolean_affine_single_edit_engineering',
                      'definitions':[x[0] for x in chosen],'library':lib,'word':[rng.randrange(3) for _ in range(3)]})
        if len(roots)==8: break
    if len(roots)!=8: raise ValueError('insufficient unused canonical library identities')
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'roots.json').write_text(json.dumps(roots,indent=2)+'\n')
    (OUT/'registration.json').write_text(json.dumps({'seed':seed,'roots':len(roots),'roots_sha256':sha(OUT/'roots.json'),
        'training_roots_sha256':sha(ROOT.parent/'outputs/q4-boolean-semantic-gym/roots.json'),
        'scope':'Adaptive exploratory development panel; distinct canonical library identities, same simplified grammar. Not a sealed final evaluation. Frozen lenses only.'},indent=2)+'\n')
    print(json.dumps({'new_roots':len(roots),'training_identity_overlap':len(set(r['root_id'] for r in roots)&set(r['root_id'] for r in existing))}))

if __name__=='__main__': main()
