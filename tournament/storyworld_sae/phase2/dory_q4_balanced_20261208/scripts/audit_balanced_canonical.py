"""Independently audit Boolean library separation under declared symmetries."""
from itertools import permutations
import hashlib,json
from pathlib import Path
OUT=Path('D:/Codex/q4-balanced-boolean-agn02-20261208')
def canon(library):
    variants=[]
    for perm in permutations(range(4)):
        for mask in range(16):
            relabel=[mask ^ sum(((x>>old)&1)<<new for new,old in enumerate(perm)) for x in range(16)]
            inverse=[relabel.index(i) for i in range(16)]
            variants.append(tuple(sorted(tuple(relabel[op[inverse[y]]] for y in range(16)) for op in library)))
    return min(variants)
roots=json.loads((OUT/'roots.json').read_text()); group={}
for r in roots:
    if r['family']!='Boolean-4bit':continue
    c=canon(r['library']); ident=hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert ident==r['canonical_library_sha256']
    assert canon(list(reversed(r['library'])))==c
    group[r['root']]=(r['split'],ident)
assert len(group)==12 and len({v[1] for v in group.values()})==12
train={x[1] for x in group.values() if x[0]=='train'};dev={x[1] for x in group.values() if x[0]=='development'}
assert len(train)==8 and len(dev)==4 and not train&dev
result={'status':'passed','train_classes':len(train),'development_classes':len(dev),'shared_classes':len(train&dev),
        'equivalence':'operation reordering and bit permutation/complement conjugations',
        'scope':'Four-bit library identities only; prior three-bit libraries have a different state-space size. Not a causal or independent-domain claim.'}
path=OUT/'canonical-audit.json'
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
