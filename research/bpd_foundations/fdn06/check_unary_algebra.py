"""Exhaustively check the unary two-state transformation contract."""
import itertools, json
from pathlib import Path

ops=((0,1),(1,0),(0,0),(1,1))
compose=lambda a,b:tuple(a[b[x]] for x in range(2))
assert len(set(ops))==4
closed={(a,b):compose(a,b) for a,b in itertools.product(ops,repeat=2)}
assert len(closed)==16 and all(v in ops for v in closed.values())
words=[(i,) for i in range(4)]+list(itertools.product(range(4),repeat=2))
signature=[]
for word in words:
    f=(0,1)
    for i in word: f=compose(ops[i],f)
    signature.append({'word':list(word),'map':list(f),'reversible':f in ops[:2]})
assert sum(x['reversible'] for x in signature)==6
assert all(x['reversible']==all(i<2 for i in x['word']) for x in signature)
out={'status':'passed','transformations':4,'compositions':16,'tested_words':20,
     'reversible_words':6,'reset_words':14,'words':signature,
     'scope':'Exact finite two-state algebra only; not a model behavior or transport claim.'}
dest=Path(__file__).parent/'fdn06-algebra-check.json'
dest.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
print(json.dumps({k:v for k,v in out.items() if k!='words'}))
