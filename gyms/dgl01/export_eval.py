"""Export sanitized model inputs and separate evaluator metadata."""
import hashlib, json, random
from pathlib import Path
BASE=Path(__file__).resolve().parent
rows=[json.loads(s) for s in (BASE/'receipts/cases.jsonl').read_text().splitlines()]
for split in ('train','dev','confirm'):
    items=[]
    for r in rows:
        if r['split']!=split:continue
        case=hashlib.sha256(f"dgl01/{r['root']}/{r['arm']}".encode()).hexdigest()[:24]
        items.append(({'id':case,'field':7,'A':r['A'],'B':r['B'],'U':r['U']},
            {'id':case,'root':r['root'],'family':r['family'],'arm':r['arm'],'survived':r['survived'],'erased':r['erased'],'all_survive':r['all_survive']}))
    random.Random(771+len(split)).shuffle(items)
    for name,index in [('inputs',0),('gold',1)]:
        dest=BASE/'eval'/name; dest.mkdir(parents=True,exist_ok=True)
        (dest/f'{split}.jsonl').write_text(''.join(json.dumps(x[index],separators=(',',':'))+'\n' for x in items))
    assert len(set(x[0]['id'] for x in items))==len(items)
