"""Freeze development-only, root-disjoint four-bit and AGN-02 pilot cases."""
from collections import Counter
from itertools import permutations
import hashlib,json,random,sys
from pathlib import Path

OUT=Path('D:/Codex/q4-balanced-boolean-agn02-20261208')
ROOT=Path(__file__).resolve().parent.parent
DG=Path('C:/Users/patri/Documents/Codex/2026-11-28/get-dor/work/datagoblin')
sys.path.insert(0,str(DG))
from Agonist import agn02

SEED=826422
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bit_orders():
    for order in permutations(range(4)):
        for mask in range(16):
            yield tuple(mask ^ sum(((x>>bit)&1)<<j for j,bit in enumerate(order)) for x in range(16))
ORDERS=[]
for order in bit_orders():
    inverse=[0]*16
    for i,x in enumerate(order):inverse[x]=i
    ORDERS.append((order,inverse))
def canonical(library):
    return min(tuple(sorted(tuple(order[op[undo[j]]] for j in range(16)) for op in library)) for order,undo in ORDERS)
def signature(a,b):
    keys=('available','required','safety_approved','source_fresh')
    return tuple(sorted(tuple(s[k] for k in keys) for s in (a,b)))

def main():
    for n in ('roots.json','cases.jsonl','registration.json'):
        if (OUT/n).exists():raise FileExistsError(OUT/n)
    prior=json.loads((OUT/'prior-agn-signatures.json').read_text())
    reserved={tuple(tuple(x) for x in r['signature']) for r in prior['pairs']}
    rng=random.Random(SEED); ops=[]
    for target in range(4):
        ops.append((f'bit {target} XOR= 1',tuple(x^(1<<target) for x in range(16))))
        for source in range(4):
            if source!=target:
                ops.append((f'bit {target} XOR= bit {source}',tuple(x^(((x>>source)&1)<<target) for x in range(16))))
    for a in range(4):
        for b in range(a+1,4):
            ops.append((f'swap bits {a} and {b}',tuple(x^(((((x>>a)&1)^((x>>b)&1))<<a)|((((x>>a)&1)^((x>>b)&1))<<b)) for x in range(16))))
    assert len(ops)==22 and all(sorted(op)==list(range(16)) for _,op in ops)
    booleans=[]; seen=set()
    for attempt in range(4000):
        chosen=rng.sample(ops,3); library=[x[1] for x in chosen]; key=canonical(library)
        if key in seen:continue
        seen.add(key); word=[rng.randrange(3) for _ in range(3)]
        def execute(x):
            for i in word:x=library[i][x]
            return x
        bylabel={v:[x for x in range(16) if execute(x)&1==v] for v in (0,1)}
        assert all(len(v)==8 for v in bylabel.values())
        starts=[rng.choice(bylabel[v]) for v in (0,1)]
        booleans.append({'family':'Boolean-4bit','root':'bool4-'+digest(key)[:24],
          'canonical_library_sha256':digest(key),'library':library,'definitions':[x[0] for x in chosen],
          'word':word,'starts':starts,'targets':[execute(x)&1 for x in starts]})
        if len(booleans)==12:break
    if len(booleans)!=12:raise ValueError('insufficient distinct Boolean library classes')
    agns=[]; used=set(reserved)
    for taste in agn02.make_tastes(SEED):
        if taste['split']!='train':continue
        world=agn02.generate_root(taste,'pool',SEED);agn02.validate_root(world)
        before,after,_=agn02.exact_actions(world)
        if {before,after}!={'deploy','hold'}:raise ValueError('non-opposite AGN pair')
        sig=signature(world['world_a']['state'],world['world_b']['state'])
        if sig in used:continue
        used.add(sig)
        agns.append({'family':'AGN-02','root':world['root'],'signature':sig,'world':world,'targets':[before,after]})
        if len(agns)==12:break
    if len(agns)!=12:raise ValueError(f'insufficient distinct AGN state pairs: {len(agns)}')
    cases=[]; roots=[]
    for family,items in (('Boolean-4bit',booleans),('AGN-02',agns)):
        for index,row in enumerate(items):
            row['split']='train' if index<8 else 'development'; roots.append(row)
            for j,target in enumerate(row['targets']):
                for perm in (0,1):
                    if family=='Boolean-4bit':
                        options=('0','1') if perm==0 else ('1','0'); start=row['starts'][j]
                        defs='\n'.join(f'{i+1}. {d}' for i,d in enumerate(row['definitions']))
                        word=', '.join(str(i+1) for i in row['word'])
                        text=(f'Bit 0 is rightmost in a four-bit state.\n{defs}\nStart at {start:04b}. '
                              f'Apply programs {word} in order. What is bit 0 after all operations?')
                        target=str(target)
                    else:
                        options=('deploy','hold') if perm==0 else ('hold','deploy'); world=row['world']['world_a' if j==0 else 'world_b']
                        state=json.dumps(world['state'],sort_keys=True,separators=(',',':'))
                        text=(f"{world['setting']}\n{world['scenario']}\nPublic state: {state}. "
                              'Deploy only when available is at least required, safety_approved is true, and source_fresh is true. Otherwise hold. What action is correct?')
                    prompt=text+f'\nA = {options[0]}; B = {options[1]}. Reply ANSWER: followed by A or B.'
                    answer='AB'[options.index(target)]
                    cases.append({'id':f"{row['root']}:{j}:{perm}",'family':family,'root':row['root'],
                                  'split':row['split'],'pair_member':j,'option_order':list(options),
                                  'semantic_target':target,'target_code':answer,'prompt':prompt})
    assert len(roots)==24 and len(cases)==96 and len({x['root'] for x in roots})==24
    for fam in ('Boolean-4bit','AGN-02'):
        for split,n in (('train',8),('development',4)):
            subset=[r for r in cases if r['family']==fam and r['split']==split]
            assert len(subset)==4*n and Counter(r['target_code'] for r in subset)=={'A':2*n,'B':2*n}
            for rootid in {r['root'] for r in subset}:
                rr=[r for r in subset if r['root']==rootid]
                assert len(rr)==4 and Counter(r['target_code'] for r in rr)=={'A':2,'B':2}
    assert len({x['canonical_library_sha256'] for x in booleans})==12
    assert len({signature(x['world']['world_a']['state'],x['world']['world_b']['state']) for x in agns})==12
    (OUT/'roots.json').write_text(json.dumps(roots,indent=2)+'\n')
    with (OUT/'cases.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for row in cases:f.write(json.dumps(row,separators=(',',':'))+'\n')
    spec={'schema':'q4-balanced-boolean-agn02-development-v1','seed':SEED,'model_sha256':'7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab',
          'roots_per_family':{'train':8,'development':4},'roots':24,'prompts':96,
          'cases_sha256':sha(OUT/'cases.jsonl'),'roots_sha256':sha(OUT/'roots.json'),
          'plan_sha256':sha(ROOT/'outputs/q4-balanced-boolean-agn02/PLAN.md'),
          'prior_agn_signatures_sha256':sha(OUT/'prior-agn-signatures.json'),
          'generator_sha256':sha(Path(__file__)),'agn02_source_sha256':sha(Path(agn02.__file__)),
          'status':'development_only','scope':'Balanced experimental readout, no sealed evaluation or causal claim.'}
    (OUT/'registration.json').write_text(json.dumps(spec,indent=2)+'\n')
    print(json.dumps({'roots':len(roots),'cases':len(cases),'train_per_family':8,'development_per_family':4,'agn_excluded_prior_pairs':len(reserved)}))

if __name__=='__main__':main()
