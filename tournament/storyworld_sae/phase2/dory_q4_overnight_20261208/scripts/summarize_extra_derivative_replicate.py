"""Audit and summarize exploratory CPU-native extra-gym cross-fitting."""
import collections,hashlib,json,random
from pathlib import Path
import sys
from statistics import mean
root=Path(__file__).resolve().parent.parent/'outputs'
seed=sys.argv[1]
if seed not in ('183901','183902','183903'): raise ValueError('unregistered seed')
base=root/'q4-extra-derivative-free'; out=root/('q4-extra-derivative-rep-'+seed); src=root/'q4-datagoblin-extra'; foldpath=root/'q4-extra-gym-crossfit/folds.json'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
reg=json.loads((out/'registration.json').read_text()); link={'fit_captures_sha256':reg['fit_captures_sha256']}; full=json.loads((out/'summary.json').read_text())
feas=json.loads((base/'feasibility.json').read_text()); binding=json.loads((base/'feasibility-link.json').read_text())
if feas['status']!='passed' or sha(base/'feasibility.json')!=binding['feasibility_sha256'] or sha(base/'registration.json')!=binding['registration_sha256'] or reg['base_feasibility_sha256']!=binding['feasibility_sha256'] or int(seed)!=reg['seed']: raise ValueError('feasibility or seed provenance changed')
if full['status']!='complete' or sha(src/'fit-captures.jsonl')!=link['fit_captures_sha256'] or sha(foldpath)!=reg['folds_sha256']: raise ValueError('source or summary changed')
folds=json.loads(foldpath.read_text())['folds']; roster=reg['token_ids']
cases=[json.loads(s) for s in (src/'cases.jsonl').read_text().splitlines()]
rows=[json.loads(s) for s in (src/'fit-captures.jsonl').read_text().splitlines()]
roots={(c['family'],c['root']) for c in cases}; expected={(c['family'],c['root']):roster[ord(c['target_code'])-65] for c in cases}
identity=lambda r:(r['family'],r['root'],r['site'],r['target_token'])
groups={a:collections.defaultdict(list) for a in ('raw','forward','sham')}; majority={}; seen=set(); audits=[]
for i,fold in enumerate(folds):
    test={tuple(x) for x in fold}; train=roots-test; result=json.loads((out/f'fold-{i}-result.json').read_text())
    if seen&test or {tuple(x) for x in result['heldout_roots']}!=test or result['train_roots']!=len(train): raise ValueError('root custody failed')
    seen|=test; expected_rows={identity(r) for r in rows if (r['family'],r['root']) in test}
    for arm,scored in result['rows'].items():
        if len(scored)!=len(expected_rows) or {identity(r) for r in scored}!=expected_rows: raise ValueError('score roster mismatch')
        if arm!='raw':
            receipt=json.loads((out/f'fold-{i}-{arm}-scores.json').read_text())
            if receipt['rows']!=scored or sha(out/f'fold-{i}-{arm}-checkpoint.pt')!=receipt['checkpoint_sha256']: raise ValueError('checkpoint mismatch')
        for r in scored: groups[arm][(r['family'],r['root'])].append(r['conditional_top1'])
    counts=collections.defaultdict(collections.Counter)
    for family,r in train: counts[family][expected[(family,r)]]+=1
    for key in test:
        c=counts[key[0]]; label=min(c,key=lambda x:(-c[x],roster.index(x)))
        majority[key]=int(label==expected[key])
    audits.append({'fold':i,'test_roots':len(test),'test_rows':len(expected_rows),
                   'sham_changed_train_roots':result['sham_changed_train_roots'],'sham_degenerate_families':result['sham_degenerate_families']})
if seen!=roots or len(roots)!=15 or any(set(g)!=roots for g in groups.values()): raise ValueError('root coverage mismatch')
by={a:{k:mean(v) for k,v in g.items()} for a,g in groups.items()}; by['majority']=majority
families={}
for family in sorted({f for f,_ in roots}):
    keys=[k for k in roots if k[0]==family]
    families[family]={'roots':len(keys),'equal_root_accuracy':{a:mean(v[k] for k in keys) for a,v in by.items()}}
keys=sorted(roots); rng=random.Random(55019); comparisons={}
for base in ('raw','sham','majority'):
    diff=[by['forward'][k]-by[base][k] for k in keys]; boot=sorted(mean(rng.choices(diff,k=len(diff))) for _ in range(10000))
    comparisons['forward_minus_'+base]={'mean':mean(diff),'improved_roots':sum(x>0 for x in diff),'worse_roots':sum(x<0 for x in diff),'tied_roots':sum(x==0 for x in diff),
      'descriptive_root_bootstrap_2_5_percentile':boot[250],'descriptive_root_bootstrap_97_5_percentile':boot[9750]}
report={'scope':reg['scope'],'roots':15,'folds':audits,'equal_root_accuracy':{a:mean(v.values()) for a,v in by.items()},
        'by_family':families,'comparisons':comparisons,
        'limitations':'Adaptive derivative-free pilot after the STE site gate failed; post-selection development, only 15 roots and overlapping training folds. All held-out COG-04 rule labels are absent from their fold’s training labels, and one MOLT fold holds out its only REDESIGN label. Sham is degenerate where a family has a single training label. COG scoring measures agreement with one verified useful rule and can mark another valid rule wrong. Global fixed 16-token roster may include irrelevant options. Root bootstrap is descriptive, not confirmatory.'}
(out/'ROOT_SUMMARY.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# Extra-gym derivative-free Q8_K seed replication','',report['scope'],'',
       '| Family | Roots | Training majority | Raw | Forward | Label-rotation sham |','| --- | ---: | ---: | ---: | ---: | ---: |']
for family,v in families.items():
    a=v['equal_root_accuracy']; lines.append(f"| {family} | {v['roots']} | {a['majority']:.1%} | {a['raw']:.1%} | {a['forward']:.1%} | {a['sham']:.1%} |")
a=report['equal_root_accuracy']; lines += ['',f"Equal-root averages: majority {a['majority']:.1%}, raw {a['raw']:.1%}, forward {a['forward']:.1%}, sham {a['sham']:.1%}.", '',report['limitations']]
(out/'COMPARISON.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(json.dumps({'roots':len(roots),'equal_root_accuracy':report['equal_root_accuracy'],'comparisons':comparisons}))
