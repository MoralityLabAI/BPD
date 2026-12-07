"""Post-hoc per-family majority baseline using training roots only in each fold."""
import collections,json
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parent.parent/'outputs'
cross=root/'q4-more-gym-crossfit-cpu'; src=root/'q4-more-lens-pilot'
reg=json.loads((src/'registration.json').read_text()); roster=reg['global_semantic_token_roster']
folds=json.loads((cross/'folds.json').read_text())['folds']
rows=[json.loads(s) for s in (src/'fit-captures.jsonl').read_text().splitlines()]
conditional=json.loads((cross/'CONDITIONAL.json').read_text())
all_scores={}; plans=[]
for i,fold in enumerate(folds):
    test={tuple(x) for x in fold}; train=[r for r in rows if (r['family'],r['root']) not in test]
    # Count each root/target unit once rather than treating its six sites as six examples.
    units={(r['family'],r['root'],r['target_token']) for r in train}
    counts=collections.defaultdict(collections.Counter)
    for family,_,label in units: counts[family][label]+=1
    majority={f:min(c,key=lambda x:(-c[x],roster.index(x))) for f,c in counts.items()}
    plans.append({'fold':i,'training_counts':{f:dict(c) for f,c in counts.items()},'majority_tokens':majority})
    for family,rootid in test:
        if family not in majority: raise ValueError('no training roots for family')
        labels={r['target_token'] for r in rows if (r['family'],r['root'])==(family,rootid)}
        if not labels: raise ValueError('test root missing')
        key=(family,rootid)
        if key in all_scores: raise ValueError('test root repeated')
        all_scores[key]=mean(int(label==majority[family]) for label in labels)
if len(all_scores)!=45: raise ValueError('root coverage incomplete')
families={}
for f in sorted({k[0] for k in all_scores}):
    subset=[v for (family,_),v in all_scores.items() if family==f]
    families[f]={'roots':len(subset),'train_majority':mean(subset),**conditional['by_family'][f]['equal_root_accuracy']}
result={'scope':'Post-hoc descriptive per-family majority baseline derived separately from training roots of each existing exploratory fold; same fixed roster. Ties in training counts use fixed roster order. This is not a sealed evaluation.',
        'roots':45,'equal_root_accuracy':mean(all_scores.values()),'by_family':families,
        'by_root':[{'family':k[0],'root':k[1],'accuracy':v} for k,v in sorted(all_scores.items())], 'fold_plans':plans}
(cross/'MAJORITY_BASELINE.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['# Fixed-roster cross-fit with training-majority baseline','',result['scope'],'',
       '| Family | Roots | Training majority | Raw | Forward | Paired consistency |','| --- | ---: | ---: | ---: | ---: | ---: |']
for family,v in families.items():
    lines.append(f"| {family} | {v['roots']} | {v['train_majority']:.1%} | {v['raw']:.1%} | {v['forward']:.1%} | {v['swap_consistency']:.1%} |")
acc=conditional['equal_root_accuracy']
lines += ['',f"Equal-root averages: majority {result['equal_root_accuracy']:.1%}, raw {acc['raw']:.1%}, forward {acc['forward']:.1%}, paired consistency {acc['swap_consistency']:.1%}.",
          '', 'Previously exposed roots and post-hoc design; three GPU folds and two CPU folds. Global roster includes irrelevant choices for some families; small family samples and tied valid actions limit interpretation.']
(cross/'COMPARISON.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(json.dumps({'roots':45,'majority':result['equal_root_accuracy'],'raw':acc['raw'],'forward':acc['forward'],'paired':acc['swap_consistency']}))
