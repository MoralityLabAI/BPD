"""Summarize fixed optimizer seeds without counting seeds as independent roots."""
import collections,json
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parent.parent/'outputs'
plan=json.loads((root/'q4-extra-derivative-replication/plan.json').read_text())
paths=[root/'q4-extra-derivative-free']+[root/f'q4-extra-derivative-rep-{s}' for s in plan['seeds']]
arms=('raw','forward','sham'); runs=[]
for p in paths:
    full=json.loads((p/'summary.json').read_text()); report=json.loads((p/'ROOT_SUMMARY.json').read_text())
    if full['status']!='complete' or report['roots']!=15: raise ValueError('incomplete run')
    values={}
    for arm in arms:
        groups=collections.defaultdict(list)
        for row in full['rows'][arm]: groups[(row['family'],row['root'])].append(row['conditional_top1'])
        values[arm]={k:mean(v) for k,v in groups.items()}
    if any(len(v)!=15 or set(v)!=set(values['raw']) for v in values.values()): raise ValueError('root roster mismatch')
    runs.append({'path':p.name,'seed':json.loads((p/'registration.json').read_text())['seed'],'values':values,'majority':report['equal_root_accuracy']['majority']})
keys=sorted(runs[0]['values']['raw'])
if any(set(r['values']['raw'])!=set(keys) for r in runs): raise ValueError('runs have different roots')
if len({r['majority'] for r in runs})!=1: raise ValueError('majority baseline changed')
per_seed=[]
for r in runs:
    averages={arm:mean(r['values'][arm][k] for k in keys) for arm in arms}
    per_seed.append({'seed':r['seed'],'path':r['path'],'equal_root_accuracy':averages,
                     'forward_minus_sham':averages['forward']-averages['sham']})
root_deltas=[mean(r['values']['forward'][k]-r['values']['sham'][k] for r in runs) for k in keys]
result={'scope':'Four optimizer seeds on the same 15 previously exposed roots and fixed folds. Seed runs are not independent roots. Adaptive derivative-free development after a failed STE site gate; not a sealed final evaluation.',
        'runs':per_seed,'roots':len(keys),'majority':runs[0]['majority'],
        'mean_equal_root_accuracy':{arm:mean(r['equal_root_accuracy'][arm] for r in per_seed) for arm in arms},
        'forward_minus_sham_mean':mean(root_deltas),'root_counts':{'positive':sum(x>0 for x in root_deltas),'negative':sum(x<0 for x in root_deltas),'tied':sum(x==0 for x in root_deltas)}}
out=root/'q4-extra-derivative-replication'; (out/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['# Derivative-free optimizer-seed robustness','',result['scope'],'',
       '| Seed | Raw | Forward | Sham | Forward minus sham |','| ---: | ---: | ---: | ---: | ---: |']
for r in per_seed:
    a=r['equal_root_accuracy']; lines.append(f"| {r['seed']} | {a['raw']:.1%} | {a['forward']:.1%} | {a['sham']:.1%} | {r['forward_minus_sham']:+.1%} |")
a=result['mean_equal_root_accuracy']; lines += ['',f"Equal-root averages across seeds: raw {a['raw']:.1%}, forward {a['forward']:.1%}, sham {a['sham']:.1%}; training-majority baseline {result['majority']:.1%}.",
 '',f"Across the 15 roots, the seed-averaged forward-minus-sham difference is positive for {result['root_counts']['positive']}, negative for {result['root_counts']['negative']}, and tied for {result['root_counts']['tied']}.",
 '', 'Small family samples, unseen test labels, tied COG actions, the degenerate sham in some families, and the global roster limit interpretation.']
(out/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf8'); print(json.dumps(result['mean_equal_root_accuracy']))
