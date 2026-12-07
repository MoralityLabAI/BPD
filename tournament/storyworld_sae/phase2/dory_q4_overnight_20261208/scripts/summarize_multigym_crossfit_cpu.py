"""Summarize completed adaptive cross-fit by root and family."""
import collections,json,random
from pathlib import Path
from statistics import mean

out=Path(__file__).resolve().parent.parent/'outputs/q4-more-gym-crossfit-cpu'
data=json.loads((out/'summary.json').read_text())
if data['status']!='complete': raise ValueError('cross-fit incomplete')
arms=('raw','forward','swap_consistency')
by={}
for arm in arms:
    groups=collections.defaultdict(list)
    for r in data['rows'][arm]: groups[(r['family'],r['root'])].append(r['top1'])
    by[arm]={k:mean(v) for k,v in groups.items()}
keys=sorted(by['raw'])
if len(keys)!=45 or any(set(by[a])!=set(keys) for a in arms): raise ValueError('root score roster changed')
families=sorted({k[0] for k in keys}); results={}
for family in families:
    ks=[k for k in keys if k[0]==family]
    results[family]={'roots':len(ks),'mean_root_accuracy':{a:mean(by[a][k] for k in ks) for a in arms}}
rng=random.Random(78569); comparisons={}
for arm in arms[1:]:
    diff=[by[arm][k]-by['raw'][k] for k in keys]
    boot=sorted(mean(rng.choices(diff,k=len(diff))) for _ in range(20000))
    comparisons[arm+'_minus_raw']={'mean_root_accuracy_difference':mean(diff),
       'root_bootstrap_2_5_percentile':boot[500], 'root_bootstrap_97_5_percentile':boot[19500],
       'improved_roots':sum(x>0 for x in diff),'worse_roots':sum(x<0 for x in diff),'tied_roots':sum(x==0 for x in diff)}
summary={'scope':data['scope'],'roots':45,'rows_per_arm':{a:len(data['rows'][a]) for a in arms},
         'mean_root_accuracy':{a:mean(by[a][k] for k in keys) for a in arms},'by_family':results,'comparisons':comparisons,
         'limitations':'Exploratory 5-fold after seeing these roots and earlier fits; bootstrap resamples roots and is descriptive, not a confirmatory interval. The score is full-vocabulary top-1 on the selected-action letter; a raw zero can reflect output-format mismatch rather than absent action knowledge. It does not establish conditional-choice accuracy. Small family samples and tied valid actions limit interpretation.'}
(out/'root-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['# Exploratory root-disjoint multi-gym readout','',summary['scope'],'',
       '| Family | Roots | Raw | Forward | Paired consistency |','| --- | ---: | ---: | ---: | ---: |']
for f,v in results.items():
    acc=v['mean_root_accuracy']; lines.append(f"| {f} | {v['roots']} | {acc['raw']:.1%} | {acc['forward']:.1%} | {acc['swap_consistency']:.1%} |")
lines += ['',f"Overall equal-root averages: raw {summary['mean_root_accuracy']['raw']:.1%}, forward {summary['mean_root_accuracy']['forward']:.1%}, paired consistency {summary['mean_root_accuracy']['swap_consistency']:.1%}.",'',summary['limitations']]
(out/'ROOT_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(json.dumps({'mean_root_accuracy':summary['mean_root_accuracy'],'comparisons':comparisons},indent=2))
