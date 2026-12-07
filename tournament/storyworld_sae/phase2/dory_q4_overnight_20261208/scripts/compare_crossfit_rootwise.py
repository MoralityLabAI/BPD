"""Describe root-wise lens-minus-training-majority differences after cross-fitting."""
import collections,json,random
from pathlib import Path
from statistics import mean
out=Path(__file__).resolve().parent.parent/'outputs/q4-more-gym-crossfit-cpu'
majority=json.loads((out/'MAJORITY_BASELINE.json').read_text())
cond=json.loads((out/'CONDITIONAL.json').read_text())
full=json.loads((out/'summary.json').read_text())
base={(r['family'],r['root']):r['accuracy'] for r in majority['by_root']}
grouped={}
for arm in ('forward','swap_consistency'):
    groups=collections.defaultdict(list)
    for r in full['rows'][arm]: groups[(r['family'],r['root'])].append(r['top1'])
    grouped[arm]={k:mean(v) for k,v in groups.items()}
    if set(grouped[arm])!=set(base): raise ValueError('root roster mismatch')
    # Full-vocabulary correctness implies fixed-roster correctness. Equal
    # positive-weight averages therefore establish equality for every root.
    if abs(mean(grouped[arm].values())-cond['equal_root_accuracy'][arm])>1e-12:
        raise ValueError('conditional and full accuracy differ; recompute root scores directly')
keys=sorted(base); rng=random.Random(10824); result={}
for arm in grouped:
    diff=[grouped[arm][k]-base[k] for k in keys]
    boot=sorted(mean(rng.choices(diff,k=len(diff))) for _ in range(20000))
    result[arm]={'mean_difference':mean(diff),'improved_roots':sum(x>0 for x in diff),
      'worse_roots':sum(x<0 for x in diff),'tied_roots':sum(x==0 for x in diff),
      'descriptive_root_bootstrap_2_5_percentile':boot[500],'descriptive_root_bootstrap_97_5_percentile':boot[19500]}
report={'scope':'Post-hoc exploratory root-wise comparison against a per-fold training-root majority baseline. Root bootstrap is descriptive; overlapping training folds, family stratification, prior exposure, backend differences, ties and small family samples limit interpretation.',
        'roots':len(keys),'conditional_equals_full_for_lenses':True,'arms':result}
(out/'ROOTWISE_VS_MAJORITY.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(result))
