"""Descriptive paired root-level summary of the adaptive development panel."""
import json,random
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent.parent/'outputs/q4-boolean-exploratory-readout'
summary=json.loads((root/'summary.json').read_text())
groups=summary['groups']
roots=sorted({k.split('|')[2] for k in groups if '|root|' in k})
if len(roots)!=8: raise ValueError('root roster changed')
result={'scope':'Exploratory paired descriptive bootstrap over eight canonical library roots, post-selection, same simplified grammar. Not a confirmatory test.',
        'roots':len(roots),'replicates':20000,'seed':84721,'ticks':{}}
rng=random.Random(result['seed'])
for tick in (1,2,3):
    values={}
    for arm in ('raw','forward','reversible'):
        values[arm]=[groups[f'{arm}|root|{r}|tick{tick}']['conditional_top1']/groups[f'{arm}|root|{r}|tick{tick}']['n'] for r in roots]
    out={'mean_accuracy':{a:mean(v) for a,v in values.items()},'comparisons':{}}
    for arm in ('forward','reversible'):
        delta=[a-b for a,b in zip(values[arm],values['raw'])]
        samples=sorted(mean(rng.choices(delta,k=len(delta))) for _ in range(result['replicates']))
        out['comparisons'][arm+'_minus_raw']={'mean':mean(delta),'root_differences':delta,
            'root_bootstrap_2_5_percentile':samples[int(.025*len(samples))],
            'root_bootstrap_97_5_percentile':samples[int(.975*len(samples))],
            'positive_roots':sum(x>0 for x in delta),'negative_roots':sum(x<0 for x in delta),'tied_roots':sum(x==0 for x in delta)}
    result['ticks'][str(tick)]=out
(root/'root-descriptives.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result['ticks'],indent=2))
