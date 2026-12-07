"""Report only finished cross-fit folds; do not substitute for the final report."""
import collections,json
from pathlib import Path
from statistics import mean

out=Path(__file__).resolve().parent.parent/'outputs/q4-more-gym-crossfit'
completed=sorted(out.glob('fold-*-result.json'))
if not completed: raise ValueError('no completed fold')
scores={a:collections.defaultdict(list) for a in ('raw','forward','swap_consistency')}
fold_ids=[]
for path in completed:
    data=json.loads(path.read_text()); fold_ids.append(data['fold'])
    for arm,rows in data['rows'].items():
        for r in rows: scores[arm][(r['family'],r['root'])].append(r['top1'])
keys=set(scores['raw'])
if any(set(groups)!=keys for groups in scores.values()): raise ValueError('root score mismatch')
families=sorted({x[0] for x in keys})
lines=['# Partial exploratory multi-gym cross-fit','',
       f"Completed folds: {', '.join(str(x) for x in fold_ids)} of 5; {len(keys)} of 45 roots scored. The remaining folds are pending. This interim selection is incomplete and not representative of the full panel.", '',
       '| Family | Completed roots | Raw | Forward | Paired consistency |','| --- | ---: | ---: | ---: | ---: |']
for fam in families:
    roots=sorted(k for k in keys if k[0]==fam)
    vals={arm:mean(mean(groups[k]) for k in roots) for arm,groups in scores.items()}
    lines.append(f"| {fam} | {len(roots)} | {vals['raw']:.1%} | {vals['forward']:.1%} | {vals['swap_consistency']:.1%} |")
lines+=['','The score is full-vocabulary top-1 against the fixed selected-action letter token. Raw-head zeros can reflect an output-format mismatch; these numbers do not isolate action knowledge or conditional-choice accuracy.','',
        'All numbers are averages over roots, each evaluated outside its own fit. The design followed earlier pilot results and these roots were previously exposed; this is exploratory development, not a sealed final test. Family sample sizes are small, and some selected actions have ties.']
(out/'PARTIAL_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(json.dumps({'complete_folds':fold_ids,'scored_roots':len(keys),'total_roots':45}))
