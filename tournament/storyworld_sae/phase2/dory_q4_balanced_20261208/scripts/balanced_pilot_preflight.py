"""Build an honest planning preflight from the prior exposed development run."""
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parent.parent
source=root/'outputs/q4-extra-derivative-free'
out=root/'outputs/q4-balanced-boolean-agn02'
out.mkdir(exist_ok=True)
groups={name:defaultdict(list) for name in ('raw','forward','sham')}
sources=[]
for fold in range(3):
    path=source/f'fold-{fold}-result.json'; raw=path.read_bytes(); sources.append({'path':str(path.relative_to(root)),'sha256':hashlib.sha256(raw).hexdigest()})
    d=json.loads(raw)
    for arm in groups:
        for row in d['rows'][arm]:
            groups[arm][(row['family'],row['root'])].append(int(row['conditional_top1']))
assert len(groups['raw'])==15 and all(set(g)==set(groups['raw']) for g in groups.values())
records=[]
for family,world in sorted(groups['raw']):
    key=(family,world)
    scores={arm:Fraction(sum(g[key]),len(g[key])) for arm,g in groups.items()}
    records.append({'unit_id':family+'/'+world,'paired_effect':str(scores['forward']-scores['raw']),
                    'sham_effects':[str(scores['sham']-scores['raw'])]})
spec={'schema_version':1,'experiment_id':'q4-balanced-boolean-agn02-prior-exposed-planning',
      'independent_unit':'root averaged over six repeated sites; overlapping fitted folds and family dependence are not certified independent',
      'alpha':'0.05','scientific_min_effect':'0.05','target_effect':'0.10','measurement_resolution':'1/6',
      'sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':1,'confirm_units_planned':16,
      'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':False,'pilot':records}
(out/'prior-preflight-input.json').write_text(json.dumps(spec,indent=2)+'\n')
tool=root/'work/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py'
run=subprocess.run([sys.executable,str(tool),'--pilot',str(out/'prior-preflight-input.json'),'--out',str(out/'prior-preflight-result.json'),'--strict'],capture_output=True,text=True)
if run.returncode not in (0,2): raise RuntimeError(run.stderr)
result=json.loads((out/'prior-preflight-result.json').read_text())
result['provenance']={'source':'Prior adaptive 15-root derivative-free development seed 615217; not the new Boolean/AGN pilot.',
 'sources':sources,'sham_definition':'shuffled-label accuracy minus raw accuracy; degenerate in BSAR and one MOLT fold; not independent sham calibration',
 'resolution':'One of six site-level decisions per prior root (1/6); new design may differ.',
 'hypothetical_planned_confirmation_units':16,'caveat':'Illustrative only; no confirmation cohort is created or opened. Prior folds share training and are selection-exposed. The two target gyms differ.'}
(out/'prior-preflight-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'decision':result['decision'],'reasons':result['reasons'],'prior_roots':len(records)}))
