"""Generate descriptive summaries and strict EvalMath planning inputs."""
import json,subprocess,sys,statistics,hashlib
from fractions import Fraction as F
from pathlib import Path
r=json.loads(Path('results.json').read_text())['roots']
s=json.loads(Path('structural.json').read_text())['roots']
assert len(r)==len(s)==12 and [x['seed'] for x in r]==[x['seed'] for x in s]
assert all(x['arms']['base']['final']['depth']==y['arms']['base_replay']['metrics']['depth'] for x,y in zip(r,s))
for lane in ('training','state_edit'):
    rows=[]
    for root in r:
        a=root['arms']
        if lane=='training':
            q=[F(a[k]['final']['depth'][-1]['n'],128) for k in ('target','random1','random2')]
        else:
            q=[sum(F(ed[-1]['recovered']-ed[-1]['corrupted'],256) for ed in pair) for pair in a['base']['final']['edits']]
        rows.append(dict(unit_id=str(root['seed']),paired_effect=str(q[0]-(q[1]+q[2])/2),sham_effects=[str(q[1]-q[2])]))
    spec=dict(schema_version=1,experiment_id='BPD-RLG-02-'+lane,independent_unit='independent teacher/init/evaluation root',alpha='0.05',scientific_min_effect='0.08',target_effect='0.20',measurement_resolution='1/256',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=48,confirm_units_planned=64,pilot=rows,pilot_from_development_only=True,heldout_sealed=False,units_independent=True)
    Path('pilot_'+lane+'.json').write_text(json.dumps(spec,indent=2)+'\n')
    code=subprocess.call([sys.executable,'preflight.py','--pilot','pilot_'+lane+'.json','--report','--strict','--out','preflight_'+lane+'.json'])
    assert code==2
    p=json.loads(Path('preflight_'+lane+'.json').read_text());print(lane, p['verdict'],p['mean_pilot_effect'],p['observed_worst_sham'],p['reasons'])
# Compact raw per-root integer receipt, both families and causal signed edits.
with Path('counts.tsv').open('w') as f:
    f.write('seed\tfamily\tarm\tcounts_depth_6_8_16_32_64_128\n')
    for x,y in zip(r,s):
        for k,a in x['arms'].items():
            f.write(f"{x['seed']}\tprimary\t{k}\t"+','.join(str(d['n']) for d in a['final']['depth'])+'\n')
        for k,a in y['arms'].items():
            f.write(f"{y['seed']}\tfollowup\t{k}\t"+','.join(str(d['n']) for d in a['metrics']['depth'])+'\n')
        f.write(f"{y['seed']}\tfollowup\toracle\t"+','.join(str(d['n']) for d in y['oracle'])+'\n')
print('12 baseline replays identical; counts.tsv written')
