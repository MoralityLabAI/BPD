"""Root-level planning summaries; exploratory roots only."""
import argparse, hashlib, json, sys
from fractions import Fraction as F
from pathlib import Path
from statistics import mean


def report(path):
    r=json.loads(path.read_text()); roots=r['roots']['pilot']; rows=[]
    for root in roots:
        items=[next(x for x in run['pilot'] if x['root']==root) for run in r['runs']]
        def effect(x,base):
            a=x['arms']; s=x['scale']; v=F(a['structured']['net'])
            sham=max(F(a[f'structured_sham{i}']['net']) for i in range(4))
            b=F(a['root_oracle']['net']) if base=='root_oracle' else sham if base=='sham' else max(sham,F(a['root_oracle']['net']))
            return (v-b)/s
        # Keep all seeds; average within root. Strongest per-seed control is conservative.
        shams=[(F(x['arms'][f'structured_sham{i}']['net'])-F(x['arms'][f'structured_sham{j}']['net']))/x['scale'] for x in items for i in range(4) for j in range(i)]
        rows.append({'unit_id':str(root),'paired_effect':str(mean(effect(x,'max') for x in items)),'sham_effects':list(map(str,shams)),
                     'root_oracle_effect':str(mean(effect(x,'root_oracle') for x in items)), 'matched_sham_effect':str(mean(effect(x,'sham') for x in items))})
    inp={'schema_version':1,'experiment_id':'LDT13-'+path.stem,'independent_unit':'synthetic generator world root, shared model weights across roots',
         'alpha':'1/20','scientific_min_effect':'1/20','target_effect':'1/10','measurement_resolution':'1/10000','sham_quantile':'19/20','sham_confidence':'19/20',
         'planned_comparisons':4,'confirm_units_planned':128,'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':False,'pilot':rows}
    return inp

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(report(a.receipt),indent=2)+'\n')
