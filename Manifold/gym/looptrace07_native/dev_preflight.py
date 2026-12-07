"""Replay fixed-root outcomes into the pinned EvalMath development preflight."""
import argparse
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--evalmath',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--registration',type=Path,default=Path(__file__).with_name('LT07J_REGISTRATION.json'))
    a=p.parse_args()
    registration=a.registration
    reg=json.loads(registration.read_text(encoding='utf-8'))
    manifest=json.loads((a.runs/'manifest.json').read_text(encoding='utf-8'))
    if [x['seed'] for x in manifest]!=reg['seeds']:
        raise ValueError('missing, duplicated, or unregistered root')
    if any(x['status']!='ALL_ADMITTED' for x in manifest):
        raise ValueError('incomplete root: no imputed preflight')
    pilot=[]; raw=[]; ids=set()
    for item in manifest:
        folder=a.runs/str(item['seed'])
        d=json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
        if d['registration_sha256']!=sha(registration) or d['responses_sha256']!=sha(folder/'responses.npz'):
            raise ValueError('source or response digest mismatch')
        if d['root_sha256'] in ids: raise ValueError('duplicate root')
        ids.add(d['root_sha256'])
        rows=d['rows']
        if [r['arm'] for r in rows]!=['fit','control_0','control_1','control_2','control_3'] or not all(r['admitted'] for r in rows):
            raise ValueError('incorrect or unadmitted arms')
        n=d['clean']['blank_count']; clean=d['clean']['correct_blanks']
        if n!=81-reg.get('clues',40): raise ValueError('unexpected number of blanks')
        correct=[r['correct_blanks'] for r in rows]
        effect=(Fraction(correct[0],1)-sum(map(Fraction,correct[1:]),Fraction())/4)/n
        shams=[Fraction(v-clean,n) for v in correct[1:]]
        pilot.append({'unit_id':d['root_sha256'],'paired_effect':str(effect),'sham_effects':[str(x) for x in shams]})
        raw.append({'seed':item['seed'],'root_sha256':d['root_sha256'],'fit_minus_control_mean':str(effect),
                    'control_minus_clean':[str(x) for x in shams],'correct_blanks':correct,'clean_correct_blanks':clean})
    spec={'schema_version':1,'experiment_id':reg.get('experiment_id','LT07J-development'),'independent_unit':reg['root_identity'],
          'alpha':reg['alpha'],'scientific_min_effect':reg['scientific_min_effect'],'target_effect':reg['target_effect'],
          'measurement_resolution':reg['measurement_resolution'],'sham_quantile':'0.95','sham_confidence':'0.95',
          'planned_comparisons':reg['planned_comparisons'],'confirm_units_planned':reg['hypothetical_confirmation_units'],
          'pilot':pilot,'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':False}
    module_spec=importlib.util.spec_from_file_location('lt07_evalmath_preflight',a.evalmath)
    module=importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
    verdict=module.preflight(spec)
    a.out.mkdir(parents=True,exist_ok=True)
    result={'registration_sha256':sha(registration),'evalmath_preflight_sha256':sha(a.evalmath),
            'evalmath_checkout_commit':'664b600fbde8691a4c057b99594e94fe708bfb52',
            'scope':'development only; no independent checkpoint, sealed readout, or confirmation population',
            'raw_effects':raw,'evalmath_input':spec,'evalmath_output':verdict}
    (a.out/'preflight.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(verdict,indent=2))


if __name__=='__main__': main()
