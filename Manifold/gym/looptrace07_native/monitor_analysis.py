"""Calibrate fixed root-disjoint monitoring thresholds and retain all root scores."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();registration=Path(__file__).with_name('LT07L_REGISTRATION.json')
    reg=json.loads(registration.read_text(encoding='utf-8'))
    manifest=json.loads((a.runs/'manifest.json').read_text(encoding='utf-8'))
    expected=reg['calibration_seeds']+reg['evaluation_seeds']
    if [z['seed'] for z in manifest]!=expected or any(z['status']!='ALL_ADMITTED' for z in manifest):
        raise ValueError('missing or failed root; do not impute')
    rows=[];roots=set()
    for z in manifest:
        folder=a.runs/str(z['seed']);d=json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
        if d['registration_sha256']!=sha(registration) or d['measurements_sha256']!=sha(folder/'measurements.npz') or d['root_sha256'] in roots:
            raise ValueError('registration, measurements, or root identity mismatch')
        roots.add(d['root_sha256']);rows.append(d)
    cal=[d for d in rows if d['split']=='calibration'];test=[d for d in rows if d['split']=='evaluation']
    if len(cal)!=8 or len(test)!=8:raise ValueError('incorrect root split')
    edits=('fit','control_0','control_1','control_2','control_3')
    results={}
    for regime in reg['precision_regimes']:
        results[regime]={}
        for n,pdim in reg['budgets']:
            budget=f'{n}x{pdim}'
            threshold=max(d['scores'][regime]['zero'][budget] for d in cal)
            eval_rows=[]
            for d in test:
                s=d['scores'][regime]
                eval_rows.append({'root_sha256':d['root_sha256'],'seed':d['seed'],
                                  'zero_score':s['zero'][budget], 'false_alarm':s['zero'][budget]>threshold,
                                  'edit_scores':{name:s[name][budget] for name in edits},
                                  'detected':{name:s[name][budget]>threshold for name in edits}})
            results[regime][budget]={'threshold':threshold,'calibration_roots':len(cal),
                'evaluation_roots':len(test),'false_alarm_roots':sum(x['false_alarm'] for x in eval_rows),
                'detected_by_kind':{name:sum(x['detected'][name] for x in eval_rows) for name in edits},
                'rows':eval_rows}
    result={'scope':reg['scope'],'registration_sha256':sha(registration),
            'calibration':'maximum observed zero score per fixed budget and precision regime',
            'limitation':reg['limitations'],'behavioral_safety_endpoint':'not evaluated',
            'results':results}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'calibration_roots':len(cal),'evaluation_roots':len(test),'regimes':list(results),'budgets':len(reg['budgets'])}))


if __name__=='__main__':main()
