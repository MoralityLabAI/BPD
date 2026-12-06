"""Offline audit of fixed-root native replay and full-head logits."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from lattice import as_bf16


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_text())


def audit(first,replay):
    initial=read(first/'results.json');records=read(replay/'results.json');roster=read(replay/'roster.json')
    if len(records)!=4 or len(initial)!=4:raise ValueError('root count mismatch')
    labels={x['root_id']:x for x in roster};first_by_root={x['root']:x for x in initial}
    failures1=read(first/'failures.json');failures2=read(replay/'failures.json')
    if failures1!=failures2:raise ValueError('failure ledger changed on replay')
    maximum=0.;arms=0;zero=0
    for record in records:
        root=record['root'];row=labels[root];original=first_by_root[root]
        if record!=original:raise ValueError('reported native outcomes changed on replay')
        plan=read(replay/'plans'/(root+'.json.gz'));old_plan=read(first/'plans'/(root+'.json.gz'))
        if plan!=old_plan:raise ValueError('native geometry plan changed on replay')
        flow=read(replay/'flows'/(root+'.json.gz'))['case']['flow'];base=np.asarray(flow['block3'],np.float64)
        with np.load(replay/'captures'/(root+'.npz'),allow_pickle=False) as f:clean=f['logits']
        with np.load(replay/'logits'/(root+'-zero.npz'),allow_pickle=False) as f:z=f['logits']
        if not np.array_equal(z,clean):raise ValueError('zero-hook full-head mismatch')
        zero+=1
        for d in record['doses']:
            pr=next(x for x in plan['rows'] if x['relative_dose']==d['dose'])
            if d['admitted']!=pr['admitted']:raise ValueError('admission mismatch')
            for kind,source in [('component','symmetric'),('radial_sham','sham')]:
                plus=np.asarray(pr[source]['plus']);minus=np.asarray(pr[source]['minus'])
                if not np.array_equal(plus,-minus) or not np.array_equal(as_bf16(base+plus),base+plus) or not np.array_equal(as_bf16(base+minus),base+minus):
                    raise ValueError('invalid symmetric BF16 target')
            for arm in d['arms']:
                kind=arm['kind'];sign=arm['sign'];stem=f"{root}-{d['dose']:.2f}-{kind}-{sign}"
                with np.load(replay/'logits'/(stem+'.npz'),allow_pickle=False) as f:z=f['logits']
                correct=bool(int(z.argmax())==row['correct']);contrast=float(z[row['correct']]-z[row['distractor']])
                if correct!=arm['correct'] or contrast!=arm['contrast']:raise ValueError('full-head endpoint mismatch')
                receipt=read(replay/'arms'/(stem+'.json.gz'))
                source='symmetric' if kind=='component' else 'sham';direction='plus' if sign==1 else 'minus'
                if receipt['receipt']['delivered']['delivered_delta']!=pr[source][direction] or len(receipt['receipt']['readers'])!=24:
                    raise ValueError('physical delivery or reader coverage mismatch')
                maximum=max(maximum,float(receipt['receipt']['delivered']['error_l2']));arms+=1
    scope={'__name__':'evalmath_archived'}
    src=gzip.decompress((Path(__file__).resolve().parent.parent/'gg_bpd08/gg08b_evidence/evalmath-preflight.py.gz').read_bytes())
    exec(compile(src,'evalmath-preflight.py','exec'),scope)
    expected=scope['preflight'](read(replay/'evalmath_input.json'))
    if expected!=read(replay/'evalmath_output.json'):raise ValueError('EvalMath replay mismatch')
    return {'status':'PASS','roots':len(records),'zero_fullhead_exact':zero,'fullhead_arms_checked':arms,
            'max_delivery_error_l2':maximum,'failure_count':len(failures1),
            'first_vs_replay_plans_outcomes_and_failures':'identical','evalmath_replay':'identical'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('first',type=Path);p.add_argument('replay',type=Path)
    a=p.parse_args();print(json.dumps(audit(a.first,a.replay),indent=2))
