"""Development-only BPD-CL-01 receipt and planning reference (stdlib)."""
import argparse
import hashlib
import json
import math
import random
import statistics
import unittest
from collections import defaultdict

ARMS = ('bpd', 'svd', 'affine')
FLOOR = 0.05
Z = statistics.NormalDist().inv_cdf(0.975)


def root_id(world):
    payload = json.dumps(world, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def check_splits(splits):
    seen = set()
    for name, worlds in splits.items():
        for world in worlds:
            key = root_id(world)
            if key in seen:
                raise ValueError(f'duplicate canonical world in {name}: {key}')
            seen.add(key)
    return len(seen)


def interchange(donor_state, recipient_ops, modulus=8):
    state = donor_state
    for op, arg in recipient_ops:
        if op == 'add':
            state = (state + arg) % modulus
        elif op == 'xor' and modulus == 8:
            state ^= arg
        else:
            raise ValueError('unsupported operation')
    return state


def mean_cov(pairs):
    n = len(pairs)
    if n < 2:
        raise ValueError('need at least two independent worlds per family')
    a, b = zip(*pairs)
    ma, mb = statistics.mean(a), statistics.mean(b)
    return (statistics.variance(a), statistics.variance(b),
            sum((x-ma)*(y-mb) for x, y in pairs)/(n-1))


def score(rows, expected_count=None):
    groups = defaultdict(list)
    seen = set()
    missing = variants = 0
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError('world count mismatch')
    for row in rows:
        if row['stage'] != 'pilot' or row['visit'] != 29 or row['position'] != 'last_prompt':
            raise ValueError('pilot-only, fixed site required')
        key = root_id(row['world'])
        if row['world_id'] != key or key in seen:
            raise ValueError('world hash mismatch or duplicate')
        seen.add(key)
        family = row['family']
        if not family or row['world']['family'] != family:
            raise ValueError('family mismatch')
        vs = row['variants']
        if not vs or len({v['id'] for v in vs}) != len(vs):
            raise ValueError('missing or duplicate variant')
        acc = dict.fromkeys(ARMS, 0)
        for v in vs:
            variants += 1
            if type(v['target']) is not int or set(v['predictions']) != set(ARMS):
                raise ValueError('invalid target or arms')
            tid = v['target_token_id']
            if tid is None:
                missing += 1
            elif type(tid) is not int or tid < 0:
                raise ValueError('invalid target token')
            for arm, p in v['predictions'].items():
                if type(p['token_id']) is not int or p['token_id'] < 0:
                    raise ValueError('invalid predicted token')
                if p['value'] is not None and type(p['value']) is not int:
                    raise ValueError('invalid decoded value')
                acc[arm] += int(tid is not None and p['value'] == v['target'])
        groups[family].append(tuple(acc[a]/len(vs) for a in ARMS))
    if not groups:
        raise ValueError('empty pilot')
    f = len(groups)
    per_family = {}
    cov_mean = [0., 0., 0.]
    cov_world = [0., 0., 0.]
    for family, vals in sorted(groups.items()):
        means = list(map(statistics.mean, zip(*vals)))
        pairs = [(a-b, a-c) for a,b,c in vals]
        cov = mean_cov(pairs)
        per_family[family] = {'worlds':len(vals), 'accuracy':dict(zip(ARMS, means)),
                              'gain':[means[0]-means[1], means[0]-means[2]]}
        for j in range(3):
            cov_mean[j] += cov[j]/(f*f*len(vals))
            cov_world[j] += cov[j]/f
    accuracy = {a:statistics.mean(v['accuracy'][a] for v in per_family.values()) for a in ARMS}
    gain = [accuracy['bpd']-accuracy[a] for a in ARMS[1:]]
    loo = {k:[statistics.mean(v['gain'][i] for name,v in per_family.items() if name != k)
              for i in range(2)] for k in per_family} if f > 1 else {}
    return {'status':'PARK_RECIPE' if min(gain)<FLOOR else 'PLAN_ONLY', 'worlds':len(rows),
            'variants':variants, 'unrepresentable':missing, 'accuracy':accuracy, 'gain':gain,
            'primary':min(gain), 'family':per_family, 'leave_one_family_out':loo,
            'normal_lower_diagnostic':[gain[i]-Z*math.sqrt(cov_mean[i]) for i in range(2)],
            'balanced_world_covariance':cov_world}


def power_plan(report, sizes=(96, 192, 384, 800, 1200), alternative=(.10,.10), draws=10000, seed=151):
    """Gaussian paired design sensitivity, not confirmation or sample-size release."""
    if report['status'] != 'PLAN_ONLY':
        return []
    va,vb,c = report['balanced_world_covariance']
    rho = max(-1., min(1., c/math.sqrt(va*vb))) if va*vb else 0.
    f = len(report['family'])
    rng = random.Random(seed)
    normals = [(rng.gauss(0,1),rng.gauss(0,1)) for _ in range(draws)]
    result = []
    for size in sizes:
        n = f * math.ceil(size/f)
        sa,sb = math.sqrt(va/n),math.sqrt(vb/n)
        wins = sum(alternative[0]+sa*x-Z*sa>FLOOR and
                   alternative[1]+sb*(rho*x+math.sqrt(1-rho*rho)*y)-Z*sb>FLOOR
                   for x,y in normals)
        result.append({'worlds':n,'joint_power_approx':wins/draws})
    return result


def fixture():
    """Artificial receipt generator. Never a native result or held-out panel."""
    rows=[]
    for family in ('add_fixture','xor_fixture'):
        for i in range(48):
            world={'family':family,'fixture_nonce':i}
            target=i%8
            vs=[]
            for v in range(2):
                right={'bpd':i%12<9,'svd':i%12<7,'affine':(i+v)%12<8}
                vs.append({'id':str(v),'target':target,'target_token_id':target,
                           'predictions':{a:{'token_id':target if right[a] else (target+1)%8,
                                             'value':target if right[a] else (target+1)%8} for a in ARMS}})
            rows.append({'stage':'pilot','visit':29,'position':'last_prompt','world':world,
                         'world_id':root_id(world),'family':family,'variants':vs})
    return rows


class ReferenceTests(unittest.TestCase):
    def test_fixture(self):
        r=score(fixture(),96)
        self.assertEqual(r['worlds'],96)
        self.assertEqual(r['variants'],192)
        self.assertAlmostEqual(r['primary'],1/12)
        self.assertEqual(r['status'],'PLAN_ONLY')
        self.assertEqual(power_plan(r),power_plan(r))

    def test_duplicate_and_count(self):
        rows=fixture()
        with self.assertRaises(ValueError): score(rows+[rows[0]])
        with self.assertRaises(ValueError): score(rows,97)
        with self.assertRaises(ValueError): check_splits({'fit':[rows[0]['world']], 'pilot':[rows[0]['world']]})

    def test_missing_and_sham(self):
        rows=fixture()
        rows[0]['variants'][0]['target_token_id']=None
        self.assertEqual(score(rows)['unrepresentable'],1)
        for row in rows:
            for v in row['variants']:
                v['predictions']['bpd']=v['predictions']['affine']
        self.assertEqual(score(rows)['status'],'PARK_RECIPE')
        self.assertEqual(power_plan(score(rows)),[])

    def test_interchange(self):
        self.assertEqual(interchange(46,[('add',3)],100),49)
        self.assertEqual(interchange(2,[('xor',3),('add',7)]),0)

    def test_site_and_scope(self):
        rows=fixture()
        rows[0]['visit']=28
        with self.assertRaises(ValueError): score(rows)
        rows[0]['visit']=29
        rows[0]['stage']='confirmation'
        with self.assertRaises(ValueError): score(rows)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-jsonl')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        unittest.main(argv=['reference'],verbosity=2)
    elif args.pilot_jsonl:
        with open(args.pilot_jsonl,encoding='utf-8') as handle:
            rows=[json.loads(line) for line in handle if line.strip()]
        report=score(rows,96)
        print(json.dumps({'pilot':report,'design_sensitivity':power_plan(report)},indent=2))
    else:
        report=score(fixture(),96)
        print(json.dumps({'scope':'SYNTHETIC_FIXTURE_ONLY','pilot':report,
                          'design_sensitivity':power_plan(report)},indent=2))
