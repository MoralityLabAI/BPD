"""HC-BPD-03A: CPU-only, synthetic ground-truth mechanism discrimination."""
import argparse
import json
import math
import random
from collections import Counter, defaultdict
from statistics import mean

LABELS = ('contraction', 'rotation', 'head_shift', 'selective_repair',
          'anisotropic', 'mixed')
HORIZONS = (1, 2, 4)
DOSES = (.01, .05, .10)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def scale(x, k):
    return [a*k for a in x]


def add(x, y):
    return [a+b for a, b in zip(x, y, strict=True)]


def sub(x, y):
    return add(x, scale(y, -1))


def norm(x):
    return math.sqrt(dot(x, x))


def unit(x):
    return scale(x, 1/norm(x))


def basis(rng, n):
    u = unit([rng.gauss(0, 1) for _ in range(n)])
    z = [rng.gauss(0, 1) for _ in range(n)]
    return u, unit(sub(z, scale(u, dot(u, z))))


def observe(seed, label, n=16, noise=.002):
    """Paired state differences; random coordinates and context polarity per root."""
    rng = random.Random(seed)
    u, v = basis(rng, n)
    polarity = rng.choice((-1, 1))
    u = scale(u, polarity)  # +u appropriate, -u inappropriate in this context
    origin = [rng.gauss(0, .5) for _ in range(n)]
    drift = [rng.gauss(0, .1) for _ in range(n)]
    alpha = rng.uniform(.15, .40)
    theta = rng.uniform(math.radians(80), math.radians(100))
    if label == 'mixed':
        alpha = rng.uniform(.62, .78)
        theta = rng.uniform(.8, 1.2)

    def step(z, t):
        x = sub(z, add(origin, scale(drift, t)))
        a, b = dot(x, u), dot(x, v)
        if label == 'contraction':
            y = scale(x, alpha)
        elif label in ('rotation', 'mixed'):
            c, s = math.cos(theta), math.sin(theta)
            y = add(x, add(scale(u, c*a-s*b-a), scale(v, s*a+c*b-b)))
            if label == 'mixed':
                y = scale(y, alpha)
        elif label == 'selective_repair':
            y = add(x, scale(u, (alpha-1)*min(0, a)))
        elif label == 'anisotropic':
            y = add(x, scale(u, (alpha-1)*a))
        else:
            y = x
        return add(add(origin, scale(drift, t+1)), y)

    rows = []
    for dose in DOSES:
        for direction, vec in (('good', u), ('bad', scale(u, -1)),
                               ('control+', v), ('control-', scale(v, -1))):
            clean, edited = origin[:], add(origin, scale(vec, dose))
            for h in range(1, max(HORIZONS)+1):
                clean, edited = step(clean, h-1), step(edited, h-1)
                if h not in HORIZONS:
                    continue
                d = sub(edited, clean)
                # Observation noise scales with the write; state transition is exact.
                d = add(d, [rng.gauss(0, noise*dose/math.sqrt(n)) for _ in range(n)])
                w = v if label == 'head_shift' else u
                rows.append(dict(dose=dose, direction=direction, h=h,
                                 survival=norm(d)/dose,
                                 cosine=dot(d, vec)/max(norm(d), 1e-15),
                                 head=dot(w, d)/dose,
                                 lyapunov=math.log(max(norm(d)/dose, 1e-15))/h))
    return rows


def diagnose(rows):
    """Frozen single-pass thresholds; never reads the ground-truth label."""
    first = [r for r in rows if r['h'] == 1]
    by = {k: [r for r in first if r['direction'] == k]
          for k in ('good', 'bad', 'control+', 'control-')}
    good, bad, cp, cm = (mean(r['survival'] for r in by[k]) for k in by)
    control = (cp+cm)/2
    cosine = mean(abs(r['cosine']) for r in by['good']+by['bad'])
    margin = mean(abs(r['head']) for r in by['good']+by['bad'])
    if max(good, bad, cp, cm) < .50:
        label = 'contraction'
    elif good > .85 and bad < .50 and control > .85:
        label = 'selective_repair'
    elif max(good, bad) < .50 and control > .85:
        label = 'anisotropic'
    elif min(good, bad, cp, cm) > .85 and margin < .30:
        if cosine < .30:
            label = 'rotation'
        elif cosine > .85:
            label = 'head_shift'
        else:
            label = 'abstain'
    else:
        label = 'abstain'
    return label, dict(good=good, bad=bad, control=control,
                       cosine=cosine, head=margin)


def campaign(roots=64, noise=.002):
    """One held-out seed block per root; all six matched worlds per block."""
    if roots < 1 or not 0 <= noise <= .25:
        raise ValueError('invalid campaign arguments')
    confusion = defaultdict(Counter)
    metrics = defaultdict(list)
    horizon = defaultdict(list)
    for i in range(roots):
        seed = 19003000+i
        for label in LABELS:
            rows = observe(seed, label, noise=noise)
            pred, m = diagnose(rows)
            confusion[label][pred] += 1
            metrics[label].append(m)
            for r in rows:
                if r['direction'] == 'bad':
                    horizon[label, r['h']].append(r['survival'])
    expected = {k: k for k in LABELS if k != 'mixed'} | {'mixed': 'abstain'}
    correct = sum(confusion[k][expected[k]] for k in LABELS)
    # Head-only baseline: any low margin is called contraction.
    head_only = sum(sum((m['head'] < .5) == (k == 'contraction') for m in metrics[k])
                    for k in LABELS)
    return dict(roots=roots, worlds=roots*len(LABELS), noise=noise,
                correct_or_abstained=correct,
                confusion={k: dict(confusion[k]) for k in LABELS},
                head_only_contraction_binary_correct=head_only,
                means={k: {f: mean(m[f] for m in metrics[k]) for f in metrics[k][0]}
                       for k in LABELS},
                bad_survival={k: {str(h): mean(horizon[k,h]) for h in HORIZONS}
                              for k in LABELS})


def selftest():
    for noise in (0, .002, .05):
        out = campaign(64, noise)
        assert out['correct_or_abstained'] == out['worlds'], out['confusion']
    u, v = basis(random.Random(1), 16)
    assert abs(dot(u, v)) < 1e-12
    assert abs(norm(u)-1) < 1e-12
    assert observe(42, 'rotation') == observe(42, 'rotation')
    print('HC-BPD-03A self-test passed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roots', type=int, default=64)
    p.add_argument('--noise', type=float, default=.002)
    p.add_argument('--selftest', action='store_true')
    args = p.parse_args()
    if args.selftest:
        selftest()
    else:
        print(json.dumps(campaign(args.roots, args.noise), indent=2, sort_keys=True))
