"""HC-BPD-03B: overlapping synthetic transport families, CPU-only.
Requires numpy and scikit-learn. Split seeds and rules fixed in this source.
"""
import argparse
import json
import math
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier

LABELS = ('contraction', 'rotation', 'head_shift', 'selective_repair',
          'anisotropic', 'null')
D = 12
DOSES = (.01, .05, .10)
ALPHA = .10
SPLITS = {'train': 31000, 'cal': 41000, 'test': 51000,
          'shift': 61000, 'mixed': 71000}


def unit(x):
    return x / np.linalg.norm(x)


def world(seed, label, shift=False):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(D, D)))
    u, v = q[:, 0], q[:, 1]
    # Imperfect target localization and unknown context polarity.
    angle = rng.uniform(.05, 1.0 if shift else .65)
    target = math.cos(angle)*u + math.sin(angle)*q[:, 2]
    if rng.random() < (.35 if shift else .15):
        target = -target
    controls = [unit(x - target*np.dot(target, x))
                for x in rng.normal(size=(4, D))]
    # Every family has weak background anisotropy, rotation and head drift.
    bg = q @ np.diag(rng.uniform(.86, 1.04, D)) @ q.T
    a = rng.uniform(.28, .98)
    theta = rng.uniform(.12, 1.55)
    phi = rng.uniform(.12, 1.55)
    bend = rng.uniform(.0, .35)
    head0 = unit(u + .20*q[:, 3])
    drift = rng.uniform(-.18, .18)
    head1 = unit(math.cos(drift)*head0 + math.sin(drift)*v)
    if label in ('head_shift', 'mixed'):
        head1 = unit(math.cos(phi)*head0 + math.sin(phi)*v)
    noise = rng.uniform(.015, .10 if not shift else .22)
    noise_axis = unit(rng.normal(size=D))

    def transform(x):
        y = bg @ x
        p, r = np.dot(y, u), np.dot(y, v)
        strength = a + (1-a)*bend*min(np.linalg.norm(y)/.10, 1)
        if label in ('contraction', 'mixed'):
            y = strength*y
        if label in ('rotation', 'mixed'):
            p, r = np.dot(y, u), np.dot(y, v)
            c, s = math.cos(theta), math.sin(theta)
            y = y + (c*p-s*r-p)*u + (s*p+c*r-r)*v
        if label == 'anisotropic':
            y = y + (strength-1)*p*u
        if label == 'selective_repair':
            y = y + (strength-1)*min(0., p)*u
        return y

    def observe(x):
        # Paired residual difference with correlated observation noise.
        eps = noise*np.linalg.norm(x)*(rng.normal(size=D)/math.sqrt(D)
                                       + .6*rng.normal()*noise_axis)
        return transform(x) + eps

    def head_probe(w, dirs):
        vals = dirs @ w + rng.normal(0, noise, len(dirs))
        return np.linalg.lstsq(dirs, vals, rcond=None)[0]

    # Fit local transport from random signed probes, independent of target writes.
    probes = np.array([unit(x) for x in rng.normal(size=(3*D, D))])
    small = .01
    responses = np.array([(observe(small*x)-observe(-small*x))/(2*small)
                          for x in probes])
    j = np.linalg.lstsq(probes, responses, rcond=None)[0].T
    sv = np.linalg.svd(j, compute_uv=False)
    # Fresh probe directions for readout sensitivity, without true head access.
    hp = np.array([unit(x) for x in rng.normal(size=(3*D, D))])
    h0, h1 = head_probe(head0, hp), head_probe(head1, hp)
    hc = float(np.dot(unit(h0), unit(h1)))
    # Independent held-out perturbations: no probe targets used for fitting.
    obs = []
    for dose in DOSES:
        plus, minus = observe(dose*target)/dose, observe(-dose*target)/dose
        ctr = [observe(dose*x)/dose for x in controls]
        obs.append([np.linalg.norm(plus), np.linalg.norm(minus),
                    np.mean([np.linalg.norm(x) for x in ctr]),
                    .5*(abs(np.dot(unit(plus), target))+abs(np.dot(unit(minus), target))),
                    .5*(abs(np.dot(head1, plus))+abs(np.dot(head1, minus))),
                    np.linalg.norm(plus+minus),
                    .5*(np.linalg.norm(plus-j@target)+np.linalg.norm(minus+j@target))])
    m = np.asarray(obs)
    good, bad, control, cosine, margin = m.mean(axis=0)[:5]
    baseline = 'abstain'
    if max(good, bad, control) < .50:
        baseline = 'contraction'
    elif good > .85 and bad < .50 and control > .85:
        baseline = 'selective_repair'
    elif max(good, bad) < .50 and control > .85:
        baseline = 'anisotropic'
    elif min(good, bad, control) > .85 and margin < .30:
        if cosine < .30:
            baseline = 'rotation'
        elif cosine > .85:
            baseline = 'head_shift'
    # Sign-invariant summaries accommodate unreliable context orientation.
    m[:, :2] = np.sort(m[:, :2], axis=1)
    features = np.r_[m.mean(axis=0), m[-1]-m[0], sv[0], sv[-1], np.mean(sv),
                     np.std(sv), np.linalg.norm(j-np.eye(D))/math.sqrt(D), hc]
    return features, [margin], baseline


def panel(split, n):
    labels = ('mixed',) if split == 'mixed' else LABELS
    x, h, b, y = [], [], [], []
    for k, label in enumerate(labels):
        for i in range(n):
            # Independent roots; no reuse between classes or splits.
            seed = SPLITS[split]*10000 + k*1000 + i
            f, m, pred = world(seed, label, shift=split == 'shift')
            x.append(f); h.append(m); b.append(pred); y.append(label)
    return np.asarray(x), np.asarray(h), np.asarray(b), np.asarray(y)


def stats(pred, sets, y):
    emit = pred != 'abstain'
    known = y != 'mixed'
    correct = pred == y
    per = {}
    for label in sorted(set(y)):
        idx = y == label
        per[label] = dict(n=int(idx.sum()), emitted=int((idx & emit).sum()),
                          correct=int((idx & correct).sum()))
    return dict(n=len(y), emitted=int(emit.sum()), correct=int(correct.sum()),
                wrong=int((emit & ~correct).sum()),
                set_covered=int(sum(label in s for label, s in zip(y, sets))) if sets is not None else None,
                per_label=per)


def fit(train, cal, panels, columns):
    model = RandomForestClassifier(n_estimators=180, min_samples_leaf=4,
                                   random_state=190031, n_jobs=1)
    model.fit(train[columns], train[3])
    p = model.predict_proba(cal[columns])
    classes = list(model.classes_)
    thresholds = {}
    for j, label in enumerate(classes):
        scores = sorted(1-p[cal[3] == label, j])
        rank = math.ceil((len(scores)+1)*(1-ALPHA))
        thresholds[label] = float(scores[rank-1]) if rank <= len(scores) else 1.
    out = {}
    for name, data in panels.items():
        p = model.predict_proba(data[columns])
        sets = [{label for j, label in enumerate(classes)
                 if 1-row[j] <= thresholds[label]} for row in p]
        pred = np.asarray([next(iter(s)) if len(s)==1 else 'abstain' for s in sets])
        out[name] = stats(pred, sets, data[3])
    return dict(thresholds=thresholds, panels=out)


def campaign(n=96):
    if not 16 <= n <= 999:
        raise ValueError('need 16..999 roots per family and split')
    train, cal = panel('train', n), panel('cal', n)
    panels = {k: panel(k, n) for k in ('test', 'shift', 'mixed')}
    return dict(roots_per_family=n, alpha=ALPHA,
                full=fit(train, cal, panels, 0), head_only=fit(train, cal, panels, 1),
                rule03a={k: stats(v[2], None, v[3]) for k, v in panels.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots', type=int, default=96)
    args = parser.parse_args()
    print(json.dumps(campaign(args.roots), indent=2, sort_keys=True, allow_nan=False))
