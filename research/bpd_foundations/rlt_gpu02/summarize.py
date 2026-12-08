"""Summarize the registered contrasts and compare independent GPU-02 receipts."""

import argparse
import json
from pathlib import Path

import numpy as np

from .audit import LEARNED, audit, margin


CONTRASTS = {
    'primary_margin_repeat_minus_ce_repeat': ('margin_repeat', 'ce_repeat'),
    'margin_schedule': ('margin_repeat', 'margin_once'),
    'ce_schedule': ('ce_repeat', 'ce_once'),
    'margin_once_minus_ce_once': ('margin_once', 'ce_once'),
    'privileged_schedule': ('priv_repeat', 'priv_once'),
    'privileged_repeat_headroom': ('priv_repeat', 'margin_repeat'),
    'privileged_once_headroom': ('priv_once', 'margin_once'),
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def receipt(path, partial=False):
    if not partial:
        return read_json(path / 'receipt.json')
    rows = [read_json(entry) for entry in sorted(path.glob('root-*.json'))]
    return dict(scope='partial development', roots=[row['root'] for row in rows],
                raw_sha256={f"raw-{row['root']['seed']}.npz": row['raw_sha256'] for row in rows})


def effects(values):
    values = np.asarray(values)
    rng = np.random.default_rng(1261800)
    means = rng.choice(values, size=(50000, len(values)), replace=True).mean(axis=1)
    return dict(mean=float(values.mean()), root_bootstrap95=np.quantile(means, [.025, .975]).tolist(),
                positive_roots=int((values > 0).sum()), negative_roots=int((values < 0).sum()),
                tied_roots=int((values == 0).sum()), root_effects=values.tolist())


def paired(bits, a, b):
    first, second = (np.stack(bits[name]) for name in (a, b))
    gains = (first & ~second).sum(axis=1)
    losses = (~first & second).sum(axis=1)
    return dict(effects((gains-losses)/first.shape[1]), paired_gain=int(gains.sum()),
                paired_loss=int(losses.sum()))


def mean_scores(rows, recipients, margins):
    totals = {key: np.sum([row[key] for row in rows], axis=0).tolist() for key in rows[0]
              if key not in ('mean_min_margin', 'certificate')}
    n = len(rows)*recipients
    return dict(counts=totals, recipients=n,
                joint_reversible=totals['rev2']/n, positive_margin_rate=totals['positive_margin']/n,
                exact_zero_margin=int((margins == 0).sum()), min_margin_mean=float(margins.mean(dtype=np.float64)),
                min_margin_quantiles=np.quantile(margins, [0, .25, .5, .75, 1]).tolist(),
                zero_hinge_rate=totals['zero_hinge']/n, complete_length_two=totals['full2']/n,
                all_six_reversible=totals['rev_all']/n, complete_signature=totals['full']/n,
                gross_reset_corruption=totals['reset_corrupted']/(n*14), reset_correct=totals['reset']/(n*14))


def compare_replay(run, replay):
    left, right = [receipt(path) for path in (run, replay)]
    assert [r['seed'] for r in left['roots']] == [r['seed'] for r in right['roots']]
    differences = []
    for a, b in zip(left['roots'], right['roots']):
        name = f"raw-{a['seed']}.npz"
        same_raw = left['raw_sha256'][name] == right['raw_sha256'][name]
        for root in (a, b):
            for fit in root['fits'].values():
                fit.pop('seconds', None)
        if same_raw and a == b:
            continue
        with np.load(run / name, allow_pickle=False) as raw_a, np.load(replay / name, allow_pickle=False) as raw_b:
            assert set(raw_a.files) == set(raw_b.files)
            arrays = {}
            for key in raw_a.files:
                x, y = raw_a[key], raw_b[key]
                if not np.array_equal(x, y):
                    arrays[key] = dict(changed=int(np.count_nonzero(x != y)),
                                       max_abs=float(np.abs(x.astype(float)-y.astype(float)).max()))
        differences.append(dict(seed=a['seed'], same_raw_hash=same_raw, same_non_timing_metadata=(a == b),
                                arrays=arrays))
    return dict(exact=not differences, differences=differences, independent_audit=audit(replay))


def summarize(path, partial=False, replay=None):
    independent_audit = audit(path, partial)
    rec = receipt(path, partial)
    roots = rec['roots']
    keys = roots[0]['arms']
    held_margins = {name: [] for name in keys}
    fit_margins = {name: [] for name in LEARNED}
    bits = {name: [] for name in keys}
    for root in roots:
        with np.load(path / f"raw-{root['seed']}.npz", allow_pickle=False) as raw:
            target = raw['counterfactual']
            rev2 = (raw['gold'] != target).any(axis=0)
            rev2[:4] = False
            for name in keys:
                logits = raw[name+'_logits']
                held_margins[name].append(margin(logits, target, rev2))
                bits[name].append((logits.argmax(-1) == target)[:, rev2].all(axis=1))
            train_target = raw['train_cf']
            for name in LEARNED:
                fit_margins[name].append(margin(raw[name+'_train_logits'], train_target, rev2))

    arms = {name: mean_scores([root['arms'][name] for root in roots], 128, np.concatenate(held_margins[name]))
            for name in keys}
    training = {}
    for name in LEARNED:
        fit = [root['fits'][name] for root in roots]
        row = mean_scores([record['train'] for record in fit], 40, np.concatenate(fit_margins[name]))
        row.update(ce=float(np.mean([record['ce'] for record in fit])),
                   margin_loss=float(np.mean([record['margin_loss'] for record in fit])),
                   fit_seconds=sum(record['seconds'] for record in fit),
                   held_minus_fit_joint=arms[name]['joint_reversible']-row['joint_reversible'],
                   held_minus_fit_mean_margin=arms[name]['min_margin_mean']-row['min_margin_mean'])
        training[name] = row

    contrasts = {name: paired(bits, a, b) for name, (a, b) in CONTRASTS.items()}
    primary = contrasts['primary_margin_repeat_minus_ce_repeat']
    assert primary['root_effects'] == [r['primary'] for r in roots]
    assert primary['paired_gain'] == sum(r['paired_gain'] for r in roots)
    assert primary['paired_loss'] == sum(r['paired_loss'] for r in roots)
    contrasts['objective_by_schedule'] = effects(np.array(primary['root_effects'])
                                                - contrasts['margin_once_minus_ce_once']['root_effects'])
    candidate = arms['margin_repeat']
    sham_mean = float(np.mean([arms[f'sham{i}']['joint_reversible'] for i in range(4)]))
    comparator_rates = {name: arms[name]['joint_reversible'] for name in ('wrong_margin_repeat', 'scalar', 'fixed')}
    comparator_rates['mean_matched_sham'] = sham_mean
    gates = dict(completed_registered_cohort=rec['scope'] == 'fresh development',
                 primary_at_least_10pp=primary['mean'] >= .10,
                 beats_controls={name: candidate['joint_reversible'] > rate for name, rate in comparator_rates.items()},
                 full2_at_least_ce_repeat=candidate['complete_length_two'] >= arms['ce_repeat']['complete_length_two'],
                 gross_reset_corruption_at_most_5pp=candidate['gross_reset_corruption'] <= .05)
    product = dict(scope=rec['scope'], independent_audit=independent_audit, contrasts=contrasts, held=arms,
                   training=training, gates=gates,
                   max_observed_matched_sham=max(abs(sham) for root in roots for sham in root['shams']))
    if replay is not None:
        product['replay'] = compare_replay(path, replay)
    return product


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--partial', action='store_true')
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    summary = json.dumps(summarize(args.run, args.partial, args.replay), indent=2)+'\n'
    if args.out:
        args.out.write_text(summary, encoding='utf-8')
    else:
        print(summary, end='')


if __name__ == '__main__':
    main()
