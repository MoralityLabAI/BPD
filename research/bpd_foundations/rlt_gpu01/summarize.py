"""Reconcile Dory raw receipts and compute summaries over independent roots."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.bpd_foundations.rlt01.audit import expected
from .audit import audit, read_partial


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def paired(roots):
    effects = np.array([record['primary'] for record in roots])
    generator = np.random.default_rng(1261500)
    draws = generator.choice(effects, (50000, len(roots)), replace=True).mean(1)
    return dict(mean=float(effects.mean()), bootstrap95=np.quantile(draws, [.025, .975]).tolist(),
                gains=sum(root['paired_gain'] for root in roots), losses=sum(root['paired_loss'] for root in roots),
                root_positive=int((effects > 0).sum()), root_negative=int((effects < 0).sum()),
                root_tied=int((effects == 0).sum()), root_effects=effects.tolist())


def mean_fields(rows):
    return {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in rows[0]
            if key != 'certificate'}


def loss_evidence(path, roots):
    for root in roots:
        with np.load(path / f"raw-{root['seed']}.npz", allow_pickle=False) as raw:
            for key, shape in [('once', (96, 2)), ('repeat', (96, 2)), ('fixed', (96,)),
                               ('privileged', (4, 96, 128))]:
                trace = raw[key+'_train_loss']
                assert trace.shape == shape and np.isfinite(trace).all(), (root['seed'], key)


def replay_comparison(path, replay):
    first, second = [read_json(root / 'receipt.json') for root in (path, replay)]
    assert len(first['roots']) == len(second['roots']) == 12
    assert [row['seed'] for row in first['roots']] == [row['seed'] for row in second['roots']]
    changed_roots = []
    for a, b in zip(first['roots'], second['roots']):
        name = f"raw-{a['seed']}.npz"
        same_raw = first['raw_sha256'][name] == second['raw_sha256'][name]
        for row in (a, b):
            for fit in row['fits'].values():
                del fit['seconds']
        if not same_raw or a != b:
            with np.load(path / name, allow_pickle=False) as x, np.load(replay / name, allow_pickle=False) as y:
                assert set(x.files) == set(y.files)
                differences = {key: dict(changed=int(np.count_nonzero(x[key] != y[key])),
                                         max_abs=float(np.max(np.abs(x[key].astype(float)-y[key]))))
                               for key in x.files if not np.array_equal(x[key], y[key])}
            changed_roots.append(dict(seed=a['seed'], same_raw=same_raw, same_metadata=(a == b), arrays=differences))
    return dict(exact=not changed_roots, roots=12, differences=changed_roots, independent_audit=audit(replay))


def summarize_primary(path, output, replay, partial=False):
    receipt = read_partial(path) if partial else read_json(path / 'receipt.json')
    roots = receipt['roots']
    audited = audit(path, partial)
    loss_evidence(path, roots)
    arms = {key: mean_fields([root['arms'][key] for root in roots]) for key in roots[0]['arms']}
    arm_fit = {key: dict(steps=96, seconds=sum(root['fits'][key]['seconds'] for root in roots),
                         mean_joint_loss=float(np.mean([root['fits'][key]['joint_loss'] for root in roots])),
                         train=mean_fields([root['fits'][key]['train'] for root in roots]))
               for key in roots[0]['fits']}
    repeat = arms['repeat']
    controls = {k: repeat['rev2'] > arms[k]['rev2'] for k in ('scalar', 'fixed', 'wrong_repeat')}
    controls['mean_sham'] = bool(repeat['rev2'] > np.mean([arms[f'sham{j}']['rev2'] for j in range(4)]))
    contrasts = paired(roots)
    if partial:
        pilot = dict(schema_version=1, experiment_id='BPD-RLT-GPU-01-partial-prefix',
                     independent_unit='independently fitted model/symbol root in one unary algebra',
                     alpha='0.05', scientific_min_effect='0.10', target_effect='0.20',
                     measurement_resolution='1/128', sham_quantile='0.95', sham_confidence='0.95',
                     planned_comparisons=1, confirm_units_planned=64, pilot_from_development_only=True,
                     heldout_sealed=False, units_independent=True,
                     pilot=[dict(unit_id=str(r['seed']), paired_effect=str(r['primary']),
                                 sham_effects=list(map(str, r['shams']))) for r in roots])
        (output / 'pilot-partial-all-shams.json').write_text(json.dumps(pilot, indent=2)+'\n', encoding='utf-8')
    else:
        pilot = read_json(path / 'pilot.json')
    for root, row in zip(roots, pilot['pilot']):
        assert row['unit_id'] == str(root['seed']) and list(map(float, row['sham_effects'])) == root['shams']
        row['sham_effects'] = row['sham_effects'][4:]
    (output / 'pilot-matched.json').write_text(json.dumps(pilot, indent=2)+'\n', encoding='utf-8')
    summary = dict(complete_registered_development=not partial, independent_audit=audited,
                   primary=contrasts, mean_counts_by_arm=arms, fits=arm_fit,
                   max_absolute_matched_sham=max(abs(sham) for root in roots for sham in root['shams'][4:]),
                   advance=dict(primary_at_least_10pp=contrasts['mean'] >= .10, repeat_beats=controls,
                                repeat_full2_at_least_once=repeat['full2'] >= arms['once']['full2'],
                                repeat_gross_reset_corruption_at_most_5pp=repeat['reset_corrupted']/(128*14) <= .05))
    if not partial:
        summary['run_segment_held_endpoints_per_second'] = (len(roots)-receipt.get('carried_roots',0))*13*128*20/receipt['wall_seconds']
    if replay is not None:
        summary['replay'] = replay_comparison(path, replay)
    return summary


def audit_prime(path):
    receipt = read_json(path / 'receipt.json')
    smoke = receipt['mode'] == 'smoke'
    roots = receipt['roots']
    assert [root['seed'] for root in roots] == ([1261699] if smoke else list(range(1261601, 1261613)))
    geometry = 0.
    for root in roots:
        filename = path / f"raw-{root['seed']}.npz"
        assert hashlib.sha256(filename.read_bytes()).hexdigest() == root['raw_sha256']
        with np.load(filename, allow_pickle=False) as raw:
            gold = expected(raw['state'], raw['tokens'])
            target = expected(raw['state'], raw['tokens'], True)
            assert np.array_equal(gold, raw['gold']) and np.array_equal(target, raw['counterfactual'])
            resets = np.all(gold == target, axis=0)
            reversible = ~resets
            reversible2 = reversible.copy()
            reversible2[:4] = False
            clean = raw['clean_logits'].argmax(-1) == gold
            hits = {}
            for name, arm in root['arms'].items():
                first, second, edited = (raw[name+'_'+k] for k in ('L0', 'L1', 'L1_edit'))
                norm = lambda x: np.linalg.norm(x, axis=-1)
                radius = norm(raw['L'])
                chord1, chord2 = norm(first-raw['L']), norm(edited-second)
                errors = [norm(first)-radius, norm(edited)-norm(second), chord1-radius/2,
                          chord2-np.tile(radius/2, (4, 1)), np.tile(chord1, (4, 1))+chord2-np.tile(radius, (4, 1))]
                geometry = max(geometry, *(float(np.abs(error).max()) for error in errors))
                assert geometry <= 1e-4 and arm['certificate']['h_equal'] and arm['certificate']['head'] == 0
                logits = raw[name+'_logits']
                assert logits.shape == (128, 20, 11) and np.isfinite(logits).all()
                predictions = logits.argmax(-1)
                hit, correct = predictions == target, predictions == gold
                hits[name] = hit[:, reversible2].all(1)
                counts = dict(ix=hit[:, :2].sum(), rev2=hits[name].sum(), rev_all=hit[:, reversible].all(1).sum(),
                              full2=hit[:, 4:].all(1).sum(), full=hit.all(1).sum(), reset=correct[:, resets].sum(),
                              reset_corrupted=(clean[:, resets] & ~correct[:, resets]).sum(),
                              reset_recovered=(~clean[:, resets] & correct[:, resets]).sum(), per_word=hit.sum(0).tolist())
                assert counts == arm['score']
                trace = raw[name+'_train_loss']
                assert trace.shape == ((2 if smoke else 96), 2) and np.isfinite(trace).all()
            assert root['paired_gain'] == (hits['muon'] & ~hits['adamw']).sum()
            assert root['paired_loss'] == (~hits['muon'] & hits['adamw']).sum()
            assert root['primary'] == hits['muon'].mean()-hits['adamw'].mean()
    return dict(roots=len(roots), endpoints=2*128*20*len(roots), max_path_geometry_error=geometry,
                contrast=paired(roots), mean_counts_by_arm={name: mean_fields([r['arms'][name]['score'] for r in roots])
                                                          for name in ('adamw', 'muon')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('primary', 'partial', 'prime'))
    parser.add_argument('run', type=Path)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    output = args.out.parent if args.out else args.run
    result = audit_prime(args.run) if args.kind == 'prime' else summarize_primary(
        args.run, output, args.replay, partial=args.kind == 'partial')
    data = json.dumps(result, indent=2)+'\n'
    if args.out:
        args.out.write_text(data, encoding='utf-8')
    else:
        print(data, end='')


if __name__ == '__main__':
    main()
