import hashlib
import json
import math
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch


WORK = Path('work/t03-replay')
OUT = Path('outputs/tournament/t03')
ENTRANTS = ('v1', 'v2', 'v2b', 'v2c')
PRIVILEGED = ('full_rank', 'native_jvp')


def read(archive, member):
    return json.loads(archive.read(member))


def digest_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def best(scores, arms):
    arm = min(arms, key=scores.__getitem__)
    return {'arm': arm, 'mse': scores[arm]}


def rankings(scores):
    controls = [arm for arm in scores if arm not in ENTRANTS]
    return {
        'lowest_primary_mse': best(scores, ENTRANTS),
        'lowest_control_mse': best(scores, controls),
        'lowest_non_privileged_control_mse': best(
            scores, [arm for arm in controls if arm not in PRIVILEGED]
        ),
    }


def reconcile_root(archive, index, registration):
    prefix = f'root-{index}/'
    snapshot = read(archive, prefix + 'summary.json')
    predictions = read(archive, prefix + 'predictions.json')
    targets = read(archive, prefix + 'targets.json')
    keys = predictions['keys']
    assert keys == targets['keys']
    assert set(predictions['predictions']) == set(registration['arms'])
    assert len(keys) == 160
    assert len({key[1] for key in keys}) == 8
    assert len({key[2] for key in keys}) == 4
    assert len({tuple(key[1:]) for key in keys}) == 160
    assert sorted({key[3] for key in keys}) == registration['config']['evaluation_horizons']
    assert index == int(snapshot['root'].rsplit('/', 1)[1])
    assert snapshot['phase'] == ('calibration' if index < 2 else 'comparison')
    scores = {}
    for arm in registration['arms']:
        values = predictions['predictions'][arm]
        errors = predictions['failures'][arm]
        assert len(values) == len(errors) == len(targets['target_effect']) == len(keys)
        failures = []
        losses = []
        for key, value, error, target in zip(keys, values, errors, targets['target_effect'], strict=True):
            if value is None:
                assert error
                failures.append({'key': key, 'error': error})
                losses.append(4.0)
            else:
                assert error is None
                assert len(value) == len(target)
                assert all(math.isfinite(x) and -1 <= x <= 1 for x in value)
                losses.append(math.fsum((x-y)**2 for x, y in zip(value, target, strict=True)) / len(target))
        mse = math.fsum(losses) / len(keys)
        assert np.allclose(losses, targets['losses'][arm], rtol=0, atol=1e-15)
        assert math.isclose(mse, snapshot['mean_loss'][arm], rel_tol=0, abs_tol=1e-15)
        assert len(failures) == snapshot['failed_rows'][arm]
        sections = {}
        for field, position in (('action', 2), ('horizon', 3)):
            sections[field] = {}
            for identifier in sorted({key[position] for key in keys}):
                subset = [loss for key, loss in zip(keys, losses, strict=True) if key[position] == identifier]
                subset_mse = math.fsum(subset) / len(subset)
                assert math.isclose(subset_mse, snapshot[f'{field}_loss'][arm][str(identifier)], rel_tol=0, abs_tol=1e-15)
                sections[field][str(identifier)] = {'rows': len(subset), 'mse': subset_mse}
        scores[arm] = {
            'mse': mse, 'rows': len(keys), 'measured_rows': len(keys) - len(failures),
            'failed_rows': len(failures), 'row_errors': failures, **sections,
        }
    return {
        **{name: snapshot[name] for name in (
            'root', 'phase', 'seed', 'competence', 'fit_failures',
            'prediction_commitment_sha256', 'teacher_sha256',
        )},
        'target_sha256': hashlib.sha256(archive.read(prefix + 'targets.json')).hexdigest(),
        'arms': scores,
        **rankings({arm: entry['mse'] for arm, entry in scores.items()}),
    }


def main():
    registered = json.loads((WORK / 'registered.json').read_bytes())
    official = json.loads((OUT / 'official-audit.json').read_bytes())
    gyms = {}
    for artifact in registered['artifacts']:
        path = WORK / (artifact['name'] + '.zip')
        digest = digest_file(path)
        assert artifact['digest'] == f'sha256:{digest}'
        assert path.stat().st_size == artifact['size_in_bytes']
        with ZipFile(path) as archive:
            registration = read(archive, 'registration.json')
            comparison = read(archive, 'comparison.json')
            task = registration['task']
            assert official[task]['sha256'] == digest
            assert official[task]['summary'] == comparison
            named_sources = {Path(name).name: sha for name, sha in registration['source_sha256'].items()}
            assert all(digest_file(WORK / 'source' / name) == sha for name, sha in named_sources.items())
            assert registration['evidence_class'] == 'native_development_pilot'
            assert not registration['confirmation']
            roots = [reconcile_root(archive, index, registration) for index in range(registration['roots'])]
        paired = [root for root in roots if root['phase'] == 'comparison']
        means = {
            arm: math.fsum(root['arms'][arm]['mse'] for root in paired) / len(paired)
            for arm in registration['arms']
        }
        for arm, mse in means.items():
            assert math.isclose(mse, comparison['mean_loss'][arm], rel_tol=0, abs_tol=1e-15)
        gyms[task] = {
            'artifact': artifact,
            'registration': registration,
            'registered_sources_verified': named_sources,
            'comparison_mean_loss': means,
            **rankings(means),
            'roots': roots,
        }
    assert len(gyms) == len(official) == 6
    arm_rows = [arm for gym in gyms.values() for root in gym['roots'] for arm in root['arms'].values()]
    failures = sum(arm['failed_rows'] for arm in arm_rows)
    rows = sum(arm['rows'] for arm in arm_rows)
    assert rows == 49920
    assert failures == sum(item['failed_rows'] for item in official.values())
    receipt = {
        'evidence_class': 'offline replay of frozen native_development_pilot outputs',
        'source': {
            'pr': 'https://github.com/MoralityLabAI/BPD/pull/249',
            'audit_head': '5cf6e599e321166e84e2aaf7375bf1defb0d2255',
            'audit_git_blob': '2694f803f89144bfc0c51bc2b0a942f0e1833587',
            'audit_sha256': digest_file(WORK / 'audit_bpd_t03.py'),
            'workflow_run': registered['run_id'],
            'native_source_commit': registered['source_commit'],
        },
        'replay_versions': {'python': sys.version.split()[0], 'numpy': np.__version__, 'torch': str(torch.__version__)},
        'totals': {'gyms': len(gyms), 'roots': 24, 'calibration_roots': 12, 'comparison_roots': 12,
                   'arms': 13, 'rows': rows, 'comparison_rows': 24960, 'primary_comparison_rows': 7680,
                   'failed_rows': failures, 'official_checks': sum(item['checks'] for item in official.values())},
        'registered_missing_row_mse': 4,
        'coverage_note': 'Random basis and matched random-direction signed edits were supplied. No standalone shuffled-prediction control was registered.',
        'gyms': gyms,
    }
    (OUT / 'root-arm-replay.json').write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    print(receipt['totals'])
    for task, gym in sorted(gyms.items()):
        print(task, gym['lowest_primary_mse'], gym['lowest_control_mse'], gym['lowest_non_privileged_control_mse'])


if __name__ == '__main__':
    main()
