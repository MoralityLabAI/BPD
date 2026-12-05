import hashlib
import json
from collections import Counter
from pathlib import Path


WORK = Path('work/slt-replay')
OUT = Path('outputs/tournament/slt/catloop-dev-replay.json')
PIN = '2b7c1d6cf1e9c7cf20e54760d30a9eddefc1b381'
MANIFEST_BLOB = 'd52d34c1e3e567272b6f9f5b4408278463d6d1f5'
PILOT_BLOB = 'd4b41a10882f1fb0a2a019c078f0e8aaad8dc144'


def git_blob(content):
    return hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest()


def recount():
    manifest_bytes = (WORK / 'manifest.json').read_bytes()
    pilot_bytes = (WORK / 'pilot.json').read_bytes()
    assert git_blob(manifest_bytes) == MANIFEST_BLOB
    assert git_blob(pilot_bytes) == PILOT_BLOB
    manifest = json.loads(manifest_bytes)
    pilot_digest = hashlib.sha256(pilot_bytes).hexdigest()
    source_digest = hashlib.sha256((WORK / 'continual.py').read_bytes()).hexdigest()
    assert pilot_digest == manifest['artifacts_sha256']['pilot/pilot.json']
    assert source_digest == manifest['source_sha256']['continual.py']
    pilot = json.loads(pilot_bytes)
    assert pilot['evidence_class'] == 'public_synthetic_development_pilot'
    assert pilot['model_calls'] == 0 and not pilot['baby_goblin_checkpoint_trained']
    cases = pilot['count_per_split']
    assert cases == 100
    seeds = (7, 19, 43, 67, 97)
    fixed = 'fixed_uniform'
    guided = 'development_guided'
    assert {(record['seed'], record['arm']) for record in pilot['results']} == {
        (seed, arm) for seed in seeds for arm in (fixed, guided)
    }
    assert len(pilot['results']) == len(seeds) * 2
    trials = {}
    for record in pilot['results']:
        assert record['parameters'] == 50
        assert record['updates'] == pilot['parameter_updates_per_arm'] == 30
        assert record['training_examples'] == pilot['training_examples_per_arm'] == 300
        outcomes = record['after_dev']['outcomes']
        assert len(outcomes) == len({row['root_id'] for row in outcomes}) == cases
        assert all(row['root_id'].startswith('catloop:dev:') and type(row['passed']) is bool for row in outcomes)
        assert sum(row['passed'] for row in outcomes) / cases == record['after_dev']['success_rate']
        trials[(record['seed'], record['arm'])] = {row['root_id']: row for row in outcomes}
    paired = []
    for seed in seeds:
        controls, contenders = trials[(seed, fixed)], trials[(seed, guided)]
        assert controls.keys() == contenders.keys() == trials[(seeds[0], fixed)].keys()
        paired_rows = []
        outcome_table = Counter()
        for root in sorted(controls):
            case_fixed, case_guided = controls[root], contenders[root]
            assert case_fixed['family'] == case_guided['family']
            a, b = case_fixed['passed'], case_guided['passed']
            label = {(True, True): 'both_pass', (True, False): 'fixed_only',
                     (False, True): 'guided_only', (False, False): 'both_fail'}[a, b]
            outcome_table[label] += 1
            paired_rows.append({'root_id': root, 'family': case_fixed['family'], fixed: a, guided: b})
        paired.append({'seed': seed, 'roots_per_arm': cases,
                       'fixed_correct': outcome_table['both_pass'] + outcome_table['fixed_only'],
                       'guided_correct': outcome_table['both_pass'] + outcome_table['guided_only'],
                       'paired_counts': {key: outcome_table[key] for key in ('both_pass', 'fixed_only', 'guided_only', 'both_fail')},
                       'guided_minus_fixed_pp': 100 * (outcome_table['guided_only'] - outcome_table['fixed_only']) / cases,
                       'paired_outcomes': paired_rows})
    result = {
        'source_commit': PIN,
        'sources': {'manifest_git_blob': MANIFEST_BLOB, 'pilot_git_blob': PILOT_BLOB,
                    'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
                    'pilot_sha256': pilot_digest, 'continual_source_sha256': source_digest},
        'evidence_class': pilot['evidence_class'],
        'split': 'dev',
        'comparison': 'development-guided versus fixed cycling of public synthetic rewrite families',
        'selection_exposure': 'The development panel informs acquisition. The recount is descriptive.',
        'seed_pairs': len(seeds), 'same_unique_fixtures_across_all_seeds': cases,
        'scored_arm_rows': len(seeds) * 2 * cases, 'missing_arm_rows': 0,
        'mean_guided_minus_fixed_pp': sum(p['guided_minus_fixed_pp'] for p in paired) / len(paired),
        'seed_comparisons': paired,
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print([(p['seed'], p['fixed_correct'], p['guided_correct'], p['guided_minus_fixed_pp']) for p in paired])


if __name__ == '__main__':
    recount()
