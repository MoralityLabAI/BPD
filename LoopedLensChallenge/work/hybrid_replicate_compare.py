"""Run the frozen hybrid scorer on the 72-prompt repeat and pair it with the split run."""
import json

import numpy as np

import hybrid_score as scorer
from bpd_dev_score import lines, pairs, sha


FIRST = scorer.OUT
REPEAT = FIRST / 'replicate'
INPUT = 'hybrid-ids.npz'
TRACKED = (INPUT, 'scores.json', 'paired.jsonl', 'readouts/L5.jsonl',
           'readouts/L6.jsonl', 'readouts/reference.jsonl')


def reports(base):
    return json.loads((base / 'scores.json').read_bytes()), lines(base / 'paired.jsonl')


def main():
    first_hashes = {name: sha(FIRST / name) for name in TRACKED}
    scorer.OUT = REPEAT
    scorer.main()
    assert first_hashes == {name: sha(FIRST / name) for name in TRACKED}

    first_summary, first_rows = reports(FIRST)
    repeat_summary, repeat_rows = reports(REPEAT)
    assert first_summary['scorer_sha256'] == repeat_summary['scorer_sha256']
    assert first_summary['scorer_helper_sha256'] == repeat_summary['scorer_helper_sha256']
    assert len(first_rows) == len(repeat_rows) == 72
    assert [(r['id'], r['family']) for r in first_rows] == [(r['id'], r['family']) for r in repeat_rows]
    assert all(a['statuses'][control] == b['statuses'][control]
               for a, b in zip(first_rows, repeat_rows, strict=True)
               for control in ('historical_coda', 'fresh_incumbent'))
    families = first_summary['families']
    outcome_pairs = {}
    for arm in scorer.MODEL_ARMS:
        before = [int(r['statuses'][arm] == 'pass') for r in first_rows]
        after = [int(r['statuses'][arm] == 'pass') for r in repeat_rows]
        outcome_pairs[arm] = {
            'first_passes': sum(before), 'repeat_passes': sum(after), 'repeat_vs_first': pairs(after, before),
            'families': {
                family: pairs([after[i] for i, r in enumerate(first_rows) if r['family'] == family],
                              [before[i] for i, r in enumerate(first_rows) if r['family'] == family])
                for family in families},
        }

    with np.load(FIRST / INPUT, allow_pickle=False) as first, np.load(REPEAT / INPUT, allow_pickle=False) as repeat:
        assert np.array_equal(first['ids'], repeat['ids']) and np.array_equal(first['visits'], repeat['visits'])
        for arm in scorer.MODEL_ARMS:
            exact = np.all(first[arm] == repeat[arm], axis=-1)
            same_set = np.all(np.sort(first[arm], axis=-1) == np.sort(repeat[arm], axis=-1), axis=-1)
            outcome_pairs[arm]['readout_comparison'] = {
                'all_ordered': int(exact.sum()), 'all_same_set': int(same_set.sum()),
                'by_visit': {str(visit): {'ordered': int(exact[:, i].sum()), 'same_set': int(same_set[:, i].sum())}
                             for i, visit in enumerate(first['visits'])},
            }
    comparison = {
        'conditions': {'first': 'three NDIF requests of 24 prompts', 'repeat': 'one NDIF request of 72 prompts'},
        'scope': 'Both captures evaluate the same 72 previously exposed development roots. Paired replay, not independent confirmation.',
        'frozen_scorer_sha256': repeat_summary['scorer_sha256'],
        'paired_test': repeat_summary['paired_test'],
        'first_artifact_sha256': first_hashes,
        'repeat_artifact_sha256': {name: sha(REPEAT / name) for name in TRACKED},
        'first_vs_controls': first_summary['comparisons'],
        'repeat_vs_controls': repeat_summary['comparisons'],
        'direct_repeat_vs_first': outcome_pairs,
    }
    (REPEAT / 'split-vs-single-request.json').write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print({name: (value['first_passes'], value['repeat_passes'], value['repeat_vs_first'])
           for name, value in outcome_pairs.items()})


if __name__ == '__main__':
    main()
