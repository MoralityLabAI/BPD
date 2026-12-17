"""Validate and score the two frozen BPD/coda hybrids with the official local evaluator."""
from collections import Counter
import json
import sys

import numpy as np

from bpd_dev_score import (OLD, ROOT, AutoTokenizer, lines, official_data,
                           official_outcomes, pairs, sha, write_lines)


OUT = ROOT / 'outputs/bpd-hybrid'
VISITS = (12, 17, 24, 29, 36, 41, 42, 44, 46, 47)
MODIFIED = {17, 29, 41}
MODEL = 'thinkingmachines/Inkling-2-Mini'
MODEL_ARMS = ('L5', 'L6', 'reference')


def evaluate(rows, questions):
    # StringMatchJudge has no asynchronous I/O. Avoid Windows sandbox loopback sockets.
    try:
        official_outcomes(rows, questions).send(None)
    except StopIteration as completed:
        return completed.value
    raise RuntimeError('unexpected asynchronous operation from official StringMatchJudge')


def input_controls():
    qfile = OLD / 'work/diagnostics/development/private/questions.jsonl'
    reg = json.loads((ROOT / 'outputs/original-local-freeze.json').read_bytes())
    assert sha(qfile) == reg['data']['development/private']
    questions = official_data.read_questions(qfile)
    ids = list(questions)
    assert len(ids) == 72
    assert len(Counter(q['family'] for q in questions.values())) == 6
    controls = {}
    for key, path, expected in (
        ('historical_coda', ROOT / 'outputs/readouts/development/B.jsonl', 32),
        ('fresh_incumbent', ROOT / 'outputs/bpd-dev/fresh-incumbent-readouts.jsonl', 25),
    ):
        records = lines(path)
        assert [row['id'] for row in records] == ids
        outcomes = evaluate(records, questions)
        assert 'invalid' not in outcomes and outcomes.count('pass') == expected, (key, Counter(outcomes))
        controls[key] = {'outcomes': outcomes, 'path': path}
    return qfile, questions, controls


def row_format(rows):
    defects = []
    for root in rows:
        assert [readout['layer'] for readout in root['readouts']] == list(VISITS)
        for readout in root['readouts']:
            tokens = readout['tokens']
            reasons = []
            if len(tokens) != 10:
                reasons.append('count')
            if len(set(tokens)) != len(tokens):
                reasons.append('duplicate_decoded_strings')
            if any(not token or len(token) > 64 for token in tokens):
                reasons.append('empty_or_overlong')
            if reasons:
                defects.append({'id': root['id'], 'visit': readout['layer'], 'reasons': reasons})
    return defects


def main():
    qfile, questions, controls = input_controls()
    if sys.argv[1:] == ['--controls-only']:
        print({arm: Counter(row['outcomes']) for arm, row in controls.items()})
        return
    bundle = OUT / 'hybrid-ids.npz'
    ids = list(questions)
    with np.load(bundle, allow_pickle=False) as archive:
        assert archive['ids'].tolist() == ids
        assert archive['visits'].tolist() == list(VISITS)
        matrices = {name: archive[name] for name in MODEL_ARMS}
    for name, matrix in matrices.items():
        assert matrix.shape == (72, 10, 10) and matrix.dtype.kind in 'iu'
        assert matrix.min() >= 0 and matrix.max() < 200058
        assert all(len(set(top10)) == 10 for row in matrix for top10 in row), name
    untouched = [i for i, visit in enumerate(VISITS) if visit not in MODIFIED]
    assert len(untouched) == 7
    reference = matrices['reference']
    for name in ('L5', 'L6'):
        assert np.array_equal(matrices[name][:, untouched], reference[:, untouched]), name

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    token_ids = set(int(t) for matrix in matrices.values() for t in np.unique(matrix))
    decoded = {t: tokenizer.decode([t]) or tokenizer.convert_ids_to_tokens(t) for t in sorted(token_ids)}
    assert all(isinstance(value, str) for value in decoded.values())
    token_sets = {}
    for name, matrix in matrices.items():
        rows = [
            {'id': rid, 'readouts': [{'layer': visit, 'tokens': [decoded[int(t)] for t in top]}
                                     for visit, top in zip(VISITS, row, strict=True)]}
            for rid, row in zip(ids, matrix, strict=True)
        ]
        checks = row_format(rows)
        outcomes = evaluate(rows, questions)
        dest = OUT / 'readouts' / (name + '.jsonl')
        dest.parent.mkdir(exist_ok=True)
        write_lines(dest, rows)
        token_sets[name] = {'path': dest, 'outcomes': outcomes, 'format_defects': checks}
    arms = {**token_sets, **controls}
    families = sorted({q['family'] for q in questions.values()})
    family_rows = {family: [i for i, rid in enumerate(ids) if questions[rid]['family'] == family]
                   for family in families}
    bits = {name: [int(x == 'pass') for x in arm['outcomes']] for name, arm in arms.items()}

    def breakdown(left, right):
        return {
            'all': pairs(bits[left], bits[right]),
            'families': {family: pairs([bits[left][i] for i in rows], [bits[right][i] for i in rows])
                         for family, rows in family_rows.items()},
        }

    comparisons = {f'{left}_vs_{right}': breakdown(left, right)
                   for left, right in (('L5', 'reference'), ('L6', 'reference'),
                                       ('L5', 'historical_coda'), ('L6', 'historical_coda'),
                                       ('L5', 'fresh_incumbent'), ('L6', 'fresh_incumbent'),
                                       ('L5', 'L6'), ('reference', 'historical_coda'),
                                       ('reference', 'fresh_incumbent'))}
    changed_rows = {
        name: {str(visit): int(np.any(matrix[:, i] != reference[:, i], axis=-1).sum())
               for i, visit in enumerate(VISITS) if visit in MODIFIED}
        for name, matrix in matrices.items() if name != 'reference'
    }
    ordered = sorted(comparisons, key=lambda k: k)
    write_lines(OUT / 'paired.jsonl', [
        {'id': rid, 'family': questions[rid]['family'],
         'statuses': {name: row['outcomes'][i] for name, row in arms.items()},
         'differences': {name: bits[name.split('_vs_', 1)[0]][i] - bits[name.split('_vs_', 1)[1]][i]
                         for name in ordered}}
        for i, rid in enumerate(ids)
    ])
    results = {'score': 'official local exact-string option matching and strict visit plurality',
               'roots': len(ids), 'families': {name: len(rows) for name, rows in family_rows.items()},
               'paired_test': 'two-sided exact McNemar binomial p on discordant roots; descriptive unadjusted p-values',
               'input_ids_sha256': sha(bundle), 'question_bank_sha256': sha(qfile),
               'scorer_helper_sha256': sha(ROOT / 'work/bpd_dev_score.py'),
               'scorer_sha256': sha(ROOT / 'work/hybrid_score.py'),
               'paired_rows_sha256': sha(OUT / 'paired.jsonl'),
               'unchanged_visits': [VISITS[i] for i in untouched],
               'exact_ordered_unchanged_visits_per_hybrid': len(ids) * len(untouched),
               'modified_visits': sorted(MODIFIED),
               'changed_ordered_readouts_by_modified_visit': changed_rows,
               'arms': {
                   name: {'passes': sum(bits[name]), 'status_counts': dict(Counter(arm['outcomes'])),
                          'family_passes': {family: sum(bits[name][i] for i in rows)
                                            for family, rows in family_rows.items()},
                          'input_readouts_sha256': sha(arm['path']),
                          **({'format_defects': arm['format_defects']} if 'format_defects' in arm else {})}
                   for name, arm in arms.items()},
               'comparisons': comparisons}
    (OUT / 'scores.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print({name: (result['passes'], len(result.get('format_defects', []))) for name, result in results['arms'].items()})
    print({name: data['all'] for name, data in comparisons.items()})


if __name__ == '__main__':
    main()
