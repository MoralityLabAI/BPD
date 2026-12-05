"""Explore globally fixed subsets of archived coda visits with the official string matcher."""
from collections import defaultdict
import hashlib
import json
import sys

import numpy as np

from bpd_dev_score import ROOT, OLD, lines, official_data, official_outcomes, pairs, prompts, scoring, sha, write_lines
from lens_eval.judge import StringMatchJudge


OUT = ROOT / 'outputs/swl-hybrid/curation'
SEED = 'swl-coda-fixed-visit-subsets-v1'
FOLDS = 6


def sync(coro):
    try:
        coro.send(None)
    except StopIteration as result:
        return result.value
    raise RuntimeError('offline official matcher unexpectedly awaited external work')


def by_family(passed, baseline, families):
    return {family: pairs(passed[families == family].astype(int).tolist(),
                          baseline[families == family].astype(int).tolist()) for family in sorted(set(families))}


def main(arm='historical'):
    assert arm in ('historical', 'reference', 'hybrid')
    historical = arm == 'historical'
    bank = ROOT / 'outputs/swl-hybrid'
    input_path = ROOT / 'outputs/readouts/development/B.jsonl' if historical else bank / f'readouts/{arm}.jsonl'
    out = OUT if historical else OUT / arm
    qfile = OLD / 'work/diagnostics/development/private/questions.jsonl'
    locked = json.loads((ROOT / 'outputs/original-local-freeze.json').read_bytes())
    assert sha(qfile) == locked['data']['development/private']
    questions = official_data.read_questions(qfile)
    raw = lines(input_path)
    prior = lines(ROOT / 'outputs/readouts/development/paired.jsonl' if historical else bank / 'paired.jsonl')
    ids = [row['id'] for row in raw]
    visits = locked['challenger']
    assert len(ids) == len(set(ids)) == 72 and ids == [r['id'] for r in prior] == list(questions)
    assert len(visits) == len(set(visits)) == 10
    n, k = len(ids), len(visits)
    roots = [questions[q]['root_id'] for q in ids]
    families = np.array([questions[q]['family'] for q in ids])
    max_options = max(len(questions[q]['options']) for q in ids)
    gold = np.zeros(n, dtype=int)
    votes = np.zeros((n, k, max_options), dtype=np.int16)
    judge = StringMatchJudge()
    for i, row in enumerate(raw):
        item = questions[row['id']]
        cleaned, error = official_data.clean_submission(row, questions)
        assert not error
        readouts = cleaned['readouts']
        assert [entry['layer'] for entry in readouts] == visits
        mapping = sync(judge.map(*prompts.build(item, readouts)))['parsed']
        named, _ = scoring.verified_mapping(mapping, readouts, len(item['options']))
        gold[i] = item['options'].index(item['intermediate'])
        for j, visit in enumerate(visits):
            option = scoring.layer_votes(named).get(visit)
            if option is not None:
                votes[i, j, option] = 1

    keep = ((np.arange(1, 1 << k)[:, None] >> np.arange(k)) & 1).astype(bool)
    schedules = [tuple(v for v, include in zip(visits, mask, strict=True) if include) for mask in keep]
    counts = np.einsum('mv,qvo->mqo', keep.astype(np.int16), votes)
    correct = counts[:, np.arange(n), gold]
    counts[:, np.arange(n), gold] = -1
    passed = correct > counts.max(axis=-1)
    baseline = passed[-1]
    expected = {'historical': 32, 'reference': 28, 'hybrid': 30}
    archived = [r['B'] if historical else int(r['statuses'][arm] == 'pass') for r in prior]
    assert baseline.sum() == expected[arm] and baseline.astype(int).tolist() == archived

    def rejudge(schedule, rows):
        filtered = [{'id': raw[i]['id'], 'readouts': [r for r in raw[i]['readouts'] if r['layer'] in schedule]} for i in rows]
        status = sync(official_outcomes(filtered, questions))
        assert 'invalid' not in status
        return np.array([s == 'pass' for s in status])

    assert np.array_equal(rejudge(schedules[-1], range(n)), baseline)

    # No tuning or repeated fold assignments. Within a family, whole roots are hash-ordered,
    # then assigned round-robin. Resolve tied fit accuracy by keeping more visits, then ascending list.
    groups = defaultdict(list)
    for i, root in enumerate(roots):
        groups[root].append(i)
    fold_ids = np.full(n, -1, dtype=int)
    for family in sorted(set(families)):
        candidates = []
        for root, indices in groups.items():
            observed = set(families[indices])
            assert len(observed) == 1
            if family in observed:
                candidates.append(root)
        candidates.sort(key=lambda root: hashlib.sha256(f'{SEED}/{root}'.encode()).hexdigest())
        assert len(candidates) == 12
        for pos, root in enumerate(candidates):
            fold_ids[groups[root]] = pos % FOLDS
    assert min(fold_ids) == 0 and max(fold_ids) == 5
    # This threshold stresses ties and abstentions without using any other question bank.
    for i in range(k):
        s = schedules.index(tuple(v for j, v in enumerate(visits) if j != i))
        assert np.array_equal(rejudge(schedules[s], range(n)), passed[s])

    def winner(mask):
        amounts = passed[:, mask].sum(axis=-1)
        candidates = np.flatnonzero(amounts == amounts.max())
        chosen = min(candidates, key=lambda j: (-len(schedules[j]), schedules[j]))
        return int(chosen), len(candidates)

    best, num_best = winner(np.ones(n, dtype=bool))
    assert np.array_equal(rejudge(schedules[best], range(n)), passed[best])
    oof = np.zeros(n, dtype=bool)
    fold_details = []
    for fold in range(FOLDS):
        test = fold_ids == fold
        train = ~test
        assert test.sum() == 12 and all(sum((families == f) & test) == 2 for f in set(families))
        assert {roots[i] for i in np.flatnonzero(test)}.isdisjoint(roots[i] for i in np.flatnonzero(train))
        chosen, ties = winner(train)
        mask_pass = passed[chosen]
        assert np.array_equal(rejudge(schedules[chosen], np.flatnonzero(test)), mask_pass[test])
        oof[test] = mask_pass[test]
        fold_details.append({'fold': fold, 'selected_fixed_visits': schedules[chosen],
                             'training_maximum_ties': ties, 'training_n': int(train.sum()),
                             'training_selected_pass': int(mask_pass[train].sum()),
                             'training_baseline_pass': int(baseline[train].sum()),
                             'test_n': int(test.sum()), 'test_selected_pass': int(mask_pass[test].sum()),
                             'test_baseline_pass': int(baseline[test].sum())})
    proof = {'full_tie_then_drop_wrong': [scoring.plurality({12: 0, 17: 1}, 0), scoring.plurality({12: 0}, 0)],
             'full_win_then_drop_correct': [scoring.plurality({12: 0, 17: 0, 24: 1}, 0),
                                            scoring.plurality({12: 0, 24: 1}, 0)]}
    assert proof['full_tie_then_drop_wrong'] == [False, True] and proof['full_win_then_drop_correct'] == [True, False]

    out.mkdir(parents=True, exist_ok=True)
    paired = out / 'paired.jsonl'
    write_lines(paired, [{'id': rid, 'root_id': roots[i], 'family': str(families[i]), 'fold': int(fold_ids[i]),
                          'baseline_10': bool(baseline[i]), 'in_sample_ceiling': bool(passed[best, i]),
                          'out_of_fold': bool(oof[i]), 'out_of_fold_visits': fold_details[fold_ids[i]]['selected_fixed_visits']}
                         for i, rid in enumerate(ids)])
    table = out / 'subsets.jsonl'
    write_lines(table, [{'visits': schedule, 'passes': int(passed[j].sum()), 'all_roots_evidence': 'exploratory_in_sample'}
                        for j, schedule in enumerate(schedules)])
    baseline_int = baseline.astype(int).tolist()
    result = {
        'scope': '72 exposed development roots, official offline exact-string matcher; no contest LLM-judge evidence',
        'arm': arm,
        'root_count': n, 'max_visits': k, 'schedules_examined': len(schedules), 'baseline_passes': int(baseline.sum()),
        'proof': proof, 'readout_input_sha256': sha(input_path), 'question_bank_sha256': sha(qfile),
        'scorer_sha256': sha(ROOT / 'work/swl_curate.py'), 'per_root_sha256': sha(paired), 'schedules_sha256': sha(table),
        'fold_rule': 'within task family, SHA-256 order whole roots using fixed seed, round-robin into six groups (two roots/family/fold)',
        'tie_rule': 'maximum training exact passes, then retain most visits, then lexicographic visit tuple', 'seed': SEED,
        'in_sample': {'visits': schedules[best], 'passes': int(passed[best].sum()), 'tied_maximum_schedules': num_best,
                      'paired_vs_baseline': pairs(passed[best].astype(int).tolist(), baseline_int),
                      'families': by_family(passed[best], baseline, families),
                      'p_value_scope': 'unadjusted descriptive calculation after exhaustive subset selection'},
        'out_of_fold': {'passes': int(oof.sum()), 'paired_vs_baseline': pairs(oof.astype(int).tolist(), baseline_int),
                        'families': by_family(oof, baseline, families), 'folds': fold_details,
                        'scope': 'evaluates subset-selection rule; not one transferable tested subset or independent confirmation'},
    }
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(result['in_sample']); print(result['out_of_fold'])


def matched():
    left, right = (OUT / arm / 'paired.jsonl' for arm in ('hybrid', 'reference'))
    h, r = lines(left), lines(right)
    assert all((a['id'], a['family'], a['fold']) == (b['id'], b['family'], b['fold']) for a, b in zip(h, r, strict=True))
    assert len(h) == 72
    families = np.array([row['family'] for row in h])
    comparisons = {}
    for mode in ('baseline_10', 'in_sample_ceiling', 'out_of_fold'):
        hs, rs = (np.array([row[mode] for row in rows]) for rows in (h, r))
        comparisons[mode] = {'hybrid_passes': int(hs.sum()), 'reference_passes': int(rs.sum()),
                             'paired_hybrid_vs_reference': pairs(hs.astype(int).tolist(), rs.astype(int).tolist()),
                             'families': by_family(hs, rs, families)}
    output = {'scope': 'matched archived reference and storyworld hybrid, same exposed 72 development roots and folds',
              'hybrid_paired_sha256': sha(left), 'reference_paired_sha256': sha(right), 'comparisons': comparisons}
    (OUT / 'matched-comparison.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    arms = sys.argv[1:] or ['historical']
    for arm in arms:
        main(arm)
    if {'reference', 'hybrid'}.issubset(arms):
        matched()
