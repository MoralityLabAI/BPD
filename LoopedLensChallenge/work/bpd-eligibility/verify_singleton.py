"""Verify and score both the frozen raw rank and the package-emitted NDIF output."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bpd_dev_score import (OLD, OUT, ROOT, SCRATCH, STARTER, AutoTokenizer,
                           lines, official_data, official_outcomes, pairs, sha)


def main():
    entry = OUT / 'singleton-l1-source'
    freeze = json.loads((OUT / 'singleton-freeze.json').read_bytes())
    for filename, digest in freeze['source_sha256'].items():
        assert sha(entry / filename) == digest
    scored = OLD / 'work/diagnostics/development/private/questions.jsonl'
    assert sha(scored) == json.loads((ROOT / 'outputs/original-local-freeze.json').read_bytes())['data']['development/private']
    questions = official_data.read_questions(scored)
    previous = lines(ROOT / 'outputs/readouts/development/paired.jsonl')
    baseline, coda = [r['incumbent'] for r in previous], [r['B'] for r in previous]
    bundle_path = OUT / 'singleton-ids.npz'
    bundle = np.load(bundle_path, allow_pickle=False)
    captured = np.load(SCRATCH / 'captures.npz', allow_pickle=False)
    ids = bundle['ids'].tolist()
    assert ids == captured['ids'].tolist() == list(questions) == [r['id'] for r in previous]
    singleton, late = bundle['ladder/singleton_L1'], bundle['late']
    assert singleton.shape == (72, 6, 10) and late.shape == (72, 4, 10)
    sites = bundle['visits'].tolist() + bundle['late_visits'].tolist()
    assert sites == captured['native_visits'].tolist() == freeze['singleton_visits'] + freeze['native_late_visits']
    matrix = np.concatenate((singleton, late), axis=1)
    assert matrix.min() >= 0 and matrix.max() < 200058
    assert all(len(set(top)) == 10 for vector in matrix for top in vector)
    tokenizer = AutoTokenizer.from_pretrained(freeze['model'], local_files_only=True)
    shared_late = captured['native_top'][:, 6:]
    decoded = {int(t): tokenizer.decode([int(t)]) or tokenizer.convert_ids_to_tokens(int(t))
               for t in np.union1d(matrix, shared_late)}

    def decoded_rows(values):
        return [{'id': root, 'readouts': [{'layer': visit, 'tokens': [decoded[int(t)] for t in top]}
                                        for visit, top in zip(sites, row, strict=True)]}
                for root, row in zip(ids, values, strict=True)]

    raw = decoded_rows(matrix)
    crossover = decoded_rows(np.concatenate((singleton, shared_late), axis=1))
    package_path = OUT / 'singleton-package-readouts.jsonl'
    emitted = lines(package_path)
    assert ids == [r['id'] for r in emitted]
    assert all([v['layer'] for v in row['readouts']] == sites for row in emitted)
    assert all(len(set(v['tokens'])) == len(v['tokens']) == 10
               and all(t.strip() and len(t) <= 64 for t in v['tokens'])
               for row in emitted for v in row['readouts'])
    changed = [i for i, (a, b) in enumerate(zip(raw, emitted, strict=True)) if a != b]

    def score(rows):
        # The official StringMatchJudge resolves synchronously and needs no event loop.
        try:
            official_outcomes(rows, questions).send(None)
        except StopIteration as completed:
            statuses = completed.value
        else:
            raise RuntimeError('unexpected asynchronous wait in local string matching')
        passed = [int(v == 'pass') for v in statuses]
        return {'passes': sum(passed), 'invalid': statuses.count('invalid'),
                'paired_vs_incumbent': pairs(passed, baseline), 'paired_vs_full_sequence_coda': pairs(passed, coda),
                'outcomes': dict(zip(ids, statuses, strict=True))}

    from submit import package
    archive_path = OUT / 'singleton-l1-submission.zip'
    archive_path.write_bytes(package(entry, 200))
    with ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == set(freeze['source_sha256'])
        assert all(archive.read(name) == (entry / name).read_bytes() for name in archive.namelist())
    raw_score, package_score, crossover_score = score(raw), score(emitted), score(crossover)
    crossover_score['paired_vs_own_late_raw'] = pairs(
        [int(v == 'pass') for v in crossover_score['outcomes'].values()],
        [int(v == 'pass') for v in raw_score['outcomes'].values()])
    report = {'roots': len(ids), 'readouts_per_root': len(sites), 'source_freeze_sha256': sha(OUT / 'singleton-freeze.json'),
              'raw_ids_sha256': sha(bundle_path), 'package_readouts_sha256': sha(package_path),
              'submission_zip_sha256': sha(archive_path), 'submission_zip_bytes': archive_path.stat().st_size,
              'late_token_ids_equal_to_original_capture': bool(np.array_equal(late, shared_late)),
              'late_visit_rows_equal_to_original_capture': int(np.all(late == shared_late, axis=-1).sum()),
              'late_topten_sets_equal_to_original_capture': int(np.all(np.sort(late, axis=-1) == np.sort(shared_late, axis=-1), axis=-1).sum()),
              'roots_with_changed_output_tokens': [ids[i] for i in changed],
              'changed_readout_count': sum(a != b for rr, ee in zip(raw, emitted, strict=True)
                                           for a, b in zip(rr['readouts'], ee['readouts'], strict=True)),
              'archive_endpoint': 'official local string-match, strict plurality on same exposed development set',
              'raw': raw_score, 'package': package_score, 'shared_late_crossover_research_only': crossover_score}
    (OUT / 'singleton-validation.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print({k: v for k, v in report.items() if k not in ('raw', 'package', 'shared_late_crossover_research_only')})
    print({k: {x: y for x, y in report[k].items() if x != 'outcomes'}
           for k in ('raw', 'package', 'shared_late_crossover_research_only')})


if __name__ == '__main__':
    main()
