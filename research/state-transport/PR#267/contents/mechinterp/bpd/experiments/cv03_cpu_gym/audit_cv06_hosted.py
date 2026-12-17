"""Replay CV-06 native engineering receipt without loading the model."""
import argparse
import hashlib
import json
import math
import statistics
import zipfile
from pathlib import Path

CHECKPOINT = '932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3'
ZIP_SHA = 'aa122fc6ac054b6a3798e7306dc58d727101ac737c94a50f1f4dbe390ac63875'
RECEIPT_SHA = '1fb6c504712b9b59f7ec4821fc909228450ed0fc660f5c54a5e38c201b5d6a96'


def need(condition, message):
    if not condition:
        raise ValueError(message)


def audit(path):
    need(hashlib.sha256(Path(path).read_bytes()).hexdigest() == ZIP_SHA, 'archive identity')
    with zipfile.ZipFile(path) as archive:
        raw = archive.read('native_receipt.json')
    need(hashlib.sha256(raw).hexdigest() == RECEIPT_SHA, 'receipt identity')
    d = json.loads(raw)
    need(d['checkpoint_sha256'] == CHECKPOINT, 'checkpoint identity')
    need(d['zero_edit_max_logit_difference'] == 0, 'cache parity')
    rows, roster = d['scores'], d['roster']
    pilot = set(map(tuple, d['pilot_keys']))
    plans = d['candidate_manifests']
    expected = set.union(pilot, *(set(map(tuple, m['keys'])) for m in plans.values()))
    need(len(expected) == len(rows) == 116, 'row count')
    need({tuple(r['key']) for r in rows} == expected, 'score keys')
    train = dict(d['pilot_train'])
    for m in plans.values():
        for split, roots in m['train'].items():
            need(split not in train or set(train[split]) == set(roots), 'training custody')
            train[split] = roots
    max_vector = max_pair = 0.
    for r in rows:
        rid, split, _ = r['key']
        need(rid in roster and rid not in train[split], 'split leakage')
        need(all(x in roster and x.startswith('d') for x in train[split]), 'undeclared training root')
        root = roster[rid]
        q, answer, cell = root['question'], root['answer'], root['cell']
        need(len(q) == len(answer) == 81 and q[cell] == '.', 'root identity')
        for arm in ('repair', 'sham'):
            rec = r[arm]
            pred = rec['prediction']
            need(len(pred) == 81, 'prediction shape')
            need(rec['whole_exact'] == (pred == answer), 'exact outcome')
            acc = sum(a == b for a, b, clue in zip(pred, answer, q) if clue == '.') / q.count('.')
            need(math.isclose(rec['blank_accuracy'], acc, abs_tol=1e-6), 'blank accuracy')
            need(rec['target_correct'] == (pred[cell] == answer[cell]), 'target correctness')
            dl = rec['delivery']
            need(dl['off_site_max'] == 0 and 0 <= dl['relative_vector_error'] <= 1e-5, 'delivery')
            max_vector = max(max_vector, dl['relative_vector_error'])
        a, b = (r[k]['delivery']['actual_norm'] for k in ('repair', 'sham'))
        need(min(a, b) > 0, 'nonzero dose')
        pair = abs(a-b)/max(a,b)
        need(pair <= 1e-5, 'paired dose')
        max_pair = max(max_pair, pair)
        need(math.isclose(r['effect'], r['repair']['blank_accuracy']-r['sham']['blank_accuracy'], abs_tol=1e-6), 'paired effect')
    need(set(d['zero_scores']) == set(roster), 'zero edit coverage')
    for rid, v in d['zero_scores'].items():
        need(v['whole_exact'] and v['prediction'] == roster[rid]['answer'] and v['blank_accuracy'] == 1., 'zero solve')
    need(all(r['effect'] == 0 and r['repair']['whole_exact'] and r['sham']['whole_exact'] for r in rows), 'accuracy ceiling')
    pr = [r for r in rows if tuple(r['key']) in pilot]
    margin = lambda rs: statistics.mean(r['repair']['target_margin']-r['sham']['target_margin'] for r in rs)
    return {'receipt_sha256':RECEIPT_SHA,'rows':len(rows),'pilot_rows':len(pr),'acquired_roots':len(roster),
            'distinct_scored_roots':len({r['key'][0] for r in rows}),'pilot_scored_roots':len({r['key'][0] for r in pr}),
            'paired_fits':len(d['fit_factors']),'max_signed_vector_relative_error':max_vector,
            'max_pair_norm_relative_error':max_pair,'pilot_row_mean_margin_difference':margin(pr),
            'all_row_mean_margin_difference':margin(rows),'zero_edit_all_solved':True,
            'all_repair_sham_solved':True,'verdict':'REDESIGN_INTERVENTION'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    print(json.dumps(audit(p.parse_args().archive), indent=2, sort_keys=True))
