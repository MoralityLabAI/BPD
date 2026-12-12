"""Compare local vs NDIF SWL01 captures after checking exact prompt token IDs."""
import hashlib
import json
from pathlib import Path

import numpy as np


OUT = Path('outputs/swl01/contest')
LOCAL = Path('outputs/swl01/local')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def numeric(hosted, local):
    assert hosted.shape == local.shape and hosted.dtype == local.dtype == np.float32
    assert np.isfinite(hosted).all() and np.isfinite(local).all()
    h = hosted.astype(np.float64)
    l = local.astype(np.float64)
    diff = l - h
    return {'coordinates': h.size, 'bitwise_equal': int(np.count_nonzero(hosted.view('uint32') == local.view('uint32'))),
            'mean_abs_error': float(np.abs(diff).mean()), 'max_abs_error': float(np.abs(diff).max()),
            'rmse': float(np.sqrt(np.mean(np.square(diff)))),
            'relative_l2_wrt_ndif': float(np.linalg.norm(diff) / np.linalg.norm(h)),
            'cosine': float(np.dot(h, l) / (np.linalg.norm(h) * np.linalg.norm(l)))}


def rank(scores):
    # Both runtimes use the same deterministic offline score-descending and ID-ascending ordering.
    return np.lexsort((np.arange(scores.size), -scores))[:10].tolist()


def main():
    remote_path = OUT / 'swl-ndif-parity.npz'
    remote_freeze = OUT / 'swl-ndif-parity-freeze.json'
    local_path = LOCAL / 'capture-train-calibration.npz'
    local_manifest = LOCAL / 'capture-train-calibration-manifest.json'
    remote = json.loads(remote_freeze.read_bytes())
    rc = json.loads((OUT / 'swl-ndif-parity-capture.json').read_bytes())
    identity = json.loads(local_manifest.read_bytes())
    assert sha(remote_path) == rc['artifact_sha256'] and sha(remote_freeze) == rc['freeze_sha256']
    assert identity['complete'] and sha(local_path) == identity['capture_sha256']
    ids = [row['id'] for row in remote['roots']]
    visits = remote['visits']
    local_inputs = {r['id']: r for r in map(json.loads, Path('work/swl-local/inputs-train.jsonl').read_bytes().splitlines())}
    local_rows = {r['case_id']: r for r in identity['rows']}
    results = []
    with np.load(remote_path, allow_pickle=False) as h, np.load(local_path, allow_pickle=False) as l:
        assert h['ids'].tolist() == ids and h['visits'].tolist() == visits
        comparable = [v for v in visits if v in l['visits'].tolist()]
        assert comparable == visits[:6] or comparable == visits
        local_offsets = {int(v): i for i, v in enumerate(l['visits'])}
        local_addresses = {r['visit']: r for r in identity['visits']}
        for visit in comparable:
            assert local_addresses[visit]['hook'] == 'layer_input'
            assert local_addresses[visit]['physical_layer'] == (6+(visit-6)%12 if visit < 42 else visit-24)
            assert local_addresses[visit]['pass'] == ((visit-6)//12 if visit < 42 else 0)
        indexes = {rid: i for i, rid in enumerate(l['ids'].tolist())}
        assert all(rid in indexes for rid in ids)
        for i, rid in enumerate(ids):
            actual = local_inputs[rid]
            reported = local_rows[rid]
            ids_int32 = hashlib.sha256(np.asarray(actual['input_ids'], dtype='<i4').tobytes()).hexdigest()
            ids_json = hashlib.sha256(json.dumps(actual['input_ids'], separators=(',', ':')).encode()).hexdigest()
            assert h['input_ids_hashes'][i] == ids_int32 == remote['roots'][i]['input_ids_sha256']
            assert reported['token_ids_sha256'] == actual['token_ids_sha256'] == ids_json
            assert reported['split'] == actual['split'] == 'train'
            assert l['split'][indexes[rid]] == 'train'
            assert reported['read_position'] == actual['read_position'] == len(actual['input_ids']) - 1
            assert reported['prompt_sha256'] == actual['prompt_sha256']
            ix = indexes[rid]
            hosted_logits, local_logits = h['native_final_logits'][i], l['native_final_logits'][ix]
            hosted_top, local_top = rank(hosted_logits), rank(local_logits)
            results.append({'id': rid, 'split': 'train', 'tokens': len(actual['input_ids']),
                            'identical_input_ids_sha256_int32_le': ids_int32,
                            'pre_layer': {str(visit): numeric(h['hidden'][i, visits.index(visit)],
                                                               l['activations'][ix, local_offsets[visit]])
                                          for visit in comparable},
                            'final_logits': numeric(hosted_logits, local_logits),
                            'ndif_top10': hosted_top, 'local_top10': local_top,
                            'top1_equal': hosted_top[0] == local_top[0],
                            'top10_order_equal': hosted_top == local_top,
                            'top10_set_overlap': len(set(hosted_top) & set(local_top))})
    report = {'scope': 'Two independently generated public SWL01 training prompts. No output correctness or contest effect measured.',
              'local_checkpoint_sha256': identity['checkpoint_sha256'],
              'local_tokenizer_sha256': identity['tokenizer_sha256'],
              'local_request_revision': identity.get('requested_revision'),
              'local_backend': identity.get('backend', identity.get('hook_path')),
              'compared_pre_layer_visits': comparable, 'hosted_only_pre_layer_visits': [v for v in visits if v not in comparable],
              'local_capture_sha256': sha(local_path), 'local_capture_manifest_sha256': sha(local_manifest),
              'remote_model_id': remote['model'], 'remote_weight_digest': None,
              'remote_capture_sha256': sha(remote_path), 'remote_freeze_sha256': sha(remote_freeze),
              'limitation': 'The two captures match input IDs and tensor hook coordinates. Remote deployment weight bits and internal compute/quantization are undisclosed; numeric differences cannot be attributed to a particular precision or checkpoint change.',
              'roots': results}
    (OUT / 'swl-same-sequence-parity.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print([{'id': row['id'], 'top1_equal': row['top1_equal'], 'top10_overlap': row['top10_set_overlap'],
            'final_logits_rmse': row['final_logits']['rmse'],
            'pre_layer_relative_l2_range': [min(v['relative_l2_wrt_ndif'] for v in row['pre_layer'].values()),
                                            max(v['relative_l2_wrt_ndif'] for v in row['pre_layer'].values())]}
           for row in results])


if __name__ == '__main__':
    main()
