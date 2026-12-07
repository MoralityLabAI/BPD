"""Replay GG-BPD-08B's saved vectors; this is not native model inference."""
import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import torch


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evidence', type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    manifest = read(args.evidence / 'manifest.json')['files']
    for name, entry in manifest.items():
        data = (args.evidence / name).read_bytes()
        if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError('manifest mismatch: ' + name)
    root = args.evidence / 'development'
    capture = read(root / 'capture.json.gz')
    plan = read(root / 'plan.json.gz')
    failures = read(root / 'failures.json.gz')
    cases = {c['flow']['writer_site']['root_id']: c for c in capture['cases']}
    observed = {(f['root'], f['request']['component'], f['request']['kind'], f['request']['sign']): f for f in failures}
    if len(observed) != 48:
        raise ValueError('expected 48 distinct saved failures')
    rows = []
    for site in plan['sites']:
        base = torch.tensor(cases[site['root']]['flow']['block3'], dtype=torch.bfloat16)
        for request in site['requests']:
            key = (site['root'], request['component'], request['kind'], request['sign'])
            delta = torch.tensor(request['delta'], dtype=torch.float64)
            norm = torch.linalg.vector_norm(delta).item()
            if not norm:
                raise ValueError('unexpected zero request')
            # Reproduce the original hook's float64 addition followed by BF16 cast.
            bf = (base.float().double() + delta).bfloat16().float() - base.float()
            saved = observed.pop(key)
            if bf.tolist() != saved['delivered_delta']:
                raise ValueError('saved BF16 delivery mismatch')
            # Alternative arithmetic is only a local vector simulation, not a model run.
            fbase = base.float()
            fp = (fbase + delta.float()) - fbase
            bf_error = torch.linalg.vector_norm(bf.double() - delta).item() / norm
            fp_error = torch.linalg.vector_norm(fp.double() - delta).item() / norm
            rows.append({'root': site['root'], 'kind': request['kind'], 'component': request['component'],
                         'sign': request['sign'], 'bf16_relative_l2': bf_error, 'fp32_relative_l2': fp_error})
    if observed or len(rows) != 48:
        raise ValueError('missing or extra saved requests')
    print(json.dumps({'scope': 'offline saved-vector arithmetic; no model continuation',
                      'manifest_sha256': hashlib.sha256((args.evidence / 'manifest.json').read_bytes()).hexdigest(),
                      'tolerance': 0.01, 'rows': rows,
                      'bf16_pass': sum(r['bf16_relative_l2'] <= .01 for r in rows),
                      'fp32_pass': sum(r['fp32_relative_l2'] <= .01 for r in rows),
                      'elapsed_seconds': time.perf_counter() - started}, indent=2))


if __name__ == '__main__':
    main()
