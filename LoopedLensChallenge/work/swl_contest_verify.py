"""Audit frozen contest identity and reused same-tensor decoder parity offline."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np


OUT = Path('outputs')
DEST = OUT / 'swl01/contest'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def incumbent(status_path):
    status = json.loads(status_path.read_bytes())
    assert status['http_status'] == 200 and len(status['submissions']) == 1
    entry = status['submissions'][0]
    assert entry['id'] and entry['status'] == 'scored' and entry['flagged'] is False
    return status, entry


def main():
    release = json.loads((OUT / 'lens.json').read_bytes())
    original = json.loads((OUT / 'original-local-freeze.json').read_bytes())
    archive = OUT / 'LLC-P1-baseline.zip'
    source = OUT / 'submission'
    assert set(release['files_sha256']) == {p.name for p in source.iterdir() if p.is_file()}
    assert sha(archive) == 'f3b45cc2ff77236524a9367ce5d158a066747a0e8523b0a0a050c05d70e36c9d'
    with ZipFile(archive) as zipped:
        assert set(zipped.namelist()) == set(release['files_sha256'])
        for key, digest in release['files_sha256'].items():
            assert sha(source / key) == digest
            assert (source / key).read_bytes() == zipped.read(key)

    bpd = OUT / 'bpd-dev'
    receipt = json.loads((bpd / 'token-ids-receipt.json').read_bytes())
    ndif = bpd / 'ndif-development-captures.npz'
    local = bpd / 'token-ids.npz'
    assert sha(ndif) == receipt['capture_sha256'] and sha(local) == receipt['npz_sha256']
    with np.load(ndif, allow_pickle=False) as n, np.load(local, allow_pickle=False) as r:
        assert n['states'].shape == (72, 6, 2304)
        assert np.array_equal(n['ids'], r['ids'])
        assert np.array_equal(n['native_visits'][:6], r['visits'])
        remote, rendered = n['native_top'][:, :6], r['ladder/native_L0']
        assert remote.shape == rendered.shape == (72, 6, 10)
        same_top = remote[..., 0] == rendered[..., 0]
        same_list = np.all(remote == rendered, axis=-1)
        same_set = np.all(np.sort(remote, axis=-1) == np.sort(rendered, axis=-1), axis=-1)
        counts = {str(v): {'top1': int(same_top[:, i].sum()), 'ordered_top10': int(same_list[:, i].sum()),
                           'unordered_top10': int(same_set[:, i].sum()), 'visit_rows': 72}
                  for i, v in enumerate(r['visits'])}
    closing_aoe = datetime(2026, 12, 4, 23, 59, tzinfo=timezone(timedelta(hours=-12)))
    _, accepted = incumbent(DEST / 'status.json')
    result = {'phase_1_close_aoe': closing_aoe.isoformat(), 'phase_1_close_utc': closing_aoe.astimezone(timezone.utc).isoformat(),
              'phase_1_close_manila': closing_aoe.astimezone(timezone(timedelta(hours=8))).isoformat(),
              'incumbent_id': accepted['id'], 'incumbent_status_sha256': sha(DEST / 'status.json'),
              'historical_preflight_incumbent_field': original['incumbent'], 'incumbent_zip_sha256': sha(archive),
              'incumbent_zip_bytes': archive.stat().st_size, 'incumbent_source_sha256': release['files_sha256'],
              'incumbent_visits': release['visits'], 'coda_and_schedule_control_visits': original['challenger'],
              'coda_continuation_visits': original['core_coda'], 'head_replay': {
                  'scope': 'Same captured NDIF residual decoded remotely or via frozen local BF16 norm and head; not a local whole-model-forward comparison',
                  'top1_equal': int(same_top.sum()), 'ordered_top10_equal': int(same_list.sum()),
                  'unordered_top10_equal': int(same_set.sum()), 'total_rows': int(same_list.size), 'by_visit': counts,
                  'ndif_capture_sha256': sha(ndif), 'local_readout_ids_sha256': sha(local),
                  'local_native_checkpoint_sha256': receipt['native_sha256'], 'local_arithmetic': receipt['arithmetic'],
                  'numeric_logits_error_available': False, 'remote_checkpoint_hash_available': False}}
    check_path = DEST / 'frozen-checks.json'
    check_path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    now = datetime.now(timezone.utc)
    freeze_at = datetime(2026, 12, 5, 11, 40, tzinfo=timezone.utc)
    validation = (datetime(2026, 12, 5, 11, 44, tzinfo=timezone.utc),
                  datetime(2026, 12, 5, 11, 51, tzinfo=timezone.utc))
    selection_path = DEST / 'selection.json'
    if sys.argv[1:] == ['--selection']:
        assert freeze_at <= now < validation[0]
        decision = {'selection': 'retain accepted incumbent; no upload', 'frozen_utc': now.isoformat(),
                    'incumbent_id': accepted['id'], 'public_pass_rate': accepted['metrics']['pass_rate'],
                    'zip_sha256': result['incumbent_zip_sha256'], 'status_sha256': sha(DEST / 'status.json'),
                    'frozen_checks_sha256': sha(check_path)}
        selection_path.write_text(json.dumps(decision, indent=2) + '\n', encoding='utf-8')
    if sys.argv[1:] == ['--final']:
        selection = json.loads(selection_path.read_bytes())
        release_path = DEST / 'authorized-release.json'
        final_path = DEST / ('coda-accepted-status.json' if release_path.is_file() else 'final-status.json')
        status = json.loads(final_path.read_bytes())
        assert status['http_status'] == 200
        checked = datetime.fromisoformat(status['checked_utc'])
        assert validation[0] <= checked < validation[1]
        prior_entries = [entry for entry in status['submissions'] if entry['id'] == selection['incumbent_id']]
        assert len(prior_entries) == 1 and prior_entries[0]['id'] == accepted['id']
        assert prior_entries[0]['metrics']['pass_rate'] == selection['public_pass_rate']
        assert selection['zip_sha256'] == sha(archive)
        assert selection['frozen_checks_sha256'] == sha(check_path)
        final_entry = max(status['submissions'], key=lambda entry: datetime.fromisoformat(entry['submitted_at']))
        assert final_entry['status'] in ('queued', 'running', 'evaluating', 'scored') and final_entry['flagged'] is False
        final = {'validation_utc': checked.isoformat(), 'phase_1_last_submission_id': final_entry['id'],
                 'prior_scored_submission_id': accepted['id'], 'prior_public_pass_rate': selection['public_pass_rate'],
                 'last_submission_status': final_entry['status'], 'flagged': final_entry['flagged'],
                 'last_submission_public_pass_rate': (final_entry.get('metrics') or {}).get('pass_rate'),
                 'selection_sha256': sha(selection_path),
                 'final_status_sha256': sha(final_path), 'incumbent_zip_sha256': sha(archive),
                 'operation': 'read-only official status lookup and local archive check'}
        if final_entry['id'] != accepted['id']:
            release = json.loads(release_path.read_bytes())
            assert release['submission_id'] == final_entry['id']
            coda_archive = DEST / 'coda-candidate.zip'
            expected = json.loads((DEST / 'coda-candidate-verification.json').read_bytes())
            assert release['zip_sha256'] == sha(coda_archive) == expected['zip_sha256']
            final['last_submission_zip_sha256'] = release['zip_sha256']
            final['authorized_release_sha256'] = sha(release_path)
        else:
            assert not release_path.exists(), 'authorized coda submission has not appeared in the status response'
        (DEST / 'final-acceptance.json').write_text(json.dumps(final, indent=2) + '\n', encoding='utf-8')
    print(result['head_replay'])


if __name__ == '__main__':
    main()
