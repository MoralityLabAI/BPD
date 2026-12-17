"""Add a separately dose-matched SAE/PCA control panel when an NDIF-only fit is frozen."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

import swl_ndif_donor_base as base
from swl_ndif_parity import MODEL, OUT, PROJECT, sha


FIT = PROJECT / 'outputs/swl01/ndif-fit'
STOP = datetime(2026, 12, 5, 11, 43, tzinfo=timezone.utc)
ARMS = ('clean', 'zero_sham', 'donor', 'matched_random', 'ndif_sae_donor', 'ndif_pca_donor')


def qualify(tokenizer, rows):
    frozen_dir = FIT / 'frozen'
    selection_path = FIT / 'feature-selection.json'
    frozen_path = frozen_dir / 'frozen.json'
    if not (frozen_path.is_file() and selection_path.is_file()):
        return None, 'NDIF train/calibration fit or feature freeze unavailable at evaluation start'
    sys.path.insert(0, str(PROJECT / 'work/swl01-source/tournament/storyworld_sae'))
    from gym.capture_ndif import tokenizer_fingerprint
    from gym.intervene import frozen_bundle, source_hashes
    from gym.sae import TopKSAE
    from gym.trace import projection_donor_delta, sae_donor_delta

    selected = json.loads(selection_path.read_bytes())
    frozen = frozen_bundle(frozen_dir)
    identity = frozen['identity']
    assert frozen['provenance_status'] == 'remote_id_only'
    assert selected['frozen_sha256'] == sha(frozen_path)
    assert selected['source_hashes'] == source_hashes()
    assert selected['source_capture_sha256'] == frozen['source_capture_sha256']
    assert identity['model_id'] == MODEL and identity['checkpoint_sha256'] is None
    assert identity['tokenizer_sha256'] == tokenizer_fingerprint(tokenizer)
    assert identity['requested_revision'] is None, 'evaluation adapter uses the floating hosted model ID'
    assert all('/train/' in root or '/calibration/' in root for root in frozen['exposure_root_ids'])
    assert set(frozen['exposure_root_ids']).isdisjoint(row[0] for row in rows)
    v = selected['visit_index']
    assert selected['address'] == frozen['visits'][v]['address']
    assert selected['address']['visit'] == base.LAYER and selected['address']['hook'] == 'layer_input'
    sae = TopKSAE.load(frozen_dir / f'sae_{v}.npz')
    with np.load(frozen_dir / f'basis_{v}.npz', allow_pickle=False) as arrays:
        pca = arrays['pca']
    before_capture = {'fit_sha256': sha(frozen_path), 'feature_selection_sha256': sha(selection_path),
                      'feature_ids': selected['feature_ids'], 'fit_identity': identity,
                      'adapter_sha256': sha(Path(__file__)), 'addresses': list(base.VISITS)}
    base.save_json(OUT / 'swl-ndif-donor-supplement-freeze.json', before_capture)
    return (sae, selected, pca, sae_donor_delta, projection_donor_delta), None


def effects(state, model, inputs, recipient, donor, original_deltas, original_dose, torch, nnsight, lenses, rows):
    if state is None:
        return
    sae, selection, pca, sae_delta, pca_delta = state
    eligible_rows, edits, common = [], [], []
    audit = []
    for i, row in enumerate(rows):
        sd = sae_delta(sae, recipient[i].astype(np.float64), donor[i].astype(np.float64), selection['feature_ids'])
        pd = pca_delta(recipient[i].astype(np.float64), donor[i].astype(np.float64), pca)
        norms = [float(np.linalg.norm(v)) for v in (sd, pd)]
        record = {'root': row[0], 'native_sae_direction_l2': norms[0], 'native_pca_direction_l2': norms[1]}
        audit.append(record)
        budget = min(float(original_dose[i]), *norms)
        if not np.isfinite(budget) or budget <= 0:
            record['missing_reason'] = 'zero or invalid naturally available SAE/PCA displacement'
            continue
        if budget < .5 * original_dose[i]:
            record['missing_reason'] = 'common achievable dose below half the prespecified requested dose'
            continue
        record['common_l2'] = budget
        original = original_deltas[i] * (budget / original_dose[i])
        edited = np.stack([sd * (budget / norms[0]), pd * (budget / norms[1])]).astype(np.float32)
        edits.append(np.concatenate([original, edited], axis=0))
        eligible_rows.append(i)
        common.append(budget)
    out = OUT / 'swl-ndif-donor-supplement.json'
    if not eligible_rows or datetime.now(timezone.utc) >= STOP:
        base.save_json(out, {'status': 'no qualified comparable run or time window expired', 'prewrite_support': audit})
        return
    vectors, before, after, logits, dtypes = base.intervention(model, [inputs[i] for i in eligible_rows], edits, torch, nnsight, lenses)
    assert vectors.shape == (len(eligible_rows), len(ARMS), len(base.VISITS), 2304)
    assert logits.shape == (len(eligible_rows), len(ARMS), base.VOCAB)
    assert all(np.isfinite(a).all() for a in (vectors, before, after, logits))
    dose = np.linalg.norm(after-before, axis=-1)
    downstream = np.linalg.norm(vectors - vectors[:, :1], axis=-1)
    probs = base.softmax(logits)
    tv = 0.5 * np.abs(probs - probs[:, :1]).sum(axis=-1)
    data = OUT / 'swl-ndif-donor-supplement.npz'
    np.savez_compressed(data, roots=[rows[i][0] for i in eligible_rows], arms=ARMS, visits=base.VISITS,
                        source_before=before, source_after=after, proposed_deltas=edits,
                        native_final_logits=logits, activations=vectors)
    for j, i in enumerate(eligible_rows):
        sham = float(np.abs(probs[j, 0] - probs[j, 1]).max())
        baseline = float(np.abs(before[j] - recipient[i]).max())
        matched = bool((np.abs(dose[j, 2:] - common[j]) <= base.DOSE_TOLERANCE * common[j]).all()
                       and np.ptp(dose[j, 2:]) <= base.DOSE_TOLERANCE * common[j])
        audit[i].update({'matched_dose_pass': matched, 'whole_head_sham_max_abs': sham, 'captured_clean_max_abs': baseline,
                         'comparison_eligible': matched and max(sham, baseline) <= base.SHAM_ATOL and dose[j, 1] == 0,
                         'arms': {arm: {'delivered_l2': float(dose[j, k]), 'dtype': dtypes[j][k][0],
                                        'l2_at_visits_vs_clean': dict(zip(map(str, base.VISITS), map(float, downstream[j, k]), strict=True)),
                                        'final_tv_vs_clean': float(tv[j, k])}
                                  for k, arm in enumerate(ARMS)}})
    base.save_json(out, {'status': 'completed', 'scope': 'matched native direction intervention, descriptive on two fixed synthetic pairs',
                         'raw_sha256': sha(data), 'results': audit})
