"""Recover the dose repair result offline from saved native tensors."""
from pathlib import Path

import numpy as np

import swl_ndif_donor as pilot
from swl_ndif_parity import OUT, sha


raw = OUT / 'swl-dose-repair.npz'
with np.load(raw, allow_pickle=False) as saved:
    assert saved['roots'].tolist() == list(pilot.ROOTS) and saved['arms'].tolist() == list(pilot.ARMS)
    assert saved['visits'].tolist() == list(pilot.VISITS)
    before, after = saved['before'], saved['after']
    hidden, logits = saved['hidden'], saved['native_final_logits']
    assert before.shape == after.shape == (2, 4, 2304)
    assert hidden.shape == (2, 4, 3, 2304) and logits.shape == (2, 4, pilot.VOCAB)
    assert all(np.isfinite(x).all() for x in (before, after, hidden, logits))
delivered = np.linalg.norm(after - before, axis=-1)
probabilities = pilot.softmax(logits)
discrepancy = 0.5 * np.abs(probabilities - probabilities[:, :1]).sum(axis=-1)
propagation = np.linalg.norm(hidden - hidden[:, :1], axis=-1)
panels = []
for i, root in enumerate(pilot.ROOTS):
    prewrite = float(np.abs(before[i] - before[i, 0]).max())
    sham = float(np.abs(probabilities[i, 0] - probabilities[i, 1]).max())
    dose_pass = bool(np.all(np.abs(delivered[i, 2:] - 1.0) <= .01) and np.ptp(delivered[i, 2:]) <= .01)
    panels.append({'root': root, 'prewrite_max_abs_cross_arm': prewrite, 'clean_sham_max_abs_probability': sham,
                   'matched_native_dose_pass': dose_pass,
                   'comparison_eligible': bool(dose_pass and prewrite == 0 and sham <= 1e-6 and delivered[i, 1] == 0),
                   'arms': {arm: {'delivered_l2': float(delivered[i, j]),
                                  'downstream_l2': dict(zip(map(str, pilot.VISITS), map(float, propagation[i, j]), strict=True)),
                                  'final_tv': float(discrepancy[i, j])} for j, arm in enumerate(pilot.ARMS)}})
pilot.save_json(OUT / 'swl-dose-repair.json', {
    'scope': 'separate instrumentation repair on the same two exposed synthetic roots',
    'raw_sha256': sha(raw), 'freeze_sha256': sha(OUT / 'swl-dose-repair-freeze.json'),
    'offline_report_source_sha256': sha(Path(__file__)),
    'offline_report_reason': 'native job completed and saved raw arrays; JSON report recovered offline after boolean serialization error',
    'panels': panels,
})
print(panels)
