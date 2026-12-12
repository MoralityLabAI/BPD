"""Separate same-root, same-batch instrumentation repair before the contest cutoff."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

import swl_ndif_donor as pilot
import swl_ndif_repair_math as math
from swl_ndif_parity import MODEL, OUT, SOURCE, VOCAB, sha


def main():
    if datetime.now(timezone.utc) >= datetime(2026, 12, 5, 11, 42, 45, tzinfo=timezone.utc):
        return
    setting = next(line for line in Path(sys.argv[1]).read_text().splitlines() if 'set_default_api_key(' in line)
    key = re.search(r'\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b', setting).group()
    os.environ.update(NDIF_API_KEY=key, NDIF_HOST='https://api.ndif.us', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    for name in ('HF_TOKEN', 'OPENAI_API_KEY', 'OPENROUTER_API_KEY', 'TINKER_API_KEY'):
        os.environ.pop(name, None)
    sys.path.insert(0, str(SOURCE))
    import lenses
    import nnsight
    import torch
    from nnsight import TransformersModel
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows, freeze = pilot.read_plan(tokenizer)
    receipt = {'prior_freeze_sha256': sha(freeze), 'prior_failed_pilot_sha256': sha(OUT / 'swl-ndif-donor-effects.json'),
               'source_sha256': sha(Path(__file__)), 'calibration_source_sha256': sha(Path(math.__file__)),
               'roots': list(pilot.ROOTS), 'arms': list(pilot.ARMS), 'visits': list(pilot.VISITS),
               'requested_postcast_l2': 1.0, 'dose_tolerance': .01, 'sham_atol': 1e-6,
               'intervention': 'donor and recipient states from paired NDIF traces with batch size four; clean/sham/donor/random lanes use identical recipient sequence in one forward; calibrate per-lane native cast without reading outcomes'}
    pilot.save_json(OUT / 'swl-dose-repair-freeze.json', receipt)
    nnsight.register(lenses)
    nnsight.register(math)
    model = TransformersModel(MODEL)
    assert [lenses.visit_address(model.config.text_config, v) for v in pilot.VISITS] == [(12, i) for i in range(3)]
    recs = [torch.tensor([row[3]]).repeat(4, 1) for row in rows]
    sources = [torch.tensor([row[4]]).repeat(4, 1) for row in rows]
    # Exactly the same two ordered standard-normal directions used in the primary pilot.
    noise = torch.from_numpy(np.random.default_rng(pilot.RNG_SEED).normal(size=(len(rows), 2304)).astype(np.float32))
    befores, afters, trajectories, final, donors = [], [], [], [], []
    with model.session(remote=True):
        for index, (rec, donor) in enumerate(zip(recs, sources, strict=True)):
            with model.trace({'input_ids': donor, 'attention_mask': torch.ones_like(donor)}) as trace:
                for _ in trace.iter[0]:
                    donor_h = lenses.layers(model)[12].input[0, -1].detach().clone()
                    donor_saved = donor_h.float().cpu()
            with model.trace({'input_ids': rec, 'attention_mask': torch.ones_like(rec)}) as trace:
                states = []
                for invocation in range(3):
                    for _ in trace.iter[invocation]:
                        if invocation == 0:
                            before = lenses.layers(model)[12].input[:, -1].detach().clone()
                            source = donor_h.float() - before[0].float()
                            natural = source.norm()
                            random_direction = noise[index].to(device=source.device)
                            written = torch.stack((before[0], before[1] + torch.zeros_like(before[1]),
                                                   math.calibrated(before[2], source, natural),
                                                   math.calibrated(before[3], random_direction, natural)))
                            lenses.layers(model)[12].input[:, -1] = written
                            before_saved = before.float().cpu()
                            after_saved = lenses.layers(model)[12].input[:, -1].detach().clone().float().cpu()
                        states.append(lenses.layers(model)[12].input[:, -1].detach().clone().float().cpu())
                logits = model.output.logits[:, -1, :VOCAB].float().detach().clone().cpu()
            befores.append(before_saved)
            afters.append(after_saved)
            trajectories.append(states)
            final.append(logits)
            donors.append(donor_saved)
        nnsight.save(befores)
        nnsight.save(afters)
        nnsight.save(trajectories)
        nnsight.save(final)
        nnsight.save(donors)
    before, after, logits, donor = (np.stack([x.numpy() for x in values]) for values in (befores, afters, final, donors))
    hidden = np.stack([np.stack([x.numpy() for x in row], axis=1) for row in trajectories])
    assert hidden.shape == (2, 4, 3, 2304) and logits.shape == (2, 4, VOCAB)
    assert all(np.isfinite(x).all() for x in (before, after, hidden, logits, donor))
    delivered = np.linalg.norm(after - before, axis=-1)
    probabilities = pilot.softmax(logits)
    discrepancy = 0.5 * np.abs(probabilities - probabilities[:, :1]).sum(axis=-1)
    propagation = np.linalg.norm(hidden - hidden[:, :1], axis=-1)
    raw = OUT / 'swl-dose-repair.npz'
    np.savez_compressed(raw, roots=pilot.ROOTS, arms=pilot.ARMS, visits=pilot.VISITS, donor=donor,
                        before=before, after=after, hidden=hidden, native_final_logits=logits)
    panels = []
    for i, row in enumerate(rows):
        prewrite = float(np.abs(before[i] - before[i, 0]).max())
        sham = float(np.abs(probabilities[i, 0] - probabilities[i, 1]).max())
        dose_pass = bool(np.all(np.abs(delivered[i, 2:] - 1.0) <= .01) and np.ptp(delivered[i, 2:]) <= .01)
        panels.append({'root': row[0], 'prewrite_max_abs_cross_arm': prewrite, 'clean_sham_max_abs_probability': sham,
                       'matched_native_dose_pass': dose_pass,
                       'comparison_eligible': dose_pass and prewrite == 0 and sham <= 1e-6 and delivered[i, 1] == 0,
                       'arms': {arm: {'delivered_l2': float(delivered[i, j]),
                                      'downstream_l2': dict(zip(map(str, pilot.VISITS), map(float, propagation[i, j]), strict=True)),
                                      'final_tv': float(discrepancy[i, j])} for j, arm in enumerate(pilot.ARMS)}})
    pilot.save_json(OUT / 'swl-dose-repair.json', {'scope': 'separate instrumentation repair on the same two exposed synthetic roots',
                                                'raw_sha256': sha(raw), 'panels': panels})
    print(panels, flush=True)


if __name__ == '__main__':
    main()
