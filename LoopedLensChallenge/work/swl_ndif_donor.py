"""Frozen SWL01 same-root NDIF-only donor and matched-random physical pilot."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from swl_ndif_parity import BANK, MODEL, OUT, SOURCE, VOCAB, id_hash, sha


LAYER = 12
VISITS = (12, 24, 36)
ARMS = ('clean', 'zero_sham', 'donor', 'matched_random')
ROOTS = tuple(f'SWL01-INKLING-SPRINT-20261205/evaluation/{i:04}' for i in range(2))
RNG_SEED = 20261205
DOSE_TOLERANCE = 0.01
SHAM_ATOL = 1e-6


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_plan(tokenizer):
    source_bank = BANK / 'public/evaluation.jsonl'
    manifest = json.loads((BANK / 'manifest.json').read_bytes())
    assert sha(source_bank) == manifest['files']['public\\evaluation.jsonl']
    index = {row['case_id']: row for row in map(json.loads, source_bank.read_bytes().splitlines())}
    rows = []
    for root in ROOTS:
        recipient, donor = (index[f'{root}/E{i}/table/action'] for i in (1, 2))
        assert recipient['root_id'] == donor['root_id'] == root
        assert recipient['split'] == donor['split'] == 'evaluation'
        assert recipient['presentation'] == donor['presentation'] == 'table'
        assert recipient['target_query'] == donor['target_query'] == 'action'
        assert (recipient['evidence_stage'], donor['evidence_stage']) == (1, 2)
        ids = [tokenizer(row['model_input'], add_special_tokens=False)['input_ids'] for row in (recipient, donor)]
        rows.append((root, recipient['case_id'], donor['case_id'], *ids))
    freeze = {
        'scope': 'two fixed synthetic SWL01 research evaluation pairs; mechanistic physical pilot, no SAE or contest readout',
        'source_bank_sha256': sha(source_bank), 'program_sha256': sha(Path(__file__).with_name('swl_ndif_donor_base.py')),
        'hook_source_sha256': sha(SOURCE / 'lenses.py'), 'requested_model': MODEL,
        'remote_weight_hash': None, 'target_position': 'final token, no special tokens',
        'source_visit': 12, 'downstream_visits': [24, 36], 'arms': list(ARMS),
        'dose_rule': 'min(1.0, 0.25 * same-root NDIF donor delta norm), matched pre-cast; audit native delivered L2 within 1%',
        'random': 'seeded standard-normal orientation normalized to the same requested L2', 'random_seed': RNG_SEED,
        'sham_probability_and_baseline_state_atol': SHAM_ATOL, 'relative_dose_tolerance': DOSE_TOLERANCE,
        'roots': [{'root': root, 'recipient_id': recip, 'donor_id': donor,
                   'recipient_token_sha256': id_hash(rec_ids), 'donor_token_sha256': id_hash(don_ids)}
                  for root, recip, donor, rec_ids, don_ids in rows],
    }
    path = OUT / 'swl-ndif-donor-freeze.json'
    if path.exists():
        assert json.loads(path.read_bytes()) == freeze
    else:
        save_json(path, freeze)
    return rows, path


def softmax(logits):
    shifted = logits.astype(np.float64) - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def paired_capture(model, rows, torch, nnsight, lenses):
    recipient_inputs = [torch.tensor([row[3]]) for row in rows]
    donor_inputs = [torch.tensor([row[4]]) for row in rows]
    recipient_states, donor_states, donor_logits = [], [], []
    with model.session(remote=True):
        for recipient, donor in zip(recipient_inputs, donor_inputs, strict=True):
            with model.trace({'input_ids': recipient, 'attention_mask': torch.ones_like(recipient)}) as trace:
                for _ in trace.iter[0]:
                    h = lenses.layers(model)[LAYER].input[0, -1].float().detach().clone().cpu()
            recipient_states.append(h)
            with model.trace({'input_ids': donor, 'attention_mask': torch.ones_like(donor)}) as trace:
                for _ in trace.iter[0]:
                    h = lenses.layers(model)[LAYER].input[0, -1].float().detach().clone().cpu()
                final = model.output.logits[0, -1, :VOCAB].float().detach().clone().cpu()
            donor_states.append(h)
            donor_logits.append(final)
        nnsight.save(recipient_states)
        nnsight.save(donor_states)
        nnsight.save(donor_logits)
    recipient = np.stack([x.numpy() for x in recipient_states])
    donor = np.stack([x.numpy() for x in donor_states])
    logits = np.stack([x.numpy() for x in donor_logits])
    assert recipient.shape == donor.shape == (len(rows), 2304)
    assert logits.shape == (len(rows), VOCAB)
    assert np.isfinite(recipient).all() and np.isfinite(donor).all() and np.isfinite(logits).all()
    return recipient_inputs, recipient, donor, logits


def intervention(model, inputs, deltas, torch, nnsight, lenses):
    edits = [[torch.from_numpy(vec.copy()) for vec in root] for root in deltas]
    captures, before_rows, after_rows, final_rows, dtypes = [], [], [], [], []
    with model.session(remote=True):
        for ids, root_edits in zip(inputs, edits, strict=True):
            root_states, root_before, root_after, root_logits, root_dtypes = [], [], [], [], []
            for index, delta in enumerate(root_edits):
                with model.trace({'input_ids': ids, 'attention_mask': torch.ones_like(ids)}) as trace:
                    states, befores, afters, types = [], [], [], []
                    for invocation in range(len(VISITS)):
                        for _ in trace.iter[invocation]:
                            h = lenses.layers(model)[LAYER].input[0, -1]
                            if invocation == 0:
                                before = h.detach().clone()
                                befores.append(before.float().cpu())
                                types.append(str(before.dtype))
                                if index != 0:
                                    lenses.layers(model)[LAYER].input[0, -1] = before + delta.to(before.device, before.dtype)
                                afters.append(lenses.layers(model)[LAYER].input[0, -1].detach().clone().float().cpu())
                            states.append(lenses.layers(model)[LAYER].input[0, -1].detach().clone().float().cpu())
                    logits = model.output.logits[0, -1, :VOCAB].float().detach().clone().cpu()
                root_states.append(states)
                root_before.append(befores)
                root_after.append(afters)
                root_logits.append(logits)
                root_dtypes.append(types)
            captures.append(root_states)
            before_rows.append(root_before)
            after_rows.append(root_after)
            final_rows.append(root_logits)
            dtypes.append(root_dtypes)
        nnsight.save(captures)
        nnsight.save(before_rows)
        nnsight.save(after_rows)
        nnsight.save(final_rows)
        nnsight.save(dtypes)
    vectors = np.stack([np.stack([np.stack([v.numpy() for v in row]) for row in group]) for group in captures])
    assert all(len(hooks) == 1 for group in before_rows for hooks in group)
    assert all(len(hooks) == 1 for group in after_rows for hooks in group)
    before = np.stack([np.stack([r[0].numpy() for r in group]) for group in before_rows])
    after = np.stack([np.stack([r[0].numpy() for r in group]) for group in after_rows])
    final = np.stack([np.stack([v.numpy() for v in group]) for group in final_rows])
    return vectors, before, after, final, dtypes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-only', action='store_true')
    parser.add_argument('--credential', type=Path)
    args = parser.parse_args()
    if not args.freeze_only:
        if args.credential is None:
            raise ValueError('NDIF credential file required for the authorized run')
        setting = next(line for line in args.credential.read_text().splitlines() if 'set_default_api_key(' in line)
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
    rows, freeze_path = read_plan(tokenizer)
    if args.freeze_only:
        return
    import swl_ndif_donor_extension as extension
    try:
        fitted, supplement_status = extension.qualify(tokenizer, rows)
    except (AssertionError, ImportError, KeyError, OSError, ValueError) as exc:
        fitted = None
        supplement_status = f'NDIF fit provenance gate failed ({type(exc).__name__})'
    if fitted is None:
        save_json(OUT / 'swl-ndif-donor-supplement.json', {'status': supplement_status})
    started = time.monotonic()
    nnsight.register(lenses)
    model = TransformersModel(MODEL)
    assert [lenses.visit_address(model.config.text_config, visit) for visit in VISITS] == [(LAYER, j) for j in range(3)]
    inputs, recipient, donor, donor_logits = paired_capture(model, rows, torch, nnsight, lenses)
    delta = donor - recipient
    donor_norm = np.linalg.norm(delta, axis=-1)
    assert (donor_norm > 0).all()
    dose = np.minimum(1.0, 0.25 * donor_norm)
    noise = np.random.default_rng(RNG_SEED).normal(size=delta.shape).astype(np.float32)
    noise *= (dose / np.linalg.norm(noise, axis=-1))[:, None]
    donor_edit = delta * (dose / donor_norm)[:, None]
    zeros = np.zeros_like(delta)
    deltas = np.stack([zeros, zeros, donor_edit, noise], axis=1)
    plan_path = OUT / 'swl-ndif-donor-dose.npz'
    np.savez_compressed(plan_path, proposed_deltas=deltas, requested_l2=dose, recipient=recipient,
                        donor=donor, donor_full_logits=donor_logits)
    states, before, after, logits, dtypes = intervention(model, inputs, deltas, torch, nnsight, lenses)
    assert states.shape == (len(rows), len(ARMS), len(VISITS), 2304)
    assert before.shape == after.shape == (len(rows), len(ARMS), 2304)
    assert logits.shape == (len(rows), len(ARMS), VOCAB)
    assert all(np.isfinite(value).all() for value in (states, before, after, logits))
    actual_delta = after - before
    delivered = np.linalg.norm(actual_delta, axis=-1)
    downstream = np.linalg.norm(states - states[:, :1], axis=-1)
    probs = softmax(logits)
    total_variation = 0.5 * np.abs(probs - probs[:, :1]).sum(axis=-1)
    results = []
    for i, row in enumerate(rows):
        baseline_gap = float(np.abs(before[i] - recipient[i]).max())
        sham_gap = float(np.abs(probs[i, 0] - probs[i, 1]).max())
        parity = baseline_gap <= SHAM_ATOL and sham_gap <= SHAM_ATOL and delivered[i, 1] == 0
        dose_pass = np.abs(delivered[i, 2:] - dose[i]) <= (DOSE_TOLERANCE * dose[i])
        dose_pass &= abs(delivered[i, 2] - delivered[i, 3]) <= DOSE_TOLERANCE * dose[i]
        results.append({'root': row[0], 'dose_plan_l2': float(dose[i]), 'donor_full_l2': float(donor_norm[i]),
                        'matched_native_dose_pass': bool(dose_pass.all()), 'captured_recipient_max_abs': baseline_gap,
                        'full_vocabulary_sham_max_abs_probability': sham_gap, 'identity_sham_pass': bool(parity),
                        'comparison_eligible': bool(parity and dose_pass.all()),
                        'arms': {name: {'native_dtype': dtypes[i][j][0], 'delivered_l2': float(delivered[i, j]),
                                        'l2_at_visits_vs_clean': dict(zip(map(str, VISITS), map(float, downstream[i, j]), strict=True)),
                                        'final_tv_vs_clean': float(total_variation[i, j]),
                                        'final_greedy_token': int(logits[i, j].argmax())}
                                 for j, name in enumerate(ARMS)}})
    out = OUT / 'swl-ndif-donor-effects.npz'
    np.savez_compressed(out, ids=np.array(ROOTS), arms=np.array(ARMS), visits=np.array(VISITS), source_before=before,
                        source_after=after, activations=states, native_final_logits=logits)
    receipt = {'completed': True, 'model_id': MODEL, 'remote_weight_hash': None, 'elapsed_seconds': time.monotonic()-started,
               'executed_program_sha256': sha(Path(__file__)),
               'freeze_sha256': sha(freeze_path), 'numeric_plan_sha256': sha(plan_path), 'native_effect_sha256': sha(out),
               'scope': 'NDIF-native same-root donor vs random orientation; no SAE dictionary, contest score or causal semantic claim',
               'paired_outcomes': results}
    save_json(OUT / 'swl-ndif-donor-effects.json', receipt)
    print(receipt, flush=True)
    extension.effects(fitted, model, inputs, recipient, donor, deltas, dose, torch, nnsight, lenses, rows)


if __name__ == '__main__':
    main()
