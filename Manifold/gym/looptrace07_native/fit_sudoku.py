"""Fit a small TinyLoRA pulse on exposed Sudoku data, CPU engineering only."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mechinterp.loopscope02.scripts import trm_sudoku as trm
from .tinylora import TinyLoRA


def validate(question, answer):
    if len(question) != 81 or len(answer) != 81 or any(c not in '.123456789' for c in question):
        raise ValueError('invalid board shape or clues')
    if any(c not in '123456789' for c in answer):
        raise ValueError('invalid answer digits')
    if any(q != '.' and q != a for q, a in zip(question, answer)):
        raise ValueError('answer conflicts with clues')
    target = set('123456789')
    groups = [answer[9*r:9*r+9] for r in range(9)]
    groups += [''.join(answer[9*r+c] for r in range(9)) for c in range(9)]
    groups += [''.join(answer[9*(br+r)+bc+c] for r in range(3) for c in range(3)) for br in (0,3,6) for bc in (0,3,6)]
    if any(set(group) != target for group in groups):
        raise ValueError('answer is not a Sudoku solution')


def before_final(model, question):
    x = model.encode_inputs(trm.encode_questions([question], 'cpu'))
    h, l = model.init_states(1)
    with torch.no_grad():
        for hc in range(model.h_cycles):
            for _ in range(model.l_cycles):
                l = model.run_l_level(l, h + x)
            if hc < model.h_cycles - 1:
                h = model.run_l_level(h, l)
    return h, l


def logits(model, state, adapter=None, delivery=None):
    h, l = state
    module = model.layers[0].o_proj
    def hook(_module, inputs, output):
        requested = adapter(inputs[0])
        result = output + requested
        if delivery is not None:
            actual = result.detach() - output.detach()
            ref = requested.detach()
            norm = ref.norm().item()
            delivery.append({'requested_l2': norm, 'delivered_l2': actual.norm().item(),
                             'error_l2': (actual-ref).norm().item(),
                             'relative_l2': (actual-ref).norm().item()/norm if norm else None})
        return result
    handle = module.register_forward_hook(hook) if adapter is not None else None
    try:
        h = model.run_l_level(h, l)
        return model.digit_logits(h)
    finally:
        if handle is not None:
            handle.remove()


def score(logits_, question, answer):
    pred = logits_.argmax(-1)[0].add(1).tolist()
    mask = [i for i, q in enumerate(question) if q == '.']
    return {'correct_blanks': sum(pred[i] == int(answer[i]) for i in mask),
            'blank_count': len(mask), 'exact_board': ''.join(map(str, pred)) == answer}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--coordinates', type=int, default=4)
    p.add_argument('--rank', type=int, default=2)
    a = p.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(1)
    digest = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    if digest != trm.TRM_CHECKPOINTS['gaoxin492']['sha256']:
        raise ValueError('checkpoint mismatch')
    raw = a.bundle.read_bytes()
    bundle = json.loads(raw)
    train, dev = bundle['shots'][0], bundle['shots'][1]
    for row in (train, dev):
        validate(row['question'], row['answer'])
    if train['question'] == dev['question']:
        raise ValueError('training and development roots overlap')
    model = trm.PureSudokuTRM.from_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=False), dtype=torch.float32).eval()
    model.requires_grad_(False)
    weight = model.layers[0].o_proj.weight
    if a.coordinates not in (1, 2, 4, 8, 13, 32, 64) or a.rank not in (1, 2, 4, 8):
        raise ValueError('unsupported engineering sweep setting')
    coordinates = torch.nn.Parameter(torch.zeros(a.coordinates))
    adapter = TinyLoRA(weight, coordinates, rank=a.rank, seed=707)
    optimizer = torch.optim.Adam([coordinates], lr=.002)
    train_state = before_final(model, train['question'])
    dev_state = before_final(model, dev['question'])
    labels = torch.tensor([int(c)-1 for c in train['answer']])
    mask = torch.tensor([q == '.' for q in train['question']])
    with torch.no_grad():
        clean_train, clean_dev = logits(model, train_state), logits(model, dev_state)
        parity = []
        for row, assembled in ((train, clean_train), (dev, clean_dev)):
            x = model.encode_inputs(trm.encode_questions([row['question']], 'cpu'))
            h, l = model.init_states(1)
            h, l = model.act_step(h, l, x)
            parity.append(bool(torch.equal(model.digit_logits(h), assembled)))
        if not all(parity):
            raise RuntimeError('split execution differs from native ACT step')
        # Gate each rank/coordinate basis at the intended weight scale before fitting.
        generator = torch.Generator().manual_seed(17007)
        coordinates.copy_(torch.randn(a.coordinates, generator=generator))
        coordinates.mul_(.01 * weight.norm() / adapter.delta().norm())
        preflight_delivery = []
        logits(model, train_state, adapter, preflight_delivery)
        logits(model, dev_state, adapter, preflight_delivery)
        coordinates.zero_()
        preflight_pass = len(preflight_delivery) == 2 and all(
            x['relative_l2'] is not None and x['relative_l2'] <= .01 for x in preflight_delivery)
        if not preflight_pass:
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out/'receipt.json').write_text(json.dumps({'status':'PRETRAIN_DELIVERY_FAILED',
                'checkpoint_sha256':digest, 'coordinates':a.coordinates, 'rank_bound':a.rank,
                'preflight_delivery':preflight_delivery}, indent=2)+'\n')
            raise SystemExit(2)
    losses = []
    for _ in range(a.steps):
        optimizer.zero_grad(set_to_none=True)
        out = logits(model, train_state, adapter)
        loss = F.cross_entropy(out[0, mask], labels[mask])
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            norm = adapter.delta().norm()
            if norm > .01 * weight.norm():
                coordinates.mul_(.01 * weight.norm() / norm)
        losses.append(loss.item())
    with torch.no_grad():
        checks = []
        edited_train = logits(model, train_state, adapter, checks)
        edited_dev = logits(model, dev_state, adapter, checks)
        delta = adapter.delta().detach().cpu().numpy()
    passed = len(checks) == 2 and all(x['relative_l2'] is not None and x['relative_l2'] <= .01 for x in checks)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / 'adapter.npz', delta=delta, coordinates=coordinates.detach().numpy(),
                        u_sigma=adapter.u_sigma.numpy(), vh=adapter.vh.numpy(), projection=adapter.projection.numpy())
    singular = np.linalg.svd(delta, compute_uv=False)
    receipt = {'status': 'DELIVERY_PASSED' if passed else 'DELIVERY_FAILED',
               'scope': 'exposed development-only engineering; no population inference',
               'checkpoint_sha256': digest, 'fixture_sha256': hashlib.sha256(raw).hexdigest(),
               'adapter_sha256': hashlib.sha256((a.out/'adapter.npz').read_bytes()).hexdigest(),
               'site': 'layers.0.o_proj.weight', 'visit': 20, 'mode': 'single_visit',
               'rank_bound': a.rank, 'coordinates': a.coordinates, 'optimizer': 'Adam', 'learning_rate': .002,
               'training_steps': a.steps, 'losses': losses, 'relative_weight_frobenius': float(np.linalg.norm(delta)/weight.detach().norm().item()),
               'split_execution_digit_logits_exact': parity,
               'pretraining_delivery': preflight_delivery,
               'singular_values': singular.tolist(), 'delivery': checks,
               'train': {'question_sha256': hashlib.sha256(train['question'].encode()).hexdigest(), 'clean': score(clean_train, **{k: train[k] for k in ('question','answer')}), 'edited': score(edited_train, **{k: train[k] for k in ('question','answer')}) if passed else None},
               'dev': {'question_sha256': hashlib.sha256(dev['question'].encode()).hexdigest(), 'clean': score(clean_dev, **{k: dev[k] for k in ('question','answer')}), 'edited': score(edited_dev, **{k: dev[k] for k in ('question','answer')}) if passed else None},
               'elapsed_seconds': time.perf_counter()-started}
    (a.out/'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status': receipt['status'], 'train': receipt['train'], 'dev': receipt['dev'], 'seconds': receipt['elapsed_seconds']}))


if __name__ == '__main__':
    main()
