"""CPU-only native Sudoku TRM weight-edit delivery gate (one arm per process)."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mechinterp.loopscope02.scripts import trm_sudoku as trm
from .tinylora import TinyLoRA, normalize_delta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dtype', choices=['fp32', 'bf16'], required=True)
    parser.add_argument('--mode', choices=['zero', 'pulse', 'persistent'], required=True)
    parser.add_argument('--edit', choices=['rank1', 'tiny'], default='rank1')
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(1)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != trm.TRM_CHECKPOINTS['gaoxin492']['sha256']:
        raise ValueError('checkpoint hash mismatch')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    dtype = torch.float32 if args.dtype == 'fp32' else torch.bfloat16
    model = trm.PureSudokuTRM.from_state_dict(state, dtype=dtype).eval()
    module = model.layers[0].o_proj
    # Fixed untrained engineering edits; no behavioral fitting is performed.
    gen = torch.Generator().manual_seed(7001)
    if args.edit == 'tiny':
        coordinates = torch.nn.Parameter(torch.randn(4, generator=gen))
        adapter = TinyLoRA(module.weight, coordinates, rank=2, seed=7002)
        delta = adapter.delta().detach()
        rank = 2
    else:
        left = torch.randn(module.weight.shape[0], generator=gen)
        right = torch.randn(module.weight.shape[1], generator=gen)
        delta = torch.outer(left / left.norm(), right / right.norm())
        rank = 1
    delta = normalize_delta(delta, module.weight, .01)
    if abs(float(delta.norm()/module.weight.float().norm()) - .01) > 1e-6:
        raise RuntimeError('fixed-dose normalization failed')
    active_delta = delta.to(dtype)
    calls = []

    def hook(_module, inputs, output):
        index = len(calls)
        active = args.mode == 'persistent' or (args.mode == 'pulse' and index == 0)
        requested = F.linear(inputs[0].float(), delta) if active else torch.zeros_like(output, dtype=torch.float32)
        added = F.linear(inputs[0], active_delta) if active else torch.zeros_like(output)
        edited = output + added
        actual = edited.float() - output.float()
        n = requested.norm().item()
        error = (actual - requested).norm().item()
        calls.append({'visit': index, 'active': active, 'requested_l2': n,
                      'delivered_l2': actual.norm().item(), 'error_l2': error,
                      'relative_l2': error / n if n else None,
                      'zero_exact': bool(torch.equal(edited, output)) if not active else None})
        return edited

    # Public illustrative Sudoku; used only to exercise the mechanism.
    question = '53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79'
    with torch.inference_mode():
        x = model.encode_inputs(trm.encode_questions([question], 'cpu'))
        zh, zl = model.init_states(1)
        clean_h, _ = model.act_step(zh, zl, x)
        clean_logits = model.digit_logits(clean_h)
        zh, zl = model.init_states(1)
        with module.register_forward_hook(hook):
            zh, zl = model.act_step(zh, zl, x)
        logits = model.digit_logits(zh)
    if len(calls) != model.h_cycles * (model.l_cycles + 1):
        raise RuntimeError('unexpected recurrent visit count')
    active = [row for row in calls if row['active']]
    passed = all(row['relative_l2'] <= .01 for row in active) and all(row['zero_exact'] for row in calls if not row['active'])
    clean_parity = bool(torch.equal(clean_logits, logits)) if args.mode == 'zero' else None
    if args.mode == 'zero' and not clean_parity:
        passed = False
    print(json.dumps({'scope': 'engineering delivery only; no causal or task claim',
                      'checkpoint_sha256': digest, 'dtype': args.dtype, 'mode': args.mode,
                      'site': 'layers.0.o_proj.weight', 'edit': args.edit, 'rank_bound': rank,
                      'trainable_coordinates': 4 if args.edit == 'tiny' else 0,
                      'relative_weight_frobenius': delta.norm().item() / module.weight.float().norm().item(),
                      'threshold': .01, 'delivery_pass': passed, 'calls': calls,
                      'zero_full_logits_exact': clean_parity,
                      'logits_sha256': hashlib.sha256(logits.contiguous().numpy().tobytes()).hexdigest(),
                      'elapsed_seconds': time.perf_counter() - started}, indent=2))


if __name__ == '__main__':
    main()
