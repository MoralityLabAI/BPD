"""Matched, exposed-root native response and finite-difference diagnostic."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from mechinterp.loopscope02.scripts import trm_sudoku as trm
from .fit_sudoku import before_final, validate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    checkpoint_hash = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != trm.TRM_CHECKPOINTS['gaoxin492']['sha256']:
        raise ValueError('checkpoint mismatch')
    model = trm.PureSudokuTRM.from_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=False), dtype=torch.float32).eval()
    model.requires_grad_(False)
    bundle_bytes = a.bundle.read_bytes()
    row = json.loads(bundle_bytes)['shots'][1]
    validate(row['question'], row['answer'])
    state = before_final(model, row['question'])
    delta = torch.tensor(np.load(a.adapter)['delta'])
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    generator = torch.Generator().manual_seed(1707)
    q1 = torch.linalg.qr(torch.randn(delta.shape[0], 2, generator=generator)).Q
    q2 = torch.linalg.qr(torch.randn(delta.shape[1], 2, generator=generator)).Q
    sham = (q1 * s[:2]) @ q2.T
    def forward(scale, direction, record=None):
        def hook(_module, inputs, output):
            requested = F.linear(inputs[0], direction) * scale
            edited = output + requested
            if record is not None:
                actual = (edited-output).detach()
                ref = requested.detach()
                n = ref.norm().item()
                record.append({'requested_l2': n, 'relative_l2': (actual-ref).norm().item()/n if n else None})
            return edited
        handle = model.layers[0].o_proj.register_forward_hook(hook)
        try:
            return model.run_l_level(*state)
        finally:
            handle.remove()
    with sdpa_kernel(SDPBackend.MATH):
        scalar = torch.tensor(0., requires_grad=True)
        try:
            _, tangent = torch.autograd.functional.jvp(lambda t: forward(t, delta), scalar, torch.ones_like(scalar))
            jvp_error = None
        except Exception as e:
            tangent = None
            jvp_error = f'{type(e).__name__}: {e}'
        rows = {}
        arrays = {}
        with torch.no_grad():
            clean = forward(torch.tensor(0.), delta)
            for name, direction, scale in [('edit', delta, 1.), ('negative', delta, -1.), ('sham', sham, 1.), ('fd_plus', delta, .1), ('fd_minus', delta, -.1)]:
                delivery = []
                h = forward(torch.tensor(scale), direction, delivery)
                displacement = h-clean
                # Orthogonal row space of the complete output head; conditional BPD is not fitted here.
                basis = torch.linalg.qr(model.lm_head.weight.T, mode='reduced').Q
                visible = (displacement @ basis) @ basis.T
                residual = displacement-visible
                denom = displacement.square().sum().item()
                rows[name] = {'delivery': delivery, 'displacement_l2': displacement.norm().item(),
                              'visible_energy_fraction': visible.square().sum().item()/denom if denom else None,
                              'residual_energy_fraction': residual.square().sum().item()/denom if denom else None,
                              'projection_closure_l2': (displacement-visible-residual).norm().item()}
                arrays[name] = displacement.numpy()
            fd = torch.tensor((arrays['fd_plus']-arrays['fd_minus'])/.2)
            if tangent is not None:
                jvp_error = (fd-tangent).norm().item()/max(tangent.norm().item(), 1e-30)
                arrays['jvp'] = tangent.detach().numpy()
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out/'responses.npz', **arrays, sham_delta=sham.numpy())
    receipt = {'scope': 'exposed-root engineering; no behavioral or manifold hypothesis test',
               'checkpoint_sha256': checkpoint_hash, 'fixture_sha256': hashlib.sha256(bundle_bytes).hexdigest(),
               'adapter_sha256': hashlib.sha256(a.adapter.read_bytes()).hexdigest(),
               'response_sha256': hashlib.sha256((a.out/'responses.npz').read_bytes()).hexdigest(),
               'direction_singular_values': s[:2].tolist(), 'sham_singular_values': torch.linalg.svdvals(sham)[:2].tolist(),
               'jvp_relative_fd_error': jvp_error, 'fd_radius': .1, 'rows': rows,
               'elapsed_seconds': time.perf_counter()-start}
    (a.out/'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'jvp_relative_fd_error': jvp_error, 'rows': rows, 'seconds': receipt['elapsed_seconds']}))


if __name__ == '__main__':
    main()
