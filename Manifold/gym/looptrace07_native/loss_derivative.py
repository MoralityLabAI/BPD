"""Post-fit loss directional-derivative gate on one exposed Sudoku root."""
import argparse
import hashlib
import json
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
    p.add_argument('--fit-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    fit = json.loads((a.fit_dir/'receipt.json').read_text())
    if digest(a.checkpoint) != fit['checkpoint_sha256'] or digest(a.bundle) != fit['fixture_sha256'] or digest(a.fit_dir/'adapter.npz') != fit['adapter_sha256']:
        raise ValueError('provenance mismatch')
    row = json.loads(a.bundle.read_bytes())['shots'][0]
    validate(row['question'], row['answer'])
    m = trm.PureSudokuTRM.from_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=True), dtype=torch.float32).eval()
    m.requires_grad_(False)
    state = before_final(m, row['question'])
    with np.load(a.fit_dir/'adapter.npz', allow_pickle=False) as f:
        delta = torch.from_numpy(f['delta'].copy())
    labels = torch.tensor([int(c)-1 for c in row['answer']])
    mask = torch.tensor([q == '.' for q in row['question']])
    def loss(alpha):
        def hook(_module, inputs, output):
            return output + alpha * F.linear(inputs[0], delta)
        with m.layers[0].o_proj.register_forward_hook(hook):
            h = m.run_l_level(*state)
        return F.cross_entropy(m.digit_logits(h)[0, mask], labels[mask])
    with sdpa_kernel(SDPBackend.MATH):
        alpha = torch.tensor(0., requires_grad=True)
        derivative = torch.autograd.grad(loss(alpha), alpha)[0].item()
        checks = []
        with torch.no_grad():
            for eps in (.1, .03, .01):
                fd = (loss(torch.tensor(eps)).item() - loss(torch.tensor(-eps)).item())/(2*eps)
                checks.append({'eps': eps, 'fd': fd, 'absolute_error': abs(fd-derivative)})
    resolved = abs(derivative) > 1e-4 and any(abs(x['fd']) > 1e-4 for x in checks)
    passed = resolved and sum(x['absolute_error'] <= max(1e-4, .03*abs(derivative)) for x in checks) >= 2
    result = {'scope': 'exposed training-root post-fit directional numerical check; not a confirmation',
              'adapter_sha256': fit['adapter_sha256'], 'autograd': derivative, 'checks': checks,
              'resolved_signal': resolved, 'pass': passed}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'receipt.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result))
    if not passed:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
