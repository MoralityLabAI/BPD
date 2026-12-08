"""Separate AdamW / upstream Prime RL Muon contrast on fresh Dory roots."""

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from research.bpd_foundations.rlt_pi01.prime_cpu import orthogonalize
from .gym import REV2, digest, labels, losses, rollout, score, sync, teacher
from .thermal import cooldown


UPSTREAM = '0c846e03b025a65b3c9a62a439f547a48ecc938a'
OPTIMIZER_BLOB = '2765af2357a9413b338de5391b80ee4966d39720'
ROOTS = tuple(range(1261601, 1261613))
SMOKE = 1261699


def load_muon(checkout):
    commit = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    source = checkout / 'src/prime_rl/trainer/optim/muon.py'
    data = source.read_bytes().replace(b'\r\n', b'\n')
    blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
    if commit != UPSTREAM or blob != OPTIMIZER_BLOB:
        raise ValueError(f'Unexpected Prime RL optimizer source: {commit} {blob}')
    sys.path.insert(0, str(checkout / 'src'))
    spec = importlib.util.spec_from_file_location('dory_pinned_prime_muon', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Muon


def make_muon(cls, params):
    return cls([dict(params=params, algorithm='muon')], lr=.004, weight_decay=.01)


def parity(cls, device):
    generator = torch.Generator().manual_seed(28917)
    params = [torch.nn.Parameter(torch.randn(size, generator=generator).to(device))
              for size in ((4, 64), (64, 4), (4, 5))]
    expected = [p.detach().clone() for p in params]
    momentum = [torch.zeros_like(p) for p in params]
    opt = make_muon(cls, params)
    lr = torch.tensor(.004)
    wd = torch.tensor(.01)
    for step in range(5):
        for p, x, m in zip(params, expected, momentum):
            gradient = torch.randn(p.shape, generator=generator).to(device) if step else torch.zeros_like(p)
            p.grad = gradient
            m.mul_(.95).add_(gradient)
            direction = orthogonalize((m * .95 + gradient).bfloat16())
            x.mul_(1 - lr * wd).sub_(direction * (.2 * math.sqrt(max(x.shape)) * lr))
        opt.step()
        for p, x, m in zip(params, expected, momentum):
            torch.testing.assert_close(p, x, rtol=0, atol=0)
            torch.testing.assert_close(opt.state[p]['momentum'], m, rtol=0, atol=0)
    return dict(device=str(device), optimizer_steps=5, parameter_matrices=3,
                parameter_max_abs_error=0, momentum_max_abs_error=0)


def run_root(seed, device, cls, smoke):
    model, tokens, training, held, initial, teacher_loss, teacher_history = teacher(seed, 8 if smoke else 128)
    thash = digest(model)
    initial_hash = digest(initial)
    model.to(device)
    tokens = tokens.to(device)
    th, tl, ts = (tensor.to(device) for tensor in training)
    h, l, s = (tensor.to(device) for tensor in held)
    centers = torch.stack([tl[ts == bit].mean(0) for bit in range(2)])
    train_gold, train_target = labels(ts, tokens), labels(1-ts, tokens)
    gold, target = labels(s, tokens), labels(1-s, tokens)
    with torch.no_grad():
        train_clean = rollout(model, th, tl, tokens, 1-ts, None).argmax(-1) == train_gold
        clean_logits = rollout(model, h, l, tokens, 1-s, None)
        clean = clean_logits.argmax(-1) == gold
    arrays = {name: value.cpu().numpy() for name, value in dict(
        H=h, L=l, state=s, tokens=tokens, gold=gold, counterfactual=target, clean_logits=clean_logits).items()}
    arrays['teacher_loss_history'] = np.asarray(teacher_history)
    arms = {}
    hits = {}
    for name in ('adamw', 'muon'):
        lens = copy.deepcopy(initial).to(device)
        opt = (torch.optim.AdamW(lens.parameters(), lr=.004, weight_decay=.01) if name == 'adamw'
               else make_muon(cls, lens.parameters()))

        def direction(state, bit, visit):
            return lens(state, bit)[-1]

        trace = []
        sync(device)
        start = time.perf_counter()
        for _ in range(2 if smoke else 96):
            z, reconstruction, target_center, _ = lens(tl, 1-ts)
            obs = (F.mse_loss(reconstruction, tl.flatten(1)/8)
                   + F.mse_loss(z[:, 0], (2*ts-1).float())
                   + F.mse_loss(target_center, centers[1-ts].flatten(1)/8))
            train_logits = rollout(model, th, tl, tokens, 1-ts, direction, True)
            cost = obs + 2*losses(train_logits, train_target).mean()
            trace.append(torch.stack((cost.detach(), obs.detach())))
            opt.zero_grad(set_to_none=True)
            cost.backward()
            opt.step()
        sync(device)
        elapsed = time.perf_counter() - start
        with torch.no_grad():
            logits, cert, states = rollout(model, h, l, tokens, 1-s, direction, True, True)
            train_logits = rollout(model, th, tl, tokens, 1-ts, direction, True)
            arms[name] = dict(score=score(logits, gold, target, clean), certificate=cert,
                              train=score(train_logits, train_gold, train_target, train_clean),
                              joint_loss=float(losses(train_logits, train_target).mean()),
                              seconds=elapsed, weight_sha256=digest(lens))
            hits[name] = (logits.argmax(-1) == target)[:, REV2].all(1)
            arrays[name+'_logits'] = logits.cpu().numpy()
            arrays[name+'_train_loss'] = torch.stack(trace).cpu().numpy()
            arrays.update({name+'_'+key: value.cpu().numpy() for key, value in states.items()})
    assert digest(model) == thash
    gain = int((hits['muon'] & ~hits['adamw']).sum())
    loss = int((~hits['muon'] & hits['adamw']).sum())
    return dict(seed=seed, teacher_sha256=thash, initial_lens_sha256=initial_hash, teacher_loss=teacher_loss,
                arms=arms, paired_gain=gain, paired_loss=loss, primary=(gain-loss)/len(s)), arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', required=True, type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--mode', required=True, choices=('cpu-parity', 'smoke', 'development'))
    parser.add_argument('--smoke-receipt', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cls = load_muon(args.checkout)
    with torch.compiler.set_stance('force_eager'):
        if args.mode == 'cpu-parity':
            print(json.dumps(parity(cls, torch.device('cpu'))))
            return
        lease = os.environ.get('VRAMORAMA_LEASE')
        if not lease or not torch.cuda.is_available() or args.out is None:
            parser.error('CUDA, the supervised VRAMorama lease and an output path are required')
        device = torch.device('cuda')
        free, total = torch.cuda.mem_get_info()
        assert free >= 3*2**30
        torch.cuda.set_per_process_memory_fraction(2*2**30/total)
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        identity = dict(upstream=UPSTREAM, blob=OPTIMIZER_BLOB,
                        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
        smoke = args.mode == 'smoke'
        if not smoke:
            if args.smoke_receipt is None:
                parser.error('a passing Prime CUDA smoke receipt is required')
            previous = json.loads(args.smoke_receipt.read_text())
            assert all(previous[key] == value for key, value in identity.items())
            assert previous['mode'] == 'smoke' and previous['cuda_parity']['parameter_max_abs_error'] == 0
        args.out.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        parity_records = dict(cpu_parity=parity(cls, torch.device('cpu')), cuda_parity=parity(cls, device))
        roots = []
        for seed in ((SMOKE,) if smoke else ROOTS):
            cooldown()
            result, arrays = run_root(seed, device, cls, smoke)
            output = args.out / f'raw-{seed}.npz'
            np.savez(output, **arrays)
            result['raw_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
            (args.out / f'root-{seed}.json').write_text(json.dumps(result, indent=2)+'\n')
            roots.append(result)
            print(seed, result['primary'], {name: arm['score']['rev2'] for name, arm in result['arms'].items()}, flush=True)
        receipt = dict(identity, **parity_records, roots=roots, mode=args.mode, lease_id=lease,
                       wall_seconds=time.monotonic()-started, peak_allocated=torch.cuda.max_memory_allocated(),
                       peak_reserved=torch.cuda.max_memory_reserved())
        (args.out / 'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    main()
