"""Native RLT gradient export and local Theta-200M sampled tangent probe.

Run from a full BPD checkout. No network downloads or confirmation.
CUDA requires the separately admitted lease and external watchdog.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def sha_stream(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def verify_checkpoint(checkpoint, manifest):
    """Require an exact, fully SHA-256-locked local file inventory."""
    data = json.loads(manifest.read_text(encoding='utf8'))
    entries = data['files']
    expected = {}
    for entry in entries:
        rel = Path(entry['path'])
        if rel.is_absolute() or '..' in rel.parts or not rel.parts:
            raise ValueError('unsafe checkpoint manifest path')
        key = rel.as_posix()
        if key in expected or len(entry['sha256']) != 64:
            raise ValueError('duplicate path or invalid checkpoint hash')
        expected[key] = entry['sha256'].lower()
    actual = {p.relative_to(checkpoint).as_posix() for p in checkpoint.rglob('*')
              if p.is_file() and p.resolve() != manifest.resolve()}
    if not expected or actual != set(expected):
        raise ValueError('checkpoint manifest does not cover the exact file inventory')
    for name, wanted in expected.items():
        if sha_stream(checkpoint / name) != wanted:
            raise ValueError('checkpoint hash mismatch: '+name)
    return sha_stream(manifest)

def admitted_lease(lease, ledger):
    return bool(lease and any(x.get('id') == lease and x.get('state') == 'admitted'
                and x.get('vram_mib', 0) >= 3072 for x in ledger.get('leases', [])))

def check_cuda_lease(lease, executable):
    if not lease or os.environ.get('VRAMORAMA_LEASE') != lease:
        raise ValueError('lease must match the inherited VRAMorama lease')
    ledger = json.loads(subprocess.check_output([str(executable), 'leases', '--json'], text=True, timeout=10))
    if not admitted_lease(lease, ledger):
        raise ValueError('live 3 GiB VRAMorama lease not admitted')
    if not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    free, total = torch.cuda.mem_get_info()
    if free < 3*2**30:
        raise ValueError('less than 3 GiB free before Theta load')
    torch.cuda.set_per_process_memory_fraction(min(1., 2*2**30/total))
    torch.cuda.reset_peak_memory_stats()

def parity_metrics(reference, candidate, atol=2e-4, rtol=2e-4):
    if len(reference) != len(candidate):
        raise ValueError('parity sample count mismatch')
    return dict(passed=all(torch.allclose(a, b, atol=atol, rtol=rtol)
                           for a,b in zip(reference,candidate)),
                max_abs=max(float((a-b).abs().max()) for a,b in zip(reference,candidate)),
                atol=atol, rtol=rtol)


def configure():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def theta_config_compat(theta_module):
    """Tell Transformers that the pinned ThetaConfig has required constructor args."""
    config_class = getattr(theta_module, 'ThetaConfig', None)
    if config_class is None:
        return 'not applicable to synthetic adapter'
    config_class.has_no_defaults_at_init = True
    return 'ThetaConfig.has_no_defaults_at_init=True; serialization compatibility only'


def export(out, smoke):
    from research.bpd_foundations.rlt01.lens import Lens
    from research.bpd_foundations.rlt_gpu01.gym import teacher, rollout, labels, losses, digest
    torch.manual_seed(1261890)
    lens = Lens().float().eval()
    keys = sorted(dict(lens.named_parameters()))
    params = tuple(dict(lens.named_parameters())[k] for k in keys)
    state = {k: v.detach().clone() for k, v in sorted(lens.state_dict().items())}
    assert sum(x.numel() for x in params) == 532
    torch.save(state, out / "base.pt")
    fit_roots = [1261891, 1261892] if smoke else list(range(1261801, 1261813))
    dev_roots = [1261893, 1261894] if smoke else list(range(1261813, 1261825))
    records = []
    groups = {}
    for name, roots in (("fit", fit_roots), ("dev", dev_roots)):
        g, ids = [], []
        for seed in roots:
            m, tokens, _, rows, _, _, _ = teacher(seed, 8 if smoke else 128)
            h, l, s = rows
            assert len(s) == 128
            th = digest(m)
            for a in range(0, 16 if smoke else 128, 8):
                sl = slice(a, a+8)
                target = 1-s[sl]
                logits = rollout(m, h[sl], l[sl], tokens, target, lambda x,y,j: lens(x,y)[-1], False)
                loss = losses(logits, labels(target, tokens)).mean()
                grad = torch.cat([v.detach().flatten() for v in torch.autograd.grad(loss, params)])
                if not torch.isfinite(grad).all() or grad.norm() == 0:
                    raise ValueError(f"nonfinite or zero gradient at root {seed}, chunk {a}")
                g.append(grad.numpy()); ids.append(seed)
            assert digest(m) == th
            records.append(dict(seed=seed, teacher_sha256=th, group=name))
            print(seed, name, flush=True)
        groups[name+"_gradients"] = np.stack(g)
        groups[name+"_roots"] = np.array(ids)
    assert all(torch.equal(lens.state_dict()[k], v) for k,v in state.items())
    np.savez(out / "gradients.npz", **groups)
    receipt = dict(scope="engineering smoke" if smoke else "fresh development observational geometry", keys=keys, shapes=[list(state[k].shape) for k in keys], base_sha256=sha(out/"base.pt"), gradients_sha256=sha(out/"gradients.npz"), roots=records, torch=str(torch.__version__), source_sha256=sha(Path(__file__)))
    (out/"export.json").write_text(json.dumps(receipt, indent=2)+"\n")


def probe(out, inputs, checkpoint, lape_file, checkpoint_manifest, device, lease, vramorama):
    # Based on the pinned upstream notebooks/train.ipynb differentiable path.
    import theta
    from theta import WeightSpacePipeline
    from theta.windowing import Window, to_state_dict
    compatibility = theta_config_compat(theta)
    rec = json.loads((inputs/"export.json").read_text())
    if rec["base_sha256"] != sha(inputs/"base.pt") or rec["gradients_sha256"] != sha(inputs/"gradients.npz"):
        raise ValueError("input hash mismatch")
    state = torch.load(inputs/"base.pt", weights_only=True, map_location="cpu")
    lape = torch.load(lape_file, weights_only=True, map_location="cpu")
    keys = rec["keys"]
    if sorted(state) != keys or [list(state[k].shape) for k in keys] != rec["shapes"] or set(lape) != set(state):
        raise ValueError("state/LAPE schema mismatch")
    if not all(torch.is_tensor(v) and v.ndim == 1 and v.numel() >= 512 and torch.isfinite(v).all() for v in lape.values()):
        raise ValueError("invalid LAPE")
    if not checkpoint.is_dir():
        raise ValueError("local Theta checkpoint directory required")
    manifest_hash = verify_checkpoint(checkpoint, checkpoint_manifest)
    if device.type == 'cuda':
        check_cuda_lease(lease, vramorama)
    started = time.monotonic()
    pipeline = WeightSpacePipeline.from_pretrained(str(checkpoint.resolve()), local_files_only=True, use_amp=False).to("cpu")
    pipeline.model.float().eval().requires_grad_(False)
    windows = pipeline.prepare_state(state, lape)
    if len(windows) != 1:
        raise ValueError("one window required for this small lens")
    w = windows[0]
    n = int(w.mask.any(dim=-1).sum())
    w = Window(w.tokens[:n], w.mask[:n], w.pos[:n], {k:v[:n] for k,v in w.signals.items()})
    with torch.no_grad():
        z0 = pipeline.model.encode([w.tokens], [w.pos], signals=[w.signals])[0].cpu().float()

    def decode(z):
        model_device = next(pipeline.model.parameters()).device
        pos = w.pos[None].to(model_device)
        signals = {k:v[None].to(model_device) for k,v in w.signals.items()}
        # Upstream tokenizer reconstructs its structural indices on CPU.
        # The device transfer remains differentiable for latent VJPs.
        t = pipeline.model.decode(z[None].to(model_device), pos, signals=signals)[0].to('cpu')
        decoded = to_state_dict([Window(t, w.mask, w.pos)], state, pipeline.tokenizer)
        if set(decoded) != set(keys) or any(decoded[k].shape != state[k].shape for k in keys):
            raise ValueError("decoded state schema mismatch")
        return torch.cat([decoded[k].flatten() for k in keys])

    gen = torch.Generator().manual_seed(1261895)
    directions = torch.randn((z0.numel(), 16), generator=gen, dtype=z0.dtype)
    directions = torch.linalg.qr(directions, mode="reduced").Q.T.reshape(16, *z0.shape)
    parity = None
    if device.type == 'cuda':
        with torch.no_grad():
            cpu_z = z0.clone()
            cpu_values = [decode(cpu_z), decode(cpu_z+.015*directions[0])]
        pipeline.model.to(device)
        with torch.no_grad():
            gpu_z = pipeline.model.encode([w.tokens], [w.pos], signals=[w.signals])[0]
            gpu_values = [decode(cpu_z.to(device)), decode((cpu_z+.015*directions[0]).to(device))]
        parity = parity_metrics([cpu_z,*cpu_values], [gpu_z.cpu(),*gpu_values])
        np.savez(out/'parity_raw.npz', cpu_z=cpu_z.numpy(), cuda_z=gpu_z.cpu().numpy(),
                 cpu_decode0=cpu_values[0].numpy(), cpu_decode1=cpu_values[1].numpy(),
                 cuda_decode0=gpu_values[0].numpy(), cuda_decode1=gpu_values[1].numpy())
        parity['raw_sha256'] = sha(out/'parity_raw.npz')
        if not parity['passed']:
            (out/'parity_failure.json').write_text(json.dumps(parity, indent=2)+'\n')
            raise RuntimeError('CPU/CUDA FP32 parity failed')
        z0 = cpu_z.to(device)
        directions = directions.to(device)
    with torch.no_grad():
        d0 = decode(z0)
        base = torch.cat([state[k].flatten() for k in keys])
        # Subtract first, so zero latent displacement is exactly zero in FP32.
        assert torch.equal(base + (decode(z0)-d0), base)
        columns = []
        for u in directions:
            j1 = (decode(z0+.03*u)-decode(z0-.03*u))/.06
            j2 = (decode(z0+.015*u)-decode(z0-.015*u))/.03
            columns.append(torch.stack([j1,j2]))
        both = torch.stack(columns, dim=-1)
    j = both[1]
    half_error = float((both[0]-j).norm()/j.norm().clamp_min(1e-12))
    z = z0.detach().clone().requires_grad_(True)
    v = torch.randn(base.shape, generator=gen)
    back = torch.autograd.grad((decode(z)*v).sum(), z)[0]
    exact = (directions.flatten(1) @ back.flatten()).cpu()
    approx = v @ j
    vjp_error = float((exact-approx).norm()/exact.norm().clamp_min(1e-12))
    np.savez(out/"jacobian_raw.npz", jacobian=j.detach().numpy(), coarse=both[0].numpy(), z0=z0.cpu().numpy(), directions=directions.cpu().numpy(), v=v.numpy(), vjp=exact.detach().numpy(), finite_difference=approx.detach().numpy())
    receipt = dict(input_sha256=rec["gradients_sha256"], base_sha256=rec["base_sha256"], lape_sha256=sha(lape_file), checkpoint_manifest_sha256=manifest_hash, jacobian_sha256=sha(out/"jacobian_raw.npz"), theta_parameter_count=sum(p.numel() for p in pipeline.model.parameters()), n_tokens=n, latent_shape=list(z0.shape), half_step_relative_error=half_error, vjp_relative_error=vjp_error, exact_residual_init=True, compatibility=compatibility, dtype=str(z0.dtype), device=str(device), lease_id=lease, cpu_cuda_parity=parity, wall_seconds=time.monotonic()-started, peak_allocated=torch.cuda.max_memory_allocated() if device.type=='cuda' else None, peak_reserved=torch.cuda.max_memory_reserved() if device.type=='cuda' else None, torch=str(torch.__version__), source_sha256=sha(Path(__file__)))
    receipt["engineering_pass"] = bool(torch.isfinite(j).all() and half_error <= .05 and vjp_error <= .05)
    (out/"probe.json").write_text(json.dumps(receipt, indent=2)+"\n")
    if not receipt["engineering_pass"]:
        raise RuntimeError("finite difference/VJP gate failed; preserve receipt")
    with np.load(inputs/"gradients.npz", allow_pickle=False) as data:
        np.savez(out/"geometry_input.npz", jacobian=j.detach().numpy(), **{k:data[k] for k in data.files})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["export", "probe"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--inputs", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--lape", type=Path)
    p.add_argument("--checkpoint-manifest", type=Path)
    p.add_argument("--device", choices=['cpu','cuda'], default='cpu')
    p.add_argument("--lease-id")
    p.add_argument("--vramorama", type=Path)
    a = p.parse_args()
    configure()
    if a.mode == "probe" and not all((a.inputs, a.checkpoint, a.lape, a.checkpoint_manifest)):
        p.error("probe requires --inputs, --checkpoint, --lape and --checkpoint-manifest")
    if a.mode == 'probe' and a.device == 'cuda' and not all((a.lease_id,a.vramorama)):
        p.error('CUDA requires --lease-id and --vramorama')
    a.out.mkdir(parents=True, exist_ok=False)
    if a.mode == "export":
        export(a.out, a.smoke)
    else:
        probe(a.out, a.inputs, a.checkpoint, a.lape, a.checkpoint_manifest,
              torch.device(a.device), a.lease_id, a.vramorama)


if __name__ == "__main__":
    main()
