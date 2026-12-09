"""Pinned upstream MoLT models and autoregressive prefix-cache interventions.

Set MOLT_SOURCE to an external checkout of the pinned upstream revision. This
module does not vendor upstream code. All four arms use fixed-loop inference;
the interventions act on an already-computed prefix cache, before a shared
continuation. They do not replace the same-token residual at a loop boundary.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import torch


UPSTREAM_COMMIT = "16eac5a8af0ebdc72d1b1a3e38ff8fa6ddea5ac5"
UPSTREAM_URL = "https://github.com/hustvl/MoLT"
ARMS = ("residual", "molt_r", "molt_kv", "umolt")
_UPSTREAM = None


def load_upstream():
    """Load the exact external checkout, rejecting changed model source files."""
    global _UPSTREAM
    if _UPSTREAM is not None:
        return _UPSTREAM
    location = os.environ.get("MOLT_SOURCE")
    if not location:
        raise RuntimeError("Set MOLT_SOURCE to the upstream MoLT checkout at " + UPSTREAM_COMMIT)
    root = Path(location).expanduser().resolve()
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != UPSTREAM_COMMIT:
        raise RuntimeError(f"MoLT source revision is {head}; expected {UPSTREAM_COMMIT}")
    paths = ["language_tasks/BlaGPT/bla_gpt/molt.py",
             "language_tasks/BlaGPT/bla_gpt/u_molt.py",
             "language_tasks/BlaGPT/bla_gpt/utils.py", "libs/mola_triton"]
    changed = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--", *paths], text=True)
    if changed.strip():
        raise RuntimeError("Pinned upstream model files have local changes: " + changed)
    sys.path.insert(0, str(root / "language_tasks/BlaGPT"))
    try:
        plain = importlib.import_module("bla_gpt.molt")
        ushaped = importlib.import_module("bla_gpt.u_molt")
    except ModuleNotFoundError as exc:
        if exc.name == "coqpit":
            raise RuntimeError("Install coqpit==0.0.17 in the execution environment") from exc
        raise
    for module in (plain, ushaped):
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError("A different bla_gpt import shadows the pinned MoLT checkout")
    _UPSTREAM = (plain, ushaped)
    return _UPSTREAM


def make_model(arm: str, seed: int, hidden: int = 32, layers: int = 2,
               loops: int = 2, vocab_size: int = 8, block_size: int = 128,
               **overrides):
    """Return a CPU FP32 model with explicit, equally weighted loop supervision.

    ``layers`` is the total shared stack depth. U-MoLT uses floor(layers/2)
    encoder layers and the remainder as decoder layers. Width-matched arms have
    differing parameter counts; callers should report the measured counts.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; choose from {ARMS}")
    if arm == "umolt" and layers < 2:
        raise ValueError("U-MoLT requires at least one encoder and one decoder layer")
    plain, ushaped = load_upstream()
    cfg = dict(vocab_size=vocab_size, hidden_size=hidden, num_heads=4,
               num_kv_heads=2, intermediate_size=2 * hidden,
               block_size=block_size, sequence_length=block_size,
               num_loops=loops, num_eval_loops=loops,
               loop_loss_weights=[1.0] * loops, detach_loop_feedback=False,
               mola_backend="eager", compile_model=False)
    cfg.update(overrides)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arm == "umolt":
            model = ushaped.UMoLT(ushaped.UMoLTConfig(
                num_encoder_layers=layers // 2, num_decoder_layers=layers - layers // 2,
                **cfg))
        else:
            if arm == "residual":
                cfg["mola_layers"] = []
            cls = plain.MoLTKV if arm == "molt_kv" else plain.MoLTR
            model = cls(plain.MoLTConfig(num_layers=layers, **cfg))
    model._mlt01_arm = arm
    return model.float()


@torch.no_grad()
def prefill_fixed(model, tokens: torch.Tensor, loops: int | None = None):
    """Compute all prefix logits and its persistent fixed-loop cache."""
    return model.fixed_loop_step(tokens, model.new_fixed_loop_state(loops))


@torch.no_grad()
def continue_fixed(model, tokens: torch.Tensor, state: dict):
    """Extend an owned cache in place; clone it before evaluating another branch."""
    return model.fixed_loop_step(tokens, state)


def clone_state(value: Any):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: clone_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_state(item) for item in value)
    return value


def cache_components(state: dict) -> list[tuple[str, torch.Tensor]]:
    """Name each projected K or V tensor without changing its storage.

    Supports both fixed-loop and MoL states. Example names:
    sequence.loop0.layer1.k, encoder.loop1.layer0.v, decoder.layer0.k.
    """
    result = []
    for key, family in (("sequence_kv", "sequence"), ("encoder_kv", "encoder")):
        if key not in state:
            continue
        loops = state[key] if "num_loops" in state else [state[key]]
        for r, entries in enumerate(loops):
            for layer, pair in enumerate(entries):
                if pair is not None:
                    for channel, tensor in zip(("k", "v"), pair):
                        loop_name = f".loop{r}" if "num_loops" in state else ""
                        result.append((f"{family}{loop_name}.layer{layer}.{channel}", tensor))
    for layer, pair in enumerate(state.get("decoder_kv", [])):
        if pair is not None:
            for channel, tensor in zip(("k", "v"), pair):
                result.append((f"decoder.layer{layer}.{channel}", tensor))
    return result


def state_digest(state: dict) -> str:
    """SHA-256 of cache metadata and all stored tensor bytes."""
    digest = hashlib.sha256()
    digest.update(json.dumps({k: v for k, v in state.items()
                              if k not in ("sequence_kv", "encoder_kv", "decoder_kv")},
                             sort_keys=True).encode())
    for name, tensor in cache_components(state):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, str(array.dtype), list(array.shape)]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _matched_spherical_sham(x: torch.Tensor, y: torch.Tensor,
                            generator: torch.Generator):
    """Rotate donor endpoints around each recipient vector in FP64.

    For each row, preserve ||y|| and ||y-x||. The selected tensor component is
    one physical block, so unrelated rows and K/V tensors never share a dose.
    """
    x64, y64 = x.double(), y.double()
    output = torch.empty_like(x64)
    counts = {"zero_base": 0, "identical_endpoint": 0, "radial_endpoint": 0,
              "direction_fallback": 0}
    for row in range(x64.shape[0]):
        a, b = x64[row], y64[row]
        if torch.equal(a, b):
            output[row] = b
            counts["identical_endpoint"] += 1
            continue
        radius = torch.linalg.vector_norm(a)
        noise = torch.randn(a.shape, generator=generator, device=a.device, dtype=torch.float64)
        if radius.item() == 0.0:
            noise_norm = torch.linalg.vector_norm(noise)
            output[row] = noise * (torch.linalg.vector_norm(b) / noise_norm)
            counts["zero_base"] += 1
            continue
        unit = a / radius
        parallel = torch.dot(unit, b)
        perpendicular_radius = torch.linalg.vector_norm(b - parallel * unit)
        if perpendicular_radius.item() <= 1e-12 * max(1.0, torch.linalg.vector_norm(b).item()):
            output[row] = b
            counts["radial_endpoint"] += 1
            continue
        noise = noise - torch.dot(noise, unit) * unit
        noise_norm = torch.linalg.vector_norm(noise)
        if noise_norm.item() < 1e-12:
            noise = torch.zeros_like(unit)
            noise[torch.argmin(unit.abs())] = 1.0
            noise = noise - torch.dot(noise, unit) * unit
            noise_norm = torch.linalg.vector_norm(noise)
            counts["direction_fallback"] += 1
        output[row] = parallel * unit + perpendicular_radius * noise / noise_norm
    return output.to(x.dtype), counts


@torch.no_grad()
def graft_state(recipient: dict, donor: dict, *, positions: str = "all",
                channels: str = "kv", selector: str = "all",
                layers: list[int] | None = None,
                loop_indices: list[int] | None = None,
                sham_seed: int | None = None):
    """Clone the recipient and replace the selected historical cache entries.

    ``sham_seed`` replaces the donor endpoint by a random endpoint on the same
    recipient-centered displacement sphere and origin-centered radius sphere,
    separately for each selected tensor and batch row. All untouched values
    retain their exact bits. ``positions='last'`` selects the final prefix token.
    """
    if positions not in ("all", "last") or channels not in ("k", "v", "kv"):
        raise ValueError("positions must be all/last and channels k/v/kv")
    if selector not in ("all", "encoder", "decoder", "sequence"):
        raise ValueError("selector must be all/encoder/decoder/sequence")
    for key in ("position", "num_loops"):
        if recipient.get(key) != donor.get(key):
            raise ValueError(f"Donor and recipient differ in {key}")
    result = clone_state(recipient)
    original, target, output = map(lambda s: dict(cache_components(s)), (recipient, donor, result))
    if original.keys() != target.keys():
        raise ValueError("Donor and recipient cache layouts differ")
    selected = []
    totals = None
    count = 0
    max_radius_error = max_dose_error = 0.0
    max_radius_relative_error = max_dose_relative_error = 0.0
    degeneracies = {"zero_base": 0, "identical_endpoint": 0, "radial_endpoint": 0,
                   "direction_fallback": 0}
    generators = {}
    for name, base in original.items():
        if target[name].shape != base.shape or target[name].dtype != base.dtype:
            raise ValueError(f"Incompatible tensor {name}")
        if name.rsplit(".", 1)[1] not in channels:
            continue
        if selector != "all" and not name.startswith(selector + "."):
            continue
        layer = int(re.search(r"\.layer(\d+)\.", name).group(1))
        loop = re.search(r"\.loop(\d+)\.", name)
        if layers is not None and layer not in layers:
            continue
        if loop_indices is not None and (loop is None or int(loop.group(1)) not in loop_indices):
            continue
        index = (slice(None), slice(-1, None) if positions == "last" else slice(None))
        view = base[index]
        x = view.reshape(view.shape[0], -1)
        y = target[name][index].reshape(view.shape[0], -1)
        if sham_seed is None:
            replacement = y
        else:
            device_name = str(x.device)
            if device_name not in generators:
                generators[device_name] = torch.Generator(device=x.device).manual_seed(sham_seed)
            replacement, cases = _matched_spherical_sham(x, y, generators[device_name])
            for kind, n in cases.items():
                degeneracies[kind] += n
        output[name][index] = replacement.reshape_as(view)
        actual = output[name][index].reshape_as(x).double()
        x64, y64 = x.double(), y.double()
        stats = torch.stack((x64.square().sum(1), y64.square().sum(1),
                             actual.square().sum(1), (y64 - x64).square().sum(1),
                             (actual - x64).square().sum(1)), dim=1).cpu()
        totals = stats if totals is None else totals + stats
        radii, doses = stats[:, 1:3].sqrt(), stats[:, 3:5].sqrt()
        radius_error = (radii[:, 0] - radii[:, 1]).abs()
        dose_error = (doses[:, 0] - doses[:, 1]).abs()
        max_radius_error = max(max_radius_error, radius_error.max().item())
        max_dose_error = max(max_dose_error, dose_error.max().item())
        max_radius_relative_error = max(max_radius_relative_error,
                                       (radius_error / radii[:, 0].clamp_min(1e-30)).max().item())
        max_dose_relative_error = max(max_dose_relative_error,
                                     (dose_error / doses[:, 0].clamp_min(1e-30)).max().item())
        selected.append(name)
        count += x.shape[1]
    if totals is None:
        raise ValueError("The requested graft selected no cache entries")
    fields = ("base_radius", "donor_radius", "graft_radius", "donor_displacement", "graft_displacement")
    per_case = [dict(zip(fields, row)) | {"selected_count": count}
                for row in totals.sqrt().tolist()]
    receipt = dict(positions=positions, channels=channels, selector=selector,
                   layers=layers, loop_indices=loop_indices, sham_seed=sham_seed,
                   selected_components=selected, selected_count_per_case=count,
                   per_case=per_case, degeneracies=degeneracies,
                   max_component_radius_error=max_radius_error,
                   max_component_displacement_error=max_dose_error,
                   max_component_relative_radius_error=max_radius_relative_error,
                   max_component_relative_displacement_error=max_dose_relative_error,
                   recipient_sha256=state_digest(recipient), donor_sha256=state_digest(donor),
                   graft_sha256=state_digest(result))
    return result, receipt
