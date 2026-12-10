"""BPD-NR02: Numerical perturbation amplification gym for exposed root 1262410.

Preserves the exact RLT-GPU-04 96-step optimization schedules, FP32 arithmetic,
intervention geometry, and 14 evaluation arms while adding:
  - Phase 1: 12 shared-checkpoint GPU controls (coherent A, coherent B, crossed A/B x3)
  - Phase 2: 90 numerical perturbations (2 families x 5 scales x (1 measured + 8 random))
  - Phase 3: Pre-refit frozen-lens sensitivity probe + full post-refit instrumentation
             capturing recurrent state deltas, latent/tangent changes, optimizer/grad
             trajectories, chord errors, top-two margins, argmax flips, baseline
             selection transitions, 14-arm outcomes, and amplification ratios.

Scope: exposed-root (1262410) engineering diagnostic only. Confirmation remains sealed
and the original GPU04 scientific verdict remains unchanged.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.bpd_foundations.fdn03.causal import PureSudokuTRM, head, roster
from research.bpd_foundations.rlt01.lens import Lens, RESET, REV
from research.bpd_foundations.rlt_gpu01.gym import (
    REV2,
    digest,
    labels,
    losses,
    score,
    sync,
    transition,
)
from research.bpd_foundations.rlt_gpu01.thermal import cooldown
from research.bpd_foundations.rlt_gpu04.experiment import (
    ARMS,
    CANDIDATES,
    FIXED,
    GRID,
    Allocator,
    parity,
    select_fixed,
    shuffle_indices,
    steer,
)
from research.bpd_foundations.rlt_gpu04.gym import source_digest as gpu04_source_digest

ROOT_SEED = 1262410
EXPECTED_SHA_A = "6feecd356d899bebb69fc014030c147ffa88e4af34a2c81fb36968419c647aaf"
EXPECTED_SHA_B = "d5fa3b6f2f6536b6b563dd5b26de2fc8c0f6e13c62658376db7e7146957b747b"
EXPECTED_CORE_LF_SHA = "f98816de5df5bd5b1b4c297ced1b2642870c3469e49cd55bcb5669c46fc68b63"

SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
SCALE_TAGS = {0.25: "0p25", 0.5: "0p50", 1.0: "1p00", 2.0: "2p00", 4.0: "4p00"}
FAMILIES = ("teacher_weights", "prefix_states")
DIRECTIONS = ("measured", *(f"rand{i}" for i in range(8)))
TRAJ_CHECKPOINTS = (0, 1, 2, 4, 8, 16, 32, 64, 95)
KEY_TRAIN_ARMS = ("grid0", "grid4", "constant", "adaptive")
KEY_HELD_ARMS = ("clean", "grid0", "grid4", "constant", "adaptive", "shuffle")
PREFIX_FLOAT_KEYS = ("train_H", "train_L", "held_H", "held_L")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_core_digest() -> str:
    """OS-independent LF-normalized SHA-256 of pinned GPU04/GPU01/RLT01/FDN03/TRM core files."""
    repo = Path(__file__).resolve().parents[4]
    paths = (
        "research/bpd_foundations/rlt_gpu04/experiment.py",
        "research/bpd_foundations/rlt_gpu01/gym.py",
        "research/bpd_foundations/rlt01/lens.py",
        "research/bpd_foundations/fdn03/causal.py",
        "mechinterp/loopscope02/scripts/trm_sudoku.py",
    )
    h = hashlib.sha256()
    for p in paths:
        h.update(p.encode())
        h.update((repo / p).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def nr02_source_digest() -> str:
    base = Path(__file__).resolve().parent
    h = hashlib.sha256()
    h.update(b"core:"); h.update(canonical_core_digest().encode())
    for name in ("gym.py", "supervise.py", "analyze.py"):
        p = base / name
        if p.exists():
            h.update(name.encode())
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def runtime_environment(device: torch.device) -> dict[str, Any]:
    return dict(
        device=str(device),
        gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        python=platform.python_version(),
        numpy=np.__version__,
    )


def _check_finite_array(name: str, arr: np.ndarray) -> None:
    if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
        raise ValueError(f"nonfinite value in {name}")


def load_bundle(path: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    """Load a verified NR01 CPU checkpoint NPZ bundle into plain NumPy/PyTorch structures."""
    sha = file_sha256(path)
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError(f"bundle SHA-256 mismatch for {path}: got {sha}, expected {expected_sha256}")
    with np.load(path, allow_pickle=False) as z:
        tokens = np.array(z["00_identity/tokens"], copy=True)
        teacher_weights: dict[str, np.ndarray] = {}
        for k in sorted(k for k in z.files if k.startswith("03_teacher_final/weight.")):
            wname = k.split("03_teacher_final/weight.", 1)[1]
            arr = np.array(z[k], copy=True)
            _check_finite_array(k, arr)
            if arr.dtype != np.float32:
                raise ValueError(f"unexpected dtype for {k}: {arr.dtype}")
            teacher_weights[wname] = arr
        history = np.array(z["03_teacher_final/history"], copy=True)
        _check_finite_array("03_teacher_final/history", history)
        prefix: dict[str, np.ndarray] = {}
        for k in ("train_H", "train_L", "train_state", "held_H", "held_L", "held_state"):
            arr = np.array(z[f"04_prefix_states/{k}"], copy=True)
            _check_finite_array(f"04_prefix_states/{k}", arr)
            prefix[k] = arr
        lens_weights: dict[str, np.ndarray] = {}
        for k in sorted(k for k in z.files if k.startswith("05_lens_init/weight.")):
            wname = k.split("05_lens_init/weight.", 1)[1]
            arr = np.array(z[k], copy=True)
            _check_finite_array(k, arr)
            if arr.dtype != np.float32:
                raise ValueError(f"unexpected dtype for {k}: {arr.dtype}")
            lens_weights[wname] = arr
    if tokens.shape != (6,) or tokens.dtype != np.int64:
        raise ValueError(f"invalid tokens shape/dtype: {tokens.shape}/{tokens.dtype}")
    if prefix["train_H"].shape != (40, 2, 32) or prefix["held_H"].shape != (128, 2, 32):
        raise ValueError("unexpected prefix state shapes")
    return dict(
        path=str(path),
        sha256=sha,
        tokens=tokens,
        teacher_weights=teacher_weights,
        history=history,
        prefix=prefix,
        lens_weights=lens_weights,
    )


def verify_bundle_pair(bundle_a: dict[str, Any], bundle_b: dict[str, Any]) -> None:
    """Verify A and B share identical discrete inputs, labels, and initial lens weights."""
    if not np.array_equal(bundle_a["tokens"], bundle_b["tokens"]):
        raise ValueError("tokens differ between A and B")
    for k in ("train_state", "held_state"):
        if not np.array_equal(bundle_a["prefix"][k], bundle_b["prefix"][k]):
            raise ValueError(f"discrete state {k} differs between A and B")
    if set(bundle_a["teacher_weights"]) != set(bundle_b["teacher_weights"]):
        raise ValueError("teacher parameter key sets differ")
    for k in sorted(bundle_a["teacher_weights"]):
        if bundle_a["teacher_weights"][k].shape != bundle_b["teacher_weights"][k].shape:
            raise ValueError(f"teacher shape mismatch for {k}")
    if set(bundle_a["lens_weights"]) != set(bundle_b["lens_weights"]):
        raise ValueError("lens parameter key sets differ")
    for k in sorted(bundle_a["lens_weights"]):
        if not np.array_equal(bundle_a["lens_weights"][k], bundle_b["lens_weights"][k]):
            raise ValueError(f"initial lens weight {k} differs between A and B")


def restore_teacher(weights: dict[str, np.ndarray]) -> PureSudokuTRM:
    m = PureSudokuTRM(
        hidden_size=32, num_heads=4, l_layers=1, h_cycles=1, l_cycles=1, puzzle_emb_len=1, seq_len=1
    ).cpu().float()
    sd = {k: torch.from_numpy(np.array(v, copy=True)) for k, v in weights.items()}
    m.load_state_dict(sd, strict=True)
    m.eval().requires_grad_(False)
    return m


def restore_lens(weights: dict[str, np.ndarray]) -> Lens:
    lens = Lens().cpu().float()
    sd = {k: torch.from_numpy(np.array(v, copy=True)) for k, v in weights.items()}
    lens.load_state_dict(sd, strict=True)
    return lens


def measure_displacement(bundle_a: dict[str, Any], bundle_b: dict[str, Any]) -> dict[str, Any]:
    """Measure exact tensor displacement Delta = B - A in float64 for both families."""
    def _family_stats(dict_a: dict[str, np.ndarray], dict_b: dict[str, np.ndarray], keys: list[str]) -> dict[str, Any]:
        per_tensor: dict[str, dict[str, Any]] = {}
        sq_total = 0.0
        a_sq_total = 0.0
        max_total = 0.0
        active = 0
        for k in keys:
            xa = dict_a[k].astype(np.float64)
            xb = dict_b[k].astype(np.float64)
            d = xb - xa
            l2 = float(np.linalg.norm(d))
            mx = float(np.max(np.abs(d)))
            an = float(np.linalg.norm(xa))
            sq_total += float(np.sum(d * d))
            a_sq_total += float(np.sum(xa * xa))
            max_total = max(max_total, mx)
            if l2 > 0.0:
                active += 1
            per_tensor[k] = dict(
                shape=list(dict_a[k].shape),
                l2=l2,
                max_abs=mx,
                base_l2=an,
                rel_l2=l2 / (an + 1e-30),
                active=bool(l2 > 0.0),
            )
        total_l2 = math.sqrt(sq_total)
        return dict(
            total_l2=total_l2,
            total_max_abs=max_total,
            base_total_l2=math.sqrt(a_sq_total),
            rel_total_l2=total_l2 / (math.sqrt(a_sq_total) + 1e-30),
            active_tensors=active,
            total_tensors=len(keys),
            per_tensor=per_tensor,
        )

    tw_keys = sorted(bundle_a["teacher_weights"].keys())
    return dict(
        teacher_weights=_family_stats(bundle_a["teacher_weights"], bundle_b["teacher_weights"], tw_keys),
        prefix_states=_family_stats(bundle_a["prefix"], bundle_b["prefix"], list(PREFIX_FLOAT_KEYS)),
    )


def _det_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def apply_perturbation(
    bundle_a: dict[str, Any],
    bundle_b: dict[str, Any],
    family: str,
    scale: float,
    direction: str,
    root_seed: int = ROOT_SEED,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Return perturbed (teacher_weights, prefix_dict, perturbation_metadata).

    Per-tensor norm-matching ensures every active tensor's random direction matches
    scale * ||B_k - A_k||_2 (and untouched zero-delta tensors stay exact), so both
    per-tensor and global family L2 norms match before FP32 rounding. Realized FP32
    displacements after rounding are recorded explicitly.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family: {family}")
    if direction not in DIRECTIONS:
        raise ValueError(f"unknown direction: {direction}")
    if not (math.isfinite(scale) and scale >= 0.0):
        raise ValueError(f"invalid scale: {scale}")

    tw = {k: np.array(v, copy=True) for k, v in bundle_a["teacher_weights"].items()}
    px = {k: np.array(v, copy=True) for k, v in bundle_a["prefix"].items()}

    if family == "teacher_weights":
        src_a, src_b, dst = bundle_a["teacher_weights"], bundle_b["teacher_weights"], tw
        keys = sorted(src_a.keys())
    else:
        src_a, src_b, dst = bundle_a["prefix"], bundle_b["prefix"], px
        keys = list(PREFIX_FLOAT_KEYS)

    target_sq = 0.0
    realized_sq = 0.0
    measured_sq = 0.0
    dot_measured = 0.0
    realized_max = 0.0
    per_tensor: dict[str, dict[str, Any]] = {}

    for k in keys:
        xa = src_a[k].astype(np.float64)
        xb = src_b[k].astype(np.float64)
        delta_ab = xb - xa
        norm_ab = float(np.linalg.norm(delta_ab))
        target_norm = scale * norm_ab
        if norm_ab == 0.0 or scale == 0.0:
            pert = np.array(src_a[k], copy=True)
        elif direction == "measured":
            pert = (xa + scale * delta_ab).astype(np.float32)
        else:
            rng = np.random.Generator(np.random.PCG64(_det_seed(root_seed, family, f"{scale:.6f}", direction, k)))
            u = rng.standard_normal(size=xa.shape)
            un = float(np.linalg.norm(u))
            if un == 0.0:
                raise ValueError(f"zero random vector for {k}")
            delta = (target_norm / un) * u
            pert = (xa + delta).astype(np.float32)
        _check_finite_array(f"{family}/{k}", pert)
        dst[k] = pert

        real_d = pert.astype(np.float64) - xa
        real_l2 = float(np.linalg.norm(real_d))
        real_mx = float(np.max(np.abs(real_d)))
        target_sq += target_norm * target_norm
        realized_sq += real_l2 * real_l2
        measured_sq += norm_ab * norm_ab
        dot_measured += float(np.sum(real_d * delta_ab))
        realized_max = max(realized_max, real_mx)
        per_tensor[k] = dict(
            target_l2=target_norm,
            realized_l2=real_l2,
            realized_max_abs=real_mx,
            ratio=real_l2 / target_norm if target_norm > 0 else 1.0,
        )

    # Verify discrete states untouched
    for dk in ("train_state", "held_state"):
        if not np.array_equal(px[dk], bundle_a["prefix"][dk]):
            raise ValueError(f"discrete state {dk} mutated")

    target_l2 = math.sqrt(target_sq)
    realized_l2 = math.sqrt(realized_sq)
    measured_l2 = math.sqrt(measured_sq)
    cos_measured = (
        dot_measured / (realized_l2 * measured_l2) if (realized_l2 > 0 and measured_l2 > 0) else 0.0
    )
    meta = dict(
        family=family,
        scale=float(scale),
        direction=direction,
        target_l2=target_l2,
        realized_l2=realized_l2,
        realized_max_abs=realized_max,
        realized_to_target_ratio=realized_l2 / target_l2 if target_l2 > 0 else 1.0,
        cosine_to_measured=float(cos_measured),
        per_tensor=per_tensor,
    )
    return tw, px, meta


def _tangent_vec(x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    r = x.norm(dim=-1, keepdim=True)
    u = x / r
    t = d - (d * u).sum(-1, keepdim=True) * u
    return t / t.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def instrumented_rollout(
    m: PureSudokuTRM,
    h: torch.Tensor,
    l: torch.Tensor,
    tokens: torch.Tensor,
    target: torch.Tensor,
    direction,
    alpha: torch.Tensor,
    record: bool = False,
    capture_trace: bool = False,
):
    """Exact GPU04 rollout arithmetic, optionally capturing recurrent states & chord errors."""
    n = len(l)
    if alpha.shape != (n,) or not bool((torch.isfinite(alpha) & (alpha >= 0) & (alpha <= 1)).all()):
        raise ValueError("invalid allocation")
    if record:
        original_h = h.clone()
        original_head = head(m, h).clone()
    rad = l.norm(dim=-1, keepdim=True)
    first = rad * alpha[:, None, None]
    second = rad * (1 - alpha[:, None, None])
    dir0 = None
    tan0 = None
    if direction is None:
        first = torch.zeros_like(first)
        second = torch.zeros_like(second)
        ll = l
    else:
        dir0 = direction(l, target, 0)
        ll = steer(l, dir0, first)
        if capture_trace:
            tan0 = _tangent_vec(l, dir0)
    op = tokens[2:6].repeat_interleave(n).reshape(-1, 1)
    a, b = m.act_step(h.repeat(4, 1, 1), ll.repeat(4, 1, 1), m.encode_inputs(op))
    one = head(m, a)[:, -1].reshape(4, n, -1).transpose(0, 1)
    if record:
        original_a = a.clone()
        original_a_head = head(m, a).clone()
    t = torch.cat([transition(target, i) for i in range(4)])
    dir1 = None
    tan1 = None
    if direction is None:
        bb = b
    else:
        dir1 = direction(b, t, 1)
        bb = steer(b, dir1, second.repeat(4, 1, 1))
        if capture_trace:
            tan1 = _tangent_vec(b, dir1)
    aa = a.reshape(4, n, *h.shape[1:]).repeat_interleave(4, 0).flatten(0, 1)
    b2 = bb.reshape(4, n, *l.shape[1:]).repeat_interleave(4, 0).flatten(0, 1)
    a2, b2_out = m.act_step(aa, b2, m.encode_inputs(op.repeat(4, 1)))
    two = head(m, a2)[:, -1].reshape(16, n, -1).transpose(0, 1)
    logits = torch.cat((one, two), 1)
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("nonfinite native logits")
    if not record:
        return logits

    d0 = (ll - l).norm(dim=-1, keepdim=True)
    d1 = (bb - b).norm(dim=-1, keepdim=True)
    radius0_err = float((ll.norm(dim=-1, keepdim=True) - rad).abs().max())
    radius1_err = float((bb.norm(dim=-1) - b.norm(dim=-1)).abs().max())
    chord0_err = float((d0 - first).abs().max())
    chord1_err = float((d1 - second.repeat(4, 1, 1)).abs().max())
    total_chord_err = float(
        (d0.repeat(4, 1, 1) + d1 - (rad.repeat(4, 1, 1) if direction is not None else 0)).abs().max()
    )
    geometry = max(radius0_err, radius1_err, chord0_err, chord1_err, total_chord_err)
    same_h = bool(torch.equal(h, original_h) and torch.equal(a, original_a))
    head_error = float(
        torch.maximum((head(m, h) - original_head).abs().max(), (head(m, a) - original_a_head).abs().max())
    )
    if geometry > 1e-4 or not same_h or head_error != 0:
        raise ValueError(f"delivery certificate failed: geom={geometry} same_h={same_h} head={head_error}")
    cert = dict(
        geometry=geometry,
        radius0_err=radius0_err,
        radius1_err=radius1_err,
        chord0_err=chord0_err,
        chord1_err=chord1_err,
        total_chord_err=total_chord_err,
        h_equal=same_h,
        head=head_error,
    )
    states = dict(L0=ll, H1=a, L1=b, L1_edit=bb, H2=a2, L2=b2_out)
    if capture_trace:
        states["dir0"] = dir0
        states["tan0"] = tan0
        states["dir1"] = dir1
        states["tan1"] = tan1
    return logits, cert, states


def _tensor_diff_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    d = a.astype(np.float64) - b.astype(np.float64)
    l2 = float(np.linalg.norm(d))
    rms = float(math.sqrt(float(np.mean(d * d))))
    mx = float(np.max(np.abs(d)))
    bn = float(np.linalg.norm(b.astype(np.float64)))
    an = float(np.linalg.norm(a.astype(np.float64)))
    cos = float(np.sum(a.astype(np.float64) * b.astype(np.float64)) / (an * bn + 1e-30))
    return dict(l2=l2, rms=rms, max_abs=mx, rel_l2=l2 / (bn + 1e-30), cosine=cos)


def logit_diagnostics(logits: np.ndarray, ref_logits: np.ndarray | None = None) -> dict[str, Any]:
    """Top-two logit margins and argmax flips vs reference logits."""
    # logits shape: (N, 20, 11)
    top2 = np.partition(logits.astype(np.float64), -2, axis=-1)[..., -2:]
    margins = top2[..., 1] - top2[..., 0]
    rev2_margins = margins[:, REV2]
    out: dict[str, Any] = dict(
        margin_mean=float(margins.mean()),
        margin_min=float(margins.min()),
        margin_p05=float(np.quantile(margins, 0.05)),
        margin_median=float(np.median(margins)),
        margin_lt_0p1=int((margins < 0.1).sum()),
        margin_lt_0p5=int((margins < 0.5).sum()),
        margin_lt_1p0=int((margins < 1.0).sum()),
        rev2_margin_mean=float(rev2_margins.mean()),
        rev2_margin_min=float(rev2_margins.min()),
        rev2_margin_p05=float(np.quantile(rev2_margins, 0.05)),
    )
    if ref_logits is not None:
        pred = logits.argmax(-1)
        ref_pred = ref_logits.argmax(-1)
        flips = pred != ref_pred
        ref_top2 = np.partition(ref_logits.astype(np.float64), -2, axis=-1)[..., -2:]
        ref_margins = ref_top2[..., 1] - ref_top2[..., 0]
        diff = logits.astype(np.float64) - ref_logits.astype(np.float64)
        flip_ref_margins = ref_margins[flips]
        out.update(
            logit_l2_diff=float(np.linalg.norm(diff)),
            logit_rms_diff=float(math.sqrt(float(np.mean(diff * diff)))),
            logit_max_abs_diff=float(np.max(np.abs(diff))),
            flips_total=int(flips.sum()),
            flips_rev2=int(flips[:, REV2].sum()),
            flips_reset=int(flips[:, RESET].sum()),
            positions_total=int(flips.size),
            flipped_ref_margin_mean=float(flip_ref_margins.mean()) if flip_ref_margins.size else None,
            flipped_ref_margin_median=float(np.median(flip_ref_margins)) if flip_ref_margins.size else None,
            flipped_ref_margin_max=float(flip_ref_margins.max()) if flip_ref_margins.size else None,
        )
    return out


def _flatten_params(module: nn.Module) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().reshape(-1) for p in module.parameters()])


def _grad_norm_l2(module: nn.Module) -> float:
    sq = 0.0
    for p in module.parameters():
        if p.grad is not None:
            g = p.grad.detach()
            sq += float((g * g).sum().item())
    return math.sqrt(sq)


def _train_selection_summary(values: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ranked = sorted(CANDIDATES, key=lambda n: (-values[n]["joint"], values[n]["ce"], CANDIDATES.index(n)))
    sel = ranked[0]
    runner = ranked[1]
    return dict(
        selected_fixed=sel,
        runner_up_fixed=runner,
        joint_margin_to_runner_up=int(values[sel]["joint"] - values[runner]["joint"]),
        ce_margin_to_runner_up=float(values[runner]["ce"] - values[sel]["ce"]),
        ranking=ranked,
        candidates=values,
    )


def evaluate_frozen_pipeline(
    m: PureSudokuTRM,
    lens: Lens,
    allocs: dict[str, Allocator],
    tokens: torch.Tensor,
    tr: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    dev: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    seed: int,
    device: torch.device,
    ref_snapshot: dict[str, Any] | None = None,
    capture_reference: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Evaluate all 7 train arms and 14 held arms with a frozen (lens, allocs) pair."""
    direction = lambda x, y, j: lens(x, y)[-1]

    def allocations(x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            **{name: x.new_full((len(x),), v) for name, v in zip(FIXED, GRID)},
            **{name: a(lens, x, y) for name, a in allocs.items()},
        }

    th, tl, ts = tr
    tr_target = 1 - ts
    tr_cf = labels(tr_target, tokens)

    train_values: dict[str, dict[str, Any]] = {}
    train_logit_diag: dict[str, Any] = {}
    snap_train_logits: dict[str, np.ndarray] = {}

    with torch.no_grad():
        train_z = lens(tl, tr_target)[0].cpu().numpy()
        train_alpha = allocations(tl, tr_target)
        for name, a in train_alpha.items():
            p = instrumented_rollout(m, th, tl, tokens, tr_target, direction, a)
            p_np = p.cpu().numpy()
            train_values[name] = dict(
                joint=int((p.argmax(-1) == tr_cf)[:, REV2].all(1).sum()),
                ce=float(losses(p, tr_cf).mean()),
                mean_alpha=float(a.mean()),
            )
            if name in KEY_TRAIN_ARMS:
                ref_p = ref_snapshot["train_logits"][name] if ref_snapshot is not None else None
                train_logit_diag[name] = logit_diagnostics(p_np, ref_p)
                if capture_reference:
                    snap_train_logits[name] = p_np

    train_sel = _train_selection_summary(train_values)
    selected = train_sel["selected_fixed"]

    h, l, s = dev
    target = 1 - s
    gold, cf = labels(s, tokens), labels(target, tokens)
    g = torch.Generator().manual_seed(seed + 50000)

    def noise(shape):
        return torch.randn(shape, generator=g).to(device)

    arms: dict[str, Any] = {}
    hits: dict[str, np.ndarray] = {}
    held_logit_diag: dict[str, Any] = {}
    state_diffs: dict[str, Any] = {}
    tangent_diffs: dict[str, Any] = {}
    snap_held_logits: dict[str, np.ndarray] = {}
    snap_states: dict[str, dict[str, np.ndarray]] = {}

    with torch.no_grad():
        held_z = lens(l, target)[0].cpu().numpy()
        a_map = allocations(l, target)
        ix = shuffle_indices(target)
        a_map["shuffle"] = a_map["adaptive"][ix]
        a_map["wrong_target"] = allocs["adaptive"](lens, l, s)
        a_map["clean"] = l.new_zeros(len(l))
        for j in range(4):
            a_map[f"sham{j}"] = a_map["adaptive"]

        clean_mask = instrumented_rollout(m, h, l, tokens, target, None, a_map["clean"]).argmax(-1) == gold

        for name in ARMS:
            d_fn = direction
            if name == "clean":
                d_fn = None
            elif name.startswith("sham"):
                d0, d1 = noise(l.shape), noise(l.repeat(4, 1, 1).shape)
                d_fn = lambda x, y, j, _d0=d0, _d1=d1: _d0 if j == 0 else _d1
            t_vec = s if name == "wrong_target" else target
            want_trace = name in KEY_HELD_ARMS
            p, cert, states = instrumented_rollout(
                m, h, l, tokens, t_vec, d_fn, a_map[name], record=True, capture_trace=want_trace
            )
            p_np = p.cpu().numpy()
            arms[name] = dict(
                score(p, gold, cf, clean_mask),
                certificate=cert,
                mean_alpha=float(a_map[name].mean()),
                std_alpha=float(a_map[name].std(unbiased=False)),
            )
            hits[name] = (p.argmax(-1) == cf)[:, REV2].all(1).cpu().numpy()

            if want_trace:
                ref_p = ref_snapshot["held_logits"][name] if ref_snapshot is not None else None
                held_logit_diag[name] = logit_diagnostics(p_np, ref_p)
                if capture_reference:
                    snap_held_logits[name] = p_np
                    snap_states[name] = {
                        k: v.cpu().numpy()
                        for k, v in states.items()
                        if v is not None
                    }
                if ref_snapshot is not None:
                    ref_s = ref_snapshot["states"][name]
                    state_diffs[name] = {
                        k: _tensor_diff_stats(states[k].cpu().numpy(), ref_s[k])
                        for k in ("L0", "H1", "L1", "L1_edit", "H2", "L2")
                    }
                    if name != "clean":
                        tangent_diffs[name] = {
                            k: _tensor_diff_stats(states[k].cpu().numpy(), ref_s[k])
                            for k in ("dir0", "tan0", "dir1", "tan1")
                            if states.get(k) is not None and k in ref_s
                        }

    x, y = hits["adaptive"], hits[selected]
    primary = float(x.mean() - y.mean())
    fixed_grid4_delta = float(x.mean() - hits["grid4"].mean())
    fixed_grid0_delta = float(x.mean() - hits["grid0"].mean())
    shuffle_delta = float(x.mean() - hits["shuffle"].mean())
    shams = [float(hits[f"sham{j}"].mean() - hits[f"sham{j+1}"].mean()) for j in (0, 2)]

    latent_diag: dict[str, Any] = dict(
        train_z_norm=float(np.linalg.norm(train_z)),
        held_z_norm=float(np.linalg.norm(held_z)),
    )
    if ref_snapshot is not None:
        latent_diag["train_z_diff"] = _tensor_diff_stats(train_z, ref_snapshot["train_z"])
        latent_diag["held_z_diff"] = _tensor_diff_stats(held_z, ref_snapshot["held_z"])

    result = dict(
        train_selection=train_sel,
        selected_fixed=selected,
        arms=arms,
        primary=primary,
        fixed_grid4_delta=fixed_grid4_delta,
        fixed_grid0_delta=fixed_grid0_delta,
        shuffle_delta=shuffle_delta,
        shams=shams,
        paired_gain=int((x & ~y).sum()),
        paired_loss=int((~x & y).sum()),
        train_logit_diagnostics=train_logit_diag,
        held_logit_diagnostics=held_logit_diag,
        latent_diagnostics=latent_diag,
        state_diffs=state_diffs,
        tangent_diffs=tangent_diffs,
    )

    snapshot = None
    if capture_reference:
        snapshot = dict(
            train_z=train_z,
            held_z=held_z,
            train_logits=snap_train_logits,
            held_logits=snap_held_logits,
            states=snap_states,
        )
    return result, snapshot


def run_single_fit(
    fit_spec: dict[str, Any],
    teacher_weights: dict[str, np.ndarray],
    prefix: dict[str, np.ndarray],
    lens_weights: dict[str, np.ndarray],
    tokens_np: np.ndarray,
    device: torch.device,
    steps: int = 96,
    frozen_ref: dict[str, Any] | None = None,
    capture_as_ref: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Execute one complete NR02 diagnostic fit (frozen-lens probe + full GPU04 refit)."""
    t0 = time.perf_counter()
    seed = int(fit_spec.get("seed", ROOT_SEED))

    m = restore_teacher(teacher_weights).to(device)
    tokens = torch.from_numpy(np.array(tokens_np, copy=True)).to(device)
    lens = restore_lens(lens_weights).to(device)
    thash = digest(m)
    initial_lens_hash = digest(lens)

    tr = (
        torch.from_numpy(np.array(prefix["train_H"], copy=True)).to(device),
        torch.from_numpy(np.array(prefix["train_L"], copy=True)).to(device),
        torch.from_numpy(np.array(prefix["train_state"], copy=True)).to(device),
    )
    dev = (
        torch.from_numpy(np.array(prefix["held_H"], copy=True)).to(device),
        torch.from_numpy(np.array(prefix["held_L"], copy=True)).to(device),
        torch.from_numpy(np.array(prefix["held_state"], copy=True)).to(device),
    )

    # Phase 3 pre-refit probe: evaluate with frozen reference (A) lens & allocators BEFORE refitting
    pre_refit = None
    if frozen_ref is not None:
        pre_refit, _ = evaluate_frozen_pipeline(
            m=m,
            lens=frozen_ref["lens"],
            allocs=frozen_ref["allocs"],
            tokens=tokens,
            tr=tr,
            dev=dev,
            seed=seed,
            device=device,
            ref_snapshot=frozen_ref["eval_snapshot"],
            capture_reference=False,
        )

    # Full GPU04 refit: exact 96-step direction + constant + adaptive optimization
    h, l, s = tr
    target = 1 - s
    cf = labels(target, tokens)
    centers = torch.stack([l[s == i].mean(0) for i in range(2)])

    init_lens_vec = _flatten_params(lens)
    opt = torch.optim.AdamW(lens.parameters(), lr=0.004, weight_decay=0.01)
    direction = lambda x, y, j: lens(x, y)[-1]

    dir_trace: list[dict[str, float]] = []
    dir_checkpoints: dict[str, np.ndarray] = {}
    ref_dir_ckpts = frozen_ref["dir_checkpoints"] if frozen_ref is not None else None
    dir_delta_vs_ref: dict[str, float] = {}

    for step in range(steps):
        alpha = l.new_full((len(l),), GRID[step % len(GRID)])
        z, recon, nxt, _ = lens(l, target)
        obs = (
            F.mse_loss(recon, l.flatten(1) / 8)
            + F.mse_loss(z[:, 0], (2 * s - 1).float())
            + F.mse_loss(nxt, centers[target].flatten(1) / 8)
        )
        ce = losses(instrumented_rollout(m, h, l, tokens, target, direction, alpha), cf).mean()
        cost = obs + 2 * ce
        if not torch.isfinite(cost):
            raise ValueError(f"nonfinite direction loss at step {step}")
        opt.zero_grad(set_to_none=True)
        cost.backward()
        gnorm = _grad_norm_l2(lens)
        opt.step()
        pvec = _flatten_params(lens)
        step_rec = dict(
            step=step,
            cost=float(cost.detach()),
            ce=float(ce.detach()),
            obs=float(obs.detach()),
            grad_norm=gnorm,
            param_norm=float(np.linalg.norm(pvec)),
            delta_from_init=float(np.linalg.norm(pvec - init_lens_vec)),
        )
        dir_trace.append(step_rec)
        if step in TRAJ_CHECKPOINTS or step == steps - 1:
            if capture_as_ref:
                dir_checkpoints[str(step)] = pvec.copy()
            if ref_dir_ckpts is not None and str(step) in ref_dir_ckpts:
                dir_delta_vs_ref[str(step)] = float(np.linalg.norm(pvec - ref_dir_ckpts[str(step)]))

    lens.eval().requires_grad_(False)
    frozen_lens_hash = digest(lens)
    frozen_lens_vec = _flatten_params(lens)

    allocs: dict[str, Allocator] = {}
    alloc_traces: dict[str, list[dict[str, float]]] = {}
    alloc_params: dict[str, list[float]] = {}
    alloc_hashes: dict[str, str] = {}

    for name, adaptive in (("constant", False), ("adaptive", True)):
        alloc = Allocator(adaptive).to(device)
        opt = torch.optim.AdamW(alloc.parameters(), lr=0.004, weight_decay=0.01)
        trace: list[dict[str, float]] = []
        for step in range(steps):
            a = alloc(lens, l, target)
            cost = losses(instrumented_rollout(m, h, l, tokens, target, direction, a), cf).mean()
            if not torch.isfinite(cost):
                raise ValueError(f"nonfinite {name} allocation loss at step {step}")
            opt.zero_grad(set_to_none=True)
            cost.backward()
            gnorm = _grad_norm_l2(alloc)
            opt.step()
            pvec = _flatten_params(alloc)
            trace.append(
                dict(
                    step=step,
                    cost=float(cost.detach()),
                    grad_norm=gnorm,
                    param_norm=float(np.linalg.norm(pvec)),
                )
            )
        alloc.eval().requires_grad_(False)
        allocs[name] = alloc
        alloc_traces[name] = trace
        alloc_params[name] = [float(v) for v in _flatten_params(alloc)]
        alloc_hashes[name] = digest(alloc)

    post_refit, eval_snapshot = evaluate_frozen_pipeline(
        m=m,
        lens=lens,
        allocs=allocs,
        tokens=tokens,
        tr=tr,
        dev=dev,
        seed=seed,
        device=device,
        ref_snapshot=frozen_ref["eval_snapshot"] if frozen_ref is not None else None,
        capture_reference=capture_as_ref,
    )

    if digest(lens) != frozen_lens_hash or digest(m) != thash:
        raise ValueError("frozen model or lens mutated during evaluation")

    # Parameter divergence vs coherent A reference
    param_divergence: dict[str, Any] = {}
    if frozen_ref is not None:
        param_divergence["frozen_lens_l2"] = float(np.linalg.norm(frozen_lens_vec - frozen_ref["lens_vec"]))
        param_divergence["frozen_lens_rel_l2"] = float(
            param_divergence["frozen_lens_l2"] / (np.linalg.norm(frozen_ref["lens_vec"]) + 1e-30)
        )
        param_divergence["direction_step_l2_vs_ref"] = dir_delta_vs_ref
        for name in ("constant", "adaptive"):
            pa = np.asarray(alloc_params[name], dtype=np.float64)
            pr = np.asarray(frozen_ref["alloc_params"][name], dtype=np.float64)
            param_divergence[f"{name}_params_l2"] = float(np.linalg.norm(pa - pr))
            param_divergence[f"{name}_params_max_abs"] = float(np.max(np.abs(pa - pr)))

    # Output displacement / input perturbation magnitude (amplification ratios)
    amplification: dict[str, Any] = {}
    pert_meta = fit_spec.get("perturbation")
    if pert_meta is not None and pert_meta.get("realized_l2", 0.0) > 0.0 and frozen_ref is not None:
        eps = float(pert_meta["realized_l2"])
        ref_primary = float(frozen_ref["post_refit"]["primary"])
        amplification["input_realized_l2"] = eps
        if pre_refit is not None:
            pre_amp: dict[str, Any] = dict(
                primary_delta_per_l2=abs(pre_refit["primary"] - ref_primary) / eps,
                adaptive_logit_l2_per_l2=pre_refit["held_logit_diagnostics"]["adaptive"]["logit_l2_diff"] / eps,
                adaptive_logit_max_per_l2=pre_refit["held_logit_diagnostics"]["adaptive"]["logit_max_abs_diff"] / eps,
                clean_logit_l2_per_l2=pre_refit["held_logit_diagnostics"]["clean"]["logit_l2_diff"] / eps,
                held_z_l2_per_l2=pre_refit["latent_diagnostics"]["held_z_diff"]["l2"] / eps,
                adaptive_state_l2_per_l2={
                    st: pre_refit["state_diffs"]["adaptive"][st]["l2"] / eps
                    for st in ("L0", "H1", "L1", "L1_edit", "H2", "L2")
                },
            )
            amplification["pre_refit"] = pre_amp
        post_amp: dict[str, Any] = dict(
            primary_delta_per_l2=abs(post_refit["primary"] - ref_primary) / eps,
            frozen_lens_l2_per_l2=param_divergence["frozen_lens_l2"] / eps,
            constant_params_l2_per_l2=param_divergence["constant_params_l2"] / eps,
            adaptive_params_l2_per_l2=param_divergence["adaptive_params_l2"] / eps,
            adaptive_logit_l2_per_l2=post_refit["held_logit_diagnostics"]["adaptive"]["logit_l2_diff"] / eps,
            adaptive_logit_max_per_l2=post_refit["held_logit_diagnostics"]["adaptive"]["logit_max_abs_diff"] / eps,
            grid0_logit_l2_per_l2=post_refit["held_logit_diagnostics"]["grid0"]["logit_l2_diff"] / eps,
            grid4_logit_l2_per_l2=post_refit["held_logit_diagnostics"]["grid4"]["logit_l2_diff"] / eps,
            held_z_l2_per_l2=post_refit["latent_diagnostics"]["held_z_diff"]["l2"] / eps,
            adaptive_state_l2_per_l2={
                st: post_refit["state_diffs"]["adaptive"][st]["l2"] / eps
                for st in ("L0", "H1", "L1", "L1_edit", "H2", "L2")
            },
        )
        amplification["post_refit"] = post_amp

    sync(device)
    elapsed = time.perf_counter() - t0

    record = dict(
        fit_id=fit_spec["fit_id"],
        phase=fit_spec["phase"],
        condition=fit_spec["condition"],
        synthetic_diagnostic=bool(fit_spec.get("synthetic_diagnostic", False)),
        seed=seed,
        steps=steps,
        elapsed_seconds=elapsed,
        teacher_sha256=thash,
        initial_lens_sha256=initial_lens_hash,
        frozen_lens_sha256=frozen_lens_hash,
        alloc_hashes=alloc_hashes,
        alloc_params=alloc_params,
        perturbation=pert_meta,
        direction_trajectory=dir_trace,
        constant_trajectory=alloc_traces["constant"],
        adaptive_trajectory=alloc_traces["adaptive"],
        param_divergence=param_divergence,
        pre_refit=pre_refit,
        post_refit=post_refit,
        amplification=amplification,
    )

    new_ref = None
    if capture_as_ref:
        new_ref = dict(
            lens=lens,
            lens_vec=frozen_lens_vec,
            allocs=allocs,
            alloc_params=alloc_params,
            dir_checkpoints=dir_checkpoints,
            eval_snapshot=eval_snapshot,
            post_refit=post_refit,
        )
    return record, new_ref


def build_schedule(smoke: bool = False) -> list[dict[str, Any]]:
    """Build the exact 102-fit NR02 schedule (12 Phase 1 controls + 90 Phase 2 perturbations)."""
    if smoke:
        return [
            dict(fit_id="smoke_coherent_A", phase=1, condition="coherent_A", teacher_src="A", prefix_src="A", rep=0, synthetic_diagnostic=False, seed=ROOT_SEED),
            dict(fit_id="smoke_coherent_B", phase=1, condition="coherent_B", teacher_src="B", prefix_src="B", rep=0, synthetic_diagnostic=False, seed=ROOT_SEED),
            dict(fit_id="smoke_crossed_A_B", phase=1, condition="crossed_A_teacher_B_prefix", teacher_src="A", prefix_src="B", rep=0, synthetic_diagnostic=True, seed=ROOT_SEED),
            dict(fit_id="smoke_pert_tw_1p00_measured", phase=2, condition="perturbation", family="teacher_weights", scale=1.0, direction="measured", synthetic_diagnostic=True, seed=ROOT_SEED),
            dict(fit_id="smoke_pert_px_1p00_rand0", phase=2, condition="perturbation", family="prefix_states", scale=1.0, direction="rand0", synthetic_diagnostic=True, seed=ROOT_SEED),
        ]

    schedule: list[dict[str, Any]] = []
    # Phase 1: 12 shared-checkpoint controls
    p1_specs = [
        ("coherent_A", "A", "A", False),
        ("coherent_B", "B", "B", False),
        ("crossed_A_teacher_B_prefix", "A", "B", True),
        ("crossed_B_teacher_A_prefix", "B", "A", True),
    ]
    for cond, t_src, p_src, synth in p1_specs:
        for rep in range(3):
            schedule.append(
                dict(
                    fit_id=f"p1_{cond}_rep{rep}",
                    phase=1,
                    condition=cond,
                    teacher_src=t_src,
                    prefix_src=p_src,
                    rep=rep,
                    synthetic_diagnostic=synth,
                    seed=ROOT_SEED,
                )
            )
    # Phase 2: 90 numerical perturbations (2 families x 5 scales x 9 directions)
    for family in FAMILIES:
        for scale in SCALES:
            stag = SCALE_TAGS[scale]
            for direction in DIRECTIONS:
                schedule.append(
                    dict(
                        fit_id=f"p2_{family}_s{stag}_{direction}",
                        phase=2,
                        condition="perturbation",
                        family=family,
                        scale=scale,
                        direction=direction,
                        synthetic_diagnostic=True,
                        seed=ROOT_SEED,
                    )
                )
    assert len(schedule) == 102, f"expected 102 fits, got {len(schedule)}"
    return schedule


def _inputs_for_spec(
    spec: dict[str, Any], bundle_a: dict[str, Any], bundle_b: dict[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any] | None]:
    if spec["phase"] == 1:
        tw = bundle_a["teacher_weights"] if spec["teacher_src"] == "A" else bundle_b["teacher_weights"]
        px = bundle_a["prefix"] if spec["prefix_src"] == "A" else bundle_b["prefix"]
        return tw, px, None
    return apply_perturbation(
        bundle_a=bundle_a,
        bundle_b=bundle_b,
        family=spec["family"],
        scale=spec["scale"],
        direction=spec["direction"],
        root_seed=int(spec.get("seed", ROOT_SEED)),
    )


def _confirm_lease(lease_id: str) -> None:
    from research.bpd_foundations.rlt_gpu01.supervise import confirm_lease

    confirm_lease(lease_id)


def _configure_device(device: torch.device, lease_id: str | None, smoke: bool, smoke_receipt: Path | None) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    if device.type == "cuda":
        if not lease_id or not torch.cuda.is_available():
            raise SystemExit("CUDA and externally verified VRAMorama lease ID required")
        _confirm_lease(lease_id)
        if not smoke:
            if not smoke_receipt:
                raise SystemExit("CUDA smoke receipt required before full NR02 execution")
            r = json.loads(smoke_receipt.read_text(encoding="utf-8"))
            if not (
                r.get("scope") == "nr02 engineering smoke"
                and r.get("device") == "cuda"
                and r.get("gpu") == torch.cuda.get_device_name()
                and r.get("torch") == str(torch.__version__)
                and r.get("cuda") == torch.version.cuda
                and r.get("nr02_source_sha256") == nr02_source_digest()
                and r.get("parity", {}).get("argmax_equal") is True
            ):
                raise SystemExit("invalid NR02 CUDA smoke receipt")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        free, total = torch.cuda.mem_get_info()
        if free < 3 * 2**30:
            raise SystemExit(f"less than 3 GiB free VRAM: {free}")
        torch.cuda.set_per_process_memory_fraction(min(1.0, 2 * 2**30 / total))
        torch.cuda.reset_peak_memory_stats()
    elif not smoke:
        raise SystemExit("CPU execution is limited to --smoke and regression tests; full NR02 requires CUDA")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-a", type=Path, required=True, help="Verified 5080 CPU reference NPZ")
    p.add_argument("--ref-b", type=Path, required=True, help="Verified 3050 CPU reference NPZ")
    p.add_argument("--sha-a", type=str, default=EXPECTED_SHA_A)
    p.add_argument("--sha-b", type=str, default=EXPECTED_SHA_B)
    p.add_argument("--skip-sha-check", action="store_true", help="Allow synthetic bundles in tests")
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--lease-id", type=str, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-receipt", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume-from", type=Path, default=None)
    args = p.parse_args()

    device = torch.device(args.device)
    _configure_device(device, args.lease_id, args.smoke, args.smoke_receipt)

    if canonical_core_digest() != EXPECTED_CORE_LF_SHA:
        raise SystemExit(
            f"Pinned GPU04 core source digest mismatch: {canonical_core_digest()} != {EXPECTED_CORE_LF_SHA}"
        )

    bundle_a = load_bundle(args.ref_a, None if args.skip_sha_check else args.sha_a)
    bundle_b = load_bundle(args.ref_b, None if args.skip_sha_check else args.sha_b)
    verify_bundle_pair(bundle_a, bundle_b)
    displacement = measure_displacement(bundle_a, bundle_b)

    args.out.mkdir(parents=True, exist_ok=False)
    fits_dir = args.out / "fits"
    fits_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "displacement.json").write_text(json.dumps(displacement, indent=2) + "\n", encoding="utf-8")

    # CPU/device parity check on A bundle during smoke
    parity_result = None
    if args.smoke:
        m_a = restore_teacher(bundle_a["teacher_weights"])
        lens_a = restore_lens(bundle_a["lens_weights"])
        tok_a = torch.from_numpy(np.array(bundle_a["tokens"], copy=True))
        tr_a = (
            torch.from_numpy(np.array(bundle_a["prefix"]["train_H"], copy=True)),
            torch.from_numpy(np.array(bundle_a["prefix"]["train_L"], copy=True)),
            torch.from_numpy(np.array(bundle_a["prefix"]["train_state"], copy=True)),
        )
        parity_result = parity(m_a, tok_a, tr_a, lens_a, device)

    steps = 5 if args.smoke else 96
    schedule = build_schedule(smoke=args.smoke)
    completed_ids: set[str] = set()
    fit_hashes: dict[str, str] = {}
    start = time.monotonic()

    # Always establish frozen_ref from coherent A (rep0 / smoke_coherent_A)
    frozen_ref = None
    if args.resume_from is not None:
        if args.smoke:
            raise SystemExit("resume is not supported for smoke")
        prev_fits = args.resume_from / "fits"
        for spec in schedule:
            src = prev_fits / f"{spec['fit_id']}.json"
            if src.exists():
                dst = fits_dir / src.name
                shutil.copyfile(src, dst)
                completed_ids.add(spec["fit_id"])
                fit_hashes[src.name] = file_sha256(dst)
        print(f"Resumed {len(completed_ids)} completed fits from {args.resume_from}", flush=True)

    # If coherent A rep0 was already completed on resume, recompute its in-memory frozen_ref cleanly
    first_spec = schedule[0]
    if first_spec["fit_id"] in completed_ids:
        tw0, px0, _ = _inputs_for_spec(first_spec, bundle_a, bundle_b)
        if device.type == "cuda":
            cooldown()
        rec0, frozen_ref = run_single_fit(
            fit_spec=first_spec,
            teacher_weights=tw0,
            prefix=px0,
            lens_weights=bundle_a["lens_weights"],
            tokens_np=bundle_a["tokens"],
            device=device,
            steps=steps,
            frozen_ref=None,
            capture_as_ref=True,
        )
        prev0 = json.loads((fits_dir / f"{first_spec['fit_id']}.json").read_text(encoding="utf-8"))
        if rec0["frozen_lens_sha256"] != prev0["frozen_lens_sha256"]:
            raise RuntimeError("resume coherent_A reference lens SHA mismatch")

    for idx, spec in enumerate(schedule):
        fid = spec["fit_id"]
        if fid in completed_ids:
            continue
        if device.type == "cuda":
            cooldown()
        tw, px, pert_meta = _inputs_for_spec(spec, bundle_a, bundle_b)
        fit_spec = dict(spec)
        if pert_meta is not None:
            fit_spec["perturbation"] = pert_meta
        is_first = idx == 0
        try:
            rec, maybe_ref = run_single_fit(
                fit_spec=fit_spec,
                teacher_weights=tw,
                prefix=px,
                lens_weights=bundle_a["lens_weights"],
                tokens_np=bundle_a["tokens"],
                device=device,
                steps=steps,
                frozen_ref=None if is_first else frozen_ref,
                capture_as_ref=is_first,
            )
            if is_first:
                frozen_ref = maybe_ref
        except Exception as e:
            (args.out / "failure.json").write_text(
                json.dumps(
                    dict(
                        failed_fit_id=fid,
                        error=repr(e),
                        completed_count=len(completed_ids),
                        completed_ids=sorted(completed_ids),
                    ),
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            raise

        fpath = fits_dir / f"{fid}.json"
        tmp = fpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        tmp.replace(fpath)
        fit_hashes[fpath.name] = file_sha256(fpath)
        completed_ids.add(fid)

        prog = args.out / "progress.tmp"
        prog.write_text(
            json.dumps(
                dict(
                    completed=len(completed_ids),
                    total=len(schedule),
                    last_fit_id=fid,
                    elapsed_seconds=time.monotonic() - start,
                ),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        prog.replace(args.out / "progress.json")

        post = rec["post_refit"]
        pre = rec["pre_refit"]
        pre_str = (
            f" pre_sel={pre['selected_fixed']} pre_prim={pre['primary']:+.4f}"
            if pre is not None
            else ""
        )
        print(
            f"[{len(completed_ids):03d}/{len(schedule):03d}] {fid} "
            f"sel={post['selected_fixed']} prim={post['primary']:+.4f} "
            f"adap={post['arms']['adaptive']['rev2']}/128 "
            f"g0={post['arms']['grid0']['rev2']}/128 g4={post['arms']['grid4']['rev2']}/128"
            f"{pre_str} ({rec['elapsed_seconds']:.2f}s)",
            flush=True,
        )

    receipt = dict(
        experiment_id="BPD-NR02",
        scope="nr02 engineering smoke" if args.smoke else "exposed root 1262410 numerical perturbation diagnostic",
        confirmation_sealed=True,
        original_gpu04_verdict_unchanged=True,
        root_seed=ROOT_SEED,
        device=str(device),
        gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
        lease_id=args.lease_id,
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        steps=steps,
        total_fits=len(schedule),
        completed_fits=len(completed_ids),
        wall_seconds=time.monotonic() - start,
        peak_allocated=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        peak_reserved=torch.cuda.max_memory_reserved() if device.type == "cuda" else None,
        gpu04_source_sha256=gpu04_source_digest(),
        canonical_core_sha256=canonical_core_digest(),
        nr02_source_sha256=nr02_source_digest(),
        ref_a_sha256=bundle_a["sha256"],
        ref_b_sha256=bundle_b["sha256"],
        parity=parity_result,
        displacement_summary=dict(
            teacher_weights_l2=displacement["teacher_weights"]["total_l2"],
            prefix_states_l2=displacement["prefix_states"]["total_l2"],
        ),
        fit_sha256=fit_hashes,
    )
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
