"""Block-local tied recurrence: matched split vs persistent Triton pilot.

This is a synthetic block-diagonal model, not native Baby Goblin inference.
No cross-block attention, learned BPD mask selection or token decoding.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from .bench import digest, summarize


@triton.jit
def recurrent(w, bias, h, mask, out, B: tl.constexpr, D: tl.constexpr,
              START: tl.constexpr, STEPS: tl.constexpr):
    block = tl.program_id(0)
    i = tl.arange(0, D)
    weights = tl.load(w + block * D * D + i[:, None] * D + i[None, :])
    b = tl.load(bias + block * D + i)
    state = tl.load(h + block * D + i)
    for t in range(STEPS):
        active = tl.load(mask + (START + t) * B + block)
        if active != 0:
            value = tl.sum(weights * state[None, :], axis=1) + b
            state = tl.maximum(-1.0, tl.minimum(1.0, value))
    tl.store(out + block * D + i, state)


def make_fixture(seed, blocks, width, steps, mode):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((blocks, width, width), dtype=np.float32)
    # Bound infinity norm to .8 so perturbation errors cannot amplify.
    w *= (.8 / np.maximum(np.abs(w).sum(axis=2, keepdims=True), 1e-6))
    b = rng.standard_normal((blocks, width), dtype=np.float32) * .1
    h = rng.standard_normal((blocks, width), dtype=np.float32) * .2
    mask = np.ones((steps, blocks), dtype=np.int32)
    if mode == "fixed_half":
        mask = rng.integers(0, 2, (steps, blocks), dtype=np.int32)
    return w, b, h, mask


def reference(w, b, h, mask):
    w, b, h = (v.astype(np.float64) for v in (w, b, h))
    for step in mask:
        proposal = np.clip(np.einsum("bij,bj->bi", w, h) + b, -1, 1)
        h = np.where(step[:, None] != 0, proposal, h)
    return h


def verify(got, expected):
    if not np.isfinite(got).all() or not np.allclose(got, expected, atol=2e-6, rtol=2e-5):
        raise ValueError("recurrent parity failure")
    return float(np.max(np.abs(got - expected)))


def run(args):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("local SM120 required")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    rows, checks = [], []
    for width in args.widths:
        for steps in args.steps:
            for mode in ("dense", "fixed_half"):
                for seed in range(args.seeds):
                    fixture = make_fixture(seed, args.blocks, width, steps, mode)
                    ref = reference(*fixture)
                    w, b, h, mask = [torch.from_numpy(v).cuda() for v in fixture]
                    dst, tmp = torch.empty_like(h), torch.empty_like(h)

                    def split():
                        src, out = h, dst
                        for t in range(steps):
                            recurrent[(args.blocks,)](w, b, src, mask, out, args.blocks,
                                                       width, t, 1, num_warps=4)
                            src, out = out, tmp if out is dst else dst
                        return src

                    def persistent():
                        recurrent[(args.blocks,)](w, b, h, mask, dst, args.blocks,
                                                   width, 0, steps, num_warps=4)
                        return dst

                    def eager():
                        state = h
                        for t in range(steps):
                            proposal = (torch.bmm(w, state.unsqueeze(-1)).squeeze(-1)
                                        + b).clamp(-1, 1)
                            state = torch.where(mask[t, :, None] != 0, proposal, state)
                        return state

                    arms = {"torch_eager": eager, "triton_split": split,
                            "triton_split_sham": split, "triton_persistent": persistent}
                    for name, fn in arms.items():
                        got = fn().cpu().numpy()
                        checks.append({"width": width, "steps": steps, "mode": mode,
                                       "seed": seed, "arm": name,
                                       "max_abs_error": verify(got, ref)})
                    rng = random.Random(seed)
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    for trial in range(args.repeats):
                        names = list(arms)
                        rng.shuffle(names)
                        for name in names:
                            # Warm-cache: prelaunch same arm; time full recurrence.
                            arms[name]()
                            torch.cuda.synchronize()
                            start.record()
                            result = arms[name]()
                            end.record()
                            end.synchronize()
                            rows.append({"width": width, "steps": steps, "mode": mode,
                                         "seed": seed, "trial": trial, "arm": name,
                                         "gpu_us": start.elapsed_time(end) * 1000})
                    for fn in arms.values():
                        verify(fn().cpu().numpy(), ref)
    groups = {}
    for row in rows:
        key = "/".join(str(row[k]) for k in ("width", "steps", "mode", "arm"))
        groups.setdefault(key, []).append(row["gpu_us"])
    return {"experiment": "DG-SASS-01-B", "evidence": "synthetic_engineering_pilot_only",
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "triton": triton.__version__, "source_sha256": digest(__file__),
            "blocks": args.blocks, "checks": checks, "timings": rows,
            "summaries": {k: summarize(v) for k, v in groups.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=2048)
    p.add_argument("--widths", type=int, nargs="+", choices=[16, 32, 64], default=[16, 32])
    p.add_argument("--steps", type=int, nargs="+", choices=[1, 2, 4, 8, 12], default=[1, 4, 8])
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--repeats", type=int, default=30)
    a = p.parse_args()
    if not 1 <= a.blocks <= 8192 or a.seeds < 1 or a.repeats < 5:
        p.error("invalid bounded workload")
    if a.out.exists():
        p.error("refusing to overwrite receipt")
    try:
        result = run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment": "DG-SASS-01-B", "evidence": "failed_or_blocked",
                       "error": repr(exc), "source_sha256": digest(__file__)}, f, indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
