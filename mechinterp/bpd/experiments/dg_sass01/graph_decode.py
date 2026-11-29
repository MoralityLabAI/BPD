"""Packed-only Aleph greedy decode with a device-position CUDA Graph.

Development engineering pilot. No dense model resident; no external SASS.
Fixed-capacity masked attention pays for all reserved positions each step.
The captured graph runs one autoregressive token step, not a fixed token list.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .bench import digest, summarize
from .checkpoint import VISITS, VOCAB, open_checkpoint, validate
from .native_decode import compare, timed
from .q4_decode import PackedDecoder, PackedMatrix, storage_bytes
from .q4_projection import GROUP, pack


def make_packed_only(reader, device, chunk=128):
    """Stream local FP32 export to Q4, without constructing a dense oracle."""
    weights = {}
    for key in reader.keys():
        sl = reader.get_slice(key)
        shape = tuple(sl.get_shape())
        if len(shape) == 1:
            arr = np.array(sl[:], copy=True)
            if not np.isfinite(arr).all():
                raise ValueError(f"nonfinite norm: {key}")
            weights[key] = torch.from_numpy(arr).to(device)
            continue
        m, k = shape
        p = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
        s = torch.empty((m, k // GROUP), dtype=torch.float16, device=device)
        for i in range(0, m, chunk):
            j = min(i + chunk, m)
            pc, sc = pack(sl[i:j])
            p[i:j].copy_(torch.from_numpy(pc))
            s[i:j].copy_(torch.from_numpy(sc))
        weights[key] = PackedMatrix(p, s)
    return weights


class DynamicDecoder(PackedDecoder):
    """Same cyclic model, with tensor-valued position and fixed-size GQA."""

    def dynamic_block(self, x, physical, position, table, cache, valid):
        prefix = f"blocks.{physical}."
        def w(name):
            return self.w[prefix + name + ".weight"]

        z = self.norm(x, w("n1"))
        q = self.rope(self.lin(z, w("q")).view(1, 1, self.heads, self.d).transpose(1, 2), table)
        k = self.rope(self.lin(z, w("kp")).view(1, 1, self.kv, self.d).transpose(1, 2), table)
        v = self.lin(z, w("v")).view(1, 1, self.kv, self.d).transpose(1, 2)
        ck, cv = cache
        ck.index_copy_(2, position, k)
        cv.index_copy_(2, position, v)
        qg = q.reshape(1, self.kv, self.heads // self.kv, 1, self.d)
        scores = (qg @ ck.unsqueeze(2).transpose(-1, -2)).float() * self.d ** -.5
        scores = scores.masked_fill(~valid, -float("inf"))
        a = (scores.softmax(-1).to(v.dtype) @ cv.unsqueeze(2)).reshape(1, self.heads, 1, self.d)
        x = x + self.lin(a.transpose(1, 2).reshape(1, 1, self.width), w("o")).float()
        z = self.norm(x, w("n2"))
        return x + self.lin(F.silu(self.lin(z, w("gate"))) * self.lin(z, w("up")), w("down")).float()

    @torch.inference_mode()
    def dynamic_forward(self, token, position, tables, positions, cache):
        # No tensor-to-host scalar extraction, varying shapes or host branches.
        table = tuple(t.index_select(0, position) for t in tables)
        valid = positions <= position
        x = self.embedding(token).float()
        for visit, physical in enumerate(self.visits):
            x = self.dynamic_block(x, physical, position, table, cache[visit], valid)
        return self.lin(self.norm(x, self.w["norm.weight"]), self.w["embed.weight"]).float()


class GreedyState:
    """One owner, fixed prompt length and bounded generation count."""

    def __init__(self, model, context, steps, capacity=None):
        self.model, self.context, self.steps = model, context, steps
        self.capacity = context + steps if capacity is None else capacity
        if context < 1 or steps < 1 or self.capacity < context + steps:
            raise ValueError("invalid generation geometry")
        self.cache = model.cache(1, self.capacity)
        # Masked future positions must be finite: zero times NaN is NaN.
        for k, v in self.cache:
            k.zero_()
            v.zero_()
        self.tables = model.rotary(0, self.capacity)
        self.positions = torch.arange(self.capacity, device=model.device, dtype=torch.long)
        self.position = torch.empty((1,), device=model.device, dtype=torch.long)
        self.token = torch.empty((1, 1), device=model.device, dtype=torch.long)
        self.generated = torch.empty((steps,), device=model.device, dtype=torch.long)

    @torch.inference_mode()
    def reset(self, prefix):
        if prefix.shape != (1, self.context):
            raise ValueError("prefix geometry differs from captured state")
        # All calls reinitialize the logical prefix; old finite tail is masked.
        logits = self.model.forward(prefix, cache=self.cache)
        self.position.fill_(self.context)
        self.token.copy_(logits[:, -1].argmax(-1).reshape(1, 1))
        self.generated.fill_(-1)
        return logits

    @torch.inference_mode()
    def step(self):
        # The caller guarantees exactly <= steps replays after reset.
        # Consume a generated token, write it to the receipt, update KV,
        # choose the next token on-device and advance the device position.
        self.generated.index_copy_(0, self.position - self.context, self.token.reshape(1))
        logits = self.model.dynamic_forward(self.token, self.position, self.tables,
                                            self.positions, self.cache)
        self.token.copy_(logits[:, -1].argmax(-1).reshape(1, 1))
        self.position.add_(1)
        return logits

    @torch.inference_mode()
    def sliced_step(self, i):
        """Existing eager cached attention sliced at the true context length."""
        self.generated[i:i+1].copy_(self.token.reshape(1))
        logits = self.model.forward(self.token, start=self.context+i, cache=self.cache)
        self.token.copy_(logits[:, -1].argmax(-1).reshape(1, 1))
        self.position.add_(1)
        return logits


def capture(state, prefix):
    """Warm up, capture one dynamic step, then reset before qualification."""
    current = torch.cuda.current_stream()
    warm = torch.cuda.Stream()
    warm.wait_stream(current)
    with torch.cuda.stream(warm):
        for _ in range(2):
            state.reset(prefix)
            state.step()
    current.wait_stream(warm)
    torch.cuda.synchronize()
    state.reset(prefix)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = state.step()

    def replay():
        graph.replay()
        return logits
    state.reset(prefix)
    torch.cuda.synchronize()
    return graph, replay


def expected_trace(model, prefix, steps):
    state = GreedyState(model, prefix.shape[1], steps)
    pre = state.reset(prefix).cpu()
    logits = [state.sliced_step(i).cpu() for i in range(steps)]
    tokens = state.generated.cpu().clone()
    return pre, logits, tokens


def verify_trace(state, prefix, step, expected, arm, context, seed):
    pre, logits, tokens = expected
    pre_metrics = compare(state.reset(prefix).cpu(), pre, "fp32")
    rows = [{"arm": arm, "context": context, "seed": seed, "step": 0, **pre_metrics}]
    for i in range(state.steps):
        metrics = compare(step(i).cpu(), logits[i], "fp32")
        rows.append({"arm": arm, "context": context, "seed": seed, "step": i+1, **metrics})
    if not all(x["top1_equal"] for x in rows) or not torch.equal(state.generated.cpu(), tokens):
        raise ValueError(f"{arm}: greedy trajectory or next-token disagreement")
    if int(state.position.cpu()[0]) != context + state.steps:
        raise ValueError("position advancement failure")
    return rows


def run_arm(model, prefix, context, seed, expected, args, arm):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    state = GreedyState(model, context, args.steps, args.capacity or context+args.steps)
    graph = replay = None
    capture_s = None
    try:
        if arm == "sliced_eager":
            step = state.sliced_step
        elif arm == "fixed_eager":
            step = lambda _: state.step()
        elif arm == "dynamic_graph":
            t = time.monotonic()
            graph, replay = capture(state, prefix)
            capture_s = time.monotonic()-t
            step = lambda _: replay()
        else:
            raise ValueError("unknown arm")

        parity = verify_trace(state, prefix, step, expected, arm, context, seed)
        rows = []
        def generate():
            for i in range(args.steps):
                step(i)
            return state.generated

        # No logits copied to host, token readbacks or synchronizations
        # within the measured generation window. Prefill reported separately.
        for trial in range(args.repeats):
            _, pre_gpu, pre_host = timed(lambda: state.reset(prefix))
            got, gu, hu = timed(generate)
            if not torch.equal(got.cpu(), expected[2]):
                raise ValueError("timed greedy output mismatch")
            rows.append({"arm": arm, "context": context, "seed": seed, "trial": trial,
                         "capacity": state.capacity, "prefill_gpu_us": pre_gpu,
                         "prefill_host_us": pre_host, "decode_gpu_us_per_token": gu/args.steps,
                         "decode_host_us_per_token": hu/args.steps})
        torch.cuda.synchronize()
        receipt = {"arm": arm, "context": context, "seed": seed, "status": "qualified",
                   "capacity": state.capacity, "capture_seconds": capture_s,
                   "total_setup_and_benchmark_seconds": time.monotonic()-t0,
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                   "tokens": state.generated.cpu().tolist()}
        return receipt, parity, rows
    finally:
        # Graph/output closure and cache become unreachable on return.
        torch.cuda.synchronize()


@torch.inference_mode()
def run(args):
    import triton
    from .q4_kernel import launch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("local SM120 GPU required")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    with open_checkpoint(args.checkpoint, args.sha256) as reader:
        validate(reader)
        pw = make_packed_only(reader, "cuda")
    prefill_kwargs = {}
    if args.tiled_prefill:
        from .q4_prefill_kernel import launch as prefill_launch
        prefill_kwargs = {"prefill_kernel": prefill_launch,
                          "prefill_tile": (32, 64, 32, 4),
                          "prefill_precision": "tf32x3"}
    model = DynamicDecoder(pw, kernel=launch, rows=args.rows, tile=args.tile, warps=args.warps,
                           **prefill_kwargs)
    torch.cuda.synchronize()
    load_info = {"seconds": time.monotonic()-t0, "packed_weight_bytes": storage_bytes(pw),
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                 "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    parity, timings, receipts = [], [], []
    for context in args.contexts:
        for seed in range(args.seeds):
            g = torch.Generator(device="cpu").manual_seed(seed)
            prefix = torch.randint(VOCAB, (1, context), generator=g).cuda()
            expected = expected_trace(model, prefix, args.steps)
            arms = ["sliced_eager", "fixed_eager"]
            if args.graph:
                arms.append("dynamic_graph")
            random.Random(seed).shuffle(arms)
            for arm in arms:
                try:
                    receipt, checks, rows = run_arm(model, prefix, context, seed, expected, args, arm)
                    receipts.append(receipt)
                    parity.extend(checks)
                    timings.extend(rows)
                except Exception as exc:
                    receipts.append({"arm": arm, "context": context, "seed": seed,
                                     "status": "failed", "error": repr(exc)})
                    if arm != "dynamic_graph" or torch.cuda.is_current_stream_capturing():
                        return {"experiment": "DG-SASS-01-E", "evidence": "failed_or_blocked",
                                "checkpoint_sha256": args.sha256.lower(), "load": load_info,
                                "receipts": receipts, "parity": parity, "timings": timings}
    groups = {}
    for row in timings:
        groups.setdefault(f'{row["context"]}/{row["arm"]}', []).append(row)
    summary = {}
    for key, group in groups.items():
        summary[key] = {metric: summarize([r[metric] for r in group]) for metric in (
            "prefill_gpu_us", "prefill_host_us", "decode_gpu_us_per_token", "decode_host_us_per_token")}
        for clock in ("gpu", "host"):
            summary[key][f"decode_{clock}_tok_s"] = 1e6/summary[key][f"decode_{clock}_us_per_token"]["median_us"]
    return {"experiment": "DG-SASS-01-E", "evidence": "packed_only_greedy_development",
            "checkpoint_sha256": args.sha256.lower(), "source_sha256": digest(__file__),
            "kernel_sha256": digest(Path(__file__).with_name("q4_kernel.py")),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "triton": triton.__version__, "cuda": torch.version.cuda, "visits": list(VISITS),
            "schedule": {"rows": args.rows, "tile_bytes": args.tile, "warps": args.warps},
            "load": load_info, "receipts": receipts, "parity": parity, "timings": timings,
            "prefill": {"mode": "tiled_q4" if args.tiled_prefill else "materialized_q4",
                        "tile": [32, 64, 32, 4] if args.tiled_prefill else None,
                        "precision": "tf32x3" if args.tiled_prefill else None,
                        "source_sha256": digest(Path(__file__).with_name("q4_prefill_kernel.py"))
                        if args.tiled_prefill else None},
            "summary": summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--contexts", type=int, nargs="+", default=[128, 512])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--capacity", type=int, help="optional fixed KV capacity for all contexts")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--rows", type=int, choices=[1, 2, 4, 8], default=4)
    p.add_argument("--tile", type=int, choices=[128, 256, 512], default=256)
    p.add_argument("--warps", type=int, choices=[4, 8], default=4)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--tiled-prefill", action="store_true", help="opt-in after Stage F model qualification")
    a = p.parse_args()
    if (a.out.exists() or min(a.steps, a.seeds, a.repeats, *a.contexts) < 1
            or max(a.contexts)+a.steps > 2048 or a.steps > 64
            or (a.capacity is not None and not max(a.contexts)+a.steps <= a.capacity <= 2048)):
        p.error("invalid bounded workload or existing receipt")
    try:
        receipt = run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment": "DG-SASS-01-E", "evidence": "failed_or_blocked",
                       "error": repr(exc), "source_sha256": digest(__file__)}, f, indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    if receipt["evidence"] == "failed_or_blocked":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
