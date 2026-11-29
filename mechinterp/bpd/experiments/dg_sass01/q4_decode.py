"""Full Aleph tied Q4 decode, matched represented-weight oracle and graph pilot.

Development only. Prefill materializes one matrix at a time; fused batch-one
decode reads packed bytes directly. No production server, llama.cpp comparison,
or direct SASS emitter. No external binary or checkpoint downloads.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .bench import digest, summarize
from .checkpoint import VISITS, VOCAB, open_checkpoint, validate
from .native_decode import TiedDecoder, compare, load, timed
from .q4_projection import GROUP, pack, unpack


def dequant(p, s):
    """Torch dequantizer; works with leading row or token dimensions."""
    q = torch.stack(((p & 15).float() - 8., (p >> 4).float() - 8.), dim=-1)
    shape = (*p.shape[:-1], p.shape[-1] * 2)
    return (q.reshape(*s.shape, GROUP) * s[..., None].float()).reshape(shape)


@dataclass(frozen=True)
class PackedMatrix:
    codes: torch.Tensor
    scales: torch.Tensor

    def __post_init__(self):
        p, s = self.codes, self.scales
        if (p.ndim != 2 or not p.numel() or p.shape[1] % (GROUP // 2)
                or p.dtype != torch.uint8 or s.dtype != torch.float16
                or s.shape != (p.shape[0], p.shape[1] * 2 // GROUP)
                or p.device != s.device or not p.is_contiguous() or not s.is_contiguous()):
            raise ValueError("invalid packed matrix")

    @property
    def shape(self):
        return (self.codes.shape[0], self.codes.shape[1] * 2)

    @property
    def dtype(self):
        # Arithmetic and KV cache dtype, not storage dtype.
        return torch.float32

    @property
    def device(self):
        return self.codes.device

    @property
    def nbytes(self):
        return self.codes.numel() + self.scales.numel() * self.scales.element_size()

    def dense(self):
        return dequant(self.codes, self.scales)

    def rows(self, ids):
        return dequant(self.codes[ids], self.scales[ids])


class PackedDecoder(TiedDecoder):
    def __init__(self, weights, *, kernel=None, rows=4, tile=256, warps=4,
                 prefill_kernel=None, prefill_tile=(32, 64, 32, 4),
                 prefill_precision="tf32x3", **kwargs):
        super().__init__(weights, **kwargs)
        if rows not in (1, 2, 4, 8) or tile not in (128, 256, 512) or warps not in (4, 8):
            raise ValueError("unregistered schedule")
        self.kernel, self.rows, self.tile, self.warps = kernel, rows, tile, warps
        self.prefill_kernel = prefill_kernel
        self.prefill_tile = tuple(prefill_tile)
        self.prefill_precision = prefill_precision

    def embedding(self, ids):
        return self.w["embed.weight"].rows(ids)

    def lin(self, x, w):
        if not isinstance(w, PackedMatrix):
            return super().lin(x, w)
        k = w.shape[1]
        if x.shape[-1] != k:
            raise ValueError("projection geometry mismatch")
        if self.kernel is not None and x.numel() == k:
            # Batch-one, single-token only. Prefill uses represented FP32 GEMM.
            vec = x.float().contiguous().reshape(k)
            out = torch.empty(w.shape[0], dtype=torch.float32, device=w.device)
            self.kernel(w.codes, w.scales, vec, out, self.rows, self.tile, self.warps)
            return out.reshape(*x.shape[:-1], w.shape[0])
        if self.prefill_kernel is not None and x.numel() > k:
            mat = x.float().contiguous().reshape(-1, k)
            out = torch.empty((mat.shape[0], w.shape[0]), dtype=torch.float32, device=w.device)
            self.prefill_kernel(w.codes, w.scales, mat, out, *self.prefill_tile,
                                self.prefill_precision)
            return out.reshape(*x.shape[:-1], w.shape[0])
        return F.linear(x.float(), w.dense())


def storage_bytes(weights):
    return sum(v.nbytes if isinstance(v, PackedMatrix) else
               v.numel() * v.element_size() for v in weights.values())


def make_pair(reader, device, chunk=128):
    """Stream one tensor at a time into packed and independent dense Q4 oracle.

    CPU packing/NumPy unpacking are outside benchmark timing. Dense oracle
    occupies separate device memory; report it separately from packed weights.
    """
    packed, dense = {}, {}
    for key in reader.keys():
        sl = reader.get_slice(key)
        shape = tuple(sl.get_shape())
        if len(shape) == 1:
            w = torch.from_numpy(np.array(sl[:], copy=True)).to(device)
            if not torch.isfinite(w).all():
                raise ValueError(f"nonfinite norm: {key}")
            packed[key] = dense[key] = w
            continue
        m, k = shape
        p = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
        s = torch.empty((m, k // GROUP), dtype=torch.float16, device=device)
        d = torch.empty(shape, dtype=torch.float32, device=device)
        for i in range(0, m, chunk):
            j = min(i+chunk, m)
            pc, sc = pack(sl[i:j])
            p[i:j].copy_(torch.from_numpy(pc))
            s[i:j].copy_(torch.from_numpy(sc))
            d[i:j].copy_(torch.from_numpy(unpack(pc, sc)))
        packed[key] = PackedMatrix(p, s)
        dense[key] = d
    return packed, dense


def window(model, tokens, context, cache):
    """Teacher-forced fixed window; identical offsets and outputs in each arm."""
    return tuple(model.forward(tokens[:, n:n+1], start=n, cache=cache)
                 for n in range(context, tokens.shape[1]))


def graph_window(model, tokens, context, cache):
    """Capture a fixed teacher-forced window, not a dynamic serving graph.

    Same stable token buffer, same offsets and same cache addresses for every
    replay. Prefill/reset is outside the graph. Return captured output buffers.
    """
    current = torch.cuda.current_stream()
    warm = torch.cuda.Stream()
    warm.wait_stream(current)
    with torch.cuda.stream(warm):
        for _ in range(2):
            window(model, tokens, context, cache)
    current.wait_stream(warm)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = window(model, tokens, context, cache)

    def replay():
        graph.replay()
        return outputs
    return graph, replay


def check_window(got, expected, *, arm, context, seed, parity):
    if len(got) != len(expected):
        raise ValueError("window length mismatch")
    for i, (a, b) in enumerate(zip(got, expected)):
        metrics = compare(a, b, "fp32")
        parity.append({"arm": arm, "context": context, "seed": seed, "step": i+1, **metrics})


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
        pw, dw = make_pair(reader, "cuda")
    packed = PackedDecoder(pw, kernel=launch, rows=args.rows, tile=args.tile, warps=args.warps)
    dense = TiedDecoder(dw)
    torch.cuda.synchronize()
    load_seconds = time.monotonic()-t0
    # Original FP32 is an optional descriptive quality comparator, not timed.
    original = load(args, torch.float32) if args.compare_original else None
    parity, quality, timings, graph_receipts = [], [], [], []
    for context in args.contexts:
        for seed in range(args.seeds):
            g = torch.Generator(device="cpu").manual_seed(seed)
            tokens = torch.randint(VOCAB, (1, context+args.steps), generator=g).cuda()
            prefix = tokens[:, :context]
            cap = context + args.steps
            # Dedicated caches prevent accidental cross-arm contamination.
            dc, pc = dense.cache(1, cap), packed.cache(1, cap)
            pre_ref = dense.forward(prefix, cache=dc)
            pre_q4 = packed.forward(prefix, cache=pc)
            parity.append({"arm": "packed_prefill", "context": context, "seed": seed,
                           "step": 0, **compare(pre_q4, pre_ref, "fp32")})
            # Independent full causal reference at each step, using same Q4 weights.
            expected = tuple(dense.forward(tokens[:, :n+1]) for n in range(context, cap))
            dense_steps = window(dense, tokens, context, dc)
            check_window(dense_steps, expected, arm="dense_cached", context=context, seed=seed, parity=parity)
            eager_steps = window(packed, tokens, context, pc)
            check_window(eager_steps, expected, arm="packed_eager", context=context, seed=seed, parity=parity)
            if original is not None:
                oc = original.cache(1, cap)
                orig_pre = original.forward(prefix, cache=oc)
                quality.append({"context": context, "seed": seed, "step": 0,
                                **compare(pre_q4, orig_pre, "descriptive")})
                for j, (q, o) in enumerate(zip(eager_steps, window(original, tokens, context, oc))):
                    quality.append({"context": context, "seed": seed, "step": j+1,
                                    **compare(q, o, "descriptive")})
                del oc, orig_pre
            arms = {
                "dense_q4_oracle": (dense, dc, lambda: window(dense, tokens, context, dc)),
                "packed_eager": (packed, pc, lambda: window(packed, tokens, context, pc)),
            }
            graph = replay = gc = None
            if args.graph:
                try:
                    gc = packed.cache(1, cap)
                    packed.forward(prefix, cache=gc)
                    t = time.monotonic()
                    graph, replay = graph_window(packed, tokens, context, gc)
                    capture_seconds = time.monotonic()-t
                    got = replay()
                    check_window(got, expected, arm="packed_graph", context=context, seed=seed, parity=parity)
                    graph_receipts.append({"context": context, "seed": seed, "status": "qualified",
                                           "capture_seconds_including_warmup": capture_seconds})
                    arms["packed_graph"] = (packed, gc, replay)
                except Exception as exc:
                    graph_receipts.append({"context": context, "seed": seed, "status": "failed",
                                           "error": repr(exc)})
                    # Keep failure receipt, never claim graph speed from a failed arm.
                    if torch.cuda.is_current_stream_capturing():
                        raise
            rng = random.Random(seed)
            for trial in range(args.repeats):
                order = list(arms)
                rng.shuffle(order)
                for arm in order:
                    model, cache, decode = arms[arm]
                    _, pre_gpu, pre_host = timed(lambda: model.forward(prefix, cache=cache))
                    got, gu, hu = timed(decode)
                    # Check all steps after timing, outside the timed interval.
                    for a, e in zip(got, expected):
                        compare(a, e, "fp32")
                    timings.append({"context": context, "seed": seed, "trial": trial, "arm": arm,
                                    "prefill_gpu_us": pre_gpu, "prefill_host_us": pre_host,
                                    "decode_gpu_us_per_token": gu/args.steps,
                                    "decode_host_us_per_token": hu/args.steps})
            # Release captured graph and buffers before allocating next context.
            del arms, graph, replay, gc, dc, pc, expected, dense_steps, eager_steps, got, cache, decode
    groups = {}
    for row in timings:
        groups.setdefault(f'{row["context"]}/{row["arm"]}', []).append(row)
    summary = {}
    for key, group in groups.items():
        summary[key] = {metric: summarize([r[metric] for r in group]) for metric in (
            "prefill_gpu_us", "prefill_host_us", "decode_gpu_us_per_token", "decode_host_us_per_token")}
        for clock in ("gpu", "host"):
            summary[key][f"decode_{clock}_tok_s"] = 1e6/summary[key][f"decode_{clock}_us_per_token"]["median_us"]
    return {"experiment": "DG-SASS-01-D", "evidence": "real_weight_development_only",
            "checkpoint_sha256": args.sha256.lower(), "source_sha256": digest(__file__),
            "kernel_sha256": digest(Path(__file__).with_name("q4_kernel.py")),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "cuda": torch.version.cuda, "triton": triton.__version__, "visits": list(VISITS),
            "schedule": {"rows": args.rows, "tile_bytes": args.tile, "warps": args.warps},
            "packed_weight_bytes": storage_bytes(pw), "dense_q4_reference_bytes": storage_bytes(dw),
            "peak_allocated_bytes_combined_harness": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes_combined_harness": torch.cuda.max_memory_reserved(),
            "packing_and_reference_load_seconds": load_seconds,
            "parity": parity, "original_fp32_quality_descriptive": quality,
            "graph_receipts": graph_receipts, "timings": timings, "summary": summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--contexts", type=int, nargs="+", default=[128, 512])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--rows", type=int, choices=[1, 2, 4, 8], default=4)
    p.add_argument("--tile", type=int, choices=[128, 256, 512], default=256)
    p.add_argument("--warps", type=int, choices=[4, 8], default=4)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--compare-original", action="store_true")
    a = p.parse_args()
    if (a.out.exists() or min(a.steps, a.seeds, a.repeats, *a.contexts) < 1
            or max(a.contexts)+a.steps > 2048 or a.steps > 32):
        p.error("invalid bounded workload or existing receipt")
    try:
        receipt = run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment": "DG-SASS-01-D", "evidence": "failed_or_blocked",
                       "error": repr(exc), "source_sha256": digest(__file__)}, f, indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
