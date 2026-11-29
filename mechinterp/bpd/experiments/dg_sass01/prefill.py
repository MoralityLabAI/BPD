"""Stage F: packed Q4 GEMM projection and full-model prefill qualification.

Development only. No model download or CUDA requirement for pure helpers.
Run on an exclusive local SM120 lease; all token IDs/activation inputs are synthetic.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .bench import digest, summarize
from .checkpoint import PROJECTION_KEYS, VISITS, VOCAB, open_checkpoint, pack_projection, validate
from .graph_decode import make_packed_only
from .native_decode import compare, timed
from .q4_decode import PackedDecoder, PackedMatrix, storage_bytes
from .q4_projection import SHAPES, fixture, unpack

TILES = {
    "m16n32k32w4": (16, 32, 32, 4),
    "m32n32k32w4": (32, 32, 32, 4),
    "m32n64k32w4": (32, 64, 32, 4),
    "m32n64k64w4": (32, 64, 64, 4),
    "m64n64k32w4": (64, 64, 32, 4),
    "m64n64k64w8": (64, 64, 64, 8),
}
DEFAULT_TILE = "m32n64k32w4"


def sample_indices(n, count=8):
    if n < 1 or count < 1:
        raise ValueError("positive sampling geometry required")
    return np.unique(np.linspace(0, n-1, min(n, count), dtype=np.int64))


def fp64_sample(packed, scales, x):
    """Independent FP64 selected token/output pairs; no dense whole matrix."""
    m, k = x.shape
    n = packed.shape[0]
    if packed.shape[1] * 2 != k:
        raise ValueError("projection width mismatch")
    ir, ic = sample_indices(m), sample_indices(n, 16)
    w = unpack(packed[ic], scales[ic]).astype(np.float64)
    return ir, ic, x[ir].astype(np.float64) @ w.T


def matrix_metrics(got, ref, tol=2e-4):
    if got.shape != ref.shape or not torch.isfinite(got).all() or not torch.isfinite(ref).all():
        raise ValueError("shape/nonfinite matrix output")
    a, b = got.float(), ref.float()
    diff = a-b
    rel = float(torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(b).clamp_min(1e-20))
    max_abs = float(diff.abs().max())
    if not math.isfinite(rel) or rel > tol:
        raise ValueError(f"matrix parity failed: relative L2={rel}, max abs={max_abs}")
    return {"relative_l2": rel, "max_abs": max_abs}


def sample_metrics(output, ir, ic, ref):
    got = output[torch.as_tensor(ir, device=output.device)[:, None],
                 torch.as_tensor(ic, device=output.device)[None, :]].cpu().numpy()
    if not np.isfinite(got).all() or not np.allclose(got, ref, rtol=2e-4, atol=3e-5):
        raise ValueError("independent FP64 sampled arithmetic mismatch")
    return float(np.max(np.abs(got-ref)))


def projection(args, reader):
    from .q4_prefill_kernel import launch
    tasks = [(shape, key) for shape in args.shapes
             for key in (PROJECTION_KEYS[shape] if reader is not None else (None,))]
    records, failures, checks = [], [], []
    for shape, key in tasks:
        n, k = SHAPES[shape]
        for seed in range(args.seeds):
            p, s, _ = fixture(n, k, seed) if reader is None else pack_projection(reader, key, seed)
            w = PackedMatrix(torch.from_numpy(p).cuda(), torch.from_numpy(s).cuda())
            dense = w.dense()
            for m in args.contexts:
                rng = np.random.default_rng(seed + 10007*m)
                host_x = rng.standard_normal((m, k), dtype=np.float32)
                ir, ic, fp64 = fp64_sample(p, s, host_x)
                x = torch.from_numpy(host_x).cuda()
                out = torch.empty((m, n), device="cuda", dtype=torch.float32)
                ref = torch.nn.functional.linear(x, dense)
                sample_metrics(ref, ir, ic, fp64)
                def resident():
                    torch.mm(x, dense.T, out=out)
                def materialize():
                    torch.mm(x, w.dense().T, out=out)
                arms = {"resident_fp32": resident, "resident_fp32_sham": resident,
                        "materialized_q4": materialize}
                for tile in args.tiles:
                    for precision in args.precisions:
                        def tiled(tile=tile, precision=precision):
                            launch(w.codes, w.scales, x, out, *TILES[tile], precision)
                        arms[f"{tile}/{precision}"] = tiled
                qualified = {}
                for arm, fn in arms.items():
                    try:
                        fn()
                        torch.cuda.synchronize()
                        metrics = matrix_metrics(out, ref)
                        metrics["fp64_sample_max_abs"] = sample_metrics(out, ir, ic, fp64)
                        first = out.clone()
                        fn()
                        torch.cuda.synchronize()
                        if not torch.equal(first, out):
                            raise ValueError("nondeterministic projection output")
                        del first
                        qualified[arm] = fn
                        checks.append({"key": key or shape, "tokens": m, "seed": seed,
                                       "arm": arm, **metrics})
                    except Exception as exc:
                        failures.append({"key": key or shape, "tokens": m, "seed": seed,
                                         "arm": arm, "error": repr(exc)})
                        if arm.startswith("resident") or arm == "materialized_q4":
                            raise
                order_rng = random.Random(seed)
                for trial in range(args.repeats):
                    order = list(qualified)
                    order_rng.shuffle(order)
                    for arm in order:
                        fn = qualified[arm]
                        fn()
                        _, gu, hu = timed(fn)
                        records.append({"key": key or shape, "tokens": m, "seed": seed,
                                        "arm": arm, "trial": trial,
                                        "gpu_us": gu, "host_us": hu})
                for fn in qualified.values():
                    fn()
                    matrix_metrics(out, ref)
                del qualified, arms, x, out, ref
            del dense, w, p, s
    groups = {}
    for row in records:
        groups.setdefault(f'{row["key"]}/{row["tokens"]}/{row["arm"]}', []).append(row)
    return {"mode": "projection", "evidence": "development_projection_only",
            "checks": checks, "failed_arms": failures, "timings": records,
            "summary": {k: {metric: summarize([r[metric] for r in g])
                            for metric in ("gpu_us", "host_us")} for k, g in groups.items()}}


def snapshot_cache(cache, context):
    return [(k[:, :, :context].cpu().clone(), v[:, :, :context].cpu().clone())
            for k, v in cache]


def cache_metrics(cache, expected, context):
    if len(cache) != len(expected):
        raise ValueError("logical KV visit mismatch")
    rows = []
    for i, ((k, v), (rk, rv)) in enumerate(zip(cache, expected)):
        # Keep comparisons to written prefix, not uninitialized tail.
        rows.append({"visit": i, "k": matrix_metrics(k[:, :, :context].cpu(), rk, tol=2e-3),
                     "v": matrix_metrics(v[:, :, :context].cpu(), rv, tol=2e-3)})
    return rows


def decode_trace(model, tokens, context, cache):
    return [model.forward(tokens[:, i:i+1], start=i, cache=cache).cpu()
            for i in range(context, tokens.shape[1])]


def logit_gate(got, ref):
    metrics = compare(got.cpu(), ref, "fp32")
    if not metrics["top1_equal"]:
        raise ValueError("prefill/decode top-1 mismatch")
    return metrics


def prefill_model(args, weights):
    from .q4_kernel import launch as gemv
    from .q4_prefill_kernel import launch as gemm

    def make_model(tile=None, precision=None):
        kwargs = {} if tile is None else {"prefill_kernel": gemm,
                     "prefill_tile": TILES[tile], "prefill_precision": precision}
        return PackedDecoder(weights, kernel=gemv, **kwargs)

    base = make_model()
    checks, records, failures, memory = [], [], [], []
    for context in args.contexts:
        for seed in range(args.seeds):
            g = torch.Generator().manual_seed(seed)
            tokens = torch.randint(VOCAB, (1, context+args.steps), generator=g).cuda()
            prefix = tokens[:, :context]
            capacity = context+args.steps
            # Reference is packed-only, with per-projection materialized FP32 GEMM.
            cache = base.cache(1, capacity)
            ref = base.forward(prefix, cache=cache).cpu()
            kv_ref = snapshot_cache(cache, context)
            trace_ref = decode_trace(base, tokens, context, cache)
            del cache
            torch.cuda.synchronize()
            arms = [("materialized_q4", None, None), ("materialized_q4_sham", None, None)]
            arms += [(f"{t}/{p}", t, p) for t in args.tiles for p in args.precisions]
            random.Random(seed).shuffle(arms)
            for arm, tile, precision in arms:
                model = cache = pre = result = trace = None
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    model = make_model(tile, precision)
                    cache = model.cache(1, capacity)
                    pre = model.forward(prefix, cache=cache)
                    pre_metrics = logit_gate(pre, ref)
                    kv = cache_metrics(cache, kv_ref, context)
                    trace = decode_trace(model, tokens, context, cache)
                    steps = [logit_gate(a, b) for a, b in zip(trace, trace_ref)]
                    if len(steps) != args.steps:
                        raise ValueError("decode trace length mismatch")
                    check = {"context": context, "seed": seed, "arm": arm,
                             "prefill": pre_metrics, "kv": kv, "decode": steps}
                    pre = trace = None
                    local_records = []
                    # Warmup and parity above are outside timed trials. Record
                    # qualification/setup-inclusive allocator peaks per arm.
                    for trial in range(args.repeats):
                        result, gu, hu = timed(lambda: model.forward(prefix, cache=cache))
                        logit_gate(result, ref)
                        local_records.append({"context": context, "seed": seed, "arm": arm,
                                              "trial": trial, "gpu_us": gu, "host_us": hu})
                    result = None
                    checks.append(check)
                    records.extend(local_records)
                    memory.append({"context": context, "seed": seed, "arm": arm,
                                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                   "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
                except Exception as exc:
                    failures.append({"context": context, "seed": seed, "arm": arm, "error": repr(exc)})
                    if arm.startswith("materialized"):
                        raise
                finally:
                    del model, cache, pre, result, trace
                    torch.cuda.synchronize()
            del kv_ref, ref, trace_ref, tokens, prefix
    groups = {}
    for row in records:
        groups.setdefault(f'{row["context"]}/{row["arm"]}', []).append(row)
    summary = {}
    for key, group in groups.items():
        summary[key] = {metric: summarize([r[metric] for r in group])
                        for metric in ("gpu_us", "host_us")}
        for clock in ("gpu", "host"):
            context = int(key.split("/")[0])
            summary[key][f"prefill_{clock}_tok_s"] = context*1e6/summary[key][f"{clock}_us"]["median_us"]
    return {"mode": "model", "evidence": "packed_only_prefill_development",
            "packed_weight_bytes": storage_bytes(weights), "checks": checks,
            "failed_arms": failures, "timings": records, "memory": memory, "summary": summary}


@torch.inference_mode()
def run(args):
    import triton
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("local SM120 GPU required")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.monotonic()
    if args.checkpoint is None:
        result = projection(args, None)
    else:
        with open_checkpoint(args.checkpoint, args.sha256) as reader:
            validate(reader)
            if args.mode == "projection":
                result = projection(args, reader)
            else:
                weights = make_packed_only(reader, "cuda")
        if args.mode == "model":
            result = prefill_model(args, weights)
    result.update({"experiment": "DG-SASS-01-F", "checkpoint_sha256": args.sha256,
                   "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                   "triton": triton.__version__, "cuda": torch.version.cuda, "visits": list(VISITS),
                   "source_sha256": digest(__file__), "kernel_sha256": digest(Path(__file__).with_name("q4_prefill_kernel.py")),
                   "tiles": {k: TILES[k] for k in args.tiles}, "precisions": args.precisions,
                   "total_seconds": time.monotonic()-t0})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["projection", "model"], default="projection")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--contexts", nargs="+", type=int, default=[16, 128])
    p.add_argument("--shapes", nargs="+", choices=list(SHAPES), default=["q_o", "core_gate_up", "core_down"])
    p.add_argument("--tiles", nargs="+", choices=list(TILES), default=[DEFAULT_TILE])
    p.add_argument("--precisions", nargs="+", choices=["tf32x3", "ieee"], default=["tf32x3"])
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    if (a.out.exists() or min(a.contexts) < 2 or max(a.contexts)+a.steps > 2048
            or min(a.steps, a.seeds) < 1 or a.steps > 8 or a.repeats < 3
            or bool(a.checkpoint) != bool(a.sha256)
            or (a.mode == "model" and a.checkpoint is None)
            or any(len(set(v)) != len(v) for v in (a.contexts, a.shapes, a.tiles, a.precisions))):
        p.error("invalid bounded workload or checkpoint configuration")
    try:
        result = run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment": "DG-SASS-01-F", "evidence": "failed_or_blocked",
                       "error": repr(exc), "source_sha256": digest(__file__)}, f, indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    if result["failed_arms"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
