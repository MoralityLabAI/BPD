"""DG-SASS-01: FP32 GEMV qualification on local CUDA, development only."""
from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

import numpy as np

N = 4096
UPSTREAM = "74867c26eebf965d3fdf2d7705084e85aca278d2"
CUBIN_SHA256 = "18c8d89bce31b03d21a1a8db89742b8d09392fed5cdf172cba7fdd04d1b6c154"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_cubin(path):
    path = Path(path).resolve(strict=True)
    if digest(path) != CUBIN_SHA256:
        raise ValueError("unapproved cubin SHA-256")
    return path


def fixture(seed, n=N, exact=True):
    rng = np.random.default_rng(seed)
    if exact:
        # Every product and every partial sum is exactly representable in FP32.
        if n * 64 >= 2**24:
            raise ValueError("fixture exceeds exact FP32 bound")
        a = rng.integers(-8, 9, (n, n), dtype=np.int16).astype(np.float32)
        x = rng.integers(-8, 9, n, dtype=np.int16).astype(np.float32)
    else:
        a = rng.standard_normal((n, n), dtype=np.float32)
        x = rng.standard_normal(n, dtype=np.float32)
    return a, x


def oracle(a, x):
    return a.astype(np.float64) @ x.astype(np.float64)


def verify(y, reference, exact):
    y = np.asarray(y)
    reference = np.asarray(reference)
    if y.shape != reference.shape or not np.isfinite(y).all():
        raise ValueError("shape/nonfinite failure")
    if exact:
        ok = np.array_equal(y, reference)
    else:
        ok = np.allclose(y, reference, rtol=1e-4, atol=2e-3)
    error = float(np.max(np.abs(y.astype(np.float64) - reference)))
    if not ok:
        raise ValueError(f"numerical qualification failed: max abs error={error}")
    return error


def summarize(rows):
    if not rows or any(not math.isfinite(x) or x <= 0 for x in rows):
        raise ValueError("nonpositive or missing timing")
    s = sorted(rows)
    return {"n": len(s), "min_us": s[0], "median_us": statistics.median(s),
            "p95_us": s[math.ceil(.95 * len(s)) - 1]}


def relative_effect(baseline, candidate):
    """Bounded signed fractional latency reduction for EvalMath input."""
    if min(baseline, candidate) <= 0:
        raise ValueError("positive times required")
    return (baseline - candidate) / max(baseline, candidate)


class DriverKernel:
    """Load an audited local module into the currently active torch CUDA context."""
    def __init__(self, path, grid, block):
        self.lib = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")
        self.module = C.c_void_p()
        self.function = C.c_void_p()
        self.grid, self.block = grid, block
        self._call("cuInit", C.c_uint(0))
        ctx = C.c_void_p()
        self._call("cuCtxGetCurrent", C.byref(ctx))
        if not ctx.value:
            raise RuntimeError("no active CUDA context")
        self._call("cuModuleLoad", C.byref(self.module), os.fsencode(path))
        try:
            self._call("cuModuleGetFunction", C.byref(self.function), self.module, b"mm")
        except BaseException:
            self.close()
            raise

    def _call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name}: CUDA driver error {status}")

    def __call__(self, a, x, out, stream):
        vals = [C.c_uint64(t.data_ptr()) for t in (out, a, x)]
        params = (C.c_void_p * len(vals))(*(C.addressof(v) for v in vals))
        self._call("cuLaunchKernel", self.function,
                   C.c_uint(self.grid), C.c_uint(1), C.c_uint(1),
                   C.c_uint(self.block), C.c_uint(1), C.c_uint(1),
                   C.c_uint(0), C.c_void_p(stream.cuda_stream),
                   params, C.c_void_p())

    def close(self):
        if self.module.value:
            self._call("cuModuleUnload", self.module)
            self.module = C.c_void_p()


def triton_factory():
    import triton
    import triton.language as tl

    @triton.jit
    def gemv(a, x, y, SIZE: tl.constexpr, TILE: tl.constexpr):
        row = tl.program_id(0)
        j = tl.arange(0, TILE)
        av = tl.load(a + row * SIZE + j)
        xv = tl.load(x + j)
        tl.store(y + row, tl.sum(av * xv, axis=0))

    def launch(a, x, out, stream):
        gemv[(N,)](a, x, out, N, N, num_warps=8)
    return launch


def run(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("local CUDA required; no CPU timing substitution")
    if torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("DG-SASS-01 requires SM120; no fallback")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    stream = torch.cuda.current_stream()
    # Dedicated output for each arm; keep allocations and JIT outside timing.
    a = torch.empty((N, N), dtype=torch.float32, device="cuda")
    x = torch.empty(N, dtype=torch.float32, device="cuda")
    outs = {}
    arms = {}
    modules = []
    provenance = {}
    def add(name, fn):
        arms[name] = fn
        outs[name] = torch.empty_like(x)
    def mv(a, x, out, stream):
        torch.mv(a, x, out=out)
    add("torch_mv", mv)
    add("torch_mv_sham", mv)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device="cuda")
    flush.zero_()
    props = torch.cuda.get_device_properties(0)
    if getattr(props, "L2_cache_size", 0) and flush.numel()*4 < 2*props.L2_cache_size:
        raise RuntimeError("cache eviction buffer too small")
    records, correctness = [], []
    try:
        if args.triton:
            add("triton", triton_factory())
        if args.ptx:
            ptx = Path(__file__).with_name("gemv4096.ptx")
            k = DriverKernel(ptx, 1024, 128)
            modules.append(k)
            add("ptx", k)
            provenance["ptx_sha256"] = digest(ptx)
        if args.cubin:
            if not args.allow_reviewed_external_cubin:
                raise ValueError("external cubin requires explicit review/opt-in")
            path = checked_cubin(args.cubin)
            k = DriverKernel(path, 512, 128)
            modules.append(k)
            add("upstream_sass", k)
            provenance["upstream_commit"] = UPSTREAM
            provenance["cubin_sha256"] = CUBIN_SHA256

        for seed in range(args.seeds):
            for exact in (True, False):
                host_a, host_x = fixture(seed, exact=exact)
                ref = oracle(host_a, host_x)
                a.copy_(torch.from_numpy(host_a))
                x.copy_(torch.from_numpy(host_x))
                for name, fn in arms.items():
                    fn(a, x, outs[name], stream)
                    stream.synchronize()
                    y = outs[name].cpu().numpy()
                    error = verify(y, ref, exact)
                    fn(a, x, outs[name], stream)
                    stream.synchronize()
                    if not np.array_equal(y, outs[name].cpu().numpy()):
                        raise ValueError(f"{name}: repeated output changed")
                    correctness.append({"seed": seed, "exact": exact, "arm": name,
                                        "max_abs_error": error})
                # Timing uses the non-integer workload only; randomized matched blocks.
                if exact:
                    continue
                rng = random.Random(seed)
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                for cache in ("warm", "evicted"):
                    for trial in range(args.repeats):
                        order = list(arms)
                        rng.shuffle(order)
                        for name in order:
                            fn = arms[name]
                            if cache == "evicted":
                                # Streaming read/write across 256 MiB; eviction is a proxy,
                                # not proof of a completely cold L2.
                                flush.add_(1)
                            else:
                                fn(a, x, outs[name], stream)
                            stream.synchronize()
                            t0 = time.perf_counter_ns()
                            start.record(stream)
                            fn(a, x, outs[name], stream)
                            stop.record(stream)
                            stop.synchronize()
                            host_us = (time.perf_counter_ns() - t0) / 1000
                            gpu_us = start.elapsed_time(stop) * 1000
                            records.append({"seed": seed, "cache": cache, "trial": trial,
                                            "arm": name, "host_us": host_us,
                                            "gpu_us": gpu_us})
                for name in arms:
                    verify(outs[name].cpu().numpy(), ref, False)

        summaries = {}
        for cache in ("warm", "evicted"):
            summaries[cache] = {}
            for name in arms:
                rs = [r for r in records if r["cache"] == cache and r["arm"] == name]
                summaries[cache][name] = {m: summarize([r[m] for r in rs])
                                          for m in ("gpu_us", "host_us")}
        return {"experiment": "DG-SASS-01", "evidence": "development_engineering_pilot_only",
                "gpu": props.name, "compute_capability": [12, 0],
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "source_sha256": digest(__file__), "provenance": provenance,
                "seeds": args.seeds, "repeats": args.repeats, "flush_bytes": flush.numel()*4,
                "correctness": correctness, "timings": records, "summaries": summaries}
    finally:
        stream.synchronize()
        for k in reversed(modules):
            k.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--triton", action="store_true")
    p.add_argument("--ptx", action="store_true")
    p.add_argument("--cubin", type=Path)
    p.add_argument("--allow-reviewed-external-cubin", action="store_true")
    args = p.parse_args()
    if args.seeds < 1 or args.repeats < 5:
        p.error("need >=1 seed and >=5 repeats")
    if args.out.exists():
        p.error("refusing to overwrite receipt")
    try:
        receipt = run(args)
    except Exception as exc:
        receipt = {"experiment": "DG-SASS-01", "evidence": "failed_or_blocked",
                   "error": repr(exc), "source_sha256": digest(__file__)}
        with args.out.open("x") as f:
            json.dump(receipt, f, indent=2)
        raise
    with args.out.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
