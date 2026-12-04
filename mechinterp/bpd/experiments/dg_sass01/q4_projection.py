"""DG-SASS-01-C: Aleph-shaped group-64 Q4 projection discovery.

Synthetic weights, independent CPU quantized oracle. No checkpoint download,
no native token-level or direct-SASS speed claim. Optional CUDA/Triton.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .bench import digest, summarize

# (out, in), from DataGoblin CPU-LOOP-03 / engine.py at 7017ba397f8f4ab04581fb4023a23094f35fcb09
SHAPES = {
    "q_o": (2048, 2048),
    "k_v": (512, 2048),
    "core_gate_up": (8960, 2048),
    "core_down": (2048, 8960),
    "shell_gate_up": (8192, 2048),
    "shell_down": (2048, 8192),
    "lm_head": (49152, 2048),
}
GROUP = 64


def pack(w):
    """Independent symmetric Q4 fixture: scale fp16, code = q + 8.

    Adjacent values in each byte, low nibble first. This is a new explicit
    layout; no claim of binary compatibility with .alephp or GGUF.
    """
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2 or not w.size or w.shape[1] % GROUP or not np.isfinite(w).all():
        raise ValueError("finite matrix with K divisible by 64 required")
    g = w.reshape(w.shape[0], -1, GROUP)
    scale = (np.max(np.abs(g), axis=-1) / 7).astype(np.float16)
    if not np.isfinite(scale).all():
        raise ValueError("unrepresentable fp16 scale")
    safe = np.where(scale == 0, 1., scale.astype(np.float32))
    q = np.clip(np.rint(g / safe[..., None]), -8, 7).astype(np.int8)
    q = np.where(scale[..., None] == 0, 0, q).astype(np.int16) + 8
    q = q.reshape(w.shape)
    return (q[:, ::2] | (q[:, 1::2] << 4)).astype(np.uint8), scale


def unpack(packed, scales):
    packed, scales = np.asarray(packed), np.asarray(scales)
    if (packed.dtype != np.uint8 or scales.dtype != np.float16 or packed.ndim != 2
            or scales.shape != (packed.shape[0], packed.shape[1] * 2 // GROUP)
            or packed.shape[1] % (GROUP // 2)):
        raise ValueError("invalid group-64 packed geometry")
    q = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.float32)
    q[:, ::2] = (packed & 15).astype(np.float32) - 8
    q[:, 1::2] = (packed >> 4).astype(np.float32) - 8
    return (q.reshape(*scales.shape, GROUP) * scales[..., None]).reshape(q.shape)


def oracle(packed, scales, x, chunk=128):
    """FP64 dot of the same represented Q4 weights, bounded host scratch."""
    if x.shape != (packed.shape[1] * 2,):
        raise ValueError("input dimension mismatch")
    out = np.empty(packed.shape[0], dtype=np.float64)
    for start in range(0, len(out), chunk):
        end = start + chunk
        out[start:end] = unpack(packed[start:end], scales[start:end]).astype(np.float64) @ x.astype(np.float64)
    return out


def fixture(rows, cols, seed, chunk=128):
    rng = np.random.default_rng(seed)
    codes = np.empty((rows, cols // 2), dtype=np.uint8)
    scales = np.empty((rows, cols // GROUP), dtype=np.float16)
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        w = rng.standard_normal((end - start, cols), dtype=np.float32) / np.sqrt(cols)
        codes[start:end], scales[start:end] = pack(w)
    x = rng.standard_normal(cols, dtype=np.float32)
    return codes, scales, x


def verify(got, ref):
    got = np.asarray(got)
    if got.shape != ref.shape or not np.isfinite(got).all():
        raise ValueError("shape/nonfinite parity failure")
    if not np.allclose(got, ref, rtol=2e-4, atol=2e-5):
        raise ValueError(f"Q4 projection parity failed, max error {np.max(np.abs(got-ref))}")
    return float(np.max(np.abs(got-ref)))


def fused_factory():
    import triton
    import triton.language as tl

    @triton.jit
    def fused(p, s, x, y, K: tl.constexpr, TILE: tl.constexpr):
        row = tl.program_id(0)
        i = tl.arange(0, TILE)
        acc = tl.full((TILE,), 0., tl.float32)
        for start in range(tl.cdiv(K, TILE)):
            k = start * TILE + i
            valid = k < K
            byte = tl.load(p + row * (K // 2) + k // 2, valid, 0).to(tl.int32)
            code = tl.where(k % 2 == 0, byte & 15, byte >> 4)
            scale = tl.load(s + row * (K // 64) + k // 64, valid, 0).to(tl.float32)
            xv = tl.load(x + k, valid, 0)
            acc += (code.to(tl.float32) - 8.) * scale * xv
        tl.store(y + row, tl.sum(acc, axis=0))

    return fused


def run_inner(args, reader=None):
    import torch
    import triton
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("local SM120 required")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    fused = fused_factory()
    checks, records, failures = [], [], []
    from .checkpoint import PROJECTION_KEYS, pack_projection
    tasks = [(name, key) for name in args.shapes
             for key in (PROJECTION_KEYS[name] if reader is not None else (None,))]
    quantization = []
    for shape, key in tasks:
        m, k = SHAPES[shape]
        name = key or shape
        for seed in range(args.seeds):
            if reader is None:
                p, s, x = fixture(m, k, seed)
            else:
                p, s, x = pack_projection(reader, key, seed)
            ref = oracle(p, s, x)
            if reader is not None:
                # Quantization loss is separate from kernel arithmetic parity.
                sl = reader.get_slice(key)
                original = np.empty(m, dtype=np.float64)
                for i in range(0, m, 128):
                    original[i:i+128] = sl[i:i+128].astype(np.float64) @ x.astype(np.float64)
                quantization.append({"key": key, "seed": seed,
                                     "relative_l2": float(np.linalg.norm(ref-original) /
                                                          max(np.linalg.norm(original), 1e-30)),
                                     "max_abs": float(np.max(np.abs(ref-original)))})
            p, s, x = [torch.from_numpy(v).cuda() for v in (p, s, x)]
            def dequant():
                # Identical representable weights, materialized to FP32.
                q = torch.stack(((p & 15).to(torch.float32) - 8,
                                 (p >> 4).to(torch.float32) - 8), dim=-1)
                return (q.reshape(m, k // GROUP, GROUP) * s[..., None]).reshape(m, k)
            dense = dequant()
            dst = torch.empty(m, dtype=torch.float32, device="cuda")
            def resident():
                torch.mv(dense, x, out=dst)
            def materialize():
                torch.mv(dequant(), x, out=dst)
            arms = {"resident_fp32": resident, "resident_fp32_sham": resident,
                    "materialize_q4": materialize}
            # Predeclared schedule grid, report every attempted configuration.
            for tile in (() if args.fixed_byte_paired else (256, 512, 1024)):
                for warps in (4, 8):
                    def launch(tile=tile, warps=warps):
                        fused[(m,)](p, s, x, dst, k, tile, num_warps=warps)
                    arms[f"fused_t{tile}_w{warps}"] = launch
            if args.byte_paired or args.fixed_byte_paired:
                from .q4_kernel import launch as packed_launch
                for rows in ((4,) if args.fixed_byte_paired else (2, 4, 8)):
                    for tile in ((256,) if args.fixed_byte_paired else (128, 256, 512)):
                        def paired(rows=rows, tile=tile):
                            packed_launch(p, s, x, dst, rows, tile, 4)
                        arms[f"byte_paired_r{rows}_t{tile}_w4"] = paired
            valid = {}
            for arm, fn in arms.items():
                try:
                    fn()
                    first = dst.cpu().numpy()
                    err = verify(first, ref)
                    fn()
                    if not np.array_equal(first, dst.cpu().numpy()):
                        raise ValueError("nondeterministic output")
                    checks.append({"shape": name, "seed": seed, "arm": arm, "max_abs_error": err})
                    valid[arm] = fn
                except Exception as exc:
                    failures.append({"shape": name, "seed": seed, "arm": arm, "error": repr(exc)})
                    if arm.startswith("resident") or arm == "materialize_q4":
                        raise
            rng = random.Random(seed)
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            for trial in range(args.repeats):
                order = list(valid)
                rng.shuffle(order)
                for arm in order:
                    fn = valid[arm]
                    fn()
                    torch.cuda.synchronize()
                    start.record()
                    fn()
                    stop.record()
                    stop.synchronize()
                    records.append({"shape": name, "seed": seed, "trial": trial, "arm": arm,
                                    "gpu_us": start.elapsed_time(stop) * 1000})
            for arm, fn in valid.items():
                fn()
                verify(dst.cpu().numpy(), ref)
            del dense, p, s, x, dst, arms, valid
    groups = {}
    for row in records:
        groups.setdefault(row["shape"] + "/" + row["arm"], []).append(row["gpu_us"])
    return {"experiment": "DG-SASS-01-C", "evidence": ("real_weight_synthetic_activation_development_only" if reader is not None
                         else "synthetic_projection_development_only"),
            "checkpoint_sha256": args.sha256, "quantization_loss": quantization,
            "byte_paired_search": args.byte_paired, "fixed_byte_paired": args.fixed_byte_paired,
            "byte_paired_source_sha256": digest(Path(__file__).with_name("q4_kernel.py")) if args.byte_paired or args.fixed_byte_paired else None,
            "source_sha256": digest(__file__), "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda, "torch": torch.__version__, "triton": triton.__version__,
            "shapes": {n: SHAPES[n] for n in args.shapes}, "group": GROUP,
            "checks": checks, "failed_arms": failures, "timings": records,
            "summaries": {k: summarize(v) for k, v in groups.items()}}


def run(args):
    if args.checkpoint is None:
        return run_inner(args)
    from .checkpoint import open_checkpoint, validate
    with open_checkpoint(args.checkpoint, args.sha256) as reader:
        validate(reader)
        return run_inner(args, reader)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--byte-paired", action="store_true", help="also qualify the D-stage kernel across nine schedules")
    p.add_argument("--fixed-byte-paired", action="store_true", help="qualify only the frozen default and dense controls")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--shapes", nargs="+", choices=list(SHAPES), default=["q_o", "core_gate_up", "core_down"])
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--repeats", type=int, default=30)
    a = p.parse_args()
    if bool(a.checkpoint) != bool(a.sha256):
        p.error("checkpoint and trusted SHA-256 must be supplied together")
    if a.byte_paired and a.fixed_byte_paired:
        p.error("choose sweep or fixed qualification")
    if a.seeds < 1 or a.repeats < 5 or a.out.exists():
        p.error("invalid run or existing receipt")
    try:
        result = run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment": "DG-SASS-01-C", "evidence": "failed_or_blocked",
                       "error": repr(exc), "source_sha256": digest(__file__)}, f, indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
