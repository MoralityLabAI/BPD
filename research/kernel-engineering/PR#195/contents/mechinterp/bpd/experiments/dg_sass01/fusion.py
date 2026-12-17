"""Stage G: shared-storage QKV and SwiGLU fusion in tied Aleph.

Development-only benchmark. Exact same packed representation across arms.
No external binaries, downloads, learned masks, or production speed claims.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .bench import digest, summarize
from .checkpoint import VISITS, VOCAB, open_checkpoint, validate
from .graph_decode import DynamicDecoder, GreedyState, make_packed_only, expected_trace, run_arm
from .q4_decode import PackedMatrix, storage_bytes
from .prefill import cache_metrics, snapshot_cache, logit_gate

GROUPS = {"qkv": ("q", "kp", "v"), "gate_up": ("gate", "up")}
ARMS = {
    "split": (False, False, False),
    "split_sham": (False, False, False),
    "qkv": (True, False, False),
    "grouped": (True, True, False),
    "swiglu": (True, True, True),
}


def regroup(weights, visits):
    """Consume dict entries, replace grouped matrices by contiguous row views.

    Temporary concatenations are charged to preparation; steady storage holds
    one copy only. Individual projections retain exact original row order.
    """
    groups = {}
    for physical in sorted(set(visits)):
        for label, names in GROUPS.items():
            keys = [f"blocks.{physical}.{name}.weight" for name in names]
            parts = [weights[key] for key in keys]
            if not all(isinstance(w, PackedMatrix) for w in parts):
                raise ValueError("grouping requires packed matrices")
            if len({w.shape[1] for w in parts}) != 1 or len({w.device for w in parts}) != 1:
                raise ValueError("incompatible projection group")
            sizes = tuple(w.shape[0] for w in parts)
            if label == "gate_up" and sizes[0] != sizes[1]:
                raise ValueError("SwiGLU gate/up row mismatch")
            fused = PackedMatrix(torch.cat([w.codes for w in parts], dim=0),
                                 torch.cat([w.scales for w in parts], dim=0))
            offset = 0
            for key, size in zip(keys, sizes):
                weights[key] = PackedMatrix(fused.codes[offset:offset+size],
                                            fused.scales[offset:offset+size])
                offset += size
            groups[physical, label] = (fused, sizes)
    return groups


def unique_storage_bytes(weights, groups):
    """Count backing buffers once, including row views."""
    storages = {}
    for item in list(weights.values()) + [value[0] for value in groups.values()]:
        tensors = (item.codes, item.scales) if isinstance(item, PackedMatrix) else (item,)
        for t in tensors:
            storage = t.untyped_storage()
            storages[(str(t.device), storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


def projection_launches(visits, arm, single_token=True):
    qkv, gate_up, swiglu = ARMS[arm]
    # q/k/v, o, gate/up, down; plus tied head, excluding embedding lookup.
    per_visit = (1 if qkv else 3) + 1 + (1 if gate_up else 2) + 1
    return {"linear_per_visit": per_visit, "linear_total": len(visits)*per_visit+1,
            "separate_activation_ops_per_visit": 0 if swiglu and single_token else 2}


class FusedDecoder(DynamicDecoder):
    def __init__(self, weights, groups, *, arm="split", swiglu_kernel=None, **kwargs):
        super().__init__(weights, **kwargs)
        self.groups = groups
        self.qkv_fused, self.gate_up_fused, self.swiglu_fused = ARMS[arm]
        self.swiglu_kernel = swiglu_kernel
        if self.swiglu_fused and self.swiglu_kernel is None:
            raise ValueError("fused SwiGLU arm requires a kernel")

    def project_qkv(self, z, physical):
        if not self.qkv_fused:
            return super().project_qkv(z, physical)
        matrix, sizes = self.groups[physical, "qkv"]
        return self.lin(z, matrix).split(sizes, dim=-1)

    def project_swiglu(self, z, physical):
        if not self.gate_up_fused:
            return super().project_swiglu(z, physical)
        matrix, sizes = self.groups[physical, "gate_up"]
        k = matrix.shape[1]
        if self.swiglu_fused and z.numel() == k:
            x = z.float().contiguous().reshape(k)
            out = torch.empty(sizes[0], device=z.device, dtype=torch.float32)
            self.swiglu_kernel(matrix.codes, matrix.scales, x, out,
                               self.rows, self.tile, self.warps)
            return out.reshape(*z.shape[:-1], sizes[0])
        gate, up = self.lin(z, matrix).split(sizes, dim=-1)
        return F.silu(gate) * up


@torch.inference_mode()
def run(args):
    import triton
    from .q4_kernel import launch, launch_swiglu
    from .q4_prefill_kernel import launch as gemm
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("local SM120 GPU required")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with open_checkpoint(args.checkpoint, args.sha256) as reader:
        validate(reader)
        weights = make_packed_only(reader, "cuda")
    before = storage_bytes(weights)
    groups = regroup(weights, VISITS)
    torch.cuda.synchronize()
    after = unique_storage_bytes(weights, groups)
    if before != after:
        raise ValueError("regrouping changed resident weight storage")
    load = {"packed_weight_bytes": after, "preparation_seconds": time.monotonic()-start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    kwargs = {"kernel": launch, "rows": args.rows, "tile": args.tile, "warps": args.warps}
    if args.tiled_prefill:
        kwargs.update(prefill_kernel=gemm, prefill_tile=(32, 64, 32, 4),
                      prefill_precision="tf32x3")
    base = FusedDecoder(weights, groups, arm="split", **kwargs)
    checks, receipts, timings = [], [], []
    for context in args.contexts:
        for seed in range(args.seeds):
            g = torch.Generator().manual_seed(seed)
            prefix = torch.randint(VOCAB, (1, context), generator=g).cuda()
            expected = expected_trace(base, prefix, args.steps)
            oracle = GreedyState(base, context, args.steps)
            oracle.reset(prefix)
            kv_ref = snapshot_cache(oracle.cache, context)
            del oracle
            jobs = [(arm, execution) for arm in args.arms
                    for execution in (["sliced_eager", "fixed_eager", "dynamic_graph"] if args.graph else ["sliced_eager"])]
            random.Random(seed).shuffle(jobs)
            for arm, execution in jobs:
                model = state = None
                try:
                    model = FusedDecoder(weights, groups, arm=arm,
                                         swiglu_kernel=launch_swiglu, **kwargs)
                    state = GreedyState(model, context, args.steps)
                    pre = logit_gate(state.reset(prefix), expected[0])
                    kv = cache_metrics(state.cache, kv_ref, context)
                    del state
                    state = None
                    receipt, parity, rows = run_arm(model, prefix, context, seed, expected, args, execution)
                    for row in rows:
                        row["execution"] = execution
                        row["arm"] = arm
                    for row in parity:
                        row["execution"] = execution
                        row["arm"] = arm
                    receipt.update(execution=execution, arm=arm,
                                   expected_launches=projection_launches(VISITS, arm))
                    checks.append({"arm": arm, "execution": execution, "context": context,
                                   "seed": seed, "prefill": pre, "kv": kv, "greedy": parity})
                    receipts.append(receipt)
                    timings.extend(rows)
                except Exception as exc:
                    receipts.append({"arm": arm, "execution": execution, "context": context,
                                     "seed": seed, "status": "failed", "error": repr(exc)})
                    if execution == "sliced_eager" and arm in ("split", "split_sham"):
                        return {"experiment": "DG-SASS-01-G", "evidence": "failed_or_blocked",
                                "checkpoint_sha256": args.sha256, "load": load,
                                "receipts": receipts, "checks": checks, "timings": timings}
                    if torch.cuda.is_current_stream_capturing():
                        raise
                finally:
                    del model, state
                    torch.cuda.synchronize()
            del kv_ref, expected, prefix
    grouped = {}
    for row in timings:
        key = f'{row["context"]}/{row["arm"]}/{row["execution"]}'
        grouped.setdefault(key, []).append(row)
    summary = {}
    for key, rows in grouped.items():
        context = int(key.split("/")[0])
        summary[key] = {metric: summarize([r[metric] for r in rows]) for metric in (
            "prefill_gpu_us", "prefill_host_us", "decode_gpu_us_per_token", "decode_host_us_per_token")}
        for clock in ("gpu", "host"):
            summary[key][f"prefill_{clock}_tok_s"] = context*1e6/summary[key][f"prefill_{clock}_us"]["median_us"]
            summary[key][f"decode_{clock}_tok_s"] = 1e6/summary[key][f"decode_{clock}_us_per_token"]["median_us"]
    return {"experiment": "DG-SASS-01-G", "evidence": "shared_storage_fusion_development",
            "checkpoint_sha256": args.sha256.lower(), "source_sha256": digest(__file__),
            "kernel_sha256": digest(Path(__file__).with_name("q4_kernel.py")),
            "prefill_kernel_sha256": digest(Path(__file__).with_name("q4_prefill_kernel.py")),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "triton": triton.__version__, "cuda": torch.version.cuda, "visits": list(VISITS),
            "tiled_prefill": args.tiled_prefill, "load": load,
            "schedule": {"rows": args.rows, "tile_bytes": args.tile, "warps": args.warps},
            "receipts": receipts, "checks": checks, "timings": timings, "summary": summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--contexts", nargs="+", type=int, default=[128, 512])
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--capacity", type=int)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--rows", type=int, choices=[1, 2, 4, 8], default=4)
    p.add_argument("--tile", type=int, choices=[128, 256, 512], default=256)
    p.add_argument("--warps", type=int, choices=[4, 8], default=4)
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    p.add_argument("--graph", action="store_true")
    p.add_argument("--tiled-prefill", action="store_true")
    a = p.parse_args()
    if (a.out.exists() or min(a.steps, a.seeds, *a.contexts) < 1 or a.repeats < 3
            or a.steps > 64 or max(a.contexts)+a.steps > 2048
            or (a.capacity is not None and not max(a.contexts)+a.steps <= a.capacity <= 2048)
            or len(set(a.arms)) != len(a.arms) or "split" not in a.arms
            or "split_sham" not in a.arms):
        p.error("invalid bounded workload, baseline, or existing receipt")
    try:
        receipt = run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment": "DG-SASS-01-G", "evidence": "failed_or_blocked",
                       "error": repr(exc), "source_sha256": digest(__file__)}, f, indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    if receipt["evidence"] == "failed_or_blocked" or any(
            r["status"] == "failed" for r in receipt["receipts"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
