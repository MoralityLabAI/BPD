"""DG-SASS-01 native tied Aleph GPU eager reference, per-visit KV.

Development benchmark. No quantized decode, CUDA graph or llama.cpp claims.
Only a local SHA-verified native FP32 safetensors export is accepted.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .bench import digest, summarize
from .checkpoint import VOCAB, HEADS, KV_HEADS, VISITS, open_checkpoint, validate


class TiedDecoder:
    def __init__(self, weights, heads=HEADS, kv=KV_HEADS, visits=VISITS):
        self.w = weights
        self.heads, self.kv, self.visits = heads, kv, tuple(visits)
        self.width = weights["embed.weight"].shape[1]
        self.vocab = weights["embed.weight"].shape[0]
        self.d = self.width // heads
        self.device = weights["embed.weight"].device
        self.dtype = weights["embed.weight"].dtype
        if self.d % 2 or heads % kv:
            raise ValueError("invalid GQA/RoPE geometry")

    def norm(self, x, w):
        z = x.float()
        return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps) * w.float()

    def lin(self, x, w):
        return F.linear(x.to(w.dtype), w)

    def embedding(self, ids):
        return F.embedding(ids, self.w["embed.weight"])

    def project_qkv(self, z, physical):
        prefix = f"blocks.{physical}."
        return tuple(self.lin(z, self.w[prefix + name + ".weight"])
                     for name in ("q", "kp", "v"))

    def project_swiglu(self, z, physical):
        prefix = f"blocks.{physical}."
        gate = self.lin(z, self.w[prefix + "gate.weight"])
        up = self.lin(z, self.w[prefix + "up.weight"])
        return F.silu(gate) * up

    def project_ffn(self, z, physical):
        return self.lin(self.project_swiglu(z, physical),
                        self.w[f"blocks.{physical}.down.weight"])

    def residual_ffn(self, x, physical):
        z = self.norm(x, self.w[f"blocks.{physical}.n2.weight"])
        return x + self.project_ffn(z, physical).float()

    def rotary(self, start, length):
        f = 10000.0 ** (-torch.arange(0, self.d, 2, device=self.device, dtype=torch.float32) / self.d)
        phase = torch.arange(start, start + length, device=self.device, dtype=torch.float32)[:, None] * f
        return phase.cos(), phase.sin()

    def rope(self, x, table):
        c, s = (v.to(x.dtype) for v in table)
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a*c-b*s, a*s+b*c), -1).flatten(-2)

    def block(self, x, physical, start, table, cache=None):
        prefix = f"blocks.{physical}."
        def w(name):
            return self.w[prefix + name + ".weight"]
        b, t, d = x.shape
        z = self.norm(x, w("n1"))
        q, k, v = self.project_qkv(z, physical)
        q = self.rope(q.reshape(b, t, self.heads, self.d).transpose(1, 2), table)
        k = self.rope(k.reshape(b, t, self.kv, self.d).transpose(1, 2), table)
        v = v.reshape(b, t, self.kv, self.d).transpose(1, 2)
        if cache is not None:
            ck, cv = cache
            ck[:, :, start:start+t].copy_(k)
            cv[:, :, start:start+t].copy_(v)
            k, v = ck[:, :, :start+t], cv[:, :, :start+t]
        if start:
            if t != 1:
                raise ValueError("only single-token cached advances after prefill")
            qg = q.reshape(b, self.kv, self.heads // self.kv, 1, self.d)
            score = (qg @ k.unsqueeze(2).transpose(-1, -2)).float() * self.d ** -.5
            a = (score.softmax(-1).to(v.dtype) @ v.unsqueeze(2)).reshape(b, self.heads, 1, self.d)
        else:
            k = k.repeat_interleave(self.heads // self.kv, dim=1)
            v = v.repeat_interleave(self.heads // self.kv, dim=1)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.lin(a.transpose(1, 2).reshape(b, t, d), w("o")).float()
        return self.residual_ffn(x, physical)

    def cache(self, batch, capacity):
        if min(batch, capacity) <= 0:
            raise ValueError("positive cache geometry required")
        shape = (batch, self.kv, capacity, self.d)
        # Each LOGICAL visit gets its own KV cache even when weights are tied.
        return [(torch.empty(shape, dtype=self.dtype, device=self.device),
                 torch.empty(shape, dtype=self.dtype, device=self.device)) for _ in self.visits]

    @torch.inference_mode()
    def forward(self, ids, start=0, cache=None, last_only=True):
        if ids.ndim != 2 or ids.dtype != torch.long or not ids.numel():
            raise ValueError("expected int64 [batch, time]")
        if start < 0 or (start and cache is None):
            raise ValueError("invalid cached offset")
        if cache is not None and (len(cache) != len(self.visits) or
                                  start + ids.shape[1] > cache[0][0].shape[2]):
            raise ValueError("cache capacity exceeded")
        x = self.embedding(ids).float()
        table = self.rotary(start, ids.shape[1])
        for visit, physical in enumerate(self.visits):
            x = self.block(x, physical, start, table, None if cache is None else cache[visit])
        if last_only:
            x = x[:, -1:]
        return self.lin(self.norm(x, self.w["norm.weight"]), self.w["embed.weight"]).float()


def compare(candidate, ref, dtype):
    if candidate.shape != ref.shape or not torch.isfinite(candidate).all() or not torch.isfinite(ref).all():
        raise ValueError("shape/nonfinite logit failure")
    a, b = candidate.float().flatten(), ref.float().flatten()
    mae = float((a-b).abs().mean())
    relative = float(torch.linalg.vector_norm(a-b) / torch.linalg.vector_norm(b).clamp_min(1e-20))
    cosine = float(F.cosine_similarity(a, b, dim=0))
    top1 = bool(torch.equal(candidate.argmax(-1), ref.argmax(-1)))
    # FP32 full-vs-cached gate; BF16 comparisons reported, never silently accepted.
    if dtype == "fp32" and (relative > 2e-3 or cosine < .99999):
        raise ValueError(f"FP32 logit parity failed: rel_l2={relative} cos={cosine}")
    return {"mae": mae, "relative_l2": relative, "cosine": cosine, "top1_equal": top1}


def load(args, dtype):
    with open_checkpoint(args.checkpoint, args.sha256, framework="pt") as reader:
        validate(reader)
        weights = {}
        for key in reader.keys():
            tensor = reader.get_tensor(key)
            # Match CPU reference's FP32 normalization and FP32 residual stream.
            target = torch.float32 if key == "norm.weight" or ".n1." in key or ".n2." in key else dtype
            weights[key] = tensor.to(device="cuda", dtype=target)
        return TiedDecoder(weights)


def timed(fn):
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter_ns()
    start.record()
    result = fn()
    stop.record()
    stop.synchronize()
    return result, start.elapsed_time(stop)*1000, (time.perf_counter_ns()-t0)/1000


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("local SM120 GPU required")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    # Load one physical tensor per key, no duplicate logical layer weights.
    t0 = time.monotonic()
    model = load(args, torch.float32 if args.dtype == "fp32" else torch.bfloat16)
    torch.cuda.synchronize()
    load_s = time.monotonic()-t0
    records, parity, outputs = [], [], []
    for context in args.contexts:
        for seed in range(args.seeds):
            g = torch.Generator(device="cpu").manual_seed(seed)
            # Synthetic token IDs, not a task or quality evaluation.
            tokens = torch.randint(VOCAB, (1, context + args.steps), generator=g).cuda()
            cache = model.cache(1, context + args.steps)
            prefix = tokens[:, :context]
            # Check cached decode vs full causal recomputation on matched prefixes.
            pre = model.forward(prefix, cache=cache)
            full = model.forward(prefix)
            parity.append({"context": context, "seed": seed, "step": 0, **compare(pre, full, args.dtype)})
            for j in range(min(2, args.steps)):
                n = context+j
                got = model.forward(tokens[:, n:n+1], start=n, cache=cache)
                ref = model.forward(tokens[:, :n+1])
                parity.append({"context": context, "seed": seed, "step": j+1, **compare(got, ref, args.dtype)})
            # Fixed prompt and teacher-forced tokens for matched timing.
            for trial in range(args.repeats):
                _, pre_gpu, pre_host = timed(lambda: model.forward(prefix, cache=cache))
                gpu_total, host_total = 0., 0.
                for j in range(args.steps):
                    n = context+j
                    _, gu, hu = timed(lambda: model.forward(tokens[:, n:n+1], start=n, cache=cache))
                    gpu_total += gu
                    host_total += hu
                records.append({"context": context, "seed": seed, "trial": trial,
                                "prefill_gpu_us": pre_gpu, "prefill_host_us": pre_host,
                                "decode_gpu_us_per_token": gpu_total/args.steps,
                                "decode_host_us_per_token": host_total/args.steps})
            # Greedy smoke, independently reset prefill. Output tokens retained.
            logits = model.forward(prefix, cache=cache)
            generated = []
            for j in range(args.steps):
                token = logits[:, -1].argmax(-1).view(1, 1)
                generated.append(token)
                logits = model.forward(token, start=context+j, cache=cache)
            outputs.append({"context": context, "seed": seed, "tokens": torch.cat(generated, 1).cpu().tolist()[0]})
            del cache, tokens, prefix, logits, generated
    summary = {}
    for context in args.contexts:
        group = [r for r in records if r["context"] == context]
        summary[str(context)] = {key: summarize([r[key] for r in group]) for key in (
            "prefill_gpu_us", "prefill_host_us", "decode_gpu_us_per_token", "decode_host_us_per_token")}
        for key in ("gpu", "host"):
            summary[str(context)][f"decode_{key}_tok_s"] = 1e6/summary[str(context)][f"decode_{key}_us_per_token"]["median_us"]
    return {"experiment": "DG-SASS-01 native eager reference", "evidence": "real_weight_engineering_pilot_only",
            "checkpoint_sha256": args.sha256.lower(), "source_sha256": digest(__file__),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
            "dtype": args.dtype, "visits": list(VISITS), "physical_blocks": 14,
            "parameters": sum(v.numel() for v in model.w.values()),
            "kv_semantics": "per_logical_visit", "load_seconds": load_s,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "tokens": outputs, "parity": parity, "timings": records, "summary": summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--contexts", nargs="+", type=int, default=[128, 512, 2040])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    if (a.out.exists() or min(a.steps, a.seeds, a.repeats, *a.contexts) < 1
            or max(a.contexts)+a.steps > 2048):
        p.error("invalid run; require context+steps<=2048 and fresh output")
    try:
        result = run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment": "DG-SASS-01 native eager reference", "evidence": "failed_or_blocked",
                       "error": repr(exc), "source_sha256": digest(__file__)}, f, indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
