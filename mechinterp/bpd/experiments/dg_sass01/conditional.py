"""Stage H: conditional group-64 Q4 FFN engineering pilot.

A structural salience proxy, not a trained BPD factor policy. Only decode FFN
channels change; prefill, attention, physical weights and logical visits remain.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .bench import digest, summarize
from .checkpoint import VISITS, VOCAB, open_checkpoint, validate
from .fusion import FusedDecoder, regroup, unique_storage_bytes
from .graph_decode import make_packed_only
from .native_decode import timed
from .q4_decode import PackedMatrix, storage_bytes

GROUP = 64
POLICIES = ("all", "certified", "random", "static", "sketch")
MODES = ("masked_dense", "compact")


def retain_count(groups, fraction):
    if not 0 < fraction <= 1 or groups < 1:
        raise ValueError("invalid retention")
    return max(1, min(groups, round(groups*fraction)))


def select_top(scores, count):
    if scores.ndim != 1 or not 1 <= count <= scores.numel():
        raise ValueError("invalid score shape/count")
    return torch.topk(scores, count, sorted=False).indices.sort().values.contiguous()


def channel_ids(ids):
    return (ids[:, None]*GROUP + torch.arange(GROUP, device=ids.device)).reshape(-1)


@dataclass
class GroupPolicy:
    down_strength: torch.Tensor
    static_scores: torch.Tensor
    coords: torch.Tensor
    gate_sketch: torch.Tensor
    up_sketch: torch.Tensor
    representative_strength: torch.Tensor
    random_order: torch.Tensor
    certified_active: torch.Tensor

    @property
    def groups(self):
        return self.static_scores.numel()

    @property
    def nbytes(self):
        return sum(v.numel()*v.element_size() for v in vars(self).values())

    def count(self, kind, fraction):
        if kind == "certified":
            return self.certified_active.numel()
        return retain_count(self.groups, fraction)

    def choose(self, z, kind, count):
        if kind == "certified":
            if count != self.certified_active.numel():
                raise ValueError("certificate count mismatch")
            return self.certified_active
        if kind == "all":
            if count != self.groups:
                raise ValueError("all policy requires full retention")
            return torch.arange(self.groups, device=z.device, dtype=torch.long)
        if kind == "random":
            return self.random_order[:count].sort().values.contiguous()
        if kind == "static":
            return select_top(self.static_scores, count)
        if kind != "sketch":
            raise ValueError("unknown selector")
        vec = z.float().reshape(-1).index_select(0, self.coords)
        gate = self.gate_sketch @ vec
        up = self.up_sketch @ vec
        scores = (F.silu(gate)*up).abs().reshape(self.groups, -1)
        scores = (scores*self.representative_strength).sum(dim=1)
        return select_top(scores, count)


def row_norms(matrix, chunk=128):
    out = []
    for i in range(0, matrix.shape[0], chunk):
        view = PackedMatrix(matrix.codes[i:i+chunk], matrix.scales[i:i+chunk])
        out.append(view.dense().square().sum(dim=1))
    return torch.cat(out)


def column_norms(matrix, chunk=128):
    out = torch.zeros(matrix.shape[1], device=matrix.device, dtype=torch.float32)
    for i in range(0, matrix.shape[0], chunk):
        view = PackedMatrix(matrix.codes[i:i+chunk], matrix.scales[i:i+chunk])
        out += view.dense().square().sum(dim=0)
    return out


@torch.inference_mode()
def make_policy(gate, up, down, seed, sketch_width=64, representatives=2):
    n, k = gate.shape
    if (up.shape != (n, k) or down.shape[1] != n or n % GROUP
            or not 1 <= representatives <= GROUP or not 1 <= sketch_width <= k):
        raise ValueError("invalid FFN geometry")
    g = n//GROUP
    d2 = column_norms(down)
    d = d2.sqrt()
    gn, un = row_norms(gate), row_norms(up)
    # Static group proxy: norm product, not an upper bound on actual contribution.
    static = (d*gn.sqrt()*un.sqrt()).reshape(g, GROUP).sum(dim=1)
    reps = torch.topk(d2.reshape(g, GROUP), representatives, dim=1).indices
    reps = (reps + torch.arange(g, device=gate.device)[:, None]*GROUP).reshape(-1)
    cpu_rng = torch.Generator().manual_seed(seed)
    coords = torch.randperm(k, generator=cpu_rng)[:sketch_width].sort().values.to(gate.device)
    random_order = torch.randperm(g, generator=cpu_rng).to(gate.device)
    # Unbiased subsampled linear dot estimator before the nonlinear score.
    scale = k/sketch_width
    gs = (gate.rows(reps).index_select(1, coords)*scale).contiguous()
    us = (up.rows(reps).index_select(1, coords)*scale).contiguous()
    # A channel has identically zero contribution if its represented gate
    # row, up row, or down column is exactly zero. All 64 channels must
    # satisfy this property before a group may be eliminated exactly.
    # Nonzero FP16 scales times nonzero integer Q4 codes cannot underflow
    # when squared in FP32; zero squared norm therefore certifies zero.
    zero_channel = (gn == 0) | (un == 0) | (d2 == 0)
    keep = (~zero_channel.reshape(g, GROUP).all(dim=1)).nonzero().flatten().contiguous()
    return GroupPolicy(d, static, coords, gs, us,
                       d.index_select(0, reps).reshape(g, representatives), random_order, keep)


def build_policies(weights, visits, seed, sketch_width, representatives):
    policies = {}
    for b in sorted(set(visits)):
        prefix = f"blocks.{b}."
        policies[b] = make_policy(weights[prefix+"gate.weight"],
                                  weights[prefix+"up.weight"],
                                  weights[prefix+"down.weight"],
                                  seed+1009*b, sketch_width, representatives)
    return policies


def masked_ffn(model, z, physical, ids):
    """Same masked function using full gate/up and full down as control."""
    activations = model.project_swiglu(z, physical)
    # Dense computation, zero excluded channels after the nonlinearity.
    selected = channel_ids(ids)
    mask = torch.zeros(activations.shape[-1], device=z.device, dtype=torch.bool)
    mask.index_fill_(0, selected, True)
    return model.lin(activations.masked_fill(~mask, 0.),
                     model.w[f"blocks.{physical}.down.weight"])


def compact_oracle(z, gate_up, down, ids):
    """Independent dense selected-row/column arithmetic, for CPU tests."""
    selected = channel_ids(ids)
    n = gate_up.shape[0]//2
    dense = gate_up.dense()
    gate = F.linear(z, dense.index_select(0, selected))
    up = F.linear(z, dense.index_select(0, selected+n))
    return F.linear(F.silu(gate)*up, down.dense().index_select(1, selected))


class ConditionalDecoder(FusedDecoder):
    def __init__(self, weights, groups, policies, *, policy="all", fraction=1.,
                 mode="compact", active_kernel=None, **kwargs):
        super().__init__(weights, groups, **kwargs)
        if policy not in POLICIES or mode not in MODES:
            raise ValueError("unknown conditional arm")
        if mode == "compact" and active_kernel is None:
            raise ValueError("compact arm requires an explicit kernel")
        self.policies, self.policy, self.fraction = policies, policy, fraction
        self.mode, self.active_kernel = mode, active_kernel
        self.trace = None
        self.replay = None
        self.cursor = 0

    def choose_ids(self, z, physical, count):
        return self.policies[physical].choose(z, self.policy, count)

    def select_groups(self, z, physical):
        """Return (count, ids), overridable by a global budget policy."""
        p = self.policies[physical]
        count = p.count(self.policy, self.fraction)
        if self.replay is None:
            ids = self.choose_ids(z, physical, count)
        else:
            block, ids = self.replay[self.cursor]
            if block != physical or ids.numel() != count:
                raise ValueError("frozen-mask replay mismatch")
        return count, ids

    def project_ffn(self, z, physical):
        if z.numel() != self.width or physical not in self.policies:
            return super().project_ffn(z, physical)
        count, ids = self.select_groups(z, physical)
        self.cursor += 1
        if self.trace is not None:
            self.trace.append((physical, ids.detach().clone()))
        if self.mode == "masked_dense":
            return masked_ffn(self, z, physical, ids)
        if count == 0:
            return torch.zeros_like(z, dtype=torch.float32)
        gate_up, _ = self.groups[physical, "gate_up"]
        down = self.w[f"blocks.{physical}.down.weight"]
        vec = z.float().contiguous().reshape(self.width)
        compact = torch.empty(count*GROUP, device=z.device, dtype=torch.float32)
        out = torch.empty(self.width, device=z.device, dtype=torch.float32)
        self.active_kernel(gate_up.codes, gate_up.scales, down.codes, down.scales,
                           vec, ids, compact, out, self.rows, self.tile, self.warps)
        return out.reshape(*z.shape[:-1], self.width)


def logit_metrics(got, ref):
    a, b = got.float(), ref.float()
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("invalid logits")
    diff = a-b
    rel = float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(b).clamp_min(1e-20))
    cos = float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))
    lp, lq = F.log_softmax(b, dim=-1), F.log_softmax(a, dim=-1)
    kl = float((lp.exp()*(lp-lq)).sum(dim=-1).mean())
    return {"relative_l2": rel, "cosine": cos, "kl_dense_to_candidate": kl,
            "top1_equal": bool(torch.equal(a.argmax(-1), b.argmax(-1)))}


def exact_gate(got, ref):
    metrics = logit_metrics(got, ref)
    if (metrics["relative_l2"] > .002 or metrics["cosine"] < .99999
            or not metrics["top1_equal"]):
        raise ValueError(f"same-mask parity failed: {metrics}")
    return metrics


def run_trace(model, tokens, context, *, capture_masks=False, replay=None):
    cache = model.cache(1, tokens.shape[1])
    # Prefill is dense regardless of policy; context >= 2 is required.
    pre = model.forward(tokens[:, :context], cache=cache)
    model.trace = [] if capture_masks else None
    model.replay, model.cursor = replay, 0
    out = []
    try:
        for i in range(context, tokens.shape[1]):
            out.append(model.forward(tokens[:, i:i+1], start=i, cache=cache).cpu())
        if replay is not None and model.cursor != len(replay):
            raise ValueError("unused frozen masks")
        return pre.cpu(), out, model.trace
    finally:
        model.trace, model.replay, model.cursor = None, None, 0


def weight_work(visits, weights, policies, policy, fraction):
    dense, active = 0, 0
    for b in visits:
        gate = weights[f"blocks.{b}.gate.weight"]
        down = weights[f"blocks.{b}.down.weight"]
        n, k = gate.shape
        count = policies[b].count(policy, fraction)*GROUP
        dense += n*(2*k+down.shape[0])
        active += count*(2*k+down.shape[0])
    return {"dense_ffn_weights_per_token": dense,
            "active_ffn_weights_per_token": active,
            "fraction_active": active/dense}


def timed_trace(model, tokens, context):
    cache = model.cache(1, tokens.shape[1])
    model.forward(tokens[:, :context], cache=cache)
    model.cursor = 0
    def decode():
        last = None
        for i in range(context, tokens.shape[1]):
            last = model.forward(tokens[:, i:i+1], start=i, cache=cache)
        return last
    last, gu, hu = timed(decode)
    model.cursor = 0
    return last.cpu(), gu/(tokens.shape[1]-context), hu/(tokens.shape[1]-context)


@torch.inference_mode()
def run(args):
    import triton
    from .q4_kernel import launch, launch_swiglu
    from .q4_prefill_kernel import launch as gemm
    from .sparse_ffn_kernel import launch as active
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("local SM120 GPU required")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    with open_checkpoint(args.checkpoint, args.sha256) as reader:
        validate(reader)
        weights = make_packed_only(reader, "cuda")
    before = storage_bytes(weights)
    groups = regroup(weights, VISITS)
    if unique_storage_bytes(weights, groups) != before:
        raise ValueError("regroup changed packed storage")
    policies = build_policies(weights, VISITS, args.policy_seed, args.sketch_width, args.representatives)
    torch.cuda.synchronize()
    load = {"packed_weight_bytes": before, "selector_bytes": sum(p.nbytes for p in policies.values()),
            "certified_zero_groups_by_block": {str(b): p.groups-p.certified_active.numel() for b,p in policies.items()},
            "setup_seconds": time.monotonic()-t0,
            "setup_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "setup_peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    kwargs = dict(arm="swiglu", kernel=launch, swiglu_kernel=launch_swiglu,
                  rows=args.rows, tile=args.tile, warps=args.warps)
    if args.tiled_prefill:
        kwargs.update(prefill_kernel=gemm, prefill_tile=(32,64,32,4), prefill_precision="tf32x3")
    baseline = FusedDecoder(weights, groups, **kwargs)
    def model_for(policy, fraction, mode):
        return ConditionalDecoder(weights, groups, policies, policy=policy, fraction=fraction,
                                  mode=mode, active_kernel=active, **kwargs)
    checks, receipts, timing = [], [], []
    for context in args.contexts:
        for seed in range(args.seeds):
            gen = torch.Generator().manual_seed(seed)
            tokens = torch.randint(VOCAB, (1, context+args.steps), generator=gen).cuda()
            dense_pre, dense_trace, _ = run_trace_baseline(baseline, tokens, context)
            jobs = [("all",1.), ("certified",1.), *[(p,f) for p in args.policies for f in args.fractions]]
            random.Random(seed).shuffle(jobs)
            for policy, fraction in jobs:
                ident = f"{policy}/{fraction:g}"
                try:
                    shadow = model_for(policy, fraction, "masked_dense")
                    sparse = model_for(policy, fraction, "compact")
                    pre, shadow_trace, frozen = run_trace(shadow, tokens, context, capture_masks=True)
                    exact_gate(pre, dense_pre)
                    pre2, replay_trace, _ = run_trace(sparse, tokens, context, replay=frozen)
                    exact_gate(pre2, dense_pre)
                    same_mask = [exact_gate(a,b) for a,b in zip(replay_trace, shadow_trace)]
                    # Dynamic masks can diverge after numerical drift. Score live trajectory
                    # separately; timing never uses frozen masks.
                    pre3, live_trace, live_masks = run_trace(sparse, tokens, context, capture_masks=True)
                    exact_gate(pre3, dense_pre)
                    dense_comparison = [logit_metrics(a,b) for a,b in zip(live_trace,dense_trace)]
                    live_vs_shadow = [logit_metrics(a,b) for a,b in zip(live_trace,shadow_trace)]
                    mask_matches = [bool(torch.equal(a[1],b[1])) for a,b in zip(frozen,live_masks)]
                    if len(same_mask) != args.steps or len(mask_matches) != args.steps*len(VISITS):
                        raise ValueError("incomplete trace")
                    if policy in ("all", "certified"):
                        for a,b in zip(live_trace,dense_trace):
                            exact_gate(a,b)
                    local = []
                    rng = random.Random(seed+23)
                    for trial in range(args.repeats):
                        arms = [("dense",baseline,dense_trace[-1]), ("dense_sham",baseline,dense_trace[-1]),
                                ("masked_dense",shadow,shadow_trace[-1]), ("compact",sparse,live_trace[-1])]
                        rng.shuffle(arms)
                        for mode,model,ref in arms:
                            torch.cuda.reset_peak_memory_stats()
                            out,gu,hu = timed_trace(model,tokens,context)
                            exact_gate(out,ref)
                            local.append({"context":context,"seed":seed,"policy":policy,"fraction":fraction,
                                          "arm":mode,"trial":trial,"gpu_us_per_token":gu,
                                          "host_us_per_token":hu,
                                          "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                                          "peak_reserved_bytes":torch.cuda.max_memory_reserved()})
                    checks.append({"context":context,"seed":seed,"policy":policy,"fraction":fraction,
                                   "same_frozen_mask":same_mask,"live_vs_dense":dense_comparison,
                                   "live_vs_masked_dense":live_vs_shadow,
                                   "live_mask_matches":sum(mask_matches),"mask_decisions":len(mask_matches),
                                   "active_group_counts":[ids.numel() for _,ids in live_masks],
                                   "frozen_group_ids":[{"physical":b,"groups":ids.cpu().tolist()} for b,ids in frozen],
                                   "live_group_ids":[{"physical":b,"groups":ids.cpu().tolist()} for b,ids in live_masks],
                                   "work":weight_work(VISITS,weights,policies,policy,fraction)})
                    receipts.append({"context":context,"seed":seed,"job":ident,"status":"qualified_same_mask"})
                    timing.extend(local)
                except Exception as exc:
                    receipts.append({"context":context,"seed":seed,"job":ident,"status":"failed","error":repr(exc)})
                    if policy in ("all", "certified"):
                        return {"experiment":"DG-SASS-01-H","evidence":"failed_or_blocked","load":load,
                                "receipts":receipts,"checks":checks,"timings":timing}
    grouped = {}
    for row in timing:
        key = f'{row["context"]}/{row["policy"]}/{row["fraction"]:g}/{row["arm"]}'
        grouped.setdefault(key,[]).append(row)
    summary = {}
    for key, rows in grouped.items():
        summary[key] = {m:summarize([r[m] for r in rows]) for m in ("gpu_us_per_token","host_us_per_token")}
        for clock in ("gpu","host"):
            summary[key][f"{clock}_tok_s"] = 1e6/summary[key][f"{clock}_us_per_token"]["median_us"]
    return {"experiment":"DG-SASS-01-H","evidence":"conditional_ffn_development_only",
            "checkpoint_sha256":args.sha256.lower(),"source_sha256":digest(__file__),
            "kernel_sha256":digest(Path(__file__).with_name("sparse_ffn_kernel.py")),
            "gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"cuda":torch.version.cuda,
            "triton":triton.__version__,"visits":list(VISITS),"load":load,
            "selector":{"policy_seed":args.policy_seed,"sketch_width":args.sketch_width,
                        "representatives":args.representatives,"learned_bpd":False},
            "receipts":receipts,"checks":checks,"timings":timing,"summary":summary}


def run_trace_baseline(model,tokens,context):
    cache = model.cache(1,tokens.shape[1])
    pre = model.forward(tokens[:,:context],cache=cache).cpu()
    trace = [model.forward(tokens[:,i:i+1],start=i,cache=cache).cpu()
             for i in range(context,tokens.shape[1])]
    return pre,trace,None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--contexts",type=int,nargs="+",default=[128,512])
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--policies",nargs="+",choices=POLICIES[2:],default=list(POLICIES[2:]))
    p.add_argument("--fractions",type=float,nargs="+",default=[.5,.75,.875])
    p.add_argument("--policy-seed",type=int,default=1701)
    p.add_argument("--sketch-width",type=int,default=64)
    p.add_argument("--representatives",type=int,default=2)
    p.add_argument("--rows",type=int,choices=[1,2,4,8],default=4)
    p.add_argument("--tile",type=int,choices=[128,256,512],default=256)
    p.add_argument("--warps",type=int,choices=[4,8],default=4)
    p.add_argument("--tiled-prefill",action="store_true")
    a=p.parse_args()
    if (a.out.exists() or min(a.contexts)<2 or max(a.contexts)+a.steps>2048
            or min(a.steps,a.seeds)<1 or a.steps>64 or a.repeats<3
            or any(not 0<f<1 for f in a.fractions) or not 1<=a.sketch_width<=2048
            or not 1<=a.representatives<=GROUP or len(set(a.policies))!=len(a.policies)
            or len(set(a.fractions))!=len(a.fractions)):
        p.error("invalid workload or existing receipt")
    try:
        result=run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment":"DG-SASS-01-H","evidence":"failed_or_blocked",
                       "error":repr(exc),"source_sha256":digest(__file__)},f,indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    if result["evidence"]=="failed_or_blocked" or any(r["status"]=="failed" for r in result["receipts"]):
        raise SystemExit(2)


if __name__=="__main__":
    main()
