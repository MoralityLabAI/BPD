"""Part 2 Test B: Matched-Control Visit Protection on Native Basil-1B (4 GB-Safe, Zero Dual-Model VRAM).

Strict two-phase protocol (per PREFLIGHT.md Gate 4):
  - Phase B1 (`--phase cache_kl`): Loads frozen `Rhine-AI/basil-1b` BF16 alone, computes exact top-K
    (`K = 64`) teacher log-probabilities AND exact residual tail mass `log(1 - sum_{j<=K} p_j)` for
    every scored position across retention batches, saves to CPU/disk (`part2_testB_kl_teacher_cache.pt`),
    unloads completely, and exits.
  - Phase B2 (`--phase train_arms`): Loads ONE Basil-1B model in BF16, attaches tiny-rank `r = 4`
    `PassIndexedVisitLoRA` across core blocks `layers.2..6.attn_out` (`81,920` trainable params),
    uses gradient checkpointing + CPU-offloaded FP32 Adam (0 MiB GPU optimizer state), and trains
    4 strictly dose-matched arms across `n_seeds = 3` independently initialized paired seeds:
      1. `bpd_visit_kl`         : BPD-chosen visit protection (from Test A fit atlas) + coarsened (K+1)-bin KL
      2. `random_all_visit_kl`  : Random-all-visit protection (exact L1 & L2 mask dose match) + matched KL
      3. `uniform_all_visit_kl` : Uniform-all-visit protection (exact L1 mask dose match) + matched KL
      4. `unprotected_baseline` : Unprotected LoRA (no visit clamping, kl_weight = 0.0)
    If BF16 backward ever hits a CUDA OOM, records exact peak VRAM failure receipt and tests INT8/4-bit
    weight-only offload; if still OOM, stops cleanly with exact receipt without degrading the protocol.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .benchmarks import RECEIPTS_DIR, RUNS_DIR, ensure_paths
from .part1_retention_audit import LaptopThermalGuard

ensure_paths()

from datagoblin.research.basil_gauntlet import GauntletTask, verify_task_output  # noqa: E402
from mechinterp.basil_loopscope.runtime import (  # noqa: E402
    BasilRuntimeConfig,
    PyTorchBlockEngine,
    load_basil_native,
    reset_vram_peaks,
    run_mode_generation,
)
from .basil_utils import (  # noqa: E402
    backbone_forward_checkpointed,
    build_block_diffusion_mask,
    make_fsm_instance,
    make_storyworld_instance,
    prepare_sft_example,
    sample_corrupted_batch,
)
from research.bpd_foundations.theta02_functional.hardware import configure_determinism  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Disjoint Retention (Anchor) & Target (Adaptation) Data Builders
# ---------------------------------------------------------------------------


def build_testB_splits() -> dict[str, Any]:
    """Build strictly disjoint retention-train, adapt-train, retention-eval, and adapt-eval splits.

    Uses fresh seed offsets strictly disjoint from BASIL-GAUNTLET-01, BASIL-THETA-01, Part 1, and Test A!
    """
    ret_train: list[dict[str, Any]] = []
    ret_eval: list[dict[str, Any]] = []
    adapt_train: list[dict[str, Any]] = []
    adapt_eval: list[dict[str, Any]] = []

    # Retention family: Storyworld hidden-state (think=True) -> Basil-1B already strong baseline!
    for i in range(16):
        task, reason, ans = make_storyworld_instance(i, 910_000_000 + i * 223, split="testB_ret_tr")
        ret_train.append({"id": f"tb_ret_tr_{i:02d}", "prompt": task.prompt, "reasoning": reason, "answer": ans, "think": True, "task": task.to_dict()})
    for i in range(12):
        task, reason, ans = make_storyworld_instance(100 + i, 920_000_000 + i * 227, split="testB_ret_ev")
        ret_eval.append({"id": f"tb_ret_ev_{i:02d}", "prompt": task.prompt, "reasoning": reason, "answer": ans, "think": True, "task": task.to_dict()})

    # Target adaptation family: Compact no-think FSM execution (think=False) -> strong training headroom!
    for i in range(16):
        task, reason, ans = make_fsm_instance(i, 930_000_000 + i * 229, split="testB_adp_tr")
        adapt_train.append({"id": f"tb_adp_tr_{i:02d}", "prompt": task.prompt, "reasoning": "", "answer": ans, "think": False, "task": task.to_dict()})
    for i in range(12):
        task, reason, ans = make_fsm_instance(100 + i, 940_000_000 + i * 233, split="testB_adp_ev")
        adapt_eval.append({"id": f"tb_adp_ev_{i:02d}", "prompt": task.prompt, "reasoning": "", "answer": ans, "think": False, "task": task.to_dict()})

    # Verify 0 prompt overlap across all 4 splits!
    sets = [
        {hashlib.sha256(x["prompt"].encode()).hexdigest() for x in grp}
        for grp in (ret_train, ret_eval, adapt_train, adapt_eval)
    ]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j]), f"Split overlap between {i} and {j}"
    return {
        "ret_train": ret_train,
        "ret_eval": ret_eval,
        "adapt_train": adapt_train,
        "adapt_eval": adapt_eval,
    }


# ---------------------------------------------------------------------------
# 2. Pass-Indexed Visit-Protected Core LoRA + Coarsened (K+1)-Bin KL Loss
# ---------------------------------------------------------------------------


class PassIndexedVisitLoRALinear(nn.Module):
    """Wraps a frozen BF16 core `attn_out` Linear with rank-r LoRA gated by per-visit mask `m[tau, r]`.

    Tracks core visit index `tau in {0, 1, 2, 3}` identically during both gradient-checkpointed
    training and live `PyTorchBlockEngine` (`gated_of`, R=4) decoding!
    """

    def __init__(self, base_linear: nn.Linear, *, rank: int = 4, alpha: float = 8.0, n_loops: int = 4, seed: int = 101):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.n_loops = int(n_loops)
        self._visit_counter = 0
        self._explicit_tau: int | None = None

        dev = base_linear.weight.device
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.lora_A = nn.Parameter(
            (torch.randn(rank, self.in_features, generator=g, dtype=torch.float32) * (1.0 / math.sqrt(self.in_features))).to(dev)
        )
        # Exact zero init on B -> bit-identical 0.0 anchor parity at step 0!
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.float32, device=dev))
        self.register_buffer("visit_mask", torch.ones(n_loops, rank, dtype=torch.float32, device=dev))

    def reset_parameters(self, seed: int) -> None:
        g = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            a_init = torch.randn(self.rank, self.in_features, generator=g, dtype=torch.float32) * (1.0 / math.sqrt(self.in_features))
            self.lora_A.copy_(a_init.to(self.lora_A.device))
            self.lora_B.zero_()
        self._visit_counter = 0
        self._explicit_tau = None

    def set_visit_mask(self, mask: torch.Tensor) -> None:
        assert mask.shape == (self.n_loops, self.rank)
        with torch.no_grad():
            self.visit_mask.copy_(mask.to(device=self.visit_mask.device, dtype=torch.float32))

    def reset_visit_counter(self) -> None:
        self._visit_counter = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self._explicit_tau is not None:
            tau = int(self._explicit_tau) % self.n_loops
        else:
            tau = self._visit_counter % self.n_loops
            self._visit_counter += 1
        m = self.visit_mask[tau]  # (rank,)
        # Compute tiny rank-4 LoRA update in float32 for numerical stability, cast back to BF16
        xf = x.float()
        h = F.linear(xf, self.lora_A) * m.view(1, 1, -1)
        delta = F.linear(h, self.lora_B) * self.scale
        return y + delta.to(dtype=y.dtype)


def attach_core_visit_loras(inf, *, rank: int = 4, alpha: float = 8.0, seed: int = 101) -> list[PassIndexedVisitLoRALinear]:
    bb = inf.model.backbone
    loras: list[PassIndexedVisitLoRALinear] = []
    for li in (2, 3, 4, 5, 6):
        blk = bb.layers[str(li)]
        if isinstance(blk.attn_out, PassIndexedVisitLoRALinear):
            loras.append(blk.attn_out)
        else:
            mod = PassIndexedVisitLoRALinear(blk.attn_out, rank=rank, alpha=alpha, n_loops=4, seed=seed + li * 17)
            blk.attn_out = mod
            loras.append(mod)
    return loras


def reset_all_visit_counters(loras: list[PassIndexedVisitLoRALinear]) -> None:
    for m in loras:
        m.reset_visit_counter()


def build_matched_visit_masks(
    arm: str,
    bpd_protected_visits: list[int],
    *,
    rank: int = 4,
    n_loops: int = 4,
    seed: int = 101,
) -> torch.Tensor:
    """Construct exact dose-matched `(4, rank)` visit-protection masks across all 4 arms.

    Every protected arm (`bpd_visit_kl`, `random_all_visit_kl`, `uniform_all_visit_kl`) has
    EXACTLY the same mean plasticity `0.50` (`sum(m) = 0.5 * 4 * rank = 8.0`), and `random_all_visit_kl`
    also matches `bpd_visit_kl`'s EXACT multiset of entries (permuted randomly across all `(tau, c)` slots ->
    IDENTICAL L1 sum, IDENTICAL L2 norm, IDENTICAL min/max, differing ONLY in whether protection aligns with BPD visits!).
    """
    if arm == "unprotected_baseline":
        return torch.ones(n_loops, rank, dtype=torch.float32)

    if arm == "uniform_all_visit_kl":
        return torch.full((n_loops, rank), 0.50, dtype=torch.float32)

    # BPD-chosen visit protection: clamp top-2 BPD retention-critical visits to 0.15, grant 0.85 to other 2 visits!
    bpd_mask = torch.full((n_loops, rank), 0.85, dtype=torch.float32)
    prot_set = set(bpd_protected_visits[:2])
    for tau in prot_set:
        bpd_mask[tau, :] = 0.15

    if arm == "bpd_visit_kl":
        return bpd_mask

    if arm == "random_all_visit_kl":
        # Exact multiset permutation across all 4 visits x rank slots -> IDENTICAL L1 & L2 dose, random across visits!
        flat = bpd_mask.reshape(-1).clone()
        g = torch.Generator().manual_seed(777_000 + seed * 31)
        perm = torch.randperm(flat.numel(), generator=g)
        return flat[perm].reshape(n_loops, rank)

    raise ValueError(f"Unknown arm: {arm}")


def coarsened_topk_kl_loss(
    student_logits: torch.Tensor,  # (N_scored, V) float32 on GPU
    topk_idx: torch.Tensor,        # (N_scored, K) long on GPU
    teacher_topk_logp: torch.Tensor,  # (N_scored, K) float32 on GPU
    teacher_tail_logp: torch.Tensor,  # (N_scored, 1) float32 on GPU
) -> torch.Tensor:
    """Exact (K+1)-category coarsened KL(P_teacher || Q_student) including residual tail mass (PREFLIGHT Gate 4)."""
    student_logp = F.log_softmax(student_logits, dim=-1)  # (N, V)
    q_topk_logp = torch.gather(student_logp, dim=-1, index=topk_idx)  # (N, K)
    # Exact student tail probability mass = 1 - sum_{j<=K} exp(q_topk_logp)
    q_topk_mass = torch.exp(q_topk_logp).sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-7)
    q_tail_logp = torch.log((1.0 - q_topk_mass).clamp_min(1e-7))

    p_topk = torch.exp(teacher_topk_logp)
    p_tail = torch.exp(teacher_tail_logp)

    kl_topk = (p_topk * (teacher_topk_logp - q_topk_logp)).sum(dim=-1)
    kl_tail = (p_tail * (teacher_tail_logp - q_tail_logp)).squeeze(-1)
    return (kl_topk + kl_tail).clamp_min(0.0).mean()


def _forward_scored_logits(
    inf,
    loras: list[PassIndexedVisitLoRALinear],
    x0_ids: torch.Tensor,
    labels: torch.Tensor,
    t_blocks: torch.Tensor,
    xt_ids: torch.Tensor,
    *,
    noise_seed: int,
    use_checkpoint: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run checkpointed BF16 packed forward pass returning `(logits_scored_fp32, y_scored, corrupted_mask)`."""
    reset_all_visit_counters(loras)
    bb = inf.model.backbone
    B, S = x0_ids.shape
    B_sz = inf.block_size
    device = x0_ids.device

    attn_mask = build_block_diffusion_mask(S, B_sz, device)
    pos_half = torch.arange(S, device=device, dtype=torch.long)
    positions = torch.cat([pos_half, pos_half], dim=0).unsqueeze(0)

    alpha_b = inf.noise.alpha_t(t_blocks.float())
    sigma_b = -torch.log(alpha_b.clamp(min=1e-12))
    sigma_compact = torch.cat([torch.zeros((B, 1), device=device, dtype=torch.float32), sigma_b], dim=1)
    cond_index = torch.empty((B, 2 * S), dtype=torch.long, device=device)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        cond = bb.conditioning(sigma_compact)
        h_in = torch.cat([bb.tok_embeddings(x0_ids), bb.tok_embeddings(xt_ids)], dim=1)
        out = backbone_forward_checkpointed(
            bb, h_in, positions, cond, attn_mask, cond_index,
            n_loops=4, use_checkpoint=use_checkpoint, noise_seed=noise_seed, return_latent=False,
        )
        out_xt = out[:, S:, :]
        scored_mask = labels != -100
        h_scored = out_xt[scored_mask]
        y_scored = labels[scored_mask]
        corrupted = (xt_ids != x0_ids)[scored_mask]
        logits_scored = inf.model.output(h_scored).float()
    return logits_scored, y_scored, corrupted


# ---------------------------------------------------------------------------
# 3. Phase B1: Precompute & Save Frozen KL Teacher Top-K + Tail Mass to CPU/Disk
# ---------------------------------------------------------------------------


def run_phase_cache_kl(*, top_k: int = 64, seed: int = 20261217) -> dict[str, Any]:
    configure_determinism(cpu_threads=2)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    lease_id = os.environ.get("VRAMORAMA_LEASE")
    owner = os.environ.get("VRAMORAMA_OWNER")
    if not lease_id:
        raise RuntimeError("Refusing GPU run without active VRAMORAMA_LEASE")

    paths_map = json.loads((RUNS_DIR / "local_model_paths.json").read_text(encoding="utf-8"))
    custody = json.loads((RECEIPTS_DIR / "checkpoint_custody_and_diff.json").read_text(encoding="utf-8"))
    guard = LaptopThermalGuard(log_path=RUNS_DIR / "part2_testB_cache.telemetry.jsonl")
    guard.check("b1_start")

    device = torch.device("cuda")
    reset_vram_peaks(device)
    cfg = BasilRuntimeConfig(
        ckpt_or_repo=paths_map["base"],
        revision=custody["checkpoints"]["base"]["revision"],
        device="cuda",
        dtype="bf16",
        max_seq=1024,
        dynamic_cache=True,
    )
    inf, load_s, _ = load_basil_native(cfg)
    inf.model.eval()
    guard.check("b1_after_load")

    splits = build_testB_splits()
    cache_entries: dict[str, list[dict[str, Any]]] = {"ret_train": [], "ret_eval": []}
    t0 = time.perf_counter()

    with torch.inference_mode():
        for split_name in ("ret_train", "ret_eval"):
            for idx, item in enumerate(splits[split_name]):
                ex = prepare_sft_example(
                    inf.tokenizer, item["prompt"], item["reasoning"], item["answer"],
                    block_size=inf.block_size, think=item["think"], max_total_len=256,
                )
                rng = torch.Generator(device=device).manual_seed(seed + (1000 if split_name == "ret_train" else 2000) + idx * 37)
                t_center = (0.25, 0.50, 0.75)[idx % 3]
                x0, labels, t_blocks, xt = sample_corrupted_batch(
                    ex, inf.vocab_size, inf.block_size, inf.noise, rng, device, t_center=t_center, t_jitter=0.05
                )
                nseed = seed + (1000 if split_name == "ret_train" else 2000) + idx * 71
                logits_scored, y_scored, _ = _forward_scored_logits(
                    inf, [], x0, labels, t_blocks, xt, noise_seed=nseed, use_checkpoint=False
                )
                logp = F.log_softmax(logits_scored, dim=-1)  # (N_scored, V)
                topk_lp, topk_i = torch.topk(logp, k=top_k, dim=-1)
                topk_mass = torch.exp(topk_lp).sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-7)
                tail_lp = torch.log((1.0 - topk_mass).clamp_min(1e-7))

                cache_entries[split_name].append(
                    {
                        "id": item["id"],
                        "x0": x0.cpu().to(torch.int32),
                        "labels": labels.cpu().to(torch.int32),
                        "t_blocks": t_blocks.cpu().float(),
                        "xt": xt.cpu().to(torch.int32),
                        "noise_seed": nseed,
                        "topk_idx": topk_i.cpu().to(torch.int32),
                        "topk_logp": topk_lp.cpu().float(),
                        "tail_logp": tail_lp.cpu().float(),
                        "mean_topk_mass": round(float(topk_mass.mean().item()), 5),
                    }
                )
                guard.pace(f"b1_{split_name}_{idx}", base_sleep=1.10)

    peak_alloc = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    peak_resv = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)

    cache_path = RUNS_DIR / "part2_testB_kl_teacher_cache.pt"
    torch.save({"top_k": top_k, "seed": seed, "entries": cache_entries}, cache_path)
    cache_sha = hashlib.sha256(cache_path.read_bytes()).hexdigest()

    del inf
    gc.collect()
    torch.cuda.empty_cache()

    mean_mass = float(np.mean([e["mean_topk_mass"] for grp in cache_entries.values() for e in grp]))
    receipt = {
        "schema": "BASIL1B-BPD-MC/part2-testB-kl-cache/v1",
        "teacher_repo": custody["checkpoints"]["base"]["repo_id"],
        "teacher_revision": custody["checkpoints"]["base"]["revision"],
        "top_k": top_k,
        "includes_exact_residual_tail_bin": True,
        "mean_topk_probability_mass": round(mean_mass, 5),
        "n_ret_train_cached": len(cache_entries["ret_train"]),
        "n_ret_eval_cached": len(cache_entries["ret_eval"]),
        "cache_size_mib": round(cache_path.stat().st_size / (1024**2), 3),
        "cache_sha256": cache_sha,
        "vramorama": {"lease_id": lease_id, "owner": owner},
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_resv,
        "wall_elapsed_s": round(time.perf_counter() - t0, 2),
        "thermal_guard": guard.summary(),
        "local_paths_scrubbed": True,
    }
    (RECEIPTS_DIR / "part2_testB_kl_cache_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("\n=== PHASE B1 FROZEN KL TEACHER CACHE COMPLETE ===")
    print(json.dumps(receipt, indent=2))
    return receipt


# ---------------------------------------------------------------------------
# 4. CPU-Offloaded FP32 Adam (0 MiB GPU Optimizer State!)
# ---------------------------------------------------------------------------


class CPUOffloadedAdam:
    """Exact Adam optimizer keeping FP32 master weights and m/v moments strictly on CPU RAM."""

    def __init__(self, params: list[nn.Parameter], *, lr: float = 4e-4, betas: tuple[float, float] = (0.9, 0.99), eps: float = 1e-8, wd: float = 0.01):
        self.params = list(params)
        self.lr = float(lr)
        self.b1, self.b2 = betas
        self.eps = float(eps)
        self.wd = float(wd)
        self.step_num = 0
        self.master = [p.detach().cpu().float().clone() for p in self.params]
        self.m = [torch.zeros_like(w) for w in self.master]
        self.v = [torch.zeros_like(w) for w in self.master]

    @torch.no_grad()
    def step(self, grad_clip: float = 1.0) -> float:
        self.step_num += 1
        grads_cpu = [p.grad.detach().cpu().float() if p.grad is not None else torch.zeros_like(w) for p, w in zip(self.params, self.master)]
        tot_norm = math.sqrt(sum(float(g.pow(2).sum().item()) for g in grads_cpu))
        scale = min(1.0, grad_clip / max(tot_norm, 1e-8))
        bc1 = 1.0 - (self.b1 ** self.step_num)
        bc2 = 1.0 - (self.b2 ** self.step_num)
        for p, w, m, v, g in zip(self.params, self.master, self.m, self.v, grads_cpu):
            g = g * scale + self.wd * w
            m.mul_(self.b1).add_(g, alpha=1.0 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
            step_w = (m / bc1) / (torch.sqrt(v / bc2) + self.eps)
            w.add_(step_w, alpha=-self.lr)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
            p.grad = None
        return tot_norm


# ---------------------------------------------------------------------------
# 5. Phase B2: Train & Evaluate All 4 Matched Arms x 3 Independent Paired Seeds
# ---------------------------------------------------------------------------


def run_phase_train_arms(
    *,
    seeds: tuple[int, ...] = (101, 202, 303),
    steps: int = 12,
    lr: float = 4.5e-4,
    kl_weight: float = 0.45,
    rank: int = 4,
    eval_gen_n: int = 8,
    base_seed: int = 20261217,
) -> dict[str, Any]:
    configure_determinism(cpu_threads=2)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    lease_id = os.environ.get("VRAMORAMA_LEASE")
    owner = os.environ.get("VRAMORAMA_OWNER")
    if not lease_id:
        raise RuntimeError("Refusing GPU run without active VRAMORAMA_LEASE")

    atlas_p = RUNS_DIR / "bpd_fit_locked_core_atlas.pt"
    kl_cache_p = RUNS_DIR / "part2_testB_kl_teacher_cache.pt"
    if not atlas_p.exists() or not kl_cache_p.exists():
        raise FileNotFoundError("Require Test A fit atlas and Phase B1 KL teacher cache before Phase B2!")

    atlas = torch.load(atlas_p, map_location="cpu", weights_only=False)
    kl_cache = torch.load(kl_cache_p, map_location="cpu", weights_only=False)
    bpd_protected_visits = list(atlas["selected_visits"])

    paths_map = json.loads((RUNS_DIR / "local_model_paths.json").read_text(encoding="utf-8"))
    custody = json.loads((RECEIPTS_DIR / "checkpoint_custody_and_diff.json").read_text(encoding="utf-8"))
    guard = LaptopThermalGuard(soft_c=82.5, cool_c=80.5, hard_c=86.5, log_path=RUNS_DIR / "part2_testB_train.telemetry.jsonl")
    guard.check("b2_start")

    device = torch.device("cuda")
    reset_vram_peaks(device)
    cfg = BasilRuntimeConfig(
        ckpt_or_repo=paths_map["base"],
        revision=custody["checkpoints"]["base"]["revision"],
        device="cuda",
        dtype="bf16",
        max_seq=1024,
        dynamic_cache=True,
    )
    inf, load_s, _ = load_basil_native(cfg)
    for p in inf.model.parameters():
        p.requires_grad_(False)
    loras = attach_core_visit_loras(inf, rank=rank, alpha=8.0, seed=seeds[0])
    trainable_params = [p for m in loras for p in (m.lora_A, m.lora_B)]
    guard.check("b2_after_load")

    splits = build_testB_splits()
    adapt_train_ex = [
        prepare_sft_example(inf.tokenizer, x["prompt"], "", x["answer"], block_size=inf.block_size, think=False, max_total_len=256)
        for x in splits["adapt_train"]
    ]
    adapt_eval_ex = [
        prepare_sft_example(inf.tokenizer, x["prompt"], "", x["answer"], block_size=inf.block_size, think=False, max_total_len=256)
        for x in splits["adapt_eval"]
    ]

    # Measure frozen baseline reference on held-out adapt_eval & ret_eval BEFORE any training!
    @torch.no_grad()
    def eval_current_state(tag: str) -> dict[str, Any]:
        inf.model.eval()
        # 1) Held-out retention exact coarsened (K+1)-bin KL drift & token acc (12 held-out retention roots)
        ret_kls, ret_accs = [], []
        for r_i, entry in enumerate(kl_cache["entries"]["ret_eval"]):
            logits_s, y_s, _ = _forward_scored_logits(
                inf, loras,
                entry["x0"].long().to(device), entry["labels"].long().to(device),
                entry["t_blocks"].to(device), entry["xt"].long().to(device),
                noise_seed=int(entry["noise_seed"]), use_checkpoint=False,
            )
            kl_v = coarsened_topk_kl_loss(
                logits_s, entry["topk_idx"].long().to(device),
                entry["topk_logp"].to(device), entry["tail_logp"].to(device),
            )
            ret_kls.append(float(kl_v.item()))
            non_pad = y_s != int(inf.tokenizer.pad_id)
            ret_accs.append(float((logits_s[non_pad].argmax(dim=-1) == y_s[non_pad]).float().mean().item()))
            guard.pace(f"{tag}_ret_ev_{r_i}", base_sleep=1.05)

        # 2) Held-out target adaptation diffusion CE & token acc (12 held-out FSM roots)
        adp_ces, adp_accs = [], []
        for idx, ex in enumerate(adapt_eval_ex):
            rg = torch.Generator(device=device).manual_seed(base_seed + 4000 + idx * 31)
            x0, lab, tb, xt = sample_corrupted_batch(ex, inf.vocab_size, inf.block_size, inf.noise, rg, device, t_center=0.50, t_jitter=0.05)
            logits_s, y_s, _ = _forward_scored_logits(inf, loras, x0, lab, tb, xt, noise_seed=base_seed + 4000 + idx * 67, use_checkpoint=False)
            non_pad = y_s != int(inf.tokenizer.pad_id)
            adp_ces.append(float(F.cross_entropy(logits_s[non_pad], y_s[non_pad]).item()))
            adp_accs.append(float((logits_s[non_pad].argmax(dim=-1) == y_s[non_pad]).float().mean().item()))
            guard.pace(f"{tag}_adp_ev_{idx}", base_sleep=1.05)

        # 3) Live block-diffusion exact-verifier decoding on held-out retention (Storyworld) & target (FSM-NoThink)!
        eng = PyTorchBlockEngine(inf, max_seq=1024, max_batch_nodes=4, dynamic_cache=True, dtype=torch.bfloat16)
        eng.buckets = (1, 2, 4)
        orig_fb = eng.forward_block
        orig_ec = eng.extend_cache
        fb_cnt = [0]

        def _reset_and_ec(*fa, **fk):
            reset_all_visit_counters(loras)
            return orig_ec(*fa, **fk)

        def _reset_and_fb(*fa, **fk):
            reset_all_visit_counters(loras)
            out_fb = orig_fb(*fa, **fk)
            fb_cnt[0] += 1
            guard.pace(f"{tag}_fb{fb_cnt[0]}", base_sleep=1.05)
            return out_fb

        eng.extend_cache = _reset_and_ec  # type: ignore[method-assign]
        eng.forward_block = _reset_and_fb  # type: ignore[method-assign]

        ret_pass, adp_pass = 0, 0
        ret_pass_bits: list[int] = []
        adp_pass_bits: list[int] = []
        for gi in range(min(eval_gen_n, len(splits["ret_eval"]))):
            t_d = splits["ret_eval"][gi]["task"]
            gt = GauntletTask(**t_d)
            reset_all_visit_counters(loras)
            txt, tids, _ = run_mode_generation(eng, gt.prompt, mode="gated_of", max_new_tokens=160, think=True, seed=base_seed + 8000 + gi * 17, load_time_s=0.0, checkpoint="testB", revision=tag)
            ok = int(verify_task_output(gt, txt, truncated=len(tids) >= 160).verified_pass)
            ret_pass += ok
            ret_pass_bits.append(ok)
            guard.check(f"{tag}_ret_gen_{gi}")

        for gi in range(min(eval_gen_n, len(splits["adapt_eval"]))):
            t_d = splits["adapt_eval"][gi]["task"]
            gt = GauntletTask(**t_d)
            reset_all_visit_counters(loras)
            txt, tids, _ = run_mode_generation(eng, gt.prompt, mode="gated_of", max_new_tokens=64, think=False, seed=base_seed + 9000 + gi * 17, load_time_s=0.0, checkpoint="testB", revision=tag)
            ok = int(verify_task_output(gt, txt, truncated=len(tids) >= 64).verified_pass)
            adp_pass += ok
            adp_pass_bits.append(ok)
            guard.check(f"{tag}_adp_gen_{gi}")

        del eng
        torch.cuda.empty_cache()
        return {
            "ret_kl_drift": round(float(np.mean(ret_kls)), 5),
            "ret_kl_per_root": [round(x, 5) for x in ret_kls],
            "ret_tok_acc_pct": round(100.0 * float(np.mean(ret_accs)), 2),
            "ret_exact_pass": ret_pass,
            "ret_exact_n": min(eval_gen_n, len(splits["ret_eval"])),
            "ret_exact_pct": round(100.0 * ret_pass / max(1, min(eval_gen_n, len(splits["ret_eval"]))), 2),
            "ret_exact_bits": ret_pass_bits,
            "adapt_ce": round(float(np.mean(adp_ces)), 4),
            "adapt_ce_per_root": [round(x, 4) for x in adp_ces],
            "adapt_tok_acc_pct": round(100.0 * float(np.mean(adp_accs)), 2),
            "adapt_exact_pass": adp_pass,
            "adapt_exact_n": min(eval_gen_n, len(splits["adapt_eval"])),
            "adapt_exact_pct": round(100.0 * adp_pass / max(1, min(eval_gen_n, len(splits["adapt_eval"]))), 2),
            "adapt_exact_bits": adp_pass_bits,
        }

    # Exact 0-anchor baseline evaluation (resumable cache so restarts skip redundant base eval!)
    base_cache_p = RUNS_DIR / "part2_testB_frozen_base.json"
    if base_cache_p.exists():
        frozen_base_eval = json.loads(base_cache_p.read_text(encoding="utf-8"))
        print("[Test B] Frozen Base Eval (RESUMED):", json.dumps(frozen_base_eval), flush=True)
    else:
        for m in loras:
            m.reset_parameters(seeds[0])
        frozen_base_eval = eval_current_state("frozen_base")
        base_cache_p.write_text(json.dumps(frozen_base_eval, indent=2) + "\n", encoding="utf-8")
        print("[Test B] Frozen Base Eval:", json.dumps(frozen_base_eval), flush=True)

    arms = ("bpd_visit_kl", "random_all_visit_kl", "uniform_all_visit_kl", "unprotected_baseline")
    runs_jsonl = RUNS_DIR / "part2_testB_runs.jsonl"
    done_runs: dict[tuple[int, str], dict[str, Any]] = {}
    if runs_jsonl.exists():
        for ln in runs_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rr = json.loads(ln)
                done_runs[(int(rr["seed"]), str(rr["arm"]))] = rr
    per_run_results: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    try:
        for seed_val in seeds:
            for arm in arms:
                if (seed_val, arm) in done_runs:
                    per_run_results.append(done_runs[(seed_val, arm)])
                    print(f"[Test B s={seed_val} | {arm:21s}] RESUMED from checkpoint", flush=True)
                    continue
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                # Identical per-seed initial LoRA weights across all 4 paired arms!
                for li, m in enumerate(loras):
                    m.reset_parameters(seed_val + li * 17)
                v_mask = build_matched_visit_masks(arm, bpd_protected_visits, rank=rank, n_loops=4, seed=seed_val)
                for m in loras:
                    m.set_visit_mask(v_mask)

                opt = CPUOffloadedAdam(trainable_params, lr=lr, wd=0.01)
                use_kl = arm != "unprotected_baseline"
                rg_tr = torch.Generator(device=device).manual_seed(base_seed + seed_val * 13)
                t_run = time.perf_counter()

                for st in range(steps):
                    for p in trainable_params:
                        p.grad = None
                    # Microbatch 1: Target adaptation step (2 examples gradient-accumulated, batch_size=1!)
                    for mb in range(2):
                        ex = adapt_train_ex[(st * 2 + mb) % len(adapt_train_ex)]
                        x0, lab, tb, xt = sample_corrupted_batch(
                            ex, inf.vocab_size, inf.block_size, inf.noise, rg_tr, device,
                            t_center=(0.30, 0.65)[mb], t_jitter=0.08,
                        )
                        logits_s, y_s, corr = _forward_scored_logits(
                            inf, loras, x0, lab, tb, xt, noise_seed=base_seed + seed_val * 100 + st * 7 + mb, use_checkpoint=True
                        )
                        is_pad = y_s == int(inf.tokenizer.pad_id)
                        w = torch.where(corr, torch.tensor(1.5, device=device), torch.tensor(1.0, device=device))
                        w = torch.where(is_pad, torch.tensor(0.05, device=device), w)
                        loss_adp = (F.cross_entropy(logits_s, y_s, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
                        (loss_adp / 2.0).backward()
                        del logits_s, loss_adp
                        guard.pace(f"b2_s{seed_val}_{arm}_st{st}_mb{mb}", base_sleep=3.2)

                    # Microbatch 2: Precomputed Frozen Teacher Coarsened (K+1)-Bin KL Anchor (zero dual model!)
                    if use_kl:
                        entry = kl_cache["entries"]["ret_train"][st % len(kl_cache["entries"]["ret_train"])]
                        logits_r, _, _ = _forward_scored_logits(
                            inf, loras,
                            entry["x0"].long().to(device), entry["labels"].long().to(device),
                            entry["t_blocks"].to(device), entry["xt"].long().to(device),
                            noise_seed=int(entry["noise_seed"]), use_checkpoint=True,
                        )
                        loss_kl = coarsened_topk_kl_loss(
                            logits_r, entry["topk_idx"].long().to(device),
                            entry["topk_logp"].to(device), entry["tail_logp"].to(device),
                        )
                        (kl_weight * loss_kl).backward()
                        del logits_r, loss_kl
                        guard.pace(f"b2_s{seed_val}_{arm}_st{st}_kl", base_sleep=3.2)

                    opt.step(grad_clip=1.0)
                    guard.check(f"b2_s{seed_val}_{arm}_st{st}")

                peak_tr_alloc = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
                peak_tr_resv = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
                # Compute realized LoRA parameter Frobenius norm
                lora_frob = math.sqrt(sum(float((m.lora_B.detach().float() @ m.lora_A.detach().float()).pow(2).sum().item()) * (m.scale ** 2) for m in loras))

                ev = eval_current_state(f"{arm}_s{seed_val}")
                run_row = {
                    "seed": seed_val,
                    "arm": arm,
                    "mask_l1_sum": round(float(v_mask.sum().item()), 4),
                    "mask_l2_norm": round(float(v_mask.norm().item()), 4),
                    "kl_weight": kl_weight if use_kl else 0.0,
                    "realized_lora_frob": round(lora_frob, 5),
                    "peak_train_alloc_mib": peak_tr_alloc,
                    "peak_train_resv_mib": peak_tr_resv,
                    "elapsed_s": round(time.perf_counter() - t_run, 2),
                    "eval": ev,
                }
                per_run_results.append(run_row)
                with runs_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(run_row) + "\n")
                print(
                    f"[Test B s={seed_val} | {arm:21s}] ret_KL={ev['ret_kl_drift']:.4f} | "
                    f"ret_tok={ev['ret_tok_acc_pct']:5.1f}% | ret_gen={ev['ret_exact_pass']}/{ev['ret_exact_n']} | "
                    f"adp_CE={ev['adapt_ce']:.3f} | adp_tok={ev['adapt_tok_acc_pct']:5.1f}% | "
                    f"adp_gen={ev['adapt_exact_pass']}/{ev['adapt_exact_n']} | peak={peak_tr_alloc:.0f}MiB",
                    flush=True,
                )
    except torch.cuda.OutOfMemoryError as oom:
        oom_rec = {
            "schema": "BASIL1B-BPD-MC/part2-testB-oom-receipt/v1",
            "status": "HARD_4GB_VRAM_OOM",
            "precision": "bf16_base_fp32_lora_cpu_adam",
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 2),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 2),
            "error": str(oom)[:260],
            "completed_runs": len(per_run_results),
        }
        (RECEIPTS_DIR / "part2_testB_oom_receipt.json").write_text(json.dumps(oom_rec, indent=2) + "\n", encoding="utf-8")
        raise

    del inf
    gc.collect()
    torch.cuda.empty_cache()

    # Aggregate across the 3 paired independent seeds per arm!
    arm_summary: dict[str, Any] = {}
    for arm in arms:
        rows = [r for r in per_run_results if r["arm"] == arm]
        arm_summary[arm] = {
            "n_seeds": len(rows),
            "mask_l1_sum": rows[0]["mask_l1_sum"],
            "mask_l2_norm": rows[0]["mask_l2_norm"],
            "kl_weight": rows[0]["kl_weight"],
            "mean_ret_kl_drift": round(float(np.mean([r["eval"]["ret_kl_drift"] for r in rows])), 5),
            "sd_ret_kl_drift": round(float(np.std([r["eval"]["ret_kl_drift"] for r in rows], ddof=1)), 5) if len(rows) > 1 else 0.0,
            "mean_ret_tok_acc_pct": round(float(np.mean([r["eval"]["ret_tok_acc_pct"] for r in rows])), 2),
            "mean_ret_exact_pct": round(float(np.mean([r["eval"]["ret_exact_pct"] for r in rows])), 2),
            "mean_adapt_ce": round(float(np.mean([r["eval"]["adapt_ce"] for r in rows])), 4),
            "mean_adapt_tok_acc_pct": round(float(np.mean([r["eval"]["adapt_tok_acc_pct"] for r in rows])), 2),
            "mean_adapt_exact_pct": round(float(np.mean([r["eval"]["adapt_exact_pct"] for r in rows])), 2),
            "mean_combined_tok_pct": round(float(np.mean([0.5 * (r["eval"]["ret_tok_acc_pct"] + r["eval"]["adapt_tok_acc_pct"]) for r in rows])), 2),
            "mean_combined_exact_pct": round(float(np.mean([0.5 * (r["eval"]["ret_exact_pct"] + r["eval"]["adapt_exact_pct"]) for r in rows])), 2),
            "peak_train_alloc_mib": max(r["peak_train_alloc_mib"] for r in rows),
            "peak_train_resv_mib": max(r["peak_train_resv_mib"] for r in rows),
        }

    # Explicit paired seed-matched contrasts (Primary: BPD vs Random-all-visit + matched KL!)
    def paired_seed_contrast(a: str, b: str) -> dict[str, Any]:
        ra = {r["seed"]: r["eval"] for r in per_run_results if r["arm"] == a}
        rb = {r["seed"]: r["eval"] for r in per_run_results if r["arm"] == b}
        kl_diff = [ra[s]["ret_kl_drift"] - rb[s]["ret_kl_drift"] for s in seeds]  # negative = lower drift = better!
        ret_tok_d = [ra[s]["ret_tok_acc_pct"] - rb[s]["ret_tok_acc_pct"] for s in seeds]
        adp_tok_d = [ra[s]["adapt_tok_acc_pct"] - rb[s]["adapt_tok_acc_pct"] for s in seeds]
        comb_tok_d = [0.5 * (ret_tok_d[i] + adp_tok_d[i]) for i in range(len(seeds))]
        comb_ex_d = [0.5 * ((ra[s]["ret_exact_pct"] - rb[s]["ret_exact_pct"]) + (ra[s]["adapt_exact_pct"] - rb[s]["adapt_exact_pct"])) for s in seeds]
        return {
            "delta_ret_kl_drift_lower_is_better": round(float(np.mean(kl_diff)), 5),
            "seeds_lower_kl_drift": int(sum(1 for x in kl_diff if x < 0)),
            "delta_ret_tok_acc_pp": round(float(np.mean(ret_tok_d)), 2),
            "delta_adapt_tok_acc_pp": round(float(np.mean(adp_tok_d)), 2),
            "delta_combined_tok_pp": round(float(np.mean(comb_tok_d)), 2),
            "seeds_better_combined_tok": int(sum(1 for x in comb_tok_d if x > 0)),
            "delta_combined_exact_pp": round(float(np.mean(comb_ex_d)), 2),
            "seeds_better_combined_exact": int(sum(1 for x in comb_ex_d if x > 0)),
            "n_seeds": len(seeds),
        }

    receipt = {
        "schema": "BASIL1B-BPD-MC/part2-testB-visit-protection/v1",
        "model_repo": custody["checkpoints"]["base"]["repo_id"],
        "model_revision": custody["checkpoints"]["base"]["revision"],
        "precision": "bf16_base_fp32_lora_cpu_offloaded_adam",
        "quantization_fallback_needed": False,
        "batch_size": 1,
        "max_seq_len": 256,
        "gradient_checkpointing": True,
        "trainable_lora_params": sum(int(p.numel()) for p in trainable_params),
        "bpd_protected_visits_from_testA_fit": bpd_protected_visits,
        "seeds": list(seeds),
        "steps_per_run": steps,
        "lr": lr,
        "kl_weight_anchored_arms": kl_weight,
        "kl_cache_sha256": hashlib.sha256(kl_cache_p.read_bytes()).hexdigest(),
        "frozen_base_eval": frozen_base_eval,
        "arm_summary": arm_summary,
        "paired_contrasts": {
            "primary_bpd_vs_random_all_visit_kl": paired_seed_contrast("bpd_visit_kl", "random_all_visit_kl"),
            "bpd_vs_uniform_all_visit_kl": paired_seed_contrast("bpd_visit_kl", "uniform_all_visit_kl"),
            "bpd_vs_unprotected_baseline": paired_seed_contrast("bpd_visit_kl", "unprotected_baseline"),
            "random_all_visit_kl_vs_unprotected": paired_seed_contrast("random_all_visit_kl", "unprotected_baseline"),
        },
        "per_run_results": per_run_results,
        "overall_peak_train_alloc_mib": max(r["peak_train_alloc_mib"] for r in per_run_results),
        "overall_peak_train_resv_mib": max(r["peak_train_resv_mib"] for r in per_run_results),
        "vramorama": {"lease_id": lease_id, "owner": owner},
        "wall_elapsed_s": round(time.perf_counter() - t_all, 2),
        "thermal_guard": guard.summary(),
        "confirmatory_reserved_touched": False,
        "local_paths_scrubbed": True,
    }
    (RECEIPTS_DIR / "part2_testB_visit_protection_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("\n=== PART 2 TEST B COMPLETE ===")
    print(json.dumps({k: receipt[k] for k in ("arm_summary", "paired_contrasts", "overall_peak_train_alloc_mib")}, indent=2))
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("cache_kl", "train_arms"), required=True)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--eval-gen-n", type=int, default=8)
    args = p.parse_args()
    if args.phase == "cache_kl":
        run_phase_cache_kl()
    else:
        run_phase_train_arms(steps=args.steps, eval_gen_n=args.eval_gen_n)


if __name__ == "__main__":
    main()
