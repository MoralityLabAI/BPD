"""Differentiable Basil-1B + Theta-200M bridge with exact two-stage chain-rule VJP and thermal safety.

Key capabilities:
  1. Exact packed `[x0; xt]` block-diffusion forward pass matching Basil-1B's `extend_x0_cache` +
     `block_hidden` inference semantics (with optional activation checkpointing and loophole
     self-conditioning).
  2. Exact two-stage chain-rule VJP through frozen pretrained `weightspacelabs/theta-200M`:
       - Stage 1: Decode anchored weights `W(z) = W0 + (G_Theta(z) - G_Theta(z0))` window-by-window
         and apply them to Basil-1B's selected native weight matrices (BF16 on CUDA).
       - Stage 2: Accumulate exact weight gradients `g_W = dL/dW` over a full macro-batch through
         Basil-1B (with all non-target 990M+ params frozen and activation checkpointing enabled).
       - Stage 3: Backpropagate `g_W` through frozen Theta-200M's decoder window-by-window via the
         exact linear surrogate `<G_Theta(z_w), g_{W, w}>`, yielding exact `dL/dz` without ever
         holding Basil's and Theta's activation graphs in 4 GiB VRAM simultaneously.
  3. Strict VRAMorama admission, thermal pacing (soft pause at 75C -> cool to 69C, hard stop 82C),
     and continuous hardware telemetry logging.
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

SCRATCH = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
BASIL_1B_LOCAL = Path(
    r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
)
BASIL_1B_REV = "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
BASIL_RUNS_DIR = SCRATCH / "basil-theta01-runs"

DEFAULT_RUNTIME_OVERLAY = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\g\work\provisioning-20261209\runtime"
)
DEFAULT_THETA_UPSTREAM = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\g\work\theta-upstream"
)
DEFAULT_THETA_CHECKPOINT = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\g\work\provisioning-20261209\inputs\theta"
)
DEFAULT_THETA_MANIFEST = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\g\work\provisioning-20261209\receipts\theta\checkpoint-manifest.json"
)
DEFAULT_QWEN_CHECKPOINT = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\g\work\provisioning-20261209\inputs\qwen"
)
DEFAULT_LAPE_BRIDGE = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\g\work\provisioning-20261209\family-bridge\bridge.npz"
)
DEFAULT_VRAMORAMA = Path(
    r"C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\vramorama\target\release\vramorama.exe"
)


def ensure_unified_paths() -> None:
    """Ensure LoopedTransformers, DataGoblin, BPD-theta02, theta-upstream, and runtime overlay are importable."""
    # Keep LoopedTransformers at sys.path[0] so `mechinterp.basil_loopscope` is never shadowed by BPD's `mechinterp`!
    lt = str(SCRATCH / "LoopedTransformers")
    ordered = [
        lt,
        str(SCRATCH / "DataGoblin" / "src"),
        str(SCRATCH / "BPD-theta02"),
        str(DEFAULT_THETA_UPSTREAM / "src"),
        str(DEFAULT_RUNTIME_OVERLAY),
    ]
    for p in reversed(ordered):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    # Also extend `mechinterp.__path__` if `mechinterp` was already imported from BPD
    if "mechinterp" in sys.modules:
        lt_mi = str(SCRATCH / "LoopedTransformers" / "mechinterp")
        mi = sys.modules["mechinterp"]
        if hasattr(mi, "__path__") and lt_mi not in mi.__path__:
            mi.__path__.append(lt_mi)


ensure_unified_paths()

from research.bpd_foundations.theta02_functional.hardware import (  # noqa: E402
    ThermalGuard,
    configure_determinism,
    enforce_vram_budget,
    query_gpu_telemetry,
    sha256_file,
    verify_vramorama_lease,
)
from research.bpd_foundations.theta02_functional.lape_provider import OfflineLAPEProvider  # noqa: E402
from research.bpd_foundations.theta02_functional.theta_adapter import (  # noqa: E402
    DifferentiableThetaAdapter,
    EncodedBundle,
)
from mechinterp.basil_loopscope.runtime import (  # noqa: E402
    BasilRuntimeConfig,
    PyTorchBlockEngine,
    import_basil_core,
    load_basil_native,
    reset_vram_peaks,
    run_mode_generation,
    snapshot_memory,
)


class SafeThermalGuard:
    """Proactive thermal + VRAM + free-RAM guard protecting Neon's RTX 3050 laptop chassis."""

    def __init__(
        self,
        *,
        soft_temp_c: float = 77.0,
        cool_target_c: float = 73.0,
        hard_temp_c: float = 82.0,
        max_vram_mib: float = 3450.0,
        min_free_ram_gib: float = 2.0,
        log_path: Path | None = None,
    ) -> None:
        self.soft_temp_c = soft_temp_c
        self.cool_target_c = cool_target_c
        self.hard_temp_c = hard_temp_c
        self.max_vram_mib = max_vram_mib
        self.min_free_ram_gib = min_free_ram_gib
        self.log_path = log_path
        self.n_samples = 0
        self.max_temp_c = 0.0
        self.max_vram_mib_seen = 0.0
        self.peak_rss_gb = 0.0
        self.min_avail_ram_gib = 999.0
        self.cooldown_events = 0
        self.total_cooldown_s = 0.0
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def sample(self, tag: str) -> dict[str, Any]:
        tel = query_gpu_telemetry()
        vm = psutil.virtual_memory()
        proc_rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
        avail_ram_gib = vm.available / (1024**3)
        temp_c = float(tel.get("temp_c") or 0.0)
        vram_mib = float(tel.get("gpu_used_mib") or 0.0)
        torch_alloc_mib = float(tel.get("torch_allocated_bytes", 0)) / (1024**2)

        self.n_samples += 1
        self.max_temp_c = max(self.max_temp_c, temp_c)
        self.max_vram_mib_seen = max(self.max_vram_mib_seen, vram_mib)
        self.peak_rss_gb = max(self.peak_rss_gb, proc_rss_gb)
        self.min_avail_ram_gib = min(self.min_avail_ram_gib, avail_ram_gib)

        row = {
            "timestamp": time.time(),
            "tag": tag,
            "temp_c": temp_c,
            "gpu_used_mib": vram_mib,
            "torch_alloc_mib": round(torch_alloc_mib, 2),
            "power_draw_w": tel.get("power_draw_w"),
            "rss_gb": round(proc_rss_gb, 3),
            "host_avail_ram_gib": round(avail_ram_gib, 3),
        }
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        return row

    def check(self, tag: str) -> dict[str, Any]:
        row = self.sample(tag)
        if row["host_avail_ram_gib"] < self.min_free_ram_gib:
            raise RuntimeError(
                f"Host RAM floor violated at {tag}: {row['host_avail_ram_gib']:.2f} GiB < {self.min_free_ram_gib} GiB"
            )
        if row["gpu_used_mib"] > self.max_vram_mib:
            raise RuntimeError(
                f"VRAM cap violated at {tag}: {row['gpu_used_mib']:.1f} MiB > {self.max_vram_mib} MiB"
            )
        if row["temp_c"] >= self.hard_temp_c:
            raise RuntimeError(
                f"HARD THERMAL STOP at {tag}: {row['temp_c']:.1f}C >= {self.hard_temp_c:.1f}C"
            )
        if row["temp_c"] >= self.soft_temp_c:
            self.cooldown_events += 1
            t0 = time.monotonic()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            while True:
                time.sleep(3.0)
                r2 = self.sample(f"{tag}_cooldown")
                if r2["temp_c"] >= self.hard_temp_c:
                    raise RuntimeError(
                        f"HARD THERMAL STOP during cooldown at {tag}: {r2['temp_c']:.1f}C"
                    )
                if r2["temp_c"] <= self.cool_target_c or (time.monotonic() - t0) >= 120.0:
                    break
            self.total_cooldown_s += time.monotonic() - t0
            row = self.sample(f"{tag}_resumed")
        return row

    def summary(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "max_temp_c": round(self.max_temp_c, 2),
            "max_vram_mib": round(self.max_vram_mib_seen, 2),
            "peak_rss_gb": round(self.peak_rss_gb, 3),
            "min_host_avail_ram_gib": round(self.min_avail_ram_gib, 3),
            "cooldown_events": self.cooldown_events,
            "total_cooldown_s": round(self.total_cooldown_s, 2),
            "policy": {
                "soft_temp_c": self.soft_temp_c,
                "cool_target_c": self.cool_target_c,
                "hard_temp_c": self.hard_temp_c,
                "max_vram_mib": self.max_vram_mib,
                "min_free_ram_gib": self.min_free_ram_gib,
            },
        }


# ---------------------------------------------------------------------------
# Exact Basil-1B Packed `[x0; xt]` Block-Diffusion Forward with Checkpointing
# ---------------------------------------------------------------------------


def build_block_diffusion_mask(seq_len: int, block_size: int, device: torch.device) -> torch.Tensor:
    """Exact `(1, 1, 2*S, 2*S)` boolean mask matching Basil-1B's native block diffusion.

    - Clean half `0..S-1`: clean block `b_q` attends to clean blocks `b_k <= b_q` (never to `xt`).
    - Noisy half `S..2S-1`: noisy block `b_q` attends to clean prefix blocks `b_k < b_q` AND
      bidirectionally to its own noisy block `b_k == b_q`.
    """
    assert seq_len % block_size == 0, f"seq_len {seq_len} not multiple of block_size {block_size}"
    b = torch.arange(seq_len, device=device) // block_size
    m_x0_x0 = b[:, None] >= b[None, :]
    m_x0_xt = torch.zeros((seq_len, seq_len), dtype=torch.bool, device=device)
    m_xt_x0 = b[:, None] > b[None, :]
    m_xt_xt = b[:, None] == b[None, :]
    top = torch.cat([m_x0_x0, m_x0_xt], dim=1)
    bot = torch.cat([m_xt_x0, m_xt_xt], dim=1)
    return torch.cat([top, bot], dim=0)[None, None]


def prepare_sft_example(
    tok,
    prompt: str,
    reasoning: str,
    answer: str,
    *,
    block_size: int = 32,
    think: bool = True,
    max_total_len: int = 256,
) -> dict[str, Any]:
    """Format one SFT example using Basil's exact `format_sft`, right-padded to a block boundary."""
    _, _, formatting = import_basil_core()
    doc = formatting.format_sft(
        tok,
        prompt,
        reasoning if think else "",
        answer,
        align_block=block_size,
        drop=not think,
    )
    tokens = list(doc.tokens)
    labels = list(doc.labels)
    if len(tokens) > max_total_len:
        # Keep full prompt context; truncate target tail cleanly if ever exceeded
        tokens = tokens[:max_total_len]
        labels = labels[:max_total_len]
        tokens[-1] = tok.ids["im_end"]
        labels[-1] = tok.ids["im_end"]
    rem = (-len(tokens)) % block_size
    if rem > 0:
        # Per Basil formatting.py: trailing block alignment pad after <|im_end|> IS scored so
        # the block diffusion model learns to emit pad tokens after <|im_end|>!
        tokens.extend([tok.pad_id] * rem)
        labels.extend([tok.pad_id] * rem)
    assert len(tokens) % block_size == 0
    return {
        "tokens": tokens,
        "labels": labels,
        "seq_len": len(tokens),
        "n_blocks": len(tokens) // block_size,
        "n_scored": sum(1 for x in labels if x != formatting.IGNORE_INDEX),
    }


def backbone_forward_checkpointed(
    backbone: nn.Module,
    hidden: torch.Tensor,
    positions: torch.Tensor,
    cond: torch.Tensor,
    attn_mask: torch.Tensor,
    cond_index: torch.Tensor,
    *,
    n_loops: int = 4,
    use_checkpoint: bool = True,
    noise_seed: int | None = None,
    return_latent: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of `DiTBackbone.forward` (uncached packed path) with activation checkpointing."""
    rotary_cos_sin = backbone.rotary_emb(positions, dtype=hidden.dtype)
    schedule, n_loops_eff = backbone._schedule(n_loops)
    base_cond = None if cond is None else F.silu(cond)
    loop_conds = backbone._loop_conditioning(cond, n_loops_eff)

    write_src = hidden if backbone.loop_injection == "embed" else None

    # Deterministic per-forward initial scratchpad noise s_0 ~ N(0, I/d)
    gen = None
    if noise_seed is not None:
        gen = torch.Generator(device=hidden.device).manual_seed(int(noise_seed))

    for index, iteration in schedule:
        if iteration is None:
            c = base_cond
        else:
            if backbone.loop_write is not None and index == backbone.loop_layers[0]:
                if write_src is None:
                    write_src = hidden
                if iteration == 0 and backbone.loop_state_init == "noise":
                    if gen is not None:
                        s0 = torch.randn(
                            hidden.shape, dtype=hidden.dtype, device=hidden.device, generator=gen
                        )
                    else:
                        s0 = torch.randn_like(hidden)
                    hidden = s0 * (backbone.hidden_size ** -0.5)
                hidden = backbone.loop_write(hidden, write_src)
            c = base_cond if loop_conds is None else loop_conds[iteration]

        blk = backbone.layers[str(index)]
        if use_checkpoint and (hidden.requires_grad or any(p.requires_grad for p in blk.parameters())):
            def _run_blk(h_in, c_in, blk_ref=blk):
                return blk_ref(
                    h_in,
                    rotary_cos_sin,
                    c=c_in,
                    attn_mask=attn_mask,
                    cond_index=cond_index,
                )

            hidden = grad_checkpoint(_run_blk, hidden, c, use_reentrant=False)
        else:
            hidden = blk(
                hidden,
                rotary_cos_sin,
                c=c,
                attn_mask=attn_mask,
                cond_index=cond_index,
            )

    out = backbone.norm(hidden, base_cond, cond_index)
    return (out, hidden) if return_latent else out


def compute_basil_diffusion_loss(
    inf,
    x0_ids: torch.Tensor,  # (B, S) long on device
    labels: torch.Tensor,  # (B, S) long on device (-100 for clean context)
    *,
    t_blocks: torch.Tensor,  # (B, n_blocks) float32 in (0, 1)
    xt_ids: torch.Tensor,  # (B, S) long on device (clean context + uniformly corrupted target blocks)
    n_loops: int = 4,
    use_checkpoint: bool = True,
    use_loophole: bool = False,
    noise_seed: int = 42,
    corrupted_weight: float = 1.5,
    pad_weight: float = 0.05,
    answer_weight: float = 2.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact uniform block-diffusion clean-x0 cross-entropy loss on Basil-1B.

    Matches `BasilInference` exactly:
      - `sigma` stays float32 into `backbone.conditioning(sigma)`.
      - Clean stream `x0` has `sigma = 0.0` and NO loophole latent.
      - Noisy stream `xt` has per-block `sigma_b = -log(alpha_b)` and optional detached loophole
        `L_{t-1}` from pass 1.
      - Loss is weighted CE over scored positions (`labels != -100`), emphasizing corrupted positions
        while still protecting already-clean positions.
    """
    backbone = inf.model.backbone
    B, S = x0_ids.shape
    B_sz = inf.block_size
    n_blocks = S // B_sz
    device = x0_ids.device

    attn_mask = build_block_diffusion_mask(S, B_sz, device)
    pos_half = torch.arange(S, device=device, dtype=torch.long)
    positions = torch.cat([pos_half, pos_half], dim=0).unsqueeze(0).expand(B, -1)

    alpha_b = inf.noise.alpha_t(t_blocks.float())  # (B, n_blocks)
    sigma_b = -torch.log(alpha_b.clamp(min=1e-12))
    sigma_clean = torch.zeros((B, 1), device=device, dtype=torch.float32)
    sigma_compact = torch.cat([sigma_clean, sigma_b], dim=1)  # (B, 1 + n_blocks)

    # Dummy cond_index with shape (B, 2*S) signals _expand_compact_modulation to unpack clean+blocks
    cond_index = torch.empty((B, 2 * S), dtype=torch.long, device=device)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        cond = backbone.conditioning(sigma_compact)
        h_x0 = backbone.tok_embeddings(x0_ids)
        h_xt = backbone.tok_embeddings(xt_ids)

        if use_loophole and inf.loophole:
            with torch.no_grad():
                h_pass1 = torch.cat([h_x0, h_xt], dim=1)
                _, lat1 = backbone_forward_checkpointed(
                    backbone,
                    h_pass1,
                    positions,
                    cond,
                    attn_mask,
                    cond_index,
                    n_loops=n_loops,
                    use_checkpoint=False,
                    noise_seed=noise_seed + 10007,
                    return_latent=True,
                )
                lat_xt = lat1[:, S:, :].detach()
            h_xt = backbone.add_latent(h_xt, lat_xt)

        h_in = torch.cat([h_x0, h_xt], dim=1)
        out = backbone_forward_checkpointed(
            backbone,
            h_in,
            positions,
            cond,
            attn_mask,
            cond_index,
            n_loops=n_loops,
            use_checkpoint=use_checkpoint,
            noise_seed=noise_seed,
            return_latent=False,
        )
        out_xt = out[:, S:, :]  # (B, S, D)

        # Memory-efficient chunked LM-head CE over ONLY scored positions (avoids 2*S*65536 FP32 tensor!)
        scored_mask = labels != -100
        h_scored = out_xt[scored_mask]  # (N_scored, D)
        y_scored = labels[scored_mask]  # (N_scored,)
        corrupted = (xt_ids != x0_ids)[scored_mask]
        weights = torch.where(
            corrupted,
            torch.tensor(corrupted_weight, device=device, dtype=torch.float32),
            torch.tensor(1.0, device=device, dtype=torch.float32),
        )
        # Emphasize final verified answer tokens after </think> on think-mode SFT examples
        if answer_weight != 1.0:
            think_end_id = int(inf.tokenizer.ids["think_end"])
            # For each row in B, mark positions strictly after the LAST </think> that is inside scored region
            # (on no-think rows, </think> is in context with labels == -100, so scored tokens stay uniform 1.0!)
            scored_te = (x0_ids == think_end_id) & scored_mask
            post_think = torch.zeros_like(scored_mask)
            for bi in range(B):
                pos_te = torch.nonzero(scored_te[bi], as_tuple=False)
                if pos_te.numel() > 0:
                    te_idx = int(pos_te[-1].item())
                    post_think[bi, te_idx:] = True
            ans_mask = post_think[scored_mask]
            weights = torch.where(ans_mask, weights * float(answer_weight), weights)
        # Downweight trailing block-alignment <|pad|> tokens so they never dominate short SFT targets
        # (prevents <|pad|>-collapse on block 0 while still teaching pad emission after <|im_end|>)
        is_pad = y_scored == int(inf.tokenizer.pad_id)
        weights = torch.where(
            is_pad,
            torch.tensor(pad_weight, device=device, dtype=torch.float32),
            weights,
        )
        logits_scored = inf.model.output(h_scored).float()  # (N_scored, 65536) FP32
        per_tok_loss = F.cross_entropy(logits_scored, y_scored, reduction="none")
        loss = (per_tok_loss * weights).sum() / weights.sum().clamp_min(1.0)

        with torch.no_grad():
            non_pad = ~is_pad
            eval_mask = non_pad if non_pad.any() else torch.ones_like(non_pad)
            acc_all = float((logits_scored[eval_mask].argmax(dim=-1) == y_scored[eval_mask]).float().mean().item())
            corr_non_pad = corrupted & non_pad
            acc_corr = (
                float((logits_scored[corr_non_pad].argmax(dim=-1) == y_scored[corr_non_pad]).float().mean().item())
                if corr_non_pad.any()
                else acc_all
            )
            mean_ce = float(per_tok_loss[eval_mask].mean().item())

    return loss, {
        "loss": float(loss.detach().item()),
        "mean_ce": mean_ce,
        "tok_acc_all": acc_all,
        "tok_acc_corrupted": acc_corr,
        "n_scored": int(y_scored.numel()),
        "n_corrupted": int(corrupted.sum().item()),
    }


def sample_corrupted_batch(
    example: dict[str, Any],
    vocab_size: int,
    block_size: int,
    noise_module,
    rng_gen: torch.Generator,
    device: torch.device,
    *,
    t_min: float = 0.05,
    t_max: float = 0.99,
    t_center: float | None = None,
    t_jitter: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create one (x0, labels, t_blocks, xt) uniform-diffusion sample on `device`."""
    x0 = torch.tensor([example["tokens"]], dtype=torch.long, device=device)
    labels = torch.tensor([example["labels"]], dtype=torch.long, device=device)
    n_blocks = example["n_blocks"]
    if t_center is not None:
        lo = max(t_min, float(t_center) - float(t_jitter))
        hi = min(t_max, float(t_center) + float(t_jitter))
        t_blocks = torch.empty((1, n_blocks), dtype=torch.float32, device=device).uniform_(
            lo, hi, generator=rng_gen
        )
    else:
        t_blocks = torch.empty((1, n_blocks), dtype=torch.float32, device=device).uniform_(
            t_min, t_max, generator=rng_gen
        )
    # Prompt blocks (all labels == -100) stay clean (t = 0)
    lbl_blocks = labels.view(1, n_blocks, block_size)
    is_target_block = (lbl_blocks != -100).any(dim=-1)
    t_blocks = torch.where(is_target_block, t_blocks, torch.zeros_like(t_blocks))

    alpha_b = noise_module.alpha_t(t_blocks)  # (1, n_blocks)
    alpha_tok = alpha_b.repeat_interleave(block_size, dim=1)  # (1, S)
    u = torch.rand(x0.shape, dtype=torch.float32, device=device, generator=rng_gen)
    corrupt = (u > alpha_tok) & (labels != -100)
    rand_toks = torch.randint(0, vocab_size, x0.shape, dtype=torch.long, device=device, generator=rng_gen)
    xt = torch.where(corrupt, rand_toks, x0)
    return x0, labels, t_blocks, xt


# ---------------------------------------------------------------------------
# Exact Two-Stage Chain-Rule Theta-200M Bridge for Basil-1B
# ---------------------------------------------------------------------------


def _theta_shell(z: torch.Tensor) -> torch.Tensor:
    """Theta prior shell projection `sqrt(D_z) * normalize(z, dim=-1)` from upstream `train.ipynb`."""
    radius = math.sqrt(z.shape[-1])
    return radius * F.normalize(z, dim=-1)


class BasilThetaBridge:
    """Connects frozen pretrained Theta-200M to selected native Basil-1B weight tensors.

    Implements exact two-stage chain-rule backpropagation:
      1. `apply_decoded_weights(z_windows)` decodes `W(z) = W0 + (G_Theta(z) - G_Theta(z0))`
         window-by-window (`no_grad`) and writes BF16 values into Basil-1B's target parameters.
      2. Basil-1B runs forward+backward with ONLY the target parameters requiring grad,
         accumulating exact weight gradient `g_W` in FP32 CPU buffers.
      3. `theta_vjp_from_weight_grads(z_windows, g_w_dict)` computes exact `dL/dz` by running
         each Theta window independently with `grad_checkpoint=True` on `<G_Theta(z_w), g_{W,w}>`,
         keeping peak VRAM well under 3.0 GiB on a 4 GiB RTX 3050!
    """

    def __init__(
        self,
        inf,
        target_keys: list[str],
        *,
        lape_mode: str = "auto",
        lape_seed: int = 0,
        use_shell: bool = False,
        lape_cache_dir: Path | None = None,
        theta_device: str = "cuda",
        verify_theta_hashes: bool = True,
        guard: SafeThermalGuard | None = None,
        window_pace_s: float = 0.8,
    ) -> None:
        self.inf = inf
        self.model = inf.model
        self.target_keys = list(target_keys)
        self.lape_mode = lape_mode
        self.use_shell = use_shell
        self.theta_device = theta_device
        self.guard = guard
        self.window_pace_s = float(window_pace_s)

        # Freeze ALL Basil-1B parameters; collect exact FP32 base copies W0 of target keys
        self.named_params = dict(self.model.named_parameters())
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.w0_cpu: dict[str, torch.Tensor] = {}
        for k in self.target_keys:
            if k not in self.named_params:
                raise KeyError(f"Target key not found in BasilModel: {k}")
            self.w0_cpu[k] = self.named_params[k].detach().cpu().float().clone()

        # Resolve LAPE embeddings offline (cached on disk!)
        cache_dir = lape_cache_dir or (BASIL_RUNS_DIR / "lape_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        lape_prov = OfflineLAPEProvider(
            theta_dir=DEFAULT_THETA_CHECKPOINT,
            qwen_dir=DEFAULT_QWEN_CHECKPOINT,
            bridge_path=DEFAULT_LAPE_BRIDGE,
            cache_dir=cache_dir,
        )
        self.lape_dict, self.lape_audit = lape_prov.resolve_state_dict(
            self.w0_cpu, mode=lape_mode, seed=lape_seed
        )
        lape_prov.unload_qwen()
        gc.collect()

        # Load frozen Theta-200M (encoder strictly on CPU; decoder moved to GPU only during decode/VJP!)
        self.adapter = DifferentiableThetaAdapter(
            checkpoint_dir=DEFAULT_THETA_CHECKPOINT,
            manifest_path=DEFAULT_THETA_MANIFEST,
            runtime_overlay=DEFAULT_RUNTIME_OVERLAY,
            theta_upstream=DEFAULT_THETA_UPSTREAM,
            device="cpu",
            offload_encoder_to_cpu=True,
            verify_hashes=verify_theta_hashes,
        )

        # Deterministic encoding of Basil-1B target tensors W0 -> z0 (use GPU briefly while Basil is off GPU!)
        t0 = time.monotonic()
        with self._theta_gpu_phase() as dev:
            self.bundle: EncodedBundle = self.adapter.encode_state_dict(
                self.w0_cpu,
                self.lape_dict,
                lape_audit=self.lape_audit,
                pad_windows=False,
                encode_on_gpu=(dev.type == "cuda"),
            )
        self.encode_cpu_s = time.monotonic() - t0

        # Precompute exact per-window token slicing map for fast independent window detokenization!
        self._window_param_slices: list[list[tuple[str, int, int, torch.Tensor]]] = []
        self._build_window_slices()

        # Initialize z0 (with optional shell projection) and cache exact G_Theta(z0) per window!
        self.z0_windows: list[torch.Tensor] = [
            (_theta_shell(z) if self.use_shell else z).detach().cpu().float().clone()
            for z in self.bundle.z0_windows
        ]
        self.g0_windows: list[torch.Tensor] = []  # decoded raw tokens (n_i, 256) CPU FP32
        self._cache_g0_windows()

    def _build_window_slices(self) -> None:
        """Map each window's valid token entries to exact flat slices of target parameter tensors."""
        offsets = {k: 0 for k in self.bundle.keys}
        self._window_param_slices = []
        for mask_w, pos_w in zip(self.bundle.window_masks, self.bundle.window_pos):
            layer_col = pos_w[:, 0]
            slices_w: list[tuple[str, int, int, torch.Tensor]] = []
            # Each window spans contiguous slices of one or more tensors in layer_idx order
            for layer_idx, key in enumerate(self.bundle.keys):
                sel = layer_col == layer_idx
                if not sel.any():
                    continue
                idx_toks = torch.nonzero(sel, as_tuple=False).squeeze(-1)
                lm = mask_w[idx_toks]  # (n_sel, 256) bool
                count = int(lm.sum().item())
                start = offsets[key]
                end = start + count
                offsets[key] = end
                slices_w.append((key, start, end, idx_toks, lm))
            self._window_param_slices.append(slices_w)
        for k in self.bundle.keys:
            assert offsets[k] == self.w0_cpu[k].numel(), (
                f"Window slice coverage mismatch for {k}: {offsets[k]} != {self.w0_cpu[k].numel()}"
            )

    def _decoder_to(self, dev: str) -> None:
        self.adapter.set_device(dev, offload_encoder_to_cpu=True)

    @contextmanager
    def _theta_gpu_phase(self):
        """Temporarily offload Basil-1B to CPU so Theta-200M decoder has full RTX 3050 VRAM headroom."""
        basil_dev = self.inf.device
        use_swap = (self.theta_device == "cuda") and torch.cuda.is_available() and (basil_dev.type == "cuda")
        if use_swap:
            self.model.to("cpu")
            torch.cuda.empty_cache()
        dev = torch.device(self.theta_device if torch.cuda.is_available() else "cpu")
        self._decoder_to(str(dev))
        try:
            yield dev
        finally:
            self._decoder_to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if use_swap:
                self.model.to(basil_dev)
                if hasattr(self.model.backbone, "rotary_emb") and hasattr(
                    self.model.backbone.rotary_emb, "inv_freq"
                ):
                    self.model.backbone.rotary_emb.inv_freq.data = (
                        self.model.backbone.rotary_emb.inv_freq.data.float()
                    )

    def _decode_window_checkpointed(
        self,
        z_in: torch.Tensor,
        pos_in: torch.Tensor,
        cond: dict[str, list[torch.Tensor]],
        *,
        use_checkpoint: bool = True,
    ) -> torch.Tensor:
        """Exact replica of `ThetaTransformer.forward` with per-block activation checkpointing."""
        from theta.model.conditioning import POSITION_ENCODING_CONCAT

        dec = self.adapter.ae.decoder
        x = dec.input_layer(z_in)
        x = dec.position_embedding(x, pos_in, extra=tuple(cond[POSITION_ENCODING_CONCAT]))
        adaln = cond.get("adaln")
        c = None if adaln is None else sum(adaln)
        gpt = dec.transformer
        for block in gpt.transformer:
            if use_checkpoint and x.requires_grad:
                x = grad_checkpoint(block, x, c, use_reentrant=False)
            else:
                x = block(x, c)
        if c is None:
            x = gpt.ln_f(x)
        else:
            shift, scale = gpt.final_adaln(c)
            x = gpt.ln_f(x) * (1 + scale) + shift
        return dec.output_layer(x)[0]

    def _get_window_conditions(self, w_idx: int, dev: torch.device) -> dict[str, list[torch.Tensor]]:
        """Compute immutable decoder conditioning for window `w_idx` on `dev` without caching all on GPU."""
        ae = self.adapter.ae
        sig_dict = self.bundle.window_signals[w_idx]
        dec_sig_names = ae._signal_names("decoder")
        with torch.no_grad():
            selected = {
                name: sig_dict[name][None].to(device=dev, dtype=torch.float32)
                for name in dec_sig_names
            }
            prepared = ae._prepare_signals(selected, "decoder", 1)
            conditions: dict[str, list[torch.Tensor]] = {}
            for target, modules in ae.signal_modules["decoder"].items():
                conditions[target] = []
                for name, module in modules.items():
                    s = prepared[name]
                    if s.ndim == 2:
                        s = s.unsqueeze(1)
                    c = module(s.to(next(module.parameters()).dtype))
                    conditions[target].append(c.float().detach())
        return conditions

    def _pace_gpu(self, tag: str) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if self.window_pace_s > 0:
            time.sleep(self.window_pace_s)
        if self.guard is not None:
            self.guard.check(tag)

    @torch.no_grad()
    def _cache_g0_windows(self) -> None:
        """Decode G_Theta(z0) window-by-window so anchored `G(z) - G(z0)` is bit-exact at z=z0."""
        self.g0_windows = []
        raw_recon = {k: torch.empty(self.w0_cpu[k].numel(), dtype=torch.float32) for k in self.bundle.keys}
        with self._theta_gpu_phase() as dev:
            for w_idx, (z0_w, pos_cpu) in enumerate(zip(self.z0_windows, self.bundle.window_pos)):
                cond = self._get_window_conditions(w_idx, dev)
                z_in = z0_w[None].to(device=dev, dtype=torch.float32)
                pos_in = pos_cpu[None].to(device=dev)
                tok_out = self.adapter.ae.decoder(z_in, pos_in, cond)[0].detach().cpu().float()
                self.g0_windows.append(tok_out)
                for key, start, end, idx_toks, lm in self._window_param_slices[w_idx]:
                    raw_recon[key][start:end] = tok_out[idx_toks].reshape(-1)[lm.reshape(-1)]
                del cond, z_in, pos_in
                self._pace_gpu(f"cache_g0_w{w_idx}")

        # Record exact raw Theta reconstruction error per target tensor!
        self.raw_recon_rel_frob: dict[str, float] = {}
        for k in self.bundle.keys:
            w0 = self.w0_cpu[k].reshape(-1)
            r = raw_recon[k]
            self.raw_recon_rel_frob[k] = float((r - w0).norm().item() / w0.norm().clamp_min(1e-12).item())

    def make_trainable_latents(self) -> list[nn.Parameter]:
        """Return fresh CPU FP32 latent Parameters initialized at z0."""
        return [nn.Parameter(z0.clone()) for z0 in self.z0_windows]

    @torch.no_grad()
    def decode_deltas_cpu(self, z_windows: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        """Decode `DeltaW(z) = G_Theta(z) - G_Theta(z0)` on CPU FP32, window-by-window."""
        deltas_flat = {k: torch.zeros(self.w0_cpu[k].numel(), dtype=torch.float32) for k in self.bundle.keys}
        with self._theta_gpu_phase() as dev:
            for w_idx, (z_w, g0_w, pos_cpu) in enumerate(
                zip(z_windows, self.g0_windows, self.bundle.window_pos)
            ):
                cond = self._get_window_conditions(w_idx, dev)
                z_eff = _theta_shell(z_w) if self.use_shell else z_w
                z_in = z_eff[None].to(device=dev, dtype=torch.float32)
                pos_in = pos_cpu[None].to(device=dev)
                tok_out = self.adapter.ae.decoder(z_in, pos_in, cond)[0].detach().cpu().float()
                # Subtract g0_w FIRST so z == z0 gives exact 0.0!
                tok_delta = tok_out - g0_w
                for key, start, end, idx_toks, lm in self._window_param_slices[w_idx]:
                    deltas_flat[key][start:end] = tok_delta[idx_toks].reshape(-1)[lm.reshape(-1)]
                del cond, z_in, pos_in, tok_out, tok_delta
                self._pace_gpu(f"decode_w{w_idx}")
        return {k: deltas_flat[k].reshape(self.w0_cpu[k].shape) for k in self.bundle.keys}

    @torch.no_grad()
    def apply_decoded_weights(self, z_windows: list[torch.Tensor]) -> dict[str, float]:
        """Decode `W(z) = W0 + (G_Theta(z) - G_Theta(z0))` and load into Basil-1B."""
        deltas = self.decode_deltas_cpu(z_windows)
        rel_frob: dict[str, float] = {}
        for k in self.bundle.keys:
            w_new = self.w0_cpu[k] + deltas[k]
            p = self.named_params[k]
            p.data.copy_(w_new.to(device=p.device, dtype=p.dtype))
            rel_frob[k] = float(deltas[k].norm().item() / self.w0_cpu[k].norm().clamp_min(1e-12).item())
        return rel_frob

    @torch.no_grad()
    def restore_base_weights(self) -> None:
        """Restore exact frozen base weights W0 into Basil-1B."""
        for k in self.bundle.keys:
            p = self.named_params[k]
            p.data.copy_(self.w0_cpu[k].to(device=p.device, dtype=p.dtype))

    def set_target_grad(self, enabled: bool) -> None:
        for k in self.bundle.keys:
            self.named_params[k].requires_grad_(enabled)
            if not enabled:
                self.named_params[k].grad = None

    def theta_vjp_from_weight_grads(
        self,
        z_windows: list[torch.Tensor],
        g_w_cpu: dict[str, torch.Tensor],
        *,
        use_checkpoint: bool = True,
    ) -> list[torch.Tensor]:
        """Exact VJP `dL/dz_w = (dG_w/dz_w)^T g_{W, w}` computed window-by-window through frozen Theta-200M.

        Swaps Basil-1B off GPU and uses per-block activation checkpointing inside Theta's decoder so
        peak VRAM stays ~1.1 GiB on RTX 3050 even on full 2,048-token windows!
        """
        flat_g = {k: g_w_cpu[k].detach().cpu().float().reshape(-1) for k in self.bundle.keys}
        z_grads: list[torch.Tensor] = []

        with self._theta_gpu_phase() as dev:
            for w_idx, (z_w, pos_cpu) in enumerate(zip(z_windows, self.bundle.window_pos)):
                cond = self._get_window_conditions(w_idx, dev)
                z_leaf = z_w.detach().to(device=dev, dtype=torch.float32).requires_grad_(True)
                z_eff = _theta_shell(z_leaf) if self.use_shell else z_leaf
                z_in = z_eff[None]
                pos_in = pos_cpu[None].to(device=dev)

                # Build exact per-token cotangent tensor `cot_tok` of shape (n_i, 256)
                cot_tok = torch.zeros(self.bundle.window_masks[w_idx].shape, dtype=torch.float32)
                for key, start, end, idx_toks, lm in self._window_param_slices[w_idx]:
                    sub_cot = torch.zeros(lm.shape, dtype=torch.float32)
                    sub_cot[lm] = flat_g[key][start:end]
                    cot_tok[idx_toks] = sub_cot
                cot_dev = cot_tok.to(device=dev)

                tok_out = self._decode_window_checkpointed(
                    z_in, pos_in, cond, use_checkpoint=(use_checkpoint and dev.type == "cuda")
                )
                surrogate = (tok_out * cot_dev).sum()
                surrogate.backward()
                assert z_leaf.grad is not None, f"Theta VJP returned None grad on window {w_idx}"
                z_grads.append(z_leaf.grad.detach().cpu().float().clone())

                del cond, z_leaf, z_eff, z_in, pos_in, cot_dev, tok_out, surrogate
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                self._pace_gpu(f"vjp_w{w_idx}")

        return z_grads

    def theta_vjp_step_and_apply(
        self,
        z_params: list[nn.Parameter],
        g_w_cpu: dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        *,
        anchor_wd: float = 0.0,
        grad_clip: float = 1.0,
        use_checkpoint: bool = True,
    ) -> tuple[float, dict[str, float]]:
        """Fused single-swap Theta VJP -> Adam step -> Re-decode -> Load into Basil-1B.

        Eliminates one redundant 2 GiB Basil-1B CPU<->GPU transfer per optimization step.
        """
        flat_g = {k: g_w_cpu[k].detach().cpu().float().reshape(-1) for k in self.bundle.keys}
        z_grads: list[torch.Tensor] = []
        deltas_flat = {k: torch.zeros(self.w0_cpu[k].numel(), dtype=torch.float32) for k in self.bundle.keys}

        with self._theta_gpu_phase() as dev:
            # Pass 1: Exact Theta-200M VJP window-by-window
            for w_idx, (z_w, pos_cpu) in enumerate(zip(z_params, self.bundle.window_pos)):
                cond = self._get_window_conditions(w_idx, dev)
                z_leaf = z_w.detach().to(device=dev, dtype=torch.float32).requires_grad_(True)
                z_eff = _theta_shell(z_leaf) if self.use_shell else z_leaf
                z_in = z_eff[None]
                pos_in = pos_cpu[None].to(device=dev)

                cot_tok = torch.zeros(self.bundle.window_masks[w_idx].shape, dtype=torch.float32)
                for key, start, end, idx_toks, lm in self._window_param_slices[w_idx]:
                    sub_cot = torch.zeros(lm.shape, dtype=torch.float32)
                    sub_cot[lm] = flat_g[key][start:end]
                    cot_tok[idx_toks] = sub_cot
                cot_dev = cot_tok.to(device=dev)

                tok_out = self._decode_window_checkpointed(
                    z_in, pos_in, cond, use_checkpoint=(use_checkpoint and dev.type == "cuda")
                )
                surrogate = (tok_out * cot_dev).sum()
                surrogate.backward()
                assert z_leaf.grad is not None, f"Theta VJP returned None grad on window {w_idx}"
                z_grads.append(z_leaf.grad.detach().cpu().float().clone())

                del cond, z_leaf, z_eff, z_in, pos_in, cot_dev, tok_out, surrogate
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                self._pace_gpu(f"vjp_w{w_idx}")

            # CPU Adam step (instant)
            optimizer.zero_grad(set_to_none=True)
            for z_p, z0_w, zg in zip(z_params, self.z0_windows, z_grads):
                if anchor_wd > 0:
                    zg = zg + anchor_wd * (z_p.detach() - z0_w)
                z_p.grad = zg
            grad_norm_raw = float(torch.nn.utils.clip_grad_norm_(z_params, max_norm=grad_clip).item())
            optimizer.step()
            if self.use_shell:
                with torch.no_grad():
                    for z_p in z_params:
                        z_p.copy_(_theta_shell(z_p))

            # Pass 2: Re-decode updated latents while Theta-200M is STILL resident on GPU!
            with torch.no_grad():
                for w_idx, (z_w, g0_w, pos_cpu) in enumerate(
                    zip(z_params, self.g0_windows, self.bundle.window_pos)
                ):
                    cond = self._get_window_conditions(w_idx, dev)
                    z_eff = _theta_shell(z_w) if self.use_shell else z_w
                    z_in = z_eff[None].to(device=dev, dtype=torch.float32)
                    pos_in = pos_cpu[None].to(device=dev)
                    tok_out = self.adapter.ae.decoder(z_in, pos_in, cond)[0].detach().cpu().float()
                    tok_delta = tok_out - g0_w
                    for key, start, end, idx_toks, lm in self._window_param_slices[w_idx]:
                        deltas_flat[key][start:end] = tok_delta[idx_toks].reshape(-1)[lm.reshape(-1)]
                    del cond, z_in, pos_in, tok_out, tok_delta
                    self._pace_gpu(f"decode_w{w_idx}")

        # Basil-1B is now back on GPU; copy decoded deltas into target BF16 weights
        rel_frob: dict[str, float] = {}
        with torch.no_grad():
            for k in self.bundle.keys:
                delta = deltas_flat[k].reshape(self.w0_cpu[k].shape)
                w_new = self.w0_cpu[k] + delta
                p = self.named_params[k]
                p.data.copy_(w_new.to(device=p.device, dtype=p.dtype))
                rel_frob[k] = float(delta.norm().item() / self.w0_cpu[k].norm().clamp_min(1e-12).item())
        return grad_norm_raw, rel_frob

    def summary(self) -> dict[str, Any]:
        return {
            "target_keys": self.target_keys,
            "total_target_params": int(self.bundle.total_params),
            "n_windows": len(self.z0_windows),
            "total_valid_tokens": int(self.bundle.total_valid_tokens),
            "total_latent_floats": int(self.bundle.latent_numel),
            "padding_fraction": round(
                1.0 - self.bundle.total_params / max(1, self.bundle.total_valid_tokens * 256), 6
            ),
            "compression_ratio_raw": round(
                self.bundle.total_params / max(1, self.bundle.latent_numel), 4
            ),
            "encode_cpu_s": round(self.encode_cpu_s, 3),
            "lape_mode": self.lape_mode,
            "lape_audit": self.lape_audit,
            "use_shell": self.use_shell,
            "raw_recon_rel_frob": {k: round(v, 6) for k, v in self.raw_recon_rel_frob.items()},
        }
