"""Native Basil-1B Triadic Inter-Loop State-Gated Controller + Pulled-Back KCCL-02 Frozen Theta-200M Engine.

Extends `basil_theta01` cleanly (without modifying `basil_theta01/`) with three coupled mechanisms:
  1. `TriadicLoopWriteWrapper` (NAN-THETA-01 #331): Zero-initialized online state-gated low-rank
     dictionary controller wrapped directly around `backbone.loop_write` at Basil-1B's inter-loop
     boundary (`C5^4`, loops `t = 0, 1, 2, 3`). Runs identically in both checkpointed training and
     live `PyTorchBlockEngine` (`gated_of`, `R=4`) inference, with exact causal gate modes:
       - `live`        : gate reads live reached recurrent state `h_t`
       - `stale`       : gate replays stale prelude state `h_0` (`write_src`) at every loop
       - `fixed`       : constant uniform gate `m = 0.5`
       - `wrong_state` : token-rolled reached state (matched norm, wrong context state)
       - `off`         : bypassed (isolates Theta-200M weight edits alone)
  2. `KCCLLatentProjector` (KCCL-02 #373 + DQC-LOOP-01 pulled-back Jacobian): Computes per-example
     pulled-back latent gradients `g_z^(i) = J_D(z)^T g_W^(i)` at the end of each sequential stage,
     extracts compact orthonormal sensitivity bases `Q_s`, and applies exact closed-form Woodbury
     regularized null-space projection `g - S^T (lam I + S S^T)^{-1} (S g)` during subsequent stages
     in both `Theta-200M` latent space and the Triadic controller parameter space.
  3. `compute_basil_loop_gram` (NAN-THETA-03 #375): Computes exact per-loop weight gradients `g[0..3]`
     for `backbone.layers.6.attn_out.weight` across Basil-1B's 4 recurrent visits, verifies the exact
     `g_tied = sum_t g[t]` sum identity, and computes the 4-loop x 4-domain gradient cosine Gram and
     optimal loop rank allocation `split_rank_budget`.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..basil_theta01.basil_theta_bridge import (
    BASIL_1B_LOCAL,
    BASIL_1B_REV,
    DEFAULT_VRAMORAMA,
    SCRATCH,
    BasilRuntimeConfig,
    BasilThetaBridge,
    SafeThermalGuard,
    backbone_forward_checkpointed,
    build_block_diffusion_mask,
    compute_basil_diffusion_loss,
    configure_determinism,
    enforce_vram_budget,
    ensure_unified_paths,
    load_basil_native,
    prepare_sft_example,
    sample_corrupted_batch,
    verify_vramorama_lease,
)
from .cpu_triadic_cl_gym import gradient_gram, right_spectrum, split_rank_budget

ensure_unified_paths()

TRIAD_RUNS_DIR = SCRATCH / "triad-cl01-runs"


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


class TriadicLoopWriteWrapper(nn.Module):
    """Exact zero-anchored online state-gated triadic inter-loop controller on Basil-1B (`C5^4`).

    Wraps `backbone.loop_write` (`DiagonalWrite`) without mutating its frozen parameters.
    At initialization, `U = 0`, guaranteeing bit-identical `0.0` output drift vs frozen Basil-1B.
    Total trainable parameters (d=2048, n_experts=4, rank=8): 139,268 (0.013% of Basil-1B).
    """

    VALID_MODES = ("live", "stale", "fixed", "wrong_state", "off")

    def __init__(
        self,
        base_loop_write: nn.Module,
        *,
        d_model: int = 2048,
        n_experts: int = 4,
        rank: int = 8,
        scale: float = 0.25,
        seed: int = 20261214,
    ) -> None:
        super().__init__()
        self.base = base_loop_write
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.d_model = int(d_model)
        self.n_experts = int(n_experts)
        self.rank = int(rank)
        self.scale = float(scale)
        self.gate_mode = "live"

        # Preserve any attributes upstream Basil code checks on `loop_write`
        for attr in ("open_gate", "proj"):
            if hasattr(base_loop_write, attr):
                setattr(self, f"_base_{attr}", getattr(base_loop_write, attr))

        # Keep controller parameters in FP32 for numerical stability under small continual updates
        g = torch.Generator().manual_seed(seed)
        self.gate_weight = nn.Parameter(torch.randn(n_experts, d_model, generator=g, dtype=torch.float32) * (1.0 / math.sqrt(d_model)))
        self.gate_bias = nn.Parameter(torch.zeros(n_experts, dtype=torch.float32))
        self.V = nn.Parameter(torch.randn(n_experts, d_model, rank, generator=g, dtype=torch.float32) * (1.0 / math.sqrt(d_model)))
        # EXACT ZERO initialization -> bit-identical forward parity at step 0!
        self.U = nn.Parameter(torch.zeros(n_experts, rank, d_model, dtype=torch.float32))

        # Lightweight runtime gate-telemetry counters (detached, zero graph cost)
        self._last_gate_mean: list[float] = [0.5] * n_experts
        self._last_delta_rel: float = 0.0

    def controller_parameters(self) -> list[nn.Parameter]:
        return [self.gate_weight, self.gate_bias, self.V, self.U]

    def num_controller_params(self) -> int:
        return sum(int(p.numel()) for p in self.controller_parameters())

    def set_gate_mode(self, mode: str) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown gate_mode {mode!r}; expected one of {self.VALID_MODES}")
        self.gate_mode = mode

    def controller_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "gate_weight": self.gate_weight.detach().cpu().float().clone(),
            "gate_bias": self.gate_bias.detach().cpu().float().clone(),
            "V": self.V.detach().cpu().float().clone(),
            "U": self.U.detach().cpu().float().clone(),
        }

    def load_controller_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.gate_weight.copy_(state["gate_weight"].to(device=self.gate_weight.device, dtype=torch.float32))
            self.gate_bias.copy_(state["gate_bias"].to(device=self.gate_bias.device, dtype=torch.float32))
            self.V.copy_(state["V"].to(device=self.V.device, dtype=torch.float32))
            self.U.copy_(state["U"].to(device=self.U.device, dtype=torch.float32))

    def forward(self, hidden: torch.Tensor, write_src: torch.Tensor) -> torch.Tensor:
        y_base = self.base(hidden, write_src)
        if self.gate_mode == "off":
            return y_base

        # Normalize states in FP32 for exact gate geometry & numerical parity across BF16/FP32
        x_in = _rms_norm(y_base)  # (B, S, D)
        if self.gate_mode == "fixed":
            m = torch.full(
                (y_base.shape[0], y_base.shape[1], self.n_experts),
                0.5,
                device=y_base.device,
                dtype=torch.float32,
            )
        else:
            if self.gate_mode == "live":
                s_gate = _rms_norm(hidden)
            elif self.gate_mode == "stale":
                # NAN-THETA-01 primary control: replay loop-0 prelude state `write_src` instead of reached `hidden`!
                s_gate = _rms_norm(write_src)
            elif self.gate_mode == "wrong_state":
                h_n = _rms_norm(hidden)
                shift = max(1, min(7, h_n.shape[1] - 1)) if h_n.shape[1] > 1 else 0
                s_gate = torch.roll(h_n, shifts=shift, dims=1) if shift > 0 else -h_n
            else:
                raise ValueError(self.gate_mode)
            logits = F.linear(s_gate, self.gate_weight, self.gate_bias)  # (B, S, M)
            m = torch.sigmoid(logits)

        # Low-rank expert dictionary write: sum_j m_{b,s,j} * ((x_in @ V_j) @ U_j)
        # x_in: (B, S, D), V: (M, D, r) -> proj: (B, S, M, r)
        proj = torch.einsum("bsd,mdr->bsmr", x_in, self.V)
        gated = proj * m.unsqueeze(-1)
        delta = torch.einsum("bsmr,mrd->bsd", gated, self.U) * self.scale

        with torch.no_grad():
            self._last_gate_mean = [round(float(x), 4) for x in m.mean(dim=(0, 1)).tolist()]
            bn = float(y_base.float().norm().item())
            dn = float(delta.norm().item())
            self._last_delta_rel = round(dn / max(bn, 1e-8), 6)

        return y_base + delta.to(dtype=y_base.dtype)


def attach_triadic_controller(
    inf,
    *,
    n_experts: int = 4,
    rank: int = 8,
    scale: float = 0.25,
    seed: int = 20261214,
) -> TriadicLoopWriteWrapper:
    """Attach (or return existing) `TriadicLoopWriteWrapper` on `inf.model.backbone.loop_write`."""
    bb = inf.model.backbone
    if isinstance(bb.loop_write, TriadicLoopWriteWrapper):
        return bb.loop_write
    device = next(bb.parameters()).device
    wrapper = TriadicLoopWriteWrapper(
        bb.loop_write,
        d_model=int(bb.hidden_size),
        n_experts=n_experts,
        rank=rank,
        scale=scale,
        seed=seed,
    ).to(device=device)
    bb.loop_write = wrapper
    return wrapper


# ---------------------------------------------------------------------------
# KCCL-02 Regularized Null-Space Latent & Controller Projector (Woodbury Exact)
# ---------------------------------------------------------------------------


class KCCLLatentProjector:
    """Exact Woodbury regularized null-space continual-learning projector `(S^T S + lam I)^{-1} lam g`.

    Stores a compact CPU FP32 sensitivity basis `S_k` (`k x D`, typically `k <= 12`) per parameter group
    (each of the 16 `Theta-200M` latent windows plus the Triadic controller vector), extracted via thin
    SVD of per-example gradients at the end of each completed stage.
    """

    def __init__(self, *, lam: float = 0.05, rank_per_stage: int = 6) -> None:
        self.lam = float(lam)
        self.rank_per_stage = int(rank_per_stage)
        # group_name -> list of (energy_weighted_basis: Tensor[r, D]) on CPU float32
        self.bases: dict[str, list[torch.Tensor]] = {}
        self.stage_receipts: list[dict[str, Any]] = []

    def add_stage_samples(self, stage_name: str, per_group_grads: dict[str, list[torch.Tensor]]) -> dict[str, Any]:
        """Extract top-`rank_per_stage` orthonormal energy-scaled directions for each group via exact thin Gram SVD."""
        stage_info: dict[str, Any] = {"stage": stage_name, "groups": {}}
        for gname, g_list in per_group_grads.items():
            if not g_list:
                continue
            mat = torch.stack([t.detach().cpu().float().reshape(-1) for t in g_list], dim=0)  # (N, D)
            n_ex = mat.shape[0]
            # Normalize by mean example norm so `lam` is dimensionless and scale-invariant across stages!
            norms = mat.norm(dim=1, keepdim=True).clamp_min(1e-8)
            mat_n = mat / norms
            # Exact Gram eigendecomposition on tiny (N x N) matrix (`N ~ 8..16`)!
            gram = (mat_n @ mat_n.T) / float(n_ex)
            evals, evecs = torch.linalg.eigh(gram)
            order = torch.argsort(evals, descending=True)
            evals = evals[order].clamp_min(0.0)
            evecs = evecs[:, order]
            r = min(self.rank_per_stage, int((evals > 1e-8).sum().item()))
            if r == 0:
                continue
            top_e = evals[:r]
            top_u = evecs[:, :r]  # (N, r)
            # Recover orthonormal right singular vectors V = (mat_n^T @ U) / sqrt(n_ex * top_e)
            v_cols = (mat_n.T @ top_u) / torch.sqrt((float(n_ex) * top_e).clamp_min(1e-12)).unsqueeze(0)  # (D, r)
            # Re-orthonormalize via QR for machine precision
            q_orth, _ = torch.linalg.qr(v_cols, mode="reduced")  # (D, r)
            # Weight each sensitivity direction by sqrt(eigenvalue) -> S^T S equals empirical Fisher projector!
            s_mat = (q_orth * torch.sqrt(top_e).unsqueeze(0)).T.contiguous()  # (r, D)
            self.bases.setdefault(gname, []).append(s_mat)
            tot_e = float(evals.sum().item())
            cap_e = float(top_e.sum().item())
            stage_info["groups"][gname] = {
                "rank": r,
                "captured_energy_frac": round(cap_e / max(tot_e, 1e-12), 4),
                "top_eig": round(float(top_e[0].item()), 5),
            }
        self.stage_receipts.append(stage_info)
        return stage_info

    def project(self, gname: str, grad: torch.Tensor, *, preserve_norm: bool = True) -> tuple[torch.Tensor, float]:
        """Apply exact Woodbury KCCL projection `g_proj = g - S^T (lam I + S S^T)^{-1} (S g)`.

        Returns `(projected_grad, removed_energy_frac)`.
        """
        blocks = self.bases.get(gname)
        if not blocks:
            return grad, 0.0
        orig_shape = grad.shape
        orig_device = grad.device
        orig_dtype = grad.dtype
        g = grad.detach().cpu().float().reshape(-1)
        g_norm = float(g.norm().item())
        if g_norm < 1e-12:
            return grad, 0.0

        S = torch.cat(blocks, dim=0)  # (k, D), k <= 18
        k = S.shape[0]
        Sg = S @ g  # (k,)
        M = self.lam * torch.eye(k, dtype=torch.float32) + (S @ S.T)
        coeff = torch.linalg.solve(M, Sg)
        removed = S.T @ coeff
        g_proj = g - removed

        p_norm = float(g_proj.norm().item())
        removed_frac = max(0.0, min(1.0, 1.0 - (p_norm * p_norm) / max(g_norm * g_norm, 1e-12)))
        if preserve_norm and p_norm > 1e-12:
            # Cap rescaling at 2.0x so nearly-aligned gradients don't explode
            scale = min(2.0, g_norm / p_norm)
            g_proj = g_proj * scale
        return g_proj.reshape(orig_shape).to(device=orig_device, dtype=orig_dtype), removed_frac

    def state_dict(self) -> dict[str, Any]:
        return {
            "lam": self.lam,
            "rank_per_stage": self.rank_per_stage,
            "bases": {k: [t.clone() for t in v] for k, v in self.bases.items()},
            "stage_receipts": list(self.stage_receipts),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.lam = float(sd["lam"])
        self.rank_per_stage = int(sd["rank_per_stage"])
        self.bases = {k: [t.cpu().float().clone() for t in v] for k, v in sd["bases"].items()}
        self.stage_receipts = list(sd.get("stage_receipts", []))


# ---------------------------------------------------------------------------
# NAN-THETA-03: Native Basil-1B Exact 4-Loop Gradient Gram & Tied Identity
# ---------------------------------------------------------------------------


def compute_basil_loop_gram(
    inf,
    domain_examples: dict[str, list[dict[str, Any]]],
    *,
    layer_key: str = "6",
    n_loops: int = 4,
    seed: int = 20261214,
    guard: SafeThermalGuard | None = None,
) -> dict[str, Any]:
    """Compute exact per-loop weight gradients `g[t, domain]` on Basil-1B's recurrent core (`C5^4`).

    Uses 4 numerically identical per-visit parameter views (`W_0..W_3`) of `backbone.layers.{layer_key}.attn_out.weight`
    during a single checkpointed forward/backward pass so `autograd` computes exact per-loop gradients `g[0..3]`,
    verifies the exact NAN-THETA-03 identity `g_tied == sum_{t=0}^3 g[t]`, and extracts the loop-domain cosine Gram
    and optimal loop rank allocation `split_rank_budget`.
    """
    bb = inf.model.backbone
    target_blk = bb.layers[str(layer_key)]
    orig_attn_out = target_blk.attn_out
    w_orig = orig_attn_out.weight.detach().clone()
    b_orig = orig_attn_out.bias.detach().clone() if orig_attn_out.bias is not None else None
    device = w_orig.device

    # Freeze all parameters during diagnostic
    prev_req = {n: p.requires_grad for n, p in inf.model.named_parameters()}
    for p in inf.model.parameters():
        p.requires_grad_(False)

    domains = list(domain_examples.keys())
    per_loop_grads: dict[str, list[torch.Tensor]] = {d: [] for d in domains}
    tied_errs: list[float] = []

    class _VisitSplitLinear(nn.Module):
        def __init__(self, weights_per_visit: list[nn.Parameter], bias: torch.Tensor | None):
            super().__init__()
            self.weights = nn.ParameterList(weights_per_visit)
            self.bias = bias
            self.visit_idx = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = self.weights[min(self.visit_idx, len(self.weights) - 1)]
            self.visit_idx += 1
            return F.linear(x, w.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    rng = torch.Generator(device=device).manual_seed(seed)
    try:
        for d_idx, d_name in enumerate(domains):
            exs = domain_examples[d_name]
            acc_loops = [torch.zeros_like(w_orig, dtype=torch.float32, device="cpu") for _ in range(n_loops)]
            for e_i, ex in enumerate(exs):
                x0, labels, t_blocks, xt = sample_corrupted_batch(
                    ex, inf.vocab_size, inf.block_size, inf.noise, rng, device, t_center=0.45, t_jitter=0.05
                )
                # Run visit-split forward/backward
                w_visits = [nn.Parameter(w_orig.clone().requires_grad_(True)) for _ in range(n_loops)]
                split_mod = _VisitSplitLinear(w_visits, b_orig)
                target_blk.attn_out = split_mod
                loss_split, _ = compute_basil_diffusion_loss(
                    inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=n_loops,
                    use_checkpoint=False, noise_seed=seed + d_idx * 97 + e_i,
                )
                grads_split = torch.autograd.grad(loss_split, w_visits)
                for t in range(n_loops):
                    acc_loops[t] += grads_split[t].detach().cpu().float() / float(len(exs))

                # Verify exact tied identity on the first example of the first domain!
                if d_idx == 0 and e_i == 0:
                    target_blk.attn_out = orig_attn_out
                    orig_attn_out.weight.requires_grad_(True)
                    loss_tied, _ = compute_basil_diffusion_loss(
                        inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=n_loops,
                        use_checkpoint=False, noise_seed=seed + d_idx * 97 + e_i,
                    )
                    (g_tied,) = torch.autograd.grad(loss_tied, (orig_attn_out.weight,))
                    orig_attn_out.weight.requires_grad_(False)
                    g_sum = sum(g.detach().cpu().float() for g in grads_split)
                    rel_err = float((g_tied.detach().cpu().float() - g_sum).norm() / g_tied.detach().cpu().float().norm().clamp_min(1e-12))
                    tied_errs.append(rel_err)

                del loss_split, grads_split, w_visits
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                time.sleep(0.35)
                if guard is not None:
                    guard.check(f"loop_gram_{d_name}_{e_i}")
            per_loop_grads[d_name] = acc_loops
    finally:
        target_blk.attn_out = orig_attn_out
        for n, p in inf.model.named_parameters():
            p.requires_grad_(prev_req.get(n, False))

    # Build exact NAN-THETA-03 loop x domain cosine Gram + per-loop norms + optimal loop rank allocation!
    # Aggregate per-loop gradient norms & loop-to-loop cosine matrix
    loop_norms_by_domain: dict[str, list[float]] = {}
    flat_vecs = []
    labels_gram = []
    for t in range(n_loops):
        for d_name in domains:
            g_td = per_loop_grads[d_name][t].numpy()
            loop_norms_by_domain.setdefault(d_name, []).append(round(float(np.linalg.norm(g_td)), 6))
            flat_vecs.append(g_td)
            labels_gram.append(f"L{t}:{d_name}")

    arr = np.stack(flat_vecs, axis=0)  # (4*D, 2048, 2048)
    _, cos_full = gradient_gram(arr)

    # Pure 4x4 loop-to-loop cosine matrix (averaged across domains)
    loop_summed = np.stack(
        [sum(per_loop_grads[d][t].numpy() for d in domains) for t in range(n_loops)],
        axis=0,
    )
    _, cos_4x4 = gradient_gram(loop_summed)

    # Pure DxD domain-to-domain tied cosine matrix
    dom_tied = np.stack(
        [sum(per_loop_grads[d][t].numpy() for t in range(n_loops)) for d in domains],
        axis=0,
    )
    _, cos_dom = gradient_gram(dom_tied)

    # Fast exact right singular spectrum via random/exact Gram on (n_domains, 2048) -> actually compute per-loop SVD on 256-dim sketch or exact 4x2048?
    # Better: stack the 4 domains' 2048x2048 matrices -> too big for full SVD on 2048x2048? Wait: each loop's mean gradient is 2048x2048;
    # exact SVD of a single 2048x2048 float32 matrix in PyTorch CPU takes ~0.6s! Do exact singular values on loop_summed[t]!
    loop_spectra = []
    for t in range(n_loops):
        svals = torch.linalg.svdvals(torch.from_numpy(loop_summed[t]).float()).numpy()
        loop_spectra.append((svals[:32] ** 2).astype(np.float64))
    opt_ranks_16, opt_energy_16 = split_rank_budget(loop_spectra, budget=16)
    opt_ranks_32, opt_energy_32 = split_rank_budget(loop_spectra, budget=32)

    return {
        "schema": "BPD-TRIAD-CL-01/native-basil-loop-gram/v1",
        "target_layer": f"backbone.layers.{layer_key}.attn_out.weight",
        "n_loops": n_loops,
        "domains": domains,
        "exact_tied_sum_rel_err": round(float(max(tied_errs)) if tied_errs else -1.0, 8),
        "loop_grad_norms_by_domain": loop_norms_by_domain,
        "loop_4x4_cosine": [[round(float(x), 4) for x in row] for row in cos_4x4],
        "domain_tied_cosine": [[round(float(x), 4) for x in row] for row in cos_dom],
        "nan_theta03_opt_loop_ranks_r16": opt_ranks_16,
        "nan_theta03_opt_loop_ranks_r32": opt_ranks_32,
        "mean_offdiag_loop_cos": round(float((np.sum(np.abs(cos_4x4)) - n_loops) / (n_loops * (n_loops - 1))), 4),
    }


def load_teacher_dialogue_buckets(
    inf,
    jsonl_path: Path,
    *,
    verified_only: bool = True,
    max_total_len: int = 256,
) -> dict[str, list[dict[str, Any]]]:
    """Load harvested Track 2 teacher dialogue JSONL into pretokenized Basil SFT buckets."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if verified_only and not rec.get("verified_pass", False):
            continue
        if not rec.get("answer"):
            continue
        ex = prepare_sft_example(
            inf.tokenizer,
            rec["prompt"],
            rec.get("reasoning", ""),
            rec["answer"],
            block_size=inf.block_size,
            think=bool(rec.get("think", True)),
            max_total_len=max_total_len,
        )
        ex["item_id"] = rec["item_id"]
        ex["eval_name"] = rec["eval_name"]
        ex["prompt_sha256"] = rec["prompt_sha256"]
        buckets.setdefault(rec["eval_name"], []).append(ex)
    return buckets
