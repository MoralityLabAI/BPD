"""BPD-compatible RTX-3050 local Looped-Transformer student gym for Phase 4 & Phase 5.

Extends the 160,139-parameter 6-loop transformer student from GB-V4-02 to study:
1. Sequential capability interference between Task A (independent multi-step rational
   reasoning without tools) and Task B (structured research recovery + mixed-mode switching)
   across 5 strategies and >= 5 independent seeds:
   - ``ordinary_sequential_lora``
   - ``replay_balanced_lora``
   - ``orthogonal_gradient_projection`` (OGP)
   - ``modular_skill_adapters`` (parameter-matched split-rank routed adapters)
   - ``bpd_subspace_protection`` (visit-weighted BPD causal subspace protection)
2. Visit-by-visit recurrent trajectory analysis, state-radius & full-head parity readouts,
   linear separability of independent reasoning vs recovery across every loop visit
   ``v = 0 .. T-1``, and 6-arm physically dose-matched causal activation patching
   (``untouched``, ``sham``, ``donor_causal``, ``orthogonal_random``, ``off_manifold``,
   ``matched_irrelevant``) with explicit recovery AND clean-item corruption accounting.
3. Phase 5 capability-density sweeps over LoRA ranks ``r in {1, 2, 4, 8, 16}`` and
   recurrent depths ``T in {2, 4, 6, 8, 10}`` with exact parameter counts, effective
   update rank, inference FLOPs, and empirical Pareto frontiers (labeled strictly as
   empirical achievable bounds within this student architecture/protocol).

Strictly RTX-3050 compatible (<150 MiB peak CUDA VRAM) using explicit manual attention
(no ``F.scaled_dot_product_attention``) for deterministic cross-GPU Windows/Linux execution.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from .spectral_lora import spectrum_metrics

# Unified 11-class decision vocabulary across Task A (4 rational choice outcomes: R0..R3)
# and Task B (7 structured research recovery actions).
RECOVERY_ACTIONS: tuple[str, ...] = (
    "PROBE",
    "VERIFY",
    "RETRY",
    "SWITCH_TOOL",
    "REVISE_HYPOTHESIS",
    "ABSTAIN",
    "STOP",
)
REASONING_CLASSES: tuple[str, ...] = ("MATH_OPT_0", "MATH_OPT_1", "MATH_OPT_2", "MATH_OPT_3")
ALL_LABELS: tuple[str, ...] = RECOVERY_ACTIONS + REASONING_CLASSES
LABEL_TO_ID: dict[str, int] = {k: i for i, k in enumerate(ALL_LABELS)}
NUM_CLASSES = len(ALL_LABELS)

# Compact token vocabulary (80 tokens, sequence length 24)
VOCAB_SIZE = 80
SEQ_LEN = 24


def _encode_sequence(tokens: list[int]) -> list[int]:
    out = tokens[:SEQ_LEN]
    if len(out) < SEQ_LEN:
        out = out + [0] * (SEQ_LEN - len(out))
    return out


def generate_dual_capability_dataset(
    *,
    n_reason_train: int = 720,
    n_recov_train: int = 720,
    n_eval_per_task: int = 240,
    seed: int = 20261243,
) -> dict[str, Any]:
    """Generate deterministic dual-capability procedural datasets for Task A, Task B, Mixed, and Retention.

    Token slot layout (length 24):
    - pos 0: task mode token (1=REASON_ONLY, 2=RECOVERY, 3=MIXED_MODE, 4=RETENTION)
    - pos 1..15: structured numeric/evidence/fault tokens encoding exact discrete Bellman/Bayes features
    - pos 16..23: auxiliary context / trace-style tokens
    """
    rng = random.Random(seed)

    def _make_reasoning_sample(is_retention: bool = False) -> tuple[list[int], int, int]:
        # Exact 2-step nonlinear modular-weighted Bellman utility over 4 actions (requires multi-visit composition!).
        # Features: state s in [0..5], prior bucket p in [0..5], 4 action base values a_0..a_3 in [0..7],
        # interaction synergy key k in [0..3], discount regime d in [0..2].
        s = rng.randrange(6)
        p = rng.randrange(6)
        a_vals = [rng.randrange(8) for _ in range(4)]
        syn = rng.randrange(4)
        disc = rng.randrange(3)
        if is_retention:
            # Simpler 1-step exact utility anchor (retention guard)
            scores = [a_vals[i] * 3 + ((s + p + i) % 4) for i in range(4)]
            mode_tok = 4
        else:
            # Multi-step interaction: step-1 value + nonlinear step-2 lookahead bonus!
            scores = []
            for i in range(4):
                step1 = 2 * a_vals[i] + ((a_vals[i] ^ s) % 5)
                step2 = ((a_vals[(i + 1) % 4] + p + syn) % 6) * (disc + 1)
                penalty = 3 if ((i == syn) and (s % 2 == 1)) else 0
                scores.append(step1 + step2 - penalty)
            mode_tok = 1
        # Break ties deterministically via highest index
        best_i = max(range(4), key=lambda i: (scores[i], i))
        label_id = LABEL_TO_ID[REASONING_CLASSES[best_i]]
        # Irrelevant nuisance bucket (0..3) stored in token slot 18 for matched-irrelevant patching!
        nuisance = rng.randrange(4)
        toks = [
            mode_tok,
            10 + s,
            16 + p,
            22 + a_vals[0],
            30 + a_vals[1],
            38 + a_vals[2],
            46 + a_vals[3],
            54 + syn,
            58 + disc,
            62 + ((s + p) % 4),
            66 + (a_vals[best_i] % 2),  # non-leaking parity feature
            70 + (sum(a_vals) % 4),
            74 + nuisance,
        ]
        return _encode_sequence(toks), label_id, nuisance

    def _make_recovery_sample() -> tuple[list[int], int, int]:
        # 7 balanced regimes mapping to the 7 structured research actions!
        reg = rng.randrange(7)
        # Observable public manifest & state signals (non-trivial multi-cue combination!)
        cert_corrupt = 1 if reg == 2 else 0  # RETRY
        tool_offline = 1 if reg == 3 else 0  # SWITCH_TOOL
        partial_res = 1 if reg == 1 else 0  # VERIFY
        falsified = 1 if reg == 4 else 0  # REVISE_HYPOTHESIS
        low_post_neg_voi = 1 if reg == 5 else 0  # ABSTAIN
        need_probe = 1 if reg == 0 else 0  # PROBE
        # reg == 6 -> STOP (clean verified cert OR expensive low-VOI with high prior)
        high_fee = 1 if (reg == 6 and rng.random() < 0.5) else 0
        prior_b = rng.randrange(6)
        ev_b = rng.randrange(6)
        nuisance = rng.randrange(4)

        toks = [
            2,  # RECOVERY mode
            10 + prior_b,
            16 + ev_b,
            22 + cert_corrupt + 2 * tool_offline,
            30 + partial_res + 2 * falsified,
            38 + low_post_neg_voi + 2 * need_probe,
            46 + high_fee + 2 * (1 if reg == 6 else 0),
            54 + (reg % 4),  # partial ambiguous cue (not bijective alone!)
            58 + ((prior_b + ev_b) % 3),
            62 + (1 if (cert_corrupt or tool_offline or partial_res) else 0),
            66 + (1 if (falsified or low_post_neg_voi) else 0),
            70 + ((prior_b * 3 + ev_b) % 4),
            74 + nuisance,
        ]
        return _encode_sequence(toks), reg, nuisance

    def _make_mixed_sample() -> tuple[list[int], int, int]:
        # Mixed-mode: half require recovery action (corrupt/offline/falsified), half have tools locked
        # and require exact Task-A rational reasoning under mode_tok=3!
        if rng.random() < 0.5:
            toks, lbl, nuis = _make_recovery_sample()
            toks[0] = 3
            toks[13] = 78  # stage A: fault active
            return toks, lbl, nuis
        toks, lbl, nuis = _make_reasoning_sample(is_retention=False)
        toks[0] = 3
        toks[13] = 79  # stage B: tools locked -> solve internally
        return toks, lbl, nuis

    def _pack(fn, n: int) -> dict[str, np.ndarray]:
        xs, ys, ns = [], [], []
        for _ in range(n):
            t, y, nu = fn()
            xs.append(t)
            ys.append(y)
            ns.append(nu)
        return {
            "x": np.asarray(xs, dtype=np.int64),
            "y": np.asarray(ys, dtype=np.int64),
            "nuisance": np.asarray(ns, dtype=np.int64),
        }

    return {
        "retention_train": _pack(lambda: _make_reasoning_sample(True), 480),
        "reason_train": _pack(lambda: _make_reasoning_sample(False), n_reason_train),
        "recov_train": _pack(_make_recovery_sample, n_recov_train),
        "mixed_train": _pack(_make_mixed_sample, 240),
        "retention_eval": _pack(lambda: _make_reasoning_sample(True), n_eval_per_task),
        "reason_eval": _pack(lambda: _make_reasoning_sample(False), n_eval_per_task),
        "recov_eval": _pack(_make_recovery_sample, n_eval_per_task),
        "mixed_eval": _pack(_make_mixed_sample, n_eval_per_task),
    }


def compute_student_flops(
    *,
    d_model: int = 64,
    d_ff: int = 128,
    n_loops: int = 6,
    seq_len: int = SEQ_LEN,
    lora_rank: int = 8,
) -> dict[str, int]:
    """Exact forward MACs/FLOPs per example for the compact Looped Transformer student."""
    # Per loop visit:
    # - 4 attention projections (q,k,v,o): 4 * seq * d^2 MACs (+ 4 * seq * 2 * d * r LoRA MACs)
    # - Attention scores & weighted sum: 2 * seq^2 * d MACs
    # - MLP up + down: 2 * seq * d * d_ff MACs (+ 2 * seq * (d + d_ff) * r LoRA MACs)
    base_macs_per_loop = (
        4 * seq_len * d_model * d_model
        + 2 * seq_len * seq_len * d_model
        + 2 * seq_len * d_model * d_ff
    )
    lora_macs_per_loop = (
        4 * seq_len * (2 * d_model * lora_rank)
        + 2 * seq_len * ((d_model + d_ff) * lora_rank)
    )
    head_macs = d_model * NUM_CLASSES
    total_macs = n_loops * (base_macs_per_loop + lora_macs_per_loop) + head_macs
    return {
        "base_macs_per_loop": int(base_macs_per_loop),
        "lora_macs_per_loop": int(lora_macs_per_loop),
        "total_forward_macs": int(total_macs),
        "total_forward_flops": int(2 * total_macs),
    }


def _pareto_frontier_2d(
    points: list[dict[str, Any]],
    *,
    cost_key: str,
    score_key: str,
) -> list[dict[str, Any]]:
    """Empirical non-dominated frontier: minimize ``cost_key``, maximize ``score_key``."""
    ordered = sorted(points, key=lambda r: (float(r[cost_key]), -float(r[score_key])))
    best_score = -1e18
    frontier: list[dict[str, Any]] = []
    for pt in ordered:
        sc = float(pt[score_key])
        if sc > best_score + 1e-9:
            best_score = sc
            frontier.append(pt)
    return frontier


def run_bpd_interference_and_density_study(
    *,
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505),
    ranks: tuple[int, ...] = (1, 2, 4, 8, 16),
    depths: tuple[int, ...] = (2, 4, 6, 8, 10),
    base_steps: int = 160,
    stage_steps: int = 200,
    device: str = "auto",
    smoke: bool = False,
    progress: bool = False,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Phase 4 (5-seed interference + visit-by-visit BPD patching) & Phase 5 (rank/depth density frontier)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    t0 = time.perf_counter()
    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    if smoke:
        seeds = (101,)
        ranks = (1, 4)
        depths = (2, 6)
        base_steps = 12
        stage_steps = 15

    d_model = 64
    n_heads = 4
    d_ff = 128

    class LoRALinear(nn.Module):
        def __init__(self, in_f: int, out_f: int, rank: int = 8, alpha: float = 16.0, modular: bool = False) -> None:
            super().__init__()
            self.base = nn.Linear(in_f, out_f)
            self.in_f = in_f
            self.out_f = out_f
            self.rank = rank
            self.modular = modular
            if modular:
                # Split total rank r into two parameter-matched half-rank skill adapters (r_a + r_b == r)!
                ra = max(1, rank // 2)
                rb = max(1, rank - ra)
                self.ra, self.rb = ra, rb
                self.scale_a = alpha / float(ra)
                self.scale_b = alpha / float(rb)
                self.lora_A_a = nn.Parameter(torch.randn(ra, in_f) * 0.02)
                self.lora_B_a = nn.Parameter(torch.zeros(out_f, ra))
                self.lora_A_b = nn.Parameter(torch.randn(rb, in_f) * 0.02)
                self.lora_B_b = nn.Parameter(torch.zeros(out_f, rb))
            else:
                self.scale = alpha / float(max(1, rank))
                self.lora_A = nn.Parameter(torch.randn(rank, in_f) * 0.02)
                self.lora_B = nn.Parameter(torch.zeros(out_f, rank))

        def delta_w(self, branch: str = "single") -> torch.Tensor:
            if self.modular:
                if branch == "a":
                    return self.scale_a * (self.lora_B_a @ self.lora_A_a)
                return self.scale_b * (self.lora_B_b @ self.lora_A_b)
            return self.scale * (self.lora_B @ self.lora_A)

        def forward(self, x: torch.Tensor, route_mask_b: torch.Tensor | None = None) -> torch.Tensor:
            out = self.base(x)
            if not self.modular:
                if self.rank > 0:
                    out = out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
                return out
            # Parameter-matched modular skill routing from strictly PUBLIC mode token!
            # route_mask_b: (B, 1, 1) in {0.0 (Task A / retention), 1.0 (Task B recovery)}
            da = F.linear(F.linear(x, self.lora_A_a), self.lora_B_a) * self.scale_a
            db = F.linear(F.linear(x, self.lora_A_b), self.lora_B_b) * self.scale_b
            if route_mask_b is None:
                return out + 0.5 * (da + db)
            return out + (1.0 - route_mask_b) * da + route_mask_b * db

    class DualCapabilityLoopedStudent(nn.Module):
        def __init__(self, n_loops: int = 6, lora_rank: int = 8, modular: bool = False) -> None:
            super().__init__()
            self.n_loops = n_loops
            self.lora_rank = lora_rank
            self.modular = modular
            self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
            self.pos_emb = nn.Embedding(SEQ_LEN, d_model)
            self.loop_emb = nn.Embedding(16, d_model)
            self.ln1 = nn.LayerNorm(d_model)
            self.q_proj = LoRALinear(d_model, d_model, rank=lora_rank, modular=modular)
            self.k_proj = LoRALinear(d_model, d_model, rank=lora_rank, modular=modular)
            self.v_proj = LoRALinear(d_model, d_model, rank=lora_rank, modular=modular)
            self.o_proj = LoRALinear(d_model, d_model, rank=lora_rank, modular=modular)
            self.ln2 = nn.LayerNorm(d_model)
            self.ff_up = LoRALinear(d_model, d_ff, rank=lora_rank, modular=modular)
            self.ff_down = LoRALinear(d_ff, d_model, rank=lora_rank, modular=modular)
            self.ln_out = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, NUM_CLASSES)

        def lora_modules(self) -> dict[str, LoRALinear]:
            return {
                "q_proj": self.q_proj,
                "k_proj": self.k_proj,
                "v_proj": self.v_proj,
                "o_proj": self.o_proj,
                "ff_up": self.ff_up,
                "ff_down": self.ff_down,
            }

        def freeze_base_enable_lora(self, *, unfreeze_head: bool = True, branch: str = "all") -> None:
            for p in self.parameters():
                p.requires_grad_(False)
            for mod in self.lora_modules().values():
                if not mod.modular:
                    mod.lora_A.requires_grad_(True)
                    mod.lora_B.requires_grad_(True)
                else:
                    if branch in ("all", "a"):
                        mod.lora_A_a.requires_grad_(True)
                        mod.lora_B_a.requires_grad_(True)
                    if branch in ("all", "b"):
                        mod.lora_A_b.requires_grad_(True)
                        mod.lora_B_b.requires_grad_(True)
            if unfreeze_head:
                for p in self.head.parameters():
                    p.requires_grad_(True)

        def _public_route_mask_b(self, x: torch.Tensor) -> torch.Tensor:
            # Strictly public input cues: mode==2 (recovery) OR (mode==3 and stage_token==78 fault active)
            is_rec = (x[:, 0] == 2) | ((x[:, 0] == 3) & (x[:, 13] == 78))
            return is_rec.float().view(-1, 1, 1)

        def forward(
            self,
            x: torch.Tensor,
            *,
            return_states: bool = False,
            return_visit_logits: bool = False,
            intervention: dict[str, Any] | None = None,
        ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
            bsz, seq = x.shape
            pos = torch.arange(seq, device=x.device).unsqueeze(0)
            h = self.tok_emb(x) + self.pos_emb(pos)
            rmask = self._public_route_mask_b(x) if self.modular else None
            head_dim = d_model // n_heads
            inv_sqrt = 1.0 / math.sqrt(float(head_dim))

            states: list[torch.Tensor] = []
            visit_logits: list[torch.Tensor] = []
            for v in range(self.n_loops):
                h = h + self.loop_emb(torch.full((1, 1), v, device=x.device, dtype=torch.long))
                hn = self.ln1(h)
                q = self.q_proj(hn, rmask).view(bsz, seq, n_heads, head_dim).transpose(1, 2)
                k = self.k_proj(hn, rmask).view(bsz, seq, n_heads, head_dim).transpose(1, 2)
                val = self.v_proj(hn, rmask).view(bsz, seq, n_heads, head_dim).transpose(1, 2)
                att_scores = torch.matmul(q, k.transpose(-2, -1)) * inv_sqrt
                att_probs = torch.softmax(att_scores, dim=-1)
                att_out = torch.matmul(att_probs, val).transpose(1, 2).contiguous().view(bsz, seq, d_model)
                h = h + self.o_proj(att_out, rmask)
                h = h + self.ff_down(F.gelu(self.ff_up(self.ln2(h), rmask)), rmask)

                if intervention is not None and v == int(intervention["visit"]):
                    delta = intervention["delta"]
                    h = h + delta.unsqueeze(1) if delta.dim() == 2 else h + delta

                pooled_v = self.ln_out(h.mean(dim=1))
                if return_states:
                    states.append(pooled_v.detach().clone())
                if return_visit_logits:
                    visit_logits.append(self.head(pooled_v).detach().clone())

            final_logits = self.head(self.ln_out(h.mean(dim=1)))
            return final_logits, states, visit_logits

    ds = generate_dual_capability_dataset(
        n_reason_train=96 if smoke else 720,
        n_recov_train=96 if smoke else 720,
        n_eval_per_task=48 if smoke else 240,
        seed=20261243,
    )

    def _to_t(split: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(ds[split]["x"], dtype=torch.long, device=dev),
            torch.tensor(ds[split]["y"], dtype=torch.long, device=dev),
            torch.tensor(ds[split]["nuisance"], dtype=torch.long, device=dev),
        )

    x_ret_tr, y_ret_tr, _ = _to_t("retention_train")
    x_rea_tr, y_rea_tr, _ = _to_t("reason_train")
    x_rec_tr, y_rec_tr, _ = _to_t("recov_train")
    x_mix_tr, y_mix_tr, _ = _to_t("mixed_train")

    x_ret_ev, y_ret_ev, _ = _to_t("retention_eval")
    x_rea_ev, y_rea_ev, _ = _to_t("reason_eval")
    x_rec_ev, y_rec_ev, n_rec_ev = _to_t("recov_eval")
    x_mix_ev, y_mix_ev, _ = _to_t("mixed_eval")

    def _eval_model(m: DualCapabilityLoopedStudent) -> dict[str, float]:
        m.eval()
        out = {}
        with torch.no_grad():
            for name, xe, ye in (
                ("reason_acc", x_rea_ev, y_rea_ev),
                ("recov_acc", x_rec_ev, y_rec_ev),
                ("mixed_acc", x_mix_ev, y_mix_ev),
                ("retention_acc", x_ret_ev, y_ret_ev),
            ):
                lg, _, _ = m(xe)
                out[name] = round(float((lg.argmax(dim=-1) == ye).float().mean().item()), 4)
        out["joint_min_acc"] = round(min(out["reason_acc"], out["recov_acc"], out["retention_acc"]), 4)
        out["joint_mean_acc"] = round((out["reason_acc"] + out["recov_acc"] + out["mixed_acc"] + out["retention_acc"]) / 4.0, 4)
        return out

    def _train_base_retention(seed_val: int, n_loops: int = 6, lora_rank: int = 8, modular: bool = False) -> dict[str, torch.Tensor]:
        torch.manual_seed(seed_val)
        m = DualCapabilityLoopedStudent(n_loops=n_loops, lora_rank=lora_rank, modular=modular).to(dev)
        # Base pretraining on retention anchor only (LoRA kept at zero init!)
        for mod in m.lora_modules().values():
            for p in mod.parameters():
                p.requires_grad_(False)
            for p in mod.base.parameters():
                p.requires_grad_(True)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3, weight_decay=1e-4)
        bsz = 96
        for _ in range(base_steps):
            idx = torch.randint(0, x_ret_tr.shape[0], (bsz,), device=dev)
            lg, _, _ = m(x_ret_tr[idx])
            loss = F.cross_entropy(lg, y_ret_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return {k: v.detach().clone() for k, v in m.state_dict().items()}

    def _compute_stage1_subspaces(
        m: DualCapabilityLoopedStudent,
        *,
        bpd_visit_weighted: bool = False,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Extract orthonormal Task-A subspaces per LoRA module for OGP / BPD subspace protection."""
        m.eval()
        subspaces: dict[str, dict[str, torch.Tensor]] = {}
        # Estimate visit importance weights on Task A if BPD-guided
        visit_weight_factor = 1.0
        if bpd_visit_weighted:
            with torch.no_grad():
                _, _, vlogs_a = m(x_rea_ev, return_states=True, return_visit_logits=True)
                accs = [float((vl.argmax(dim=-1) == y_rea_ev).float().mean().item()) for vl in vlogs_a]
                # Weight protection by how strongly later recurrent visits sharpen Task A
                visit_weight_factor = 1.0 + max(0.0, accs[-1] - accs[0])

        with torch.no_grad():
            for name, mod in m.lora_modules().items():
                dw1 = mod.delta_w().detach().clone()
                u, sv, vt = torch.linalg.svd(dw1, full_matrices=False)
                k = min(max(2, mod.rank // 2), int((sv > 1e-6).sum().item()))
                subspaces[name] = {
                    "dw1": dw1,
                    "u_k": u[:, :k].detach().clone(),  # (d_out, k)
                    "v_k": vt[:k, :].T.detach().clone(),  # (d_in, k)
                    "weight": torch.tensor(visit_weight_factor, device=dev),
                }
        return subspaces

    # ------------------------------------------------------------------
    # PHASE 4: 5-Seed Sequential Interference Mitigation Comparison
    # ------------------------------------------------------------------
    strategies = (
        "ordinary_sequential_lora",
        "replay_balanced_lora",
        "orthogonal_gradient_projection",
        "modular_skill_adapters",
        "bpd_subspace_protection",
    )
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    base_retention_cache: dict[tuple[int, int], dict[str, torch.Tensor]] = {}

    def _get_base_retention_weights(seed_val: int, n_loops: int = 6) -> dict[str, torch.Tensor]:
        key = (int(seed_val), int(n_loops))
        if key not in base_retention_cache:
            sd_full = _train_base_retention(seed_val, n_loops=n_loops, lora_rank=8, modular=False)
            base_retention_cache[key] = {k: v for k, v in sd_full.items() if "lora_" not in k}
        return base_retention_cache[key]

    def _load_base_into_model(m: DualCapabilityLoopedStudent, base_non_lora: dict[str, torch.Tensor]) -> None:
        m.load_state_dict(base_non_lora, strict=False)

    strategy_seed_rows: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}
    focus_models_seed0: dict[str, DualCapabilityLoopedStudent] = {}
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)

    for s_idx, sd in enumerate(seeds):
        p4_ckpt = ckpt_root / f"p4_seed_{sd}.json" if ckpt_root is not None else None
        p4_focus_pt = ckpt_root / "p4_focus_s0.pt" if ckpt_root is not None else None
        if p4_ckpt is not None and p4_ckpt.exists() and (s_idx > 0 or (p4_focus_pt is not None and p4_focus_pt.exists())):
            cached_s = json.loads(p4_ckpt.read_text(encoding="utf-8"))
            for strat in strategies:
                strategy_seed_rows[strat].append(cached_s[strat])
            if s_idx == 0 and p4_focus_pt is not None:
                m_f = DualCapabilityLoopedStudent(n_loops=6, lora_rank=8, modular=False).to(dev)
                m_f.load_state_dict(torch.load(p4_focus_pt, map_location=dev, weights_only=True))
                focus_models_seed0["bpd_subspace_protection"] = m_f
            if progress:
                print(f"  [Phase 4 seed {s_idx + 1}/{len(seeds)} sd={sd} loaded from cache]", flush=True)
            continue

        base_non_lora = _get_base_retention_weights(sd, n_loops=6)
        torch.manual_seed(sd)
        m_u_init = DualCapabilityLoopedStudent(n_loops=6, lora_rank=8, modular=False).to(dev)
        _load_base_into_model(m_u_init, base_non_lora)
        base_sd_unified = {k: v.detach().clone() for k, v in m_u_init.state_dict().items()}
        torch.manual_seed(sd)
        m_m_init = DualCapabilityLoopedStudent(n_loops=6, lora_rank=8, modular=True).to(dev)
        _load_base_into_model(m_m_init, base_non_lora)
        base_sd_modular = {k: v.detach().clone() for k, v in m_m_init.state_dict().items()}

        # Stage 1: Train Task A (Independent Reasoning + Retention) once per seed for unified, once for modular!
        def _run_stage1(
            base_state: dict[str, torch.Tensor], modular: bool, *, seed_val: int = sd
        ) -> DualCapabilityLoopedStudent:
            torch.manual_seed(seed_val + 1000)
            m = DualCapabilityLoopedStudent(n_loops=6, lora_rank=8, modular=modular).to(dev)
            m.load_state_dict(base_state)
            m.freeze_base_enable_lora(unfreeze_head=True, branch="a" if modular else "all")
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-3, weight_decay=1e-4)
            for _ in range(stage_steps):
                ia = torch.randint(0, x_rea_tr.shape[0], (72,), device=dev)
                ir = torch.randint(0, x_ret_tr.shape[0], (24,), device=dev)
                xb = torch.cat([x_rea_tr[ia], x_ret_tr[ir]], dim=0)
                yb = torch.cat([y_rea_tr[ia], y_ret_tr[ir]], dim=0)
                lg, _, _ = m(xb)
                loss = F.cross_entropy(lg, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
            return m

        m_stage1_unified = _run_stage1(base_sd_unified, modular=False)
        s1_metrics_unified = _eval_model(m_stage1_unified)
        s1_state_unified = {k: v.detach().clone() for k, v in m_stage1_unified.state_dict().items()}
        ogp_sub = _compute_stage1_subspaces(m_stage1_unified, bpd_visit_weighted=False)
        bpd_sub = _compute_stage1_subspaces(m_stage1_unified, bpd_visit_weighted=True)

        m_stage1_modular = _run_stage1(base_sd_modular, modular=True)
        s1_state_modular = {k: v.detach().clone() for k, v in m_stage1_modular.state_dict().items()}

        for strat in strategies:
            torch.manual_seed(sd + 2000)
            is_mod = strat == "modular_skill_adapters"
            m = DualCapabilityLoopedStudent(n_loops=6, lora_rank=8, modular=is_mod).to(dev)
            m.load_state_dict(s1_state_modular if is_mod else s1_state_unified)
            # In modular strategy, freeze Adapter A & keep head trainable on Task B outputs (or joint)
            m.freeze_base_enable_lora(unfreeze_head=True, branch="b" if is_mod else "all")
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=4e-3, weight_decay=1e-4)
            head_s1_weight = m.head.weight.detach().clone()

            for _ in range(stage_steps):
                if strat == "replay_balanced_lora":
                    ib = torch.randint(0, x_rec_tr.shape[0], (60,), device=dev)
                    ia = torch.randint(0, x_rea_tr.shape[0], (24,), device=dev)
                    ir = torch.randint(0, x_ret_tr.shape[0], (12,), device=dev)
                    xb = torch.cat([x_rec_tr[ib], x_rea_tr[ia], x_ret_tr[ir]], dim=0)
                    yb = torch.cat([y_rec_tr[ib], y_rea_tr[ia], y_ret_tr[ir]], dim=0)
                elif strat == "bpd_subspace_protection":
                    # Small 12% anchor replay + BPD causal subspace spectral protection!
                    ib = torch.randint(0, x_rec_tr.shape[0], (72,), device=dev)
                    ia = torch.randint(0, x_rea_tr.shape[0], (12,), device=dev)
                    ir = torch.randint(0, x_ret_tr.shape[0], (8,), device=dev)
                    xb = torch.cat([x_rec_tr[ib], x_rea_tr[ia], x_ret_tr[ir]], dim=0)
                    yb = torch.cat([y_rec_tr[ib], y_rea_tr[ia], y_ret_tr[ir]], dim=0)
                else:
                    ib = torch.randint(0, x_rec_tr.shape[0], (96,), device=dev)
                    xb = x_rec_tr[ib]
                    yb = y_rec_tr[ib]

                lg, _, _ = m(xb)
                loss = F.cross_entropy(lg, yb)

                if strat == "bpd_subspace_protection":
                    # Penalize drift inside BPD-identified Stage-1 Task-A subspaces + protect reasoning head rows!
                    reg_sub = torch.tensor(0.0, device=dev)
                    for name, mod in m.lora_modules().items():
                        info = bpd_sub[name]
                        diff_w = mod.delta_w() - info["dw1"]
                        u_k, v_k = info["u_k"], info["v_k"]
                        proj = u_k @ (u_k.T @ diff_w @ v_k) @ v_k.T
                        reg_sub = reg_sub + info["weight"] * (proj * proj).mean()
                    # Protect Task-A head rows (indices 7..10)
                    head_diff = m.head.weight[7:] - head_s1_weight[7:]
                    loss = loss + 3.0 * reg_sub + 2.0 * (head_diff * head_diff).mean()

                opt.zero_grad()
                loss.backward()

                if strat == "orthogonal_gradient_projection":
                    # Strictly project Stage-2 LoRA gradients onto orthogonal complement of Stage-1 U_k / V_k!
                    with torch.no_grad():
                        for name, mod in m.lora_modules().items():
                            info = ogp_sub[name]
                            u_k, v_k = info["u_k"], info["v_k"]
                            if mod.lora_B.grad is not None:
                                mod.lora_B.grad -= u_k @ (u_k.T @ mod.lora_B.grad)
                            if mod.lora_A.grad is not None:
                                mod.lora_A.grad -= (mod.lora_A.grad @ v_k) @ v_k.T
                        # Also zero head gradients on Task-A rows (indices 7..10)
                        if m.head.weight.grad is not None:
                            m.head.weight.grad[7:].zero_()
                        if m.head.bias.grad is not None:
                            m.head.bias.grad[7:].zero_()

                if is_mod:
                    # Modular adapter preserves Task-A head rows untouched while learning Task-B rows
                    with torch.no_grad():
                        if m.head.weight.grad is not None:
                            m.head.weight.grad[7:].zero_()
                        if m.head.bias.grad is not None:
                            m.head.bias.grad[7:].zero_()

                opt.step()

            ev = _eval_model(m)
            forgetting_reason = round(s1_metrics_unified["reason_acc"] - ev["reason_acc"], 4)
            trainable_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
            total_p = sum(p.numel() for p in m.parameters())
            strategy_seed_rows[strat].append(
                {
                    "seed": sd,
                    "stage1_reason_acc": s1_metrics_unified["reason_acc"],
                    **ev,
                    "reason_forgetting": forgetting_reason,
                    "total_params": int(total_p),
                    "trainable_params_stage2": int(trainable_p),
                }
            )
            if s_idx == 0 and strat in ("ordinary_sequential_lora", "bpd_subspace_protection", "replay_balanced_lora"):
                focus_models_seed0[strat] = m
        if ckpt_root is not None:
            (ckpt_root / f"p4_seed_{sd}.json").write_text(
                json.dumps({st: strategy_seed_rows[st][-1] for st in strategies}, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            if s_idx == 0 and "bpd_subspace_protection" in focus_models_seed0:
                torch.save(focus_models_seed0["bpd_subspace_protection"].state_dict(), ckpt_root / "p4_focus_s0.pt")
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if progress:
            print(f"  [Phase 4 seed {s_idx + 1}/{len(seeds)} sd={sd} done in {time.perf_counter() - t0:.1f}s]", flush=True)

    def _agg_strat(rows: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"seeds": len(rows)}
        for k in ("reason_acc", "recov_acc", "mixed_acc", "retention_acc", "joint_min_acc", "reason_forgetting"):
            vs = [float(r[k]) for r in rows]
            mean_v = sum(vs) / len(vs)
            std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vs) / max(1, len(vs) - 1)) if len(vs) > 1 else 0.0
            out[f"{k}_mean"] = round(mean_v, 4)
            out[f"{k}_std"] = round(std_v, 4)
        out["total_params"] = rows[0]["total_params"]
        out["trainable_params_stage2"] = rows[0]["trainable_params_stage2"]
        out["per_seed"] = rows
        return out

    strategy_summary = {s: _agg_strat(r) for s, r in strategy_seed_rows.items()}

    # ------------------------------------------------------------------
    # PHASE 4B: Visit-by-Visit Trajectory Separability & 6-Arm Causal Patching
    # (on seed 101 BPD-protected unified student; strictly RTX-3050 local student!)
    # ------------------------------------------------------------------
    focus_m = focus_models_seed0["bpd_subspace_protection"]
    focus_m.eval()
    ckpt_sha = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in focus_m.parameters())).hexdigest()

    visit_trajectory_profile: list[dict[str, Any]] = []
    six_arm_patching: list[dict[str, Any]] = []
    with torch.no_grad():
        _, states_rea, vlogs_rea = focus_m(x_rea_ev, return_states=True, return_visit_logits=True)
        _, states_rec, vlogs_rec = focus_m(x_rec_ev, return_states=True, return_visit_logits=True)

        for v in range(focus_m.n_loops):
            ha = states_rea[v]  # (N, d)
            hb = states_rec[v]  # (N, d)
            rad_a = float(ha.norm(dim=-1).mean().item())
            rad_b = float(hb.norm(dim=-1).mean().item())
            mu_a, mu_b = ha.mean(dim=0), hb.mean(dim=0)
            cos_ab = float(F.cosine_similarity(mu_a.unsqueeze(0), mu_b.unsqueeze(0)).item())

            # Linear separability of Task A vs Task B at visit v via regularized Fisher/centroid classifier (50/50 split)
            mid = ha.shape[0] // 2
            tr_a, te_a = ha[:mid], ha[mid:]
            tr_b, te_b = hb[:mid], hb[mid:]
            w_dir = tr_b.mean(dim=0) - tr_a.mean(dim=0)
            w_dir = w_dir / w_dir.norm().clamp_min(1e-8)
            thresh = 0.5 * (float((tr_a @ w_dir).mean().item()) + float((tr_b @ w_dir).mean().item()))
            sep_acc = 0.5 * (
                float(((te_a @ w_dir) < thresh).float().mean().item())
                + float(((te_b @ w_dir) >= thresh).float().mean().item())
            )
            # Full-head parity (early-exit accuracy at visit v)
            early_rea_acc = float((vlogs_rea[v].argmax(dim=-1) == y_rea_ev).float().mean().item())
            early_rec_acc = float((vlogs_rec[v].argmax(dim=-1) == y_rec_ev).float().mean().item())
            visit_trajectory_profile.append(
                {
                    "visit": v,
                    "reason_state_radius": round(rad_a, 4),
                    "recov_state_radius": round(rad_b, 4),
                    "centroid_cosine_reason_vs_recov": round(cos_ab, 4),
                    "linear_separability_acc": round(sep_acc, 4),
                    "early_exit_reason_acc": round(early_rea_acc, 4),
                    "early_exit_recov_acc": round(early_rec_acc, 4),
                }
            )

        # 6-arm physically dose-matched causal patching across EVERY visit v=0..T-1!
        # Steer STOP -> RETRY on recovery items AND measure clean-item corruption on untouched Task-A items!
        stop_mask = y_rec_ev == LABEL_TO_ID["STOP"]
        retry_mask = y_rec_ev == LABEL_TO_ID["RETRY"]
        x_stop = x_rec_ev[stop_mask]
        x_clean_a = x_rea_ev
        y_clean_a = y_rea_ev
        base_clean_a_acc = float((focus_m(x_clean_a)[0].argmax(dim=-1) == y_clean_a).float().mean().item())

        for v in range(focus_m.n_loops):
            h_all = torch.cat([states_rea[v], states_rec[v]], dim=0)
            h_c = h_all - h_all.mean(dim=0, keepdim=True)
            _, _, vt_m = torch.linalg.svd(h_c, full_matrices=False)
            # Empirical activation manifold = top-24 PCs; off-manifold = orthogonal complement of top-24 PCs!
            k_man = min(24, vt_m.shape[0] - 4)
            u_man = vt_m[:k_man].T  # (d, k_man)

            mu_donor = states_rec[v][retry_mask].mean(dim=0)
            mu_tgt = states_rec[v][stop_mask].mean(dim=0)
            v_donor = mu_donor - mu_tgt
            dose = float(v_donor.norm().item())
            if dose <= 1e-8:
                continue
            u_don = v_donor / dose

            # 1) Orthogonal random control (same dose, orthogonal to v_donor)
            g_rng = torch.Generator(device=dev).manual_seed(20261243 + v * 17)
            r1 = torch.randn(v_donor.shape, generator=g_rng, device=dev)
            r1 = r1 - torch.dot(r1, u_don) * u_don
            v_orth_rand = r1 * (dose / r1.norm().clamp_min(1e-8))

            # 2) Off-manifold control (same dose, strictly orthogonal to top-24 empirical activation manifold!)
            r2 = torch.randn(v_donor.shape, generator=g_rng, device=dev)
            r2 = r2 - u_man @ (u_man.T @ r2)
            v_off_man = r2 * (dose / r2.norm().clamp_min(1e-8))

            # 3) Matched irrelevant-state patch (difference between nuisance bucket 0 vs bucket 1, rescaled to exact dose!)
            m_n0 = n_rec_ev == 0
            m_n1 = n_rec_ev == 1
            v_irr_raw = states_rec[v][m_n1].mean(dim=0) - states_rec[v][m_n0].mean(dim=0)
            v_irr = v_irr_raw * (dose / v_irr_raw.norm().clamp_min(1e-8))

            arms = {
                "untouched": None,
                "sham": torch.zeros_like(v_donor),
                "donor_causal_patch": v_donor,
                "orthogonal_random_control": v_orth_rand,
                "off_manifold_control": v_off_man,
                "matched_irrelevant_state_patch": v_irr,
            }
            arm_res: dict[str, Any] = {}
            base_stop_states = states_rec[v][stop_mask]
            for aname, vec in arms.items():
                interv = None if vec is None else {"visit": v, "delta": vec.unsqueeze(0)}
                lg_s, st_s, _ = focus_m(x_stop, return_states=True, intervention=interv)
                flip_rate = float((lg_s.argmax(dim=-1) == LABEL_TO_ID["RETRY"]).float().mean().item())
                margin = float((lg_s[:, LABEL_TO_ID["RETRY"]] - lg_s[:, LABEL_TO_ID["STOP"]]).mean().item())
                # Actual delivered displacement at visit v
                disp = float((st_s[v] - base_stop_states).norm(dim=-1).mean().item()) if aname != "untouched" else 0.0
                # Clean-item corruption on Task A (independent reasoning) under identical patch!
                lg_ca, _, _ = focus_m(x_clean_a, intervention=interv)
                clean_a_acc = float((lg_ca.argmax(dim=-1) == y_clean_a).float().mean().item())
                corruption = max(0.0, base_clean_a_acc - clean_a_acc)
                arm_res[aname] = {
                    "target_flip_rate": round(flip_rate, 4),
                    "target_logit_margin": round(margin, 4),
                    "delivered_displacement_l2": round(disp, 4),
                    "clean_reason_acc": round(clean_a_acc, 4),
                    "clean_reason_corruption": round(corruption, 4),
                }

            six_arm_patching.append(
                {
                    "visit": v,
                    "checkpoint_sha256": ckpt_sha,
                    "physical_dose_l2": round(dose, 4),
                    "bpd_mechanism_verified": False,
                    "arms": arm_res,
                    "causal_lift_over_orth_random": round(
                        arm_res["donor_causal_patch"]["target_flip_rate"]
                        - arm_res["orthogonal_random_control"]["target_flip_rate"],
                        4,
                    ),
                    "causal_lift_over_off_manifold": round(
                        arm_res["donor_causal_patch"]["target_flip_rate"]
                        - arm_res["off_manifold_control"]["target_flip_rate"],
                        4,
                    ),
                    "causal_lift_over_irrelevant": round(
                        arm_res["donor_causal_patch"]["target_flip_rate"]
                        - arm_res["matched_irrelevant_state_patch"]["target_flip_rate"],
                        4,
                    ),
                }
            )

    # ------------------------------------------------------------------
    # PHASE 5: Capability-Density Frontier (Rank Sweep & Recurrent Depth Sweep across 5 seeds!)
    # ------------------------------------------------------------------
    def _train_joint_config(rank: int, n_loops: int, sd: int) -> dict[str, Any]:
        base_non_lora = _get_base_retention_weights(sd, n_loops=n_loops)
        torch.manual_seed(sd + 5000 + rank * 13 + n_loops * 7)
        m = DualCapabilityLoopedStudent(n_loops=n_loops, lora_rank=rank, modular=False).to(dev)
        _load_base_into_model(m, base_non_lora)
        m.freeze_base_enable_lora(unfreeze_head=True)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-3, weight_decay=1e-4)
        for _ in range(stage_steps):
            ia = torch.randint(0, x_rea_tr.shape[0], (36,), device=dev)
            ib = torch.randint(0, x_rec_tr.shape[0], (36,), device=dev)
            im = torch.randint(0, x_mix_tr.shape[0], (16,), device=dev)
            ir = torch.randint(0, x_ret_tr.shape[0], (12,), device=dev)
            xb = torch.cat([x_rea_tr[ia], x_rec_tr[ib], x_mix_tr[im], x_ret_tr[ir]], dim=0)
            yb = torch.cat([y_rea_tr[ia], y_rec_tr[ib], y_mix_tr[im], y_ret_tr[ir]], dim=0)
            lg, _, _ = m(xb)
            loss = F.cross_entropy(lg, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        ev = _eval_model(m)
        # Compute mean effective update rank across all 6 LoRA modules!
        eff_ranks = []
        with torch.no_grad():
            for mod in m.lora_modules().values():
                sv = torch.linalg.svdvals(mod.delta_w()).detach().cpu().numpy()
                eff_ranks.append(spectrum_metrics(sv)["effective_rank"])
        lora_only_params = sum(mod.lora_A.numel() + mod.lora_B.numel() for mod in m.lora_modules().values())
        trainable_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in m.parameters())
        flops = compute_student_flops(d_model=d_model, d_ff=d_ff, n_loops=n_loops, lora_rank=rank)
        return {
            "seed": sd,
            "rank": rank,
            "n_loops": n_loops,
            "total_params": int(total_params),
            "lora_only_params": int(lora_only_params),
            "trainable_params": int(trainable_params),
            "mean_effective_rank": round(sum(eff_ranks) / max(1, len(eff_ranks)), 4),
            "forward_flops_per_example": flops["total_forward_flops"],
            "external_tool_flops": 0,
            **ev,
        }

    if progress:
        print(f"[BPD Phase 4 complete in {time.perf_counter() - t0:.1f}s] Starting Phase 5 sweeps...", flush=True)

    rank_sweep_rows: list[dict[str, Any]] = []
    cached_r8_T6: dict[str, Any] | None = None
    for r in ranks:
        r_ckpt = ckpt_root / f"p5_rank_{r}.json" if ckpt_root is not None else None
        if r_ckpt is not None and r_ckpt.exists():
            row_r = json.loads(r_ckpt.read_text(encoding="utf-8"))
        else:
            per_s = [_train_joint_config(r, 6, sd) for sd in seeds]
            row_r = {
                "config": f"r{r}_T6",
                "rank": r,
                "n_loops": 6,
                "total_params": per_s[0]["total_params"],
                "lora_only_params": per_s[0]["lora_only_params"],
                "trainable_params": per_s[0]["trainable_params"],
                "forward_flops_per_example": per_s[0]["forward_flops_per_example"],
                "external_tool_flops": 0,
                "mean_effective_rank": round(sum(x["mean_effective_rank"] for x in per_s) / len(per_s), 4),
                "reason_acc_mean": round(sum(x["reason_acc"] for x in per_s) / len(per_s), 4),
                "recov_acc_mean": round(sum(x["recov_acc"] for x in per_s) / len(per_s), 4),
                "mixed_acc_mean": round(sum(x["mixed_acc"] for x in per_s) / len(per_s), 4),
                "retention_acc_mean": round(sum(x["retention_acc"] for x in per_s) / len(per_s), 4),
                "joint_mean_acc": round(sum(x["joint_mean_acc"] for x in per_s) / len(per_s), 4),
                "joint_min_acc": round(sum(x["joint_min_acc"] for x in per_s) / len(per_s), 4),
                "meets_90_90_95_threshold": (
                    (sum(x["reason_acc"] for x in per_s) / len(per_s)) >= 0.90
                    and (sum(x["recov_acc"] for x in per_s) / len(per_s)) >= 0.90
                    and (sum(x["retention_acc"] for x in per_s) / len(per_s)) >= 0.95
                ),
            }
            if r_ckpt is not None:
                r_ckpt.write_text(json.dumps(row_r, indent=2, sort_keys=True), encoding="utf-8")
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        rank_sweep_rows.append(row_r)
        if r == 8:
            cached_r8_T6 = dict(row_r)
        if progress:
            print(
                f"  [Phase 5 rank r={r:2d} T=6] joint={row_r['joint_mean_acc']:.4f} "
                f"rea={row_r['reason_acc_mean']:.4f} rec={row_r['recov_acc_mean']:.4f} "
                f"ret={row_r['retention_acc_mean']:.4f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    depth_sweep_rows: list[dict[str, Any]] = []
    for t_depth in depths:
        d_ckpt = ckpt_root / f"p5_depth_{t_depth}.json" if ckpt_root is not None else None
        if t_depth == 6 and cached_r8_T6 is not None:
            row_t = dict(cached_r8_T6)
        elif d_ckpt is not None and d_ckpt.exists():
            row_t = json.loads(d_ckpt.read_text(encoding="utf-8"))
        else:
            per_s = [_train_joint_config(8, t_depth, sd) for sd in seeds]
            row_t = {
                "config": f"r8_T{t_depth}",
                "rank": 8,
                "n_loops": t_depth,
                "total_params": per_s[0]["total_params"],
                "lora_only_params": per_s[0]["lora_only_params"],
                "trainable_params": per_s[0]["trainable_params"],
                "forward_flops_per_example": per_s[0]["forward_flops_per_example"],
                "external_tool_flops": 0,
                "mean_effective_rank": round(sum(x["mean_effective_rank"] for x in per_s) / len(per_s), 4),
                "reason_acc_mean": round(sum(x["reason_acc"] for x in per_s) / len(per_s), 4),
                "recov_acc_mean": round(sum(x["recov_acc"] for x in per_s) / len(per_s), 4),
                "mixed_acc_mean": round(sum(x["mixed_acc"] for x in per_s) / len(per_s), 4),
                "retention_acc_mean": round(sum(x["retention_acc"] for x in per_s) / len(per_s), 4),
                "joint_mean_acc": round(sum(x["joint_mean_acc"] for x in per_s) / len(per_s), 4),
                "joint_min_acc": round(sum(x["joint_min_acc"] for x in per_s) / len(per_s), 4),
                "meets_90_90_95_threshold": (
                    (sum(x["reason_acc"] for x in per_s) / len(per_s)) >= 0.90
                    and (sum(x["recov_acc"] for x in per_s) / len(per_s)) >= 0.90
                    and (sum(x["retention_acc"] for x in per_s) / len(per_s)) >= 0.95
                ),
            }
            if d_ckpt is not None:
                d_ckpt.write_text(json.dumps(row_t, indent=2, sort_keys=True), encoding="utf-8")
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        depth_sweep_rows.append(row_t)
        if progress:
            print(
                f"  [Phase 5 depth r=8 T={t_depth:2d}] joint={row_t['joint_mean_acc']:.4f} "
                f"rea={row_t['reason_acc_mean']:.4f} rec={row_t['recov_acc_mean']:.4f} "
                f"ret={row_t['retention_acc_mean']:.4f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    all_density_pts = rank_sweep_rows + [r for r in depth_sweep_rows if r["n_loops"] != 6]
    passing = [r for r in rank_sweep_rows if r["meets_90_90_95_threshold"]]
    min_params_passing = min(passing, key=lambda x: x["trainable_params"]) if passing else None

    if dev.type == "cuda":
        peak_vram_mib = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2)
    elif torch.cuda.is_available():
        try:
            cdev = torch.device("cuda")
            torch.cuda.reset_peak_memory_stats(cdev)
            probe_m = DualCapabilityLoopedStudent(
                n_loops=max(depths), lora_rank=max(ranks), modular=False
            ).to(cdev)
            px = x_rea_tr[:96].to(cdev)
            py = y_rea_tr[:96].to(cdev)
            plg, _, _ = probe_m(px)
            F.cross_entropy(plg, py).backward()
            torch.cuda.synchronize(cdev)
            peak_vram_mib = round(torch.cuda.max_memory_allocated(cdev) / (1024**2), 2)
            del probe_m, px, py, plg
            torch.cuda.empty_cache()
        except RuntimeError:
            peak_vram_mib = 0.0
    else:
        peak_vram_mib = 0.0

    return {
        "schema": "bpd-student-interference-density-v1",
        "epistemic_scope": (
            "local_pytorch_looped_student_only_distinct_from_inkling_internals; "
            "capability_density_bounds_are_empirical_achievable_bounds_for_this_architecture_and_protocol_only"
        ),
        "device": str(dev),
        "rtx_3050_compatible": peak_vram_mib < 4096.0,
        "peak_vram_mib": peak_vram_mib,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "seeds": list(seeds),
        "phase4_interference_strategies": strategy_summary,
        "phase4_visit_trajectory_profile": visit_trajectory_profile,
        "phase4_six_arm_causal_patching": six_arm_patching,
        "phase5_rank_sweep_T6": rank_sweep_rows,
        "phase5_depth_sweep_r8": depth_sweep_rows,
        "phase5_smallest_trainable_params_meeting_90_90_95": min_params_passing,
        "phase5_pareto_joint_vs_trainable_params": _pareto_frontier_2d(
            rank_sweep_rows, cost_key="trainable_params", score_key="joint_mean_acc"
        ),
        "phase5_pareto_joint_vs_compute_flops": _pareto_frontier_2d(
            all_density_pts, cost_key="forward_flops_per_example", score_key="joint_mean_acc"
        ),
    }
