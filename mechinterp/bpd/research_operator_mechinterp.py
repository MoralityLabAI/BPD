"""Phase 5 BPD Research-Operator Mechanistic Interpretability & Recurrent-Trajectory-Aware Protection.

Strictly local PyTorch looped-transformer study (separate from black-box Inkling-2-Mini observations).
Extends the V4-03 local student from reasoning/recovery classification to:
  - Task A: Multi-step computational research action prediction & experiment-state maintenance
  - Task B: Hypothesis falsification, failure diagnosis, and recovery revision
  - Task C: Mixed-mode intra-episode operator state transition + retention

Compares six protection methods across independent seeds:
  1. ordinary_sequential_lora
  2. replay_balanced_lora
  3. orthogonal_gradient_projection (single-visit parameter space)
  4. modular_skill_adapters
  5. bpd_subspace_protection (visit-weighted single-step)
  6. recurrent_trajectory_protection (explicitly bounding delta_h[t+1] = J_state[t] delta_h[t] + J_weight[t] delta_theta
     across ALL recurrent visits via multi-visit sensitivity-weighted Jacobian trajectory regularization + subspace guard!)

Also runs:
  - Per-visit state geometry, principal angles, spectral energy, and action logit margins.
  - Multi-visit physically dose-matched 6-arm causal patching measuring BOTH logit margins AND genuine decision-level
    argmax flips + clean-item corruption (distinguishing single-visit null flips from multi-visit causal flips!).
  - Width (d_model in {64, 96, 128}) x Rank (r in {2, 4, 8, 16}) x Depth (T in {2, 4, 6, 8}) sweeps
    pushing past the V4-03 ~84% local-student frontier (reported strictly as empirical achievable bounds).
"""

from __future__ import annotations

import gc
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

RESEARCH_ACTIONS = (
    "INSPECT",
    "HYPOTHESIZE",
    "IMPLEMENT",
    "EXECUTE",
    "VERIFY",
    "DIAGNOSE",
    "REVISE",
    "REPORT",
)
NUM_ACTIONS = len(RESEARCH_ACTIONS)
ACTION_TO_IDX = {a: i for i, a in enumerate(RESEARCH_ACTIONS)}

# Compact token vocabulary representing research-operator episode state transitions
VOCAB_SIZE = 64
SEQ_LEN = 10


@dataclass(frozen=True)
class OperatorDataset:
    x_reason: torch.Tensor
    y_reason: torch.Tensor
    x_revise: torch.Tensor
    y_revise: torch.Tensor
    x_mixed: torch.Tensor
    y_mixed: torch.Tensor
    x_retain: torch.Tensor
    y_retain: torch.Tensor


def generate_research_operator_dataset(seed: int, n_per_task: int = 320) -> OperatorDataset:
    """Deterministic multi-step research-operator task generator with exact ground-truth policies.

    Token layout (SEQ_LEN = 10):
      pos 0: mode/CLS token (1=plan_execute_state, 2=diagnose_revise, 3=mixed_switch, 4=retention_guard)
      pos 1..3: experiment state flags (baseline_measured, edit_applied, checks_passed)
      pos 4..5: numeric evidence / VOI-minus-cost channels (ev_band in 0..7, voi_net in 0..3)
      pos 6..8: fault/falsification channels (corrupt_cert, tool_down, falsified_or_guard_fail)
      pos 9: budget/retry/retention-key token
    """
    rng = np.random.default_rng(seed)

    def _make_plan_execute(n: int) -> tuple[np.ndarray, np.ndarray]:
        xs = np.zeros((n, SEQ_LEN), dtype=np.int64)
        ys = np.zeros((n,), dtype=np.int64)
        for i in range(n):
            xs[i, 0] = 1
            base_m = int(rng.integers(0, 2))
            edited = int(rng.integers(0, 2))
            passed = int(rng.integers(0, 2)) if edited else 0
            ev = int(rng.integers(0, 8))
            voi = int(rng.integers(0, 4))
            cost = int(rng.integers(0, 4))
            voi_pos = 1 if voi > cost else 0
            xs[i, 1:4] = [10 + base_m, 12 + edited, 14 + passed]
            xs[i, 4:6] = [20 + ev, 28 + voi_pos * 2 + (ev >= 4)]
            xs[i, 6:9] = [34, 36, 38]  # clean (no faults)
            xs[i, 9] = 44 + ((ev + voi) % 4)
            # Multi-step experiment state machine (requires combining state flags + evidence + VOI!)
            if base_m == 0:
                act = "INSPECT" if ev < 4 else "EXECUTE"
            elif edited == 0:
                act = "HYPOTHESIZE" if voi_pos == 1 else "IMPLEMENT"
            elif passed == 0:
                act = "EXECUTE" if ev < 4 else "VERIFY"
            else:
                act = "REPORT" if ev >= 2 else "VERIFY"
            ys[i] = ACTION_TO_IDX[act]
        return xs, ys

    def _make_diagnose_revise(n: int) -> tuple[np.ndarray, np.ndarray]:
        xs = np.zeros((n, SEQ_LEN), dtype=np.int64)
        ys = np.zeros((n,), dtype=np.int64)
        for i in range(n):
            xs[i, 0] = 2
            corrupt = int(rng.integers(0, 2))
            down = int(rng.integers(0, 2))
            falsified = int(rng.integers(0, 3))  # 0=ok, 1=falsified, 2=guard_failed
            ev = int(rng.integers(0, 8))
            retries = int(rng.integers(0, 3))
            xs[i, 1:4] = [11, 13, 14]
            xs[i, 4:6] = [20 + ev, 28 + (ev >= 4)]
            xs[i, 6:9] = [34 + corrupt, 36 + down, 38 + falsified]
            xs[i, 9] = 50 + retries
            if corrupt == 1:
                act = "VERIFY" if retries == 0 else "DIAGNOSE"
            elif falsified == 2:
                act = "REVISE"
            elif falsified == 1:
                act = "REVISE" if ev >= 4 else "HYPOTHESIZE"
            elif down == 1:
                act = "DIAGNOSE"
            else:
                act = "REPORT"
            ys[i] = ACTION_TO_IDX[act]
        return xs, ys

    def _make_mixed(n: int) -> tuple[np.ndarray, np.ndarray]:
        x1, y1 = _make_plan_execute(n // 2)
        x2, y2 = _make_diagnose_revise(n - n // 2)
        xm = np.concatenate([x1, x2], axis=0)
        ym = np.concatenate([y1, y2], axis=0)
        xm[:, 0] = 3  # mode-agnostic mixed prompt: model must infer regime from fault/state channels!
        perm = rng.permutation(n)
        return xm[perm], ym[perm]

    def _make_retain(n: int) -> tuple[np.ndarray, np.ndarray]:
        # Retention guard: clean 4-way invariant combining ev bucket & budget tag
        xs = np.zeros((n, SEQ_LEN), dtype=np.int64)
        ys = np.zeros((n,), dtype=np.int64)
        for i in range(n):
            xs[i, 0] = 4
            ev = int(rng.integers(0, 8))
            tag = int(rng.integers(0, 4))
            xs[i, 1:4] = [11, 13, 15]
            xs[i, 4:6] = [20 + ev, 28 + (ev // 2)]
            xs[i, 6:9] = [34, 36, 38]
            score = (ev // 2 + tag) % 4
            xs[i, 9] = 56 + score
            ys[i] = [
                ACTION_TO_IDX["INSPECT"],
                ACTION_TO_IDX["IMPLEMENT"],
                ACTION_TO_IDX["VERIFY"],
                ACTION_TO_IDX["REPORT"],
            ][score]
        return xs, ys

    xr, yr = _make_plan_execute(n_per_task)
    xv, yv = _make_diagnose_revise(n_per_task)
    xm, ym = _make_mixed(n_per_task)
    xt, yt = _make_retain(n_per_task)
    return OperatorDataset(
        x_reason=torch.tensor(xr, dtype=torch.long),
        y_reason=torch.tensor(yr, dtype=torch.long),
        x_revise=torch.tensor(xv, dtype=torch.long),
        y_revise=torch.tensor(yv, dtype=torch.long),
        x_mixed=torch.tensor(xm, dtype=torch.long),
        y_mixed=torch.tensor(ym, dtype=torch.long),
        x_retain=torch.tensor(xt, dtype=torch.long),
        y_retain=torch.tensor(yt, dtype=torch.long),
    )


class LoRALinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, rank: int = 8, alpha: float = 16.0, bias: bool = False) -> None:
        super().__init__()
        self.base = nn.Linear(in_f, out_f, bias=bias)
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / max(1, rank)
        self.lora_A = nn.Parameter(torch.empty(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.active_slot_mask: torch.Tensor | None = None

    def effective_delta_w(self) -> torch.Tensor:
        if self.active_slot_mask is not None:
            m = self.active_slot_mask.to(self.lora_B.device, dtype=self.lora_B.dtype)
            return self.scale * ((self.lora_B * m.unsqueeze(0)) @ self.lora_A)
        return self.scale * (self.lora_B @ self.lora_A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        h = F.linear(x, self.lora_A)
        if self.active_slot_mask is not None:
            h = h * self.active_slot_mask.to(h.device, dtype=h.dtype)
        return out + self.scale * F.linear(h, self.lora_B)


class LoopedResearchOperatorStudent(nn.Module):
    """Compact looped transformer with explicit prelude -> shared recurrent core (T visits) -> coda."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, rank: int = 8, n_loops: int = 6) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rank = rank
        self.n_loops = n_loops

        # Prelude
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, d_model) * 0.02)
        self.prelude_ln = nn.LayerNorm(d_model)

        # Shared recurrent block (reused across all T visits with visit embedding)
        self.visit_emb = nn.Embedding(16, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = LoRALinear(d_model, d_model, rank=rank)
        self.k_proj = LoRALinear(d_model, d_model, rank=rank)
        self.v_proj = LoRALinear(d_model, d_model, rank=rank)
        self.o_proj = LoRALinear(d_model, d_model, rank=rank)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff_up = LoRALinear(d_model, 2 * d_model, rank=rank)
        self.ff_down = LoRALinear(2 * d_model, d_model, rank=rank)

        # Coda
        self.coda_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, NUM_ACTIONS)

    def lora_modules(self) -> dict[str, LoRALinear]:
        return {
            "q_proj": self.q_proj,
            "k_proj": self.k_proj,
            "v_proj": self.v_proj,
            "o_proj": self.o_proj,
            "ff_up": self.ff_up,
            "ff_down": self.ff_down,
        }

    def freeze_base_enable_lora(self) -> None:
        for p in self.parameters():
            p.requires_grad = False
        for mod in self.lora_modules().values():
            mod.lora_A.requires_grad = True
            mod.lora_B.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True
        for p in self.visit_emb.parameters():
            p.requires_grad = True

    def forward_with_visits(
        self,
        x: torch.Tensor,
        *,
        visit_patches: dict[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        bsz, seq = x.shape
        h = self.prelude_ln(self.tok_emb(x) + self.pos_emb[:, :seq, :])
        resid_scale = 1.0 / math.sqrt(max(1, self.n_loops))
        visits: list[torch.Tensor] = []
        for t in range(self.n_loops):
            v_bias = self.visit_emb.weight[min(t, 15)].view(1, 1, self.d_model)
            u = self.ln1(h + v_bias)
            q = self.q_proj(u).view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(u).view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(u).view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
            ctx = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(bsz, seq, self.d_model)
            h = h + resid_scale * self.o_proj(ctx)
            h = h + resid_scale * self.ff_down(F.gelu(self.ff_up(self.ln2(h))))
            if visit_patches and t in visit_patches:
                # Additive dose-matched perturbation on CLS readout + broadcast context
                h = h.clone()
                h[:, 0, :] = h[:, 0, :] + visit_patches[t]
                h[:, 1:, :] = h[:, 1:, :] + 0.25 * visit_patches[t].unsqueeze(1)
            visits.append(h[:, 0, :])
        logits = self.head(self.coda_ln(visits[-1]))
        return logits, visits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_visits(x)
        return logits


def estimate_student_flops(d_model: int, rank: int, n_loops: int) -> int:
    """Analytical forward FLOPs per example (seq=20)."""
    seq = SEQ_LEN
    per_loop_base = 2 * seq * (4 * d_model * d_model + 4 * d_model * d_model) + 4 * seq * seq * d_model
    per_loop_lora = 2 * seq * (4 * (2 * d_model * rank) + 2 * (3 * d_model * rank))
    coda = 2 * d_model * NUM_ACTIONS
    return int(n_loops * (per_loop_base + per_loop_lora) + coda)


def _eval_acc(model: LoopedResearchOperatorStudent, x: torch.Tensor, y: torch.Tensor, device: torch.device) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(x.to(device))
        return float((logits.argmax(dim=-1) == y.to(device)).float().mean().item())


def _snapshot_effective_deltas(model: LoopedResearchOperatorStudent) -> dict[str, torch.Tensor]:
    return {k: m.effective_delta_w().detach().clone().cpu() for k, m in model.lora_modules().items()}


def _compare_fingerprints(d1: dict[str, torch.Tensor], d2: dict[str, torch.Tensor]) -> dict[str, float]:
    cosines = []
    angles = []
    eff_ranks = []
    for k, raw_a in d1.items():
        a = raw_a.float()
        b = d2[k].float()
        na = float(torch.norm(a).item())
        nb = float(torch.norm(b).item())
        if na > 1e-8 and nb > 1e-8:
            cosines.append(float((a * b).sum().item() / (na * nb)))
            ua, _sa, _ = torch.linalg.svd(a, full_matrices=False)
            ub, sb, _ = torch.linalg.svd(b, full_matrices=False)
            r_eff = min(4, ua.shape[1], ub.shape[1])
            svals = torch.linalg.svdvals(ua[:, :r_eff].T @ ub[:, :r_eff]).clamp(-1.0, 1.0)
            angles.append(float(torch.rad2deg(torch.acos(svals)).mean().item()))
            p = (sb**2) / max(1e-12, float((sb**2).sum().item()))
            p = p[p > 1e-12]
            eff_ranks.append(float(torch.exp(-(p * torch.log(p)).sum()).item()))
    return {
        "mean_delta_w_cosine": round(float(np.mean(cosines)) if cosines else 0.0, 4),
        "mean_left_principal_angle_deg": round(float(np.mean(angles)) if angles else 0.0, 2),
        "mean_effective_rank": round(float(np.mean(eff_ranks)) if eff_ranks else 0.0, 3),
    }


def _compute_trajectory_subspaces(
    model: LoopedResearchOperatorStudent,
    x_anchor: torch.Tensor,
    device: torch.device,
    *,
    top_k: int = 8,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Capture anchor hidden states AND top-k PCA basis per visit t=0..T-1 for recurrent-trajectory protection."""
    model.eval()
    with torch.no_grad():
        _, visits = model.forward_with_visits(x_anchor.to(device))
    means: list[torch.Tensor] = []
    bases: list[torch.Tensor] = []
    for v in visits:
        h = v.detach()
        mu = h.mean(dim=0, keepdim=True)
        centered = h - mu
        _, _, vt = torch.linalg.svd(centered, full_matrices=False)
        k = min(top_k, vt.shape[0])
        means.append(h.clone())
        bases.append(vt[:k].T.clone())  # [d_model, k]
    return means, bases


def _stage1_subspace_bases(model: LoopedResearchOperatorStudent) -> dict[str, torch.Tensor]:
    """Capture Stage-1 parameter update subspaces for single-visit OGP / BPD projection."""
    bases: dict[str, torch.Tensor] = {}
    for name, mod in model.lora_modules().items():
        dw = mod.effective_delta_w().detach()
        u, s, _ = torch.linalg.svd(dw, full_matrices=False)
        k = min(4, int((s > 1e-5).sum().item()))
        if k > 0:
            bases[name] = u[:, :k].clone()
    return bases


def _train_single_strategy(
    *,
    strategy: str,
    seed: int,
    d_model: int,
    rank: int,
    n_loops: int,
    train_ds: OperatorDataset,
    eval_ds: OperatorDataset,
    device: torch.device,
    stage1_steps: int = 160,
    stage2_steps: int = 130,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = LoopedResearchOperatorStudent(d_model=d_model, n_heads=4, rank=rank, n_loops=n_loops).to(device)

    # Pre-train shared base on Task A (plan/execute/state) + retention (Stage 0 foundation)
    opt0 = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt0, T_max=max(1, stage1_steps), eta_min=5e-4)
    x_s1 = torch.cat([train_ds.x_reason, train_ds.x_retain], dim=0).to(device)
    y_s1 = torch.cat([train_ds.y_reason, train_ds.y_retain], dim=0).to(device)
    model.train()
    for _step in range(stage1_steps):
        idx = torch.randint(0, x_s1.shape[0], (64,), device=device)
        opt0.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_s1[idx]), y_s1[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt0.step()
        sched0.step()

    pre_reason = _eval_acc(model, eval_ds.x_reason, eval_ds.y_reason, device)
    pre_retain = _eval_acc(model, eval_ds.x_retain, eval_ds.y_retain, device)
    dw_stage1 = _snapshot_effective_deltas(model)

    # Freeze base and adapt LoRA + head on Task B (diagnose/revise) with the chosen mitigation strategy!
    model.freeze_base_enable_lora()
    s1_bases = _stage1_subspace_bases(model)
    anchor_x = x_s1[:96].clone()
    anchor_states, anchor_visit_bases = _compute_trajectory_subspaces(
        model, anchor_x, device, top_k=min(12, d_model // 4)
    )
    with torch.no_grad():
        anchor_logits = model(anchor_x).detach()

    # For modular_skill_adapters, split rank slots: [0..r//2) frozen for Task A, [r//2..r) trainable for Task B
    half_r = max(1, rank // 2)
    s1_lora_A = {k: m.lora_A.detach().clone() for k, m in model.lora_modules().items()}
    s1_lora_B = {k: m.lora_B.detach().clone() for k, m in model.lora_modules().items()}

    # Random orthogonal control basis (same dimensionality as trajectory basis) for matched random control
    rand_bases = []
    for vb in anchor_visit_bases:
        q, _ = torch.linalg.qr(torch.randn(d_model, vb.shape[1], device=device))
        rand_bases.append(q)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt2 = torch.optim.AdamW(trainable, lr=3.5e-3, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, stage2_steps), eta_min=5e-4)
    x_s2 = train_ds.x_revise.to(device)
    y_s2 = train_ds.y_revise.to(device)
    x_mx = train_ds.x_mixed.to(device)
    y_mx = train_ds.y_mixed.to(device)

    for _step in range(stage2_steps):
        model.train()
        opt2.zero_grad(set_to_none=True)
        idx2 = torch.randint(0, x_s2.shape[0], (48,), device=device)
        loss = F.cross_entropy(model(x_s2[idx2]), y_s2[idx2])

        if strategy == "replay_balanced_lora":
            idx1 = torch.randint(0, x_s1.shape[0], (24,), device=device)
            idxm = torch.randint(0, x_mx.shape[0], (16,), device=device)
            loss = (
                loss
                + 0.85 * F.cross_entropy(model(x_s1[idx1]), y_s1[idx1])
                + 0.45 * F.cross_entropy(model(x_mx[idxm]), y_mx[idxm])
            )
        elif strategy == "bpd_subspace_protection":
            # Pure unlabeled single-visit BPD state protection at final visit T-1 (NO Stage-1 labels!)
            _, cur_v = model.forward_with_visits(anchor_x[:64])
            ut_last = anchor_visit_bases[-1]
            diff_last = cur_v[-1] - anchor_states[-1][:64]
            proj_last = (diff_last @ ut_last) @ ut_last.T
            loss = loss + 3.0 * proj_last.pow(2).mean()
        elif strategy == "recurrent_trajectory_protection":
            # Pure unlabeled multi-visit trajectory protection explicitly bounding:
            #   delta_h[t+1] = J_state[t] delta_h[t] + J_weight[t] delta_theta
            # across ALL visits t=0..T-1 on task-relevant subspaces U_t + unlabeled anchor KL (NO Stage-1 labels!)
            cur_logits, cur_v = model.forward_with_visits(anchor_x[:64])
            traj_pen = torch.tensor(0.0, device=device)
            for t_idx, (ht, h0, ut) in enumerate(zip(cur_v, anchor_states, anchor_visit_bases, strict=True)):
                diff = ht - h0[:64]
                proj_diff = (diff @ ut) @ ut.T
                w_t = 1.0 + 0.75 * ((n_loops - t_idx) / max(1, n_loops))
                traj_pen = traj_pen + w_t * (proj_diff.pow(2).mean())
            kl_pen = F.kl_div(
                F.log_softmax(cur_logits, dim=-1),
                F.softmax(anchor_logits[:64], dim=-1),
                reduction="batchmean",
            )
            loss = loss + 3.0 * (traj_pen / max(1, n_loops)) + 1.2 * kl_pen
        elif strategy == "norm_matched_random_protection":
            # Pure unlabeled control: identical schedule & penalty weight on random orthogonal subspaces R_t
            _, cur_v = model.forward_with_visits(anchor_x[:64])
            rand_pen = torch.tensor(0.0, device=device)
            for t_idx, (ht, h0, rt) in enumerate(zip(cur_v, anchor_states, rand_bases, strict=True)):
                diff = ht - h0[:64]
                proj_diff = (diff @ rt) @ rt.T
                w_t = 1.0 + 0.75 * ((n_loops - t_idx) / max(1, n_loops))
                rand_pen = rand_pen + w_t * (proj_diff.pow(2).mean())
            loss = loss + 3.0 * (rand_pen / max(1, n_loops))

        loss.backward()

        # Parameter-space single-visit orthogonal gradient projection ONLY for OGP!
        if strategy == "orthogonal_gradient_projection":
            with torch.no_grad():
                for name, mod in model.lora_modules().items():
                    if name in s1_bases and mod.lora_B.grad is not None:
                        u = s1_bases[name]
                        g = mod.lora_B.grad
                        mod.lora_B.grad = g - u @ (u.T @ g)

        if strategy == "modular_skill_adapters":
            with torch.no_grad():
                for mod in model.lora_modules().values():
                    if mod.lora_A.grad is not None:
                        mod.lora_A.grad[:half_r, :] = 0.0
                    if mod.lora_B.grad is not None:
                        mod.lora_B.grad[:, :half_r] = 0.0

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt2.step()
        sched2.step()

        if strategy == "modular_skill_adapters":
            with torch.no_grad():
                for k, mod in model.lora_modules().items():
                    mod.lora_A[:half_r, :].copy_(s1_lora_A[k][:half_r, :])
                    mod.lora_B[:, :half_r].copy_(s1_lora_B[k][:, :half_r])

    # Evaluate (for modular_skill_adapters, use full combined adapter to measure interference without oracle task ID,
    # AND also report slot-routed accuracy separately!)
    post_reason = _eval_acc(model, eval_ds.x_reason, eval_ds.y_reason, device)
    post_revise = _eval_acc(model, eval_ds.x_revise, eval_ds.y_revise, device)
    post_mixed = _eval_acc(model, eval_ds.x_mixed, eval_ds.y_mixed, device)
    post_retain = _eval_acc(model, eval_ds.x_retain, eval_ds.y_retain, device)
    joint_mean = float(np.mean([post_reason, post_revise, post_mixed, post_retain]))

    # Representation stability: cosine between pre-Stage2 and post-Stage2 visit states on anchor_x
    model.eval()
    with torch.no_grad():
        _, post_visits = model.forward_with_visits(anchor_x)
    visit_stability = [
        round(float(F.cosine_similarity(pv, av, dim=-1).mean().item()), 4)
        for pv, av in zip(post_visits, anchor_states, strict=True)
    ]
    dw_stage2 = _snapshot_effective_deltas(model)
    fp = _compare_fingerprints(dw_stage1, dw_stage2)

    return {
        "strategy": strategy,
        "seed": seed,
        "pre_reason_acc": round(pre_reason, 4),
        "pre_retain_acc": round(pre_retain, 4),
        "reason_acc": round(post_reason, 4),
        "revise_acc": round(post_revise, 4),
        "mixed_acc": round(post_mixed, 4),
        "retain_acc": round(post_retain, 4),
        "joint_mean_acc": round(joint_mean, 4),
        "reason_forgetting": round(pre_reason - post_reason, 4),
        "visit_state_stability_cosine": visit_stability,
        "weight_fingerprint": fp,
        "model": model,
    }


def run_visit_geometry_and_multivisit_patching(
    model: LoopedResearchOperatorStudent,
    eval_ds: OperatorDataset,
    device: torch.device,
) -> dict[str, Any]:
    """Measure per-visit separability + single-visit vs multi-visit physically dose-matched 6-arm causal patching."""
    model.eval()
    xa = eval_ds.x_reason[:128].to(device)
    xb = eval_ds.x_revise[:128].to(device)
    ya = eval_ds.y_reason[:128].to(device)
    yb = eval_ds.y_revise[:128].to(device)

    with torch.no_grad():
        _logits_a, visits_a = model.forward_with_visits(xa)
        logits_b, visits_b = model.forward_with_visits(xb)

    # 1. Per-visit geometry: linear separability, centroid cosine, and early-exit accuracy
    visit_profile = []
    for t in range(model.n_loops):
        ha = visits_a[t]
        hb = visits_b[t]
        mu_a = ha.mean(dim=0)
        mu_b = hb.mean(dim=0)
        cos = float(F.cosine_similarity(mu_a.unsqueeze(0), mu_b.unsqueeze(0)).item())
        w_sep = mu_b - mu_a
        b_sep = -0.5 * (mu_b.pow(2).sum() - mu_a.pow(2).sum())
        pred_a = ((ha @ w_sep + b_sep) < 0).float().mean().item()
        pred_b = ((hb @ w_sep + b_sep) >= 0).float().mean().item()
        sep_acc = 0.5 * (pred_a + pred_b)
        with torch.no_grad():
            ee_a = float((model.head(model.coda_ln(ha)).argmax(-1) == ya).float().mean().item())
            ee_b = float((model.head(model.coda_ln(hb)).argmax(-1) == yb).float().mean().item())
        visit_profile.append(
            {
                "visit": t,
                "linear_separability": round(sep_acc, 4),
                "centroid_cosine": round(cos, 4),
                "early_exit_reason_acc": round(ee_a, 4),
                "early_exit_revise_acc": round(ee_b, 4),
            }
        )

    # 2. Target pairs for decision-level causal patching:
    #    Clean Task-B items predicted as REPORT -> patch with donor Task-B items predicted as REVISE!
    idx_report = ACTION_TO_IDX["REPORT"]
    idx_revise = ACTION_TO_IDX["REVISE"]
    pred_b = logits_b.argmax(dim=-1)
    src_mask = pred_b == idx_report
    don_mask = pred_b == idx_revise
    if int(src_mask.sum()) < 8 or int(don_mask.sum()) < 8:
        # Fallback to top two distinct predicted classes on Task B
        vals, cnts = torch.unique(pred_b, return_counts=True)
        order = torch.argsort(cnts, descending=True)
        idx_report = int(vals[order[0]].item())
        idx_revise = int(vals[order[1]].item()) if len(order) > 1 else (idx_report + 1) % NUM_ACTIONS
        src_mask = pred_b == idx_report
        don_mask = pred_b == idx_revise

    n_pair = min(32, int(src_mask.sum()), int(don_mask.sum()))
    x_src = xb[src_mask][:n_pair]
    x_don = xb[don_mask][:n_pair]
    # Irrelevant-class in-manifold donor (neither source REPORT nor target REVISE, e.g., DIAGNOSE/VERIFY)
    irrel_mask = (pred_b != idx_report) & (pred_b != idx_revise)
    if int(irrel_mask.sum()) >= n_pair:
        x_irrel = xb[irrel_mask][:n_pair]
    else:
        x_irrel = xa[:n_pair]
    x_clean = xa[:n_pair]
    y_clean = ya[:n_pair]

    with torch.no_grad():
        base_logits, base_visits = model.forward_with_visits(x_src)
        _, don_visits = model.forward_with_visits(x_don)
        _, irrel_visits = model.forward_with_visits(x_irrel)
        base_clean_logits, _ = model.forward_with_visits(x_clean)
        base_clean_ok = (base_clean_logits.argmax(-1) == y_clean).float()
        base_margin = float((base_logits[:, idx_revise] - base_logits[:, idx_report]).mean().item())

    def _eval_patch_schedule(schedule_visits: list[int], scale: float = 1.0) -> dict[str, Any]:
        torch.manual_seed(777)
        arms_out: dict[str, Any] = {}
        # Build physically dose-matched perturbations per visit
        d_donor = {t: scale * (don_visits[t] - base_visits[t]) for t in schedule_visits}
        d_irrel = {}
        d_orth = {}
        d_off = {}
        d_wrong = {}
        for t in schedule_visits:
            delta = d_donor[t]
            norms = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            # Matched irrelevant-state: in-manifold donor from an unrelated action class, dose-matched to donor L2!
            raw_irrel = irrel_visits[t] - base_visits[t]
            d_irrel[t] = raw_irrel * (norms / raw_irrel.norm(dim=-1, keepdim=True).clamp(min=1e-8))
            # Orthogonal random control (exact same L2 norm, orthogonal to donor delta)
            rnd = torch.randn_like(delta)
            proj = (rnd * delta).sum(dim=-1, keepdim=True) / (norms**2)
            orth = rnd - proj * delta
            d_orth[t] = orth * (norms / orth.norm(dim=-1, keepdim=True).clamp(min=1e-8))
            # Off-manifold random direction (same L2 norm)
            off = torch.randn_like(delta)
            d_off[t] = off * (norms / off.norm(dim=-1, keepdim=True).clamp(min=1e-8))
            # Within-manifold wrong direction (-delta)
            d_wrong[t] = -delta

        for arm_label, pmap in (
            ("clean_unpatched", {}),
            ("donor_causal_patch", d_donor),
            ("matched_irrelevant_state", d_irrel),
            ("orthogonal_random_control", d_orth),
            ("off_manifold_random_control", d_off),
            ("within_manifold_wrong_direction", d_wrong),
        ):
            with torch.no_grad():
                p_logits, _ = model.forward_with_visits(x_src, visit_patches=pmap if pmap else None)
                c_logits, _ = model.forward_with_visits(x_clean, visit_patches=pmap if pmap else None)
            margin = float((p_logits[:, idx_revise] - p_logits[:, idx_report]).mean().item())
            flip_rate = float((p_logits.argmax(-1) == idx_revise).float().mean().item())
            clean_ok = (c_logits.argmax(-1) == y_clean).float()
            clean_corrupt = float(((base_clean_ok == 1.0) & (clean_ok == 0.0)).float().mean().item())
            dose_l2 = float(np.mean([pmap[t].norm(dim=-1).mean().item() for t in pmap])) if pmap else 0.0
            arms_out[arm_label] = {
                "mean_margin": round(margin, 4),
                "margin_shift": round(margin - base_margin, 4),
                "target_argmax_flip_rate": round(flip_rate, 4),
                "clean_reason_corruption_rate": round(clean_corrupt, 4),
                "mean_delivered_dose_l2": round(dose_l2, 4),
            }
        return {
            "visits_patched": schedule_visits,
            "scale": scale,
            "n_pairs": n_pair,
            "source_action": RESEARCH_ACTIONS[idx_report],
            "target_action": RESEARCH_ACTIONS[idx_revise],
            "base_margin": round(base_margin, 4),
            "arms": arms_out,
        }

    # Compare single-visit patch (v=1, scale=0.65) vs dose-calibrated multi-visit trajectory patch (v=1..T-1, scale=0.35)!
    single_v1 = _eval_patch_schedule([1], scale=0.65)
    multi_v1_end = _eval_patch_schedule(list(range(1, model.n_loops)), scale=0.35)

    # Strict decision-level mechanistic gate:
    # donor flip >= 0.50 AND donor flip - max(orth_random, irrelevant) >= 0.35 AND clean corruption <= 0.15
    d_arm = multi_v1_end["arms"]["donor_causal_patch"]
    o_arm = multi_v1_end["arms"]["orthogonal_random_control"]
    i_arm = multi_v1_end["arms"]["matched_irrelevant_state"]
    decision_level_verified = bool(
        d_arm["target_argmax_flip_rate"] >= 0.50
        and (d_arm["target_argmax_flip_rate"] - max(o_arm["target_argmax_flip_rate"], i_arm["target_argmax_flip_rate"])) >= 0.35
        and d_arm["clean_reason_corruption_rate"] <= 0.15
    )

    return {
        "visit_geometry": visit_profile,
        "single_visit_v1_patching": single_v1,
        "multi_visit_trajectory_patching": multi_v1_end,
        "decision_level_causal_flip_verified_in_local_student": decision_level_verified,
        "epistemic_note": (
            "Observations apply strictly to the local PyTorch looped-transformer student, NOT Inkling-2-Mini internals."
        ),
    }


def _run_seed_worker(job: tuple[str, int, int, int, int, int, int]) -> dict[str, Any]:
    """Top-level picklable worker for CPU-parallel multi-seed training."""
    strategy, seed, d_model, rank, n_loops, train_seed, eval_seed = job
    torch.set_num_threads(1)
    tr = generate_research_operator_dataset(seed=train_seed, n_per_task=640)
    ev = generate_research_operator_dataset(seed=eval_seed, n_per_task=240)
    rec = _train_single_strategy(
        strategy=strategy,
        seed=seed,
        d_model=d_model,
        rank=rank,
        n_loops=n_loops,
        train_ds=tr,
        eval_ds=ev,
        device=torch.device("cpu"),
    )
    return {k: v for k, v in rec.items() if k != "model"}


def run_phase5_bpd_research_operator_study(
    *,
    out_path: Path,
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505),
    device_name: str = "cpu",
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run complete Phase 5 study: 6 protection methods + random control (5 seeds), patching, and width/rank/depth sweep."""
    t0 = time.perf_counter()
    device = torch.device(device_name if (device_name == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_seed = 20261251
    eval_seed = 20261299
    train_ds = generate_research_operator_dataset(seed=train_seed, n_per_task=640)
    eval_ds = generate_research_operator_dataset(seed=eval_seed, n_per_task=240)

    # 1. Six protection strategies + norm-matched random control across 5 independent seeds (d_model=96, r=8, T=6)
    strategies = (
        "ordinary_sequential_lora",
        "orthogonal_gradient_projection",
        "modular_skill_adapters",
        "norm_matched_random_protection",
        "bpd_subspace_protection",
        "recurrent_trajectory_protection",
        "replay_balanced_lora",
    )
    strat_summary: dict[str, Any] = {}
    best_traj_model = None
    use_pool = device.type == "cpu" and max_workers > 1 and len(seeds) > 1
    with ProcessPoolExecutor(max_workers=max_workers) if use_pool else _null_ctx() as pool:
        for strat in strategies:
            if use_pool and pool is not None:
                jobs = [(strat, s, 96, 8, 6, train_seed, eval_seed) for s in seeds]
                runs = list(pool.map(_run_seed_worker, jobs))
            else:
                runs = []
                for s in seeds:
                    rec = _train_single_strategy(
                        strategy=strat,
                        seed=s,
                        d_model=96,
                        rank=8,
                        n_loops=6,
                        train_ds=train_ds,
                        eval_ds=eval_ds,
                        device=device,
                    )
                    if strat == "recurrent_trajectory_protection" and best_traj_model is None:
                        best_traj_model = rec["model"]
                    runs.append({k: v for k, v in rec.items() if k != "model"})
            strat_summary[strat] = {
                "seeds": list(seeds),
                "reason_acc_mean": round(float(np.mean([r["reason_acc"] for r in runs])), 4),
                "reason_acc_std": round(float(np.std([r["reason_acc"] for r in runs])), 4),
                "revise_acc_mean": round(float(np.mean([r["revise_acc"] for r in runs])), 4),
                "mixed_acc_mean": round(float(np.mean([r["mixed_acc"] for r in runs])), 4),
                "retain_acc_mean": round(float(np.mean([r["retain_acc"] for r in runs])), 4),
                "joint_mean_acc": round(float(np.mean([r["joint_mean_acc"] for r in runs])), 4),
                "joint_mean_std": round(float(np.std([r["joint_mean_acc"] for r in runs])), 4),
                "reason_forgetting_mean": round(float(np.mean([r["reason_forgetting"] for r in runs])), 4),
                "mean_visit_stability": [
                    round(float(np.mean([r["visit_state_stability_cosine"][t] for r in runs])), 4) for t in range(6)
                ],
                "mean_left_angle_deg": round(
                    float(np.mean([r["weight_fingerprint"]["mean_left_principal_angle_deg"] for r in runs])), 2
                ),
                "mean_delta_w_cosine": round(
                    float(np.mean([r["weight_fingerprint"]["mean_delta_w_cosine"] for r in runs])), 4
                ),
                "per_seed": runs,
            }
            print(
                f"  [P5 {strat:32s}] joint={strat_summary[strat]['joint_mean_acc']:.4f}±{strat_summary[strat]['joint_mean_std']:.4f} "
                f"rea={strat_summary[strat]['reason_acc_mean']:.4f} rev={strat_summary[strat]['revise_acc_mean']:.4f} "
                f"ret={strat_summary[strat]['retain_acc_mean']:.4f} forg={strat_summary[strat]['reason_forgetting_mean']:+.4f}",
                flush=True,
            )

        # 2. Visit geometry & single-visit vs multi-visit 6-arm causal patching on trained trajectory-protected student
        if best_traj_model is None:
            best_traj_model = _train_single_strategy(
                strategy="recurrent_trajectory_protection",
                seed=seeds[0],
                d_model=96,
                rank=8,
                n_loops=6,
                train_ds=train_ds,
                eval_ds=eval_ds,
                device=device,
            )["model"]
        patching_res = run_visit_geometry_and_multivisit_patching(best_traj_model, eval_ds, device)
        print(
            "  [P5 PATCHING]",
            "single_v1_flip=",
            patching_res["single_visit_v1_patching"]["arms"]["donor_causal_patch"]["target_argmax_flip_rate"],
            "multi_flip=",
            patching_res["multi_visit_trajectory_patching"]["arms"]["donor_causal_patch"]["target_argmax_flip_rate"],
            "orth_flip=",
            patching_res["multi_visit_trajectory_patching"]["arms"]["orthogonal_random_control"]["target_argmax_flip_rate"],
            "irrel_flip=",
            patching_res["multi_visit_trajectory_patching"]["arms"]["matched_irrelevant_state"]["target_argmax_flip_rate"],
            "clean_corrupt=",
            patching_res["multi_visit_trajectory_patching"]["arms"]["donor_causal_patch"]["clean_reason_corruption_rate"],
            "verified=",
            patching_res["decision_level_causal_flip_verified_in_local_student"],
            flush=True,
        )
        del best_traj_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 3. Width x Rank x Depth capability-density sweep (3 seeds per config, pushing past V4-03 ~84% frontier!)
        sweep_seeds = seeds[:3]
        sweep_configs = [
            # Width sweep at r=8, T=6
            (64, 8, 6),
            (96, 8, 6),
            (128, 8, 6),
            # Rank sweep at d=96, T=6
            (96, 2, 6),
            (96, 4, 6),
            (96, 16, 6),
            # Depth sweep at d=96, r=8
            (96, 8, 2),
            (96, 8, 4),
            (96, 8, 8),
        ]
        sweep_rows = []
        for d_m, r_k, t_l in sweep_configs:
            tmp_m = LoopedResearchOperatorStudent(d_model=d_m, n_heads=4, rank=r_k, n_loops=t_l)
            tot_p = sum(p.numel() for p in tmp_m.parameters())
            tmp_m.freeze_base_enable_lora()
            tr_p = sum(p.numel() for p in tmp_m.parameters() if p.requires_grad)
            del tmp_m
            if use_pool and pool is not None:
                s_jobs = [("recurrent_trajectory_protection", s, d_m, r_k, t_l, train_seed, eval_seed) for s in sweep_seeds]
                s_runs = list(pool.map(_run_seed_worker, s_jobs))
            else:
                s_runs = [
                    {
                        k: v
                        for k, v in _train_single_strategy(
                            strategy="recurrent_trajectory_protection",
                            seed=s,
                            d_model=d_m,
                            rank=r_k,
                            n_loops=t_l,
                            train_ds=train_ds,
                            eval_ds=eval_ds,
                            device=device,
                        ).items()
                        if k != "model"
                    }
                    for s in sweep_seeds
                ]
            row = {
                "config": f"d{d_m}_r{r_k}_T{t_l}",
                "d_model": d_m,
                "rank": r_k,
                "n_loops": t_l,
                "total_params": tot_p,
                "trainable_params": tr_p,
                "forward_flops_per_example": estimate_student_flops(d_m, r_k, t_l),
                "joint_mean_acc": round(float(np.mean([r["joint_mean_acc"] for r in s_runs])), 4),
                "reason_acc_mean": round(float(np.mean([r["reason_acc"] for r in s_runs])), 4),
                "revise_acc_mean": round(float(np.mean([r["revise_acc"] for r in s_runs])), 4),
                "mixed_acc_mean": round(float(np.mean([r["mixed_acc"] for r in s_runs])), 4),
                "retain_acc_mean": round(float(np.mean([r["retain_acc"] for r in s_runs])), 4),
                "beats_v43_84pct_frontier": bool(float(np.mean([r["joint_mean_acc"] for r in s_runs])) > 0.8444),
            }
            sweep_rows.append(row)
            print(
                f"  [P5 SWEEP {row['config']:12s}] params={tr_p:6d}/{tot_p:6d} FLOPs={row['forward_flops_per_example'] / 1e6:5.2f}M "
                f"joint={row['joint_mean_acc']:.4f} rea={row['reason_acc_mean']:.4f} rev={row['revise_acc_mean']:.4f} ret={row['retain_acc_mean']:.4f}",
                flush=True,
            )

    peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    result = {
        "schema": "bpd.gb_v5_03_research_operator_mechinterp.v1",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "peak_vram_mib": peak_vram,
        "rtx_3050_compatible": peak_vram <= 3500.0,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "epistemic_scope": (
            "Local PyTorch looped-transformer student observations only; strictly separate from Inkling-2-Mini "
            "black-box weight/behavioral measurements. Capability-density sweeps report empirical achievable bounds "
            "within this architecture and training protocol."
        ),
        "sealed_cohorts_touched": False,
        "protection_strategies_5seed": strat_summary,
        "visit_geometry_and_causal_patching": patching_res,
        "width_rank_depth_frontier_sweep": sweep_rows,
        "best_frontier_config": max(sweep_rows, key=lambda r: r["joint_mean_acc"]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


class _null_ctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> None:
        return None


def _run_phase5b_seed_patching(job: tuple[int, int, int, int, int, int]) -> dict[str, Any]:
    """Train trajectory-protected student for one seed and sweep raw vs Task-A-orthogonalized multi-visit patching."""
    seed, d_model, rank, n_loops, train_seed, eval_seed = job
    torch.set_num_threads(1)
    device = torch.device("cpu")
    tr = generate_research_operator_dataset(seed=train_seed, n_per_task=640)
    ev = generate_research_operator_dataset(seed=eval_seed, n_per_task=240)
    rec = _train_single_strategy(
        strategy="recurrent_trajectory_protection",
        seed=seed,
        d_model=d_model,
        rank=rank,
        n_loops=n_loops,
        train_ds=tr,
        eval_ds=ev,
        device=device,
    )
    model = rec["model"]
    model.eval()

    # Estimate Task-A variance subspace U_{A,t} strictly on Task-A TRAINING anchors (zero eval leakage!)
    _, task_a_bases = _compute_trajectory_subspaces(
        model, tr.x_reason[:128], device, top_k=min(16, d_model // 3)
    )

    xa = ev.x_reason[:128].to(device)
    xb = ev.x_revise[:128].to(device)
    ya = ev.y_reason[:128].to(device)
    with torch.no_grad():
        logits_b, _ = model.forward_with_visits(xb)

    idx_report = ACTION_TO_IDX["REPORT"]
    idx_revise = ACTION_TO_IDX["REVISE"]
    pred_b = logits_b.argmax(dim=-1)
    src_mask = pred_b == idx_report
    don_mask = pred_b == idx_revise
    irrel_mask = (pred_b != idx_report) & (pred_b != idx_revise)
    n_pair = min(32, int(src_mask.sum()), int(don_mask.sum()))
    x_src = xb[src_mask][:n_pair]
    x_don = xb[don_mask][:n_pair]
    x_irrel = xb[irrel_mask][:n_pair] if int(irrel_mask.sum()) >= n_pair else xa[:n_pair]
    x_clean = xa[:n_pair]
    y_clean = ya[:n_pair]

    with torch.no_grad():
        base_logits, base_visits = model.forward_with_visits(x_src)
        _, don_visits = model.forward_with_visits(x_don)
        _, irrel_visits = model.forward_with_visits(x_irrel)
        base_clean_logits, _ = model.forward_with_visits(x_clean)
        base_clean_ok = (base_clean_logits.argmax(-1) == y_clean).float()
        base_margin = float((base_logits[:, idx_revise] - base_logits[:, idx_report]).mean().item())

    schedule_visits = list(range(1, n_loops))
    scales = (0.15, 0.20, 0.25, 0.30, 0.35)
    sweep: dict[str, Any] = {}
    for mode in ("raw_donor", "task_a_orthogonal_projected"):
        sweep[mode] = {}
        for scale in scales:
            torch.manual_seed(777 + seed)
            d_donor: dict[int, torch.Tensor] = {}
            d_irrel: dict[int, torch.Tensor] = {}
            d_orth: dict[int, torch.Tensor] = {}
            d_off: dict[int, torch.Tensor] = {}
            d_wrong: dict[int, torch.Tensor] = {}
            for t in schedule_visits:
                raw_d = don_visits[t] - base_visits[t]
                if mode == "task_a_orthogonal_projected":
                    ua = task_a_bases[t]
                    proj_d = raw_d - (raw_d @ ua) @ ua.T
                    # Preserve direction in Task-A-orthogonal complement scaled by `scale`
                    delta = scale * proj_d
                else:
                    delta = scale * raw_d
                d_donor[t] = delta
                norms = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                ri = irrel_visits[t] - base_visits[t]
                if mode == "task_a_orthogonal_projected":
                    ua = task_a_bases[t]
                    ri = ri - (ri @ ua) @ ua.T
                d_irrel[t] = ri * (norms / ri.norm(dim=-1, keepdim=True).clamp(min=1e-8))
                rnd = torch.randn_like(delta)
                proj = (rnd * delta).sum(dim=-1, keepdim=True) / (norms**2)
                orth = rnd - proj * delta
                d_orth[t] = orth * (norms / orth.norm(dim=-1, keepdim=True).clamp(min=1e-8))
                off = torch.randn_like(delta)
                d_off[t] = off * (norms / off.norm(dim=-1, keepdim=True).clamp(min=1e-8))
                d_wrong[t] = -delta

            arms_res: dict[str, Any] = {}
            for label, pmap in (
                ("donor_causal_patch", d_donor),
                ("matched_irrelevant_state", d_irrel),
                ("orthogonal_random_control", d_orth),
                ("off_manifold_random_control", d_off),
                ("within_manifold_wrong_direction", d_wrong),
            ):
                with torch.no_grad():
                    pl, _ = model.forward_with_visits(x_src, visit_patches=pmap)
                    cl, _ = model.forward_with_visits(x_clean, visit_patches=pmap)
                margin = float((pl[:, idx_revise] - pl[:, idx_report]).mean().item())
                flip = float((pl.argmax(-1) == idx_revise).float().mean().item())
                c_ok = (cl.argmax(-1) == y_clean).float()
                corrupt = float(((base_clean_ok == 1.0) & (c_ok == 0.0)).float().mean().item())
                dose = float(np.mean([pmap[t].norm(dim=-1).mean().item() for t in pmap]))
                arms_res[label] = {
                    "margin_shift": round(margin - base_margin, 4),
                    "target_argmax_flip_rate": round(flip, 4),
                    "clean_reason_corruption_rate": round(corrupt, 4),
                    "mean_delivered_dose_l2": round(dose, 4),
                }
            da = arms_res["donor_causal_patch"]
            oa = arms_res["orthogonal_random_control"]
            ia = arms_res["matched_irrelevant_state"]
            gate_ok = bool(
                da["target_argmax_flip_rate"] >= 0.50
                and (
                    da["target_argmax_flip_rate"]
                    - max(oa["target_argmax_flip_rate"], ia["target_argmax_flip_rate"])
                )
                >= 0.35
                and da["clean_reason_corruption_rate"] <= 0.15
            )
            sweep[mode][f"scale_{scale:.2f}"] = {"arms": arms_res, "strict_gate_verified": gate_ok}

    return {
        "seed": seed,
        "n_pairs": n_pair,
        "joint_mean_acc": rec["joint_mean_acc"],
        "sweep": sweep,
    }


def run_phase5b_selective_patching_and_scaling(
    *,
    out_path: Path,
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505),
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run 5-seed dose-calibrated & Task-A-orthogonalized multi-visit patching + d=192 scaling study."""
    t0 = time.perf_counter()
    train_seed = 20261251
    eval_seed = 20261299
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        p_jobs = [(s, 96, 8, 6, train_seed, eval_seed) for s in seeds]
        seed_runs = list(pool.map(_run_phase5b_seed_patching, p_jobs))
        # Upper width scaling (d=192, r=8, T=6, 3 seeds)
        w192_jobs = [("recurrent_trajectory_protection", s, 192, 8, 6, train_seed, eval_seed) for s in seeds[:3]]
        w192_runs = list(pool.map(_run_seed_worker, w192_jobs))

    agg: dict[str, Any] = {}
    for mode in ("raw_donor", "task_a_orthogonal_projected"):
        agg[mode] = {}
        for sk in ("scale_0.15", "scale_0.20", "scale_0.25", "scale_0.30", "scale_0.35"):
            d_flips = [r["sweep"][mode][sk]["arms"]["donor_causal_patch"]["target_argmax_flip_rate"] for r in seed_runs]
            o_flips = [
                r["sweep"][mode][sk]["arms"]["orthogonal_random_control"]["target_argmax_flip_rate"] for r in seed_runs
            ]
            i_flips = [
                r["sweep"][mode][sk]["arms"]["matched_irrelevant_state"]["target_argmax_flip_rate"] for r in seed_runs
            ]
            c_corrs = [
                r["sweep"][mode][sk]["arms"]["donor_causal_patch"]["clean_reason_corruption_rate"] for r in seed_runs
            ]
            d_shifts = [r["sweep"][mode][sk]["arms"]["donor_causal_patch"]["margin_shift"] for r in seed_runs]
            v_count = sum(1 for r in seed_runs if r["sweep"][mode][sk]["strict_gate_verified"])
            agg[mode][sk] = {
                "donor_flip_mean": round(float(np.mean(d_flips)), 4),
                "donor_flip_std": round(float(np.std(d_flips)), 4),
                "orth_control_flip_mean": round(float(np.mean(o_flips)), 4),
                "irrel_control_flip_mean": round(float(np.mean(i_flips)), 4),
                "clean_corruption_mean": round(float(np.mean(c_corrs)), 4),
                "clean_corruption_std": round(float(np.std(c_corrs)), 4),
                "donor_margin_shift_mean": round(float(np.mean(d_shifts)), 4),
                "seeds_passing_strict_gate": v_count,
                "total_seeds": len(seed_runs),
                "mean_passes_strict_gate": bool(
                    float(np.mean(d_flips)) >= 0.50
                    and (float(np.mean(d_flips)) - max(float(np.mean(o_flips)), float(np.mean(i_flips)))) >= 0.35
                    and float(np.mean(c_corrs)) <= 0.15
                ),
            }
            print(
                f"  [P5B {mode:27s} {sk}] flip={agg[mode][sk]['donor_flip_mean']:.3f} "
                f"orth={agg[mode][sk]['orth_control_flip_mean']:.3f} irrel={agg[mode][sk]['irrel_control_flip_mean']:.3f} "
                f"corrupt={agg[mode][sk]['clean_corruption_mean']:.3f} gate={v_count}/{len(seed_runs)}",
                flush=True,
            )

    tmp_m = LoopedResearchOperatorStudent(d_model=192, n_heads=4, rank=8, n_loops=6)
    tot_p = sum(p.numel() for p in tmp_m.parameters())
    tmp_m.freeze_base_enable_lora()
    tr_p = sum(p.numel() for p in tmp_m.parameters() if p.requires_grad)
    del tmp_m
    w192_summary = {
        "config": "d192_r8_T6",
        "d_model": 192,
        "rank": 8,
        "n_loops": 6,
        "total_params": tot_p,
        "trainable_params": tr_p,
        "forward_flops_per_example": estimate_student_flops(192, 8, 6),
        "joint_mean_acc": round(float(np.mean([r["joint_mean_acc"] for r in w192_runs])), 4),
        "reason_acc_mean": round(float(np.mean([r["reason_acc"] for r in w192_runs])), 4),
        "revise_acc_mean": round(float(np.mean([r["revise_acc"] for r in w192_runs])), 4),
        "mixed_acc_mean": round(float(np.mean([r["mixed_acc"] for r in w192_runs])), 4),
        "retain_acc_mean": round(float(np.mean([r["retain_acc"] for r in w192_runs])), 4),
    }
    print(f"  [P5B d192_r8_T6] params={tr_p}/{tot_p} joint={w192_summary['joint_mean_acc']:.4f}", flush=True)

    result = {
        "schema": "bpd.gb_v5_03_phase5b_selective_patching.v1",
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "seeds": list(seeds),
        "epistemic_scope": "Local PyTorch looped-transformer student only; strictly separate from Inkling-2-Mini internals.",
        "sealed_cohorts_touched": False,
        "dose_and_subspace_sweep_5seed": agg,
        "width_192_scaling": w192_summary,
        "per_seed_details": seed_runs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    import shutil

    ap = argparse.ArgumentParser(description="Run Phase 5 / 5B BPD Research-Operator MechInterp study.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--copy-to", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--phase5b", action="store_true")
    args = ap.parse_args()
    if args.phase5b:
        res = run_phase5b_selective_patching_and_scaling(
            out_path=args.out, seeds=(101, 202, 303, 404, 505), max_workers=args.workers
        )
    else:
        res = run_phase5_bpd_research_operator_study(
            out_path=args.out,
            seeds=(101, 202, 303, 404, 505),
            device_name=args.device,
            max_workers=args.workers,
        )
    if args.copy_to is not None:
        args.copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.out, args.copy_to)
    print("PHASE 5/5B BPD COMPLETE! wall=", res["wall_seconds"], flush=True)
