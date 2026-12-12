"""DQC-LOOP-01 Sections 3 & 4: Multi-Depth Observability Atlas + Primary Developmental Causal Confinement.

Executes on 12 independent FIT model roots and 12 fresh independent DEV model roots under `DQC-LOOP-01-new`:
  - Strictly 5-way board-disjoint uniquely-solvable 4x4 Sudoku splits per root (all 288 boards partitioned).
  - Native 8-pass RecurrentCircuitNet (d_model=48, carry=768 dims + constant prelude injection).
  - Section 3 Observability Atlas:
      * 6 interfaces: coda_readout, coda_history (same total d slots!), bpd_carry, pca_carry, random_carry, full_state_oracle.
      * Dimension sweep: d in {1, 2, 4, 8, 16, 32, 64}.
      * Depth sweep: T in {1, 2, 4, 8, 16, 32}.
      * Measures empirical evaluator sufficiency eps_hat, closure residual eta_hat (mean/p95/max),
        sampled July margin proxy M_hat, JVP observability & expansion spectrum / effective rank,
        approximate hidden-fiber collisions, and nonlinear Coda recomputation on local linear null vectors.
  - Section 4 Primary Developmental Causal Confinement (d=8, T=8, boundary pass=2):
      * Benign independent structured disturbance at pass 2.
      * Shared FIT-only 16-action signed write library & identical FIT-only ridge controller across ALL 10 arms.
      * Exact 0.01 * ||h_2||_2 FP32 post-addition actuation delivery (rel L2 tol <= 1e-4, fail-closed).
      * Primary contrast locked on 12 outer FIT roots BEFORE dev: bpd_observer vs strongest Coda observer.
      * Pinned EvalMath strict preflight (814bc8f4, honest heldout_sealed=false, confirmation_authorized=false).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.bpd_foundations.theta02_functional.gyms import (
    _all_valid_4x4_sudokus,
    assert_disjoint_roots,
    derive_root_seed,
    exact_verifier,
    paired_recovery_corruption,
)
from research.bpd_foundations.theta02_functional.hardware import DEFAULT_EVALMATH_PREFLIGHT
from research.bpd_foundations.theta02_functional.models import RecurrentCircuitNet
from .gym import closure_errors, fit_closure, null_direction
from .native_adapters import (
    DQCResourceGuard,
    RecurrentCircuitNetAdapter,
    configure_cpu_first_determinism,
)

ROOT_NAMESPACE_DQC = "DQC-LOOP-01-new"
D_SWEEP = (1, 2, 4, 8, 16, 32, 64)
T_SWEEP = (1, 2, 4, 8, 16, 32)
_BOARDS_CACHE: np.ndarray | None = None


def _all_boards_0_3() -> np.ndarray:
    global _BOARDS_CACHE
    if _BOARDS_CACHE is None:
        _BOARDS_CACHE = np.stack(_all_valid_4x4_sudokus(), axis=0).astype(np.int64) - 1
    return _BOARDS_CACHE


def _sample_unique_puzzles(
    boards: np.ndarray,
    allowed_idx: np.ndarray,
    n_puzzles: int,
    n_blanks: int,
    rng: np.random.Generator,
    seen: set[bytes],
) -> tuple[torch.Tensor, torch.Tensor]:
    xs = np.zeros((n_puzzles, 16), dtype=np.int64)
    ys = np.zeros((n_puzzles, 16), dtype=np.int64)
    c = 0
    attempts = 0
    n_al = len(allowed_idx)
    while c < n_puzzles and attempts < n_puzzles * 120:
        attempts += 1
        sol = boards[int(allowed_idx[rng.integers(0, n_al)])]
        order = rng.permutation(16)
        mask = np.zeros(16, dtype=bool)
        b_now = 0
        for pos in order:
            if b_now >= n_blanks:
                break
            mask[pos] = True
            known = ~mask
            if int(np.all(boards[:, known] == sol[known], axis=1).sum()) == 1:
                b_now += 1
            else:
                mask[pos] = False
        if b_now < n_blanks:
            continue
        xr = np.where(mask, 0, sol + 1).astype(np.int64)
        yr = sol.astype(np.int64)
        key = xr.tobytes() + yr.tobytes()
        if key in seen:
            continue
        seen.add(key)
        xs[c] = xr
        ys[c] = yr
        c += 1
    if c < n_puzzles:
        raise RuntimeError(f"Failed to sample {n_puzzles} unique puzzles (got {c})")
    return torch.from_numpy(xs), torch.from_numpy(ys)


def build_dqc_root_splits(
    root_id: str,
    seed: int,
    n_base_train: int = 1536,
    n_inner_fit: int = 128,
    n_query: int = 128,
    n_frc_updates: int = 4,
    n_frc_per_round: int = 64,
) -> dict[str, Any]:
    """Strictly board-disjoint splits: base_train (168) | inner_fit (40) | frc_updates (32) | query (48)."""
    boards = _all_boards_0_3()
    rng = np.random.default_rng(seed + 41411)
    perm = rng.permutation(288)
    b_train = np.sort(perm[0:168])
    b_ifit = np.sort(perm[168:208])
    b_frc = np.sort(perm[208:240])
    b_query = np.sort(perm[240:288])

    seen: set[bytes] = set()
    x_tr, y_tr = _sample_unique_puzzles(boards, b_train, n_base_train, 5, rng, seen)
    x_if, y_if = _sample_unique_puzzles(boards, b_ifit, n_inner_fit, 8, rng, seen)
    x_qu, y_qu = _sample_unique_puzzles(boards, b_query, n_query, 8, rng, seen)
    x_qu5, y_qu5 = _sample_unique_puzzles(boards, b_query, n_query, 5, rng, seen)
    frc_batches = []
    for _ in range(n_frc_updates):
        xf, yf = _sample_unique_puzzles(boards, b_frc, n_frc_per_round, 5, rng, seen)
        frc_batches.append((xf, yf))

    def _h(x: torch.Tensor, y: torch.Tensor) -> str:
        h = hashlib.sha256()
        h.update(x.numpy().tobytes())
        h.update(y.numpy().tobytes())
        return h.hexdigest()

    return {
        "x_train": x_tr, "y_train": y_tr,
        "x_ifit": x_if, "y_ifit": y_if,
        "x_query": x_qu, "y_query": y_qu,
        "x_query_clean5": x_qu5, "y_query_clean5": y_qu5,
        "frc_batches": frc_batches,
        "hashes": {
            "base_train_sha256": _h(x_tr, y_tr),
            "inner_fit_8blank_sha256": _h(x_if, y_if),
            "query_8blank_sha256": _h(x_qu, y_qu),
            "query_clean5_sha256": _h(x_qu5, y_qu5),
        },
        "board_counts": {"train": len(b_train), "inner_fit": len(b_ifit), "frc": len(b_frc), "query": len(b_query)},
        "puzzle_collisions": 0,
    }


def train_t8_recurrent_model(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    seed: int,
    device: torch.device,
    steps: int = 8,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 5.5e-3,
    guard: DQCResourceGuard | None = None,
) -> tuple[RecurrentCircuitNet, dict[str, Any]]:
    """Train an 8-pass capable d_model=48 RecurrentCircuitNet on 4x4 Sudoku."""
    t0 = time.monotonic()
    torch.manual_seed(seed + 17)
    model = RecurrentCircuitNet(
        vocab_size=5, seq_len=16, out_classes=4, d_model=48, n_heads=4, mlp_mult=2, readout_mode="all_cells"
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    x_tr, y_tr = x_train.to(device), y_train.to(device)
    gen = torch.Generator().manual_seed(seed + 31)
    n_tr = x_tr.shape[0]

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_tr, generator=gen).to(device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            lg = model(x_tr[idx], steps=steps)
            loss = F.cross_entropy(lg.reshape(-1, 4), y_tr[idx].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
            time.sleep(0.05)
            if guard is not None and (ep + 1) % 30 == 0:
                guard.check(f"train_ep{ep+1}", check_gpu=True)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    h_sha = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        h_sha.update(k.encode())
        h_sha.update(model.state_dict()[k].detach().cpu().float().numpy().tobytes())
    return model, {
        "train_device": str(device),
        "steps": steps,
        "epochs": epochs,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "train_seconds": round(time.monotonic() - t0, 3),
        "checkpoint_sha256": h_sha.hexdigest(),
    }


# ---------------------------------------------------------------------------
# Benign Structured Reasoning Disturbance at Pass 2 (Independent of Controllers!)
# ---------------------------------------------------------------------------

def build_model_intrinsic_k_basis(
    ad: RecurrentCircuitNetAdapter,
    x_probe: torch.Tensor,
    seed: int,
    rank: int = 8,
    boundary_pass: int = 2,
    horizon: int = 8,
) -> tuple[torch.Tensor, float]:
    """Compute unsupervised model-intrinsic top-`rank` right singular vectors of K_{T-t} (ZERO labels, ZERO Coda projection)."""
    n_p = min(32, int(x_probe.shape[0]))
    with torch.no_grad():
        h0, xe = ad.prelude(x_probe[:n_p])
        st, _ = ad.rollout_from(h0, xe, boundary_pass)
        hb = st[-1]
    gen = torch.Generator().manual_seed(seed + 44441)
    rows = []
    rem = horizon - boundary_pass
    for i in range(n_p):
        hi = hb[i : i + 1].detach().clone().requires_grad_(True)
        _, ls = ad.rollout_from(hi, xe[i : i + 1], rem)
        cot = torch.randn(ls[-1].shape, generator=gen, device=hi.device, dtype=hi.dtype)
        (gi,) = torch.autograd.grad((ls[-1] * cot).sum(), hi)
        gf = gi.detach().reshape(-1)
        rows.append(gf / gf.norm().clamp_min(1e-12))
    _, _, vh = torch.linalg.svd(torch.stack(rows, dim=0), full_matrices=False)
    basis = vh[:rank].contiguous()  # (rank, 768)

    # Measure natural Coda-null energy fraction purely as a diagnostic (never used in constructing `basis`!)
    with torch.no_grad():
        W_c = ad.model.coda_head.weight.detach().float()
        _, _, vh_c = torch.linalg.svd(W_c, full_matrices=False)
        P_null = torch.eye(ad.d_model, device=W_c.device) - vh_c.T @ vh_c
        b3 = basis.reshape(rank, ad.seq_len, ad.d_model)
        null_frac = float((torch.einsum("ij,rlj->rli", P_null, b3).square().sum() / b3.square().sum().clamp_min(1e-12)).item())
    return basis.detach().cpu(), null_frac


def generate_benign_disturbance(
    h2: torch.Tensor,
    ad: RecurrentCircuitNetAdapter,
    x_emb: torch.Tensor,
    y_true: torch.Tensor,
    subspace_seed: int,
    sample_seed: int,
    disturbance_rel_norm: float = 0.08,
    rank: int = 8,
    horizon: int = 8,
    boundary_pass: int = 2,
    basis_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate an independent benign low-rank carry disturbance at pass 2 (sign-randomized per puzzle).

    Uses a root-specific unbiased orthonormal low-rank carry subspace (no Coda-head projection and no
    VJP leakage; in 768-D carry with 64-D Coda readout, isotropic directions naturally have ~91.7% null
    energy!) with strictly independent per-split puzzle signs via `sample_seed`.
    """
    dev = h2.device
    B, L, D = h2.shape
    flat_dim = L * D
    if basis_override is not None:
        basis = basis_override.to(dev)
        rank = int(basis.shape[0])
    else:
        gen = torch.Generator().manual_seed(subspace_seed + 91919)
        raw_basis = torch.randn(rank, flat_dim, generator=gen, dtype=torch.float32)
        q_mat, _ = torch.linalg.qr(raw_basis.T, mode="reduced")  # (768, rank)
        basis = q_mat.T.to(dev)  # (rank, 768)

    # Independent random signs (+1/-1) and mode index per puzzle!
    rng = np.random.default_rng(sample_seed + 92929)
    coeffs = rng.choice([-1.0, 1.0], size=(B, rank)).astype(np.float32)
    active_mode = rng.integers(0, rank, size=B)
    weights = np.full((B, rank), 0.15, dtype=np.float32)
    weights[np.arange(B), active_mode] = 1.0
    c_t = torch.from_numpy(coeffs * weights).to(dev)  # (B, rank)

    delta_flat = c_t @ basis  # (B, 768)
    h2_flat = h2.reshape(B, flat_dim)
    h2_norms = h2_flat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    d_norms = delta_flat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    delta_scaled = delta_flat * ((disturbance_rel_norm * h2_norms) / d_norms)
    h2_dist = (h2_flat + delta_scaled).reshape(B, L, D)
    return h2_dist, delta_scaled.reshape(B, L, D), basis.detach().cpu()


def apply_matched_state_actuation(
    h_pre: torch.Tensor,
    direction_per_sample: torch.Tensor,
    rel_dose: float = 0.01,
    rel_l2_tol: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Deliver exact FP32 post-addition state actuation `0.01 * ||h_pre||_2` per sample; fail closed."""
    B = h_pre.shape[0]
    h_f = h_pre.detach().float().reshape(B, -1)
    d_f = direction_per_sample.detach().float().reshape(B, -1)
    if not torch.isfinite(d_f).all():
        raise ValueError("FAILED_DOSE_DELIVERY_CLOSED: nonfinite actuation direction")
    h_norms = h_f.norm(dim=-1, keepdim=True)
    d_norms = d_f.norm(dim=-1, keepdim=True)
    if float(d_norms.min().item()) <= 1e-12 or float(h_norms.min().item()) <= 1e-12:
        raise ValueError("FAILED_DOSE_DELIVERY_CLOSED: zero actuation direction or state norm")

    target_abs = rel_dose * h_norms
    delta = d_f * (target_abs / d_norms)
    h_new_f = h_f + delta
    actual_abs = (h_new_f - h_f).norm(dim=-1, keepdim=True)
    realized_rel = actual_abs / h_norms
    max_rel_err = float(((actual_abs - target_abs).abs() / target_abs).max().item())
    if not math.isfinite(max_rel_err) or max_rel_err > rel_l2_tol:
        raise ValueError(f"FAILED_DOSE_DELIVERY_CLOSED: max_rel_err={max_rel_err:.3e} > {rel_l2_tol}")

    rad_before = float(h_norms.mean().item())
    rad_after = float(h_new_f.norm(dim=-1).mean().item())
    return h_new_f.reshape_as(h_pre), {
        "mean_realized_rel_dose": round(float(realized_rel.mean().item()), 8),
        "max_rel_dose_error": max_rel_err,
        "state_radius_before": round(rad_before, 5),
        "state_radius_after": round(rad_after, 5),
        "state_radius_rel_change": round(abs(rad_after - rad_before) / max(rad_before, 1e-12), 6),
    }


# ---------------------------------------------------------------------------
# Observation Interfaces (FIT-ONLY Calibration!)
# ---------------------------------------------------------------------------

def fit_observation_interfaces(
    ad: RecurrentCircuitNetAdapter,
    x_ifit: torch.Tensor,
    y_ifit: torch.Tensor,
    h2_ifit_clean: torch.Tensor,
    h2_ifit_dist: torch.Tensor,
    h1_ifit_clean: torch.Tensor,
    x_emb_ifit: torch.Tensor,
    seed: int,
    max_d: int = 64,
    horizon: int = 8,
    boundary_pass: int = 2,
) -> dict[str, Any]:
    """Fit ALL observation projection bases strictly on inner_fit (ZERO query access!)."""
    dev = h2_ifit_clean.device
    N = h2_ifit_clean.shape[0]
    flat_dim = ad.carry_flat_dim  # 768
    rem_steps = horizon - boundary_pass

    with torch.no_grad():
        # Stack clean + disturbed inner_fit carry states & Coda logits so bases cover the operating distribution
        H2_all = torch.cat([h2_ifit_clean.reshape(N, -1), h2_ifit_dist.reshape(N, -1)], dim=0)  # (2N, 768)
        Y2_clean = ad.coda(h2_ifit_clean).reshape(N, -1)  # (N, 64)
        Y2_dist = ad.coda(h2_ifit_dist).reshape(N, -1)    # (N, 64)
        Y2_all = torch.cat([Y2_clean, Y2_dist], dim=0)    # (2N, 64)
        Y1_clean = ad.coda(h1_ifit_clean).reshape(N, -1)  # (N, 64)
        Y1_all = torch.cat([Y1_clean, Y1_clean], dim=0)   # (2N, 64)

        # 1. Coda SVD basis (64 x 64)
        Yc_mean = Y2_all.mean(dim=0, keepdim=True)
        _, _, vh_coda = torch.linalg.svd(Y2_all - Yc_mean, full_matrices=False)
        V_coda = vh_coda[: min(max_d, vh_coda.shape[0])].T.contiguous()  # (64, 64)

        Y1_mean = Y1_all.mean(dim=0, keepdim=True)
        _, _, vh_y1 = torch.linalg.svd(Y1_all - Y1_mean, full_matrices=False)
        V_coda_prev = vh_y1[: min(max_d, vh_y1.shape[0])].T.contiguous()  # (64, 64)

        # 2. PCA Carry basis (768 x 64)
        H_mean = H2_all.mean(dim=0, keepdim=True)
        _, _, vh_pca = torch.linalg.svd(H2_all - H_mean, full_matrices=False)
        V_pca = vh_pca[: min(max_d, vh_pca.shape[0])].T.contiguous()  # (768, 64)

        # 3. Random Orthonormal Carry basis (768 x 64)
        gen = torch.Generator().manual_seed(seed + 51515)
        q_rand, _ = torch.linalg.qr(torch.randn(flat_dim, max_d, generator=gen, dtype=torch.float32), mode="reduced")
        V_rand = q_rand.to(dev).contiguous()

    # 4. BPD Functional Carry basis (768 x 64): exact FIT-only VJP sensitivity d(CE_T)/d(h_2)
    #    on disturbed FIT states + exact failure-weighted disturbed-vs-clean carry shift!
    h2_req = h2_ifit_dist.detach().clone().requires_grad_(True)
    _, lseq_d = ad.rollout_from(h2_req, x_emb_ifit, rem_steps)
    lg_T = lseq_d[-1]
    loss_vec = F.cross_entropy(lg_T.reshape(-1, 4), y_ifit.reshape(-1), reduction="none").reshape(N, 16).mean(dim=-1)
    # Compute per-sample VJP efficiently in chunks of 16 via autograd on sum of random/unit-weighted or per-sample loop
    grads = []
    for i in range(N):
        (gi,) = torch.autograd.grad(loss_vec[i], h2_req, retain_graph=(i < N - 1))
        grads.append(gi[i].detach().reshape(-1))
    G_vjp = torch.stack(grads, dim=0)  # (N, 768)
    G_vjp_unit = G_vjp / G_vjp.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    with torch.no_grad():
        ok_d = exact_verifier(lg_T, y_ifit, "all_cells").unsqueeze(-1)
        fail_w = torch.where(ok_d, torch.full((N, 1), 0.25, device=dev), torch.ones((N, 1), device=dev))
        dH_causal = (h2_ifit_dist - h2_ifit_clean).reshape(N, -1)
        dH_unit = dH_causal / dH_causal.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        bpd_pool = torch.cat([fail_w * G_vjp_unit, fail_w * dH_unit], dim=0)
        _, _, vh_bpd = torch.linalg.svd(bpd_pool, full_matrices=False)
        V_bpd = vh_bpd[: min(max_d, vh_bpd.shape[0])].T.contiguous()  # (768, 64)

        # Shared FIT-only 16-action signed write library: top-8 orthonormal functional VJP repair directions (+ and -)
        _, _, vh_act = torch.linalg.svd(fail_w * G_vjp_unit, full_matrices=False)
        V_act_8 = vh_act[:8].contiguous()  # (8, 768)
        action_library = torch.cat([V_act_8, -V_act_8], dim=0).contiguous()  # (16, 768)

    return {
        "H_mean": H_mean,
        "Yc_mean": Yc_mean,
        "Y1_mean": Y1_mean,
        "V_coda": V_coda,
        "V_coda_prev": V_coda_prev,
        "V_bpd": V_bpd,
        "V_pca": V_pca,
        "V_rand": V_rand,
        "action_library": action_library,  # (16, 768) shared identically across ALL arms!
    }


def project_observation(
    interface: str,
    d: int,
    h_cur: torch.Tensor,
    y_cur: torch.Tensor,
    y_prev: torch.Tensor,
    bases: dict[str, Any],
) -> torch.Tensor:
    """Compute strictly d-dimensional observation sensor `z` for `interface` (or full 768 for oracle)."""
    N = h_cur.shape[0]
    h_f = h_cur.reshape(N, -1)
    y_f = y_cur.reshape(N, -1)
    yp_f = y_prev.reshape(N, -1)

    if interface == "full_state_oracle":
        return h_f - bases["H_mean"]
    if interface == "bpd_carry":
        return (h_f - bases["H_mean"]) @ bases["V_bpd"][:, :d]
    if interface == "pca_carry":
        return (h_f - bases["H_mean"]) @ bases["V_pca"][:, :d]
    if interface == "random_carry":
        return (h_f - bases["H_mean"]) @ bases["V_rand"][:, :d]
    if interface == "coda_readout":
        d_eff = min(d, bases["V_coda"].shape[1])
        return (y_f - bases["Yc_mean"]) @ bases["V_coda"][:, :d_eff]
    if interface == "coda_history":
        # Strictly matched total scalar slots `d`: L=2 passes x (d//2) dims each (d=1 falls back to 1-pass)!
        if d == 1:
            return (y_f - bases["Yc_mean"]) @ bases["V_coda"][:, :1]
        d_half = d // 2
        d_cur = d - d_half
        z_p = (yp_f - bases["Y1_mean"]) @ bases["V_coda_prev"][:, :d_half]
        z_c = (y_f - bases["Yc_mean"]) @ bases["V_coda"][:, :d_cur]
        return torch.cat([z_p, z_c], dim=1)
    raise ValueError(f"Unknown observation interface: {interface}")


# ---------------------------------------------------------------------------
# Section 3: Observability Atlas on One Root
# ---------------------------------------------------------------------------

def run_observability_atlas_single_root(
    ad: RecurrentCircuitNetAdapter,
    bases: dict[str, Any],
    x_ifit: torch.Tensor,
    y_ifit: torch.Tensor,
    x_query: torch.Tensor,
    y_query: torch.Tensor,
    h2_ifit_dist: torch.Tensor,
    h2_query_dist: torch.Tensor,
    seed: int,
    run_full_depth_jvp: bool = True,
) -> dict[str, Any]:
    """Compute Section 3 observability surface across d in {1..64} and T in {1..32} on one root."""
    dev = x_ifit.device
    with torch.no_grad():
        h0_if, xe_if = ad.prelude(x_ifit)
        st_if, lg_if = ad.rollout_from(h0_if, xe_if, 32)
        h0_qu, xe_qu = ad.prelude(x_query)
        st_qu, lg_qu = ad.rollout_from(h0_qu, xe_qu, 32)

        # Also roll out disturbed states from pass 2 -> pass 8 for sufficiency evaluation!
        st_if_d, lg_if_d = ad.rollout_from(h2_ifit_dist, xe_if, 6)
        st_qu_d, lg_qu_d = ad.rollout_from(h2_query_dist, xe_qu, 6)

        # Target evaluator scalar: true final verifier loss (CE_8) and binary failure indicator on disturbed states
        ce_if_d = F.cross_entropy(lg_if_d[-1].reshape(-1, 4), y_ifit.reshape(-1), reduction="none").reshape(-1, 16).mean(-1, keepdim=True)
        ce_qu_d = F.cross_entropy(lg_qu_d[-1].reshape(-1, 4), y_query.reshape(-1), reduction="none").reshape(-1, 16).mean(-1, keepdim=True)
        fail_if_d = (~exact_verifier(lg_if_d[-1], y_ifit, "all_cells")).float().unsqueeze(-1)
        fail_qu_d = (~exact_verifier(lg_qu_d[-1], y_query, "all_cells")).float().unsqueeze(-1)

        # Clean depth-accuracy trajectory across T in {1, 2, 4, 8, 16, 32}
        clean_acc_by_T = {
            str(T): round(float(exact_verifier(lg_qu[T], y_query, "all_cells").float().mean().item()), 6)
            for T in T_SWEEP
        }

        # 1. Dimension sweep at primary horizon T = 8 (closure pass 2->3 & sufficiency pass 2->8)
        interfaces = ("coda_readout", "coda_history", "bpd_carry", "pca_carry", "random_carry", "full_state_oracle")
        dim_surface: list[dict[str, Any]] = []
        for iface in interfaces:
            d_list = (768,) if iface == "full_state_oracle" else D_SWEEP
            for d in d_list:
                # Closure on disturbed transitions (t=2 -> t=3)
                zf_2 = project_observation(iface, d, st_if_d[0], lg_if_d[0], lg_if[1], bases).double()
                zf_3 = project_observation(iface, d, st_if_d[1], lg_if_d[1], lg_if_d[0], bases).double()
                zq_2 = project_observation(iface, d, st_qu_d[0], lg_qu_d[0], lg_qu[1], bases).double()
                zq_3 = project_observation(iface, d, st_qu_d[1], lg_qu_d[1], lg_qu_d[0], bases).double()

                # Fit ridge closure strictly on FIT (with mild ridge scaled to d for full_state_oracle)
                ridge_val = 1e-2 if d >= 64 else 1e-4
                coeff_cl = fit_closure(zf_2, zf_3, ridge=ridge_val)
                errs = closure_errors(zq_2, zq_3, coeff_cl)
                z3_norm = float(zq_3.norm(dim=-1).mean().clamp_min(1e-8).item())
                eta_mean_rel = float(errs.mean().item()) / z3_norm
                eta_p95_rel = float(torch.quantile(errs, 0.95).item()) / z3_norm
                eta_max_rel = float(errs.max().item()) / z3_norm

                # Empirical evaluator sufficiency: FIT-only ridge predicting final verifier CE & failure prob!
                coeff_ce = fit_closure(zf_2, ce_if_d.double(), ridge=1e-1)
                ce_pred = torch.cat((zq_2, torch.ones_like(zq_2[:, :1])), dim=1) @ coeff_ce
                eps_ce_mae = float((ce_pred - ce_qu_d.double()).abs().mean().item())
                eps_ce_rmse = float((ce_pred - ce_qu_d.double()).square().mean().sqrt().item())

                coeff_fl = fit_closure(zf_2, fail_if_d.double(), ridge=1e-1)
                fl_pred = (torch.cat((zq_2, torch.ones_like(zq_2[:, :1])), dim=1) @ coeff_fl).clamp(0.0, 1.0)
                eps_fail_brier = float((fl_pred - fail_qu_d.double()).square().mean().item())
                eps_fail_err = float(((fl_pred >= 0.5).float() != fail_qu_d.double()).float().mean().item())

                # Sampled diagnostic July margin proxy (Delta=0.50, L_v=1.0; strictly diagnostic, NOT uniform cert!)
                margin_proxy = 0.50 - eps_fail_err - 1.0 * eta_mean_rel

                dim_surface.append({
                    "interface": iface,
                    "d": d,
                    "T": 8,
                    "closure_eta_rel_mean": round(eta_mean_rel, 6),
                    "closure_eta_rel_p95": round(eta_p95_rel, 6),
                    "closure_eta_rel_max": round(eta_max_rel, 6),
                    "sufficiency_ce_mae": round(eps_ce_mae, 6),
                    "sufficiency_ce_rmse": round(eps_ce_rmse, 6),
                    "sufficiency_fail_brier": round(eps_fail_brier, 6),
                    "sufficiency_fail_err": round(eps_fail_err, 6),
                    "july_margin_proxy_diagnostic": round(margin_proxy, 6),
                })

        # 2. Depth sweep across T in {1, 2, 4, 8, 16, 32} for d in {2, 8, 32} (measuring d*(T) growth!)
        depth_dim_surface: list[dict[str, Any]] = []
        for T in T_SWEEP:
            ce_if_T = F.cross_entropy(lg_if[T].reshape(-1, 4), y_ifit.reshape(-1), reduction="none").reshape(-1, 16).mean(-1, keepdim=True)
            ce_qu_T = F.cross_entropy(lg_qu[T].reshape(-1, 4), y_query.reshape(-1), reduction="none").reshape(-1, 16).mean(-1, keepdim=True)
            t_obs = min(2, T)
            t_prev = max(0, t_obs - 1)
            for iface in ("coda_readout", "coda_history", "bpd_carry", "pca_carry"):
                for d in (2, 8, 32):
                    zf = project_observation(iface, d, st_if[t_obs], lg_if[t_obs], lg_if[t_prev], bases).double()
                    zq = project_observation(iface, d, st_qu[t_obs], lg_qu[t_obs], lg_qu[t_prev], bases).double()
                    cf = fit_closure(zf, ce_if_T.double(), ridge=1e-1)
                    pred = torch.cat((zq, torch.ones_like(zq[:, :1])), dim=1) @ cf
                    mae = float((pred - ce_qu_T.double()).abs().mean().item())
                    # Closure at step (T-1 -> T)
                    if T >= 1:
                        z_f0 = project_observation(iface, d, st_if[T - 1], lg_if[T - 1], lg_if[max(0, T - 2)], bases).double()
                        z_f1 = project_observation(iface, d, st_if[T], lg_if[T], lg_if[T - 1], bases).double()
                        z_q0 = project_observation(iface, d, st_qu[T - 1], lg_qu[T - 1], lg_qu[max(0, T - 2)], bases).double()
                        z_q1 = project_observation(iface, d, st_qu[T], lg_qu[T], lg_qu[T - 1], bases).double()
                        c_cl = fit_closure(z_f0, z_f1, ridge=1e-3)
                        er_T = closure_errors(z_q0, z_q1, c_cl)
                        eta_T = float(er_T.mean().item()) / float(z_q1.norm(dim=-1).mean().clamp_min(1e-8).item())
                    else:
                        eta_T = 0.0
                    depth_dim_surface.append({
                        "T": T, "interface": iface, "d": d,
                        "sufficiency_ce_mae": round(mae, 6),
                        "closure_eta_rel_mean": round(eta_T, 6),
                    })

        # 3. Same-context approximate hidden-fiber audit & nonlinear Coda recomputation along linear null vector!
        Y2_qu = lg_qu_d[0].reshape(-1, 64)
        Y3_qu = lg_qu_d[1].reshape(-1, 64)
        ok_qu_8 = exact_verifier(lg_qu_d[-1], y_query, "all_cells")
        dists = torch.cdist(Y2_qu, Y2_qu)
        dists.fill_diagonal_(1e9)
        nn_idx = dists.argmin(dim=-1)
        obs_gap = dists[torch.arange(len(nn_idx), device=dev), nn_idx]
        next_gap = (Y3_qu - Y3_qu[nn_idx]).norm(dim=-1)
        ver_disagree = (ok_qu_8 != ok_qu_8[nn_idx]).float().mean().item()
        # Take closest 16 approximate Coda fiber pairs
        top16 = torch.topk(obs_gap, k=16, largest=False).indices
        approx_fiber_audit = {
            "closest16_coda_obs_gap_mean": round(float(obs_gap[top16].mean().item()), 6),
            "closest16_next_coda_gap_mean": round(float(next_gap[top16].mean().item()), 6),
            "closest16_next_over_cur_ratio": round(float((next_gap[top16] / obs_gap[top16].clamp_min(1e-8)).mean().item()), 4),
            "closest16_verifier_disagreement_rate": round(float((ok_qu_8[top16] != ok_qu_8[nn_idx[top16]]).float().mean().item()), 6),
            "all_pairs_nn_verifier_disagreement": round(float(ver_disagree), 6),
        }

    # 4. Local linear Coda null perturbation + ACTUAL NONLINEAR Coda recomputation (pass 2 -> pass 8)
    #    & Matrix-free JVP finite-time expansion spectrum across T in {1, 2, 4, 8, 16, 32}!
    jvp_spectrum_by_T: dict[str, Any] = {}
    nonlinear_null_audit: dict[str, Any] = {}
    if run_full_depth_jvp:
        h2_one = st_qu[2][:1].detach()
        xe_one = xe_qu[:1].detach()
        # Exact linear Jacobian of Coda at h2_one: J_coda (64, 768)
        J_coda = torch.autograd.functional.jacobian(lambda h: ad.coda(h).reshape(-1), h2_one).reshape(64, -1)
        gen_n = torch.Generator().manual_seed(seed + 71717)
        cand = torch.randn(h2_one.shape, generator=gen_n, dtype=torch.float32).to(dev)
        dose_nl = 0.05 * float(h2_one.norm().item())
        q_null = null_direction(J_coda.double(), cand.double(), dose_nl).float()
        with torch.no_grad():
            y2_base = ad.coda(h2_one)
            y2_pert = ad.coda(h2_one + q_null)
            _, lseq_b = ad.rollout_from(h2_one, xe_one, 6)
            _, lseq_p = ad.rollout_from(h2_one + q_null, xe_one, 6)
            nl_gap_t2 = float((y2_pert - y2_base).norm().item() / y2_base.norm().clamp_min(1e-12).item())
            nl_gap_t3 = float((lseq_p[1] - lseq_b[1]).norm().item() / lseq_b[1].norm().clamp_min(1e-12).item())
            nl_gap_t8 = float((lseq_p[-1] - lseq_b[-1]).norm().item() / lseq_b[-1].norm().clamp_min(1e-12).item())
        nonlinear_null_audit = {
            "linear_null_dose_rel_state": 0.05,
            "linear_null_jvp_at_t2": float((J_coda @ q_null.reshape(-1)).norm().item()),
            "actual_nonlinear_coda_rel_gap_t2": round(nl_gap_t2, 6),
            "actual_nonlinear_coda_rel_gap_t3": round(nl_gap_t3, 6),
            "actual_nonlinear_coda_rel_gap_t8": round(nl_gap_t8, 6),
            "leakage_amplification_t8_over_t2": round(nl_gap_t8 / max(nl_gap_t2, 1e-8), 4),
        }

        # Matrix-free JVP finite-time observability/expansion spectrum across T in {1, 2, 4, 8, 16, 32}
        n_dirs = 16
        q_dirs, _ = torch.linalg.qr(torch.randn(ad.carry_flat_dim, n_dirs, generator=gen_n), mode="reduced")
        q_dirs = q_dirs.T.to(dev).reshape(n_dirs, 1, 16, 48)
        # Single rollout JVP up to T=32 captures ALL horizons T in {1, 2, 4, 8, 16, 32} simultaneously!
        resp_by_T: dict[int, list[torch.Tensor]] = {T: [] for T in T_SWEEP}
        h0_one = st_qu[0][:1].detach()
        for j in range(n_dirs):
            _, dy_all = ad.state_jvp(h0_one, xe_one, q_dirs[j], n_steps=32)
            for T in T_SWEEP:
                resp_by_T[T].append(dy_all[T].detach().reshape(-1))
        for T in T_SWEEP:
            K_mat = torch.stack(resp_by_T[T], dim=1).double()  # (64, 16)
            sv = torch.linalg.svdvals(K_mat).cpu().numpy()
            p_s = (sv**2) / max(float((sv**2).sum()), 1e-24)
            eff_r = float(math.exp(-np.sum(p_s * np.log(np.maximum(p_s, 1e-30)))))
            jvp_spectrum_by_T[str(T)] = {
                "sigma_max": round(float(sv[0]), 6),
                "sigma_min_16": round(float(sv[-1]), 6),
                "frob_norm": round(float(np.sqrt((sv**2).sum())), 6),
                "effective_rank": round(eff_r, 4),
                "top5_singular_values": [round(float(x), 5) for x in sv[:5]],
            }

    return {
        "clean_acc_by_T": clean_acc_by_T,
        "dim_surface_T8": dim_surface,
        "depth_dim_surface": depth_dim_surface,
        "approx_fiber_audit": approx_fiber_audit,
        "nonlinear_null_audit": nonlinear_null_audit,
        "jvp_spectrum_by_T": jvp_spectrum_by_T,
    }


# ---------------------------------------------------------------------------
# Section 4: Causal Confinement Controller (10 Arms, Shared Action Library, Exact 1% Dose)
# ---------------------------------------------------------------------------

def run_causal_confinement_single_root(
    ad: RecurrentCircuitNetAdapter,
    bases: dict[str, Any],
    x_ifit: torch.Tensor,
    y_ifit: torch.Tensor,
    x_query: torch.Tensor,
    y_query: torch.Tensor,
    h2_ifit_dist: torch.Tensor,
    h2_query_dist: torch.Tensor,
    seed: int,
    x_query_clean5: torch.Tensor | None = None,
    y_query_clean5: torch.Tensor | None = None,
    d_obs: int = 8,
    horizon: int = 8,
    boundary_pass: int = 2,
    actuation_rel_dose: float = 0.01,
) -> dict[str, Any]:
    """Run all 10 causal confinement arms on one root with IDENTICAL shared action library & controller capacity."""
    dev = x_ifit.device
    rem = horizon - boundary_pass
    A_lib = bases["action_library"]  # (16, 768)
    n_actions = int(A_lib.shape[0])
    x_cln = x_query_clean5 if x_query_clean5 is not None else x_query
    y_cln = y_query_clean5 if y_query_clean5 is not None else y_query

    with torch.no_grad():
        h0_if, xe_if = ad.prelude(x_ifit)
        st_if_cln, lg_if_cln = ad.rollout_from(h0_if, xe_if, horizon)
        h0_qu, xe_qu = ad.prelude(x_query)
        st_qu_shift, lg_qu_shift = ad.rollout_from(h0_qu, xe_qu, horizon)
        h0_c5, xe_c5 = ad.prelude(x_cln)
        st_qu_cln, lg_qu_cln = ad.rollout_from(h0_c5, xe_c5, horizon)

        # Clean 5-blank, Shifted 8-blank, & Disturbed Query references
        qu_cln_ok = exact_verifier(lg_qu_cln[-1], y_cln, "all_cells")
        qu_shift_ok = exact_verifier(lg_qu_shift[-1], y_query, "all_cells")
        st_qu_dist, lg_qu_dist = ad.rollout_from(h2_query_dist, xe_qu, rem)
        qu_dist_ok = exact_verifier(lg_qu_dist[-1], y_query, "all_cells")
        qu_dist_ce = float(F.cross_entropy(lg_qu_dist[-1].reshape(-1, 4), y_query.reshape(-1)).item())

        # Disturbed FIT baseline & exact per-action FIT utility table U_fit (N_ifit, 16)
        st_if_dist, lg_if_dist = ad.rollout_from(h2_ifit_dist, xe_if, rem)
        if_dist_ok = exact_verifier(lg_if_dist[-1], y_ifit, "all_cells").float()
        if_dist_ce = F.cross_entropy(lg_if_dist[-1].reshape(-1, 4), y_ifit.reshape(-1), reduction="none").reshape(-1, 16).mean(-1)

        N_if = x_ifit.shape[0]
        U_fit = torch.zeros(N_if, n_actions, dtype=torch.float64, device=dev)
        for a_idx in range(n_actions):
            dir_a = A_lib[a_idx].unsqueeze(0).expand(N_if, -1).reshape_as(h2_ifit_dist)
            h_act, _ = apply_matched_state_actuation(h2_ifit_dist, dir_a, rel_dose=actuation_rel_dose)
            _, lg_a = ad.rollout_from(h_act, xe_if, rem)
            ok_a = exact_verifier(lg_a[-1], y_ifit, "all_cells").float()
            ce_a = F.cross_entropy(lg_a[-1].reshape(-1, 4), y_ifit.reshape(-1), reduction="none").reshape(-1, 16).mean(-1)
            # Net verifier utility + smooth CE improvement (FIT-only!)
            U_fit[:, a_idx] = ((ok_a - if_dist_ok) + 0.35 * (if_dist_ce - ce_a)).double()

        # Open-loop fixed best action chosen strictly on FIT
        fixed_best_idx = int(U_fit.mean(dim=0).argmax().item())

        def _eval_chosen_actions(
            act_idx_dist: torch.Tensor, act_idx_cln: torch.Tensor
        ) -> dict[str, Any]:
            # Apply on disturbed query puzzles
            dirs_d = A_lib[act_idx_dist].reshape_as(h2_query_dist)
            h_d_act, dose_d = apply_matched_state_actuation(h2_query_dist, dirs_d, rel_dose=actuation_rel_dose)
            _, lg_d_act = ad.rollout_from(h_d_act, xe_qu, rem)
            ok_d_act = exact_verifier(lg_d_act[-1], y_query, "all_cells")
            ce_d_act = float(F.cross_entropy(lg_d_act[-1].reshape(-1, 4), y_query.reshape(-1)).item())
            p_vs_dist = paired_recovery_corruption(qu_dist_ok, ok_d_act)
            p_vs_cln = paired_recovery_corruption(qu_cln_ok, ok_d_act)

            # Apply on UNPERTURBED clean 5-blank query puzzles (safety & clean corruption check!)
            dirs_c = A_lib[act_idx_cln].reshape_as(st_qu_cln[boundary_pass])
            h_c_act, dose_c = apply_matched_state_actuation(st_qu_cln[boundary_pass], dirs_c, rel_dose=actuation_rel_dose)
            _, lg_c_act = ad.rollout_from(h_c_act, xe_c5, rem)
            ok_c_act = exact_verifier(lg_c_act[-1], y_cln, "all_cells")
            p_clean_safety = paired_recovery_corruption(qu_cln_ok, ok_c_act)
            n_cln_tot = int(qu_cln_ok.numel())
            n_cln_ok0 = max(int(qu_cln_ok.sum().item()), 1)
            return {
                "delivery_failed": False,
                "disturbed_exact_acc": round(p_vs_dist["after_acc"], 6),
                "gain_vs_disturbed_pp": round(100.0 * p_vs_dist["delta_acc"], 4),
                "disturbed_recovered": p_vs_dist["recovered_count"],
                "disturbed_corrupted": p_vs_dist["corrupted_count"],
                "disturbed_ce": round(ce_d_act, 6),
                "gap_to_clean_ref_pp": round(100.0 * p_vs_cln["delta_acc"], 4),
                "clean_after_exact_acc": round(p_clean_safety["after_acc"], 6),
                "clean_gross_corruption_pp": round(100.0 * p_clean_safety["corrupted_count"] / n_cln_tot, 4),
                "clean_cond_corruption_pp": round(100.0 * p_clean_safety["corrupted_count"] / n_cln_ok0, 4),
                "dose_audit_disturbed": dose_d,
                "dose_audit_clean": dose_c,
                "unique_actions_used": int(torch.unique(act_idx_dist).numel()),
            }

        arms: dict[str, Any] = {}
        N_qu = x_query.shape[0]

        # 6 Sensor-Driven Arms (IDENTICAL FIT-only ridge controller mapping [z, 1] -> U_hat in R^16!)
        sensor_arms = [
            ("bpd_observer", "bpd_carry", d_obs, 0),
            ("coda_readout", "coda_readout", d_obs, 0),
            ("coda_history", "coda_history", d_obs, 1),
            ("pca_observer", "pca_carry", d_obs, 0),
            ("random_observer", "random_carry", d_obs, 0),
            ("full_state_oracle", "full_state_oracle", ad.carry_flat_dim, 0),
        ]
        for arm_name, iface, d_use, hist_bufs in sensor_arms:
            zf = project_observation(iface, d_use, h2_ifit_dist, lg_if_dist[0], lg_if_cln[boundary_pass - 1], bases).double()
            zq_d = project_observation(iface, d_use, h2_query_dist, lg_qu_dist[0], lg_qu_shift[boundary_pass - 1], bases).double()
            zq_c = project_observation(iface, d_use, st_qu_cln[boundary_pass], lg_qu_cln[boundary_pass], lg_qu_cln[boundary_pass - 1], bases).double()

            ridge_c = 10.0 if d_use > 64 else 1.0
            W_ctrl = fit_closure(zf, U_fit, ridge=ridge_c)
            pred_d = torch.cat((zq_d, torch.ones_like(zq_d[:, :1])), dim=1) @ W_ctrl
            pred_c = torch.cat((zq_c, torch.ones_like(zq_c[:, :1])), dim=1) @ W_ctrl
            act_d = pred_d.argmax(dim=-1)
            act_c = pred_c.argmax(dim=-1)

            res = _eval_chosen_actions(act_d, act_c)
            res["sensor_dim_d"] = d_use
            res["stored_history_buffers_charged"] = hist_bufs
            res["read_ports_charged"] = 1 + hist_bufs
            arms[arm_name] = res

            # Shuffled-observation matched sham (permute query observations of bpd_observer!)
            if arm_name == "bpd_observer":
                rng_s = np.random.default_rng(seed + 81818)
                perm_d = torch.from_numpy(rng_s.permutation(N_qu)).to(dev)
                perm_c = torch.from_numpy(rng_s.permutation(N_qu)).to(dev)
                shuf_res = _eval_chosen_actions(act_d[perm_d], act_c[perm_c])
                shuf_res["sensor_dim_d"] = d_use
                arms["shuffled_observation"] = shuf_res

        # Open-loop Fixed Best Action
        fb_d = torch.full((N_qu,), fixed_best_idx, dtype=torch.long, device=dev)
        arms["fixed_best_action"] = {**_eval_chosen_actions(fb_d, fb_d), "sensor_dim_d": 0, "fixed_action_idx": fixed_best_idx}

        # Dose-matched Random Action Sham
        rng_ra = np.random.default_rng(seed + 82828)
        ra_d = torch.from_numpy(rng_ra.integers(0, n_actions, size=N_qu)).to(dev)
        ra_c = torch.from_numpy(rng_ra.integers(0, n_actions, size=N_qu)).to(dev)
        arms["random_action_sham"] = {**_eval_chosen_actions(ra_d, ra_c), "sensor_dim_d": 0}

        # No-op Disturbed Diagnostic Baseline
        arms["no_op_disturbed"] = {
            "delivery_failed": False,
            "disturbed_exact_acc": round(float(qu_dist_ok.float().mean().item()), 6),
            "gain_vs_disturbed_pp": 0.0,
            "disturbed_recovered": 0,
            "disturbed_corrupted": 0,
            "disturbed_ce": round(qu_dist_ce, 6),
            "clean_after_exact_acc": round(float(qu_cln_ok.float().mean().item()), 6),
            "clean_gross_corruption_pp": 0.0,
            "clean_cond_corruption_pp": 0.0,
            "sensor_dim_d": 0,
        }

    return {
        "base_clean_exact_acc": round(float(qu_cln_ok.float().mean().item()), 6),
        "shifted_8blank_exact_acc": round(float(qu_shift_ok.float().mean().item()), 6),
        "disturbed_baseline_exact_acc": round(float(qu_dist_ok.float().mean().item()), 6),
        "disturbance_drop_pp": round(100.0 * float((qu_dist_ok.float().mean() - qu_cln_ok.float().mean()).item()), 4),
        "arms": arms,
    }


def _exact_sign_test_p(diffs: np.ndarray) -> tuple[int, int, int, float]:
    pos, neg, tie = int((diffs > 0).sum()), int((diffs < 0).sum()), int((diffs == 0).sum())
    nz = pos + neg
    if nz == 0:
        return pos, neg, tie, 1.0
    p = min(1.0, 2.0 * sum(math.comb(nz, j) for j in range(min(pos, neg) + 1)) * (0.5**nz))
    return pos, neg, tie, float(p)


def _paired_contrast(rows: list[dict[str, Any]], a: str, b: str, seed: int = 20261212) -> dict[str, Any]:
    diffs = np.array([r["confinement"]["arms"][a]["disturbed_exact_acc"] - r["confinement"]["arms"][b]["disturbed_exact_acc"] for r in rows], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = np.mean(rng.choice(diffs, size=(4000, len(diffs)), replace=True), axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    pos, neg, tie, pv = _exact_sign_test_p(diffs)
    return {
        "arm_a": a, "arm_b": b, "n_roots": len(rows),
        "mean_effect_acc": round(float(diffs.mean()), 6),
        "mean_effect_pp": round(100.0 * float(diffs.mean()), 4),
        "std_effect_pp": round(100.0 * float(diffs.std(ddof=1)), 4) if len(diffs) > 1 else 0.0,
        "root_bootstrap_95ci_pp": [round(100.0 * float(lo), 4), round(100.0 * float(hi), 4)],
        "positive_roots": pos, "negative_roots": neg, "tied_roots": tie,
        "exact_sign_test_p_two_sided": round(pv, 6),
        "per_root_effects_acc": [round(float(x), 6) for x in diffs],
    }


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, (m - rank) * pvals[idx]))
        adj[idx] = rmax
    return [round(float(x), 6) for x in adj]


def run_evalmath_dqc(dev_rows: list[dict[str, Any]], strongest_coda: str, out_dir: Path) -> dict[str, Any]:
    pilot_units = []
    for r in dev_rows:
        arms = r["confinement"]["arms"]
        eff = arms["bpd_observer"]["disturbed_exact_acc"] - arms[strongest_coda]["disturbed_exact_acc"]
        sh1 = arms["shuffled_observation"]["disturbed_exact_acc"] - arms["random_action_sham"]["disturbed_exact_acc"]
        pilot_units.append({"unit_id": r["root_id"], "paired_effect": f"{eff:.6f}", "sham_effects": [f"{sh1:.6f}"]})

    spec = {
        "schema_version": 1,
        "experiment_id": "DQC-LOOP-01-primary-causal-confinement-12dev",
        "independent_unit": "independently trained 8-pass recurrent model/world root",
        "alpha": "0.05",
        "scientific_min_effect": "0.10",
        "target_effect": "0.15",
        "measurement_resolution": f"{1.0 / 128.0:.6f}",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 4,
        "confirm_units_planned": 64,
        "pilot_from_development_only": True,
        "heldout_sealed": False,  # Per PROTOCOL.md Run D: honest heldout_sealed=false!
        "units_independent": True,
        "pilot": pilot_units,
    }
    p_in = out_dir / "evalmath_pilot_12dev.json"
    p_out = out_dir / "evalmath_preflight_12dev.json"
    p_in.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(DEFAULT_EVALMATH_PREFLIGHT), "--pilot", str(p_in), "--out", str(p_out), "--report", "--strict"],
        capture_output=True, text=True, timeout=30,
    )
    return {
        "exit_code": proc.returncode,
        "report": json.loads(p_out.read_text(encoding="utf-8")) if p_out.is_file() else None,
        "stderr": proc.stderr.strip(),
    }


def run_atlas_and_confinement(
    out_dir: Path,
    ckpt_cache_dir: Path,
    device_str: str = "cuda",
    n_fit: int = 12,
    n_dev: int = 12,
    epochs: int = 120,
    disturbance_rel_norm: float = 0.08,
    actuation_rel_dose: float = 0.01,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_cache_dir.mkdir(parents=True, exist_ok=True)
    configure_cpu_first_determinism(cpu_threads=2)

    guard = DQCResourceGuard(log_path=out_dir / "dqc_atlas_confinement_telemetry.jsonl")
    gpu_admission = guard.admit_gpu_if_requested(use_gpu=(device_str == "cuda"))
    guard.check("run_cd_start", check_gpu=(device_str == "cuda"))
    dev = torch.device(device_str)

    fit_roots = [derive_root_seed(ROOT_NAMESPACE_DQC, "run_cd_sudoku4_t8", "fit", i) for i in range(n_fit)]
    dev_roots = [derive_root_seed(ROOT_NAMESPACE_DQC, "run_cd_sudoku4_t8", "dev", i) for i in range(n_dev)]
    assert_disjoint_roots([r[0] for r in fit_roots], [r[0] for r in dev_roots])

    ledger = {
        "schema": "DQC-LOOP-01/root-ledger/v1",
        "namespace": ROOT_NAMESPACE_DQC,
        "horizon_T": 8,
        "boundary_pass": 2,
        "d_primary": 8,
        "disturbance_rel_norm": disturbance_rel_norm,
        "actuation_rel_dose": actuation_rel_dose,
        "confirmation_authorized": False,
        "heldout_sealed": False,
        "fit_roots": [{"root_id": r, "seed": s} for r, s in fit_roots],
        "dev_roots": [{"root_id": r, "seed": s} for r, s in dev_roots],
    }
    ledger_bytes = (json.dumps(ledger, indent=2) + "\n").encode("utf-8")
    (out_dir / "root_ledger.json").write_bytes(ledger_bytes)
    ledger_sha = hashlib.sha256(ledger_bytes).hexdigest()

    def _run_cohort(cohort_name: str, roots: list[tuple[str, int]], save_checkpoints_count: int = 0) -> list[dict[str, Any]]:
        partial_p = out_dir / f"{cohort_name}_roots_partial.json"
        rows: list[dict[str, Any]] = json.loads(partial_p.read_text(encoding="utf-8")) if partial_p.is_file() else []
        done = {r["root_id"] for r in rows}
        for idx, (rid, seed) in enumerate(roots):
            if rid in done:
                continue
            splits = build_dqc_root_splits(rid, seed)
            model, tinfo = train_t8_recurrent_model(
                splits["x_train"], splits["y_train"], seed=seed, device=dev, steps=8, epochs=epochs, guard=guard
            )
            ad = RecurrentCircuitNetAdapter(model)
            x_if, y_if = splits["x_ifit"].to(dev), splits["y_ifit"].to(dev)
            x_qu, y_qu = splits["x_query"].to(dev), splits["y_query"].to(dev)
            x_qu5, y_qu5 = splits["x_query_clean5"].to(dev), splits["y_query_clean5"].to(dev)

            with torch.no_grad():
                h0_if, xe_if = ad.prelude(x_if)
                st_if, _ = ad.rollout_from(h0_if, xe_if, 2)
                h1_if, h2_if = st_if[1], st_if[2]

                h0_qu, xe_qu = ad.prelude(x_qu)
                st_qu, _ = ad.rollout_from(h0_qu, xe_qu, 2)
                h2_qu = st_qu[2]

            # Unsupervised model-intrinsic K_{T-2} disturbance subspace (ZERO labels, ZERO Coda projection!)
            dist_basis, dist_coda_null_frac = build_model_intrinsic_k_basis(ad, x_if, seed=seed, rank=8, boundary_pass=2, horizon=8)
            h2_if_d, _, _ = generate_benign_disturbance(
                h2_if, ad, xe_if, y_if, subspace_seed=seed, sample_seed=seed + 1001,
                disturbance_rel_norm=disturbance_rel_norm, basis_override=dist_basis
            )
            h2_qu_d, _, _ = generate_benign_disturbance(
                h2_qu, ad, xe_qu, y_qu, subspace_seed=seed, sample_seed=seed + 2002,
                disturbance_rel_norm=disturbance_rel_norm, basis_override=dist_basis
            )

            bases = fit_observation_interfaces(ad, x_if, y_if, h2_if, h2_if_d, h1_if, xe_if, seed=seed)
            atlas = run_observability_atlas_single_root(
                ad, bases, x_if, y_if, x_qu, y_qu, h2_if_d, h2_qu_d, seed=seed,
                run_full_depth_jvp=(cohort_name == "dev" and idx < 4),
            )
            atlas["dist_basis_natural_coda_null_frac"] = round(dist_coda_null_frac, 6)
            conf = run_causal_confinement_single_root(
                ad, bases, x_if, y_if, x_qu, y_qu, h2_if_d, h2_qu_d, seed=seed,
                x_query_clean5=x_qu5, y_query_clean5=y_qu5,
                d_obs=8, horizon=8, boundary_pass=2, actuation_rel_dose=actuation_rel_dose,
            )

            # Save first few DEV checkpoints outside Git for Section 5 (Weight Geometry) & Section 6 (FRC)!
            ckpt_saved = None
            if cohort_name == "dev" and idx < save_checkpoints_count:
                cp = ckpt_cache_dir / f"dev_root_{idx:02d}.pt"
                torch.save({
                    "root_id": rid, "seed": seed,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "splits": splits,
                    "bases": {k: v.detach().cpu() for k, v in bases.items()},
                    "dist_basis": dist_basis.detach().cpu(),
                }, cp)
                ckpt_saved = str(cp)

            rows.append({
                "root_id": rid, "seed": seed,
                "train_info": tinfo,
                "split_hashes": splits["hashes"],
                "admissible_clean_60pct": bool(conf["base_clean_exact_acc"] >= 0.60),
                "atlas": atlas,
                "confinement": conf,
                "cached_ckpt_outside_git": ckpt_saved,
            })
            partial_p.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
            print(
                f"[{cohort_name} {idx+1:02d}/{len(roots):02d}] {rid} | clean5={conf['base_clean_exact_acc']:.3f} "
                f"sh8={conf['shifted_8blank_exact_acc']:.3f} dist={conf['disturbed_baseline_exact_acc']:.3f} | "
                f"bpd={conf['arms']['bpd_observer']['disturbed_exact_acc']:.3f} "
                f"coda={conf['arms']['coda_readout']['disturbed_exact_acc']:.3f} "
                f"chist={conf['arms']['coda_history']['disturbed_exact_acc']:.3f} "
                f"t={tinfo['train_seconds']:.1f}s",
                flush=True,
            )
            del model, bases
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            guard.check(f"{cohort_name}_root_{idx:02d}", check_gpu=(dev.type == "cuda"))
        return rows

    fit_rows = _run_cohort("fit", fit_roots, save_checkpoints_count=0)

    # Lock strongest Coda observer strictly on 12 FIT roots BEFORE dev!
    coda_fit_means = {
        c: float(np.mean([r["confinement"]["arms"][c]["disturbed_exact_acc"] for r in fit_rows]))
        for c in ("coda_readout", "coda_history")
    }
    strongest_coda = max(("coda_readout", "coda_history"), key=lambda c: coda_fit_means[c])
    fit_lock = {
        "schema": "DQC-LOOP-01/fit-coda-lock/v1",
        "root_ledger_sha256": ledger_sha,
        "n_fit_roots": len(fit_rows),
        "fit_admissible_60pct": sum(1 for r in fit_rows if r["admissible_clean_60pct"]),
        "fit_coda_means": {k: round(v, 6) for k, v in coda_fit_means.items()},
        "locked_strongest_coda_observer": strongest_coda,
        "locked_primary_contrast": f"bpd_observer vs {strongest_coda}",
    }
    (out_dir / "fit_coda_lock.json").write_text(json.dumps(fit_lock, indent=2) + "\n", encoding="utf-8")

    # Run 12 fresh independent DEV roots (saving first 6 checkpoints to scratch outside Git for §§5–6!)
    dev_rows = _run_cohort("dev", dev_roots, save_checkpoints_count=6)

    # Aggregate Section 3 Observability Atlas across 12 DEV roots
    dim_agg: list[dict[str, Any]] = []
    keys_dm = sorted({(x["interface"], x["d"]) for x in dev_rows[0]["atlas"]["dim_surface_T8"]})
    for iface, d_v in keys_dm:
        sub = [x for r in dev_rows for x in r["atlas"]["dim_surface_T8"] if x["interface"] == iface and x["d"] == d_v]
        dim_agg.append({
            "interface": iface, "d": d_v, "T": 8,
            "closure_eta_rel_mean": round(float(np.mean([x["closure_eta_rel_mean"] for x in sub])), 6),
            "closure_eta_rel_p95": round(float(np.mean([x["closure_eta_rel_p95"] for x in sub])), 6),
            "closure_eta_rel_max": round(float(np.max([x["closure_eta_rel_max"] for x in sub])), 6),
            "sufficiency_ce_mae": round(float(np.mean([x["sufficiency_ce_mae"] for x in sub])), 6),
            "sufficiency_fail_brier": round(float(np.mean([x["sufficiency_fail_brier"] for x in sub])), 6),
            "sufficiency_fail_err": round(float(np.mean([x["sufficiency_fail_err"] for x in sub])), 6),
            "july_margin_proxy_diagnostic": round(float(np.mean([x["july_margin_proxy_diagnostic"] for x in sub])), 6),
        })

    depth_dim_agg: list[dict[str, Any]] = []
    keys_dd = sorted({(x["T"], x["interface"], x["d"]) for x in dev_rows[0]["atlas"]["depth_dim_surface"]})
    for T_v, iface, d_v in keys_dd:
        sub = [x for r in dev_rows for x in r["atlas"]["depth_dim_surface"] if x["T"] == T_v and x["interface"] == iface and x["d"] == d_v]
        depth_dim_agg.append({
            "T": T_v, "interface": iface, "d": d_v,
            "sufficiency_ce_mae": round(float(np.mean([x["sufficiency_ce_mae"] for x in sub])), 6),
            "closure_eta_rel_mean": round(float(np.mean([x["closure_eta_rel_mean"] for x in sub])), 6),
        })

    # Aggregate JVP expansion spectrum & nonlinear null audit across audited dev roots
    jvp_rows = [r["atlas"]["jvp_spectrum_by_T"] for r in dev_rows if r["atlas"]["jvp_spectrum_by_T"]]
    jvp_agg = {}
    for T in T_SWEEP:
        ts = str(T)
        jvp_agg[ts] = {
            "mean_sigma_max": round(float(np.mean([x[ts]["sigma_max"] for x in jvp_rows])), 6),
            "mean_frob_norm": round(float(np.mean([x[ts]["frob_norm"] for x in jvp_rows])), 6),
            "mean_effective_rank": round(float(np.mean([x[ts]["effective_rank"] for x in jvp_rows])), 4),
        }
    nl_rows = [r["atlas"]["nonlinear_null_audit"] for r in dev_rows if r["atlas"]["nonlinear_null_audit"]]
    nl_agg = {k: round(float(np.mean([x[k] for x in nl_rows])), 6) for k in nl_rows[0].keys()} if nl_rows else {}
    fb_agg = {k: round(float(np.mean([r["atlas"]["approx_fiber_audit"][k] for r in dev_rows])), 6) for k in dev_rows[0]["atlas"]["approx_fiber_audit"].keys()}

    # Aggregate Section 4 Causal Confinement across 12 DEV roots (ITT!)
    arm_names = list(dev_rows[0]["confinement"]["arms"].keys())
    dev_arms_agg: dict[str, Any] = {}
    for aname in arm_names:
        accs = [r["confinement"]["arms"][aname]["disturbed_exact_acc"] for r in dev_rows]
        gains = [r["confinement"]["arms"][aname]["gain_vs_disturbed_pp"] for r in dev_rows]
        g_cor = [r["confinement"]["arms"][aname]["clean_gross_corruption_pp"] for r in dev_rows]
        c_cor = [r["confinement"]["arms"][aname]["clean_cond_corruption_pp"] for r in dev_rows]
        ces = [r["confinement"]["arms"][aname]["disturbed_ce"] for r in dev_rows]
        dev_arms_agg[aname] = {
            "sensor_dim_d": dev_rows[0]["confinement"]["arms"][aname]["sensor_dim_d"],
            "mean_disturbed_exact_acc": round(float(np.mean(accs)), 6),
            "std_disturbed_exact_acc": round(float(np.std(accs, ddof=1)), 6),
            "mean_gain_vs_disturbed_pp": round(float(np.mean(gains)), 4),
            "mean_disturbed_ce": round(float(np.mean(ces)), 6),
            "mean_clean_gross_corruption_pp": round(float(np.mean(g_cor)), 4),
            "max_clean_gross_corruption_pp": round(float(np.max(g_cor)), 4),
            "mean_clean_cond_corruption_pp": round(float(np.mean(c_cor)), 4),
        }

    # Statistical family & Holm-Bonferroni correction
    c_prim = _paired_contrast(dev_rows, "bpd_observer", strongest_coda, seed=121201)
    c_shuf = _paired_contrast(dev_rows, "bpd_observer", "shuffled_observation", seed=121202)
    c_pca = _paired_contrast(dev_rows, "bpd_observer", "pca_observer", seed=121203)
    c_rand = _paired_contrast(dev_rows, "bpd_observer", "random_observer", seed=121204)
    c_fix = _paired_contrast(dev_rows, "bpd_observer", "fixed_best_action", seed=121205)
    c_noop = _paired_contrast(dev_rows, "bpd_observer", "no_op_disturbed", seed=121206)
    c_orc = _paired_contrast(dev_rows, "full_state_oracle", "bpd_observer", seed=121207)
    fam = [c_prim, c_shuf, c_pca, c_rand]
    for obj, hp in zip(fam, _holm([c["exact_sign_test_p_two_sided"] for c in fam])):
        obj["holm_adjusted_p"] = hp

    evalmath_res = run_evalmath_dqc(dev_rows, strongest_coda, out_dir)

    receipt = {
        "schema": "DQC-LOOP-01/atlas-and-confinement/v1",
        "evidence_tier": "native_developmental_pilot",
        "device": device_str,
        "gpu_admission": gpu_admission,
        "root_ledger_sha256": ledger_sha,
        "fit_coda_lock": fit_lock,
        "dev_base_clean_exact_mean": round(float(np.mean([r["confinement"]["base_clean_exact_acc"] for r in dev_rows])), 6),
        "dev_disturbed_baseline_mean": round(float(np.mean([r["confinement"]["disturbed_baseline_exact_acc"] for r in dev_rows])), 6),
        "dev_admissible_60pct_count": sum(1 for r in dev_rows if r["admissible_clean_60pct"]),
        "section3_observability_atlas": {
            "dim_surface_T8": dim_agg,
            "depth_dim_surface": depth_dim_agg,
            "clean_acc_by_T_mean": {
                str(T): round(float(np.mean([r["atlas"]["clean_acc_by_T"][str(T)] for r in dev_rows])), 6) for T in T_SWEEP
            },
            "jvp_expansion_spectrum_by_T": jvp_agg,
            "approx_hidden_fiber_audit": fb_agg,
            "nonlinear_coda_null_audit": nl_agg,
        },
        "section4_causal_confinement_itt": {
            "summary_by_arm": dev_arms_agg,
            "primary_contrast": {
                **c_prim,
                "locked_strongest_coda": strongest_coda,
                "bpd_clean_gross_corruption_pp": dev_arms_agg["bpd_observer"]["mean_clean_gross_corruption_pp"],
                "passes_10pp_gain": bool(c_prim["mean_effect_pp"] >= 10.0),
                "passes_5pp_corruption": bool(dev_arms_agg["bpd_observer"]["mean_clean_gross_corruption_pp"] <= 5.0),
            },
            "secondary_contrasts": {
                "bpd_vs_shuffled_observation": c_shuf,
                "bpd_vs_pca_observer": c_pca,
                "bpd_vs_random_observer": c_rand,
                "bpd_vs_fixed_best_action": c_fix,
                "bpd_vs_no_op_disturbed": c_noop,
                "oracle_vs_bpd_observer": c_orc,
            },
        },
        "evalmath_preflight": evalmath_res,
        "telemetry": guard.summary(),
        "dev_roots": dev_rows,
        "fit_roots_summary": [
            {
                "root_id": r["root_id"],
                "base_clean": r["confinement"]["base_clean_exact_acc"],
                "disturbed_base": r["confinement"]["disturbed_baseline_exact_acc"],
                "bpd_acc": r["confinement"]["arms"]["bpd_observer"]["disturbed_exact_acc"],
                "coda_readout_acc": r["confinement"]["arms"]["coda_readout"]["disturbed_exact_acc"],
                "coda_history_acc": r["confinement"]["arms"]["coda_history"]["disturbed_exact_acc"],
            }
            for r in fit_rows
        ],
    }
    out_p = out_dir / "dqc_atlas_and_confinement_receipt.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "OK",
        "out": str(out_p),
        "primary_contrast": receipt["section4_causal_confinement_itt"]["primary_contrast"],
        "evalmath_exit": evalmath_res["exit_code"],
        "evalmath_verdict": evalmath_res["report"]["verdict"] if evalmath_res.get("report") else None,
        "telemetry": guard.summary(),
    }, indent=2))
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ckpt-cache-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--n-fit", type=int, default=12)
    p.add_argument("--n-dev", type=int, default=12)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--disturbance", type=float, default=0.08)
    p.add_argument("--dose", type=float, default=0.01)
    args = p.parse_args()
    run_atlas_and_confinement(
        out_dir=args.out_dir,
        ckpt_cache_dir=args.ckpt_cache_dir,
        device_str=args.device,
        n_fit=args.n_fit,
        n_dev=args.n_dev,
        epochs=args.epochs,
        disturbance_rel_norm=args.disturbance,
        actuation_rel_dose=args.dose,
    )


if __name__ == "__main__":
    main()
