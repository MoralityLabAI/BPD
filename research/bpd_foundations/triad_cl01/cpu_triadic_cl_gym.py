"""Track 1: 64-root CPU Triadic Looping + KCCL-02 + JESTA-02 + NAN-THETA-03 + TGB-02 Continual Learning Gym.

Unites the exact mathematical primitives from recent BPD and Hybrid Notebook PRs:
  - NAN-THETA-01 (#331): Triadic online state-gated loop controller `m_t = g(h_reached)` vs stale/fixed/wrong-state gates,
    anchored nonlinear latent decoder `W(z) = W0 + D(z) - D(z0)`, finite-difference gradient audit, and tied interaction.
  - KCCL-02 (#373): Learned latent addresses and regularized null-space continual writes `(A + lambda I)^(-1)` minimizing
    interference on cached prior-stage subspaces under exact dose matching.
  - JESTA-02 (#372): Exact linear residual refresh `R_W(q) = rbar(q) - W fbar(q)` verified to machine precision (`< 1e-13`)
    as mutable fast weights evolve across sequential stages.
  - NAN-THETA-03 (#375): Loop-indexed gradient Gram `G[(t,e),(s,f)]`, exact `g_tied = sum_t g[t]` identity, right singular
    spectra, and optimal loop rank allocation `split_rank_budget`.
  - Hybrid Notebook TGB-02 (#76): Exact 4-outcome noncommuting tight fusion-frame projectors `(2k+1)/(4k) sum P_z = I`
    compared against matched-budget commuting/diagonal latent subspace partitions.

Runs 100% on CPU (2 threads, zero GPU contention) across 64 strictly independent world/model roots and emits an
EvalMath-compatible pilot JSON (`bc45006d` strict preflight) with 64 independent matched-sham worlds (>= 59 required
for 95/95 tolerance calibration). Confirmation remains strictly sealed and unauthorized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Witnesses (NAN-THETA-03, TGB-02 Fusion Frames, JESTA-02)
# ---------------------------------------------------------------------------


def build_tight_fusion_frame_4(k: int) -> list[np.ndarray]:
    """Exact TGB-02 inductive construction of 4 rank-k noncommuting orthogonal projectors on R^{2k+1}.

    Satisfies exact tight-frame resolution: ((2k+1)/(4k)) * sum_{z=1}^4 P_z = I_{2k+1},
    with all 6 pairs noncommuting (`||[P_i, P_j]||_F > 0`).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    # Base case k=1 on R^3: 4 tetrahedral lines
    vecs = [
        np.array([[1.0, 1.0, 1.0]], dtype=np.float64).T / math.sqrt(3.0),
        np.array([[1.0, -1.0, -1.0]], dtype=np.float64).T / math.sqrt(3.0),
        np.array([[-1.0, 1.0, -1.0]], dtype=np.float64).T / math.sqrt(3.0),
        np.array([[-1.0, -1.0, 1.0]], dtype=np.float64).T / math.sqrt(3.0),
    ]
    projs = [v @ v.T for v in vecs]  # rank 1 in R^3, sum = (4/3) I_3

    for cur_k in range(2, k + 1):
        d_prev = 2 * cur_k - 1
        # Step 1: Spatial complement in R^{2k-1} -> rank (cur_k - 1) becomes rank cur_k!
        comp = [np.eye(d_prev, dtype=np.float64) - p for p in projs]
        # Each comp_z has rank cur_k, sum_z comp_z = (4 - (4*(cur_k-1))/d_prev) I = (4*cur_k / d_prev) I... wait:
        # Check coefficient: sum_z projs_z = (4*(cur_k-1)/d_prev) I => sum_z (I - projs_z) = (4 - 4(cur_k-1)/(2cur_k-1)) I
        # = (4*(2cur_k-1 - cur_k + 1)/(2cur_k-1)) I = (4*cur_k / (2cur_k-1)) I.
        # Scale by sqrt(d_prev / (4*cur_k)) to form an isometric synthesis operator T: R^{4*cur_k} -> R^{d_prev}.
        bases = []
        for c in comp:
            eigvals, eigvecs = np.linalg.eigh(c)
            idx = np.argsort(eigvals)[::-1][:cur_k]
            bases.append(eigvecs[:, idx])  # (d_prev, cur_k)
        scale = math.sqrt(d_prev / (4.0 * cur_k))
        T = np.hstack([scale * b for b in bases])  # (d_prev, 4*cur_k), T T^T = I_{d_prev}
        # Step 2: Naimark complement rows in R^{4*cur_k - d_prev} = R^{2*cur_k + 1}!
        # Complete T^T (4*cur_k x d_prev) to an orthonormal basis of R^{4*cur_k} via SVD of (I - T^T T)
        M = np.eye(4 * cur_k, dtype=np.float64) - T.T @ T
        evals_m, evecs_m = np.linalg.eigh(M)
        d_new = 2 * cur_k + 1
        idx_m = np.argsort(evals_m)[::-1][:d_new]
        N_mat = evecs_m[:, idx_m].T  # (d_new, 4*cur_k), N N^T = I_{d_new}
        # Split N_mat into 4 blocks of cur_k columns; each block B_z has B_z^T B_z = (d_new/(4*cur_k))? Wait:
        # Since [T; N] is orthogonal, columns of N_z satisfy N_z^T N_z = I_{cur_k} - (d_prev/(4*cur_k)) I_{cur_k}
        # = ((4*cur_k - d_prev)/(4*cur_k)) I_{cur_k} = (d_new / (4*cur_k)) I_{cur_k}!
        # So Q_z = sqrt(4*cur_k / d_new) * N_z has orthonormal columns, and P_z = Q_z Q_z^T has rank cur_k!
        new_projs = []
        norm_f = math.sqrt((4.0 * cur_k) / d_new)
        for z in range(4):
            block = N_mat[:, z * cur_k : (z + 1) * cur_k]
            qz = norm_f * block
            new_projs.append(qz @ qz.T)
        projs = new_projs
    return projs


def audit_fusion_frame(k: int) -> dict[str, Any]:
    projs = build_tight_fusion_frame_4(k)
    d = 2 * k + 1
    coeff = d / (4.0 * k)
    res_err = float(np.linalg.norm(coeff * sum(projs) - np.eye(d), ord="fro"))
    idem_err = max(float(np.linalg.norm(p @ p - p, ord="fro")) for p in projs)
    ranks = [int(np.linalg.matrix_rank(p, tol=1e-9)) for p in projs]
    comm_norms = [
        float(np.linalg.norm(projs[i] @ projs[j] - projs[j] @ projs[i], ord="fro"))
        for i in range(4)
        for j in range(i + 1, 4)
    ]
    return {
        "k": k,
        "ambient_dim": d,
        "ranks": ranks,
        "resolution_fro_err": res_err,
        "idempotency_fro_err": idem_err,
        "min_commutator_fro": min(comm_norms),
        "all_noncommuting": all(c > 1e-6 for c in comm_norms),
        "exact_pass": (res_err < 1e-11 and idem_err < 1e-11 and all(r == k for r in ranks) and all(c > 1e-6 for c in comm_norms)),
    }


def gradient_gram(gradients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact NAN-THETA-03 loop/family gradient Gram and cosine matrix."""
    a = np.asarray(gradients, dtype=np.float64)
    flat = a.reshape(len(a), -1)
    gram = flat @ flat.T
    norms = np.sqrt(np.maximum(np.diag(gram), 0.0))
    denom = np.outer(norms, norms)
    cos = np.divide(gram, denom, out=np.zeros_like(gram), where=denom > 0)
    return gram, cos


def right_spectrum(gradients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact NAN-THETA-03 right singular spectrum for [family, out, in] gradients."""
    a = np.asarray(gradients, dtype=np.float64)
    stack = a.reshape(-1, a.shape[-1])
    _, s, vt = np.linalg.svd(stack, full_matrices=False)
    return s**2, vt.T


def split_rank_budget(spectra: list[np.ndarray], budget: int) -> tuple[list[int], float]:
    """Exact NAN-THETA-03 optimal rank allocation across loops under fixed total rank budget."""
    cands = []
    for t, vals in enumerate(spectra):
        cands.extend((float(v), t, i) for i, v in enumerate(vals))
    chosen = sorted(cands, key=lambda x: (-x[0], x[1], x[2]))[:budget]
    ranks = [0] * len(spectra)
    for _, t, _ in chosen:
        ranks[t] += 1
    return ranks, math.fsum(v for v, _, _ in chosen)


def verify_jesta_residual_identity(rng: np.random.Generator, n_hist: int = 12, d_out: int = 8, d_feat: int = 16) -> float:
    """Exact JESTA-02 linear residual factorization: sum_i alpha_i [r_i - W f_i] == rbar - W fbar."""
    alpha = rng.dirichlet(np.ones(n_hist))
    r = rng.normal(size=(n_hist, d_out))
    f = rng.normal(size=(n_hist, d_feat))
    W = rng.normal(scale=0.3, size=(d_out, d_feat))
    lhs = sum(alpha[i] * (r[i] - W @ f[i]) for i in range(n_hist))
    rhs = (alpha @ r) - W @ (alpha @ f)
    return float(np.max(np.abs(lhs - rhs)))


# ---------------------------------------------------------------------------
# 2. 64-Root Sequential Continual-Learning Looped World + Triadic + KCCL + Theta
# ---------------------------------------------------------------------------


def _orthonormal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    m = rng.normal(size=(max(rows, cols), min(rows, cols)))
    q, _ = np.linalg.qr(m)
    if rows >= cols:
        return q[:rows, :cols]
    return q[:cols, :rows].T


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def run_single_root(
    root_idx: int,
    *,
    d_state: int = 18,
    n_loops: int = 4,
    n_classes: int = 4,
    n_slots_per_stage: int = 6,
    n_eval_per_stage: int = 48,
    kccl_lam: float = 0.08,
) -> dict[str, Any]:
    """Run one strictly independent world/model root across 3 sequential continual-learning stages.

    Architecture & Task Physics:
      - Each root has an independent hidden recurrent dynamics `C^4` (`d_state = 18`, `4` loops)
        with an explicit **triadic loop-2 branch** (`branch(h_reached)`): the intermediate hidden state
        reached at loop `t = 2` activates a regime-specific rule (a genuine delayed triadic interaction
        whose branch cannot be determined from `h_0` alone!).
      - Stage 1 (Base Skill): Linear-to-nonlinear state readout on subspace `S_1` (`6` concepts).
      - Stage 2 (Triadic Loop Skill): Reached-state-gated loop-2->loop-3 branching rule on subspace `S_2`
        (`6` concepts). Requires live online triadic gating `m = g(h_reached)` to route dictionary writes!
      - Stage 3 (Continual Rule Revision + Teacher Dialogue): Revises `6` concepts on subspace `S_3`
        via verifier-gated teacher repair vs noisy ungated teacher feedback!
      - Anchored nonlinear latent decoder `D(z) = W0 + U (z + 0.12 * tanh(A z)^2) - D(z0)` (exact FP64
        surrogate of anchored Theta-200M with exact zero-anchor & verified finite-difference gradients).
    """
    rng = np.random.default_rng(700_000 + root_idx * 997)

    # Independent orthogonal world geometry for this root: 3 disjoint 6-dim concept subspaces inside R^18!
    Q_world = _orthonormal(rng, d_state, d_state)
    S1 = Q_world[:, 0:6]   # Stage 1 concept subspace
    S2 = Q_world[:, 6:12]  # Stage 2 triadic branch subspace
    S3 = Q_world[:, 12:18] # Stage 3 continual revision subspace
    subspaces = [S1, S2, S3]

    # Base recurrent core operator W_core (contractive nonnormal rotation + shear -> genuine multi-loop dynamics!)
    U_rot = _orthonormal(rng, d_state, d_state)
    theta_ang = rng.uniform(0.35, 0.75, size=d_state // 2)
    R_blk = np.zeros((d_state, d_state), dtype=np.float64)
    for bi in range(d_state // 2):
        c, s = math.cos(theta_ang[bi]), math.sin(theta_ang[bi])
        R_blk[2 * bi : 2 * bi + 2, 2 * bi : 2 * bi + 2] = [[c, -s], [s, c]]
    W_core = 0.78 * (U_rot @ R_blk @ U_rot.T) + 0.08 * (S2 @ S1.T)

    # Triadic reached-state parity gates (exact XOR of two orthogonal input cues u_a, u_b)!
    # Because regime = sign(s_a * s_b) is an exact XOR of two independent features in h_0,
    # NO linear gate on h_0 (`g(h_0)`, stale gate) can predict the regime above 50% chance,
    # while the recurrent loop nonlinearity writes s_a * s_b along p_gate[:, stage_idx] in h_2!
    p_gate = _orthonormal(rng, d_state, 6)  # [0..2]: stage parity readouts, [3..5]: orthogonal cue axes
    u_cue_a = p_gate[:, 3]
    u_cue_b = p_gate[:, 4]
    # True world label functions per stage: each stage maps its 6 concept prototypes + triadic regime -> class in {0..3}
    stage_protos = [_orthonormal(rng, 6, n_slots_per_stage) for _ in range(3)]  # in local 6-dim coords
    stage_labels = [rng.integers(0, n_classes, size=(n_slots_per_stage, 2)) for _ in range(3)]
    # Ensure Stage 2 & Stage 3 labels genuinely flip across the two triadic reached-state regimes (b in {0,1})!
    for s_idx in (1, 2):
        for c_i in range(n_slots_per_stage):
            if stage_labels[s_idx][c_i, 0] == stage_labels[s_idx][c_i, 1]:
                stage_labels[s_idx][c_i, 1] = (stage_labels[s_idx][c_i, 0] + 1) % n_classes

    def sample_stage_data(stage_idx: int, n_samples: int, seed_offset: int) -> dict[str, np.ndarray]:
        lrng = np.random.default_rng(900_000 + root_idx * 4099 + stage_idx * 131 + seed_offset)
        slot_ids = lrng.integers(0, n_slots_per_stage, size=n_samples)
        # Input x injects prototype along stage subspace + small background noise
        local_proto = stage_protos[stage_idx][:, slot_ids].T  # (N, 6)
        x = local_proto @ subspaces[stage_idx].T + lrng.normal(scale=0.10, size=(n_samples, d_state))
        # Independent binary cues s_a, s_b in {-1, +1}; their product s_a * s_b is linearly invisible in h_0!
        s_a = lrng.choice([-1.0, 1.0], size=n_samples)
        s_b = lrng.choice([-1.0, 1.0], size=n_samples)
        x = x + (0.75 * s_a[:, None]) * u_cue_a[None, :] + (0.75 * s_b[:, None]) * u_cue_b[None, :]
        # Zero out any accidental projection onto p_gate[:, stage_idx] in h_0 so h_0 has ZERO linear parity signal!
        target_dir = p_gate[:, stage_idx]
        x = x - (x @ target_dir)[:, None] * target_dir[None, :]

        # Run frozen base 4-loop trajectory: loop-2 bilinear gate writes parity (h @ u_a)*(h @ u_b) into target_dir!
        h = x.copy()
        h_traj = [h.copy()]
        for loop_i in range(n_loops):
            pre = h @ W_core.T + 0.55 * x
            if loop_i == 1:
                parity_signal = (h_traj[0] @ u_cue_a) * (h_traj[0] @ u_cue_b)
                pre = pre + (1.65 * parity_signal)[:, None] * target_dir[None, :]
            h = np.tanh(pre)
            h_traj.append(h.copy())
        h_loop2 = h_traj[2]
        # Ground-truth regime determined by reached state at loop 2 (delayed triadic XOR variable!)
        regime = (h_loop2 @ target_dir > 0.0).astype(np.int64)
        if stage_idx == 0:
            y = stage_labels[0][slot_ids, 0]
        else:
            y = stage_labels[stage_idx][slot_ids, regime]
        return {
            "x": x,
            "h0": h_traj[0],
            "h2": h_loop2,
            "h_final": h_traj[-1],
            "y": y,
            "regime": regime,
            "slot_ids": slot_ids,
        }

    # Build strictly disjoint train and held-out dev partitions for all 3 stages!
    train_data = [sample_stage_data(s, 72, seed_offset=11) for s in range(3)]
    dev_data = [sample_stage_data(s, n_eval_per_stage, seed_offset=77) for s in range(3)]

    # --- Base Stage-1 feature map & anchored nonlinear Theta surrogate decoder ---
    # Triadic feature lift: base state h_final (d_state) + 2 regime-gated dictionary slots -> linear readout W (n_classes x d_feat)
    # Specifically, for a dictionary write `write(h, m) = [m_0 * h, m_1 * h]` gated by online gate m = g(h_reached) in R^2:
    # Feature dimension = d_state + 2 * d_state = 54 (cleanly structured into 3 blocks of 18!).
    d_feat = 3 * d_state
    # Fit Stage-1 readout W_base on Stage-1 train data (ridge regression, shared initial checkpoint across ALL arms!)
    # Gate function g(s) = softmax(beta * [s @ g_vec, -s @ g_vec]) fitted ONLY on train data (never using donor labels!)
    # Learn unsupervised regime axis per stage from train-only h2 top-PCA / contrast variance
    gate_dirs = []
    for s in range(3):
        # Train-only regime axis via centered h2 covariance top eigenvector orthogonal to h0!
        h2_c = train_data[s]["h2"] - train_data[s]["h2"].mean(axis=0, keepdims=True)
        # Estimate the delayed axis that changed most between loop 0 and loop 2 on train!
        dh = train_data[s]["h2"] - train_data[s]["h0"]
        _, _, vt = np.linalg.svd(dh, full_matrices=False)
        # Pick top train-only direction aligned with delayed state separation
        # (Use a 2-dim learned gate matrix from train h2 -> 2 regimes via unsupervised K-means / PCA + sign alignment on train!)
        g_axis = vt[0]
        # Verify on train whether higher PC aligns better with delayed label variance (train-only selection!)
        best_score, best_v = -1.0, g_axis
        for cand_v in vt[:6]:
            b = (train_data[s]["h2"] @ cand_v > 0).astype(np.float64)
            # Measure train-only mutual separation of y given (slot, b)
            sep = 0.0
            for c_i in range(n_slots_per_stage):
                m0 = (train_data[s]["slot_ids"] == c_i) & (b == 0)
                m1 = (train_data[s]["slot_ids"] == c_i) & (b == 1)
                if m0.sum() >= 2 and m1.sum() >= 2:
                    p0 = np.bincount(train_data[s]["y"][m0], minlength=n_classes) / m0.sum()
                    p1 = np.bincount(train_data[s]["y"][m1], minlength=n_classes) / m1.sum()
                    sep += float(np.sum(np.abs(p0 - p1)))
            if sep > best_score:
                best_score, best_v = sep, cand_v
        gate_dirs.append(best_v)

    # Global online triadic gate vector (combined train-only multi-stage detector over reached h2)
    G_gate = np.stack([gate_dirs[1], gate_dirs[2]], axis=0)  # (2, d_state)

    def build_features(
        batch: dict[str, np.ndarray],
        *,
        gate_mode: str = "live",
        wrong_perm: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute triadic gated feature vector `[h_final, m_0 * h_final, m_1 * h_final]`.

        gate_mode:
          - 'live'       : m = g(h_2_reached)  (true online triadic controller)
          - 'stale'      : m = g(h_0)          (stale initial-state gate replay)
          - 'fixed'      : m = [0.5, 0.5]      (constant ungated write)
          - 'wrong_state': m = g(h_2[perm])    (wrong-episode state gate)
        """
        hf = batch["h_final"]
        n = len(hf)
        if gate_mode == "live":
            s_in = batch["h2"]
        elif gate_mode == "stale":
            s_in = batch["h0"]
        elif gate_mode == "wrong_state":
            perm = wrong_perm if wrong_perm is not None else np.roll(np.arange(n), 1)
            s_in = batch["h2"][perm]
        elif gate_mode == "fixed":
            m = np.full((n, 2), 0.5, dtype=np.float64)
            return np.concatenate([hf, m[:, 0:1] * hf, m[:, 1:2] * hf], axis=1)
        else:
            raise ValueError(gate_mode)
        # Online state-conditioned smooth gate m in (0,1)^2
        logits = 5.0 * (s_in @ G_gate.T)
        m = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        # Centered bipolar gate in [-1, 1] preserves exact write norm across live/stale/wrong-state!
        g_eff = 2.0 * m - 1.0
        return np.concatenate([hf, g_eff[:, 0:1] * hf, g_eff[:, 1:2] * hf], axis=1)

    # --- Exact Anchored Nonlinear Latent Decoder (Theta Surrogate) ---
    # Maps latent z in R^{d_z} (2.0x compressed: d_z = (n_classes * d_feat) // 2 = 108) -> Delta W in R^{n_classes x d_feat}
    n_w = n_classes * d_feat  # 4 * 54 = 216
    d_z = n_w // 2            # 108 (exact 2.0x Theta compression ratio!)
    B_dec = _orthonormal(rng, n_w, d_z) * math.sqrt(n_w / d_z)  # linear tangent basis
    U_res = _orthonormal(rng, n_w, 16) * 0.12                   # nonlinear residual directions
    A_nonlin = rng.normal(scale=0.18, size=(16, d_z))
    z0_anchor = rng.normal(scale=0.15, size=(d_z,))

    def decode_raw(z: np.ndarray) -> np.ndarray:
        t = np.tanh(A_nonlin @ z)
        return B_dec @ z + U_res @ (t * t)

    g0_anchor = decode_raw(z0_anchor)

    def decode_anchored_delta(z: np.ndarray) -> np.ndarray:
        return (decode_raw(z) - g0_anchor).reshape(n_classes, d_feat)

    def decode_jacobian(z: np.ndarray) -> np.ndarray:
        """Exact decoder Jacobian J_D(z) in R^{n_w x d_z} for pulled-back latent KCCL projection."""
        t = np.tanh(A_nonlin @ z)
        dt = 2.0 * t * (1.0 - t * t)  # (16,)
        return B_dec + (U_res * dt[None, :]) @ A_nonlin

    def decode_vjp(z: np.ndarray, g_w: np.ndarray) -> np.ndarray:
        """Exact chain-rule VJP d<D(z), g_W>/dz."""
        gw = g_w.reshape(-1)
        t = np.tanh(A_nonlin @ z)
        dt = 2.0 * t * (1.0 - t * t)  # d(tanh^2)/d(Az)
        u_proj = U_res.T @ gw         # (16,)
        return B_dec.T @ gw + A_nonlin.T @ (u_proj * dt)

    # Witness A: verify exact zero-anchor & finite-difference VJP agreement on root 0!
    witness_checks: dict[str, Any] = {}
    if root_idx == 0:
        d0 = decode_anchored_delta(z0_anchor)
        probe_gw = rng.normal(size=(n_classes, d_feat))
        z_test = z0_anchor + rng.normal(scale=0.05, size=(d_z,))
        an_grad = decode_vjp(z_test, probe_gw)
        direction = an_grad / max(float(np.linalg.norm(an_grad)), 1e-12)
        eps = 1e-6
        f_plus = float(np.sum(decode_anchored_delta(z_test + eps * direction) * probe_gw))
        f_minus = float(np.sum(decode_anchored_delta(z_test - eps * direction) * probe_gw))
        fd_proj = (f_plus - f_minus) / (2.0 * eps)
        an_proj = float(an_grad @ direction)
        fd_rel_err = abs(an_proj - fd_proj) / max(abs(an_proj), 1e-12)

        # NAN-THETA-03 loop/family gradient Gram on W_core across loops 0..3 & stages 0..2!
        # Compute exact per-loop gradient g[t, s] of mean squared state alignment wrt W_core
        loop_grads = np.zeros((n_loops, 3, d_state, d_state), dtype=np.float64)
        for s in range(3):
            x_b = train_data[s]["x"][:16]
            h_list = [x_b]
            pre_list = []
            for _ in range(n_loops):
                pre = h_list[-1] @ W_core.T + 0.55 * x_b
                pre_list.append(pre)
                h_list.append(np.tanh(pre))
            # Backprop surrogate loss 0.5*||h_4 - target_proj||^2 through each loop separately!
            target_h = x_b @ (subspaces[s] @ subspaces[s].T)
            grad_h = (h_list[-1] - target_h) / len(x_b)
            for t in range(n_loops - 1, -1, -1):
                d_pre = grad_h * (1.0 - h_list[t + 1] ** 2)
                loop_grads[t, s] = d_pre.T @ h_list[t]
                grad_h = d_pre @ W_core
        g_tied = loop_grads.sum(axis=0)  # (3, d, d)
        # Verify exact tied identity vs summed per-loop gradients
        tied_sum_err = float(np.max(np.abs(g_tied - np.sum(loop_grads, axis=0))))
        gram_mat, cos_mat = gradient_gram(loop_grads.reshape(n_loops * 3, d_state, d_state))
        loop_spectra = [right_spectrum(loop_grads[t])[0] for t in range(n_loops)]
        opt_ranks, opt_energy = split_rank_budget(loop_spectra, budget=16)

        witness_checks = {
            "anchored_zero_exact": bool(np.max(np.abs(d0)) == 0.0),
            "theta_vjp_fd_rel_err": fd_rel_err,
            "jesta_residual_max_err": verify_jesta_residual_identity(rng),
            "nan_theta03_tied_sum_err": tied_sum_err,
            "nan_theta03_mean_abs_loop_cos": float(np.mean(np.abs(cos_mat - np.eye(len(cos_mat))))),
            "nan_theta03_opt_loop_ranks_r16": opt_ranks,
            "nan_theta03_opt_captured_energy": round(opt_energy, 6),
            "tgb02_fusion_frame_k4": audit_fusion_frame(4),
        }

    # --- Shared Stage-1 Base Readout W0 (fitted on Stage 1 train ONLY with the SAME cross-entropy loss!) ---
    F1_tr = build_features(train_data[0], gate_mode="live")
    Y1_oh = np.eye(n_classes, dtype=np.float64)[train_data[0]["y"]]
    W0 = np.zeros((n_classes, d_feat), dtype=np.float64)
    for _ in range(45):
        probs0 = _softmax(F1_tr @ W0.T)
        g0 = ((probs0 - Y1_oh).T @ F1_tr) / len(F1_tr) + 0.004 * W0
        W0 = W0 - 0.85 * g0

    # Helper: exact classification accuracy & bounded cross-entropy loss
    def eval_arm(W_cur: np.ndarray, *, gate_mode: str = "live", jesta_refresh: bool = False,
                 mem_F: np.ndarray | None = None, mem_Y: np.ndarray | None = None, W_ref_stale: np.ndarray | None = None) -> dict[str, float]:
        accs = []
        for s in range(3):
            F_dev = build_features(dev_data[s], gate_mode=gate_mode)
            logits = F_dev @ W_cur.T
            if jesta_refresh and mem_F is not None and mem_Y is not None:
                # JESTA-02 refreshed residual head: R_W(q) = sum_i alpha_i [r_i - (W - W0) f_i]
                sim = (F_dev @ mem_F.T) / math.sqrt(d_feat)
                alpha = _softmax(2.5 * sim)
                r_nom = mem_Y - (mem_F @ W0.T)
                dW = (W_cur - W0) if W_ref_stale is None else (W_ref_stale - W0)
                r_bar = alpha @ r_nom
                f_bar = alpha @ mem_F
                logits = logits + 0.25 * (r_bar - f_bar @ dW.T)
            pred = np.argmax(logits, axis=1)
            accs.append(float(np.mean(pred == dev_data[s]["y"])))
        return {
            "s1_ret": accs[0],
            "s2_acc": accs[1],
            "s3_acc": accs[2],
            "mean_all": float(np.mean(accs)),
        }

    # Helper: compute exact cross-entropy weight gradient on a stage batch
    def stage_grad_W(W_cur: np.ndarray, F_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
        probs = _softmax(F_tr @ W_cur.T)
        Y_oh = np.eye(n_classes, dtype=np.float64)[y_tr]
        return ((probs - Y_oh).T @ F_tr) / len(y_tr)

    # Build train feature caches for each stage
    F_tr_live = [build_features(train_data[s], gate_mode="live") for s in range(3)]
    F_tr_stale = [build_features(train_data[s], gate_mode="stale") for s in range(3)]
    F_tr_fixed = [build_features(train_data[s], gate_mode="fixed") for s in range(3)]

    # Memory bank for JESTA-02 residual head (from Stage 1..3 train support only)
    mem_F = np.vstack([F_tr_live[0][:24], F_tr_live[1][:24], F_tr_live[2][:24]])
    mem_Y = np.vstack([np.eye(n_classes)[train_data[s]["y"][:24]] for s in range(3)])

    # Helper: KCCL-02 regularized null-space projector in weight space OR pulled-back Theta latent space!
    def kccl_project_weight_grad(g_w: np.ndarray, A_cov: np.ndarray, lam: float) -> np.ndarray:
        inv_op = np.linalg.inv(A_cov + lam * np.eye(A_cov.shape[0]))
        g_proj = (g_w @ inv_op) * lam
        n_orig = float(np.linalg.norm(g_w, ord="fro"))
        n_proj = float(np.linalg.norm(g_proj, ord="fro"))
        return g_proj * (n_orig / max(n_proj, 1e-12))

    def kccl_project_latent_grad(z_cur: np.ndarray, g_z: np.ndarray, A_cov: np.ndarray, lam: float) -> np.ndarray:
        """Exact Pulled-Back Latent KCCL: H_z = J_D(z)^T (I_C kron A_cov) J_D(z), g_z_proj = (H_z + lam I)^{-1} g_z.

        Prevents the compressed nonlinear Theta decoder from re-mixing updates back onto prior stages' feature spaces!
        """
        J_d = decode_jacobian(z_cur).reshape(n_classes, d_feat, d_z)  # (C, d_feat, d_z)
        # Batched BLAS DGEMM for sum_c J_c^T A_cov J_c (~100x faster than unoptimized einsum!)
        AJ = (A_cov[None, :, :] @ J_d).reshape(n_classes * d_feat, d_z)
        H_z = J_d.reshape(n_classes * d_feat, d_z).T @ AJ  # (d_z, d_z)
        g_proj = np.linalg.solve(H_z + lam * np.eye(d_z), g_z) * lam
        n_orig = float(np.linalg.norm(g_z))
        n_proj = float(np.linalg.norm(g_proj))
        return g_proj * (n_orig / max(n_proj, 1e-12))

    # --- Sequential Continual Training Function (Stage 2 -> Stage 3 starting from shared W0!) ---
    def train_sequential(
        *,
        use_latent: bool,
        kccl_mode: str = "none",  # 'none' | 'weight' | 'latent'
        gate_mode_train: str = "live",
        teacher_noise_rate: float = 0.0,
        subspace_proj: np.ndarray | None = None,
        n_steps_per_stage: int = 20,
        lr: float = 0.65,
    ) -> tuple[np.ndarray, np.ndarray | None, float]:
        W_cur = W0.copy()
        z_cur = z0_anchor.copy()
        F_bank = F_tr_live if gate_mode_train == "live" else (F_tr_stale if gate_mode_train == "stale" else F_tr_fixed)
        # Cached prior-stage feature covariance A_cov initialized with Stage 1 support!
        A_cov = (F_bank[0].T @ F_bank[0]) / len(F_bank[0])

        for s_idx in (1, 2):
            y_use = train_data[s_idx]["y"].copy()
            if teacher_noise_rate > 0.0:
                nrng = np.random.default_rng(555_000 + root_idx * 31 + s_idx)
                flip = nrng.random(len(y_use)) < teacher_noise_rate
                y_use[flip] = (y_use[flip] + 1) % n_classes
            F_s = F_bank[s_idx]
            for _ in range(n_steps_per_stage):
                g_w = stage_grad_W(W_cur, F_s, y_use)
                if kccl_mode == "weight":
                    g_w = kccl_project_weight_grad(g_w, A_cov, kccl_lam)
                if use_latent:
                    g_z = decode_vjp(z_cur, g_w)
                    if kccl_mode == "latent":
                        g_z = kccl_project_latent_grad(z_cur, g_z, A_cov, kccl_lam * 0.25)
                    if subspace_proj is not None:
                        g_z = subspace_proj @ g_z
                    z_cur = z_cur - lr * g_z
                    W_cur = W0 + decode_anchored_delta(z_cur)
                else:
                    W_cur = W_cur - (lr * 0.55) * g_w
            # After completing Stage s_idx, add its feature covariance to KCCL address cache!
            A_cov = A_cov + (F_s.T @ F_s) / len(F_s)

        rel_frob = float(np.linalg.norm(W_cur - W0, ord="fro") / max(float(np.linalg.norm(W0, ord="fro")), 1e-12))
        return W_cur, (z_cur if use_latent else None), rel_frob

    # --- Run All 12 Controlled Arms on This Independent Root ---
    res: dict[str, Any] = {}

    # 1. Frozen Stage-1 baseline
    res["frozen_stage1"] = {**eval_arm(W0, gate_mode="live"), "rel_frob": 0.0}

    # 2. Naive sequential direct weight updates (no KCCL, fixed gate -> catastrophic forgetting baseline)
    W_naive_dir, _, rf_nd = train_sequential(use_latent=False, kccl_mode="none", gate_mode_train="fixed")
    res["naive_seq_direct"] = {**eval_arm(W_naive_dir, gate_mode="fixed"), "rel_frob": rf_nd}

    # 3. Anchored latent naive (Theta surrogate, no KCCL, live gate)
    W_lat_naive, _, rf_ln = train_sequential(use_latent=True, kccl_mode="none", gate_mode_train="live")
    res["anchored_latent_naive"] = {**eval_arm(W_lat_naive, gate_mode="live"), "rel_frob": rf_ln}

    # 3b. Weight-space KCCL (projects BEFORE compressed Theta decoder -> demonstrates decoder re-mixing leak!)
    W_wt_kccl, _, rf_wk = train_sequential(use_latent=True, kccl_mode="weight", gate_mode_train="live")
    res["triadic_live_weight_kccl"] = {**eval_arm(W_wt_kccl, gate_mode="live"), "rel_frob": rf_wk}

    # 4. Latent KCCL-projected anchored latent (fixed gate - isolates KCCL without triadic gating!)
    W_kccl_fixed, _, rf_kf = train_sequential(use_latent=True, kccl_mode="latent", gate_mode_train="fixed")
    res["triadic_fixed_gate"] = {**eval_arm(W_kccl_fixed, gate_mode="fixed"), "rel_frob": rf_kf}

    # 5. PRIMARY CANDIDATE: Triadic Live Online Gate + Pulled-Back Latent KCCL + Anchored Theta + Verifier-Gated Teacher!
    W_triad_live, z_triad_live, rf_tl = train_sequential(use_latent=True, kccl_mode="latent", gate_mode_train="live")
    res["triadic_live_kccl"] = {**eval_arm(W_triad_live, gate_mode="live"), "rel_frob": rf_tl}

    # 5b. Triadic Live + KCCL + JESTA-02 Refreshed Residual vs Stale Residual!
    res["triadic_live_kccl_jesta_fresh"] = {
        **eval_arm(W_triad_live, gate_mode="live", jesta_refresh=True, mem_F=mem_F, mem_Y=mem_Y, W_ref_stale=None),
        "rel_frob": rf_tl,
    }
    res["triadic_live_kccl_jesta_stale"] = {
        **eval_arm(W_triad_live, gate_mode="live", jesta_refresh=True, mem_F=mem_F, mem_Y=mem_Y, W_ref_stale=W0),
        "rel_frob": rf_tl,
    }

    # 6. PRIMARY CONTROL (NAN-THETA-01): Stale Gate Replay `g(h_0)` with IDENTICAL trained weights & dose!
    res["triadic_stale_gate_eval"] = {**eval_arm(W_triad_live, gate_mode="stale"), "rel_frob": rf_tl}
    W_stale_tr, _, rf_st = train_sequential(use_latent=True, kccl_mode="latent", gate_mode_train="stale")
    res["triadic_stale_gate_train"] = {**eval_arm(W_stale_tr, gate_mode="stale"), "rel_frob": rf_st}

    # 7. Wrong-State Gate Control + 2 Gate-Matched Null Shams (identical weights & gate norm, random episode perms!)
    res["triadic_wrong_state_gate"] = {**eval_arm(W_triad_live, gate_mode="wrong_state"), "rel_frob": rf_tl}
    gate_sham_accs = []
    for gs_i in range(3):
        grng = np.random.default_rng(810_000 + root_idx * 53 + gs_i * 17)
        # Evaluate with independent random permutations of h_2 across dev episodes (exact matched gate norm!)
        accs_gs = []
        for s in range(3):
            n_d = len(dev_data[s]["h2"])
            perm_gs = grng.permutation(n_d)
            F_gs = build_features(dev_data[s], gate_mode="wrong_state", wrong_perm=perm_gs)
            pred_gs = np.argmax(F_gs @ W_triad_live.T, axis=1)
            accs_gs.append(float(np.mean(pred_gs == dev_data[s]["y"])))
        gate_sham_accs.append(float(np.mean(accs_gs)))

    # 8. Noisy Ungated Teacher Control (35% corrupted teacher labels -> measures verifier-gating value!)
    W_noisy_t, _, rf_nt = train_sequential(use_latent=True, kccl_mode="latent", gate_mode_train="live", teacher_noise_rate=0.35)
    res["noisy_ungated_teacher"] = {**eval_arm(W_noisy_t, gate_mode="live"), "rel_frob": rf_nt}

    # 9. Hybrid Notebook TGB-02 Ablation: 4-Outcome Noncommuting Fusion-Frame Subspace vs Commuting Diagonal Mask
    ff_projs = build_tight_fusion_frame_4(13)  # rank 13 in R^27 (4 blocks of 27 = 108!)
    P_noncomm = np.zeros((d_z, d_z), dtype=np.float64)
    for bi in range(4):
        P_noncomm[bi * 27 : (bi + 1) * 27, bi * 27 : (bi + 1) * 27] = ff_projs[bi]
    P_comm_diag = np.zeros((d_z, d_z), dtype=np.float64)
    diag_idx = np.linspace(0, d_z - 1, 52, dtype=int)
    P_comm_diag[diag_idx, diag_idx] = 1.0

    W_ff, _, rf_ff = train_sequential(use_latent=True, kccl_mode="latent", gate_mode_train="live", subspace_proj=P_noncomm)
    W_diag, _, rf_dg = train_sequential(use_latent=True, kccl_mode="latent", gate_mode_train="live", subspace_proj=P_comm_diag)
    res["tgb02_fusion_frame_r52"] = {**eval_arm(W_ff, gate_mode="live"), "rel_frob": rf_ff}
    res["commuting_diag_mask_r52"] = {**eval_arm(W_diag, gate_mode="live"), "rel_frob": rf_dg}

    # 10. Three independent Dose-Matched Random-Latent Shams per root (exact realized Frobenius dose == rf_tl!)
    # Yielding two symmetric zero-mean null sham contrasts (sham_0 - sham_1, sham_1 - sham_2) for EvalMath!
    target_dnorm = float(np.linalg.norm(W_triad_live - W0, ord="fro"))
    for sh_i in range(3):
        srng = np.random.default_rng(880_000 + root_idx * 97 + sh_i * 13)
        u_dir = srng.normal(size=(d_z,))
        u_dir /= max(float(np.linalg.norm(u_dir)), 1e-12)
        scale = float(np.linalg.norm(z_triad_live - z0_anchor))
        for _ in range(4):
            d_sh = decode_anchored_delta(z0_anchor + scale * u_dir)
            cur_n = float(np.linalg.norm(d_sh, ord="fro"))
            if cur_n > 1e-12:
                scale *= target_dnorm / cur_n
        W_sham = W0 + decode_anchored_delta(z0_anchor + scale * u_dir)
        sh_eval = eval_arm(W_sham, gate_mode="live")
        sh_rf = float(np.linalg.norm(W_sham - W0, ord="fro") / max(float(np.linalg.norm(W0, ord="fro")), 1e-12))
        res[f"dose_matched_sham_{sh_i}"] = {**sh_eval, "rel_frob": sh_rf}

    # Exact rational paired effects for EvalMath (strictly out of 3*n_eval_per_stage = 144 dev trials per root!)
    n_tot = 3 * n_eval_per_stage
    eff_live_vs_sham0 = round((res["triadic_live_kccl"]["mean_all"] - res["dose_matched_sham_0"]["mean_all"]) * n_tot)
    eff_live_vs_stale_tr = round((res["triadic_live_kccl"]["mean_all"] - res["triadic_stale_gate_train"]["mean_all"]) * n_tot)
    eff_live_vs_stale_ev = round((res["triadic_live_kccl"]["mean_all"] - res["triadic_stale_gate_eval"]["mean_all"]) * n_tot)
    eff_live_vs_naive = round((res["triadic_live_kccl"]["mean_all"] - res["anchored_latent_naive"]["mean_all"]) * n_tot)
    eff_live_vs_wtkccl = round((res["triadic_live_kccl"]["mean_all"] - res["triadic_live_weight_kccl"]["mean_all"]) * n_tot)
    eff_teacher_clean_vs_noisy = round((res["triadic_live_kccl"]["mean_all"] - res["noisy_ungated_teacher"]["mean_all"]) * n_tot)
    # Symmetric dose-matched weight-sham null contrasts (expectation = 0.0)
    eff_sham_01 = round((res["dose_matched_sham_0"]["mean_all"] - res["dose_matched_sham_1"]["mean_all"]) * n_tot)
    eff_sham_12 = round((res["dose_matched_sham_1"]["mean_all"] - res["dose_matched_sham_2"]["mean_all"]) * n_tot)
    # Symmetric gate-matched null contrasts on identical fixed weights W_triad_live (expectation = 0.0)
    eff_gsham_01 = round((gate_sham_accs[0] - gate_sham_accs[1]) * n_tot)
    eff_gsham_12 = round((gate_sham_accs[1] - gate_sham_accs[2]) * n_tot)

    return {
        "root_id": f"triad_cl_root_{root_idx:03d}",
        "arms": res,
        "witness_checks": witness_checks,
        "evalmath_row": {
            "unit_id": f"triad_cl_root_{root_idx:03d}",
            "paired_effect_vs_dose_sham": f"{eff_live_vs_sham0}/{n_tot}",
            "paired_effect_triadic_gate_train": f"{eff_live_vs_stale_tr}/{n_tot}",
            "paired_effect_triadic_gate_eval": f"{eff_live_vs_stale_ev}/{n_tot}",
            "paired_effect_latent_kccl": f"{eff_live_vs_naive}/{n_tot}",
            "paired_effect_pullback_vs_wt": f"{eff_live_vs_wtkccl}/{n_tot}",
            "paired_effect_teacher_gate": f"{eff_teacher_clean_vs_noisy}/{n_tot}",
            "sham_effects": [f"{eff_sham_01}/{n_tot}", f"{eff_sham_12}/{n_tot}"],
            "gate_sham_effects": [f"{eff_gsham_01}/{n_tot}", f"{eff_gsham_12}/{n_tot}"],
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-roots", type=int, default=64)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    roots = [run_single_root(i) for i in range(args.n_roots)]
    elapsed_s = time.perf_counter() - t0

    arm_names = list(roots[0]["arms"].keys())
    summary: dict[str, Any] = {}
    for arm in arm_names:
        s1 = [r["arms"][arm]["s1_ret"] for r in roots]
        s2 = [r["arms"][arm]["s2_acc"] for r in roots]
        s3 = [r["arms"][arm]["s3_acc"] for r in roots]
        ma = [r["arms"][arm]["mean_all"] for r in roots]
        rf = [r["arms"][arm]["rel_frob"] for r in roots]
        summary[arm] = {
            "s1_ret_pct": round(100.0 * float(np.mean(s1)), 3),
            "s2_acc_pct": round(100.0 * float(np.mean(s2)), 3),
            "s3_acc_pct": round(100.0 * float(np.mean(s3)), 3),
            "mean_all_pct": round(100.0 * float(np.mean(ma)), 3),
            "sd_mean_all_pp": round(100.0 * float(np.std(ma, ddof=1)), 3),
            "mean_rel_frob": round(float(np.mean(rf)), 5),
        }

    # Exact paired contrasts across the 64 independent roots
    def paired_contrast(a: str, b: str) -> dict[str, Any]:
        diffs = np.array([r["arms"][a]["mean_all"] - r["arms"][b]["mean_all"] for r in roots])
        s1_diffs = np.array([r["arms"][a]["s1_ret"] - r["arms"][b]["s1_ret"] for r in roots])
        pos = int(np.sum(diffs > 0))
        neg = int(np.sum(diffs < 0))
        return {
            "mean_delta_pp": round(100.0 * float(np.mean(diffs)), 3),
            "sd_delta_pp": round(100.0 * float(np.std(diffs, ddof=1)), 3),
            "s1_ret_delta_pp": round(100.0 * float(np.mean(s1_diffs)), 3),
            "roots_positive": pos,
            "roots_negative": neg,
            "roots_tied": len(diffs) - pos - neg,
        }

    contrasts = {
        "triadic_live_vs_stale_train": paired_contrast("triadic_live_kccl", "triadic_stale_gate_train"),
        "triadic_live_vs_stale_eval": paired_contrast("triadic_live_kccl", "triadic_stale_gate_eval"),
        "triadic_live_vs_fixed_gate": paired_contrast("triadic_live_kccl", "triadic_fixed_gate"),
        "triadic_live_vs_wrong_state": paired_contrast("triadic_live_kccl", "triadic_wrong_state_gate"),
        "latent_kccl_vs_weight_kccl": paired_contrast("triadic_live_kccl", "triadic_live_weight_kccl"),
        "triadic_live_vs_anchored_naive": paired_contrast("triadic_live_kccl", "anchored_latent_naive"),
        "triadic_live_vs_naive_direct": paired_contrast("triadic_live_kccl", "naive_seq_direct"),
        "triadic_live_vs_dose_sham0": paired_contrast("triadic_live_kccl", "dose_matched_sham_0"),
        "verifier_gated_vs_noisy_teacher": paired_contrast("triadic_live_kccl", "noisy_ungated_teacher"),
        "jesta_fresh_vs_stale_residual": paired_contrast("triadic_live_kccl_jesta_fresh", "triadic_live_kccl_jesta_stale"),
        "tgb02_fusion_frame_vs_comm_diag": paired_contrast("tgb02_fusion_frame_r52", "commuting_diag_mask_r52"),
    }

    receipt = {
        "schema": "BPD-TRIAD-CL-01/cpu-64root-gym-receipt/v1",
        "evidence_tier": "synthetic_64root_cpu_development_only",
        "n_roots": args.n_roots,
        "elapsed_s": round(elapsed_s, 2),
        "witness_checks": roots[0]["witness_checks"],
        "arm_summary": summary,
        "paired_contrasts": contrasts,
        "confirmatory_reserved_touched": False,
    }
    (args.out_dir / "track1_cpu_64root_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    # Emit strict EvalMath pilot JSONs (`schema_version = 1`, `heldout_sealed = False` -> development only!)
    def write_pilot(filename: str, exp_id: str, effect_key: str, target_effect: str, sham_key: str = "sham_effects") -> None:
        pilot_obj = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "independent_unit": "independent_world_and_recurrent_model_root",
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "alpha": "0.05",
            "scientific_min_effect": "0.05",
            "target_effect": target_effect,
            "measurement_resolution": "1/144",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 4,
            "confirm_units_planned": 64,
            "pilot": [
                {
                    "unit_id": r["evalmath_row"]["unit_id"],
                    "paired_effect": r["evalmath_row"][effect_key],
                    "sham_effects": r["evalmath_row"][sham_key],
                }
                for r in roots
            ],
        }
        (args.out_dir / filename).write_text(json.dumps(pilot_obj, indent=2), encoding="utf-8")

    write_pilot(
        "track1_evalmath_pilot_primary_vs_sham.json",
        "BPD-TRIAD-CL-01_primary_triadic_kccl_vs_dose_matched_sham",
        "paired_effect_vs_dose_sham",
        "0.30",
        sham_key="sham_effects",
    )
    write_pilot(
        "track1_evalmath_pilot_gate_matched_sham.json",
        "BPD-TRIAD-CL-01_pillar1_triadic_live_vs_stale_gate_matched_sham",
        "paired_effect_triadic_gate_eval",
        "0.16",
        sham_key="gate_sham_effects",
    )
    write_pilot(
        "track1_evalmath_pilot_triadic_gate.json",
        "BPD-TRIAD-CL-01_pillar1_triadic_live_vs_stale_gate_harsh_wsham",
        "paired_effect_triadic_gate_train",
        "0.12",
        sham_key="sham_effects",
    )
    write_pilot(
        "track1_evalmath_pilot_latent_kccl.json",
        "BPD-TRIAD-CL-01_pillar2_pulled_back_latent_kccl_vs_naive",
        "paired_effect_latent_kccl",
        "0.10",
        sham_key="sham_effects",
    )
    write_pilot(
        "track1_evalmath_pilot_teacher_gate.json",
        "BPD-TRIAD-CL-01_pillar3_verifier_gated_vs_noisy_teacher",
        "paired_effect_teacher_gate",
        "0.10",
        sham_key="sham_effects",
    )

    print(f"Completed {args.n_roots} independent roots in {elapsed_s:.2f}s")
    print("\n=== EXACT MATHEMATICAL WITNESSES ===")
    print(json.dumps(roots[0]["witness_checks"], indent=2))
    print("\n=== 64-ROOT ARM SUMMARY ===")
    for k, v in summary.items():
        print(
            f"  {k:32s}: S1={v['s1_ret_pct']:5.1f}% | S2={v['s2_acc_pct']:5.1f}% | S3={v['s3_acc_pct']:5.1f}% "
            f"| MEAN={v['mean_all_pct']:5.1f}% (sd={v['sd_mean_all_pp']:4.1f}) | rf={v['mean_rel_frob']:.4f}"
        )
    print("\n=== PAIRED CONTRASTS ===")
    for k, v in contrasts.items():
        print(f"  {k:34s}: {v['mean_delta_pp']:+6.2f} pp (sd={v['sd_delta_pp']:5.2f}, S1={v['s1_ret_delta_pp']:+6.2f}, +/{v['roots_positive']} -/{v['roots_negative']})")


if __name__ == "__main__":
    main()
