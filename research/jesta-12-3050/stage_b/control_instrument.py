"""JESTA-12 Stage B: Independent INTACT/SADL Controllability Geometry Instrument.

Development-only instrument engineering & oracle headroom calibration (NO broad neural training).
Disjoint seed namespace: 26310000..26319999 (verified zero collisions across BPD research/).

Implements PROTOCOL.md Section B:
- Procedural controlled systems: stable 4D physical state, rank-2 action, horizons H in {1, 4, 8},
  4D independent predictable nuisance channels, non-orthogonal invertible observation gauge S in GL(8),
  switching/returning regimes (K=4 modes), 25% sensor dropouts.
- Paired controllable physical goals, paired nuisance-only goals (d_phys = 0), H=1 unreachable goals,
  and action-effect counterfactual goal swaps.
- Exact mathematical witnesses:
    1. Constrained-optimization gauge invariance under non-orthogonal S for full-rank (H=4,8) AND rank-deficient (H=1) C_H.
    2. Explicit witness that naive (S C_H C_H^T S^T)^+ fails gauge invariance when C_H is rank-deficient and S is non-orthogonal.
    3. Exact reachability residual separation and H=4,8 nullspace action-ambiguity energy optimality.
- 64-root oracle headroom & non-neural baseline calibration (privileged oracle_least_energy,
  causal_obs_ls, causal_subspace_ctrl, sham_metric0, sham_metric1, zero_action) + pinned EvalMath preflight.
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
import numpy as np

STAGE_B_DIR = Path(__file__).resolve().parent
PREFLIGHT_SHA = "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602"

D_PHYS = 4
D_NUIS = 4
D_OBS = D_PHYS + D_NUIS  # 8
D_ACT = 2
HORIZONS = (1, 4, 8)
K_MODES = 4
SUCCESS_TOL = 0.28
REACH_TOL = 1e-6


def controllability_matrix(A: np.ndarray, B: np.ndarray, H: int) -> np.ndarray:
    """C_H = [A^(H-1) B, A^(H-2) B, ..., B] of shape (d, H * m)."""
    d, m = B.shape
    blocks = []
    Ap = np.eye(d, dtype=np.float64)
    for _ in range(H):
        blocks.append(Ap @ B)
        Ap = Ap @ A
    return np.concatenate(blocks[::-1], axis=1)


def solve_min_energy_control(C_H: np.ndarray, d_target: np.ndarray, rcond: float = 1e-10) -> tuple[np.ndarray, float, float, bool]:
    """Solve min ||u||_2^2 s.t. C_H u = d_target via SVD pseudoinverse C_H^+ d_target.

    Returns (u_flat, energy, reach_residual, is_reachable).
    For invertible gauge S: C'_H = S C_H, d' = S d has identical feasible set
    {u : S C_H u = S d} = {u : C_H u = d}, so u^* = argmin ||u||_2 is strictly gauge-invariant
    even when C_H is rank-deficient and S is non-orthogonal!
    """
    U, s, Vt = np.linalg.svd(C_H, full_matrices=False)
    thresh = rcond * (s[0] if s.size else 1.0)
    keep = s > thresh
    if not np.any(keep):
        return np.zeros(C_H.shape[1], dtype=np.float64), float("inf"), float(np.linalg.norm(d_target)), False
    # Exact projection onto im(C_H) in ambient coordinates, then minimum-norm solution via SVD
    u_star = (Vt[keep].T / s[keep]) @ (U[:, keep].T @ d_target)
    residual = float(np.linalg.norm(C_H @ u_star - d_target))
    reachable = residual <= 1e-5 * max(1.0, float(np.linalg.norm(d_target)))
    energy = float(u_star @ u_star) if reachable else float("inf")
    return u_star, energy, residual, reachable


def exact_stage_b_unit_checks() -> dict:
    """Prove exact gauge invariance, rank-deficient pseudoinverse pitfall, reachability, and ambiguity."""
    rng = np.random.default_rng(26319999)
    A = np.linalg.qr(rng.normal(size=(D_PHYS, D_PHYS)))[0] * 0.72
    B = np.linalg.qr(rng.normal(size=(D_PHYS, D_ACT)))[0][:, :D_ACT] @ np.diag([1.1, 0.7])
    # Non-orthogonal invertible gauge S in GL(4), cond ~ 6
    S = np.linalg.qr(rng.normal(size=(D_PHYS, D_PHYS)))[0] @ np.diag([0.4, 0.9, 1.5, 2.4]) @ np.linalg.qr(rng.normal(size=(D_PHYS, D_PHYS)))[0]
    S_cond = float(np.linalg.cond(S))

    gauge_results = {}
    for H in HORIZONS:
        C = controllability_matrix(A, B, H)
        rank = int(np.linalg.matrix_rank(C))
        u_true = rng.normal(size=H * D_ACT)
        d = C @ u_true  # guaranteed reachable
        u1, e1, res1, ok1 = solve_min_energy_control(C, d)
        C_g = S @ C
        d_g = S @ d
        u2, e2, res2, ok2 = solve_min_energy_control(C_g, d_g)
        u_err = float(np.linalg.norm(u1 - u2))
        e_err = abs(e1 - e2)
        assert ok1 and ok2 and res1 < 1e-12 and res2 < 1e-12
        assert u_err < 1e-11 and e_err < 1e-11
        # Also compare against naive Moore-Penrose pseudoinverse d'^T (C' C'^T)^+ d'
        e_naive_orig = float(d @ np.linalg.pinv(C @ C.T) @ d)
        e_naive_gauge = float(d_g @ np.linalg.pinv(C_g @ C_g.T) @ d_g)
        naive_err = abs(e_naive_orig - e_naive_gauge)
        gauge_results[f"H_{H}"] = {
            "rank_C_H": rank,
            "constrained_u_diff": u_err,
            "constrained_energy_diff": e_err,
            "naive_gram_pinv_diff": naive_err,
            "min_energy": e1,
        }

    # Verify rank-deficient H=1: naive (S C C^T S^T)^+ breaks gauge invariance when S is non-orthogonal!
    # Wait: mathematically, for d = C u, (S C C^T S^T)^+ (S d) vs S^-T (C C^T)^+ d:
    # Actually d^T (C C^T)^+ d = ||C^+ d||^2 ONLY when C^+ is the Moore-Penrose inverse of C;
    # wait: (S C)^+ (S d) IS invariant, whereas for a GENERAL matrix M = C C^T, (S M S^T)^+ != S^-T M^+ S^-1!
    # Let's check BOTH d_g^T (C_g C_g^T)^+ d_g AND the operator identity ||(S M S^T)^+ - S^-T M^+ S^-1||!
    C1 = controllability_matrix(A, B, 1)
    M1 = C1 @ C1.T
    S_inv = np.linalg.inv(S)
    gram_pinv_op_err = float(np.linalg.norm(np.linalg.pinv(S @ M1 @ S.T) - S_inv.T @ np.linalg.pinv(M1) @ S_inv))
    assert gram_pinv_op_err > 0.1, "Expected rank-deficient Gram pinv operator non-equivariance under non-orthogonal S"

    # Unreachable target at H=1 strictly in ker(B^T)
    U1, _, _ = np.linalg.svd(C1, full_matrices=True)
    d_unreach = U1[:, D_ACT:] @ np.array([0.9, -0.7])
    _, e_unr, res_unr, ok_unr = solve_min_energy_control(C1, d_unreach)
    assert (not ok_unr) and math.isinf(e_unr) and res_unr > 0.5

    # Action ambiguity at H=4 and H=8: nullspace perturbation preserves goal with strictly larger energy
    amb_results = {}
    for H in (4, 8):
        CH = controllability_matrix(A, B, H)
        _, _, Vt = np.linalg.svd(CH, full_matrices=True)
        null_basis = Vt[D_PHYS:]  # shape (2H - 4, 2H)
        u_ref = rng.normal(size=H * D_ACT)
        d_ref = CH @ u_ref
        u_min, e_min, _, ok = solve_min_energy_control(CH, d_ref)
        v_null = null_basis[0] * 0.5
        u_alt = u_min + v_null
        goal_diff = float(np.linalg.norm(CH @ u_alt - d_ref))
        e_alt = float(u_alt @ u_alt)
        assert ok and goal_diff < 1e-12 and abs(e_alt - (e_min + float(v_null @ v_null))) < 1e-12
        amb_results[f"H_{H}"] = {
            "nullspace_dim": int(null_basis.shape[0]),
            "null_perturbation_goal_diff": goal_diff,
            "energy_min": e_min,
            "energy_with_null": e_alt,
        }

    return {
        "S_cond": S_cond,
        "gauge_invariance_by_horizon": gauge_results,
        "rank_deficient_H1_gram_pinv_operator_non_equivariance": gram_pinv_op_err,
        "H1_unreachable_flag_ok": not ok_unr,
        "H1_unreachable_residual": res_unr,
        "H1_unreachable_energy_is_inf": math.isinf(e_unr),
        "action_ambiguity_nullspace_check": amb_results,
    }


def make_root_system(root_idx: int):
    """Procedural controlled system for independent Stage B root (seeds 26310000..)."""
    rng = np.random.default_rng(26310000 + root_idx)
    # Physical template (4D state, rank-2 action, fast controllable timescale rho=0.62)
    A0 = np.linalg.qr(rng.normal(size=(D_PHYS, D_PHYS)))[0] * 0.62
    B0 = np.linalg.qr(rng.normal(size=(D_PHYS, D_ACT)))[0][:, :D_ACT] @ np.diag(rng.uniform(0.75, 1.25, size=D_ACT))
    # Independent predictable 4D nuisance dynamics (slow drift rho=0.94, zero control coupling)
    A_nuis = np.linalg.qr(rng.normal(size=(D_NUIS, D_NUIS)))[0] * 0.94
    # Non-orthogonal invertible observation gauge S in GL(8), cond ~ 4..5
    U_s = np.linalg.qr(rng.normal(size=(D_OBS, D_OBS)))[0]
    V_s = np.linalg.qr(rng.normal(size=(D_OBS, D_OBS)))[0]
    sv_s = np.geomspace(0.45, 2.0, D_OBS)
    S = U_s @ np.diag(sv_s) @ V_s.T
    S_inv = np.linalg.inv(S)
    return A0, B0, A_nuis, S, S_inv


def sample_world_modes(A0, B0, seed: int):
    rng = np.random.default_rng(seed)
    As = np.empty((K_MODES, D_PHYS, D_PHYS), dtype=np.float64)
    Bs = np.empty((K_MODES, D_PHYS, D_ACT), dtype=np.float64)
    for k in range(K_MODES):
        Ak = A0 + rng.normal(0.0, 0.09, size=(D_PHYS, D_PHYS))
        nrm = float(np.linalg.norm(Ak, ord=2))
        if nrm > 0.85:
            Ak = Ak * (0.85 / nrm)
        Bk = B0 + rng.normal(0.0, 0.14, size=(D_PHYS, D_ACT))
        sv = np.linalg.svd(Bk, compute_uv=False)
        if sv[-1] < 0.25:
            Bk = B0.copy()
        As[k] = Ak
        Bs[k] = Bk
    return As, Bs


def simulate_causal_trajectory(A0, B0, A_nuis, S, seed: int, T: int = 256, dropout: float = 0.25):
    """Simulate switching/returning controlled trajectory with nuisance & sensor dropouts."""
    As, Bs = sample_world_modes(A0, B0, seed)
    rng = np.random.default_rng(seed + 100000)
    # Variable-dwell switching/returning modes
    modes = []
    order = list(rng.permutation(K_MODES))
    j = 0
    while len(modes) < T:
        k = int(order[j]) if j < K_MODES else int(rng.choice([m for m in range(K_MODES) if m != modes[-1]]))
        dwell = min(T - len(modes), int(rng.integers(16, 33)))
        modes.extend([k] * dwell)
        j += 1
    modes = np.array(modes, dtype=np.int64)

    x = np.zeros((T + 1, D_PHYS), dtype=np.float64)
    n = np.zeros((T + 1, D_NUIS), dtype=np.float64)
    x[0] = rng.normal(0.0, 0.6, size=D_PHYS)
    n[0] = rng.normal(0.0, 0.9, size=D_NUIS)
    u = rng.normal(0.0, 0.85, size=(T, D_ACT))
    for t in range(T):
        k = modes[t]
        x[t + 1] = As[k] @ x[t] + Bs[k] @ u[t] + rng.normal(0.0, 0.04, size=D_PHYS)
        n[t + 1] = A_nuis @ n[t] + rng.normal(0.0, 0.08, size=D_NUIS)
    z_full = np.concatenate((x, n), axis=1)  # (T+1, 8)
    y_clean = z_full @ S.T
    y_obs = y_clean + rng.normal(0.0, 0.03, size=y_clean.shape)
    vis = rng.random(T + 1) >= dropout
    vis[0] = True
    y_obs_masked = np.where(vis[:, None], y_obs, 0.0)
    return dict(As=As, Bs=Bs, modes=modes, x=x, n=n, u=u, y_clean=y_clean, y_obs=y_obs_masked, vis=vis)


def fit_causal_obs_dynamics(trajs: list[dict], ridge: float = 1e-2):
    """Fit causal observation-space linear model y_{t+1} ~ A_hat y_t + B_hat u_t using ONLY consecutive visible pairs."""
    F_list, Y_list = [], []
    for tr in trajs:
        y, u, vis = tr["y_obs"], tr["u"], tr["vis"]
        both_vis = vis[:-1] & vis[1:]
        if np.any(both_vis):
            feat = np.concatenate((y[:-1][both_vis], u[both_vis]), axis=1)  # (m, 10)
            targ = y[1:][both_vis]  # (m, 8)
            F_list.append(feat)
            Y_list.append(targ)
    F_all = np.concatenate(F_list, axis=0)
    Y_all = np.concatenate(Y_list, axis=0)
    W_hat = np.linalg.solve(F_all.T @ F_all + ridge * np.eye(D_OBS + D_ACT), F_all.T @ Y_all).T  # (8, 10)
    A_hat = W_hat[:, :D_OBS]
    B_hat = W_hat[:, D_OBS:]
    # Stabilize spectral radius if needed
    ev = np.abs(np.linalg.eigvals(A_hat)).max()
    if ev > 0.96:
        A_hat = A_hat * (0.96 / ev)
    # Extract 4D controllable subspace via SVD of estimated H=4 controllability matrix
    C4_hat = controllability_matrix(A_hat, B_hat, 4)
    U_c, s_c, _ = np.linalg.svd(C4_hat, full_matrices=True)
    U_ctrl = U_c[:, :D_PHYS]  # (8, 4) orthonormal basis of estimated controllable subspace
    U_perp = U_c[:, D_PHYS:]  # (8, 4) orthogonal complement

    # Exact causal oblique projector onto V_ctrl parallel to the complementary A_hat-invariant
    # nuisance subspace V_nuis via 4x4 Sylvester decoupling: A11 X - X A22 = -A12.
    Q_blk = np.concatenate((U_ctrl, U_perp), axis=1)
    A_blk = Q_blk.T @ A_hat @ Q_blk
    A11 = A_blk[:D_PHYS, :D_PHYS]
    A12 = A_blk[:D_PHYS, D_PHYS:]
    A22 = A_blk[D_PHYS:, D_PHYS:]
    # Vectorized Sylvester solve: (I kron A11 - A22^T kron I) vec(X) = -vec(A12) (column-major)
    I4 = np.eye(D_PHYS, dtype=np.float64)
    K_sylv = np.kron(I4, A11) - np.kron(A22.T, I4)
    # Regularized least-squares fallback in case of near-resonant eigenvalues
    sv_k = np.linalg.svd(K_sylv, compute_uv=False)
    if sv_k[-1] > 1e-4:
        vec_X = np.linalg.solve(K_sylv, -A12.reshape(-1, order="F"))
    else:
        vec_X = np.linalg.lstsq(K_sylv, -A12.reshape(-1, order="F"), rcond=1e-3)[0]
    X_sylv = vec_X.reshape((D_PHYS, D_PHYS), order="F")
    L_oblique = U_ctrl.T - X_sylv @ U_perp.T  # (4, 8): L_oblique @ V_nuis == 0, L_oblique @ U_ctrl == I_4
    B_obl = L_oblique @ B_hat  # (4, 2)
    return A_hat, B_hat, U_ctrl, L_oblique, A11, B_obl, s_c


def subspace_preservation_score(U_est: np.ndarray, L_oblique: np.ndarray, S: np.ndarray) -> dict:
    """Measure overlap between estimated controllable projections and true physical vs nuisance subspaces."""
    Q_phys, _ = np.linalg.qr(S[:, :D_PHYS])  # (8, 4)
    Q_nuis, _ = np.linalg.qr(S[:, D_PHYS:])  # (8, 4)
    # Orthogonal projector U_est^T metrics
    ctrl_overlap = float(np.sum((Q_phys.T @ U_est) ** 2) / D_PHYS)
    nuis_leakage_orth = float(np.sum((Q_nuis.T @ U_est) ** 2) / D_PHYS)
    # Oblique projector L_oblique metrics: relative Frobenius leakage ||L Q_nuis||_F / ||L Q_phys||_F
    l_phys = float(np.linalg.norm(L_oblique @ Q_phys, ord="fro"))
    l_nuis = float(np.linalg.norm(L_oblique @ Q_nuis, ord="fro"))
    nuis_leakage_oblique = l_nuis / max(l_phys, 1e-12)
    return {
        "ctrl_subspace_preservation": ctrl_overlap,
        "nuis_leakage_orthogonal": nuis_leakage_orth,
        "nuis_leakage_oblique_ratio": nuis_leakage_oblique,
    }


def rollout_physical(A, B, x0, u_flat, H):
    x = x0.copy()
    u_seq = u_flat.reshape(H, D_ACT)
    for h in range(H):
        x = A @ x + B @ u_seq[h]
    return x


def eval_root(root_idx: int, smoke: bool = False) -> dict:
    A0, B0, A_nuis, S, S_inv = make_root_system(root_idx + (10000 if smoke else 0))
    base_fit = 26312000 + (10000 if smoke else 0) + root_idx * 4
    dev_seed = 26314000 + (10000 if smoke else 0) + root_idx

    # 4 disjoint fit trajectories (causal observation/action streams only!)
    fit_trajs = [simulate_causal_trajectory(A0, B0, A_nuis, S, base_fit + j, T=256) for j in range(4)]
    A_hat, B_hat, U_ctrl, L_oblique, A_obl, B_obl, sv_c4 = fit_causal_obs_dynamics(fit_trajs)
    sub_metrics = subspace_preservation_score(U_ctrl, L_oblique, S)

    # Fresh dev world with switching/returning regimes & sensor dropouts
    dev_traj = simulate_causal_trajectory(A0, B0, A_nuis, S, dev_seed, T=256)
    As, Bs, modes = dev_traj["As"], dev_traj["Bs"], dev_traj["modes"]
    rng_q = np.random.default_rng(26316000 + (10000 if smoke else 0) + root_idx)

    # Causal filtered observation estimate y_hat(t) using ONLY causal observations & A_hat, B_hat
    T_dev = len(modes)
    y_filt = np.zeros((T_dev + 1, D_OBS), dtype=np.float64)
    y_filt[0] = dev_traj["y_obs"][0]
    for t in range(T_dev):
        y_pred = A_hat @ y_filt[t] + B_hat @ dev_traj["u"][t]
        y_filt[t + 1] = dev_traj["y_obs"][t + 1] if dev_traj["vis"][t + 1] else y_pred

    # Two independent metric-shuffled sham permutations/rotations in 8D obs space
    Q_sham0 = np.linalg.qr(np.random.default_rng(26317000 + root_idx).normal(size=(D_OBS, D_OBS)))[0]
    Q_sham1 = np.linalg.qr(np.random.default_rng(26318000 + root_idx).normal(size=(D_OBS, D_OBS)))[0]

    arms = ("oracle_least_energy", "causal_oblique_ctrl", "causal_orth_subspace", "causal_obs_ls", "sham_metric0", "sham_metric1", "zero_action")
    stats = {
        a: {
            "ctrl_succ": [], "nuis_succ": [], "ctrl_energy_at_succ": [], "nuis_energy": [],
            "by_H": {H: [] for H in HORIZONS},
            "reach_scores": [], "reach_labels": [],
            "swap_sensitivity": [],
        }
        for a in arms
    }

    # Precompute causal controllability matrices
    C_obs_H = {H: controllability_matrix(A_hat, B_hat, H) for H in HORIZONS}
    C_sub_H = {H: U_ctrl.T @ C_obs_H[H] for H in HORIZONS}
    C_obl_H = {H: controllability_matrix(A_obl, B_obl, H) for H in HORIZONS}
    A_hat_pow = {H: np.linalg.matrix_power(A_hat, H) for H in HORIZONS}
    A_obl_pow = {H: np.linalg.matrix_power(A_obl, H) for H in HORIZONS}
    A_nuis_pow = {H: np.linalg.matrix_power(A_nuis, H) for H in HORIZONS}

    def predict_arm(arm: str, H: int, x_t, y_t_hat, y_goal, A_true, B_true):
        if arm == "oracle_least_energy":
            C_t = controllability_matrix(A_true, B_true, H)
            z_goal_true = S_inv @ y_goal
            x_goal_true = z_goal_true[:D_PHYS]
            d_phys = x_goal_true - np.linalg.matrix_power(A_true, H) @ x_t
            u_star, _, res, is_r = solve_min_energy_control(C_t, d_phys)
            if not is_r:
                u_star = np.zeros(H * D_ACT)
            score = -res / max(1e-8, float(np.linalg.norm(d_phys)))
            return u_star, score
        elif arm == "causal_oblique_ctrl":
            xi_t = L_oblique @ y_t_hat
            xi_g = L_oblique @ y_goal
            d_obl = xi_g - A_obl_pow[H] @ xi_t
            u_hat, _, res, _ = solve_min_energy_control(C_obl_H[H], d_obl, rcond=1e-4)
            nrm = float(np.linalg.norm(u_hat))
            if nrm > 8.0:
                u_hat = u_hat * (8.0 / nrm)
            score = -res / max(1e-8, float(np.linalg.norm(d_obl)))
            return u_hat, score
        elif arm == "causal_orth_subspace":
            d_obs = y_goal - A_hat_pow[H] @ y_t_hat
            d_sub = U_ctrl.T @ d_obs
            u_hat, _, res, _ = solve_min_energy_control(C_sub_H[H], d_sub, rcond=1e-4)
            nrm = float(np.linalg.norm(u_hat))
            if nrm > 8.0:
                u_hat = u_hat * (8.0 / nrm)
            score = -res / max(1e-8, float(np.linalg.norm(d_sub)))
            return u_hat, score
        elif arm == "causal_obs_ls":
            d_obs = y_goal - A_hat_pow[H] @ y_t_hat
            u_hat, _, res, _ = solve_min_energy_control(C_obs_H[H], d_obs, rcond=1e-4)
            nrm = float(np.linalg.norm(u_hat))
            if nrm > 8.0:
                u_hat = u_hat * (8.0 / nrm)
            score = -res / max(1e-8, float(np.linalg.norm(d_obs)))
            return u_hat, score
        elif arm in ("sham_metric0", "sham_metric1"):
            Q_sh = Q_sham0 if arm == "sham_metric0" else Q_sham1
            d_obs = Q_sh @ (y_goal - A_hat_pow[H] @ y_t_hat)
            u_hat, _, res, _ = solve_min_energy_control(C_obs_H[H], d_obs, rcond=1e-4)
            nrm = float(np.linalg.norm(u_hat))
            if nrm > 8.0:
                u_hat = u_hat * (8.0 / nrm)
            score = -res / max(1e-8, float(np.linalg.norm(d_obs)))
            return u_hat, score
        elif arm == "zero_action":
            return np.zeros(H * D_ACT), 0.0
        raise ValueError(arm)

    # Generate paired controllable & nuisance-only queries across H in {1, 4, 8}
    n_pairs_per_H = 4 if smoke else 24
    for H in HORIZONS:
        for _ in range(n_pairs_per_H):
            t0 = int(rng_q.integers(32, T_dev - H - 1))
            k_mode = int(modes[t0])
            A_k, B_k = As[k_mode], Bs[k_mode]
            x_t = dev_traj["x"][t0]
            n_t = dev_traj["n"][t0]
            y_t_hat = y_filt[t0]

            C_k = controllability_matrix(A_k, B_k, H)
            A_k_H = np.linalg.matrix_power(A_k, H)

            # Controllable physical goal (reachable by construction, nontrivial displacement in [0.6, 1.4])
            u_gen = rng_q.normal(0.0, 0.7, size=H * D_ACT)
            d_phys = C_k @ u_gen
            d_norm = float(np.linalg.norm(d_phys))
            target_mag = float(rng_q.uniform(0.6, 1.4))
            d_phys = d_phys * (target_mag / max(d_norm, 1e-6))
            x_goal_ctrl = A_k_H @ x_t + d_phys
            # Also add a strong random nuisance shift on controllable queries so nuisance is genuinely confounded!
            dn_shift = rng_q.normal(0.0, 0.9, size=D_NUIS)
            n_goal_ctrl = A_nuis_pow[H] @ n_t + dn_shift
            y_goal_ctrl = S @ np.concatenate((x_goal_ctrl, n_goal_ctrl))

            # Paired nuisance-only goal: ZERO physical displacement (x_goal == A_k^H x_t), strong nuisance shift!
            x_goal_nuis = A_k_H @ x_t
            dn_only = rng_q.normal(0.0, 1.2, size=D_NUIS)
            dn_only = dn_only * (float(rng_q.uniform(1.0, 2.0)) / max(float(np.linalg.norm(dn_only)), 1e-6))
            n_goal_nuis = A_nuis_pow[H] @ n_t + dn_only
            y_goal_nuis = S @ np.concatenate((x_goal_nuis, n_goal_nuis))

            # Counterfactual alternate controllable goal for swap test
            u_gen2 = rng_q.normal(0.0, 0.7, size=H * D_ACT)
            d_phys2 = C_k @ u_gen2
            d_phys2 = d_phys2 * (float(rng_q.uniform(0.6, 1.4)) / max(float(np.linalg.norm(d_phys2)), 1e-6))
            y_goal_swap = S @ np.concatenate((A_k_H @ x_t + d_phys2, n_goal_ctrl))

            for arm in arms:
                u_c, sc_c = predict_arm(arm, H, x_t, y_t_hat, y_goal_ctrl, A_k, B_k)
                x_end_c = rollout_physical(A_k, B_k, x_t, u_c, H)
                err_c = float(np.linalg.norm(x_end_c - x_goal_ctrl))
                ok_c = float(err_c <= SUCCESS_TOL)
                stats[arm]["ctrl_succ"].append(ok_c)
                stats[arm]["by_H"][H].append(ok_c)
                if ok_c > 0.5:
                    stats[arm]["ctrl_energy_at_succ"].append(float(u_c @ u_c))

                u_n, _ = predict_arm(arm, H, x_t, y_t_hat, y_goal_nuis, A_k, B_k)
                x_end_n = rollout_physical(A_k, B_k, x_t, u_n, H)
                err_n = float(np.linalg.norm(x_end_n - x_goal_nuis))
                # Nuisance rejection success: physical state stays at free evolution (<= SUCCESS_TOL)
                stats[arm]["nuis_succ"].append(float(err_n <= SUCCESS_TOL))
                stats[arm]["nuis_energy"].append(float(u_n @ u_n))

                # Counterfactual goal-swap sensitivity (only changing physical goal, keeping nuisance identical)
                u_sw, _ = predict_arm(arm, H, x_t, y_t_hat, y_goal_swap, A_k, B_k)
                x_end_sw = rollout_physical(A_k, B_k, x_t, u_sw, H)
                # Alignment of induced physical delta with intended goal swap delta
                delta_actual = x_end_sw - x_end_c
                delta_intended = d_phys2 - d_phys
                cos_sw = float(
                    (delta_actual @ delta_intended)
                    / max(1e-8, float(np.linalg.norm(delta_actual) * np.linalg.norm(delta_intended)))
                )
                stats[arm]["swap_sensitivity"].append(cos_sw)

                if H == 1:
                    stats[arm]["reach_scores"].append(sc_c)
                    stats[arm]["reach_labels"].append(1)

    # H=1 unreachable queries (purely orthogonal to im(B_k))
    for _ in range(n_pairs_per_H):
        t0 = int(rng_q.integers(32, T_dev - 2))
        k_mode = int(modes[t0])
        A_k, B_k = As[k_mode], Bs[k_mode]
        x_t = dev_traj["x"][t0]
        n_t = dev_traj["n"][t0]
        y_t_hat = y_filt[t0]
        U1, _, _ = np.linalg.svd(B_k, full_matrices=True)
        d_unr = U1[:, D_ACT:] @ rng_q.normal(size=D_PHYS - D_ACT)
        d_unr = d_unr * (float(rng_q.uniform(0.7, 1.4)) / max(float(np.linalg.norm(d_unr)), 1e-6))
        y_goal_unr = S @ np.concatenate((A_k @ x_t + d_unr, A_nuis @ n_t))
        for arm in arms:
            _, sc_u = predict_arm(arm, 1, x_t, y_t_hat, y_goal_unr, A_k, B_k)
            stats[arm]["reach_scores"].append(sc_u)
            stats[arm]["reach_labels"].append(0)

    def auroc(scores, labels):
        s = np.asarray(scores, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        pos = s[y == 1]
        neg = s[y == 0]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        # Mann-Whitney U
        diff = pos[:, None] - neg[None, :]
        return float(np.mean((diff > 0) + 0.5 * (diff == 0)))

    root_out = {"subspace_metrics": sub_metrics, "arms": {}}
    for arm in arms:
        st = stats[arm]
        ctrl_s = float(np.mean(st["ctrl_succ"]))
        nuis_s = float(np.mean(st["nuis_succ"]))
        # Primary closed-loop metric: geometric mean sqrt(ctrl * nuis) so zero_action scores 0.00!
        geom_s = math.sqrt(max(0.0, ctrl_s * nuis_s))
        combined_s = 0.5 * (ctrl_s + nuis_s)
        root_out["arms"][arm] = {
            "geom_success": geom_s,
            "combined_success": combined_s,
            "ctrl_success": ctrl_s,
            "nuis_rejection_success": nuis_s,
            "ctrl_success_H1": float(np.mean(st["by_H"][1])),
            "ctrl_success_H4": float(np.mean(st["by_H"][4])),
            "ctrl_success_H8": float(np.mean(st["by_H"][8])),
            "mean_energy_at_succ": float(np.mean(st["ctrl_energy_at_succ"])) if st["ctrl_energy_at_succ"] else None,
            "mean_spurious_nuis_energy": float(np.mean(st["nuis_energy"])),
            "reachability_auroc_H1": auroc(st["reach_scores"], st["reach_labels"]),
            "counterfactual_swap_cosine": float(np.mean(st["swap_sensitivity"])),
        }
    return root_out


def exact_two_sided_sign_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def run_benchmark(n_roots: int, smoke: bool, preflight_path: Path | None, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    unit_res = exact_stage_b_unit_checks()
    root_rows = [eval_root(i, smoke=smoke) for i in range(n_roots)]
    elapsed = time.perf_counter() - t0

    arms = ("oracle_least_energy", "causal_oblique_ctrl", "causal_orth_subspace", "causal_obs_ls", "sham_metric0", "sham_metric1", "zero_action")
    agg = {}
    for arm in arms:
        keys = ("geom_success", "combined_success", "ctrl_success", "nuis_rejection_success", "ctrl_success_H1", "ctrl_success_H4", "ctrl_success_H8", "mean_spurious_nuis_energy", "reachability_auroc_H1", "counterfactual_swap_cosine")
        agg[arm] = {k: float(np.mean([r["arms"][arm][k] for r in root_rows])) for k in keys}
        es = [r["arms"][arm]["mean_energy_at_succ"] for r in root_rows if r["arms"][arm]["mean_energy_at_succ"] is not None]
        agg[arm]["mean_energy_at_succ"] = float(np.mean(es)) if es else None

    sub_agg = {
        "ctrl_subspace_preservation_mean": float(np.mean([r["subspace_metrics"]["ctrl_subspace_preservation"] for r in root_rows])),
        "nuis_leakage_orthogonal_mean": float(np.mean([r["subspace_metrics"]["nuis_leakage_orthogonal"] for r in root_rows])),
        "nuis_leakage_oblique_ratio_mean": float(np.mean([r["subspace_metrics"]["nuis_leakage_oblique_ratio"] for r in root_rows])),
        "nuis_leakage_oblique_ratio_median": float(np.median([r["subspace_metrics"]["nuis_leakage_oblique_ratio"] for r in root_rows])),
    }

    def paired_arr(a, b, metric="geom_success"):
        return np.array([r["arms"][a][metric] - r["arms"][b][metric] for r in root_rows], dtype=np.float64)

    sham_diff = paired_arr("sham_metric0", "sham_metric1", "geom_success")
    sham_ctrl_diff = paired_arr("sham_metric0", "sham_metric1", "ctrl_success")
    boot = np.random.default_rng(26315000).integers(0, n_roots, (2000, n_roots))

    contrasts = {}
    for name, a, b, met in [
        ("oracle_minus_causal_oblique_geom", "oracle_least_energy", "causal_oblique_ctrl", "geom_success"),
        ("oracle_minus_causal_obs_geom", "oracle_least_energy", "causal_obs_ls", "geom_success"),
        ("causal_oblique_minus_causal_orth_geom", "causal_oblique_ctrl", "causal_orth_subspace", "geom_success"),
        ("causal_oblique_minus_causal_obs_geom", "causal_oblique_ctrl", "causal_obs_ls", "geom_success"),
        ("causal_oblique_minus_sham_mean_geom", "causal_oblique_ctrl", "sham_metric0", "geom_success"),
        ("oracle_minus_causal_oblique_ctrl_only", "oracle_least_energy", "causal_oblique_ctrl", "ctrl_success"),
    ]:
        v = paired_arr(a, b, met)
        if name == "causal_oblique_minus_sham_mean_geom":
            v = np.array([
                r["arms"]["causal_oblique_ctrl"]["geom_success"]
                - 0.5 * (r["arms"]["sham_metric0"]["geom_success"] + r["arms"]["sham_metric1"]["geom_success"])
                for r in root_rows
            ])
        w = int((v > 0).sum())
        l = int((v < 0).sum())
        contrasts[name] = {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if n_roots > 1 else 0.0,
            "wins": w,
            "losses": l,
            "ties": n_roots - w - l,
            "ci95": np.quantile(v[boot].mean(1), [0.025, 0.975]).tolist(),
            "exact_two_sided_sign_p": exact_two_sided_sign_p(w, l),
        }

    preflight_reports = {}
    if not smoke and preflight_path is not None:
        h = hashlib.sha256(preflight_path.read_bytes()).hexdigest()
        assert h == PREFLIGHT_SHA, f"preflight hash mismatch: {h}"
        for tag, target_a, base_b in [
            ("headroom_oracle_vs_causal_oblique", "oracle_least_energy", "causal_oblique_ctrl"),
            ("nonneural_oblique_vs_causal_orth", "causal_oblique_ctrl", "causal_orth_subspace"),
            ("nonneural_oblique_vs_causal_obs", "causal_oblique_ctrl", "causal_obs_ls"),
        ]:
            eff = paired_arr(target_a, base_b, "geom_success")
            pilot = dict(
                schema_version=1,
                experiment_id=f"JESTA-12-StageB-{tag}",
                independent_unit="independent 4D-state/4D-nuisance/rank2-action procedural system with random non-orthogonal gauge",
                alpha="0.05",
                scientific_min_effect="0.08",
                target_effect="0.16",
                measurement_resolution="0.001",
                sham_quantile="0.95",
                sham_confidence="0.95",
                planned_comparisons=6,
                confirm_units_planned=128,
                pilot_from_development_only=True,
                heldout_sealed=False,
                units_independent=True,
                pilot=[
                    dict(unit_id=str(26310000 + i), paired_effect=f"{v:.10f}", sham_effects=[f"{w:.10f}"])
                    for i, (v, w) in enumerate(zip(eff, sham_diff))
                ],
            )
            p_path = out_dir / f"pilot_{tag}.json"
            o_path = out_dir / f"preflight_{tag}.json"
            p_path.write_text(json.dumps(pilot, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            rc = subprocess.run([sys.executable, str(preflight_path), "--pilot", str(p_path), "--strict", "--report", "--out", str(o_path)]).returncode
            assert rc in (0, 2)
            preflight_reports[tag] = {"exit_code": rc, "report": json.loads(o_path.read_text(encoding="utf-8"))}

    receipt = {
        "schema": "JESTA-12-StageB-Instrument-v1",
        "scope": "Stage B procedural controllability instrument qualification & oracle headroom calibration (non-neural baselines only; zero neural training).",
        "seed_namespace": "26310000..26319999",
        "smoke": smoke,
        "n_roots": n_roots,
        "elapsed_s": round(elapsed, 4),
        "exact_unit_checks": unit_res,
        "subspace_preservation": sub_agg,
        "aggregate_arms": agg,
        "contrasts": contrasts,
        "sham_max_abs_combined": float(np.max(np.abs(sham_diff))),
        "sham_max_abs_ctrl_only": float(np.max(np.abs(sham_ctrl_diff))),
        "evalmath_preflight": preflight_reports,
        "root_rows": root_rows,
    }
    (out_dir / "stage_b_calibration.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", type=int, default=64)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--preflight", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = run_benchmark(args.roots, args.smoke, args.preflight, args.out)
    print(json.dumps({
        "elapsed_s": res["elapsed_s"],
        "n_roots": res["n_roots"],
        "exact_unit_checks": res["exact_unit_checks"],
        "subspace_preservation": res["subspace_preservation"],
        "aggregate_arms": res["aggregate_arms"],
        "contrasts": res["contrasts"],
        "sham_max_abs_combined": res["sham_max_abs_combined"],
        "evalmath_verdicts": {k: {"exit": v["exit_code"], "verdict": v["report"]["verdict"], "mean": v["report"]["mean_pilot_effect"], "floor": v["report"]["mechanistic_variation_floor"], "sham_95_95": v["report"]["upper_sham_quantile"], "reasons": v["report"]["reasons"]} for k, v in res["evalmath_preflight"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
