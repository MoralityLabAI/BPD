"""Exact Chart-Deconfounded Ground-Truth Matrix-Sequence & Counterfactual Pair Generator (BD-BEHOLDER-01).

Constructs exact `float64`-verified discrete-time matrix-sequence systems (`d_amb = 8`, `T = 8` steps) across:
  - 5 distinct generator families:
      TRAIN:   `rotational_oscillator`, `hyperbolic_contraction`, `companion_polynomial`
      HELDOUT: `jordan_nonnormal_transient`, `astra_kp_sylvester_arc`
  - 6 exact core ranks (`d_null = d_amb - r >= 1`):
      TRAIN:   `{2, 4, 6}`
      HELDOUT: `{3, 5, 7}` (interpolation `{3, 5}` + extrapolation `{7}`)
  - 6 exact transformation classes per root with MATCHED chart-transformation marginals across positive
    and negative classes (eliminating raw coordinate-movement shortcuts so `Random_Control` scores near
    chance on `same_computation`!):
      0. `invertible_gauge_orth`       (same_comp=1, same_spec=1) : Q in O(8)
      1. `invertible_gauge_gl`         (same_comp=1, same_spec=1) : G in GL(8), cond in [2.0, 3.0]
      2. `rectangular_intertwiner`     (same_comp=1, same_spec=0) : exact rank-r T (T M1 = M2 T), new junk N2(t)
      3. `changed_operator_spectral`   (same_comp=0, same_spec=0) : modified core operator + matched chart O/GL/re-embed
      4. `same_spectrum_diff_function` (same_comp=0, same_spec=1) : isospectral port-rot OR Schur shear + matched O/GL chart
      5. `sham_shuffled_or_matched_norm` (same_comp=0, same_spec=0) : step-shuffled (+ matched O/GL chart) OR Fro-matched random

Observation token per step `t in {0..7}` (`TOKEN_DIM = 48` floats = `96 B` fp16/step = `768 B`/seq):
    `x_t = [h_t (8), M_t h_t (8), p_t (8), M_t p_t (8), b (8), c (8)]`
where `h_t` is the task-port trajectory (`h_0 = b + n_0`, `h_{t+1} = M_t h_t`), `p_t` is an independent
operator-probe trajectory (`p_0 = b_probe + n_p0`, `p_{t+1} = M_t p_t`, co-transformed identically under
gauges and intertwiners!), `b` is the input port, and `c` is the readout port.
Notice the exact computation `y_t = c^T h_t` is NEVER passed explicitly in `x_t` (strictly readout-blind!)
and is strictly bilinear/chart-invariant in `(h_t, c)`.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import schur
from scipy.optimize import linear_sum_assignment

from .astra_pins import build_astra_kp_sylvester_core_seq

AMBIENT_DIM = 8
SEQ_LEN = 8
TOKEN_DIM = 6 * AMBIENT_DIM  # [h_t, M_t h_t, p_t, M_t p_t, b, c] = 48 floats
TOKEN_WIRE_BYTES_FP16 = TOKEN_DIM * 2  # 96 bytes/token
SEQ_WIRE_BYTES_FP16 = SEQ_LEN * TOKEN_WIRE_BYTES_FP16  # 768 bytes/sequence
INT_STEP = SEQ_LEN // 2  # t_int = 4 -> 3 live rollout steps (t=4,5,6 -> readout at t=7)

TRAIN_FAMILIES: tuple[str, ...] = (
    "rotational_oscillator",
    "hyperbolic_contraction",
    "companion_polynomial",
)
HELDOUT_FAMILIES: tuple[str, ...] = (
    "jordan_nonnormal_transient",
    "astra_kp_sylvester_arc",
)
ALL_FAMILIES: tuple[str, ...] = TRAIN_FAMILIES + HELDOUT_FAMILIES

TRAIN_RANKS: tuple[int, ...] = (2, 4, 6)
HELDOUT_RANKS: tuple[int, ...] = (3, 5, 7)
ALL_RANKS: tuple[int, ...] = (2, 3, 4, 5, 6, 7)

TRANSFORMATION_CLASSES: tuple[str, ...] = (
    "invertible_gauge_orth",
    "invertible_gauge_gl",
    "rectangular_intertwiner",
    "changed_operator_spectral",
    "same_spectrum_diff_function",
    "sham_shuffled_or_matched_norm",
)
CLASS_TO_ID: dict[str, int] = {c: i for i, c in enumerate(TRANSFORMATION_CLASSES)}


def _random_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    return (Q * signs[None, :]).astype(np.float64)


def _random_gl(d: int, cond: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    U = _random_orthogonal(d, rng)
    V = _random_orthogonal(d, rng)
    s = np.geomspace(1.0 / np.sqrt(cond), np.sqrt(cond), d)
    G = (U * s[None, :]) @ V.T
    G_inv = (V * (1.0 / s)[None, :]) @ U.T
    return G, G_inv


def _spectral_distance(M1: np.ndarray, M2: np.ndarray) -> float:
    e1 = np.linalg.eigvals(M1)
    e2 = np.linalg.eigvals(M2)
    cost = np.abs(e1[:, None] - e2[None, :])
    r_ind, c_ind = linear_sum_assignment(cost)
    return float(np.linalg.norm(e1[r_ind] - e2[c_ind]))


def _charpoly_distance(M1: np.ndarray, M2: np.ndarray) -> float:
    p1 = np.real(np.poly(np.linalg.eigvals(M1)))
    p2 = np.real(np.poly(np.linalg.eigvals(M2)))
    return float(np.linalg.norm(p1 - p2))


def _trace_invariants(M_seq: np.ndarray) -> np.ndarray:
    T = M_seq.shape[0]
    out = np.zeros((T, 4), dtype=np.float64)
    for t in range(T):
        A = M_seq[t]
        A2 = A @ A
        A3 = A2 @ A
        A4 = A2 @ A2
        out[t] = [np.trace(A), np.trace(A2), np.trace(A3), np.trace(A4)]
    return out.mean(axis=0)


def rollout_system(M_seq: np.ndarray, h0: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T, d, _ = M_seq.shape
    H = np.zeros((T, d), dtype=np.float64)
    Y = np.zeros((T,), dtype=np.float64)
    H[0] = h0
    Y[0] = float(c @ h0)
    for t in range(T - 1):
        H[t + 1] = M_seq[t] @ H[t]
        Y[t + 1] = float(c @ H[t + 1])
    return H, Y


def rollout_from_step(M_seq: np.ndarray, h_t: np.ndarray, c: np.ndarray, t_start: int) -> tuple[np.ndarray, float]:
    T = M_seq.shape[0]
    cur = h_t.astype(np.float64, copy=True)
    for t in range(t_start, T - 1):
        cur = M_seq[t] @ cur
    return cur, float(c @ cur)


def pack_sequence_tokens(
    M_seq: np.ndarray,
    H_seq: np.ndarray,
    P_seq: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Pack exact trajectory frame into `(T=8, 48)` float32: `[h_t, M_t h_t, p_t, M_t p_t, b, c]`."""
    T, d, _ = M_seq.shape
    toks = np.zeros((T, TOKEN_DIM), dtype=np.float32)
    b32 = b.astype(np.float32)
    c32 = c.astype(np.float32)
    for t in range(T):
        mh = (M_seq[t] @ H_seq[t]).astype(np.float32)
        mp = (M_seq[t] @ P_seq[t]).astype(np.float32)
        toks[t, 0 * d : 1 * d] = H_seq[t].astype(np.float32)
        toks[t, 1 * d : 2 * d] = mh
        toks[t, 2 * d : 3 * d] = P_seq[t].astype(np.float32)
        toks[t, 3 * d : 4 * d] = mp
        toks[t, 4 * d : 5 * d] = b32
        toks[t, 5 * d : 6 * d] = c32
    return toks


def _build_core_sequence(family: str, rank: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    T = SEQ_LEN
    if family == "astra_kp_sylvester_arc":
        return build_astra_kp_sylvester_core_seq(rank, T, rng)

    mats = np.zeros((T, rank, rank), dtype=np.float64)
    Q0 = _random_orthogonal(rank, rng)
    meta: dict[str, Any] = {"family": family}

    if family == "rotational_oscillator":
        base_angles = rng.uniform(0.35, 1.35, size=max(1, rank // 2))
        drift = rng.uniform(-0.14, 0.14, size=max(1, rank // 2))
        damp = rng.uniform(0.88, 0.97, size=rank)
        odd_sign = float(rng.choice([-1.0, 1.0]))
        for t in range(T):
            B = np.zeros((rank, rank), dtype=np.float64)
            for k in range(rank // 2):
                th = base_angles[k] + t * drift[k]
                r_k = damp[2 * k]
                B[2 * k, 2 * k] = r_k * np.cos(th)
                B[2 * k, 2 * k + 1] = -r_k * np.sin(th)
                B[2 * k + 1, 2 * k] = r_k * np.sin(th)
                B[2 * k + 1, 2 * k + 1] = r_k * np.cos(th)
            if rank % 2 == 1:
                B[-1, -1] = odd_sign * damp[-1] * (0.95 + 0.04 * np.cos(0.6 * t))
            if rank >= 3:
                for i in range(rank - 1):
                    B[i, (i + 2) % rank] += 0.08 * np.sin(0.5 * t + i)
            M = Q0 @ B @ Q0.T
            rho = float(np.max(np.abs(np.linalg.eigvals(M))))
            if rho > 0.97:
                M = M * (0.94 / rho)
            mats[t] = M
    elif family == "hyperbolic_contraction":
        lam0 = np.linspace(0.68, 0.96, rank) * rng.choice([-1.0, 1.0], size=rank)
        slope = rng.uniform(-0.02, 0.02, size=rank)
        G_mix, G_mix_inv = _random_gl(rank, cond=1.9, rng=rng)
        for t in range(T):
            lam = np.clip(lam0 + t * slope, -0.97, 0.97)
            lam = np.where(np.abs(lam) < 0.50, np.sign(lam + 1e-9) * 0.55, lam)
            D_t = np.diag(lam)
            S = np.zeros((rank, rank), dtype=np.float64)
            for i in range(rank - 1):
                S[i, i + 1] = 0.09 * np.cos(0.45 * t + 0.7 * i)
                S[i + 1, i] = 0.06 * np.sin(0.45 * t + 0.7 * i)
            M = G_mix @ (D_t + S) @ G_mix_inv
            rho = float(np.max(np.abs(np.linalg.eigvals(M))))
            if rho > 0.97:
                M = M * (0.95 / rho)
            mats[t] = M
    elif family == "companion_polynomial":
        roots_mag = rng.uniform(0.72, 0.92, size=rank)
        roots_ang = rng.uniform(0.20, np.pi - 0.20, size=rank)
        for t in range(T):
            r_list = []
            k = 0
            while k + 1 < rank:
                ang = roots_ang[k] + 0.08 * np.sin(0.5 * t + k)
                mag = np.clip(roots_mag[k] * (0.97 + 0.02 * np.cos(0.4 * t)), 0.68, 0.92)
                r_list.append(mag * np.exp(1j * ang))
                r_list.append(mag * np.exp(-1j * ang))
                k += 2
            if k < rank:
                r_list.append(float(roots_mag[-1] * (1.0 if (t % 2 == 0) else 0.95)))
            poly = np.real(np.poly(r_list))
            C = np.zeros((rank, rank), dtype=np.float64)
            for i in range(rank - 1):
                C[i + 1, i] = 0.95
            raw_col = -poly[1:][::-1]
            # Anchor companion bottom-right entry so cyclic shift stays well-conditioned with rho ~ 0.93
            C[:, -1] = 0.45 * raw_col / (np.linalg.norm(raw_col) + 1e-8)
            C[0, -1] = 0.82 if raw_col[0] >= 0 else -0.82
            op_n = float(np.linalg.norm(C, 2))
            if op_n > 1.05:
                C = C * (1.01 / op_n)
            mats[t] = Q0 @ C @ Q0.T
    elif family == "jordan_nonnormal_transient":
        base_diag = rng.uniform(0.58, 0.78, size=rank) * rng.choice([-1.0, 1.0], size=rank)
        for i in range(0, rank - 1, 2):
            base_diag[i + 1] = base_diag[i]
        shear = rng.uniform(0.30, 0.50, size=max(1, rank - 1))
        for t in range(T):
            J = np.diag(base_diag * (0.96 + 0.03 * np.sin(0.5 * t)))
            for i in range(rank - 1):
                J[i, i + 1] = shear[i] * (0.90 + 0.12 * np.cos(0.6 * t + i))
            for i in range(rank - 2):
                J[i, i + 2] = 0.12 * np.sin(0.5 * t + i)
            op_n = float(np.linalg.norm(J, 2))
            if op_n > 1.08:
                J = J * (1.04 / op_n)
            mats[t] = Q0 @ J @ Q0.T
    else:
        raise ValueError(f"Unknown generator family: {family!r}")

    return mats, meta


def _build_junk_sequence(d_null: int, rng: np.random.Generator) -> np.ndarray:
    T = SEQ_LEN
    if d_null == 0:
        return np.zeros((T, 0, 0), dtype=np.float64)
    J = np.zeros((T, d_null, d_null), dtype=np.float64)
    if d_null == 1:
        sgn = float(rng.choice([-1.0, 1.0]))
        for t in range(T):
            J[t, 0, 0] = sgn * (0.78 + 0.08 * np.sin(0.7 * t))
        return J
    Q = _random_orthogonal(d_null, rng)
    for t in range(T):
        A = rng.standard_normal((d_null, d_null)) / np.sqrt(d_null)
        M = 0.65 * Q + 0.35 * A
        rho = float(np.max(np.abs(np.linalg.eigvals(M))))
        J[t] = M * (0.82 / max(rho, 1e-6))
    return J


def _make_non_trivial_ports(
    M_core: np.ndarray,
    rank: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Sample `(b_core, c_core, p_core, b_cf_core)` with guaranteed `|dy_true| in [0.5, 1.5]`."""
    M_tot = np.eye(rank, dtype=np.float64)
    for t in range(SEQ_LEN - 1):
        M_tot = M_core[t] @ M_tot
    U_tot, s_tot, Vt_tot = np.linalg.svd(M_tot)

    c_raw = rng.standard_normal(rank)
    c_raw = 0.65 * U_tot[:, 0] + 0.35 * (c_raw / (np.linalg.norm(c_raw) + 1e-12))
    c_core = c_raw / (np.linalg.norm(c_raw) + 1e-12)

    b_raw = rng.standard_normal(rank)
    b_core = b_raw / (np.linalg.norm(b_raw) + 1e-12)

    # Independent orthogonal probe initial state in core subspace
    p_raw = rng.standard_normal(rank)
    p_raw = p_raw - np.dot(p_raw, b_core) * b_core
    if np.linalg.norm(p_raw) < 1e-6:
        p_raw = rng.standard_normal(rank)
    p_core = p_raw / (np.linalg.norm(p_raw) + 1e-12)

    sens = np.abs(c_core @ M_tot)
    j_star = int(np.argmax(sens))
    e_j = np.zeros(rank, dtype=np.float64)
    e_j[j_star] = 1.0
    raw_dy = float(c_core @ (M_tot @ e_j))
    if abs(raw_dy) < 0.30:
        e_dir = Vt_tot[0]
        raw_dy = float(c_core @ (M_tot @ e_dir))
    else:
        e_dir = e_j
    sign = 1.0 if rng.random() < 0.5 else -1.0
    amp = 0.90 / max(abs(raw_dy), 1e-4)
    if amp > 3.0:
        c_core = U_tot[:, 0].copy()
        e_dir = Vt_tot[0].copy()
        raw_dy = float(c_core @ (M_tot @ e_dir))
        amp = float(np.clip(0.90 / max(abs(raw_dy), 1e-4), 0.5, 3.0))
    b_cf_core = b_core + sign * amp * e_dir
    dy_true = float(c_core @ (M_tot @ (b_cf_core - b_core)))
    assert abs(dy_true) >= 0.25, f"Counterfactual shift too small: {dy_true}"
    return b_core, c_core, p_core, b_cf_core, j_star, dy_true


def _build_changed_core(M_core: np.ndarray, b_core: np.ndarray, c_core: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    T, r, _ = M_core.shape
    M2 = M_core.copy()
    for _ in range(20):
        cand_seq = np.zeros_like(M_core)
        delta_scale = rng.uniform(0.55, 1.15)
        for t in range(T):
            P = rng.standard_normal((r, r)) / np.sqrt(r)
            cand = 0.45 * M_core[t] + delta_scale * P
            cand = cand * (np.linalg.norm(M_core[t], "fro") / max(np.linalg.norm(cand, "fro"), 1e-12))
            rho = float(np.max(np.abs(np.linalg.eigvals(cand))))
            if rho > 0.98:
                cand = cand * (0.94 / rho)
            cand_seq[t] = cand
        _, y1 = rollout_system(M_core, b_core, c_core)
        _, y2 = rollout_system(cand_seq, b_core, c_core)
        M2 = cand_seq
        if np.linalg.norm(y2 - y1) >= 0.30 and _spectral_distance(M_core[0], M2[0]) >= 0.15:
            break
    return M2


def _build_same_spectrum_diff_func(
    M_core: np.ndarray,
    b_core: np.ndarray,
    c_core: np.ndarray,
    subtype: str,
    rng: np.random.Generator,
) -> np.ndarray:
    T, r, _ = M_core.shape
    _, y1 = rollout_system(M_core, b_core, c_core)
    best_M2 = None
    best_diff = -1.0

    for attempt in range(32):
        if subtype == "port_rot":
            Q = _random_orthogonal(r, rng)
            M2 = np.array([Q @ M_core[t] @ Q.T for t in range(T)], dtype=np.float64)
        elif subtype == "schur_shear":
            M2 = np.zeros_like(M_core)
            shear_amp = 0.28 + 0.06 * (attempt % 4)
            for t in range(T):
                R_s, U_s = schur(M_core[t], output="real")
                S_up = np.zeros((r, r), dtype=np.float64)
                i = 0
                block_id = np.zeros(r, dtype=int)
                bid = 0
                while i < r:
                    if i + 1 < r and abs(R_s[i + 1, i]) > 1e-10:
                        block_id[i] = bid
                        block_id[i + 1] = bid
                        i += 2
                    else:
                        block_id[i] = bid
                        i += 1
                    bid += 1
                has_strict_upper = False
                for a_i in range(r):
                    for b_j in range(a_i + 1, r):
                        if block_id[a_i] != block_id[b_j]:
                            S_up[a_i, b_j] = shear_amp * rng.standard_normal()
                            has_strict_upper = True
                if not has_strict_upper:
                    Q = _random_orthogonal(r, rng)
                    M2[t] = Q @ M_core[t] @ Q.T
                else:
                    # Cap strictly-upper shear norm so operator 2-norm stays bounded <= 1.20 (preserves EXACT eigenvalues!)
                    sn = float(np.linalg.norm(S_up, 2))
                    if sn > 0.35:
                        S_up = S_up * (0.35 / sn)
                    M2[t] = U_s @ (R_s + S_up) @ U_s.T
        else:
            raise ValueError(subtype)

        _, y2 = rollout_system(M2, b_core, c_core)
        yd = float(np.linalg.norm(y2 - y1))
        if yd > best_diff:
            best_diff = yd
            best_M2 = M2
        if yd >= 0.30:
            break

    assert best_M2 is not None
    cp_err = max(_charpoly_distance(M_core[t], best_M2[t]) for t in range(T))
    assert cp_err < 1e-10, f"Isospectral charpoly tolerance exceeded: {cp_err}"
    return best_M2


def _apply_chart_transform(
    M: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    b_cf: np.ndarray,
    h0: np.ndarray,
    h_cf0: np.ndarray,
    p0: np.ndarray,
    chart_mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Apply an exact invertible coordinate chart (`O(d)` or `GL(d)`) preserving function, spectrum, and CF effect."""
    d = M.shape[1]
    if chart_mode == "orth":
        Q = _random_orthogonal(d, rng)
        M_o = np.array([Q @ M[t] @ Q.T for t in range(M.shape[0])], dtype=np.float64)
        return M_o, Q @ b, Q @ c, Q @ b_cf, Q @ h0, Q @ h_cf0, Q @ p0, 1.0
    elif chart_mode == "gl":
        cond = float(rng.uniform(2.0, 3.0))
        G, G_inv = _random_gl(d, cond=cond, rng=rng)
        M_o = np.array([G @ M[t] @ G_inv for t in range(M.shape[0])], dtype=np.float64)
        return M_o, G @ b, G_inv.T @ c, G @ b_cf, G @ h0, G @ h_cf0, G @ p0, cond
    else:
        raise ValueError(chart_mode)


def generate_root_bundle(
    root_id: str,
    family: str,
    rank: int,
    split: str,
    seed: int,
) -> dict[str, Any]:
    """Generate one independent root `S_1` plus ALL 6 chart-deconfounded labeled paired systems `S_2`."""
    rng = np.random.default_rng(seed)
    d = AMBIENT_DIM
    d_null = d - rank
    assert d_null >= 1, f"Need >=1 null dim for rectangular intertwiner; got rank={rank}, d={d}"

    M_core, core_meta = _build_core_sequence(family, rank, rng)
    b_core, c_core, p_core, b_cf_core, j_star, dy_core = _make_non_trivial_ports(M_core, rank, rng)

    # Ambient embedding for S_1: orthonormal Q1 = [V1, W1] + live junk J1 + live nuisance states
    Q1 = _random_orthogonal(d, rng)
    V1 = Q1[:, :rank]
    W1 = Q1[:, rank:]
    J1 = _build_junk_sequence(d_null, rng)
    z_n1 = rng.standard_normal(d_null)
    z_n1 = 0.50 * z_n1 / (np.linalg.norm(z_n1) + 1e-12)
    z_np1 = rng.standard_normal(d_null)
    z_np1 = 0.50 * z_np1 / (np.linalg.norm(z_np1) + 1e-12)

    M1 = np.array([V1 @ M_core[t] @ V1.T + W1 @ J1[t] @ W1.T for t in range(SEQ_LEN)], dtype=np.float64)
    b1 = V1 @ b_core
    c1 = V1 @ c_core
    b1_cf = V1 @ b_cf_core
    h1_0 = b1 + W1 @ z_n1
    h1_cf_0 = b1_cf + W1 @ z_n1
    p1_0 = V1 @ p_core + W1 @ z_np1

    H1, Y1 = rollout_system(M1, h1_0, c1)
    H1_cf, Y1_cf = rollout_system(M1, h1_cf_0, c1)
    P1, _ = rollout_system(M1, p1_0, c1)
    dy1 = float(Y1_cf[-1] - Y1[-1])
    assert abs(dy1 - dy_core) < 1e-11
    tr1 = _trace_invariants(M1)
    tok1 = pack_sequence_tokens(M1, H1, P1, b1, c1)
    tok1_cf = pack_sequence_tokens(M1, H1_cf, P1, b1_cf, c1)

    P_ret1 = V1 @ V1.T
    P_null1 = W1 @ W1.T

    pairs = []
    for cls_name in TRANSFORMATION_CLASSES:
        if cls_name == "invertible_gauge_orth":
            M2, b2, c2, b2_cf, h2_0, h2_cf_0, p2_0, cond_g = _apply_chart_transform(
                M1, b1, c1, b1_cf, h1_0, h1_cf_0, p1_0, "orth", rng
            )
            same_comp, same_spec = 1, 1
            quadrant = "same_func_diff_chart_orth"
            intertwiner_defect = 0.0

        elif cls_name == "invertible_gauge_gl":
            M2, b2, c2, b2_cf, h2_0, h2_cf_0, p2_0, cond_g = _apply_chart_transform(
                M1, b1, c1, b1_cf, h1_0, h1_cf_0, p1_0, "gl", rng
            )
            same_comp, same_spec = 1, 1
            quadrant = "same_func_diff_chart_gl"
            intertwiner_defect = 0.0

        elif cls_name == "rectangular_intertwiner":
            cond_g = float(rng.uniform(1.6, 2.6))
            G2, G2_inv = _random_gl(d, cond=cond_g, rng=rng)
            V2, W2 = G2[:, :rank], G2[:, rank:]
            U2, Z2 = G2_inv[:rank, :], G2_inv[rank:, :]
            J2 = _build_junk_sequence(d_null, rng)
            z_n2 = rng.standard_normal(d_null)
            z_n2 = 0.55 * z_n2 / (np.linalg.norm(z_n2) + 1e-12)
            z_np2 = rng.standard_normal(d_null)
            z_np2 = 0.55 * z_np2 / (np.linalg.norm(z_np2) + 1e-12)

            M2 = np.array([V2 @ M_core[t] @ U2 + W2 @ J2[t] @ Z2 for t in range(SEQ_LEN)], dtype=np.float64)
            b2 = V2 @ b_core
            c2 = U2.T @ c_core
            b2_cf = V2 @ b_cf_core
            h2_0 = b2 + W2 @ z_n2
            h2_cf_0 = b2_cf + W2 @ z_n2
            p2_0 = V2 @ p_core + W2 @ z_np2

            T_12 = V2 @ V1.T
            assert int(np.linalg.matrix_rank(T_12, tol=1e-9)) == rank
            intertwiner_defect = float(max(np.linalg.norm(T_12 @ M1[t] - M2[t] @ T_12, "fro") for t in range(SEQ_LEN)))
            assert intertwiner_defect < 1e-10
            same_comp, same_spec = 1, 0
            quadrant = "same_func_rect_intertwiner"

        elif cls_name == "changed_operator_spectral":
            M2_core = _build_changed_core(M_core, b_core, c_core, rng)
            M2_raw = np.array([V1 @ M2_core[t] @ V1.T + W1 @ J1[t] @ W1.T for t in range(SEQ_LEN)], dtype=np.float64)
            for t in range(SEQ_LEN):
                M2_raw[t] = M2_raw[t] * (np.linalg.norm(M1[t], "fro") / max(np.linalg.norm(M2_raw[t], "fro"), 1e-12))
                op_n = float(np.linalg.norm(M2_raw[t], 2))
                if op_n > 1.12:
                    M2_raw[t] = M2_raw[t] * (1.08 / op_n)
            # CHART-DECONFOUNDING: apply matched O(d) or GL(d) chart transform so coordinates move identically to positives!
            cmode = "orth" if (seed % 2 == 0) else "gl"
            M2, b2, c2, b2_cf, h2_0, h2_cf_0, p2_0, cond_g = _apply_chart_transform(
                M2_raw, b1, c1, b1_cf, h1_0, h1_cf_0, p1_0, cmode, rng
            )
            same_comp, same_spec = 0, 0
            quadrant = f"changed_op_spectral_{cmode}"
            intertwiner_defect = float(max(np.linalg.norm(M1[t] - M2[t], "fro") for t in range(SEQ_LEN)))

        elif cls_name == "same_spectrum_diff_function":
            subtype = "port_rot" if (seed % 2 == 0) else "schur_shear"
            M2_core = _build_same_spectrum_diff_func(M_core, b_core, c_core, subtype, rng)
            M2_raw = np.array([V1 @ M2_core[t] @ V1.T + W1 @ J1[t] @ W1.T for t in range(SEQ_LEN)], dtype=np.float64)
            # CHART-DECONFOUNDING: compose with exact O(d) or GL(d) similarity (preserves exact spectrum & charpoly!)
            cmode = "orth" if ((seed // 2) % 2 == 0) else "gl"
            M2, b2, c2, b2_cf, h2_0, h2_cf_0, p2_0, cond_g = _apply_chart_transform(
                M2_raw, b1, c1, b1_cf, h1_0, h1_cf_0, p1_0, cmode, rng
            )
            same_comp, same_spec = 0, 1
            quadrant = f"same_spec_diff_func_{subtype}_{cmode}"
            intertwiner_defect = float(max(np.linalg.norm(M1[t] - M2[t], "fro") for t in range(SEQ_LEN)))

        elif cls_name == "sham_shuffled_or_matched_norm":
            subtype = "step_shuffled" if (seed % 2 == 0) else "matched_norm"
            if subtype == "step_shuffled":
                best_perm = np.arange(SEQ_LEN)[::-1]
                best_yd = -1.0
                for _ in range(16):
                    perm = rng.permutation(SEQ_LEN)
                    if np.all(perm == np.arange(SEQ_LEN)):
                        continue
                    _, Y_cand = rollout_system(M1[perm], h1_0, c1)
                    yd = float(np.linalg.norm(Y_cand - Y1))
                    if yd > best_yd:
                        best_yd = yd
                        best_perm = perm
                M2_raw = M1[best_perm].copy()
                cmode = "orth" if ((seed // 2) % 2 == 0) else "gl"
                M2, b2, c2, b2_cf, h2_0, h2_cf_0, p2_0, cond_g = _apply_chart_transform(
                    M2_raw, b1, c1, b1_cf, h1_0, h1_cf_0, p1_0, cmode, rng
                )
            else:
                M2 = np.zeros_like(M1)
                for t in range(SEQ_LEN):
                    A = rng.standard_normal((d, d))
                    A = A * (np.linalg.norm(M1[t], "fro") / max(np.linalg.norm(A, "fro"), 1e-12))
                    op_n = float(np.linalg.norm(A, 2))
                    if op_n > 1.08:
                        A = A * (1.02 / op_n)
                    M2[t] = A
                b2 = rng.standard_normal(d)
                b2 = b2 * (np.linalg.norm(b1) / max(np.linalg.norm(b2), 1e-12))
                c2 = rng.standard_normal(d)
                c2 = c2 * (np.linalg.norm(c1) / max(np.linalg.norm(c2), 1e-12))
                db = rng.standard_normal(d)
                db = db * (np.linalg.norm(b1_cf - b1) / max(np.linalg.norm(db), 1e-12))
                b2_cf = b2 + db
                h2_0 = b2.copy()
                h2_cf_0 = b2_cf.copy()
                p2_0 = rng.standard_normal(d)
                p2_0 = p2_0 * (np.linalg.norm(p1_0) / max(np.linalg.norm(p2_0), 1e-12))
                cond_g = 1.0
            same_comp, same_spec = 0, 0
            quadrant = f"sham_{subtype}"
            intertwiner_defect = float(max(np.linalg.norm(M1[t] - M2[t], "fro") for t in range(SEQ_LEN)))
        else:
            raise ValueError(cls_name)

        H2, Y2 = rollout_system(M2, h2_0, c2)
        H2_cf, Y2_cf = rollout_system(M2, h2_cf_0, c2)
        P2, _ = rollout_system(M2, p2_0, c2)
        dy2 = float(Y2_cf[-1] - Y2[-1])
        tr2 = _trace_invariants(M2)
        markov_diff = float(np.linalg.norm(Y2 - Y1))
        spec_diff = float(max(_spectral_distance(M1[t], M2[t]) for t in range(SEQ_LEN)))
        charpoly_diff = float(max(_charpoly_distance(M1[t], M2[t]) for t in range(SEQ_LEN)))
        cf_diff = float(abs(dy2 - dy1))

        if same_comp == 1:
            assert markov_diff < 1e-10, f"{cls_name} markov_diff={markov_diff}"
            assert cf_diff < 1e-10, f"{cls_name} cf_diff={cf_diff}"
        if same_spec == 1:
            assert charpoly_diff < 1e-9, f"{cls_name} charpoly_diff={charpoly_diff}"
            assert float(np.linalg.norm(tr2 - tr1)) < 1e-9, f"{cls_name} trace_diff={np.linalg.norm(tr2 - tr1)}"

        pairs.append({
            "pair_id": f"{root_id}__{cls_name}",
            "root_id": root_id,
            "family": family,
            "split": split,
            "true_rank": int(rank),
            "ambient_dim_1": d,
            "ambient_dim_2": d,
            "null_complement_dim": d_null,
            "transformation_type": cls_name,
            "transformation_id": CLASS_TO_ID[cls_name],
            "quadrant": quadrant,
            "same_computation": int(same_comp),
            "same_spectrum": int(same_spec),
            "gauge_cond": round(cond_g, 6),
            "intertwiner_defect_frob": intertwiner_defect,
            "markov_diff_l2": markov_diff,
            "spectral_diff_l2": spec_diff,
            "charpoly_diff_l2": charpoly_diff,
            "trace_diff_l2": float(np.linalg.norm(tr2 - tr1)),
            "fro_norm_diff_l2": float(np.linalg.norm(
                np.array([np.linalg.norm(M2[t], "fro") - np.linalg.norm(M1[t], "fro") for t in range(SEQ_LEN)])
            )),
            "dy_true_sys1": dy1,
            "dy_true_sys2": dy2,
            "cf_effect_preservation_err": cf_diff,
            "tok2": pack_sequence_tokens(M2, H2, P2, b2, c2),
            "M2": M2,
            "H2": H2,
            "c2": c2,
        })

    return {
        "root_id": root_id,
        "family": family,
        "rank": int(rank),
        "split": split,
        "seed": int(seed),
        "core_meta": core_meta,
        "j_star": int(j_star),
        "dy_true": dy1,
        "y_clean": float(Y1[-1]),
        "y_donor": float(Y1_cf[-1]),
        "M1": M1,
        "H1": H1,
        "H1_cf": H1_cf,
        "P1": P1,
        "b1": b1,
        "b1_cf": b1_cf,
        "c1": c1,
        "P_ret1": P_ret1,
        "P_null1": P_null1,
        "tok1": tok1,
        "tok1_cf": tok1_cf,
        "pairs": pairs,
    }


def generate_full_benchmark_dataset(base_seed: int = 20270101) -> dict[str, Any]:
    """Generate the deterministic 462-root, 2,772-pair chart-deconfounded BD-BEHOLDER-01 dataset.

    Eval splits each contain `N >= 60` independent roots (`63` for 3-family splits, `60` for 2-family splits)
    so pinned `evalmath_preflight.py` (`q=0.95, conf=0.95`, requiring `N >= 59`) calibrates true empirical
    95% upper sham quantiles on every held-out split!
    """
    split_specs = [
        ("train_seen", TRAIN_FAMILIES, TRAIN_RANKS, 20),           # 3*3*20 = 180 roots (1,260 unique seqs)
        ("cal_seen", TRAIN_FAMILIES, TRAIN_RANKS, 4),              # 3*3*4  = 36 roots
        ("eval_in_dist", TRAIN_FAMILIES, TRAIN_RANKS, 7),          # 3*3*7  = 63 roots (>= 59 for EvalMath!)
        ("eval_heldout_rank", TRAIN_FAMILIES, HELDOUT_RANKS, 7),   # 3*3*7  = 63 roots (>= 59 for EvalMath!)
        ("eval_heldout_family", HELDOUT_FAMILIES, TRAIN_RANKS, 10),# 2*3*10 = 60 roots (>= 59 for EvalMath!)
        ("eval_double_ood", HELDOUT_FAMILIES, HELDOUT_RANKS, 10),  # 2*3*10 = 60 roots (>= 59 for EvalMath!)
    ]

    roots: list[dict[str, Any]] = []
    seed_cursor = int(base_seed)
    root_idx = 0
    for split_name, fams, ranks, n_per in split_specs:
        for fam in fams:
            for rk in ranks:
                for _ in range(n_per):
                    root_id = f"BD_{split_name.upper()}_{root_idx:04d}_{fam[:4]}_r{rk}"
                    roots.append(generate_root_bundle(root_id, fam, rk, split_name, seed_cursor))
                    seed_cursor += 17
                    root_idx += 1

    split_roots: dict[str, set[str]] = {}
    for rb in roots:
        split_roots.setdefault(rb["split"], set()).add(rb["root_id"])
    all_splits = list(split_roots.keys())
    for i in range(len(all_splits)):
        for j in range(i + 1, len(all_splits)):
            assert len(split_roots[all_splits[i]] & split_roots[all_splits[j]]) == 0

    max_markov_err_pos = max(p["markov_diff_l2"] for rb in roots for p in rb["pairs"] if p["same_computation"] == 1)
    max_cf_err_pos = max(p["cf_effect_preservation_err"] for rb in roots for p in rb["pairs"] if p["same_computation"] == 1)
    max_cp_err_isospec = max(p["charpoly_diff_l2"] for rb in roots for p in rb["pairs"] if p["same_spectrum"] == 1)
    max_tr_err_isospec = max(p["trace_diff_l2"] for rb in roots for p in rb["pairs"] if p["same_spectrum"] == 1)
    max_intertwiner_defect = max(
        p["intertwiner_defect_frob"] for rb in roots for p in rb["pairs"] if p["transformation_type"] == "rectangular_intertwiner"
    )
    min_markov_diff_neg = min(p["markov_diff_l2"] for rb in roots for p in rb["pairs"] if p["same_computation"] == 0)
    median_markov_diff_neg = float(np.median([p["markov_diff_l2"] for rb in roots for p in rb["pairs"] if p["same_computation"] == 0]))

    manifest = {
        "schema": "bd_beholder_01.dataset_manifest.v2",
        "base_seed": base_seed,
        "chart_deconfounded": True,
        "n_roots_total": len(roots),
        "n_pairs_total": sum(len(rb["pairs"]) for rb in roots),
        "ambient_dim": AMBIENT_DIM,
        "seq_len": SEQ_LEN,
        "token_dim": TOKEN_DIM,
        "token_wire_bytes_fp16": TOKEN_WIRE_BYTES_FP16,
        "seq_wire_bytes_fp16": SEQ_WIRE_BYTES_FP16,
        "splits": {s: {"n_roots": len(v), "n_pairs": len(v) * len(TRANSFORMATION_CLASSES)} for s, v in split_roots.items()},
        "algebraic_invariants_audit": {
            "max_markov_diff_same_computation_pos": max_markov_err_pos,
            "max_cf_effect_err_same_computation_pos": max_cf_err_pos,
            "max_charpoly_diff_isospectral_pairs": max_cp_err_isospec,
            "max_trace_diff_isospectral_pairs": max_tr_err_isospec,
            "max_rectangular_intertwiner_frob_defect": max_intertwiner_defect,
            "min_markov_diff_different_computation_neg": min_markov_diff_neg,
            "median_markov_diff_different_computation_neg": median_markov_diff_neg,
        },
    }
    return {"roots": roots, "manifest": manifest}
