"""Exact rational & numerical intrinsic observability geometry for BPD-PKNT-GAUGE-02.

Provides:
- Exact rational linear algebra, exact Sylvester LDL^T positive-definiteness test,
  exact nullspace computation (for ker M and readout dark fiber K = ker C).
- Generalized eigenvalue computation for regular pencils (W, M) and dark-fiber restricted
  pencils (B^T W B, B^T M B) cross-checked against exact rational trace/determinant invariants.
- Bounded local nonlinear recurrent circuit evaluation, exact analytic Jacobians,
  and sound multi-visit second-order + quantization remainder enclosures on M-ellipsoids.
- Domain-separated BLAKE3 commitments matching `whir_interface_spec.json`.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from typing import Any, Sequence

import blake3
import numpy as np
from scipy.linalg import eigh

DOMAIN_CIRCUIT = "BPD-PKNT-GAUGE-02/CIRCUIT/V1"
DOMAIN_METRIC = "BPD-PKNT-GAUGE-02/METRIC/V1"
DOMAIN_GRAMIAN = "BPD-PKNT-GAUGE-02/GRAMIAN/V1"
DOMAIN_WITNESS = "BPD-PKNT-GAUGE-02/WITNESS/V1"


def Q(val: Any) -> Fraction:
    if isinstance(val, bool):
        raise ValueError("boolean is not a rational")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError("empty rational")
        return Fraction(s)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError("non-finite float")
        return Fraction(val)
    raise ValueError(f"unsupported rational type: {type(val).__name__}")


def q_to_json(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _enc(obj: Any) -> Any:
    if isinstance(obj, Fraction):
        return q_to_json(obj)
    if isinstance(obj, dict):
        return {str(k): _enc(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_enc(v) for v in obj]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("non-finite float in canonical JSON")
        return obj
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    raise TypeError(f"unsupported canonical JSON type: {type(obj).__name__}")


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(_enc(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def blake3_hex(domain: str, obj: Any) -> str:
    h = blake3.blake3(derive_key_context=domain)
    h.update(canonical_bytes(obj))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Exact rational matrix & vector algebra
# ---------------------------------------------------------------------------

def vec_q(xs: Sequence[Any]) -> list[Fraction]:
    return [Q(x) for x in xs]


def mat_q(rows: Sequence[Sequence[Any]]) -> list[list[Fraction]]:
    return [vec_q(r) for r in rows]


def mat_to_json(M: Sequence[Sequence[Fraction]]) -> list[list[str]]:
    return [[q_to_json(v) for v in row] for row in M]


def mat_to_np(M: Sequence[Sequence[Fraction]]) -> np.ndarray:
    return np.array([[float(v) for v in row] for row in M], dtype=np.float64)


def mat_shape(M: Sequence[Sequence[Any]]) -> tuple[int, int]:
    if not M:
        return (0, 0)
    c = len(M[0])
    for r in M:
        if len(r) != c:
            raise ValueError("ragged matrix")
    return (len(M), c)


def eye_q(n: int) -> list[list[Fraction]]:
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


def mat_T(M: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    r, c = mat_shape(M)
    return [[M[i][j] for i in range(r)] for j in range(c)]


def mat_mul(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    ar, ac = mat_shape(A)
    br, bc = mat_shape(B)
    if ac != br:
        raise ValueError(f"mat_mul mismatch ({ar},{ac}) x ({br},{bc})")
    return [
        [sum((A[i][k] * B[k][j] for k in range(ac)), Fraction(0)) for j in range(bc)]
        for i in range(ar)
    ]


def mat_vec(A: Sequence[Sequence[Fraction]], x: Sequence[Fraction]) -> list[Fraction]:
    r, c = mat_shape(A)
    if len(x) != c:
        raise ValueError("mat_vec mismatch")
    return [sum((A[i][j] * x[j] for j in range(c)), Fraction(0)) for i in range(r)]


def vec_dot(x: Sequence[Fraction], y: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(x, y, strict=True)), Fraction(0))


def vec_add(x: Sequence[Fraction], y: Sequence[Fraction]) -> list[Fraction]:
    return [a + b for a, b in zip(x, y, strict=True)]


def vec_sub(x: Sequence[Fraction], y: Sequence[Fraction]) -> list[Fraction]:
    return [a - b for a, b in zip(x, y, strict=True)]


def mat_add(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    return [[a + b for a, b in zip(r1, r2, strict=True)] for r1, r2 in zip(A, B, strict=True)]


def mat_linf_diff(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> Fraction:
    best = Fraction(0)
    for r1, r2 in zip(A, B, strict=True):
        for a, b in zip(r1, r2, strict=True):
            d = abs(a - b)
            if d > best:
                best = d
    return best


def mat_is_symmetric(M: Sequence[Sequence[Fraction]]) -> bool:
    r, c = mat_shape(M)
    if r != c:
        return False
    return all(M[i][j] == M[j][i] for i in range(r) for j in range(i + 1, r))


def mat_det_and_inv(M: Sequence[Sequence[Fraction]]) -> tuple[Fraction, list[list[Fraction]] | None]:
    r, c = mat_shape(M)
    if r != c or r == 0:
        raise ValueError("matrix must be non-empty square")
    n = r
    aug = [list(M[i]) + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    det = Fraction(1)
    for col in range(n):
        pivot = next((row for row in range(col, n) if aug[row][col] != 0), None)
        if pivot is None:
            return (Fraction(0), None)
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
            det = -det
        pv = aug[col][col]
        det *= pv
        aug[col] = [v / pv for v in aug[col]]
        for row in range(n):
            if row != col and aug[row][col] != 0:
                fac = aug[row][col]
                aug[row] = [aug[row][j] - fac * aug[col][j] for j in range(2 * n)]
    return (det, [row[n:] for row in aug])


def exact_nullspace(A: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Exact rational basis for ker(A) via reduced row echelon form."""
    m, n = mat_shape(A)
    if m == 0:
        return eye_q(n)
    M = [list(row) for row in A]
    piv_cols: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = next((r for r in range(row, m) if M[r][col] != 0), None)
        if piv is None:
            continue
        M[row], M[piv] = M[piv], M[row]
        pv = M[row][col]
        M[row] = [v / pv for v in M[row]]
        for r in range(m):
            if r != row and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][j] - fac * M[row][j] for j in range(n)]
        piv_cols.append(col)
        row += 1
    free_cols = [c for c in range(n) if c not in piv_cols]
    basis: list[list[Fraction]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * n
        vec[fc] = Fraction(1)
        for r_idx, pc in enumerate(piv_cols):
            vec[pc] = -M[r_idx][fc]
        basis.append(vec)
    return basis


def exact_classify_symmetric_form(M: Sequence[Sequence[Fraction]]) -> dict[str, Any]:
    """Exact rational classification of symmetric matrix M into SPD, PSD_DEGENERATE, or INDEFINITE.

    Uses exact rational LDL^T for SPD check (and exact pivoted congruence for PSD vs indefinite).
    Zero floating-point tolerance ambiguity!
    """
    n, c = mat_shape(M)
    if n != c or n == 0 or not mat_is_symmetric(M):
        return {"status": "NOT_SYMMETRIC"}

    # Try unpivoted exact LDL^T first (Sylvester's criterion: SPD iff all D_i > 0 without pivoting!)
    L = eye_q(n)
    D: list[Fraction] = [Fraction(0)] * n
    spd_ok = True
    for i in range(n):
        s = sum((L[i][k] * L[i][k] * D[k] for k in range(i)), Fraction(0))
        D[i] = M[i][i] - s
        if D[i] <= 0:
            spd_ok = False
            break
        for j in range(i + 1, n):
            s2 = sum((L[j][k] * L[i][k] * D[k] for k in range(i)), Fraction(0))
            L[j][i] = (M[j][i] - s2) / D[i]

    if spd_ok:
        return {"status": "SPD", "rank": n, "L": L, "D": D, "kernel_basis": []}

    # Fall back to exact symmetric pivoted diagonalization (Lagrange congruence) to distinguish PSD vs INDEFINITE
    A = [list(row) for row in M]
    pos = neg = 0
    k = 0
    while k < n:
        # Look for nonzero diagonal entry in remaining block
        diag_piv = next((i for i in range(k, n) if A[i][i] != 0), None)
        if diag_piv is not None:
            if diag_piv != k:
                A[k], A[diag_piv] = A[diag_piv], A[k]
                for r in range(n):
                    A[r][k], A[r][diag_piv] = A[r][diag_piv], A[r][k]
            piv = A[k][k]
            if piv > 0:
                pos += 1
            else:
                neg += 1
            for i in range(k + 1, n):
                fac = A[i][k] / piv
                for j in range(k + 1, n):
                    A[i][j] -= fac * A[k][j]
            for i in range(k + 1, n):
                A[i][k] = Fraction(0)
                A[k][i] = Fraction(0)
            k += 1
        else:
            # All remaining diagonals are 0: if any off-diagonal is nonzero -> 2x2 hyperbolic block => INDEFINITE!
            off = next(((i, j) for i in range(k, n) for j in range(i + 1, n) if A[i][j] != 0), None)
            if off is not None:
                neg += 1
                pos += 1
                break
            break

    ker = exact_nullspace(M)
    if neg > 0:
        return {"status": "INDEFINITE", "rank": n - len(ker), "kernel_basis": ker}
    return {"status": "PSD_DEGENERATE", "rank": n - len(ker), "kernel_basis": ker}


def transport_covariant_form(G_inv: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Exact contragredient transport B' = G^{-T} B G^{-1}."""
    return mat_mul(mat_T(G_inv), mat_mul(B, G_inv))


def generalized_spectrum(
    W: Sequence[Sequence[Fraction]], M: Sequence[Sequence[Fraction]]
) -> dict[str, Any]:
    """Compute sorted descending generalized eigenvalues of (W, M) for SPD M,
    plus exact rational spectral invariants tr(M^{-1} W) and det(M^{-1} W)."""
    W_np = mat_to_np(W)
    M_np = mat_to_np(M)
    vals, vecs = eigh(W_np, M_np)
    # Sort descending
    order = np.argsort(vals)[::-1]
    vals = [float(max(0.0, vals[i])) if abs(vals[i]) < 1e-13 else float(vals[i]) for i in order]
    vecs_sorted = vecs[:, order]

    # Exact rational trace and determinant of M^{-1} W
    det_M, M_inv = mat_det_and_inv(M)
    assert det_M > 0 and M_inv is not None
    T_mat = mat_mul(M_inv, W)
    exact_trace = sum((T_mat[i][i] for i in range(len(T_mat))), Fraction(0))
    exact_det, _ = mat_det_and_inv(T_mat)
    # Residual check ||W V - M V Lambda||_inf and ||V^T M V - I||_inf
    V_mat = vecs_sorted
    Lam = np.diag(vals)
    eig_res = float(np.max(np.abs(W_np @ V_mat - M_np @ V_mat @ Lam)))
    orth_res = float(np.max(np.abs(V_mat.T @ M_np @ V_mat - np.eye(len(vals)))))
    return {
        "eigenvalues": vals,
        "eigenvectors": V_mat.tolist(),
        "exact_trace": q_to_json(exact_trace),
        "exact_trace_float": float(exact_trace),
        "exact_det": q_to_json(exact_det),
        "exact_det_float": float(exact_det),
        "max_eig_residual": eig_res,
        "max_M_orth_residual": orth_res,
    }


def ordinary_euclidean_spectrum(W: Sequence[Sequence[Fraction]]) -> list[float]:
    W_np = mat_to_np(W)
    vals = np.linalg.eigvalsh(W_np)
    return [float(v) for v in vals[::-1]]


def restrict_pencil_to_dark_fiber(
    W: Sequence[Sequence[Fraction]],
    M: Sequence[Sequence[Fraction]],
    r_readout: Sequence[Fraction],
) -> dict[str, Any]:
    """Restrict (W, M) to K = ker(r^T) using an exact rational basis B (columns = kernel basis)."""
    ker_vecs = exact_nullspace([list(r_readout)])
    if not ker_vecs:
        return {"dark_dim": 0, "basis": [], "W_dark": [], "M_dark": [], "generalized": None, "euclidean_eigs": []}
    # Columns of B are ker_vecs
    B = mat_T(ker_vecs)  # shape (d, r)
    W_dark = mat_mul(mat_T(B), mat_mul(W, B))
    M_dark = mat_mul(mat_T(B), mat_mul(M, B))
    gen = generalized_spectrum(W_dark, M_dark)
    # For the ordinary Euclidean dark Gramian, orthonormalize B in Euclidean norm via QR
    B_np = mat_to_np(B)
    Q_orth, _ = np.linalg.qr(B_np)
    G_eucl = Q_orth.T @ mat_to_np(W) @ Q_orth
    eucl_eigs = [float(v) for v in np.linalg.eigvalsh(G_eucl)[::-1]]
    return {
        "dark_dim": len(ker_vecs),
        "basis": B,
        "W_dark": W_dark,
        "M_dark": M_dark,
        "generalized": gen,
        "euclidean_eigs": eucl_eigs,
    }


# ---------------------------------------------------------------------------
# Linear & Bounded Local Nonlinear Recurrent Circuit Operators + Enclosures
# ---------------------------------------------------------------------------

VALID_ACTIVATIONS = ("linear", "odd_cubic", "tanh")


def _act_val_and_deriv(name: str, z: float) -> tuple[float, float]:
    if name == "linear":
        return z, 1.0
    if name == "odd_cubic":
        return 0.5 * z + 0.0625 * (z ** 3), 0.5 + 0.1875 * (z ** 2)
    if name == "tanh":
        t = math.tanh(z)
        return t, 1.0 - t * t
    raise ValueError(f"unsupported activation: {name}")


def parse_circuit(raw: dict[str, Any]) -> dict[str, Any]:
    if raw.get("family") != "intrinsic_recurrent_v1":
        raise ValueError(f"unsupported family: {raw.get('family')}")
    d = raw["state_dim"]
    m = raw["hidden_dim"]
    din = raw["input_dim"]
    act = raw["activation"]
    if act not in VALID_ACTIVATIONS:
        raise ValueError(f"unsupported activation: {act}")
    sched = list(raw["schedule"])
    blocks: dict[str, Any] = {}
    for bid, blk in raw["blocks"].items():
        W_in = mat_q(blk["W_in"])
        b_in = vec_q(blk["b_in"])
        W_out = mat_q(blk["W_out"])
        b_out = vec_q(blk["b_out"])
        B_inp = mat_q(blk["B_inp"])
        alpha_res = Q(blk.get("alpha_res", 1))
        if mat_shape(W_in) != (m, d) or len(b_in) != m or mat_shape(W_out) != (d, m) or len(b_out) != d or mat_shape(B_inp) != (d, din):
            raise ValueError(f"block '{bid}' shape mismatch")
        blocks[bid] = {
            "W_in": W_in, "b_in": b_in, "W_out": W_out, "b_out": b_out,
            "B_inp": B_inp, "alpha_res": alpha_res,
        }
    E_in = mat_q(raw["E_in"])
    r = vec_q(raw["r"])
    rb = Q(raw["rb"])
    if mat_shape(E_in) != (d, din) or len(r) != d:
        raise ValueError("interface shape mismatch")
    return {
        "family": "intrinsic_recurrent_v1",
        "state_dim": d, "hidden_dim": m, "input_dim": din,
        "activation": act, "schedule": sched, "blocks": blocks,
        "E_in": E_in, "r": r, "rb": rb,
    }


def serialize_circuit(parsed: dict[str, Any]) -> dict[str, Any]:
    return {
        "family": parsed["family"],
        "state_dim": parsed["state_dim"],
        "hidden_dim": parsed["hidden_dim"],
        "input_dim": parsed["input_dim"],
        "activation": parsed["activation"],
        "schedule": list(parsed["schedule"]),
        "blocks": {
            bid: {
                "W_in": mat_to_json(blk["W_in"]),
                "b_in": [q_to_json(v) for v in blk["b_in"]],
                "W_out": mat_to_json(blk["W_out"]),
                "b_out": [q_to_json(v) for v in blk["b_out"]],
                "B_inp": mat_to_json(blk["B_inp"]),
                "alpha_res": q_to_json(blk["alpha_res"]),
            }
            for bid, blk in sorted(parsed["blocks"].items())
        },
        "E_in": mat_to_json(parsed["E_in"]),
        "r": [q_to_json(v) for v in parsed["r"]],
        "rb": q_to_json(parsed["rb"]),
    }


def apply_tied_gauge(
    circuit: dict[str, Any],
    G: list[list[Fraction]],
    block_monos: dict[str, tuple[Sequence[int], Sequence[Fraction]]],
) -> dict[str, Any]:
    det, G_inv = mat_det_and_inv(G)
    if det == 0 or G_inv is None:
        raise ValueError("G singular")
    d = circuit["state_dim"]
    m = circuit["hidden_dim"]
    new_blocks: dict[str, Any] = {}
    for bid, blk in circuit["blocks"].items():
        perm, signs = block_monos[bid]
        W_in_rot = mat_mul(blk["W_in"], G_inv)
        W_in_new = [[signs[j] * W_in_rot[perm[j]][c] for c in range(d)] for j in range(m)]
        b_in_new = [signs[j] * blk["b_in"][perm[j]] for j in range(m)]
        W_out_rot = mat_mul(G, blk["W_out"])
        W_out_new = [[W_out_rot[ri][perm[j]] / signs[j] for j in range(m)] for ri in range(d)]
        b_out_new = mat_vec(G, blk["b_out"])
        B_inp_new = mat_mul(G, blk["B_inp"])
        new_blocks[bid] = {
            "W_in": W_in_new, "b_in": b_in_new, "W_out": W_out_new, "b_out": b_out_new,
            "B_inp": B_inp_new, "alpha_res": blk["alpha_res"],
        }
    return {
        **circuit,
        "blocks": new_blocks,
        "E_in": mat_mul(G, circuit["E_in"]),
        "r": mat_vec(mat_T(G_inv), circuit["r"]),
    }


def compute_exact_linear_gramian(circuit: dict[str, Any], delayed_start: int = 1) -> list[list[Fraction]]:
    """For activation == 'linear', compute the EXACT rational observability Gramian W = sum_{j=s}^T A_j^T A_j."""
    if circuit["activation"] != "linear":
        raise ValueError("exact linear Gramian requires linear activation")
    d = circuit["state_dim"]
    r_row = [list(circuit["r"])]  # shape (1, d)
    Phi = eye_q(d)
    W = [[Fraction(0)] * d for _ in range(d)]
    if delayed_start == 0:
        A0 = r_row
        W = mat_add(W, mat_mul(mat_T(A0), A0))
    for step_idx, bid in enumerate(circuit["schedule"], start=1):
        blk = circuit["blocks"][bid]
        J = mat_add(
            [[blk["alpha_res"] if i == j else Fraction(0) for j in range(d)] for i in range(d)],
            mat_mul(blk["W_out"], blk["W_in"]),
        )
        Phi = mat_mul(J, Phi)
        if step_idx >= delayed_start:
            Aj = mat_mul(r_row, Phi)
            W = mat_add(W, mat_mul(mat_T(Aj), Aj))
    return W


def rollout_and_local_gramian_float(
    circuit: dict[str, Any], u_raw: Sequence[Any], delayed_start: int = 1, cut_visit: int = 0
) -> dict[str, Any]:
    """Compute trajectory and exact analytic observability Gramian W_{cut, T} at state h_{cut}."""
    d = circuit["state_dim"]
    m = circuit["hidden_dim"]
    act = circuit["activation"]
    u = np.array([float(Q(x)) for x in u_raw], dtype=np.float64)
    E_in = mat_to_np(circuit["E_in"])
    r = np.array([float(v) for v in circuit["r"]], dtype=np.float64)
    rb = float(circuit["rb"])

    h = E_in @ u
    states = [h.copy()]
    scores = [float(r @ h + rb)]
    jacs: list[np.ndarray] = []

    for bid in circuit["schedule"]:
        blk = circuit["blocks"][bid]
        W_in = mat_to_np(blk["W_in"])
        b_in = np.array([float(v) for v in blk["b_in"]], dtype=np.float64)
        W_out = mat_to_np(blk["W_out"])
        b_out = np.array([float(v) for v in blk["b_out"]], dtype=np.float64)
        B_inp = mat_to_np(blk["B_inp"])
        a_res = float(blk["alpha_res"])

        pre = W_in @ h + b_in
        hid = np.zeros(m, dtype=np.float64)
        dphi = np.zeros(m, dtype=np.float64)
        for j in range(m):
            hid[j], dphi[j] = _act_val_and_deriv(act, float(pre[j]))
        J = a_res * np.eye(d) + W_out @ (dphi[:, None] * W_in)
        jacs.append(J)
        h = a_res * h + W_out @ hid + b_out + B_inp @ u
        states.append(h.copy())
        scores.append(float(r @ h + rb))

    # Build finite-horizon observability operator O_{cut, T} from visit `cut_visit` onward
    Phi = np.eye(d)
    rows: list[np.ndarray] = []
    if delayed_start == 0:
        rows.append(r.copy())
    for step_offset, J in enumerate(jacs[cut_visit:], start=1):
        Phi = J @ Phi
        if step_offset >= delayed_start:
            rows.append(r @ Phi)
    O_mat = np.vstack(rows) if rows else np.zeros((0, d))
    W_mat = O_mat.T @ O_mat
    return {
        "states": states,
        "scores": scores,
        "jacobians": jacs,
        "O_mat": O_mat,
        "W_mat": W_mat,
    }


def replay_nonlinear_perturbation(
    circuit: dict[str, Any], u_raw: Sequence[Any], cut_visit: int, delta_h: np.ndarray, delayed_start: int = 1
) -> dict[str, Any]:
    """Independent exact-replay finite-displacement response ||Delta_k q(h_cut; delta_h)||_2."""
    base = rollout_and_local_gramian_float(circuit, u_raw, delayed_start=delayed_start, cut_visit=cut_visit)
    d = circuit["state_dim"]
    m = circuit["hidden_dim"]
    act = circuit["activation"]
    u = np.array([float(Q(x)) for x in u_raw], dtype=np.float64)
    r = np.array([float(v) for v in circuit["r"]], dtype=np.float64)
    rb = float(circuit["rb"])

    h_p = base["states"][cut_visit] + delta_h
    scores_p = [float(r @ h_p + rb)]
    for bid in circuit["schedule"][cut_visit:]:
        blk = circuit["blocks"][bid]
        W_in = mat_to_np(blk["W_in"])
        b_in = np.array([float(v) for v in blk["b_in"]], dtype=np.float64)
        W_out = mat_to_np(blk["W_out"])
        b_out = np.array([float(v) for v in blk["b_out"]], dtype=np.float64)
        B_inp = mat_to_np(blk["B_inp"])
        a_res = float(blk["alpha_res"])
        pre = W_in @ h_p + b_in
        hid = np.array([_act_val_and_deriv(act, float(pre[j]))[0] for j in range(m)], dtype=np.float64)
        h_p = a_res * h_p + W_out @ hid + b_out + B_inp @ u
        scores_p.append(float(r @ h_p + rb))

    base_sub = base["scores"][cut_visit:]
    diffs = [scores_p[j] - base_sub[j] for j in range(delayed_start, len(base_sub))]
    return {
        "nonlinear_diffs": diffs,
        "nonlinear_l2_norm": float(math.sqrt(sum(x * x for x in diffs))),
        "linear_l2_norm": float(np.linalg.norm(base["O_mat"] @ delta_h)),
    }


def compute_intrinsic_regularity_and_enclosure(
    circuit: dict[str, Any],
    M: Sequence[Sequence[Fraction]],
    h0: np.ndarray,
    rho: float,
    eps_quant: float,
    eps_q_quant: float,
    horizon_k: int,
    domain_tube_radius: float,
) -> dict[str, Any]:
    """Independently compute gauge-invariant M-norm bounds L_M, H_M, L_q, and multi-visit remainder R_k(rho).

    Because every norm is evaluated in the whitened M^{1/2}-coordinates (A_tilde = M^{1/2} A M^{-1/2}),
    L_M, H_M, L_q, s_j, r_j, and R_k(rho) are STRICTLY invariant under all G in GL_d with M' = G^{-T} M G^{-1}!
    """
    M_np = mat_to_np(M)
    eigvals, eigvecs = np.linalg.eigh(M_np)
    if float(np.min(eigvals)) <= 0.0:
        raise ValueError("M must be strictly SPD for intrinsic enclosure")
    M_half = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
    M_inv_half = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

    d = circuit["state_dim"]
    act = circuit["activation"]
    r_vec = np.array([float(v) for v in circuit["r"]], dtype=np.float64)
    # Intrinsic readout Lipschitz L_q = ||M^{-1/2} r||_2 (gauge-invariant!)
    L_q = float(np.linalg.norm(M_inv_half @ r_vec))
    H_q = 0.0  # linear readout has zero curvature

    # Bound L_M and H_M over the M-ball ||h - h0||_M <= domain_tube_radius
    L_M = 0.0
    H_M = 0.0
    for bid in set(circuit["schedule"]):
        blk = circuit["blocks"][bid]
        W_in = mat_to_np(blk["W_in"])
        b_in = np.array([float(v) for v in blk["b_in"]], dtype=np.float64)
        W_out = mat_to_np(blk["W_out"])
        a_res = abs(float(blk["alpha_res"]))
        # Whitened matrices: W_in_tilde = W_in M^{-1/2}, W_out_tilde = M^{1/2} W_out
        W_in_tilde = W_in @ M_inv_half
        W_out_tilde = M_half @ W_out
        # For each unit j: |w_j^T h + b_j| <= |w_j^T h0 + b_j| + ||M^{-1/2} w_j||_2 * domain_tube_radius (gauge-invariant!)
        z_max = 0.0
        for j in range(circuit["hidden_dim"]):
            w_row_norm_M_dual = float(np.linalg.norm(W_in_tilde[j]))
            z_j_nom = abs(float(W_in[j] @ h0 + b_in[j]))
            z_max = max(z_max, z_j_nom + w_row_norm_M_dual * domain_tube_radius)
        if act == "linear":
            phi_d1 = 1.0
            phi_d2 = 0.0
        elif act == "tanh":
            # |tanh'(z)| <= 1, |tanh''(z)| = |2 tanh(z) sech^2(z)| <= 4 / (3*sqrt(3)) < 0.77
            phi_d1 = 1.0
            phi_d2 = 4.0 / (3.0 * math.sqrt(3.0))
        elif act == "odd_cubic":
            # phi'(z) = 1/2 + (3/16) z^2, phi''(z) = (3/8) z
            phi_d1 = 0.5 + 0.1875 * (z_max ** 2)
            phi_d2 = 0.375 * z_max
        else:
            raise ValueError(act)

        op_in = float(np.linalg.norm(W_in_tilde, ord=2))
        op_out = float(np.linalg.norm(W_out_tilde, ord=2))
        row_max_in = max(float(np.linalg.norm(W_in_tilde[j])) for j in range(circuit["hidden_dim"]))
        L_b = a_res + op_out * phi_d1 * op_in
        # ||J(h) - J(h0)||_{M->M} <= ||W_out_tilde||_2 * phi_d2 * max_j(||w_j||_{M^*}) * ||W_in_tilde||_2 * ||h-h0||_M
        H_b = op_out * phi_d2 * row_max_in * op_in
        L_M = max(L_M, L_b)
        H_M = max(H_M, H_b)

    # Propagate s_j (total perturbation M-norm) and r_j (nonlinear + quantization state remainder)
    s_seq = [rho]
    r_seq = [0.0]
    domain_exited = rho > domain_tube_radius
    for _ in range(horizon_k):
        s_prev = s_seq[-1]
        r_prev = r_seq[-1]
        r_next = L_M * r_prev + 0.5 * H_M * (s_prev ** 2) + eps_quant
        s_next = L_M * s_prev + eps_quant
        r_seq.append(r_next)
        s_seq.append(s_next)
        if s_next > domain_tube_radius:
            domain_exited = True

    step_readout_errs = [L_q * r_seq[j] + 0.5 * H_q * (s_seq[j] ** 2) + eps_q_quant for j in range(1, horizon_k + 1)]
    R_k = float(math.sqrt(sum(e * e for e in step_readout_errs)))
    max_readout_err = max(step_readout_errs, default=0.0)
    return {
        "L_M": L_M,
        "H_M": H_M,
        "L_q": L_q,
        "domain_exited": domain_exited,
        "max_s_M": max(s_seq),
        "r_seq": r_seq,
        "R_k": R_k,
        "R_k_over_rho": R_k / rho if rho > 0 else float("inf"),
        "max_readout_err": max_readout_err,
    }
