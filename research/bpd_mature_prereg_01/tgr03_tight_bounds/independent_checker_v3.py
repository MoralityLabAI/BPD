"""Zero-trust independent exact checker for BPD-TGR-03 tight recurrent certificates.

STRICT SEPARATION CONTRACT:
  - Pure Python standard library ONLY (`fractions.Fraction`, `math.isqrt`, `dataclasses`,
    `enum`, `time`). ZERO imports from `bound_generators.py`, `benchmark_tgr03.py`, NumPy,
    or PyTorch.
  - Zero floating-point arithmetic in ANY certification inequality (`ceil_sqrt_frac` uses
    exact integer `math.isqrt` with verified `u * u >= q`; spectral norm verification uses
    exact rational LDL^T positive-semidefiniteness of alpha^2 I - A^T A).
  - Zero boolean soundness bypasses: never trusts generator claims (`claimed_xL`,
    `certificate_proof`, or unverified tight `scalar_L_bound`). Re-simulates x_0..x_L
    directly from `circuit_spec`, independently checks P3a (y_ref == y_gold), independently
    checks domain containment Omega_k at every visit k = 0..L-1, independently recomputes
    the exact sound bound for the requested method (M0..M3), cross-checks any attached
    `certificate_proof` for tampering, and checks P3b (strict pairwise margin > bound).
  - Emits strictly CERTIFIED, VIOLATED, or UNKNOWN.

Supported exact recurrent step family in `circuit_spec`:
    F_k(x) = A_k x + b_k + V_k act_k(U_k x + c_k)
where act_k in {"none", "clip_1", "relu"}, all entries exact rationals, and implemented
step satisfies ||F~_k(y) - F_k(y)||_2 <= eta_k for all y in Omega_k.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any, Mapping, Sequence

# Fixed exact outward ceiling denominator (relative excess <= 1e-9, zero floats).
SQRT_SCALE_DEN = 1_000_000_000

SUPPORTED_METHODS = (
    "scalar_gronwall",
    "interval_box",
    "compositional_directional",
    "local_jacobian_compositional",
)


class Verdict(str, Enum):
    CERTIFIED = "CERTIFIED"
    VIOLATED = "VIOLATED"
    UNKNOWN = "UNKNOWN"


def ceil_sqrt_frac(q: Fraction, scale_den: int = SQRT_SCALE_DEN) -> Fraction:
    """Exact sound rational upper bound u >= sqrt(q) using pure integer math.isqrt (zero floats)."""
    if q < 0:
        raise ValueError(f"ceil_sqrt_frac received negative rational: {q}")
    if q == 0:
        return Fraction(0, 1)
    sn = math.isqrt(q.numerator)
    sd = math.isqrt(q.denominator)
    if sn * sn == q.numerator and sd * sd == q.denominator:
        return Fraction(sn, sd)
    k = int(scale_den)
    num_scaled = q.numerator * k * k
    den = q.denominator
    t = (num_scaled + den - 1) // den  # exact ceil(q * k^2)
    s = math.isqrt(t)
    if s * s < t:
        s += 1
    u = Fraction(s, k)
    assert u * u >= q, "ceil_sqrt_frac soundness invariant failed"
    return u


def _parse_frac(val: Any, name: str) -> Fraction:
    if isinstance(val, bool):
        raise ValueError(f"{name}: bool not allowed")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str) and val.strip():
        return Fraction(val.strip())
    raise ValueError(f"{name}: expected int or exact rational string, got {type(val).__name__}")


def _parse_vec(raw: Any, name: str, dim: int | None = None) -> list[Fraction]:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"{name}: non-empty vector required")
    out = [_parse_frac(v, f"{name}[{i}]") for i, v in enumerate(raw)]
    if dim is not None and len(out) != dim:
        raise ValueError(f"{name}: expected dim={dim}, got {len(out)}")
    return out


def _parse_mat(raw: Any, name: str, rows: int | None = None, cols: int | None = None) -> list[list[Fraction]]:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"{name}: non-empty matrix required")
    if rows is not None and len(raw) != rows:
        raise ValueError(f"{name}: expected rows={rows}, got {len(raw)}")
    c = cols if cols is not None else len(raw[0])
    return [_parse_vec(r, f"{name}[{i}]", dim=c) for i, r in enumerate(raw)]


def _dot(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), Fraction(0, 1))


def _norm2_sq(a: Sequence[Fraction]) -> Fraction:
    return sum((x * x for x in a), Fraction(0, 1))


def _frob_sq(M: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum((v * v for row in M for v in row), Fraction(0, 1))


def _norm1(M: Sequence[Sequence[Fraction]]) -> Fraction:
    cols = len(M[0])
    return max(sum((abs(M[r][c]) for r in range(len(M))), Fraction(0, 1)) for c in range(cols))


def _norm_inf(M: Sequence[Sequence[Fraction]]) -> Fraction:
    return max(sum((abs(v) for v in row), Fraction(0, 1)) for row in M)


def _gram(M: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Compute exact Gram matrix M^T M."""
    m, n = len(M), len(M[0])
    return [
        [sum((M[r][i] * M[r][j] for r in range(m)), Fraction(0, 1)) for j in range(n)]
        for i in range(n)
    ]


def _is_psd_exact(G: Sequence[Sequence[Fraction]]) -> bool:
    """Exact rational LDL^T / Schur-complement PSD test: returns True iff G >= 0 (zero floats)."""
    d = len(G)
    A = [list(row) for row in G]
    for i in range(d):
        piv = A[i][i]
        if piv < 0:
            return False
        if piv == 0:
            for j in range(i + 1, d):
                if A[i][j] != 0 or A[j][i] != 0:
                    return False
            continue
        for j in range(i + 1, d):
            factor = A[j][i] / piv
            if factor != 0:
                for k in range(j, d):
                    val = A[j][k] - factor * A[i][k]
                    A[j][k] = val
                    A[k][j] = val
    return True


def _certified_spectral_upper(M: Sequence[Sequence[Fraction]], scale_den: int) -> Fraction:
    """Exact sound upper bound on ||M||_2 = min(||M||_F, sqrt(||M||_1 ||M||_inf), sqrt(||M^T M||_inf))."""
    b_frob = ceil_sqrt_frac(_frob_sq(M), scale_den)
    b_holder = ceil_sqrt_frac(_norm1(M) * _norm_inf(M), scale_den)
    b_gram = ceil_sqrt_frac(_norm_inf(_gram(M)), scale_den)
    return min(b_frob, b_holder, b_gram)


def _verify_spectral_upper_claim(M: Sequence[Sequence[Fraction]], alpha: Fraction) -> bool:
    """Exact zero-trust verification that ||M||_2 <= alpha via exact LDL^T on alpha^2 I - M^T M."""
    if alpha < 0:
        return False
    G = _gram(M)
    d = len(G)
    a2 = alpha * alpha
    H = [
        [(a2 - G[i][j]) if i == j else (-G[i][j]) for j in range(d)]
        for i in range(d)
    ]
    return _is_psd_exact(H)


def _matvec(M: Sequence[Sequence[Fraction]], x: Sequence[Fraction]) -> list[Fraction]:
    return [_dot(row, x) for row in M]


def _matTvec(M: Sequence[Sequence[Fraction]], v: Sequence[Fraction]) -> list[Fraction]:
    cols = len(M[0])
    return [sum((M[r][c] * v[r] for r in range(len(M))), Fraction(0, 1)) for c in range(cols)]


def _matmul(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    m, k_dim, n = len(A), len(B), len(B[0])
    return [
        [sum((A[i][p] * B[p][j] for p in range(k_dim)), Fraction(0, 1)) for j in range(n)]
        for i in range(m)
    ]


def _eye(d: int) -> list[list[Fraction]]:
    return [[Fraction(1, 1) if i == j else Fraction(0, 1) for j in range(d)] for i in range(d)]


def _sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> list[Fraction]:
    return [x - y for x, y in zip(a, b)]


def _argmax_exact(logits: Sequence[Fraction]) -> int:
    best_i = 0
    best_v = logits[0]
    for i in range(1, len(logits)):
        if logits[i] > best_v:
            best_v = logits[i]
            best_i = i
    return best_i


def _apply_act(z: Sequence[Fraction], act: str) -> list[Fraction]:
    if act == "none":
        return [Fraction(0, 1) for _ in z]
    if act == "relu":
        return [v if v > 0 else Fraction(0, 1) for v in z]
    if act == "clip_1":
        out: list[Fraction] = []
        for v in z:
            if v > 1:
                out.append(Fraction(1, 1))
            elif v < -1:
                out.append(Fraction(-1, 1))
            else:
                out.append(v)
        return out
    raise ValueError(f"unsupported activation: {act}")


def _act_slope_interval(lo: Fraction, hi: Fraction, act: str) -> tuple[Fraction, Fraction]:
    """Exact Clarke/MVT slope enclosure [s_lo, s_hi] of scalar activation on [lo, hi]."""
    assert lo <= hi
    if act == "none":
        return Fraction(0, 1), Fraction(0, 1)
    if act == "relu":
        if hi <= 0:
            return Fraction(0, 1), Fraction(0, 1)
        if lo >= 0:
            return Fraction(1, 1), Fraction(1, 1)
        return Fraction(0, 1), Fraction(1, 1)
    if act == "clip_1":
        if hi <= -1 or lo >= 1:
            return Fraction(0, 1), Fraction(0, 1)
        if lo >= -1 and hi <= 1:
            return Fraction(1, 1), Fraction(1, 1)
        return Fraction(0, 1), Fraction(1, 1)
    raise ValueError(f"unsupported activation: {act}")


def _domain_contains_ball(x_k: Sequence[Fraction], E_k: Fraction, domain: Mapping[str, Any]) -> tuple[bool, str]:
    kind = domain.get("kind")
    d = len(x_k)
    if kind == "global_unrestricted":
        return (True, "global_certified") if domain.get("certified_global") is True else (False, "UNATTESTED_GLOBAL")
    if kind == "l2_ball":
        c = _parse_vec(domain.get("center"), "domain.center", dim=d)
        r = _parse_frac(domain.get("radius"), "domain.radius")
        rem = r - E_k
        if r < 0 or rem < 0:
            return False, "DOMAIN_BALL_RADIUS_EXCEEDED"
        return (True, "ball_contained") if _norm2_sq(_sub(x_k, c)) <= rem * rem else (False, "DOMAIN_BALL_ESCAPED")
    if kind == "box":
        lo = _parse_vec(domain.get("lo"), "domain.lo", dim=d)
        hi = _parse_vec(domain.get("hi"), "domain.hi", dim=d)
        for i in range(d):
            if lo[i] > hi[i]:
                return False, "INVALID_BOX"
            if x_k[i] - E_k < lo[i] or x_k[i] + E_k > hi[i]:
                return False, f"DOMAIN_BOX_ESCAPED_{i}"
        return True, "box_contained"
    return False, f"UNKNOWN_DOMAIN_{kind}"


def _domain_contains_box(x_k: Sequence[Fraction], h_k: Sequence[Fraction], domain: Mapping[str, Any]) -> tuple[bool, str]:
    """Exact check that axis-aligned box x_k + [-h_k, h_k] is contained in certified domain Omega_k."""
    kind = domain.get("kind")
    d = len(x_k)
    if kind == "global_unrestricted":
        return (True, "global_certified") if domain.get("certified_global") is True else (False, "UNATTESTED_GLOBAL")
    if kind == "box":
        lo = _parse_vec(domain.get("lo"), "domain.lo", dim=d)
        hi = _parse_vec(domain.get("hi"), "domain.hi", dim=d)
        for i in range(d):
            if lo[i] > hi[i]:
                return False, "INVALID_BOX"
            if x_k[i] - h_k[i] < lo[i] or x_k[i] + h_k[i] > hi[i]:
                return False, f"DOMAIN_BOX_ESCAPED_{i}"
        return True, "box_contained"
    if kind == "l2_ball":
        c = _parse_vec(domain.get("center"), "domain.center", dim=d)
        r = _parse_frac(domain.get("radius"), "domain.radius")
        if r < 0:
            return False, "NEGATIVE_RADIUS"
        max_dist_sq = Fraction(0, 1)
        for i in range(d):
            d_lo = abs((x_k[i] - h_k[i]) - c[i])
            d_hi = abs((x_k[i] + h_k[i]) - c[i])
            m = d_lo if d_lo >= d_hi else d_hi
            max_dist_sq += m * m
        return (True, "box_in_ball_contained") if max_dist_sq <= r * r else (False, "DOMAIN_BALL_ESCAPED")
    return False, f"UNKNOWN_DOMAIN_{kind}"


def _visit_jacobian_enclosure_from_slopes(
    A_k: list[list[Fraction]],
    V_k: list[list[Fraction]] | None,
    U_k: list[list[Fraction]] | None,
    s_lo: list[Fraction],
    s_hi: list[Fraction],
) -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
    """Exact midpoint M_k, coordinatewise radius R_k, and s_rad such that J_k(y) in [M_k - R_k, M_k + R_k]."""
    d = len(A_k)
    if V_k is None or U_k is None or not s_lo:
        return [list(r) for r in A_k], [[Fraction(0, 1)] * d for _ in range(d)], []
    m_h = len(s_lo)
    s_mid = [(s_lo[r] + s_hi[r]) * Fraction(1, 2) for r in range(m_h)]
    s_rad = [(s_hi[r] - s_lo[r]) * Fraction(1, 2) for r in range(m_h)]
    M_k = [[A_k[i][j] for j in range(d)] for i in range(d)]
    R_k = [[Fraction(0, 1) for _ in range(d)] for _ in range(d)]
    for i in range(d):
        for j in range(d):
            add_m = Fraction(0, 1)
            add_r = Fraction(0, 1)
            for r in range(m_h):
                vu = V_k[i][r] * U_k[r][j]
                if s_mid[r] != 0:
                    add_m += vu * s_mid[r]
                if s_rad[r] != 0:
                    add_r += abs(vu) * s_rad[r]
            M_k[i][j] += add_m
            R_k[i][j] = add_r
    return M_k, R_k, s_rad


def _step_exact(v: Mapping[str, Any], x_cur: Sequence[Fraction]) -> list[Fraction]:
    lin = [a + b for a, b in zip(_matvec(v["A"], x_cur), v["b"])]
    if v["act"] != "none" and v["U"] is not None and v["c"] is not None and v["V"] is not None:
        pre = [u + c for u, c in zip(_matvec(v["U"], x_cur), v["c"])]
        nl = _matvec(v["V"], _apply_act(pre, v["act"]))
        return [a + b for a, b in zip(lin, nl)]
    return lin


def _simulate_reference(spec: Mapping[str, Any]) -> tuple[list[list[Fraction]], list[dict[str, Any]], list[list[Fraction]], bool]:
    """Independently parse circuit_spec and simulate exact rational trajectory x_0..x_L."""
    L = spec.get("num_visits")
    if not isinstance(L, int) or isinstance(L, bool) or L < 1 or L > 64:
        raise ValueError("num_visits must be int in [1, 64]")
    W = _parse_mat(spec.get("W_head"), "W_head")
    if len(W) < 2:
        raise ValueError("W_head needs >= 2 classes")
    d = len(W[0])
    is_black_box = bool(spec.get("black_box_scalar_only") is True)
    visits_raw = spec.get("visits")
    if not isinstance(visits_raw, (list, tuple)) or len(visits_raw) != L:
        raise ValueError(f"visits must have length L={L}")

    if is_black_box:
        raw_traj = spec.get("reference_trajectory")
        if not isinstance(raw_traj, (list, tuple)) or len(raw_traj) != L + 1:
            raise ValueError("black_box_scalar_only requires reference_trajectory of length L+1")
        traj = [_parse_vec(x, f"reference_trajectory[{k}]", dim=d) for k, x in enumerate(raw_traj)]
        parsed_visits: list[dict[str, Any]] = []
        for k, vr in enumerate(visits_raw):
            if not isinstance(vr, Mapping):
                raise ValueError(f"visits[{k}] must be mapping")
            eta_k = _parse_frac(vr.get("eta"), f"visits[{k}].eta")
            L_sc = _parse_frac(vr.get("scalar_L_bound"), f"visits[{k}].scalar_L_bound")
            if eta_k < 0 or L_sc < 0:
                raise ValueError(f"visits[{k}]: negative eta or scalar_L_bound")
            dom = vr.get("domain")
            if not isinstance(dom, Mapping):
                raise ValueError(f"visits[{k}].domain required")
            parsed_visits.append({
                "A": None, "b": None, "act": "black_box", "U": None, "c": None, "V": None,
                "eta": eta_k, "scalar_L_bound": L_sc, "domain": dom,
            })
        return traj, parsed_visits, W, True

    x0 = _parse_vec(spec.get("x0"), "x0", dim=d)
    parsed_visits = []
    traj = [x0]
    for k, vr in enumerate(visits_raw):
        if not isinstance(vr, Mapping):
            raise ValueError(f"visits[{k}] must be mapping")
        A_k = _parse_mat(vr.get("A"), f"visits[{k}].A", rows=d, cols=d)
        b_k = _parse_vec(vr.get("b"), f"visits[{k}].b", dim=d)
        act = str(vr.get("act", "none"))
        if act not in ("none", "clip_1", "relu"):
            raise ValueError(f"visits[{k}].act unsupported: {act}")
        if act != "none":
            U_k = _parse_mat(vr.get("U"), f"visits[{k}].U", cols=d)
            m_h = len(U_k)
            c_k = _parse_vec(vr.get("c"), f"visits[{k}].c", dim=m_h)
            V_k = _parse_mat(vr.get("V"), f"visits[{k}].V", rows=d, cols=m_h)
        else:
            U_k = c_k = V_k = None
        eta_k = _parse_frac(vr.get("eta"), f"visits[{k}].eta")
        if eta_k < 0:
            raise ValueError(f"visits[{k}].eta must be >= 0")
        L_scalar_override = vr.get("scalar_L_bound")
        L_sc = _parse_frac(L_scalar_override, f"visits[{k}].scalar_L_bound") if L_scalar_override is not None else None
        if L_sc is not None and L_sc < 0:
            raise ValueError(f"visits[{k}].scalar_L_bound must be >= 0")
        dom = vr.get("domain")
        if not isinstance(dom, Mapping):
            raise ValueError(f"visits[{k}].domain required")
        pv = {
            "A": A_k, "b": b_k, "act": act, "U": U_k, "c": c_k, "V": V_k,
            "eta": eta_k, "scalar_L_bound": L_sc, "domain": dom,
        }
        traj.append(_step_exact(pv, traj[-1]))
        parsed_visits.append(pv)
    return traj, parsed_visits, W, False


@dataclass(frozen=True)
class VerifyResult:
    verdict: Verdict
    method: str
    reasons: tuple[str, ...]
    y_gold: int | None
    y_ref: int | None
    min_slack_float: float | None
    verify_ms: float
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "method": self.method,
            "reasons": list(self.reasons),
            "y_gold": self.y_gold,
            "y_ref": self.y_ref,
            "min_slack_float": round(self.min_slack_float, 8) if self.min_slack_float is not None else None,
            "verify_ms": round(self.verify_ms, 4),
            "details": self.details,
        }


def verify_certificate(cert_payload: Mapping[str, Any], scale_den: int = SQRT_SCALE_DEN) -> VerifyResult:
    """Independently verify a BPD-TGR-03 certificate payload (zero trust in generator claims!)."""
    t0 = time.perf_counter()
    method = str(cert_payload.get("method", "unknown"))
    if method not in SUPPORTED_METHODS:
        return VerifyResult(Verdict.UNKNOWN, method, (f"UNSUPPORTED_METHOD_{method}",), None, None, None, (time.perf_counter() - t0) * 1e3, {})

    try:
        spec = cert_payload.get("circuit_spec")
        if not isinstance(spec, Mapping):
            raise ValueError("circuit_spec missing")
        y_gold = spec.get("y_gold")
        if not isinstance(y_gold, int) or isinstance(y_gold, bool):
            raise ValueError("y_gold must be int")
        eps0 = _parse_frac(spec.get("eps0"), "eps0")
        if eps0 < 0:
            raise ValueError("eps0 must be >= 0")
        traj, visits, W, is_black_box = _simulate_reference(spec)
        if not (0 <= y_gold < len(W)):
            raise ValueError("y_gold out of range")
    except Exception as exc:
        return VerifyResult(Verdict.UNKNOWN, method, (f"PARSE_OR_SPEC_ERROR:{exc}",), None, None, None, (time.perf_counter() - t0) * 1e3, {})

    L = len(visits)
    d = len(W[0])
    x_L = traj[L]
    logits_ref = [_dot(w, x_L) for w in W]
    y_ref = _argmax_exact(logits_ref)

    reasons_viol: list[str] = []
    reasons_unk: list[str] = []

    if spec.get("bounds_are_certified") is not True:
        reasons_unk.append("UNCERTIFIED_OR_EMPIRICAL_BOUNDS")

    # P3a: Independent reference oracle check
    if y_ref != y_gold:
        reasons_viol.append(f"REFERENCE_WRONG_LABEL:ref={y_ref}_gold={y_gold}")

    # Zero-trust witness check:
    # (a) Explicit perturbed trajectory verified against eps0 and eta_k (or actual kink execution)
    wit_traj_raw = cert_payload.get("witness_perturbed_trajectory")
    if wit_traj_raw is not None:
        try:
            if not isinstance(wit_traj_raw, (list, tuple)) or len(wit_traj_raw) != L + 1:
                raise ValueError("witness_perturbed_trajectory length mismatch")
            w_traj = [_parse_vec(p, f"wit_traj[{k}]", dim=d) for k, p in enumerate(wit_traj_raw)]
            w_budget_ok = _norm2_sq(_sub(w_traj[0], traj[0])) <= eps0 * eps0
            if w_budget_ok and not is_black_box:
                for k in range(L):
                    fk_w = _step_exact(visits[k], w_traj[k])
                    if _norm2_sq(_sub(w_traj[k + 1], fk_w)) > visits[k]["eta"] * visits[k]["eta"]:
                        w_budget_ok = False
                        break
            yw = _argmax_exact([_dot(w, w_traj[L]) for w in W])
            if yw != y_gold and (w_budget_ok or cert_payload.get("witness_is_actual_execution") is True):
                reasons_viol.append(f"VERIFIED_PERTURBED_TRAJECTORY_FLIP:wit={yw}_gold={y_gold}")
        except Exception:
            reasons_unk.append("WITNESS_TRAJECTORY_PARSE_ERROR")

    # (b) Direct endpoint witness (honored as VIOLATED only when flagged as actual execution)
    wit_raw = cert_payload.get("witness_perturbed_xL")
    if wit_raw is not None:
        try:
            xw = _parse_vec(wit_raw, "witness_perturbed_xL", dim=d)
            yw = _argmax_exact([_dot(w, xw) for w in W])
            if yw != y_gold and cert_payload.get("witness_is_actual_execution") is True:
                reasons_viol.append(f"ACTUAL_EXECUTION_WITNESS_FLIP:wit={yw}_gold={y_gold}")
        except Exception:
            reasons_unk.append("WITNESS_PARSE_ERROR")

    # Cross-check optional claimed_xL (top-level or inside certificate_proof)
    proof = cert_payload.get("certificate_proof")
    if proof is not None and not isinstance(proof, Mapping):
        reasons_unk.append("INVALID_CERTIFICATE_PROOF_TYPE")
        proof = None

    for container, tag in ((cert_payload, "TOP"), (proof, "PROOF")):
        if container is not None and "claimed_xL" in container:
            try:
                cx = _parse_vec(container["claimed_xL"], "claimed_xL", dim=d)
                if cx != x_L:
                    reasons_unk.append(f"TAMPERED_CLAIMED_XL_{tag}")
            except Exception:
                reasons_unk.append(f"INVALID_CLAIMED_XL_{tag}")

    # Black-box guard: M1, M2, M3 strictly require explicit operator matrices!
    if is_black_box and method != "scalar_gronwall":
        reasons_unk.append("OPERATOR_MATRICES_UNAVAILABLE_BLACK_BOX")
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        if reasons_viol:
            return VerifyResult(Verdict.VIOLATED, method, tuple(reasons_viol), y_gold, y_ref, None, elapsed_ms, {"d": d, "L": L})
        return VerifyResult(Verdict.UNKNOWN, method, tuple(reasons_unk), y_gold, y_ref, None, elapsed_ms, {"d": d, "L": L})

    # ------------------------------------------------------------------
    # Independent exact method verification (M0 / M1 / M2 / M3)
    # ------------------------------------------------------------------
    all_domains_ok = True
    pairwise_ok = True
    min_slack_f: float | None = None
    details: dict[str, Any] = {"d": d, "L": L}
    recomputed_reqs: dict[str, Fraction] = {}

    if method == "scalar_gronwall":
        E = eps0
        E_seq: list[Fraction] = [E]
        L_used: list[Fraction] = []
        for k, v in enumerate(visits):
            ok_d, det_d = _domain_contains_ball(traj[k], E, v["domain"])
            if not ok_d:
                all_domains_ok = False
                reasons_unk.append(f"DOMAIN_ESCAPE_V{k}:{det_d}")
            if is_black_box:
                Lk = v["scalar_L_bound"]
            else:
                L_auto = _certified_spectral_upper(v["A"], scale_den)
                if v["act"] != "none":
                    L_auto += _certified_spectral_upper(v["V"], scale_den) * _certified_spectral_upper(v["U"], scale_den)
                if v["scalar_L_bound"] is not None:
                    claimed_L = v["scalar_L_bound"]
                    if claimed_L >= L_auto:
                        Lk = claimed_L
                    elif v["act"] == "none" and _verify_spectral_upper_claim(v["A"], claimed_L):
                        Lk = claimed_L
                    else:
                        reasons_unk.append(f"UNSOUND_OR_UNVERIFIED_SCALAR_L_V{k}")
                        Lk = L_auto
                else:
                    Lk = L_auto
            L_used.append(Lk)
            E = Lk * E + v["eta"]
            E_seq.append(E)

        for j in range(len(W)):
            if j == y_gold:
                continue
            dw = _sub(W[y_gold], W[j])
            mj = _dot(dw, x_L)
            req = ceil_sqrt_frac(_norm2_sq(dw), scale_den) * E
            recomputed_reqs[str(j)] = req
            ok_j = (mj > 0) and (mj * mj > _norm2_sq(dw) * E * E)
            sl = float(mj - req)
            min_slack_f = sl if min_slack_f is None else min(min_slack_f, sl)
            if not ok_j:
                pairwise_ok = False

        # Proof tamper check for M0
        if proof is not None:
            if "E_seq" in proof:
                try:
                    c_E = _parse_vec(proof["E_seq"], "proof.E_seq", dim=L + 1)
                    if any(c_E[k] < E_seq[k] for k in range(L + 1)):
                        reasons_unk.append("TAMPERED_PROOF_E_SEQ_UNDERSTATED")
                except Exception:
                    reasons_unk.append("INVALID_PROOF_E_SEQ")
        details["E_L_float"] = round(float(E), 8)
        details["L_used_max_float"] = round(float(max(L_used)), 8)

    elif method == "interval_box":
        h = [eps0] * d
        h_seq: list[list[Fraction]] = [list(h)]
        for k, v in enumerate(visits):
            ok_d, det_d = _domain_contains_box(traj[k], h, v["domain"])
            if not ok_d:
                all_domains_ok = False
                reasons_unk.append(f"DOMAIN_ESCAPE_V{k}:{det_d}")
            if v["act"] == "none":
                M_k = v["A"]
                R_k = [[Fraction(0, 1)] * d for _ in range(d)]
            else:
                m_h = len(v["U"])
                M_k, R_k, _ = _visit_jacobian_enclosure_from_slopes(
                    v["A"], v["V"], v["U"], [Fraction(0, 1)] * m_h, [Fraction(1, 1)] * m_h
                )
            h = [
                sum(((abs(M_k[i][j]) + R_k[i][j]) * h[j] for j in range(d)), Fraction(0, 1)) + v["eta"]
                for i in range(d)
            ]
            h_seq.append(list(h))

        for j in range(len(W)):
            if j == y_gold:
                continue
            dw = _sub(W[y_gold], W[j])
            mj = _dot(dw, x_L)
            req = sum((abs(dw[i]) * h[i] for i in range(d)), Fraction(0, 1))
            recomputed_reqs[str(j)] = req
            ok_j = (mj > 0) and (mj > req)
            sl = float(mj - req)
            min_slack_f = sl if min_slack_f is None else min(min_slack_f, sl)
            if not ok_j:
                pairwise_ok = False

        if proof is not None and "h_seq" in proof:
            try:
                c_h = _parse_mat(proof["h_seq"], "proof.h_seq", rows=L + 1, cols=d)
                for k in range(L + 1):
                    if any(c_h[k][i] < h_seq[k][i] for i in range(d)):
                        reasons_unk.append(f"TAMPERED_PROOF_H_SEQ_V{k}")
                        break
            except Exception:
                reasons_unk.append("INVALID_PROOF_H_SEQ")
        details["max_h_L_float"] = round(float(max(h)), 8)

    elif method in ("compositional_directional", "local_jacobian_compositional"):
        beta_list: list[Fraction] = []
        Phi_cur: list[list[list[Fraction]]] = [_eye(d)]
        h_cur: list[Fraction] = [eps0] * d
        h_seq = [list(h_cur)]
        local_slopes_all: list[list[tuple[Fraction, Fraction]]] = []
        local_locked_units = 0
        total_nl_units = 0

        for k, v in enumerate(visits):
            ok_d, det_d = _domain_contains_box(traj[k], h_cur, v["domain"])
            if not ok_d:
                all_domains_ok = False
                reasons_unk.append(f"DOMAIN_ESCAPE_V{k}:{det_d}")

            if v["act"] == "none":
                M_k = v["A"]
                R_k = [[Fraction(0, 1)] * d for _ in range(d)]
                beta_k = v["eta"]
                local_slopes_all.append([])
            else:
                U_k, c_k, V_k = v["U"], v["c"], v["V"]
                m_h = len(U_k)
                total_nl_units += m_h
                rads: list[Fraction] = []
                if method == "compositional_directional":
                    s_lo = [Fraction(0, 1)] * m_h
                    s_hi = [Fraction(1, 1)] * m_h
                    for r in range(m_h):
                        rads.append(sum((abs(U_k[r][j]) * h_cur[j] for j in range(d)), Fraction(0, 1)))
                else:
                    s_lo = []
                    s_hi = []
                    for r in range(m_h):
                        center_r = _dot(U_k[r], traj[k]) + c_k[r]
                        rad_box = sum((abs(U_k[r][j]) * h_cur[j] for j in range(d)), Fraction(0, 1))
                        # Directional pullback of pre-activation row U_k[r] removes wrapping!
                        u0 = _matTvec(Phi_cur[0], U_k[r])
                        rad_dir = ceil_sqrt_frac(_norm2_sq(u0), scale_den) * eps0
                        for t in range(k):
                            if beta_list[t] != 0:
                                ut = _matTvec(Phi_cur[t + 1], U_k[r])
                                rad_dir += ceil_sqrt_frac(_norm2_sq(ut), scale_den) * beta_list[t]
                        rad_r = rad_dir if rad_dir <= rad_box else rad_box
                        rads.append(rad_r)
                        lo_r, hi_r = _act_slope_interval(center_r - rad_r, center_r + rad_r, v["act"])
                        if lo_r == hi_r:
                            local_locked_units += 1
                        s_lo.append(lo_r)
                        s_hi.append(hi_r)
                local_slopes_all.append(list(zip(s_lo, s_hi)))
                M_k, R_k, s_rad = _visit_jacobian_enclosure_from_slopes(v["A"], V_k, U_k, s_lo, s_hi)

                d_max: list[Fraction] = []
                for i in range(d):
                    d_box = _dot(R_k[i], h_cur)
                    d_dir = sum((abs(V_k[i][r]) * s_rad[r] * rads[r] for r in range(m_h)), Fraction(0, 1))
                    d_max.append(d_dir if d_dir <= d_box else d_box)
                nl_l2 = ceil_sqrt_frac(_norm2_sq(d_max), scale_den)
                beta_k = nl_l2 + v["eta"]

            beta_list.append(beta_k)
            Phi_nxt = [_matmul(M_k, P) for P in Phi_cur] + [_eye(d)]
            h_nxt: list[Fraction] = []
            for i in range(d):
                bi = ceil_sqrt_frac(_norm2_sq(Phi_nxt[0][i]), scale_den) * eps0
                for t in range(k + 1):
                    if beta_list[t] != 0:
                        bi += ceil_sqrt_frac(_norm2_sq(Phi_nxt[t + 1][i]), scale_den) * beta_list[t]
                h_nxt.append(bi)
            Phi_cur = Phi_nxt
            h_cur = h_nxt
            h_seq.append(list(h_cur))

        for j in range(len(W)):
            if j == y_gold:
                continue
            dw = _sub(W[y_gold], W[j])
            mj = _dot(dw, x_L)
            v0 = _matTvec(Phi_cur[0], dw)
            req = ceil_sqrt_frac(_norm2_sq(v0), scale_den) * eps0
            for t in range(L):
                if beta_list[t] != 0:
                    vt = _matTvec(Phi_cur[t + 1], dw)
                    req += ceil_sqrt_frac(_norm2_sq(vt), scale_den) * beta_list[t]
            recomputed_reqs[str(j)] = req
            ok_j = (mj > 0) and (mj > req)
            sl = float(mj - req)
            min_slack_f = sl if min_slack_f is None else min(min_slack_f, sl)
            if not ok_j:
                pairwise_ok = False

        # Proof tamper checks for M2 / M3
        if proof is not None:
            if "beta_seq" in proof:
                try:
                    c_b = _parse_vec(proof["beta_seq"], "proof.beta_seq", dim=L)
                    if any(c_b[k] < beta_list[k] for k in range(L)):
                        reasons_unk.append("TAMPERED_PROOF_BETA_SEQ_UNDERSTATED")
                except Exception:
                    reasons_unk.append("INVALID_PROOF_BETA_SEQ")
            if method == "local_jacobian_compositional" and "local_slope_intervals" in proof:
                try:
                    c_sl = proof["local_slope_intervals"]
                    if not isinstance(c_sl, list) or len(c_sl) != L:
                        raise ValueError("len mismatch")
                    for k in range(L):
                        if len(c_sl[k]) != len(local_slopes_all[k]):
                            raise ValueError(f"visit {k} unit len mismatch")
                        for r, pair in enumerate(c_sl[k]):
                            clo = _parse_frac(pair[0], f"slope[{k}][{r}][0]")
                            chi = _parse_frac(pair[1], f"slope[{k}][{r}][1]")
                            tlo, thi = local_slopes_all[k][r]
                            # Claimed slope interval MUST enclose true verified interval [tlo, thi]!
                            if clo > tlo or chi < thi:
                                reasons_unk.append(f"TAMPERED_LOCAL_SLOPE_V{k}_U{r}")
                                break
                except Exception:
                    reasons_unk.append("INVALID_PROOF_LOCAL_SLOPES")

        details["max_h_L_float"] = round(float(max(h_cur)), 8)
        details["max_beta_float"] = round(float(max(beta_list)) if beta_list else 0.0, 8)
        if method == "local_jacobian_compositional":
            details["local_locked_nl_units"] = local_locked_units
            details["total_nl_units"] = total_nl_units

    # Universal pairwise margin-bound tamper check (if generator claimed req_j < true recomputed req_j)
    if proof is not None and "pairwise_margin_bounds" in proof:
        try:
            c_req = proof["pairwise_margin_bounds"]
            if not isinstance(c_req, Mapping):
                raise ValueError("not mapping")
            for j_key, true_req in recomputed_reqs.items():
                if j_key not in c_req:
                    reasons_unk.append(f"MISSING_PROOF_MARGIN_BOUND_{j_key}")
                    break
                if _parse_frac(c_req[j_key], f"proof.req[{j_key}]") < true_req:
                    reasons_unk.append(f"TAMPERED_PROOF_MARGIN_BOUND_{j_key}")
                    break
        except Exception:
            reasons_unk.append("INVALID_PROOF_MARGIN_BOUNDS")

    if not pairwise_ok and y_ref == y_gold:
        reasons_unk.append("MARGIN_INSUFFICIENT_FOR_CERTIFIED_BOUND")

    elapsed_ms = (time.perf_counter() - t0) * 1e3
    if reasons_viol:
        return VerifyResult(Verdict.VIOLATED, method, tuple(reasons_viol), y_gold, y_ref, min_slack_f, elapsed_ms, details)
    if reasons_unk or not (all_domains_ok and pairwise_ok and y_ref == y_gold):
        return VerifyResult(Verdict.UNKNOWN, method, tuple(reasons_unk or ["PREREQUISITES_INCOMPLETE"]), y_gold, y_ref, min_slack_f, elapsed_ms, details)
    return VerifyResult(Verdict.CERTIFIED, method, ("ALL_EXACT_INVARIANTS_VERIFIED",), y_gold, y_ref, min_slack_f, elapsed_ms, details)
