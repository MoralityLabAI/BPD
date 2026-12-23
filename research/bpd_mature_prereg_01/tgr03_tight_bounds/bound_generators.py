"""Separated bound-generation & certificate-serialization code for BPD-TGR-03 (M0..M3).

STRICT SEPARATION CONTRACT:
  - This module is the UNTRUSTED producer side: it computes method-specific exact-rational
    certificate proof objects (E_seq for M0; h_seq for M1; beta_seq + directional pullbacks
    for M2; beta_seq + h_seq + local slope locks + pullbacks for M3) and measures build
    time and serialized certificate byte size (both full payload and proof-only overhead).
  - ZERO imports from `independent_checker_v3.py`. Every generated certificate must be
    verified independently by `independent_checker_v3.verify_certificate`, which never
    trusts any field emitted here.
"""
from __future__ import annotations

import json
import math
import time
from fractions import Fraction
from typing import Any, Mapping, Sequence

SQRT_SCALE_DEN = 1_000_000_000

METHODS = (
    "scalar_gronwall",
    "interval_box",
    "compositional_directional",
    "local_jacobian_compositional",
)


def fstr(q: Fraction | int | str) -> str:
    if isinstance(q, str):
        return q
    if isinstance(q, int):
        return str(q)
    return f"{q.numerator}/{q.denominator}" if q.denominator != 1 else str(q.numerator)


def vec_str(v: Sequence[Fraction | int | str]) -> list[str]:
    return [fstr(x) for x in v]


def mat_str(M: Sequence[Sequence[Fraction | int | str]]) -> list[list[str]]:
    return [vec_str(r) for r in M]


def _pfrac(v: Any) -> Fraction:
    return v if isinstance(v, Fraction) else Fraction(str(v))


def _pvec(v: Sequence[Any]) -> list[Fraction]:
    return [_pfrac(x) for x in v]


def _pmat(M: Sequence[Sequence[Any]]) -> list[list[Fraction]]:
    return [_pvec(r) for r in M]


def _csqrt(q: Fraction, scale_den: int = SQRT_SCALE_DEN) -> Fraction:
    if q <= 0:
        return Fraction(0, 1)
    sn = math.isqrt(q.numerator)
    sd = math.isqrt(q.denominator)
    if sn * sn == q.numerator and sd * sd == q.denominator:
        return Fraction(sn, sd)
    k = int(scale_den)
    t = (q.numerator * k * k + q.denominator - 1) // q.denominator
    s = math.isqrt(t)
    if s * s < t:
        s += 1
    return Fraction(s, k)


def _dot(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), Fraction(0, 1))


def _n2sq(a: Sequence[Fraction]) -> Fraction:
    return sum((x * x for x in a), Fraction(0, 1))


def _mv(M: Sequence[Sequence[Fraction]], x: Sequence[Fraction]) -> list[Fraction]:
    return [_dot(r, x) for r in M]


def _mtv(M: Sequence[Sequence[Fraction]], v: Sequence[Fraction]) -> list[Fraction]:
    cols = len(M[0])
    return [sum((M[r][c] * v[r] for r in range(len(M))), Fraction(0, 1)) for c in range(cols)]


def _mm(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    m, k_dim, n = len(A), len(B), len(B[0])
    return [
        [sum((A[i][p] * B[p][j] for p in range(k_dim)), Fraction(0, 1)) for j in range(n)]
        for i in range(m)
    ]


def _eye(d: int) -> list[list[Fraction]]:
    return [[Fraction(1, 1) if i == j else Fraction(0, 1) for j in range(d)] for i in range(d)]


def _spec_up(M: Sequence[Sequence[Fraction]], scale_den: int) -> Fraction:
    frob = _csqrt(sum((v * v for r in M for v in r), Fraction(0, 1)), scale_den)
    cols = len(M[0])
    n1 = max(sum((abs(M[r][c]) for r in range(len(M))), Fraction(0, 1)) for c in range(cols))
    ni = max(sum((abs(v) for v in r), Fraction(0, 1)) for r in M)
    holder = _csqrt(n1 * ni, scale_den)
    G = [[sum((M[r][i] * M[r][j] for r in range(len(M))), Fraction(0, 1)) for j in range(cols)] for i in range(cols)]
    gram = _csqrt(max(sum((abs(v) for v in r), Fraction(0, 1)) for r in G), scale_den)
    return min(frob, holder, gram)


def _act(z: Sequence[Fraction], name: str) -> list[Fraction]:
    if name == "none":
        return [Fraction(0, 1) for _ in z]
    if name == "relu":
        return [v if v > 0 else Fraction(0, 1) for v in z]
    if name == "clip_1":
        return [Fraction(1, 1) if v > 1 else (Fraction(-1, 1) if v < -1 else v) for v in z]
    raise ValueError(name)


def _slope_iv(lo: Fraction, hi: Fraction, name: str) -> tuple[Fraction, Fraction]:
    if name == "none":
        return Fraction(0, 1), Fraction(0, 1)
    if name == "relu":
        if hi <= 0:
            return Fraction(0, 1), Fraction(0, 1)
        if lo >= 0:
            return Fraction(1, 1), Fraction(1, 1)
        return Fraction(0, 1), Fraction(1, 1)
    if name == "clip_1":
        if hi <= -1 or lo >= 1:
            return Fraction(0, 1), Fraction(0, 1)
        if lo >= -1 and hi <= 1:
            return Fraction(1, 1), Fraction(1, 1)
        return Fraction(0, 1), Fraction(1, 1)
    raise ValueError(name)


def _jac_enc(
    A: list[list[Fraction]],
    V: list[list[Fraction]] | None,
    U: list[list[Fraction]] | None,
    slo: list[Fraction],
    shi: list[Fraction],
) -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
    d = len(A)
    if V is None or U is None or not slo:
        return [list(r) for r in A], [[Fraction(0, 1)] * d for _ in range(d)], []
    mh = len(slo)
    smid = [(slo[r] + shi[r]) * Fraction(1, 2) for r in range(mh)]
    srad = [(shi[r] - slo[r]) * Fraction(1, 2) for r in range(mh)]
    M = [[A[i][j] for j in range(d)] for i in range(d)]
    R = [[Fraction(0, 1) for _ in range(d)] for _ in range(d)]
    for i in range(d):
        for j in range(d):
            am = Fraction(0, 1)
            ar = Fraction(0, 1)
            for r in range(mh):
                vu = V[i][r] * U[r][j]
                if smid[r] != 0:
                    am += vu * smid[r]
                if srad[r] != 0:
                    ar += abs(vu) * srad[r]
            M[i][j] += am
            R[i][j] = ar
    return M, R, srad


def _generate_proof_object(spec: Mapping[str, Any], method: str, scale_den: int = SQRT_SCALE_DEN) -> dict[str, Any]:
    """Producer-side computation of method-specific exact rational proof artifacts."""
    W = _pmat(spec["W_head"])
    d = len(W[0])
    L = int(spec["num_visits"])
    y_gold = int(spec["y_gold"])
    eps0 = _pfrac(spec["eps0"])
    is_bb = bool(spec.get("black_box_scalar_only") is True)

    if is_bb:
        traj = [_pvec(x) for x in spec["reference_trajectory"]]
        x_L = traj[L]
        if method != "scalar_gronwall":
            return {"claimed_xL": vec_str(x_L), "status": "BLACK_BOX_UNSUPPORTED"}
        E = eps0
        E_seq = [E]
        L_seq = []
        for vr in spec["visits"]:
            Lk = _pfrac(vr["scalar_L_bound"])
            L_seq.append(Lk)
            E = Lk * E + _pfrac(vr["eta"])
            E_seq.append(E)
        reqs = {}
        for j in range(len(W)):
            if j == y_gold:
                continue
            dw = [W[y_gold][i] - W[j][i] for i in range(d)]
            reqs[str(j)] = fstr(_csqrt(_n2sq(dw), scale_den) * E)
        return {
            "claimed_xL": vec_str(x_L),
            "L_seq": vec_str(L_seq),
            "E_seq": vec_str(E_seq),
            "pairwise_margin_bounds": reqs,
        }

    # Parse operators and roll reference trajectory
    x0 = _pvec(spec["x0"])
    traj = [x0]
    visits = []
    for vr in spec["visits"]:
        A = _pmat(vr["A"])
        b = _pvec(vr["b"])
        act = str(vr.get("act", "none"))
        U = _pmat(vr["U"]) if act != "none" else None
        c = _pvec(vr["c"]) if act != "none" else None
        V = _pmat(vr["V"]) if act != "none" else None
        eta = _pfrac(vr["eta"])
        Lsc = _pfrac(vr["scalar_L_bound"]) if vr.get("scalar_L_bound") is not None else None
        xc = traj[-1]
        lin = [p + q for p, q in zip(_mv(A, xc), b)]
        if act != "none" and U is not None and c is not None and V is not None:
            pre = [p + q for p, q in zip(_mv(U, xc), c)]
            xn = [p + q for p, q in zip(lin, _mv(V, _act(pre, act)))]
        else:
            xn = lin
        traj.append(xn)
        visits.append({"A": A, "b": b, "act": act, "U": U, "c": c, "V": V, "eta": eta, "Lsc": Lsc})

    x_L = traj[L]
    if method == "scalar_gronwall":
        E = eps0
        E_seq = [E]
        L_seq = []
        for v in visits:
            Lk = v["Lsc"] if v["Lsc"] is not None else (
                _spec_up(v["A"], scale_den)
                + (_spec_up(v["V"], scale_den) * _spec_up(v["U"], scale_den) if v["act"] != "none" else Fraction(0, 1))
            )
            L_seq.append(Lk)
            E = Lk * E + v["eta"]
            E_seq.append(E)
        reqs = {}
        for j in range(len(W)):
            if j == y_gold:
                continue
            dw = [W[y_gold][i] - W[j][i] for i in range(d)]
            reqs[str(j)] = fstr(_csqrt(_n2sq(dw), scale_den) * E)
        return {
            "claimed_xL": vec_str(x_L),
            "L_seq": vec_str(L_seq),
            "E_seq": vec_str(E_seq),
            "pairwise_margin_bounds": reqs,
        }

    if method == "interval_box":
        h = [eps0] * d
        h_seq = [list(h)]
        for v in visits:
            if v["act"] == "none":
                M_k, R_k = v["A"], [[Fraction(0, 1)] * d for _ in range(d)]
            else:
                mh = len(v["U"])
                M_k, R_k, _ = _jac_enc(v["A"], v["V"], v["U"], [Fraction(0, 1)] * mh, [Fraction(1, 1)] * mh)
            h = [sum(((abs(M_k[i][j]) + R_k[i][j]) * h[j] for j in range(d)), Fraction(0, 1)) + v["eta"] for i in range(d)]
            h_seq.append(list(h))
        reqs = {}
        for j in range(len(W)):
            if j == y_gold:
                continue
            dw = [W[y_gold][i] - W[j][i] for i in range(d)]
            reqs[str(j)] = fstr(sum((abs(dw[i]) * h[i] for i in range(d)), Fraction(0, 1)))
        return {
            "claimed_xL": vec_str(x_L),
            "h_seq": mat_str(h_seq),
            "pairwise_margin_bounds": reqs,
        }

    # M2 (compositional_directional) & M3 (local_jacobian_compositional)
    beta_list: list[Fraction] = []
    Phi_cur: list[list[list[Fraction]]] = [_eye(d)]
    h_cur: list[Fraction] = [eps0] * d
    h_seq = [list(h_cur)]
    slopes_ser: list[list[list[str]]] = []

    for k, v in enumerate(visits):
        if v["act"] == "none":
            M_k = v["A"]
            beta_k = v["eta"]
            slopes_ser.append([])
        else:
            U, c, V = v["U"], v["c"], v["V"]
            mh = len(U)
            rads: list[Fraction] = []
            if method == "compositional_directional":
                slo = [Fraction(0, 1)] * mh
                shi = [Fraction(1, 1)] * mh
                for r in range(mh):
                    rads.append(sum((abs(U[r][j]) * h_cur[j] for j in range(d)), Fraction(0, 1)))
            else:
                slo, shi = [], []
                for r in range(mh):
                    cen = _dot(U[r], traj[k]) + c[r]
                    rb = sum((abs(U[r][j]) * h_cur[j] for j in range(d)), Fraction(0, 1))
                    rd = _csqrt(_n2sq(_mtv(Phi_cur[0], U[r])), scale_den) * eps0
                    for t in range(k):
                        if beta_list[t] != 0:
                            rd += _csqrt(_n2sq(_mtv(Phi_cur[t + 1], U[r])), scale_den) * beta_list[t]
                    rr = rd if rd <= rb else rb
                    rads.append(rr)
                    lo_r, hi_r = _slope_iv(cen - rr, cen + rr, v["act"])
                    slo.append(lo_r)
                    shi.append(hi_r)
            slopes_ser.append([[fstr(slo[r]), fstr(shi[r])] for r in range(mh)])
            M_k, R_k, srad = _jac_enc(v["A"], V, U, slo, shi)
            dmax = []
            for i in range(d):
                db = _dot(R_k[i], h_cur)
                dd = sum((abs(V[i][r]) * srad[r] * rads[r] for r in range(mh)), Fraction(0, 1))
                dmax.append(dd if dd <= db else db)
            beta_k = _csqrt(_n2sq(dmax), scale_den) + v["eta"]

        beta_list.append(beta_k)
        Phi_nxt = [_mm(M_k, P) for P in Phi_cur] + [_eye(d)]
        h_nxt = []
        for i in range(d):
            bi = _csqrt(_n2sq(Phi_nxt[0][i]), scale_den) * eps0
            for t in range(k + 1):
                if beta_list[t] != 0:
                    bi += _csqrt(_n2sq(Phi_nxt[t + 1][i]), scale_den) * beta_list[t]
            h_nxt.append(bi)
        Phi_cur = Phi_nxt
        h_cur = h_nxt
        h_seq.append(list(h_cur))

    pullbacks: dict[str, list[list[str]]] = {}
    reqs = {}
    for j in range(len(W)):
        if j == y_gold:
            continue
        dw = [W[y_gold][i] - W[j][i] for i in range(d)]
        v0 = _mtv(Phi_cur[0], dw)
        pb_j = [vec_str(v0)]
        req = _csqrt(_n2sq(v0), scale_den) * eps0
        for t in range(L):
            vt = _mtv(Phi_cur[t + 1], dw)
            pb_j.append(vec_str(vt))
            if beta_list[t] != 0:
                req += _csqrt(_n2sq(vt), scale_den) * beta_list[t]
        pullbacks[str(j)] = pb_j
        reqs[str(j)] = fstr(req)

    proof_out: dict[str, Any] = {
        "claimed_xL": vec_str(x_L),
        "beta_seq": vec_str(beta_list),
        "h_L": vec_str(h_cur),
        "directional_pullbacks": pullbacks,
        "pairwise_margin_bounds": reqs,
    }
    if method == "local_jacobian_compositional":
        proof_out["h_seq"] = mat_str(h_seq)
        proof_out["local_slope_intervals"] = slopes_ser
    return proof_out


def build_certificate_payload(
    circuit_spec: Mapping[str, Any],
    method: str,
    *,
    witness_perturbed_xL: Sequence[str] | None = None,
    witness_perturbed_trajectory: Sequence[Sequence[str]] | None = None,
    witness_is_actual_execution: bool = False,
    scale_den: int = SQRT_SCALE_DEN,
) -> tuple[dict[str, Any], float, int, int]:
    """Generate a self-contained rational certificate payload.

    Returns:
      (payload, gen_ms, total_bytes, proof_only_bytes)
    """
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    t0 = time.perf_counter()
    proof = _generate_proof_object(circuit_spec, method, scale_den=scale_den)
    payload: dict[str, Any] = {
        "schema": "BPD-TGR-03/certificate/v1",
        "method": method,
        "circuit_spec": dict(circuit_spec),
        "certificate_proof": proof,
    }
    if witness_perturbed_xL is not None:
        payload["witness_perturbed_xL"] = list(witness_perturbed_xL)
        payload["witness_is_actual_execution"] = bool(witness_is_actual_execution)
    if witness_perturbed_trajectory is not None:
        payload["witness_perturbed_trajectory"] = [list(r) for r in witness_perturbed_trajectory]
        payload["witness_is_actual_execution"] = bool(witness_is_actual_execution)
    raw_total = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    raw_proof = json.dumps(proof, separators=(",", ":"), sort_keys=True).encode("utf-8")
    gen_ms = (time.perf_counter() - t0) * 1e3
    return payload, gen_ms, len(raw_total), len(raw_proof)
