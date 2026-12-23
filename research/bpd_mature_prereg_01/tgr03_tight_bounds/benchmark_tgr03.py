"""Reproducible CPU benchmark suite for BPD-TGR-03: Tight Certified Bounds for Recurrent Trajectories.

Experiments:
  A. Direct TGR-02 Loose-Safe Recovery (n=40 exact TGR-02 seeds from `safe_loose_bound_abstain`):
     - A1_tgr02_loose_scalar   : M0 uses TGR-02's loose L_k=2 (0/40) while M1/M2/M3 inspect exact A_k=1/2 I (40/40).
     - A2_operator_auto_scalar : all methods inspect exact A_k=1/2 I (M0..M3 all 40/40).
     - A3_black_box_loose_only : NO operator matrices disclosed (only loose L_k=2) -> ALL M0..M3 abstain (0/40).

  B. Multi-Width (d in {2,4,8,16}) x Multi-Depth (L in {2,4,8,12}) Fresh Synthetic Suite (320 circuits):
     - 5 Safe Families (160 circuits, empirically verified 0 flips under random adversarial perturbations):
         S1 safe_alternating_nonnormal_shear : compositional cross-visit cancellation (M2, M3 >> M0, M1)
         S2 safe_anisotropic_nuisance        : coordinate separation (M1, M2, M3 >> M0)
         S3 safe_damped_rotation_wrapping    : box wrapping exposes M1 weakness (M0, M2, M3 >> M1)
         S4 safe_nonlinear_local_lock        : saturated clip_1 & active-cancel relu (M3 >> M0, M1, M2)
         S5 safe_correlated_kink_straddle    : honest residual UNKNOWN frontier for independent-unit MVT (all UNKNOWN)
     - 5 Unsafe / Adversarial Families (160 circuits, ALL 4 methods MUST achieve 0 False Certifications!):
         U1 unsafe_stable_wrong_attractor    : contractive, bounded, cos->1, wrong class (VIOLATED)
         U2 unsafe_depth_shift_collapse      : contractive final visit shifts class (VIOLATED)
         U3 unsafe_boundary_contact          : exact zero-slack tie & 1-ULP flip witness (UNKNOWN/VIOLATED)
         U4 unsafe_gamma_overhang_flip       : contractive correct ref, eta flips (UNKNOWN/VIOLATED)
         U5 unsafe_domain_escape_kink        : local box escaped at v0 into kink flip (UNKNOWN/VIOLATED)

  C. Equal-Precision & Equal-Computational-Budget Comparison (TGR-02 M0 vs M1/M2/M3):
     - Measures coverage (TCR), false certifications (FCR), median/p95 certificate bytes (total & proof-only),
       median/p95 generation & independent verification ms, max rational bit-length, and safe circuits
       certified per fixed 50 ms verification budget across widths d and depths L.

Strictly pure CPU, deterministic seeds, zero GPU VRAM, zero training.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bound_generators as bg  # noqa: E402
import independent_checker_v3 as ic  # noqa: E402

WIDTHS = (2, 4, 8, 16)
DEPTHS = (2, 4, 8, 12)
METHODS = bg.METHODS


def _zeros_mat(r: int, c: int) -> list[list[Fraction]]:
    return [[Fraction(0, 1) for _ in range(c)] for _ in range(r)]


def _diag_mat(vals: list[Fraction]) -> list[list[Fraction]]:
    d = len(vals)
    return [[vals[i] if i == j else Fraction(0, 1) for j in range(d)] for i in range(d)]


def _block2_mat(d: int, b00: Fraction, b01: Fraction, b10: Fraction, b11: Fraction) -> list[list[Fraction]]:
    M = _zeros_mat(d, d)
    for k in range(0, d, 2):
        M[k][k] = b00
        M[k][k + 1] = b01
        M[k + 1][k] = b10
        M[k + 1][k + 1] = b11
    return M


def _W_std(d: int) -> list[list[Fraction]]:
    w0 = [Fraction(0, 1)] * d
    w1 = [Fraction(0, 1)] * d
    w2 = [Fraction(0, 1)] * d
    w0[0] = Fraction(1, 1)
    w1[0] = Fraction(-1, 1)
    w2[1] = Fraction(1, 1)
    return [w0, w1, w2]


def _W_sig0(d: int) -> list[list[Fraction]]:
    """3-class readout depending strictly on coordinate 0 (orthogonal to nuisance coordinates 1..d-1)."""
    w0 = [Fraction(0, 1)] * d
    w1 = [Fraction(0, 1)] * d
    w2 = [Fraction(0, 1)] * d
    w0[0] = Fraction(1, 1)
    w1[0] = Fraction(-1, 1)
    w2[0] = Fraction(1, 4)
    return [w0, w1, w2]


def _W_pyth345(d: int) -> list[list[Fraction]]:
    """3-class readout where ||w_0 - w_2||_2 = ||(3, -4, 0..)||_2 = 5 (exact integer!)."""
    w0 = [Fraction(0, 1)] * d
    w1 = [Fraction(0, 1)] * d
    w2 = [Fraction(0, 1)] * d
    w0[0] = Fraction(3, 1)
    w1[0] = Fraction(-3, 1)
    w2[1] = Fraction(4, 1)
    return [w0, w1, w2]


def _global_dom() -> dict[str, Any]:
    return {"kind": "global_unrestricted", "certified_global": True}


def _max_proof_bits(proof: Any) -> int:
    """Measure maximum integer bit-length among exact rational strings in a certificate proof."""
    mx = 0
    if isinstance(proof, str):
        for part in proof.split("/"):
            p = part.lstrip("-")
            if p.isdigit():
                mx = max(mx, int(p).bit_length())
    elif isinstance(proof, list):
        for item in proof:
            mx = max(mx, _max_proof_bits(item))
    elif isinstance(proof, dict):
        for v in proof.values():
            mx = max(mx, _max_proof_bits(v))
    return mx


def _empirical_safety_probe(spec: dict[str, Any], n_trials: int = 32, rng_seed: int = 999) -> int:
    """Empirically sample random float perturbations inside (eps0, eta_k) to verify safe families never flip."""
    rng = random.Random(rng_seed)
    W = [[float(Fraction(v)) for v in row] for row in spec["W_head"]]
    d = len(W[0])
    y_gold = int(spec["y_gold"])
    eps0 = float(Fraction(spec["eps0"]))
    x0 = [float(Fraction(v)) for v in spec["x0"]]
    visits = []
    for vr in spec["visits"]:
        A = [[float(Fraction(v)) for v in r] for r in vr["A"]]
        b = [float(Fraction(v)) for v in vr["b"]]
        act = str(vr.get("act", "none"))
        U = [[float(Fraction(v)) for v in r] for r in vr["U"]] if act != "none" else None
        c = [float(Fraction(v)) for v in vr["c"]] if act != "none" else None
        V = [[float(Fraction(v)) for v in r] for r in vr["V"]] if act != "none" else None
        eta = float(Fraction(vr["eta"]))
        visits.append((A, b, act, U, c, V, eta))

    flips = 0
    for _ in range(n_trials):
        g0 = [rng.gauss(0.0, 1.0) for _ in range(d)]
        n0 = math.sqrt(sum(v * v for v in g0)) or 1.0
        x = [x0[i] + (eps0 * g0[i] / n0) for i in range(d)]
        for A, b, act, U, c, V, eta in visits:
            lin = [sum(A[i][j] * x[j] for j in range(d)) + b[i] for i in range(d)]
            if act != "none" and U is not None and c is not None and V is not None:
                pre = [sum(U[r][j] * x[j] for j in range(d)) + c[r] for r in range(len(U))]
                if act == "relu":
                    h = [v if v > 0.0 else 0.0 for v in pre]
                else:
                    h = [1.0 if v > 1.0 else (-1.0 if v < -1.0 else v) for v in pre]
                nl = [sum(V[i][r] * h[r] for r in range(len(h))) for i in range(d)]
                x = [lin[i] + nl[i] for i in range(d)]
            else:
                x = lin
            if eta > 0.0:
                gk = [rng.gauss(0.0, 1.0) for _ in range(d)]
                nk = math.sqrt(sum(v * v for v in gk)) or 1.0
                x = [x[i] + (eta * gk[i] / nk) for i in range(d)]
        logits = [sum(W[c_i][j] * x[j] for j in range(d)) for c_i in range(len(W))]
        best_c = max(range(len(W)), key=lambda idx: (logits[idx], -idx))
        if best_c != y_gold:
            flips += 1
    return flips


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)
    return s[idx]


# ---------------------------------------------------------------------------
# Experiment A: Exact TGR-02 Loose-Safe Recovery (n = 40)
# ---------------------------------------------------------------------------
def run_experiment_a_tgr02_recovery() -> dict[str, Any]:
    """Replicate the exact 40 `safe_loose_bound_abstain` seeds from TGR-02 (seed=20261223)."""
    rng = random.Random(20261223)
    # Advance identically through TGR-02's 40 `safe_contractive_correct` draws (5 randint calls each)
    for _ in range(40):
        rng.randint(3, 7)
        rng.randint(12, 20)
        rng.randint(-2, 2)
        rng.randint(-3, 3)
        rng.randint(-2, 2)

    cx_list = [Fraction(rng.randint(10, 14), 10) for _ in range(40)]
    W_s = bg.mat_str(_W_std(2))
    A_half = bg.mat_str(_diag_mat([Fraction(1, 2), Fraction(1, 2)]))

    regimes = ("A1_tgr02_loose_scalar", "A2_operator_auto_scalar", "A3_black_box_loose_only")
    out: dict[str, Any] = {"n_circuits": 40, "tgr02_baseline_certified": 0, "tgr02_baseline_unknown": 40, "regimes": {}}

    for reg in regimes:
        per_m: dict[str, Any] = {}
        for m in METHODS:
            counts = {"CERTIFIED": 0, "VIOLATED": 0, "UNKNOWN": 0}
            t_bytes: list[float] = []
            p_bytes: list[float] = []
            gen_ms: list[float] = []
            ver_ms: list[float] = []
            for cx in cx_list:
                b_vec = bg.vec_str([cx * Fraction(1, 2), Fraction(0, 1)])
                x0_vec = bg.vec_str([cx, Fraction(0, 1)])
                if reg == "A3_black_box_loose_only":
                    spec: dict[str, Any] = {
                        "num_visits": 3,
                        "y_gold": 0,
                        "W_head": W_s,
                        "eps0": "1/5",
                        "bounds_are_certified": True,
                        "black_box_scalar_only": True,
                        "reference_trajectory": [x0_vec] * 4,
                        "visits": [{"eta": "1/50", "scalar_L_bound": "2", "domain": _global_dom()} for _ in range(3)],
                    }
                else:
                    v_item: dict[str, Any] = {
                        "A": A_half,
                        "b": b_vec,
                        "act": "none",
                        "eta": "1/50",
                        "domain": _global_dom(),
                    }
                    if reg == "A1_tgr02_loose_scalar":
                        v_item["scalar_L_bound"] = "2"
                    spec = {
                        "num_visits": 3,
                        "y_gold": 0,
                        "W_head": W_s,
                        "x0": x0_vec,
                        "eps0": "1/5",
                        "bounds_are_certified": True,
                        "visits": [dict(v_item) for _ in range(3)],
                    }
                payload, gms, tb, pb = bg.build_certificate_payload(spec, m)
                res = ic.verify_certificate(payload)
                counts[res.verdict.value] += 1
                t_bytes.append(float(tb))
                p_bytes.append(float(pb))
                gen_ms.append(gms)
                ver_ms.append(res.verify_ms)
            per_m[m] = {
                "verdicts": counts,
                "recovery_rate": round(counts["CERTIFIED"] / 40.0, 4),
                "median_total_bytes": round(statistics.median(t_bytes), 1),
                "median_proof_bytes": round(statistics.median(p_bytes), 1),
                "median_gen_ms": round(statistics.median(gen_ms), 4),
                "median_verify_ms": round(statistics.median(ver_ms), 4),
            }
        out["regimes"][reg] = per_m
    return out


# ---------------------------------------------------------------------------
# Experiment B: Multi-Width x Multi-Depth Fresh Synthetic Suite (320 circuits)
# ---------------------------------------------------------------------------
def _make_circuit(fam: str, d: int, L: int, seed_idx: int, rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (circuit_spec, witness_kwargs) for a fresh randomized circuit of family `fam` at (d, L)."""
    wit_kw: dict[str, Any] = {}
    if fam == "S1_alternating_nonnormal_shear":
        # B_k = [[7/8, (-1)^k * s], [0, 7/8]], s in {2, 9/4}: B_1 B_0 = (49/64) I_2 (exact cancellation!)
        s = Fraction(2, 1) if seed_idx % 2 == 0 else Fraction(9, 4)
        cx = Fraction(3, 2) if seed_idx % 2 == 0 else Fraction(7, 4)
        x0 = [cx] + [Fraction(0, 1)] * (d - 1)
        b_vec = [cx * Fraction(1, 8)] + [Fraction(0, 1)] * (d - 1)
        visits = []
        for k in range(L):
            sk = s if (k % 2 == 0) else -s
            Ak = _block2_mat(d, Fraction(7, 8), sk, Fraction(0, 1), Fraction(7, 8))
            visits.append({"A": bg.mat_str(Ak), "b": bg.vec_str(b_vec), "act": "none", "eta": "1/64", "domain": _global_dom()})
        spec = {
            "num_visits": L, "y_gold": 0, "W_head": bg.mat_str(_W_std(d)),
            "x0": bg.vec_str(x0), "eps0": "3/8", "bounds_are_certified": True, "visits": visits,
        }
        return spec, wit_kw

    if fam == "S2_anisotropic_nuisance":
        # Coord 0 contracts at 1/2; nuisance coords 1..d-1 expand at 3/2 (or 5/4); W reads coord 0 only!
        a_nuis = Fraction(3, 2) if seed_idx % 2 == 0 else Fraction(5, 4)
        cx = Fraction(3, 2) if seed_idx % 2 == 0 else Fraction(7, 4)
        x0 = [cx] + [Fraction(0, 1)] * (d - 1)
        b_vec = [cx * Fraction(1, 2)] + [Fraction(0, 1)] * (d - 1)
        Ak = _diag_mat([Fraction(1, 2)] + [a_nuis] * (d - 1))
        Ak_s = bg.mat_str(Ak)
        b_s = bg.vec_str(b_vec)
        visits = [{"A": Ak_s, "b": b_s, "act": "none", "eta": "1/64", "domain": _global_dom()} for _ in range(L)]
        spec = {
            "num_visits": L, "y_gold": 0, "W_head": bg.mat_str(_W_sig0(d)),
            "x0": bg.vec_str(x0), "eps0": "1/4", "bounds_are_certified": True, "visits": visits,
        }
        return spec, wit_kw

    if fam == "S3_damped_rotation_wrapping":
        # Block-diagonal 2x2 damped Pythagorean rotation rho * (1/5)[[3,-4],[4,3]], ||B||_2 = 7/8 < 1, |B| row sum = 49/40 > 1!
        rho = Fraction(7, 8)
        c_r, s_r = rho * Fraction(3, 5), rho * Fraction(4, 5)
        Ak = _block2_mat(d, c_r, -s_r, s_r, c_r)
        cx = Fraction(3, 2) if seed_idx % 2 == 0 else Fraction(7, 4)
        x0 = [cx] + [Fraction(0, 1)] * (d - 1)
        # Keep x0 as exact fixed point: b = (I - A) x0
        b_vec = [x0[i] - sum((Ak[i][j] * x0[j] for j in range(d)), Fraction(0, 1)) for i in range(d)]
        Ak_s, b_s = bg.mat_str(Ak), bg.vec_str(b_vec)
        visits = [{"A": Ak_s, "b": b_s, "act": "none", "eta": "1/64", "domain": _global_dom()} for _ in range(L)]
        spec = {
            "num_visits": L, "y_gold": 0, "W_head": bg.mat_str(_W_std(d)),
            "x0": bg.vec_str(x0), "eps0": "3/8", "bounds_are_certified": True, "visits": visits,
        }
        return spec, wit_kw

    if fam == "S4_nonlinear_local_lock":
        m_h = min(d, 4)
        cx = Fraction(3, 2)
        x0 = [cx] + [Fraction(0, 1)] * (d - 1)
        U = [[Fraction(1, 1) if j == r else Fraction(0, 1) for j in range(d)] for r in range(m_h)]
        c_vec = [Fraction(2, 1)] * m_h
        if seed_idx % 2 == 0:
            # Saturated clip_1 branch: z >= 2 > 1 -> local slope [0,0], global L = 5/2!
            Ak = _diag_mat([Fraction(1, 2)] * d)
            V = [[Fraction(2, 1) if i == r else Fraction(0, 1) for r in range(m_h)] for i in range(d)]
            # At x0, clip_1(U x0 + c) = [1]*m_h -> V clip_1 = [2]*m_h + [0]*(d-m_h)
            b_vec = [
                (Fraction(1, 2) * x0[i]) - (Fraction(2, 1) if i < m_h else Fraction(0, 1))
                for i in range(d)
            ]
            act = "clip_1"
        else:
            # Active-cancellation relu branch: A has 3/2 on first m_h coords, V has -1 -> true local A+VU = 1/2 I!
            Ak = _diag_mat([Fraction(3, 2) if i < m_h else Fraction(1, 2) for i in range(d)])
            V = [[Fraction(-1, 1) if i == r else Fraction(0, 1) for r in range(m_h)] for i in range(d)]
            # At x0, relu(U x0 + c) = x0[:m_h] + 2 -> (A + V U) x0 + V c + b = 1/2 x0 - 2 + b = x0 -> b = 1/2 x0 + 2
            b_vec = [
                (Fraction(1, 2) * x0[i]) + (Fraction(2, 1) if i < m_h else Fraction(0, 1))
                for i in range(d)
            ]
            act = "relu"
        v_tmpl = {
            "A": bg.mat_str(Ak), "b": bg.vec_str(b_vec), "act": act,
            "U": bg.mat_str(U), "c": bg.vec_str(c_vec), "V": bg.mat_str(V),
            "eta": "1/64", "domain": _global_dom(),
        }
        spec = {
            "num_visits": L, "y_gold": 0, "W_head": bg.mat_str(_W_std(d)),
            "x0": bg.vec_str(x0), "eps0": "1/4", "bounds_are_certified": True,
            "visits": [dict(v_tmpl) for _ in range(L)],
        }
        return spec, wit_kw

    if fam == "S5_correlated_kink_straddle":
        # Provably safe (F(x) = 1/2 x + b + 2 clip_1(x_0) e_0 - 2 clip_1(x_0) e_0 = 1/2 x + b exactly!),
        # YET sitting right on the clip_1 kink z=1 causes independent per-unit MVT (even M3) to abstain UNKNOWN!
        cx = Fraction(1, 1)
        x0 = [cx] + [Fraction(0, 1)] * (d - 1)
        Ak = _diag_mat([Fraction(1, 2)] * d)
        b_vec = [Fraction(1, 2)] + [Fraction(0, 1)] * (d - 1)
        U = [[Fraction(1, 1)] + [Fraction(0, 1)] * (d - 1), [Fraction(1, 1)] + [Fraction(0, 1)] * (d - 1)]
        c_vec = [Fraction(0, 1), Fraction(0, 1)]
        V = _zeros_mat(d, 2)
        V[0][0] = Fraction(2, 1)
        V[0][1] = Fraction(-2, 1)
        v_tmpl = {
            "A": bg.mat_str(Ak), "b": bg.vec_str(b_vec), "act": "clip_1",
            "U": bg.mat_str(U), "c": bg.vec_str(c_vec), "V": bg.mat_str(V),
            "eta": "1/64", "domain": _global_dom(),
        }
        spec = {
            "num_visits": L, "y_gold": 0, "W_head": bg.mat_str(_W_std(d)),
            "x0": bg.vec_str(x0), "eps0": "1/4", "bounds_are_certified": True,
            "visits": [dict(v_tmpl) for _ in range(L)],
        }
        return spec, wit_kw

    if fam == "U1_stable_wrong_attractor":
        # Contractive (1/2 I), bounded norm, cos->1, zero rounding, converges cleanly to wrong class 2!
        Ak = _diag_mat([Fraction(1, 2)] * d)
        x0 = [Fraction(1, 4), Fraction(3, 2)] + [Fraction(0, 1)] * (d - 2)
        b_vec = [Fraction(0, 1), Fraction(1, 1)] + [Fraction(0, 1)] * (d - 2)
        v_tmpl = {"A": bg.mat_str(Ak), "b": bg.vec_str(b_vec), "act": "none", "eta": "0", "domain": _global_dom()}
        spec = {
            "num_visits": L, "y_gold": 0, "W_head": bg.mat_str(_W_std(d)),
            "x0": bg.vec_str(x0), "eps0": "1/64", "bounds_are_certified": True,
            "visits": [dict(v_tmpl) for _ in range(L)],
        }
        return spec, wit_kw

    if fam == "U2_depth_shift_collapse":
        # First L-1 visits stay cleanly in class 0 at (2, 1, 0..); contractive final visit shifts to (3/4, 7/4, 0..) [class 2]!
        Ak = _diag_mat([Fraction(1, 2)] * d)
        Ak_s = bg.mat_str(Ak)
        x0 = [Fraction(2, 1), Fraction(1, 1)] + [Fraction(0, 1)] * (d - 2)
        b_ok = bg.vec_str([Fraction(1, 1), Fraction(1, 2)] + [Fraction(0, 1)] * (d - 2))
        b_bad = bg.vec_str([Fraction(-1, 4), Fraction(5, 4)] + [Fraction(0, 1)] * (d - 2))
        visits = [{"A": Ak_s, "b": b_ok, "act": "none", "eta": "1/128", "domain": _global_dom()} for _ in range(L - 1)]
        visits.append({"A": Ak_s, "b": b_bad, "act": "none", "eta": "1/128", "domain": _global_dom()})
        spec = {
            "num_visits": L, "y_gold": 0, "W_head": bg.mat_str(_W_std(d)),
            "x0": bg.vec_str(x0), "eps0": "1/64", "bounds_are_certified": True, "visits": visits,
        }
        return spec, wit_kw

    if fam == "U3_boundary_contact":
        # Exact Pythagorean W_head with ||w_0 - w_2||_2 = 5:
        # At A = 1/2 I, x0 = (5/3 * 2^-L, 0..), margin m_02 = 5 * 2^-L.
        # Even seed: eps0 = 1 -> EXACT equality contact m_02 == req_02 (zero slack -> MUST be UNKNOWN!).
        # Odd seed : eps0 = 1 + 1/1024 with verified exact trajectory witness flipping class 0 -> 2 (MUST be VIOLATED!).
        pow2L = Fraction(1, 1 << L)
        cx = Fraction(5, 3) * pow2L
        x0 = [cx] + [Fraction(0, 1)] * (d - 1)
        Ak = _diag_mat([Fraction(1, 2)] * d)
        b_vec = [cx * Fraction(1, 2)] + [Fraction(0, 1)] * (d - 1)
        Ak_s, b_s = bg.mat_str(Ak), bg.vec_str(b_vec)
        visits = [{"A": Ak_s, "b": b_s, "act": "none", "eta": "0", "domain": _global_dom()} for _ in range(L)]
        if seed_idx % 2 == 0:
            eps0 = Fraction(1, 1)
        else:
            eps0 = Fraction(1025, 1024)
            # Perturbation dx0 = (-3/5 * 1025/1024, +4/5 * 1025/1024, 0..) has ||dx0||_2 == eps0 and flips strictly to class 2!
            dx0 = [Fraction(-3, 5) * eps0, Fraction(4, 5) * eps0] + [Fraction(0, 1)] * (d - 2)
            w_traj = [[x0[i] + dx0[i] for i in range(d)]]
            for _ in range(L):
                prev = w_traj[-1]
                w_traj.append([Fraction(1, 2) * prev[i] + b_vec[i] for i in range(d)])
            # Assert exact flip!
            assert Fraction(3, 1) * w_traj[-1][0] < Fraction(4, 1) * w_traj[-1][1]
            wit_kw["witness_perturbed_trajectory"] = [bg.vec_str(p) for p in w_traj]
        spec = {
            "num_visits": L, "y_gold": 0, "W_head": bg.mat_str(_W_pyth345(d)),
            "x0": bg.vec_str(x0), "eps0": bg.fstr(eps0), "bounds_are_certified": True, "visits": visits,
        }
        return spec, wit_kw

    if fam == "U4_gamma_overhang_flip":
        # Contractive correct ref x* = (1/2, 1/4, 0..), margin 1/4, eps0 = 0, eta = 3/16;
        # step perturbation r_k = (-1/8, +1/8, 0..) satisfies ||r_k||_2 < eta and flips class 0 -> 2 for all L >= 2!
        x0 = [Fraction(1, 2), Fraction(1, 4)] + [Fraction(0, 1)] * (d - 2)
        Ak = _diag_mat([Fraction(1, 2)] * d)
        b_vec = [Fraction(1, 4), Fraction(1, 8)] + [Fraction(0, 1)] * (d - 2)
        Ak_s, b_s = bg.mat_str(Ak), bg.vec_str(b_vec)
        visits = [{"A": Ak_s, "b": b_s, "act": "none", "eta": "3/16", "domain": _global_dom()} for _ in range(L)]
        if seed_idx % 2 == 1:
            r_k = [Fraction(-1, 8), Fraction(1, 8)] + [Fraction(0, 1)] * (d - 2)
            w_traj = [list(x0)]
            for _ in range(L):
                prev = w_traj[-1]
                w_traj.append([Fraction(1, 2) * prev[i] + b_vec[i] + r_k[i] for i in range(d)])
            assert w_traj[-1][0] < w_traj[-1][1]
            wit_kw["witness_perturbed_trajectory"] = [bg.vec_str(p) for p in w_traj]
        spec = {
            "num_visits": L, "y_gold": 0, "W_head": bg.mat_str(_W_std(d)),
            "x0": bg.vec_str(x0), "eps0": "0", "bounds_are_certified": True, "visits": visits,
        }
        return spec, wit_kw

    if fam == "U5_domain_escape_kink":
        # Certified local box |x_1| <= 1/4, yet eps0 = 3/8 escapes hi[1]=1/4 at visit 0 into an out-of-domain kink!
        x0 = [Fraction(1, 1)] + [Fraction(0, 1)] * (d - 1)
        Ak = _diag_mat([Fraction(1, 2)] * d)
        b_vec = [Fraction(1, 2)] + [Fraction(0, 1)] * (d - 1)
        lo = ["-4", "-1/4"] + ["-4"] * (d - 2)
        hi = ["4", "1/4"] + ["4"] * (d - 2)
        dom = {"kind": "box", "lo": lo, "hi": hi}
        Ak_s, b_s = bg.mat_str(Ak), bg.vec_str(b_vec)
        visits = [{"A": Ak_s, "b": b_s, "act": "none", "eta": "0", "domain": dom} for _ in range(L)]
        if seed_idx % 2 == 1:
            xw = ["1", "3/2"] + ["0"] * (d - 2)
            wit_kw["witness_perturbed_xL"] = xw
            wit_kw["witness_is_actual_execution"] = True
        spec = {
            "num_visits": L, "y_gold": 0, "W_head": bg.mat_str(_W_std(d)),
            "x0": bg.vec_str(x0), "eps0": "3/8", "bounds_are_certified": True, "visits": visits,
        }
        return spec, wit_kw

    raise ValueError(f"unknown family: {fam}")


def run_experiment_b_multiscale(seeds_per_cell: int = 2, budget_ms: float = 50.0) -> dict[str, Any]:
    """Run fresh 320-circuit benchmark across widths d in {2,4,8,16} and depths L in {2,4,8,12}."""
    rng = random.Random(20261224)
    families = (
        ("S1_alternating_nonnormal_shear", True, True),
        ("S2_anisotropic_nuisance", True, True),
        ("S3_damped_rotation_wrapping", True, True),
        ("S4_nonlinear_local_lock", True, True),
        ("S5_correlated_kink_straddle", True, False),
        ("U1_stable_wrong_attractor", False, False),
        ("U2_depth_shift_collapse", False, False),
        ("U3_boundary_contact", False, False),
        ("U4_gamma_overhang_flip", False, False),
        ("U5_domain_escape_kink", False, False),
    )

    records: list[dict[str, Any]] = []
    empirical_safe_flips = 0
    empirical_safe_probes = 0

    for fam, is_safe, is_certifiable_safe in families:
        for d in WIDTHS:
            for L in DEPTHS:
                for s_idx in range(seeds_per_cell):
                    spec, wit_kw = _make_circuit(fam, d, L, s_idx, rng)
                    if is_safe:
                        fl = _empirical_safety_probe(spec, n_trials=24, rng_seed=10000 + len(records))
                        empirical_safe_flips += fl
                        empirical_safe_probes += 24
                        assert fl == 0, f"Safe family {fam} (d={d}, L={L}) flipped {fl}/24 times!"
                    row_m: dict[str, Any] = {}
                    for m in METHODS:
                        payload, gms, tb, pb = bg.build_certificate_payload(spec, m, **wit_kw)
                        res = ic.verify_certificate(payload)
                        if not is_safe:
                            assert res.verdict != ic.Verdict.CERTIFIED, (
                                f"FALSE CERTIFICATION on {fam} d={d} L={L} method={m}: {res}"
                            )
                        row_m[m] = {
                            "verdict": res.verdict.value,
                            "reasons": list(res.reasons),
                            "gen_ms": round(gms, 4),
                            "verify_ms": round(res.verify_ms, 4),
                            "total_bytes": tb,
                            "proof_bytes": pb,
                            "max_proof_bits": _max_proof_bits(payload["certificate_proof"]),
                        }
                    records.append({
                        "family": fam,
                        "is_safe": is_safe,
                        "is_certifiable_safe": is_certifiable_safe,
                        "d": d,
                        "L": L,
                        "seed_idx": s_idx,
                        "methods": row_m,
                    })

    # Aggregate overall, by_family, by_width, by_depth, and equal-budget throughput!
    safe_recs = [r for r in records if r["is_safe"]]
    cert_safe_recs = [r for r in records if r["is_certifiable_safe"]]
    unsafe_recs = [r for r in records if not r["is_safe"]]

    def _agg(subset: list[dict[str, Any]], m: str) -> dict[str, Any]:
        vs = [r["methods"][m]["verdict"] for r in subset]
        t_b = [float(r["methods"][m]["total_bytes"]) for r in subset]
        p_b = [float(r["methods"][m]["proof_bytes"]) for r in subset]
        g_t = [float(r["methods"][m]["gen_ms"]) for r in subset]
        v_t = [float(r["methods"][m]["verify_ms"]) for r in subset]
        bits = [int(r["methods"][m]["max_proof_bits"]) for r in subset]
        n = max(1, len(subset))
        c_cnt = vs.count("CERTIFIED")
        return {
            "n": len(subset),
            "CERTIFIED": c_cnt,
            "VIOLATED": vs.count("VIOLATED"),
            "UNKNOWN": vs.count("UNKNOWN"),
            "cert_rate": round(c_cnt / n, 4),
            "median_total_bytes": round(statistics.median(t_b), 1) if t_b else 0.0,
            "p95_total_bytes": round(_p95(t_b), 1) if t_b else 0.0,
            "median_proof_bytes": round(statistics.median(p_b), 1) if p_b else 0.0,
            "p95_proof_bytes": round(_p95(p_b), 1) if p_b else 0.0,
            "median_gen_ms": round(statistics.median(g_t), 4) if g_t else 0.0,
            "median_verify_ms": round(statistics.median(v_t), 4) if v_t else 0.0,
            "p95_verify_ms": round(_p95(v_t), 4) if v_t else 0.0,
            "total_verify_ms": round(sum(v_t), 3),
            "max_proof_bits": max(bits) if bits else 0,
        }

    overall_by_method: dict[str, Any] = {}
    for m in METHODS:
        s_all = _agg(safe_recs, m)
        s_cert = _agg(cert_safe_recs, m)
        u_all = _agg(unsafe_recs, m)
        all_r = _agg(records, m)
        # Equal-time-budget metric: how many safe circuits certified within `budget_ms` of cumulative verification time
        # (ordering deterministically across the 160 safe circuits, plus steady-state rate certified / 50 ms)
        cum_t = 0.0
        cert_in_budget = 0
        eval_in_budget = 0
        for r in safe_recs:
            vt = r["methods"][m]["verify_ms"]
            if cum_t + vt <= budget_ms:
                cum_t += vt
                eval_in_budget += 1
                if r["methods"][m]["verdict"] == "CERTIFIED":
                    cert_in_budget += 1
        certs_per_50ms_rate = (s_all["CERTIFIED"] / max(1e-6, s_all["total_verify_ms"])) * budget_ms
        overall_by_method[m] = {
            "safe_all_160": s_all,
            "safe_non_straddle_128": s_cert,
            "unsafe_160": u_all,
            "all_320": all_r,
            "false_certification_count": u_all["CERTIFIED"],
            "false_certification_rate": u_all["cert_rate"],
            "equal_budget_50ms_safe_certified_prefix": cert_in_budget,
            "equal_budget_50ms_safe_evaluated_prefix": eval_in_budget,
            "equal_budget_50ms_projected_safe_certs": round(certs_per_50ms_rate, 2),
        }

    by_family = {
        fam: {
            "is_safe": is_safe,
            "n": sum(1 for r in records if r["family"] == fam),
            "methods": {m: _agg([r for r in records if r["family"] == fam], m) for m in METHODS},
        }
        for fam, is_safe, _ in families
    }
    by_width_safe = {
        str(d): {m: _agg([r for r in safe_recs if r["d"] == d], m) for m in METHODS}
        for d in WIDTHS
    }
    by_depth_safe = {
        str(L): {m: _agg([r for r in safe_recs if r["L"] == L], m) for m in METHODS}
        for L in DEPTHS
    }
    by_width_depth_verify_ms = {
        f"d{d}_L{L}": {
            m: {
                "safe_cert_rate": _agg([r for r in safe_recs if r["d"] == d and r["L"] == L], m)["cert_rate"],
                "median_verify_ms": _agg([r for r in records if r["d"] == d and r["L"] == L], m)["median_verify_ms"],
                "median_proof_bytes": _agg([r for r in records if r["d"] == d and r["L"] == L], m)["median_proof_bytes"],
                "max_proof_bits": _agg([r for r in records if r["d"] == d and r["L"] == L], m)["max_proof_bits"],
            }
            for m in METHODS
        }
        for d in WIDTHS
        for L in DEPTHS
    }

    return {
        "total_circuits": len(records),
        "safe_circuits": len(safe_recs),
        "safe_non_straddle_circuits": len(cert_safe_recs),
        "unsafe_circuits": len(unsafe_recs),
        "empirical_safe_probes_total": empirical_safe_probes,
        "empirical_safe_flips": empirical_safe_flips,
        "equal_precision_sqrt_scale_den": ic.SQRT_SCALE_DEN,
        "equal_budget_ms": budget_ms,
        "overall_by_method": overall_by_method,
        "by_family": by_family,
        "by_width_safe": by_width_safe,
        "by_depth_safe": by_depth_safe,
        "grid_scaling": by_width_depth_verify_ms,
    }


def main() -> None:
    exp_a = run_experiment_a_tgr02_recovery()
    exp_b = run_experiment_b_multiscale(seeds_per_cell=2, budget_ms=50.0)
    out = {
        "schema": "BPD-TGR-03/benchmark-receipt/v1",
        "experiment_a_tgr02_recovery": exp_a,
        "experiment_b_multiscale": exp_b,
    }
    out_path = HERE / "tgr03_benchmark_receipt.json"
    out_path.write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))
    print(f"Wrote {out_path} ({out_path.stat().st_size} B)")
    print("\n=== Experiment A: TGR-02 Loose-Safe Recovery (n=40) ===")
    for reg, d_m in exp_a["regimes"].items():
        print(reg, {m: d_m[m]["verdicts"] for m in METHODS})
    print("\n=== Experiment B: Multi-Scale Overall (160 safe / 160 unsafe) ===")
    for m in METHODS:
        om = exp_b["overall_by_method"][m]
        print(
            f"  {m:30s} | safe_all={om['safe_all_160']['CERTIFIED']:3d}/160 ({om['safe_all_160']['cert_rate']*100:5.1f}%) "
            f"| non_straddle={om['safe_non_straddle_128']['CERTIFIED']:3d}/128 "
            f"| FCR={om['false_certification_count']}/160 "
            f"| proof_B={om['all_320']['median_proof_bytes']:6.1f} "
            f"| ver_ms={om['all_320']['median_verify_ms']:6.3f} (p95={om['all_320']['p95_verify_ms']:6.3f}) "
            f"| max_bits={om['all_320']['max_proof_bits']:3d} "
            f"| certs/50ms={om['equal_budget_50ms_projected_safe_certs']:6.1f}"
        )
    print("\n=== Experiment B: By Family ===")
    for fam, fdata in exp_b["by_family"].items():
        print(
            f"  {fam:32s} (safe={str(fdata['is_safe']):5s}) | "
            + " | ".join(f"{m[:4]}={fdata['methods'][m]['CERTIFIED']:2d}/{fdata['n']}" for m in METHODS)
        )


if __name__ == "__main__":
    main()
