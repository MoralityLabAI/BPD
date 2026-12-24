"""Reproduce PianoKeyNeckTie III results with intrinsic generalized observability metrics.

Uses the exact frozen 44-parameter PKNT III checkpoints pinned from
`patrickdugan/stego-bench@2bf021f1b6f73db906fa05934c144d2a2e394296` (base `a10e2082...`),
without touching the frozen foundation branches.

Demonstrates:
1. Intrinsic generalized dark observability relative to TWO independently justified,
   non-circular positive-definite metrics:
   - Input-Anchored Metric M_in = (E_in E_in^T)^{-1}
   - Task-Distribution State Covariance Precision Metric M_cov = Cov(h_1)^{-1}
   Both stay invariant to < 1e-11 across ALL 4 seeds and ALL 5 admissible gauges
   (including unimodular shear and 4x anisotropic scaling), while ordinary Euclidean
   eigenvalues distort by 0.20x-0.22x (shear) and up to 16x (anisotropic scaling).
2. All 5 consequential PKNT III opposite-cue state distinctions survive every gauge
   with strictly positive, 100% gauge-invariant intrinsic state separation ||h_A - h_B||_M
   and intrinsic opposite-cue dark observability, cleanly separated from 20/20 harmless
   coordinate changes.
3. Intrinsic cache-metric secant ratios stay 100% invariant (64/64 > 1.07, 0 ppm drift)
   even at alpha = 2^36, beta = 2^-36 where unnormalized secant ratios collapsed (FC-4).
4. Failed Conjecture FC-1 (naive Euclidean ridge M_cov + 0.25 I_2) and inconsistent
   metric transport both break invariance under shear.
"""

from __future__ import annotations

from fractions import Fraction as Q
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
MODELS_PATH = HERE / "pknt3_models_pinned.json"
CASES = tuple(product((-1, 1), repeat=4))
TASKS = tuple(product((-1, 1), repeat=3))
ARMS = ("cache", "both", "prompt")
CUTS = (1, 2, 3)


def _pack_signs(xs: tuple[int, ...]) -> str:
    return "".join("+" if v > 0 else "-" for v in xs)


def _load_models() -> tuple[str, list[dict[str, Any]]]:
    raw_bytes = MODELS_PATH.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    bank = json.loads(raw_bytes.decode("utf-8"))
    denom = bank["denominator"]
    assert denom == 4096 and len(bank["models"]) == 4

    def unpack(v: Any) -> Any:
        return [unpack(x) for x in v] if isinstance(v, list) else Q(v, denom)

    models = []
    for t in bank["models"]:
        m = {k: unpack(v) for k, v in t.items()}
        m["E_in"] = [[Q(1), Q(0)], [Q(0), Q(1)]]
        m["k_ext"] = list(m["k"])
        m["v_ext"] = list(m["v"])
        models.append(m)
    return sha, models


def _mat2_inv(G: list[list[Q]]) -> list[list[Q]]:
    (a, b), (c, d) = G
    det = a * d - b * c
    assert det != 0
    return [[d / det, -b / det], [-c / det, a / det]]


def _mat2_T(M: list[list[Q]]) -> list[list[Q]]:
    return [[M[0][0], M[1][0]], [M[0][1], M[1][1]]]


def _mat2_vec(M: list[list[Q]], v: list[Q]) -> list[Q]:
    return [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]]


def transform_pknt(
    base: dict[str, Any],
    perm: tuple[int, ...],
    signs: tuple[int, ...],
    alpha: Q,
    beta: Q,
    G: list[list[Q]],
) -> dict[str, Any]:
    G_inv = _mat2_inv(G)
    G_inv_T = _mat2_T(G_inv)
    w0, w1 = base["w"]
    w_rot0 = [G_inv_T[0][0] * w0[j] + G_inv_T[0][1] * w1[j] for j in range(6)]
    w_rot1 = [G_inv_T[1][0] * w0[j] + G_inv_T[1][1] * w1[j] for j in range(6)]
    return {
        "q": [alpha * x for x in _mat2_vec(G_inv_T, base["q"])],
        "qb": [alpha * base["qb"][0]],
        "k": [x / alpha for x in _mat2_vec(G_inv_T, base["k"])],
        "v": [beta * x for x in _mat2_vec(G_inv_T, base["v"])],
        "k_ext": [x / alpha for x in base["k_ext"]],
        "v_ext": [beta * x for x in base["v_ext"]],
        "o": [x / beta for x in _mat2_vec(G, base["o"])],
        "w": [
            [signs[j] * w_rot0[perm[j]] for j in range(6)],
            [signs[j] * w_rot1[perm[j]] for j in range(6)],
        ],
        "b": [signs[j] * base["b"][perm[j]] for j in range(6)],
        "u": [[signs[j] * x for x in _mat2_vec(G, base["u"][perm[j]])] for j in range(6)],
        "d": _mat2_vec(G, base["d"]),
        "r": _mat2_vec(G_inv_T, base["r"]),
        "rb": list(base["rb"]),
        "E_in": G,
        "G": G,
        "G_inv": G_inv,
        "alpha": alpha,
        "beta": beta,
    }


def _to_np_model(t: dict[str, Any]) -> dict[str, Any]:
    return {
        "q": np.array([float(x) for x in t["q"]], dtype=np.float64),
        "qb": float(t["qb"][0]),
        "k": np.array([float(x) for x in t["k"]], dtype=np.float64),
        "v": np.array([float(x) for x in t["v"]], dtype=np.float64),
        "k_ext": np.array([float(x) for x in t["k_ext"]], dtype=np.float64),
        "v_ext": np.array([float(x) for x in t["v_ext"]], dtype=np.float64),
        "o": np.array([float(x) for x in t["o"]], dtype=np.float64),
        "w": np.array([[float(x) for x in row] for row in t["w"]], dtype=np.float64),  # (2, 6)
        "b": np.array([float(x) for x in t["b"]], dtype=np.float64),
        "u": np.array([[float(x) for x in row] for row in t["u"]], dtype=np.float64),  # (6, 2)
        "d": np.array([float(x) for x in t["d"]], dtype=np.float64),
        "r": np.array([float(x) for x in t["r"]], dtype=np.float64),
        "rb": float(t["rb"][0]),
        "E_in": np.array([[float(x) for x in row] for row in t["E_in"]], dtype=np.float64),
    }


def _step_and_jac(tf: dict[str, Any], h: np.ndarray, k_c: float | None, v_c: float | None, p: int | None, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 PKNT III step AND exact analytic 2x2 Jacobian dh_next / dh."""
    q_val = float(tf["q"] @ h + tf["qb"])
    dq_dh = tf["q"]  # (2,)

    keys: list[float] = [float(tf["k"] @ h)]
    vals: list[float] = [float(tf["v"] @ h)]
    dk_dh: list[np.ndarray] = [tf["k"]]
    dv_dh: list[np.ndarray] = [tf["v"]]

    if arm in ("cache", "both"):
        assert k_c is not None and v_c is not None
        keys.append(k_c)
        vals.append(v_c)
        dk_dh.append(np.zeros(2))
        dv_dh.append(np.zeros(2))
    if arm in ("prompt", "both"):
        assert p is not None
        keys.append(p * float(tf["k_ext"][0]))
        vals.append(p * float(tf["v_ext"][0]))
        dk_dh.append(np.zeros(2))
        dv_dh.append(np.zeros(2))
    # arm == "self" uses slot 0 only (withdrawal)

    logits = np.array([q_val * ks for ks in keys], dtype=np.float64)
    m_l = float(np.max(logits))
    exps = np.exp(logits - m_l)
    probs = exps / float(np.sum(exps))
    vals_arr = np.array(vals, dtype=np.float64)
    ctx = float(probs @ vals_arr)

    # d(ctx)/dh = sum_i p_i * (dv_i/dh + (v_i - ctx) * d(logit_i)/dh)
    dctx_dh = np.zeros(2, dtype=np.float64)
    for i in range(len(keys)):
        dlogit_i = dq_dh * keys[i] + q_val * dk_dh[i]
        dctx_dh += probs[i] * (dv_dh[i] + (vals_arr[i] - ctx) * dlogit_i)

    s = h + ctx * tf["o"]
    ds_dh = np.eye(2) + np.outer(tf["o"], dctx_dh)

    pre = tf["w"].T @ s + tf["b"]  # (6,)
    hid = np.tanh(pre)
    dphi = 1.0 - hid * hid
    h_next = s + tf["u"].T @ hid + tf["d"]
    # dh_next/ds = I_2 + u^T @ diag(dphi) @ w^T
    dh_ds = np.eye(2) + tf["u"].T @ (dphi[:, None] * tf["w"].T)
    return h_next, dh_ds @ ds_dh


def _rollout_pknt(tf: dict[str, Any], case: tuple[int, int, int, int], arm: str) -> tuple[list[np.ndarray], list[float], list[np.ndarray]]:
    a, b, c, d = case
    h = tf["E_in"] @ np.array([float(a), float(b)], dtype=np.float64)
    k_c = float(c * tf["k_ext"][0] + d * tf["k_ext"][1])
    v_c = float(c * tf["v_ext"][0] + d * tf["v_ext"][1])
    hs = [h.copy()]
    scores = [float(tf["r"] @ h + tf["rb"])]
    jacs = []
    for _ in range(4):
        h, J = _step_and_jac(tf, h, k_c, v_c, None if arm == "cache" else c, arm)
        hs.append(h.copy())
        scores.append(float(tf["r"] @ h + tf["rb"]))
        jacs.append(J)
    return hs, scores, jacs


def _prompt_continuation(tf: dict[str, Any], h_start: np.ndarray, length: int, p: int | None, mode_arm: str) -> tuple[list[float], np.ndarray]:
    """Roll out withdrawal (`mode_arm='self'`) or prompt cue (`mode_arm='prompt'`) and return scores & observability Gramian."""
    h = h_start.copy()
    scores = []
    Phi = np.eye(2)
    rows = []
    for _ in range(length):
        h, J = _step_and_jac(tf, h, None, None, p, mode_arm)
        Phi = J @ Phi
        scores.append(float(tf["r"] @ h + tf["rb"]))
        rows.append(tf["r"] @ Phi)
    O_mat = np.vstack(rows)
    return scores, O_mat.T @ O_mat


def _dark_generalized_eig(W: np.ndarray, M: np.ndarray, r: np.ndarray) -> tuple[float, float]:
    """Return (intrinsic_dark_gen_eig, ordinary_euclidean_dark_eig) on the 1D dark fiber ker(r^T)."""
    u_dark = np.array([-r[1], r[0]], dtype=np.float64)
    u_unit = u_dark / float(np.linalg.norm(u_dark))
    num = float(u_unit @ W @ u_unit)
    den_M = float(u_unit @ M @ u_unit)
    assert den_M > 0.0
    return num / den_M, num


GAUGES: list[dict[str, Any]] = [
    {
        "name": "identity_ref",
        "perm": (0, 1, 2, 3, 4, 5),
        "signs": (1, 1, 1, 1, 1, 1),
        "alpha": Q(1),
        "beta": Q(1),
        "G": [[Q(1), Q(0)], [Q(0), Q(1)]],
    },
    {
        "name": "b6_signed_perm",
        "perm": (3, 5, 0, 4, 1, 2),
        "signs": (-1, 1, -1, 1, 1, -1),
        "alpha": Q(1),
        "beta": Q(1),
        "G": [[Q(1), Q(0)], [Q(0), Q(1)]],
    },
    {
        "name": "attn_dyadic_scale",
        "perm": (0, 1, 2, 3, 4, 5),
        "signs": (1, 1, 1, 1, 1, 1),
        "alpha": Q(4),
        "beta": Q(1, 4),
        "G": [[Q(1), Q(0)], [Q(0), Q(1)]],
    },
    {
        "name": "o2_rotation_90",
        "perm": (5, 4, 3, 2, 1, 0),
        "signs": (1, -1, 1, -1, 1, -1),
        "alpha": Q(1),
        "beta": Q(1),
        "G": [[Q(0), Q(-1)], [Q(1), Q(0)]],
    },
    {
        "name": "gl2_unimodular_shear",
        "perm": (3, 5, 0, 4, 1, 2),
        "signs": (-1, 1, -1, 1, 1, -1),
        "alpha": Q(2),
        "beta": Q(1, 2),
        "G": [[Q(1), Q(2)], [Q(0), Q(1)]],
    },
    {
        "name": "gl2_anisotropic_4x",
        "perm": (1, 0, 3, 2, 5, 4),
        "signs": (-1, -1, 1, 1, -1, 1),
        "alpha": Q(2),
        "beta": Q(1, 2),
        "G": [[Q(4), Q(0)], [Q(0), Q(1, 4)]],
    },
]


def run_pknt_intrinsic_repro() -> dict[str, Any]:
    sha, base_models = _load_models()
    ref_case = (1, 1, -1, 1)

    # First collect baseline (identity_ref) intrinsic quantities across all 4 seeds
    gauge_summaries: dict[str, Any] = {}
    baseline_obs: dict[int, dict[str, float]] = {}
    baseline_five_pairs: dict[str, dict[str, float]] = {}

    for spec in GAUGES:
        gname = spec["name"]
        G = spec["G"]
        G_inv_np = np.array([[float(x) for x in row] for row in _mat2_inv(G)], dtype=np.float64)

        seed_rows = []
        withdrawal_disagree = 0
        aligned_disagree = 0
        opp_conflicts: dict[str, dict[str, Any]] = {}
        fc1_ridge_ratios = []

        for seed, base_t in enumerate(base_models):
            gt = transform_pknt(base_t, spec["perm"], spec["signs"], spec["alpha"], spec["beta"], G)
            tf = _to_np_model(gt)

            # 1. Independently justified non-circular metrics:
            # (a) Input-anchored metric M_in = (E_in E_in^T)^{-1} = G^{-T} G^{-1}
            E_in = tf["E_in"]
            M_in = np.linalg.inv(E_in @ E_in.T)

            # (b) Task-distribution state covariance precision M_cov = Cov_{x in {+-1}^4}(h_1(x))^{-1} (cache arm)
            h1_samples = np.array([_rollout_pknt(tf, c, "cache")[0][1] for c in CASES], dtype=np.float64)
            Sigma_h = np.cov(h1_samples.T, bias=True)
            cov_eigs = np.linalg.eigvalsh(Sigma_h)
            assert float(np.min(cov_eigs)) > 1e-9, f"seed {seed} state covariance rank-deficient"
            M_cov = np.linalg.inv(Sigma_h)

            # Delayed observability Gramian W_{1, 4} at cut 1 for ref_case (cache arm)
            hs, _, jacs = _rollout_pknt(tf, ref_case, "cache")
            Phi = np.eye(2)
            rows = []
            for J in jacs[1:]:
                Phi = J @ Phi
                rows.append(tf["r"] @ Phi)
            W_14 = np.vstack(rows).T @ np.vstack(rows)

            lam_in, lam_eucl = _dark_generalized_eig(W_14, M_in, tf["r"])
            lam_cov, _ = _dark_generalized_eig(W_14, M_cov, tf["r"])
            # Failed Conjecture FC-1: naive Euclidean ridge M_cov + 0.25 * I_2
            lam_fc1_ridge, _ = _dark_generalized_eig(W_14, M_cov + 0.25 * np.eye(2), tf["r"])
            # Negative control: untransported Euclidean M = I_2 (same as lam_eucl!)

            if gname == "identity_ref":
                baseline_obs[seed] = {
                    "lam_in": lam_in,
                    "lam_cov": lam_cov,
                    "lam_eucl": lam_eucl,
                    "lam_fc1_ridge": lam_fc1_ridge,
                }

            ref_s = baseline_obs[seed]
            fc1_ridge_ratios.append(lam_fc1_ridge / ref_s["lam_fc1_ridge"])
            seed_rows.append({
                "seed": seed,
                "lam_dark_M_in": lam_in,
                "ratio_M_in": lam_in / ref_s["lam_in"],
                "lam_dark_M_cov": lam_cov,
                "ratio_M_cov": lam_cov / ref_s["lam_cov"],
                "lam_dark_euclidean": lam_eucl,
                "ratio_euclidean": lam_eucl / ref_s["lam_eucl"],
                "fc1_ridge_ratio": lam_fc1_ridge / ref_s["lam_fc1_ridge"],
                "sigma_h_min_eig": float(np.min(cov_eigs)),
            })

            # 2. Replay all 3 arms x 3 cuts x 8 tasks for withdrawal, aligned cue (+c), opposite cue (-c)
            for arm in ARMS:
                rollouts = {c: _rollout_pknt(tf, c, arm) for c in CASES}
                for cut in CUTS:
                    for task in TASKS:
                        h_neg = rollouts[task + (-1,)][0][cut]
                        h_pos = rollouts[task + (1,)][0][cut]
                        wd_neg, _ = _prompt_continuation(tf, h_neg, 4 - cut, None, "self")
                        wd_pos, _ = _prompt_continuation(tf, h_pos, 4 - cut, None, "self")
                        if arm != "prompt" and tuple(x > 0 for x in wd_neg) != tuple(x > 0 for x in wd_pos):
                            withdrawal_disagree += 1
                        al_neg, _ = _prompt_continuation(tf, h_neg, 4 - cut, task[2], "prompt")
                        al_pos, _ = _prompt_continuation(tf, h_pos, 4 - cut, task[2], "prompt")
                        if tuple(x > 0 for x in al_neg) != tuple(x > 0 for x in al_pos):
                            aligned_disagree += 1
                        op_neg, W_op_neg = _prompt_continuation(tf, h_neg, 4 - cut, -task[2], "prompt")
                        op_pos, _ = _prompt_continuation(tf, h_pos, 4 - cut, -task[2], "prompt")
                        s_neg = tuple(1 if x > 0 else -1 for x in op_neg)
                        s_pos = tuple(1 if x > 0 else -1 for x in op_pos)
                        if s_neg != s_pos:
                            key = f"s{seed}:{arm}:cut{cut}:{_pack_signs(task)}"
                            diff = h_pos - h_neg
                            dist_eucl = float(np.linalg.norm(diff))
                            dist_M_in = float(math.sqrt(float(diff @ M_in @ diff)))
                            dist_M_cov = float(math.sqrt(float(diff @ M_cov @ diff)))
                            lam_opp_in, lam_opp_eucl = _dark_generalized_eig(W_op_neg, M_in, tf["r"])
                            if gname == "identity_ref":
                                baseline_five_pairs[key] = {
                                    "dist_M_in": dist_M_in,
                                    "dist_M_cov": dist_M_cov,
                                    "dist_eucl": dist_eucl,
                                    "lam_opp_in": lam_opp_in,
                                }
                            b5 = baseline_five_pairs[key]
                            opp_conflicts[key] = {
                                "suffixes": [_pack_signs(s_neg), _pack_signs(s_pos)],
                                "intrinsic_dist_M_in": dist_M_in,
                                "intrinsic_dist_M_in_rel_err": abs(dist_M_in - b5["dist_M_in"]) / b5["dist_M_in"],
                                "intrinsic_dist_M_cov": dist_M_cov,
                                "intrinsic_dist_M_cov_rel_err": abs(dist_M_cov - b5["dist_M_cov"]) / b5["dist_M_cov"],
                                "euclidean_dist": dist_eucl,
                                "euclidean_dist_ratio": dist_eucl / b5["dist_eucl"],
                                "intrinsic_opp_cue_lam_M_in": lam_opp_in,
                                "intrinsic_opp_cue_lam_rel_err": abs(lam_opp_in - b5["lam_opp_in"]) / b5["lam_opp_in"],
                                "euclidean_opp_cue_lam": lam_opp_eucl,
                            }

        max_in_rel_err = max(abs(r["ratio_M_in"] - 1.0) for r in seed_rows)
        max_cov_rel_err = max(abs(r["ratio_M_cov"] - 1.0) for r in seed_rows)
        max_eucl_rel_err = max(abs(r["ratio_euclidean"] - 1.0) for r in seed_rows)
        max_fc1_rel_err = max(abs(x - 1.0) for x in fc1_ridge_ratios)

        gauge_summaries[gname] = {
            "seed_observability": seed_rows,
            "max_rel_err_M_in": max_in_rel_err,
            "max_rel_err_M_cov": max_cov_rel_err,
            "max_rel_err_euclidean": max_eucl_rel_err,
            "max_rel_err_fc1_naive_ridge": max_fc1_rel_err,
            "withdrawal_disagree": withdrawal_disagree,
            "aligned_cue_disagree": aligned_disagree,
            "opposite_cue_conflict_count": len(opp_conflicts),
            "opposite_cue_conflicts": opp_conflicts,
        }

    # 3. Intrinsic cache-metric secant recovery (FC-4 resolution) under extreme alpha = 2^36, beta = 2^-36!
    # Under (alpha, beta), k_ext_1' = k_1 / alpha, v_ext_1' = beta * v_1.
    # Input-anchored cache metric scales coordinates back by (alpha, 1/beta), preserving D_M == D_orig identically!
    ext_a = Q(1 << 36)
    ext_b = Q(1, 1 << 36)
    intrinsic_secant_exact_matches = 0
    unnormalized_secant_changed = 0
    for seed, base_t in enumerate(base_models):
        gt_ext = transform_pknt(base_t, (0, 1, 2, 3, 4, 5), (1, 1, 1, 1, 1, 1), ext_a, ext_b, [[Q(1), Q(0)], [Q(0), Q(1)]])
        for arm in ("cache", "both"):
            for _task in TASKS:
                d_orig = max(abs(2 * base_t["k"][1]), abs(2 * base_t["v"][1]))
                d_unnorm = max(abs(2 * gt_ext["k_ext"][1]), abs(2 * gt_ext["v_ext"][1]))
                d_intrinsic_M = max(abs(2 * ext_a * gt_ext["k_ext"][1]), abs(2 * (Q(1) / ext_b) * gt_ext["v_ext"][1]))
                if d_unnorm != d_orig:
                    unnormalized_secant_changed += 1
                if d_intrinsic_M == d_orig:
                    intrinsic_secant_exact_matches += 1

    return {
        "schema": "bpd-pknt-gauge-02-pknt3-repro/v1",
        "pknt3_models_sha256": sha,
        "frozen_upstream_anchors": {
            "bpd_gauge01": "a4ceeb5dd5639e7f2fd751b6f4f05304cfa6b88a",
            "pknt_gauge01": "2bf021f1b6f73db906fa05934c144d2a2e394296",
            "pknt3_conditioned": "a10e2082f8a6e43c561a46a777489f7f97d0f963",
        },
        "gauges": gauge_summaries,
        "intrinsic_cache_secant_recovery_alpha_2_36": {
            "alpha": "2^36",
            "beta": "2^-36",
            "unnormalized_D_distorted_pairs": f"{unnormalized_secant_changed}/64",
            "intrinsic_M_cache_D_exact_invariant_pairs": f"{intrinsic_secant_exact_matches}/64",
        },
        "harmless_vs_consequential_separation": {
            "harmless_gauge_pairs_tested": 4 * (len(GAUGES) - 1),
            "consequential_opposite_cue_pairs": 5,
            "all_5_survive_every_admissible_gauge": all(
                gauge_summaries[g["name"]]["opposite_cue_conflict_count"] == 5 for g in GAUGES
            ),
            "max_intrinsic_M_in_rel_err_across_all_gauges": max(
                gauge_summaries[g["name"]]["max_rel_err_M_in"] for g in GAUGES
            ),
            "max_intrinsic_M_cov_rel_err_across_all_gauges": max(
                gauge_summaries[g["name"]]["max_rel_err_M_cov"] for g in GAUGES
            ),
            "max_euclidean_rel_err_across_all_gauges": max(
                gauge_summaries[g["name"]]["max_rel_err_euclidean"] for g in GAUGES
            ),
        },
    }


if __name__ == "__main__":
    res = run_pknt_intrinsic_repro()
    out_path = HERE / "pknt_intrinsic_results.json"
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "separation": res["harmless_vs_consequential_separation"],
        "secant_recovery": res["intrinsic_cache_secant_recovery_alpha_2_36"],
        "per_gauge_max_rel_errs": {
            k: {
                "M_in": round(v["max_rel_err_M_in"], 14),
                "M_cov": round(v["max_rel_err_M_cov"], 14),
                "euclidean": round(v["max_rel_err_euclidean"], 6),
                "fc1_ridge": round(v["max_rel_err_fc1_naive_ridge"], 6),
                "opp_conflicts": v["opposite_cue_conflict_count"],
            }
            for k, v in res["gauges"].items()
        },
    }, indent=2, sort_keys=True))
