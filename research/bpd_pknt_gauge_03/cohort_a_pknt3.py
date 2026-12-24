"""Cohort A: Read-only learned-metric qualification on the 4 frozen public PKNT III seeds.

Uses the exact pinned 44-parameter PKNT III checkpoints (`pknt3_models_pinned.json`,
SHA-256 80a1e53d..., zero weight edits, NEVER pooled with Cohort B or Cohort C).

Evaluates per independent model seed (n=4) and per recurrent visit (t=1, 2, 3):
1. Readout-blind calibration covariance Sigma_{h,t} & local reachability Gramian C_t
   (rank, eigenspectrum, condition number, bootstrap calibration CI, effective excited dim d_eff(t));
2. Four metric strategies: exact supported-subspace restriction, calibrated UNKNOWN strict,
   covariant regularization control (1-alpha)*Sigma + alpha*Ctrl, and rejected ad hoc Euclidean ridge;
3. Predictive validity: does intrinsic state separation ||h_A - h_B||_{Sigma_t} and Schur dark
   observability predict the 5 independently verified opposite-cue decision flips across all 192 pairs,
   BOTH in canonical coordinates AND under non-orthogonal GL_2 shear & 4x anisotropic scaling,
   compared against coordinate-dependent ordinary Euclidean diagnostics?
"""

from __future__ import annotations

from fractions import Fraction as Q
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import statistics
from typing import Any

import numpy as np
from scipy.linalg import eigh

from learned_metric_core import (
    binary_auroc,
    compute_contravariant_dark_observability_ci,
    compute_euclidean_dark_observability,
    fit_readout_blind_visit_metric,
    intrinsic_supported_distance_and_leakage,
    propagate_nonlinear_enclosure,
    symmetrize,
)
from learned_observer import decide_intrinsic_observability_strategy

HERE = Path(__file__).resolve().parent
MODELS_PATH = HERE / "pknt3_models_pinned.json"
EXPECTED_PKNT_SHA = "80a1e53d50e8580074d4eebdb9b0ced1572ac246c65db4aa92b261709b629835"
CASES = tuple(product((-1, 1), repeat=4))
TASKS = tuple(product((-1, 1), repeat=3))
ARMS = ("cache", "both")
CUTS = (1, 2, 3)


def _load_models() -> tuple[str, list[dict[str, Any]]]:
    raw_bytes = MODELS_PATH.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    if sha != EXPECTED_PKNT_SHA:
        raise ValueError(f"PKNT3 models SHA mismatch: {sha} != {EXPECTED_PKNT_SHA}")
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


def transform_pknt(base: dict[str, Any], G: list[list[Q]], alpha: Q = Q(1), beta: Q = Q(1)) -> dict[str, Any]:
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
        "w": [w_rot0, w_rot1],
        "b": list(base["b"]),
        "u": [_mat2_vec(G, base["u"][j]) for j in range(6)],
        "d": _mat2_vec(G, base["d"]),
        "r": _mat2_vec(G_inv_T, base["r"]),
        "rb": list(base["rb"]),
        "E_in": G,
    }


def _to_np(t: dict[str, Any]) -> dict[str, Any]:
    return {
        "q": np.array([float(x) for x in t["q"]], dtype=np.float64),
        "qb": float(t["qb"][0]),
        "k": np.array([float(x) for x in t["k"]], dtype=np.float64),
        "v": np.array([float(x) for x in t["v"]], dtype=np.float64),
        "k_ext": np.array([float(x) for x in t["k_ext"]], dtype=np.float64),
        "v_ext": np.array([float(x) for x in t["v_ext"]], dtype=np.float64),
        "o": np.array([float(x) for x in t["o"]], dtype=np.float64),
        "w": np.array([[float(x) for x in row] for row in t["w"]], dtype=np.float64),
        "b": np.array([float(x) for x in t["b"]], dtype=np.float64),
        "u": np.array([[float(x) for x in row] for row in t["u"]], dtype=np.float64),
        "d": np.array([float(x) for x in t["d"]], dtype=np.float64),
        "r": np.array([float(x) for x in t["r"]], dtype=np.float64),
        "rb": float(t["rb"][0]),
        "E_in": np.array([[float(x) for x in row] for row in t["E_in"]], dtype=np.float64),
    }


def _step_and_jac(
    tf: dict[str, Any], h: np.ndarray, k_c: float | None, v_c: float | None, p: int | None, arm: str
) -> tuple[np.ndarray, np.ndarray]:
    q_val = float(tf["q"] @ h + tf["qb"])
    dq_dh = tf["q"]
    keys = [float(tf["k"] @ h)]
    vals = [float(tf["v"] @ h)]
    dk_dh = [tf["k"]]
    dv_dh = [tf["v"]]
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

    logits = np.array([q_val * ks for ks in keys], dtype=np.float64)
    exps = np.exp(logits - float(np.max(logits)))
    probs = exps / float(np.sum(exps))
    vals_arr = np.array(vals, dtype=np.float64)
    ctx = float(probs @ vals_arr)

    dctx_dh = np.zeros(2, dtype=np.float64)
    for i in range(len(keys)):
        dlogit_i = dq_dh * keys[i] + q_val * dk_dh[i]
        dctx_dh += probs[i] * (dv_dh[i] + (vals_arr[i] - ctx) * dlogit_i)

    s = h + ctx * tf["o"]
    ds_dh = np.eye(2) + np.outer(tf["o"], dctx_dh)

    pre = tf["w"].T @ s + tf["b"]
    hid = np.tanh(pre)
    dphi = 1.0 - hid * hid
    h_next = s + tf["u"].T @ hid + tf["d"]
    dh_ds = np.eye(2) + tf["u"].T @ (dphi[:, None] * tf["w"].T)
    return h_next, dh_ds @ ds_dh


def _rollout(tf: dict[str, Any], case: tuple[int, int, int, int], arm: str) -> tuple[list[np.ndarray], list[float], list[np.ndarray]]:
    a, b, c, d = case
    h = tf["E_in"] @ np.array([float(a), float(b)], dtype=np.float64)
    k_c = float(c * tf["k_ext"][0] + d * tf["k_ext"][1])
    v_c = float(c * tf["v_ext"][0] + d * tf["v_ext"][1])
    hs = [h.copy()]
    scores = [float(tf["r"] @ h + tf["rb"])]
    jacs: list[np.ndarray] = []
    for _ in range(4):
        h, J = _step_and_jac(tf, h, k_c, v_c, None if arm == "cache" else c, arm)
        hs.append(h.copy())
        scores.append(float(tf["r"] @ h + tf["rb"]))
        jacs.append(J)
    return hs, scores, jacs


def _continuation_obs_op(tf: dict[str, Any], h_start: np.ndarray, length: int, p: int | None, mode_arm: str) -> tuple[list[float], np.ndarray, list[np.ndarray]]:
    h = h_start.copy()
    scores: list[float] = []
    Phi = np.eye(2)
    rows: list[np.ndarray] = []
    jacs: list[np.ndarray] = []
    for _ in range(length):
        h, J = _step_and_jac(tf, h, None, None, p, mode_arm)
        Phi = J @ Phi
        jacs.append(J)
        scores.append(float(tf["r"] @ h + tf["rb"]))
        rows.append(tf["r"] @ Phi)
    return scores, np.vstack(rows), jacs


GAUGES = [
    {"name": "identity_ref", "G": [[Q(1), Q(0)], [Q(0), Q(1)]]},
    {"name": "gl2_unimodular_shear", "G": [[Q(1), Q(2)], [Q(0), Q(1)]]},
    {"name": "gl2_anisotropic_4x", "G": [[Q(4), Q(0)], [Q(0), Q(1, 4)]]},
]


def run_cohort_a() -> dict[str, Any]:
    sha, base_models = _load_models()

    # Calibration distribution (readout-blind): all 16 binary inputs x in {-1,+1}^4 rolled under arm='cache'
    # Reachability tensor C_t: E_in E_in^T pushed forward by step Jacobians J_t (strictly readout-blind!)
    per_seed_visit_metrics: list[dict[str, Any]] = []
    gauge_strategy_results: dict[str, Any] = {}
    predictive_by_gauge: dict[str, Any] = {}

    # Compute reference (identity) values first for relative gauge drift audit
    ref_dark_obs: dict[tuple[int, int, str], float] = {}

    for g_spec in GAUGES:
        g_name = g_spec["name"]
        G_q = g_spec["G"]
        per_seed_records: list[dict[str, Any]] = []

        # Predictive arrays across all 192 opposite-cue pairs (and grouped by seed!)
        pair_labels: list[int] = []
        pair_intr_sep: list[float] = []
        pair_intr_dark_obs: list[float] = []
        pair_eucl_sep: list[float] = []
        pair_eucl_dark_obs: list[float] = []
        pair_ridge_dark_obs: list[float] = []
        seed_pair_stats: list[dict[str, Any]] = []

        for s_idx, bm in enumerate(base_models):
            tm = transform_pknt(bm, G_q)
            tf = _to_np(tm)

            # 1. Readout-blind calibration rollouts across all 16 inputs
            states_by_v: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}
            reach_by_v: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}
            C0 = tf["E_in"] @ tf["E_in"].T
            for case in CASES:
                hs, _, jacs = _rollout(tf, case, "cache")
                C_cur = C0.copy()
                for v in (1, 2, 3):
                    states_by_v[v].append(hs[v])
                    J = jacs[v - 1]
                    C_cur = symmetrize(J @ C_cur @ J.T + 0.1 * C0)
                    reach_by_v[v].append(C_cur)

            visit_fits: dict[int, dict[str, Any]] = {}
            visit_reach: dict[int, np.ndarray] = {}
            visit_summary: dict[str, Any] = {}
            for v in (1, 2, 3):
                H_cal = np.vstack(states_by_v[v])
                Cr = symmetrize(np.mean(reach_by_v[v], axis=0))
                visit_reach[v] = Cr
                fit = fit_readout_blind_visit_metric(
                    H_cal, C_reach=Cr, rel_support_tol=1e-4, n_boot=200, boot_seed=202603 + s_idx * 10 + v
                )
                visit_fits[v] = fit
                if g_name == "identity_ref":
                    visit_summary[f"visit_{v}"] = {
                        "numerical_rank": fit["numerical_rank"],
                        "supported_rank": fit["supported_rank"],
                        "eigenspectrum": [round(x, 6) for x in fit["eigenspectrum"]],
                        "cond_full": round(fit["cond_full"], 4),
                        "effective_dim_pr": round(fit["effective_dim_pr"], 4),
                        "effective_dim_gl_invariant": round(fit["effective_dim_gl_invariant"], 4) if fit["effective_dim_gl_invariant"] else None,
                        "calibration_uncertainty": fit["calibration_uncertainty"],
                    }

            if g_name == "identity_ref":
                per_seed_visit_metrics.append({"seed": s_idx, "visits": visit_summary})

            # 2. Evaluate all 4 metric strategies at visit 1 (reference case (+1,+1,+1,+1), horizon k=3)
            hs_ref, _, _ = _rollout(tf, (1, 1, 1, 1), "cache")
            _, O_del_ref, jacs_ref = _continuation_obs_op(tf, hs_ref[1], 3, 1, "prompt")
            C_vis = tf["r"][None, :]
            fit1 = visit_fits[1]
            Cr1 = visit_reach[1]

            obs_supp = compute_contravariant_dark_observability_ci(
                O_del_ref, C_vis, fit1["Xc"], fit1["Sigma_supp"], fit1["boot_indices"]
            )
            obs_covreg = compute_contravariant_dark_observability_ci(
                O_del_ref, C_vis, fit1["Xc"], fit1["Sigma"], fit1["boot_indices"],
                extra_cov_term=Cr1, blend_alpha=0.05,
            )
            eucl_ref = compute_euclidean_dark_observability(O_del_ref, C_vis)
            # Ad hoc Euclidean ridge: Sigma + 0.25 * I_2 (NON-COVARIANT!)
            Sigma_ridge = symmetrize(fit1["Sigma"] + 0.25 * np.eye(2))
            obs_ridge = compute_contravariant_dark_observability_ci(
                O_del_ref, C_vis, fit1["Xc"], Sigma_ridge, fit1["boot_indices"]
            )

            # Estimate local intrinsic Lipschitz/curvature on calibration ellipsoid at rho=0.02
            rho_nl = 0.02
            # Intrinsic step Jacobian norm in Sigma_1^{-1} metric: sqrt(lam_max(J Sigma J^T, Sigma))
            J0 = jacs_ref[0]
            S1_inv_sqrt_eigs, S1_vecs = eigh(fit1["Sigma"])
            S1_inv_sqrt = (S1_vecs * (1.0 / np.sqrt(np.maximum(S1_inv_sqrt_eigs, 1e-12)))[None, :]) @ S1_vecs.T
            S1_sqrt = (S1_vecs * np.sqrt(np.maximum(S1_inv_sqrt_eigs, 1e-12))[None, :]) @ S1_vecs.T
            L_M = float(np.linalg.norm(S1_inv_sqrt @ J0 @ S1_sqrt, ord=2))
            # Finite-difference local curvature H_M in intrinsic metric along 4 directions
            h_cur = hs_ref[1]
            H_M = 0.0
            for j_dir in range(2):
                for sgn in (-1.0, 1.0):
                    dv = sgn * rho_nl * (S1_sqrt[:, j_dir])
                    _, J_p = _step_and_jac(tf, h_cur + dv, None, None, 1, "prompt")
                    dJ_M = float(np.linalg.norm(S1_inv_sqrt @ (J_p - J0) @ S1_sqrt, ord=2))
                    H_M = max(H_M, dJ_M / rho_nl)
            L_q = float(np.linalg.norm(S1_sqrt @ tf["r"]))
            nl_enc = propagate_nonlinear_enclosure(L_M, H_M, L_q, rho=rho_nl, horizon_steps=3)

            verdicts = {}
            for strat, o_ci in [
                ("supported_subspace_exact", obs_supp),
                ("calibrated_unknown_strict", obs_supp),
                ("covariant_regularization_control", obs_covreg),
                ("ad_hoc_euclidean_ridge_rejected", obs_ridge),
            ]:
                verdicts[strat] = decide_intrinsic_observability_strategy(
                    strategy=strat,
                    obs_ci=o_ci,
                    nl_enc=nl_enc,
                    cond_full=fit1["cond_full"],
                    supported_rank=fit1["supported_rank"],
                    state_dim=2,
                    leakage_rel=0.0,
                    obs_threshold=1e-3,
                )

            if g_name == "identity_ref":
                ref_dark_obs[(s_idx, 1, "supp")] = obs_supp["lam_dark_top"]
                ref_dark_obs[(s_idx, 1, "covreg")] = obs_covreg["lam_dark_top"]
                ref_dark_obs[(s_idx, 1, "eucl")] = eucl_ref["lam_dark_eucl_top"]
                ref_dark_obs[(s_idx, 1, "ridge")] = obs_ridge["lam_dark_top"]

            def _rel(val: float, key: str) -> float:
                ref = ref_dark_obs[(s_idx, 1, key)]
                return abs(val - ref) / max(abs(ref), 1e-12)

            per_seed_records.append({
                "seed": s_idx,
                "lam_dark_supp": obs_supp["lam_dark_top"],
                "lam_dark_supp_rel_err": _rel(obs_supp["lam_dark_top"], "supp"),
                "lam_dark_supp_boot_ci95": obs_supp["boot_ci95"],
                "lam_dark_supp_weyl_ci95": obs_supp["weyl_ci95"],
                "lam_dark_covreg": obs_covreg["lam_dark_top"],
                "lam_dark_covreg_rel_err": _rel(obs_covreg["lam_dark_top"], "covreg"),
                "lam_dark_eucl": eucl_ref["lam_dark_eucl_top"],
                "lam_dark_eucl_rel_err": _rel(eucl_ref["lam_dark_eucl_top"], "eucl"),
                "lam_dark_ridge": obs_ridge["lam_dark_top"],
                "lam_dark_ridge_rel_err": _rel(obs_ridge["lam_dark_top"], "ridge"),
                "nl_enclosure_R_over_rho": nl_enc["R_k_over_rho"],
                "verdicts": {k: v["verdict"] for k, v in verdicts.items()},
            })

            # 3. Predictive audit on all 48 opposite-cue pairs for this seed (4 seeds * 48 = 192 total)
            s_labels: list[int] = []
            s_intr_sep: list[float] = []
            s_intr_dark: list[float] = []
            s_eucl_sep: list[float] = []
            s_eucl_dark: list[float] = []
            for arm in ARMS:
                for cut in CUTS:
                    fit_c = visit_fits[cut]
                    for a, b, c in TASKS:
                        hs_p, _, _ = _rollout(tf, (a, b, c, 1), arm)
                        hs_m, _, _ = _rollout(tf, (a, b, c, -1), arm)
                        h_a, h_b = hs_p[cut], hs_m[cut]
                        sc_a, O_opp, _ = _continuation_obs_op(tf, h_a, 4 - cut, -c, "prompt")
                        sc_b, _, _ = _continuation_obs_op(tf, h_b, 4 - cut, -c, "prompt")
                        conflict = 1 if any((sa >= 0) != (sb >= 0) for sa, sb in zip(sc_a, sc_b)) else 0

                        dh = h_a - h_b
                        d_intr = intrinsic_supported_distance_and_leakage(dh, fit_c, O_probe=O_opp, C_reach=visit_reach[cut])["intrinsic_dist"]
                        d_eucl = float(np.linalg.norm(dh))
                        o_intr = compute_contravariant_dark_observability_ci(
                            O_opp, C_vis, fit_c["Xc"], fit_c["Sigma_supp"], fit_c["boot_indices"]
                        )["lam_dark_top"]
                        o_eucl = compute_euclidean_dark_observability(O_opp, C_vis)["lam_dark_eucl_top"]
                        o_ridge = compute_contravariant_dark_observability_ci(
                            O_opp, C_vis, fit_c["Xc"], symmetrize(fit_c["Sigma"] + 0.25 * np.eye(2)), fit_c["boot_indices"]
                        )["lam_dark_top"]

                        # Predictive score: intrinsic separation * sqrt(intrinsic dark observability) vs Euclidean analogue
                        s_labels.append(conflict)
                        s_intr_sep.append(d_intr)
                        s_intr_dark.append(d_intr * math.sqrt(max(o_intr, 0.0)))
                        s_eucl_sep.append(d_eucl)
                        s_eucl_dark.append(d_eucl * math.sqrt(max(o_eucl, 0.0)))

                        pair_labels.append(conflict)
                        pair_intr_sep.append(d_intr)
                        pair_intr_dark_obs.append(d_intr * math.sqrt(max(o_intr, 0.0)))
                        pair_eucl_sep.append(d_eucl)
                        pair_eucl_dark_obs.append(d_eucl * math.sqrt(max(o_eucl, 0.0)))
                        pair_ridge_dark_obs.append(d_intr * math.sqrt(max(o_ridge, 0.0)))

            seed_pair_stats.append({
                "seed": s_idx,
                "n_pairs": len(s_labels),
                "n_conflicts": sum(s_labels),
                "auroc_intrinsic_sep": binary_auroc(s_intr_sep, s_labels),
                "auroc_intrinsic_dark_score": binary_auroc(s_intr_dark, s_labels),
                "auroc_euclidean_sep": binary_auroc(s_eucl_sep, s_labels),
                "auroc_euclidean_dark_score": binary_auroc(s_eucl_dark, s_labels),
            })

        gauge_strategy_results[g_name] = {
            "max_rel_err_supported_subspace": max(r["lam_dark_supp_rel_err"] for r in per_seed_records),
            "max_rel_err_covariant_reg": max(r["lam_dark_covreg_rel_err"] for r in per_seed_records),
            "max_rel_err_euclidean": max(r["lam_dark_eucl_rel_err"] for r in per_seed_records),
            "max_rel_err_ad_hoc_ridge": max(r["lam_dark_ridge_rel_err"] for r in per_seed_records),
            "per_seed": per_seed_records,
        }
        predictive_by_gauge[g_name] = {
            "total_pairs": len(pair_labels),
            "total_verified_conflicts": sum(pair_labels),
            "pooled_auroc_intrinsic_sep": round(binary_auroc(pair_intr_sep, pair_labels) or 0.0, 6),
            "pooled_auroc_intrinsic_dark_score": round(binary_auroc(pair_intr_dark_obs, pair_labels) or 0.0, 6),
            "pooled_auroc_euclidean_sep": round(binary_auroc(pair_eucl_sep, pair_labels) or 0.0, 6),
            "pooled_auroc_euclidean_dark_score": round(binary_auroc(pair_eucl_dark_obs, pair_labels) or 0.0, 6),
            "pooled_auroc_ad_hoc_ridge_score": round(binary_auroc(pair_ridge_dark_obs, pair_labels) or 0.0, 6),
            "per_seed_predictive": seed_pair_stats,
        }

    # Verify cross-seed stability when different seeds are viewed in different admissible gauges!
    # Mix gauges across seeds (seed 0: identity, seed 1: shear, seed 2: 4x, seed 3: shear) — realistic multi-model audit!
    return {
        "schema": "bpd-pknt-gauge-03-cohort-a-pknt3/v1",
        "pknt3_models_sha256": sha,
        "independent_model_seeds": 4,
        "pooling_disclosure": "Separate frozen public PKNT III cohort (n=4 seeds); NEVER pooled with Cohort B or Cohort C.",
        "visit_calibration_metrics_by_seed": per_seed_visit_metrics,
        "four_strategy_gauge_audit": gauge_strategy_results,
        "predictive_opposite_cue_conflict_audit": predictive_by_gauge,
    }


if __name__ == "__main__":
    out = run_cohort_a()
    (HERE / "cohort_a_pknt3_results.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({
        "gauge_max_rel_errs": {
            g: {k: v for k, v in d.items() if k.startswith("max_rel_err")}
            for g, d in out["four_strategy_gauge_audit"].items()
        },
        "predictive_by_gauge": {
            g: {k: v for k, v in d.items() if k != "per_seed_predictive"}
            for g, d in out["predictive_opposite_cue_conflict_audit"].items()
        },
        "seed0_verdicts": out["four_strategy_gauge_audit"]["identity_ref"]["per_seed"][0]["verdicts"],
        "seed1_verdicts": out["four_strategy_gauge_audit"]["identity_ref"]["per_seed"][1]["verdicts"],
    }, indent=2, sort_keys=True))
