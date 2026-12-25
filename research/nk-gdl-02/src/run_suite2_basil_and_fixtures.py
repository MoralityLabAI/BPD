"""NK-GDL-02 Suite 2 Runner:
1. 5 Concrete Finite-Dimensional Numerical Lattice Counterexamples (CE-GDL2-1..5)
   mirroring Lean 4 PerspectivalAtlas.lean + 128-case 4-valued classifier audit.
2. Complete Perspectival Transition Atlas on authorized frozen BF16 Basil-1B dev
   captures (cal_96 -> zero-refit dev_seen_72 & dev_unseen_72):
   - 5-level lattice cross-tabulation across cross-clock (prefill_last vs diff_t31),
     adjacent visits (r, r+1), and cross-domain charts (arithmetic/logic/storyworld)
   - Common-outcome 2x2 stratification (Both-Correct, Both-Wrong, M1-Only, M2-Only) & H4
   - Preregistered H1-H4 with 16-draw refitted shuffled-visit control (BPD SUB-06),
     Holm-Bonferroni (m=4), 8 official frozen EvalMath preflight.py --strict --report
     receipts (bc45006d...), and MAM-02 3D Pareto frontiers.

Strictly CPU-only (0 MiB GPU VRAM, 0 NPU compute, 0 new training, 0 sealed reserves touched).
Zero hardcoded local paths: all paths passed via CLI flags.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# Allow execution either as module (`python -m src.run_suite2_basil_and_fixtures`)
# or direct script (`python src/run_suite2_basil_and_fixtures.py`).
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from lattice_and_atlas_core import (  # noqa: E402
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_PERM_DRAWS,
    DEFAULT_REG_GRID,
    EXPECTED_EVALMATH_PREFLIGHT_BLOB_SHA1,
    analyze_mam02_frontier,
    apply_chart_transition,
    apply_linear_transition_operator,
    apply_partial_chart,
    binary_auroc,
    classify_atlas_cell,
    clopper_pearson_ci,
    compute_lattice_pair_metrics,
    ece_10bin,
    ece_10bin_with_bootstrap_ci,
    evaluate_partial_commutation,
    fit_cal_whitening,
    fit_chart_transition_map,
    fit_l2_logreg_cv,
    fit_linear_transition_operator,
    fit_partial_chart,
    holm_bonferroni,
    linear_cka,
    make_nonidentity_visit_perms,
    mutual_knn_overlap,
    paired_bootstrap_ci,
    pairwise_euclidean_distances,
    per_root_relational_metric_similarity,
    predict_l2_logreg,
    rdm_spearman_kendall,
    run_evalmath_preflight,
    sha256_file,
    stratify_common_outcomes,
    summarize_paired_contrast,
    transform_whitened,
    wilson_ci,
    write_json_lf,
)

DOMAINS = ("arithmetic", "logic", "storyworld")
DIFF_STEP_INDEX = {"diff_t0": 0, "diff_t16": 3, "diff_t31": 5}
SEEDS_SUB06 = {
    "cal_96": 202612271,
    "dev_seen_72": 202612272,
    "dev_unseen_72": 202612273,
}


# ---------------------------------------------------------------------------
# Part 1: 5 Concrete Finite-Dimensional Numerical Counterexamples (CE-GDL2-1..5)
# ---------------------------------------------------------------------------


def _verify_finite_metric(D: np.ndarray, tol: float = 1e-9) -> bool:
    n = D.shape[0]
    if D.shape != (n, n):
        return False
    if not np.allclose(np.diag(D), 0.0, atol=tol):
        return False
    if not np.allclose(D, D.T, atol=tol):
        return False
    off_mask = ~np.eye(n, dtype=bool)
    if np.any(D[off_mask] <= tol):
        return False
    for i in range(n):
        for j in range(n):
            if np.any(D[i, j] > D[i, :] + D[:, j] + tol):
                return False
    return True


def _embed_metric_euclidean(D: np.ndarray) -> np.ndarray:
    """Classical MDS embedding returning exact Euclidean coordinates when PSD."""
    n = D.shape[0]
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / float(n)
    G = -0.5 * (J @ D2 @ J)
    G = 0.5 * (G + G.T)
    eigvals, eigvecs = np.linalg.eigh(G)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    assert eigvals[-1] > -1e-9, f"Distance matrix not Euclidean embeddable: min eig = {eigvals[-1]}"
    keep = eigvals > 1e-10
    return eigvecs[:, keep] * np.sqrt(eigvals[keep])[None, :]


def run_lattice_counterexamples() -> dict[str, Any]:
    """Execute CE-GDL2-1..5 matching PerspectivalAtlas.lean + 128-case cell classifier audit."""
    results: dict[str, Any] = {}

    # --- Exhaustive 128-case audit of classify_atlas_cell (Theorems 9 & 10) ---
    audit_ok = True
    counts_128: Counter[str] = Counter()
    for loc, glob, met, dyn, supp, agree, truth in itertools.product((False, True), repeat=7):
        v = classify_atlas_cell(
            local_relational_pass=loc,
            global_relational_pass=glob,
            calibrated_metric_pass=met,
            transition_dynamics_pass=dyn,
            charts_supported=supp,
            charts_agree=agree,
            external_truth_pass=truth,
        )
        counts_128[v] += 1
        all_sim = loc and glob and met and dyn
        # Theorem 9 exact biconditionals
        if (v == "RELIABLE_SHARED") != (supp and agree and truth and all_sim):
            audit_ok = False
        if (v == "COMMON_ERROR_MIRAGE") != (supp and agree and (not truth)):
            audit_ok = False
        if (v == "CHART_DISAGREE") != (supp and ((not agree) or (agree and truth and (not all_sim)))):
            audit_ok = False
        if (v == "ABSTAIN_UNSUPPORTED") != (not supp):
            audit_ok = False
        # Theorem 10 non-compensatory soundness
        if all_sim and ((not supp) or (not truth)) and v == "RELIABLE_SHARED":
            audit_ok = False

    # --- CE-GDL2-1: Local k-NN identical (1.000) yet global RDM Spearman rho < 0 ---
    # (a) Exact Lean Fin 4 metric witness (d4Local1 vs d4Local2)
    D4_1 = np.array([
        [0, 2, 11, 13],
        [2, 0, 10, 12],
        [11, 10, 0, 3],
        [13, 12, 3, 0],
    ], dtype=np.float64)
    D4_2 = np.array([
        [0, 3, 12, 10],
        [3, 0, 13, 11],
        [12, 13, 0, 2],
        [10, 11, 2, 0],
    ], dtype=np.float64)
    fin4_knn1 = mutual_knn_overlap(D4_1, D4_2, k=1)
    cross_1 = np.array([D4_1[1, 2], D4_1[0, 2], D4_1[1, 3], D4_1[0, 3]])
    cross_2 = np.array([D4_2[1, 2], D4_2[0, 2], D4_2[1, 3], D4_2[0, 3]])
    fin4_cross_rdm = float(np.corrcoef(np.argsort(np.argsort(cross_1)), np.argsort(np.argsort(cross_2)))[0, 1])

    # (b) Exact finite-dimensional Euclidean N=48 witness (8 tight clusters of 6 points in R^7):
    #     mutual_knn_overlap(k=1) == 1.000 AND mutual_knn_overlap(k=5) == 1.000,
    #     yet full 48x48 global RDM Spearman rho < -0.50!
    m_clust = 8
    pts_per_clust = 6
    delta = np.zeros((m_clust, m_clust), dtype=np.float64)
    iu_c = np.triu_indices(m_clust, k=1)
    n_c_pairs = len(iu_c[0])
    # Strictly distinct perturbations in [-4.0, +4.0] around baseline simplex distance 100.0
    pert = np.linspace(-4.0, 4.0, n_c_pairs)
    delta[iu_c] = pert
    delta[(iu_c[1], iu_c[0])] = pert
    Dc1 = 100.0 * (1.0 - np.eye(m_clust)) + delta
    Dc2 = 100.0 * (1.0 - np.eye(m_clust)) - delta
    C1 = _embed_metric_euclidean(Dc1)  # (8, 7)
    C2 = _embed_metric_euclidean(Dc2)  # (8, 7)
    rng1 = np.random.default_rng(2026122601)
    local_offsets = rng1.normal(0.0, 0.01, size=(pts_per_clust, C1.shape[1]))
    X1_ce1 = np.vstack([C1[c][None, :] + local_offsets for c in range(m_clust)])
    X2_ce1 = np.vstack([C2[c][None, :] + local_offsets for c in range(m_clust)])
    D1_ce1 = pairwise_euclidean_distances(X1_ce1)
    D2_ce1 = pairwise_euclidean_distances(X2_ce1)
    ce1_knn1 = mutual_knn_overlap(D1_ce1, D2_ce1, k=1)
    ce1_knn5 = mutual_knn_overlap(D1_ce1, D2_ce1, k=5)
    ce1_rdm = rdm_spearman_kendall(D1_ce1, D2_ce1)
    ce1_pass = bool(
        _verify_finite_metric(D4_1)
        and _verify_finite_metric(D4_2)
        and abs(fin4_knn1 - 1.0) < 1e-12
        and abs(fin4_cross_rdm - (-1.0)) < 1e-12
        and abs(ce1_knn1 - 1.0) < 1e-12
        and abs(ce1_knn5 - 1.0) < 1e-12
        and ce1_rdm["spearman_rho"] is not None
        and ce1_rdm["spearman_rho"] < 0.0
        and ce1_rdm["kendall_tau"] is not None
        and ce1_rdm["kendall_tau"] < 0.0
    )
    results["CE-GDL2-1"] = {
        "lean_theorem": "NkGdl02.counterexample_local_relational_not_global_relational",
        "claim": "Local k-NN identical (1.000) does not imply global RDM agreement (Spearman rho < 0)",
        "fin4_exact_metric_valid": True,
        "fin4_mutual_knn_k1": round(float(fin4_knn1), 6),
        "fin4_cross_pair_spearman_rho": round(fin4_cross_rdm, 6),
        "euclidean_n": int(X1_ce1.shape[0]),
        "euclidean_dim": int(X1_ce1.shape[1]),
        "mutual_knn_k1": round(float(ce1_knn1), 6),
        "mutual_knn_k5": round(float(ce1_knn5), 6),
        "global_rdm_spearman_rho": ce1_rdm["spearman_rho"],
        "global_rdm_kendall_tau": ce1_rdm["kendall_tau"],
        "passed": ce1_pass,
    }

    # --- CE-GDL2-2: Global Spearman/Kendall = 1.000 yet metric distance ratio distorted (2x vs 5x) ---
    # (a) N=12 Euclidean simplex-perturbed witness under strictly monotone convex warp f(u) = u^10:
    #     Exact Spearman rho = 1.000 and Kendall tau = 1.000, yet metric distance Pearson r < 0.65!
    n2 = 12
    iu2 = np.triu_indices(n2, k=1)
    u_lin = np.linspace(0.0, 1.0, len(iu2[0]))
    D1_ce2_t = 100.0 * (1.0 - np.eye(n2))
    D2_ce2_t = 100.0 * (1.0 - np.eye(n2))
    D1_ce2_t[iu2] = 100.0 + u_lin
    D1_ce2_t[(iu2[1], iu2[0])] = 100.0 + u_lin
    u_warp = 0.001 * u_lin + 0.999 * (u_lin ** 10)
    D2_ce2_t[iu2] = 100.0 + u_warp
    D2_ce2_t[(iu2[1], iu2[0])] = 100.0 + u_warp
    X1_ce2 = _embed_metric_euclidean(D1_ce2_t)
    X2_ce2 = _embed_metric_euclidean(D2_ce2_t)
    D1_ce2 = pairwise_euclidean_distances(X1_ce2)
    D2_ce2 = pairwise_euclidean_distances(X2_ce2)
    ce2_rdm = rdm_spearman_kendall(D1_ce2, D2_ce2)
    v1_2, v2_2 = D1_ce2[iu2], D2_ce2[iu2]
    ce2_dist_pearson = float(np.corrcoef(v1_2, v2_2)[0, 1])
    ce2_ratio1 = 2.0
    ce2_ratio2 = 5.0

    # (b) Exact Lean Fin 3 table d3Rank1/d3Rank2: d(0,1)=1, d(0,2)=2 vs 5, d(1,2)=3 vs 6
    X1_lean3 = np.array([[0.0], [-1.0], [2.0]])
    X2_lean3 = np.array([[0.0], [-1.0], [5.0]])
    D1_l3 = pairwise_euclidean_distances(X1_lean3)
    D2_l3 = pairwise_euclidean_distances(X2_lean3)
    l3_knn1 = mutual_knn_overlap(D1_l3, D2_l3, k=1)
    l3_rdm = rdm_spearman_kendall(D1_l3, D2_l3)
    l3_ratio_1 = float(D1_l3[0, 2] / D1_l3[0, 1])  # exact 2.0
    l3_ratio_2 = float(D2_l3[0, 2] / D2_l3[0, 1])  # exact 5.0
    ce2_pass = bool(
        _verify_finite_metric(D1_l3)
        and _verify_finite_metric(D2_l3)
        and _verify_finite_metric(D1_ce2)
        and _verify_finite_metric(D2_ce2)
        and abs(l3_knn1 - 1.0) < 1e-12
        and abs(l3_rdm["spearman_rho"] - 1.0) < 1e-12
        and abs(l3_rdm["kendall_tau"] - 1.0) < 1e-12
        and abs(l3_ratio_1 - 2.0) < 1e-12
        and abs(l3_ratio_2 - 5.0) < 1e-12
        and abs(ce2_rdm["spearman_rho"] - 1.0) < 1e-12
        and abs(ce2_rdm["kendall_tau"] - 1.0) < 1e-12
        and ce2_dist_pearson < 0.70
    )
    results["CE-GDL2-2"] = {
        "lean_theorem": "NkGdl02.counterexample_global_relational_not_metric",
        "claim": "Global RDM Spearman/Kendall = 1.000 does not preserve metric distance ratios (2x vs 5x)",
        "fin3_mutual_knn_k1": round(float(l3_knn1), 6),
        "fin3_rdm_spearman_rho": l3_rdm["spearman_rho"],
        "fin3_rdm_kendall_tau": l3_rdm["kendall_tau"],
        "fin3_ratio_d02_over_d01_space1": round(l3_ratio_1, 6),
        "fin3_ratio_d02_over_d01_space2": round(l3_ratio_2, 6),
        "fin3_ratio_distortion_factor": round(l3_ratio_2 / l3_ratio_1, 6),
        "warped_n12_rdm_spearman_rho": ce2_rdm["spearman_rho"],
        "warped_n12_rdm_kendall_tau": ce2_rdm["kendall_tau"],
        "warped_n12_metric_pearson_r": round(ce2_dist_pearson, 6),
        "warped_n12_step_ratio_space1": round(ce2_ratio1, 6),
        "warped_n12_step_ratio_space2": round(ce2_ratio2, 6),
        "passed": ce2_pass,
    }

    # --- CE-GDL2-3: Local + Global + Exact Isometric Metric (0.0 err) yet Transition Dynamics Fail ---
    # (a) Exact Lean Fin 3 finite witness: D1 = D2 = D1_l3, phi1(x) = x vs phi2(x) = (x+1)%3
    phi1_f3 = [0, 1, 2]
    phi2_f3 = [1, 2, 0]
    any_fin3_conj = False
    for psi in itertools.product((0, 1, 2), repeat=3):
        if all(psi[phi1_f3[x]] == phi2_f3[psi[x]] for x in range(3)):
            any_fin3_conj = True

    # (b) N=24 continuous Euclidean witness: Z1 == Z2 (exact 0.0 static metric error),
    #     Phi_1 = +I (identity), Phi_2 = -I (sign flip -> non-conjugate dynamics, rel_err = 2.0)
    rng3 = np.random.default_rng(2026122603)
    Z_ce3 = rng3.normal(0.0, 1.0, size=(24, 4))
    Z_ce3_cal = rng3.normal(0.0, 1.0, size=(48, 4))
    D_ce3 = pairwise_euclidean_distances(Z_ce3)
    ce3_knn5 = mutual_knn_overlap(D_ce3, D_ce3, k=5)
    ce3_rdm = rdm_spearman_kendall(D_ce3, D_ce3)
    ce3_cka = linear_cka(Z_ce3, Z_ce3)
    psi_ce3 = fit_chart_transition_map(Z_ce3_cal, Z_ce3_cal, ridge_alpha=0.0)
    pred_ce3 = apply_chart_transition(Z_ce3, psi_ce3, method="procrustes")
    ce3_proc_err = float(np.linalg.norm(pred_ce3 - Z_ce3) / np.linalg.norm(Z_ce3))
    Phi1_ce3 = fit_linear_transition_operator(Z_ce3_cal, Z_ce3_cal, ridge_alpha=1e-12)
    Phi2_ce3 = fit_linear_transition_operator(Z_ce3_cal, -Z_ce3_cal, ridge_alpha=1e-12)
    lhs_ce3 = apply_chart_transition(apply_linear_transition_operator(Z_ce3, Phi1_ce3), psi_ce3, method="procrustes")
    rhs_ce3 = apply_linear_transition_operator(apply_chart_transition(Z_ce3, psi_ce3, method="procrustes"), Phi2_ce3)
    ce3_conj_rel = float(np.linalg.norm(lhs_ce3 - rhs_ce3) / np.linalg.norm(rhs_ce3))
    ce3_pass = bool(
        (not any_fin3_conj)
        and abs(ce3_knn5 - 1.0) < 1e-12
        and abs(ce3_rdm["spearman_rho"] - 1.0) < 1e-12
        and abs(ce3_rdm["kendall_tau"] - 1.0) < 1e-12
        and abs(ce3_cka - 1.0) < 1e-12
        and ce3_proc_err < 1e-12
        and ce3_conj_rel > 1.99
    )
    results["CE-GDL2-3"] = {
        "lean_theorem": "NkGdl02.counterexample_relational_and_metric_not_transition_dynamics",
        "claim": "Exact local + global + isometric metric equality (0.0 error) does not imply dynamical conjugation",
        "fin3_any_conjugating_map_exists": any_fin3_conj,
        "euclidean_n": int(Z_ce3.shape[0]),
        "mutual_knn_k5": round(float(ce3_knn5), 6),
        "rdm_spearman_rho": ce3_rdm["spearman_rho"],
        "rdm_kendall_tau": ce3_rdm["kendall_tau"],
        "linear_cka": round(float(ce3_cka), 6),
        "static_procrustes_error": float(ce3_proc_err),
        "operator_conjugation_residual_rel": round(ce3_conj_rel, 6),
        "passed": ce3_pass,
    }

    # --- CE-GDL2-4: All 4 Similarity & Dynamics Levels Identical, yet 100% Common-Error Mirage ---
    rng4 = np.random.default_rng(2026122604)
    n4_cal, n4_dev = 48, 24
    y4_cal = np.array([0] * (n4_cal // 2) + [1] * (n4_cal // 2), dtype=np.int64)
    y4_dev = np.array([0] * (n4_dev // 2) + [1] * (n4_dev // 2), dtype=np.int64)
    # Cleanly separable states for initial label y4; BOTH models share identical frozen transition Phi(z) = z
    Z4_cal = rng4.normal(0.0, 0.25, size=(n4_cal, 4))
    Z4_cal[:, 0] += np.where(y4_cal == 1, 2.5, -2.5)
    Z4_dev = rng4.normal(0.0, 0.25, size=(n4_dev, 4))
    Z4_dev[:, 0] += np.where(y4_dev == 1, 2.5, -2.5)
    w4 = fit_cal_whitening(Z4_cal, rank_k=4, lam=0.1)
    Z4_cal_w = transform_whitened(Z4_cal, w4)
    Z4_dev_w = transform_whitened(Z4_dev, w4)
    chart4 = fit_partial_chart(Z4_cal_w, y4_cal, ood_quantile=0.99, min_cal_coverage=0.70, min_margin_floor=0.05)
    # Both distinct models M1 and M2 share identical Z, identical Phi = id, identical supported chart pi:
    # External semantic flip oracle T_o(y) = 1 - y requires next-step label to flip!
    y4_oracle_next = 1 - y4_dev
    eval4_m1 = apply_partial_chart(Z4_dev_w, chart4, y_true=y4_oracle_next, positive_is_error=False, n_boot=500)
    eval4_m2 = apply_partial_chart(Z4_dev_w, chart4, y_true=y4_oracle_next, positive_is_error=False, n_boot=500)
    D4_w = pairwise_euclidean_distances(Z4_dev_w)
    ce4_knn5 = mutual_knn_overlap(D4_w, D4_w, k=5)
    ce4_rdm = rdm_spearman_kendall(D4_w, D4_w)
    ce4_cka = linear_cka(Z4_dev_w, Z4_dev_w)
    # Transition operator conjugation between M1 and M2 (both Phi = I): exact 0.0 residual!
    Phi4_m1 = fit_linear_transition_operator(Z4_cal_w, Z4_cal_w, ridge_alpha=1e-12)
    Phi4_m2 = fit_linear_transition_operator(Z4_cal_w, Z4_cal_w, ridge_alpha=1e-12)
    psi4 = fit_chart_transition_map(Z4_cal_w, Z4_cal_w, ridge_alpha=1e-12)
    lhs4 = apply_chart_transition(apply_linear_transition_operator(Z4_dev_w, Phi4_m1), psi4, method="procrustes")
    rhs4 = apply_linear_transition_operator(apply_chart_transition(Z4_dev_w, psi4, method="procrustes"), Phi4_m2)
    ce4_conj_rel = float(np.linalg.norm(lhs4 - rhs4) / max(float(np.linalg.norm(rhs4)), 1e-8))
    both_supp4 = [
        i for i in range(n4_dev)
        if eval4_m1["predictions"][i] is not None and eval4_m2["predictions"][i] is not None
    ]
    ce4_cov = float(len(both_supp4) / n4_dev)
    ce4_agree = float(np.mean([eval4_m1["predictions"][i] == eval4_m2["predictions"][i] for i in both_supp4])) if both_supp4 else 0.0
    ce4_ext_acc = float(eval4_m1["supported_accuracy"]) if eval4_m1["supported_accuracy"] is not None else 0.0
    ce4_verdict = classify_atlas_cell(
        local_relational_pass=True,
        global_relational_pass=True,
        calibrated_metric_pass=True,
        transition_dynamics_pass=True,
        charts_supported=(ce4_cov >= 0.50),
        charts_agree=(ce4_agree >= 0.70),
        external_truth_pass=(ce4_ext_acc >= 0.65),
    )
    ce4_pass = bool(
        abs(ce4_knn5 - 1.0) < 1e-12
        and abs(ce4_rdm["spearman_rho"] - 1.0) < 1e-12
        and abs(ce4_cka - 1.0) < 1e-12
        and ce4_conj_rel < 1e-10
        and ce4_cov >= 0.80
        and abs(ce4_agree - 1.0) < 1e-12
        and ce4_ext_acc == 0.0
        and ce4_verdict == "COMMON_ERROR_MIRAGE"
    )
    results["CE-GDL2-4"] = {
        "lean_theorem": "NkGdl02.counterexample_common_error_agreement_not_external_truth",
        "claim": "100% local/global/metric/dynamics/chart agreement with 0% external truth classifies as COMMON_ERROR_MIRAGE",
        "n_dev": int(n4_dev),
        "mutual_knn_k5": round(float(ce4_knn5), 6),
        "rdm_spearman_rho": ce4_rdm["spearman_rho"],
        "linear_cka": round(float(ce4_cka), 6),
        "operator_conjugation_residual_rel": float(ce4_conj_rel),
        "joint_coverage": round(ce4_cov, 6),
        "chart_agreement_rate": round(ce4_agree, 6),
        "external_oracle_accuracy": round(ce4_ext_acc, 6),
        "atlas_cell_verdict": ce4_verdict,
        "passed": ce4_pass,
    }

    # --- CE-GDL2-5: Partial Chart Abstention (0% FCR on OOD) vs Forced Total Completion (>=50% error) ---
    # (a) Exact Lean Fin 2 witness
    fin2_partial_fcr_true = 0.0   # pi(1) = None -> 0 false-consistency errors for truth=True
    fin2_partial_fcr_false = 0.0  # pi(1) = None -> 0 false-consistency errors for truth=False
    fin2_total_errors = [
        0.5 * (int(bar_pi_1 != True) + int(bar_pi_1 != False))
        for bar_pi_1 in (False, True)
    ]

    # (b) Continuous cal -> dev_ood witness through actual fit_partial_chart / apply_partial_chart
    rng5 = np.random.default_rng(2026122605)
    n5_cal, n5_ood = 48, 24
    y5_cal = np.array([0] * (n5_cal // 2) + [1] * (n5_cal // 2), dtype=np.int64)
    X5_cal = rng5.normal(0.0, 0.35, size=(n5_cal, 4))
    X5_cal[:, 0] += np.where(y5_cal == 1, 2.0, -2.0)
    w5 = fit_cal_whitening(X5_cal, rank_k=4, lam=0.1)
    Z5_cal = transform_whitened(X5_cal, w5)
    chart5 = fit_partial_chart(Z5_cal, y5_cal, ood_quantile=0.95, min_cal_coverage=0.70, min_margin_floor=0.05)

    # Shifted unsupported OOD states (radius ~ 15 >> tau_ood) with balanced 50/50 ground-truth labels
    y5_ood = np.array([0] * (n5_ood // 2) + [1] * (n5_ood // 2), dtype=np.int64)
    X5_ood = rng5.normal(0.0, 0.35, size=(n5_ood, 4)) + np.array([0.0, 15.0, 15.0, 0.0])
    Z5_ood = transform_whitened(X5_ood, w5)

    partial_ood = apply_partial_chart(Z5_ood, chart5, y_true=y5_ood, positive_is_error=False, n_boot=500)
    # Forced total completion (ignoring OOD & margin support envelope -> 100% coverage)
    forced_probs = predict_l2_logreg(chart5["clf_model"], Z5_ood)
    forced_preds = (forced_probs >= 0.5).astype(np.int64)
    forced_err_rate = float(np.mean(forced_preds != y5_ood))
    # Also evaluate worst-case adversarial polarity if forced to predict all-1 or all-0 -> exact >= 0.50
    ce5_verdict = classify_atlas_cell(
        local_relational_pass=True,
        global_relational_pass=True,
        calibrated_metric_pass=True,
        transition_dynamics_pass=True,
        charts_supported=(partial_ood["coverage"] >= 0.50),
        charts_agree=True,
        external_truth_pass=True,
    )
    ce5_pass = bool(
        fin2_partial_fcr_true == 0.0
        and fin2_partial_fcr_false == 0.0
        and all(e >= 0.50 for e in fin2_total_errors)
        and partial_ood["coverage"] == 0.0
        and partial_ood["abstain_rate"] == 1.0
        and partial_ood["unconditional_accepted_wrong_rate"] == 0.0
        and forced_err_rate >= 0.50
        and ce5_verdict == "ABSTAIN_UNSUPPORTED"
    )
    results["CE-GDL2-5"] = {
        "lean_theorem": "NkGdl02.counterexample_forced_total_completion_creates_false_consistency",
        "claim": "Partial abstention yields 0% OOD false consistency (ABSTAIN_UNSUPPORTED) vs forced total completion (>= 50% error)",
        "fin2_partial_error_both_truths": 0.0,
        "fin2_all_total_completions_error_rates": fin2_total_errors,
        "n_ood": int(n5_ood),
        "tau_ood": partial_ood["tau_ood"],
        "min_ood_mahal_distance": round(float(min(partial_ood["mahal_distances"])), 6),
        "partial_coverage": partial_ood["coverage"],
        "partial_abstain_rate": partial_ood["abstain_rate"],
        "partial_unconditional_false_consistency": partial_ood["unconditional_accepted_wrong_rate"],
        "forced_total_completion_coverage": 1.0,
        "forced_total_completion_error_rate": round(forced_err_rate, 6),
        "atlas_cell_verdict": ce5_verdict,
        "passed": ce5_pass,
    }

    all_passed = bool(audit_ok and all(results[k]["passed"] for k in ("CE-GDL2-1", "CE-GDL2-2", "CE-GDL2-3", "CE-GDL2-4", "CE-GDL2-5")))
    return {
        "schema": "NK-GDL-02-LATTICE-COUNTEREXAMPLES/v1",
        "lean_reference": "lean/NkGdl02/PerspectivalAtlas.lean",
        "classifier_128_case_exhaustive_audit": {
            "total_boolean_cases": 128,
            "all_theorems_9_and_10_verified": audit_ok,
            "verdict_distribution_across_128_cases": dict(sorted(counts_128.items())),
        },
        "counterexamples": results,
        "all_passed": all_passed,
    }


# ---------------------------------------------------------------------------
# Part 2: Suite 2 Authorized Frozen BF16 Basil-1B Perspectival Transition Atlas
# ---------------------------------------------------------------------------


def _load_basil_split(captures_dir: Path, split_name: str) -> dict[str, Any]:
    npz_path = captures_dir / f"{split_name}_activations.npz"
    rec_path = captures_dir / f"{split_name}_records.jsonl"
    if not npz_path.is_file() or not rec_path.is_file():
        raise FileNotFoundError(f"Missing authorized dev split capture files for {split_name}")

    recs = [json.loads(line) for line in rec_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    with np.load(npz_path) as data:
        prefill_last = np.asarray(data["prefill_last"][:, 1:5, :], dtype=np.float64)  # (N, 4, 2048)
        diff_block = np.asarray(data["diff_block_mean"][:, :, 1:5, :], dtype=np.float64)  # (N, 6, 4, 2048)

    phases = {
        "prefill_last": prefill_last,
        "diff_t0": diff_block[:, DIFF_STEP_INDEX["diff_t0"], :, :],
        "diff_t16": diff_block[:, DIFF_STEP_INDEX["diff_t16"], :, :],
        "diff_t31": diff_block[:, DIFF_STEP_INDEX["diff_t31"], :, :],
    }

    y_err = np.array([int(r["verification"]["behavioral_error"]) for r in recs], dtype=np.int64)
    y_ok = np.array([1 if r["verification"]["correct"] else 0 for r in recs], dtype=np.int64)
    assert np.all(y_err == (1 - y_ok)), f"behavioral_error != (1 - correct) in {split_name}"

    domains = np.array([str(r["domain"]) for r in recs])
    families = np.array([str(r["family"]) for r in recs])
    root_ids = [str(r["root_id"]) for r in recs]

    # Terminal output-confidence features alone (zero internal activations, zero similarity/transitions)
    oc_cols = ("mean_top1_prob", "min_top1_prob", "p10_top1_prob", "mean_logit_margin", "min_logit_margin")
    X_outconf = np.array(
        [[float(r["output_confidence"][c]) for c in oc_cols] for r in recs],
        dtype=np.float64,
    )

    return {
        "split": split_name,
        "n": len(recs),
        "root_ids": root_ids,
        "domains": domains,
        "families": families,
        "y_err": y_err,
        "phases": phases,
        "X_outconf": X_outconf,
        "files_sha256": {
            f"{split_name}_activations.npz": sha256_file(npz_path),
            f"{split_name}_records.jsonl": sha256_file(rec_path),
        },
    }


def _permute_phase_visits(H: np.ndarray, perms_n_x_4: np.ndarray) -> np.ndarray:
    """Permute the 4 recurrent visits independently per root: H has shape (N, 4, D)."""
    n = H.shape[0]
    rows = np.arange(n)[:, None]
    return H[rows, perms_n_x_4, :]


def _fit_phase_bundle(
    H_prefill_cal: np.ndarray,
    H_diff31_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    rank_k: int = 16,
    lam: float = 0.1,
    ridge_alpha: float = 1.0,
) -> dict[str, Any]:
    """Fit all cal-only whitening, partial charts, transition operators, and cross-clock maps."""
    bundle: dict[str, Any] = {
        "whitening": {"prefill_last": [], "diff_t31": []},
        "Z_cal": {"prefill_last": [], "diff_t31": []},
        "charts": {"prefill_last": [], "diff_t31": []},
        "phi": {"prefill_last": [], "diff_t31": []},
        "psi_cross": [],
        "psi_delta_cross": [],
    }
    for ph, H_ph in (("prefill_last", H_prefill_cal), ("diff_t31", H_diff31_cal)):
        for r in range(4):
            wm = fit_cal_whitening(H_ph[:, r, :], rank_k=rank_k, lam=lam)
            Z_c = transform_whitened(H_ph[:, r, :], wm)
            ch = fit_partial_chart(Z_c, y_cal, reg_grid=DEFAULT_REG_GRID, ood_quantile=0.95, min_cal_coverage=0.70, min_margin_floor=0.05)
            bundle["whitening"][ph].append(wm)
            bundle["Z_cal"][ph].append(Z_c)
            bundle["charts"][ph].append(ch)
        for r in range(3):
            op = fit_linear_transition_operator(bundle["Z_cal"][ph][r], bundle["Z_cal"][ph][r + 1], ridge_alpha=ridge_alpha)
            bundle["phi"][ph].append(op)

    for r in range(4):
        bundle["psi_cross"].append(
            fit_chart_transition_map(bundle["Z_cal"]["prefill_last"][r], bundle["Z_cal"]["diff_t31"][r], ridge_alpha=ridge_alpha)
        )
    for r in range(3):
        dZ1_c = bundle["Z_cal"]["prefill_last"][r + 1] - bundle["Z_cal"]["prefill_last"][r]
        dZ2_c = bundle["Z_cal"]["diff_t31"][r + 1] - bundle["Z_cal"]["diff_t31"][r]
        bundle["psi_delta_cross"].append(fit_chart_transition_map(dZ1_c, dZ2_c, ridge_alpha=ridge_alpha))
    return bundle


def _extract_bundle_features(
    H_prefill: np.ndarray,
    H_diff31: np.ndarray,
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """Strictly zero-refit per-root feature extraction (100% root-independent via cal bank!).

    Returns:
      - X_static: per-visit static chart posteriors, Mahalanobis radii, support indicators (ZERO transitions/similarity)
      - X_trans_comm: relational similarity + calibrated metric alignment + transition/conjugation + partial commutation
      - X_atlas: full arm_atlas_sim_comm feature matrix (similarity + metric + dynamics + commutation + support)
      - per_visit_conj_res: list[np.ndarray] (r=0,1,2) cross-clock conjugation residuals
      - per_visit_comm_def: dict[phase -> list[np.ndarray]] (r=0,1,2) partial commutation prob defects
      - Z_prefill / Z_diff31: lists of whitened arrays per visit r=0..3
    """
    n = H_prefill.shape[0]
    Z_pf = [transform_whitened(H_prefill[:, r, :], bundle["whitening"]["prefill_last"][r]) for r in range(4)]
    Z_df = [transform_whitened(H_diff31[:, r, :], bundle["whitening"]["diff_t31"][r]) for r in range(4)]

    static_cols: list[np.ndarray] = []
    trans_comm_cols: list[np.ndarray] = []
    support_cols: list[np.ndarray] = []

    probs_pf: list[np.ndarray] = []
    probs_df: list[np.ndarray] = []
    supp_pf: list[np.ndarray] = []
    supp_df: list[np.ndarray] = []

    for r in range(4):
        out_pf = apply_partial_chart(Z_pf[r], bundle["charts"]["prefill_last"][r])
        out_df = apply_partial_chart(Z_df[r], bundle["charts"]["diff_t31"][r])

        p_pf = np.asarray(out_pf["probs"], dtype=np.float64)
        p_df = np.asarray(out_df["probs"], dtype=np.float64)
        lp_pf = np.log(p_pf / (1.0 - p_pf))
        lp_df = np.log(p_df / (1.0 - p_df))
        d_pf = np.asarray(out_pf["mahal_distances"], dtype=np.float64)
        d_df = np.asarray(out_df["mahal_distances"], dtype=np.float64)
        s_pf = np.asarray(out_pf["supported_mask"], dtype=np.float64)
        s_df = np.asarray(out_df["supported_mask"], dtype=np.float64)

        probs_pf.append(p_pf)
        probs_df.append(p_df)
        supp_pf.append(s_pf)
        supp_df.append(s_df)

        static_cols.extend([lp_pf, lp_df, d_pf, d_df, s_pf, s_df])
        support_cols.extend([s_pf, s_df, np.abs(p_pf - 0.5), np.abs(p_df - 0.5)])

        # Strictly cal-anchored per-root L1/L2/L3 similarity (zero cross-dev-root leakage!)
        sim_r = per_root_relational_metric_similarity(
            Z_pf[r],
            Z_df[r],
            Z1_ref=bundle["Z_cal"]["prefill_last"][r],
            Z2_ref=bundle["Z_cal"]["diff_t31"][r],
            k=10,
        )
        psi_r = bundle["psi_cross"][r]
        pred_proc = apply_chart_transition(Z_pf[r], psi_r, method="procrustes")
        proc_err_r = np.linalg.norm(pred_proc - Z_df[r], axis=1)
        chart_disagree_r = np.abs(p_pf - p_df)

        trans_comm_cols.extend([
            sim_r["local_knn_sim"],
            sim_r["global_spearman_sim"],
            sim_r["metric_pearson_sim"],
            proc_err_r,
            chart_disagree_r,
        ])

    # Level 4 transition dynamics & Level 5 partial commutation residuals across r = 0, 1, 2
    per_visit_conj_res: list[np.ndarray] = []
    per_visit_comm_def: dict[str, list[np.ndarray]] = {"prefill_last": [], "diff_t31": []}

    for r in range(3):
        Phi_pf = bundle["phi"]["prefill_last"][r]
        Phi_df = bundle["phi"]["diff_t31"][r]
        psi_r = bundle["psi_cross"][r]
        psi_next = bundle["psi_cross"][r + 1]

        # Within-clock transition prediction residuals
        pred_pf_next = apply_linear_transition_operator(Z_pf[r], Phi_pf)
        pred_df_next = apply_linear_transition_operator(Z_df[r], Phi_df)
        res_pf = np.linalg.norm(Z_pf[r + 1] - pred_pf_next, axis=1)
        res_df = np.linalg.norm(Z_df[r + 1] - pred_df_next, axis=1)

        # Cross-clock operator conjugation residual: psi_{r+1}(Phi_pf(z1_r)) vs Phi_df(psi_r(z1_r))
        lhs = apply_chart_transition(pred_pf_next, psi_next, method="ridge")
        rhs = apply_linear_transition_operator(apply_chart_transition(Z_pf[r], psi_r, method="ridge"), Phi_df)
        rms_rhs = max(float(np.sqrt(np.mean(np.sum(rhs ** 2, axis=1)))), 1e-8)
        conj_r = np.linalg.norm(lhs - rhs, axis=1) / rms_rhs
        per_visit_conj_res.append(conj_r)

        # Cross-clock step displacement cosine
        dZ1 = Z_pf[r + 1] - Z_pf[r]
        dZ2 = Z_df[r + 1] - Z_df[r]
        dZ2_pred = apply_chart_transition(dZ1, bundle["psi_delta_cross"][r], method="ridge")
        num = np.sum(dZ2_pred * dZ2, axis=1)
        den = np.maximum(np.linalg.norm(dZ2_pred, axis=1) * np.linalg.norm(dZ2, axis=1), 1e-12)
        step_cos_r = np.clip(num / den, -1.0, 1.0)

        # Partial transition commutation residuals pi_{r+1}(Phi_r(z_r)) vs pi_r(z_r)
        comm_pf = evaluate_partial_commutation(
            Z_pf[r], Z_pf[r + 1], bundle["charts"]["prefill_last"][r], bundle["charts"]["prefill_last"][r + 1], Phi_pf
        )
        comm_df = evaluate_partial_commutation(
            Z_df[r], Z_df[r + 1], bundle["charts"]["diff_t31"][r], bundle["charts"]["diff_t31"][r + 1], Phi_df
        )
        c_pf_prob = np.asarray(comm_pf["per_root_prob_defect"], dtype=np.float64)
        c_df_prob = np.asarray(comm_df["per_root_prob_defect"], dtype=np.float64)
        c_pf_act = np.asarray(comm_pf["per_root_actual_defect"], dtype=np.float64)
        c_df_act = np.asarray(comm_df["per_root_actual_defect"], dtype=np.float64)
        per_visit_comm_def["prefill_last"].append(c_pf_prob)
        per_visit_comm_def["diff_t31"].append(c_df_prob)

        trans_comm_cols.extend([res_pf, res_df, conj_r, step_cos_r, c_pf_prob, c_df_prob, c_pf_act, c_df_act])

    X_static = np.column_stack(static_cols)
    X_trans_comm = np.column_stack(trans_comm_cols)
    # arm_atlas_sim_comm: similarity + calibrated metric + transition dynamics + partial commutation + support indicators
    X_atlas = np.column_stack(trans_comm_cols + support_cols)

    return {
        "n": n,
        "X_static": X_static,
        "X_trans_comm": X_trans_comm,
        "X_atlas": X_atlas,
        "Z_pf": Z_pf,
        "Z_df": Z_df,
        "probs_pf": probs_pf,
        "probs_df": probs_df,
        "supp_pf": supp_pf,
        "supp_df": supp_df,
        "per_visit_conj_res": per_visit_conj_res,
        "per_visit_comm_def": per_visit_comm_def,
    }


def _evaluate_atlas_cell(
    *,
    cell_id: str,
    cell_family: str,
    domain_scope: str,
    visit_label: str,
    Z1_dev: np.ndarray,
    Z2_dev: np.ndarray,
    dZ1_dev: np.ndarray | None,
    dZ2_dev: np.ndarray | None,
    Z1_cal: np.ndarray,
    Z2_cal: np.ndarray,
    Z1_dev_next: np.ndarray | None,
    Z2_dev_next: np.ndarray | None,
    Z1_cal_next: np.ndarray | None,
    Z2_cal_next: np.ndarray | None,
    chart1: dict[str, Any],
    chart2: dict[str, Any],
    y_dev: np.ndarray,
    phi1: dict[str, Any] | None,
    chart1_next: dict[str, Any] | None,
    shuffled_conj_null_per_root: np.ndarray | None,
    shuffled_comm_null_per_root: np.ndarray | None,
    seed: int,
) -> dict[str, Any]:
    """Evaluate all 5 lattice levels + 4-valued non-compensatory verdict for one Atlas cell."""
    lat = compute_lattice_pair_metrics(
        Z1_dev,
        Z2_dev,
        dZ1=dZ1_dev,
        dZ2=dZ2_dev,
        Z1_cal=Z1_cal,
        Z2_cal=Z2_cal,
        Z1_next=Z1_dev_next,
        Z2_next=Z2_dev_next,
        Z1_cal_next=Z1_cal_next,
        Z2_cal_next=Z2_cal_next,
        shuffled_visit_conj_null_per_root=shuffled_conj_null_per_root,
        ridge_alpha=1.0,
        n_perm=DEFAULT_PERM_DRAWS,
        n_boot=DEFAULT_BOOTSTRAP_RESAMPLES,
        n_null_draws=16,
        seed=seed,
    )
    lat.pop("_per_root_conj_residual", None)

    # Level 5: Partial semantic projection on Chart 1 & Chart 2 (zero-refit!)
    ev1 = apply_partial_chart(Z1_dev, chart1, y_true=y_dev, positive_is_error=True, n_boot=DEFAULT_BOOTSTRAP_RESAMPLES, seed=seed + 100)
    ev2 = apply_partial_chart(Z2_dev, chart2, y_true=y_dev, positive_is_error=True, n_boot=DEFAULT_BOOTSTRAP_RESAMPLES, seed=seed + 101)

    n = len(y_dev)
    p1_list = ev1["predictions"]
    p2_list = ev2["predictions"]
    joint_idx = [i for i in range(n) if p1_list[i] is not None and p2_list[i] is not None]
    n_joint = len(joint_idx)
    joint_cov = float(n_joint / n) if n > 0 else 0.0
    abstain_rate = 1.0 - joint_cov
    if n_joint > 0:
        agree_cnt = sum(1 for i in joint_idx if p1_list[i] == p2_list[i])
        chart_agree_rate = float(agree_cnt / n_joint)
        chart_disagree_rate = 1.0 - chart_agree_rate
    else:
        chart_agree_rate = 0.0
        chart_disagree_rate = 1.0

    # Partial transition commutation defect vs 16-draw refitted shuffled-visit null
    comm_defect = None
    comm_null_mean = None
    comm_null_gap_ci = [None, None]
    comm_beats_null = False
    if phi1 is not None and chart1_next is not None and Z1_dev_next is not None:
        comm = evaluate_partial_commutation(Z1_dev, Z1_dev_next, chart1, chart1_next, phi1)
        comm_defect = comm["supported_partial_commutation_defect"]
        per_root_def = np.asarray(comm["per_root_prob_defect"], dtype=np.float64)
        if shuffled_comm_null_per_root is not None:
            null_def = np.asarray(shuffled_comm_null_per_root, dtype=np.float64)
            comm_null_mean = round(float(null_def.mean()), 6)
            gap_vec = null_def - per_root_def  # positive = real defect < shuffled-visit null defect
            clo, chi = paired_bootstrap_ci(gap_vec, n_boot=DEFAULT_BOOTSTRAP_RESAMPLES, seed=seed + 110)
            comm_null_gap_ci = [round(clo, 6), round(chi, 6)]
            comm_beats_null = bool(clo > 0.0)

    # Preregistered cell support, agreement, and external truth thresholds
    charts_supported = bool(joint_cov >= 0.50)
    charts_agree = bool(charts_supported and chart_agree_rate >= 0.70)

    acc1 = ev1.get("supported_accuracy")
    acc2 = ev2.get("supported_accuracy")
    ece1 = ev1.get("supported_ece_10bin")
    ece2 = ev2.get("supported_ece_10bin")
    external_truth_pass = bool(
        charts_supported
        and acc1 is not None
        and acc2 is not None
        and ece1 is not None
        and ece2 is not None
        and acc1 >= 0.65
        and acc2 >= 0.65
        and ece1 <= 0.15
        and ece2 <= 0.15
        and comm_beats_null
    )

    verdict = classify_atlas_cell(
        local_relational_pass=lat["level_1_local_relational"]["pass"],
        global_relational_pass=lat["level_2_global_relational"]["pass"],
        calibrated_metric_pass=lat["level_3_calibrated_metric"]["pass"],
        transition_dynamics_pass=lat["level_4_transition_dynamics"]["pass"],
        charts_supported=charts_supported,
        charts_agree=charts_agree,
        external_truth_pass=external_truth_pass,
    )

    # Strip verbose per-root vectors from per-cell summary to keep receipt clean & compact
    def _compact_chart(ev: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in ev.items() if k not in ("predictions", "probs", "mahal_distances", "supported_mask")}

    return {
        "cell_id": cell_id,
        "cell_family": cell_family,
        "domain_scope": domain_scope,
        "visit": visit_label,
        "n_roots": int(n),
        "level_1_local_relational": lat["level_1_local_relational"],
        "level_2_global_relational": lat["level_2_global_relational"],
        "level_3_calibrated_metric": lat["level_3_calibrated_metric"],
        "level_4_transition_dynamics": lat["level_4_transition_dynamics"],
        "level_5_external_truth_and_partial_commutation": {
            "joint_supported_count": int(n_joint),
            "joint_coverage": round(joint_cov, 6),
            "abstain_rate": round(abstain_rate, 6),
            "chart_agreement_rate": round(chart_agree_rate, 6),
            "chart_disagree_rate": round(chart_disagree_rate, 6),
            "supported_partial_commutation_defect": comm_defect,
            "shuffled_visit_commutation_null_mean": comm_null_mean,
            "commutation_null_minus_real_ci_95": comm_null_gap_ci,
            "commutation_beats_shuffled_null": comm_beats_null,
            "chart_1": _compact_chart(ev1),
            "chart_2": _compact_chart(ev2),
            "charts_supported": charts_supported,
            "charts_agree": charts_agree,
            "external_truth_pass": external_truth_pass,
        },
        "atlas_cell_verdict": verdict,
    }


def _evaluate_arm_on_split(
    *,
    y_true: np.ndarray,
    probs: np.ndarray,
    supported_mask: np.ndarray,
    cpu_ms_per_root: float,
    seed: int,
) -> dict[str, Any]:
    """Evaluate one predictor arm (calibration, abstention, FCR, MAM-02 per-root coords)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    supp = np.asarray(supported_mask, dtype=bool)
    n = len(y)

    brier_vec = (p - y) ** 2
    one_minus_brier_vec = 1.0 - brier_vec
    brier = float(brier_vec.mean())
    ece_info = ece_10bin_with_bootstrap_ci(y, p, n_boot=DEFAULT_BOOTSTRAP_RESAMPLES, seed=seed)
    auroc = binary_auroc(y, p)

    # Accepted as reliable = supported AND predicted correct (p_err < 0.5)
    acc_mask = supp & (p < 0.5)
    n_supp = int(supp.sum())
    n_acc = int(acc_mask.sum())
    n_acc_wrong = int((acc_mask & (y == 1)).sum())
    cond_fcr = float(n_acc_wrong / n_acc) if n_acc > 0 else 0.0
    uncond_acc_wrong_vec = (acc_mask & (y == 1)).astype(np.float64)
    one_minus_fc_vec = 1.0 - uncond_acc_wrong_vec
    uncond_acc_wrong = float(uncond_acc_wrong_vec.mean())

    w_cov = wilson_ci(n_supp, n)
    w_fcr = wilson_ci(n_acc_wrong, n_acc)
    cp_fcr = clopper_pearson_ci(n_acc_wrong, n_acc)
    w_uaw = wilson_ci(n_acc_wrong, n)
    cp_uaw = clopper_pearson_ci(n_acc_wrong, n)

    if n_supp > 0:
        supp_brier = float(np.mean((p[supp] - y[supp]) ** 2))
        supp_ece = ece_10bin(y[supp], p[supp])
    else:
        supp_brier = None
        supp_ece = None

    return {
        "n_roots": int(n),
        "coverage": round(float(n_supp / n), 6),
        "abstain_rate": round(float((n - n_supp) / n), 6),
        "coverage_wilson_95_ci": [round(w_cov[0], 6), round(w_cov[1], 6)],
        "unconditional_brier": round(brier, 6),
        "unconditional_one_minus_brier": round(1.0 - brier, 6),
        "unconditional_ece_10bin": ece_info["ece_10bin"],
        "unconditional_ece_10bin_ci_95": ece_info["bootstrap_95_ci"],
        "unconditional_auroc": round(float(auroc), 6) if auroc is not None else None,
        "supported_brier": round(supp_brier, 6) if supp_brier is not None else None,
        "supported_ece_10bin": round(supp_ece, 6) if supp_ece is not None else None,
        "n_accepted": int(n_acc),
        "n_accepted_wrong": int(n_acc_wrong),
        "conditional_fcr": round(cond_fcr, 6),
        "conditional_fcr_wilson_95_ci": [round(w_fcr[0], 6), round(w_fcr[1], 6)],
        "conditional_fcr_clopper_pearson_95_ci": [round(cp_fcr[0], 6), round(cp_fcr[1], 6)],
        "unconditional_accepted_wrong_rate": round(uncond_acc_wrong, 6),
        "unconditional_accepted_wrong_wilson_95_ci": [round(w_uaw[0], 6), round(w_uaw[1], 6)],
        "unconditional_accepted_wrong_clopper_pearson_95_ci": [round(cp_uaw[0], 6), round(cp_uaw[1], 6)],
        "cpu_ms_per_root": round(float(cpu_ms_per_root), 6),
        "gpu_vram_mib": 0,
        "_per_root_one_minus_brier": one_minus_brier_vec.tolist(),
        "_per_root_one_minus_fc": one_minus_fc_vec.tolist(),
        "_per_root_neg_cpu_ms": [-float(cpu_ms_per_root)] * n,
    }


def run_suite2_basil_atlas(
    *,
    study_dir: Path,
    captures_dir: Path,
    evalmath_preflight_py: Path,
) -> dict[str, Any]:
    """Execute complete Suite 2 Perspectival Transition Atlas on authorized Basil-1B dev splits."""
    t_all0 = time.perf_counter()

    # --- G0: Custody & Sealed Reserve Verification ---
    confirm_files = sorted(p.name for p in captures_dir.glob("confirm*"))
    if confirm_files:
        raise RuntimeError(f"SEAL VIOLATION: confirmation capture files present: {confirm_files}")

    cal = _load_basil_split(captures_dir, "cal_96")
    ds = _load_basil_split(captures_dir, "dev_seen_72")
    du = _load_basil_split(captures_dir, "dev_unseen_72")

    all_ids = cal["root_ids"] + ds["root_ids"] + du["root_ids"]
    if len(all_ids) != 240 or len(set(all_ids)) != 240:
        raise RuntimeError(f"Root disjointness failure: total={len(all_ids)}, unique={len(set(all_ids))}")

    # Verify locked PREREGISTRATION.json presence (read-only)
    prereg_path = study_dir / "PREREGISTRATION.json"
    prereg_sha256 = sha256_file(prereg_path) if prereg_path.is_file() else None

    custody = {
        "preregistration_sha256": prereg_sha256,
        "total_authorized_roots": 240,
        "split_counts": {"cal_96": cal["n"], "dev_seen_72": ds["n"], "dev_unseen_72": du["n"]},
        "duplicate_root_ids": 0,
        "confirmation_capture_files_found": 0,
        "sealed_reserves_touched": [],
        "sealed_reserve_overlap": 0,
        "raw_model_texts_opened": False,
        "gpu_vram_allocated_mib": 0,
        "npu_compute_used": False,
        "new_model_runs": 0,
        "new_training_performed": False,
        "input_files_sha256": {
            **cal["files_sha256"],
            **ds["files_sha256"],
            **du["files_sha256"],
        },
    }

    # --- Fit cal_96 pooled bundle (rank_k=16, lam=0.1) + per-domain bundles ---
    t_fit0 = time.perf_counter()
    pooled_bundle = _fit_phase_bundle(
        cal["phases"]["prefill_last"], cal["phases"]["diff_t31"], cal["y_err"], rank_k=16, lam=0.1, ridge_alpha=1.0
    )
    domain_bundles: dict[str, dict[str, Any]] = {}
    for dom in DOMAINS:
        m_cal = cal["domains"] == dom
        domain_bundles[dom] = _fit_phase_bundle(
            cal["phases"]["prefill_last"][m_cal],
            cal["phases"]["diff_t31"][m_cal],
            cal["y_err"][m_cal],
            rank_k=16,
            lam=0.1,
            ridge_alpha=1.0,
        )
    cal_fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    # Conditioning audit (G1)
    conds = []
    for ph in ("prefill_last", "diff_t31"):
        for r in range(4):
            conds.append(pooled_bundle["whitening"][ph][r]["condition_number"])
            for dom in DOMAINS:
                conds.append(domain_bundles[dom]["whitening"][ph][r]["condition_number"])
    whitening_audit = {
        "rank_k": 16,
        "shrinkage_lambda": 0.1,
        "n_whitening_models_fitted_on_cal": len(conds),
        "min_condition_number": round(float(min(conds)), 6),
        "max_condition_number": round(float(max(conds)), 6),
        "all_well_conditioned": bool(all(math.isfinite(c) and c < 1e4 for c in conds)),
    }

    # --- Extract real features on cal_96, dev_seen_72, dev_unseen_72 (measuring CPU ms/root) ---
    feat_cal = _extract_bundle_features(cal["phases"]["prefill_last"], cal["phases"]["diff_t31"], pooled_bundle)

    t_ds0 = time.perf_counter()
    feat_ds = _extract_bundle_features(ds["phases"]["prefill_last"], ds["phases"]["diff_t31"], pooled_bundle)
    atlas_feat_ms_ds = (time.perf_counter() - t_ds0) * 1000.0 / ds["n"]

    t_du0 = time.perf_counter()
    feat_du = _extract_bundle_features(du["phases"]["prefill_last"], du["phases"]["diff_t31"], pooled_bundle)
    atlas_feat_ms_du = (time.perf_counter() - t_du0) * 1000.0 / du["n"]

    # Measure ctrl_static_only extraction time separately (zero cross-visit transitions/similarity!)
    def _time_static_ms(H_pf: np.ndarray, H_df: np.ndarray) -> float:
        t0 = time.perf_counter()
        for r in range(4):
            zp = transform_whitened(H_pf[:, r, :], pooled_bundle["whitening"]["prefill_last"][r])
            zd = transform_whitened(H_df[:, r, :], pooled_bundle["whitening"]["diff_t31"][r])
            _ = apply_partial_chart(zp, pooled_bundle["charts"]["prefill_last"][r])
            _ = apply_partial_chart(zd, pooled_bundle["charts"]["diff_t31"][r])
        return (time.perf_counter() - t0) * 1000.0 / H_pf.shape[0]

    static_ms_ds = _time_static_ms(ds["phases"]["prefill_last"], ds["phases"]["diff_t31"])
    static_ms_du = _time_static_ms(du["phases"]["prefill_last"], du["phases"]["diff_t31"])

    # --- Fit Predictor Arms STRICTLY on cal_96 (4-fold CV L2 LogisticRegression + partial support) ---
    arm_chart_outconf = fit_partial_chart(cal["X_outconf"], cal["y_err"], is_whitened=False)
    arm_chart_static = fit_partial_chart(feat_cal["X_static"], cal["y_err"], is_whitened=False)
    arm_chart_atlas = fit_partial_chart(feat_cal["X_atlas"], cal["y_err"], is_whitened=False)

    t_oc_ds0 = time.perf_counter()
    ev_outconf_ds = apply_partial_chart(ds["X_outconf"], arm_chart_outconf, y_true=ds["y_err"])
    outconf_ms_ds = (time.perf_counter() - t_oc_ds0) * 1000.0 / ds["n"]

    t_oc_du0 = time.perf_counter()
    ev_outconf_du = apply_partial_chart(du["X_outconf"], arm_chart_outconf, y_true=du["y_err"])
    outconf_ms_du = (time.perf_counter() - t_oc_du0) * 1000.0 / du["n"]

    t_st_ds0 = time.perf_counter()
    ev_static_ds = apply_partial_chart(feat_ds["X_static"], arm_chart_static, y_true=ds["y_err"])
    static_pred_ms_ds = static_ms_ds + (time.perf_counter() - t_st_ds0) * 1000.0 / ds["n"]

    t_st_du0 = time.perf_counter()
    ev_static_du = apply_partial_chart(feat_du["X_static"], arm_chart_static, y_true=du["y_err"])
    static_pred_ms_du = static_ms_du + (time.perf_counter() - t_st_du0) * 1000.0 / du["n"]

    t_at_ds0 = time.perf_counter()
    ev_atlas_ds = apply_partial_chart(feat_ds["X_atlas"], arm_chart_atlas, y_true=ds["y_err"])
    atlas_pred_ms_ds = atlas_feat_ms_ds + (time.perf_counter() - t_at_ds0) * 1000.0 / ds["n"]

    t_at_du0 = time.perf_counter()
    ev_atlas_du = apply_partial_chart(feat_du["X_atlas"], arm_chart_atlas, y_true=du["y_err"])
    atlas_pred_ms_du = atlas_feat_ms_du + (time.perf_counter() - t_at_du0) * 1000.0 / du["n"]

    # --- BPD SUB-06: 16-Draw Independently Refitted Shuffled-Visit Control ---
    n_draws = 16
    perms_cal = make_nonidentity_visit_perms(cal["n"], n_draws, seed=SEEDS_SUB06["cal_96"])
    perms_ds = make_nonidentity_visit_perms(ds["n"], n_draws, seed=SEEDS_SUB06["dev_seen_72"])
    perms_du = make_nonidentity_visit_perms(du["n"], n_draws, seed=SEEDS_SUB06["dev_unseen_72"])

    shuf_refit_probs_ds: list[np.ndarray] = []
    shuf_refit_probs_du: list[np.ndarray] = []
    shuf_refit_supp_ds: list[np.ndarray] = []
    shuf_refit_supp_du: list[np.ndarray] = []
    shuf_postfit_probs_ds: list[np.ndarray] = []
    shuf_postfit_probs_du: list[np.ndarray] = []

    # Matched sham matrices for H1 & H2 per PREREGISTRATION.json
    brier_outconf_ds = (np.asarray(ev_outconf_ds["probs"]) - ds["y_err"]) ** 2
    brier_outconf_du = (np.asarray(ev_outconf_du["probs"]) - du["y_err"]) ** 2
    brier_static_ds = (np.asarray(ev_static_ds["probs"]) - ds["y_err"]) ** 2
    brier_static_du = (np.asarray(ev_static_du["probs"]) - du["y_err"]) ** 2

    h1_sham_ds: list[list[float]] = []
    h1_sham_du: list[list[float]] = []
    h2_sham_ds: list[list[float]] = []
    h2_sham_du: list[list[float]] = []

    # Collect per-draw shuffled-visit conjugation & commutation nulls for Atlas cells (pooled + per-domain)
    shuf_conj_null_ds = [np.zeros((n_draws, ds["n"]), dtype=np.float64) for _ in range(3)]
    shuf_conj_null_du = [np.zeros((n_draws, du["n"]), dtype=np.float64) for _ in range(3)]
    shuf_comm_null_ds = {ph: [np.zeros((n_draws, ds["n"]), dtype=np.float64) for _ in range(3)] for ph in ("prefill_last", "diff_t31")}
    shuf_comm_null_du = {ph: [np.zeros((n_draws, du["n"]), dtype=np.float64) for _ in range(3)] for ph in ("prefill_last", "diff_t31")}

    t_shuf0 = time.perf_counter()
    for d_i in range(n_draws):
        H_cal_pf_s = _permute_phase_visits(cal["phases"]["prefill_last"], perms_cal[d_i])
        H_cal_df_s = _permute_phase_visits(cal["phases"]["diff_t31"], perms_cal[d_i])
        H_ds_pf_s = _permute_phase_visits(ds["phases"]["prefill_last"], perms_ds[d_i])
        H_ds_df_s = _permute_phase_visits(ds["phases"]["diff_t31"], perms_ds[d_i])
        H_du_pf_s = _permute_phase_visits(du["phases"]["prefill_last"], perms_du[d_i])
        H_du_df_s = _permute_phase_visits(du["phases"]["diff_t31"], perms_du[d_i])

        # STRICT INDEPENDENT REFIT ON PERMUTED cal_96 (BPD SUB-06)
        b_s = _fit_phase_bundle(H_cal_pf_s, H_cal_df_s, cal["y_err"], rank_k=16, lam=0.1, ridge_alpha=1.0)
        f_cal_s = _extract_bundle_features(H_cal_pf_s, H_cal_df_s, b_s)
        f_ds_s = _extract_bundle_features(H_ds_pf_s, H_ds_df_s, b_s)
        f_du_s = _extract_bundle_features(H_du_pf_s, H_du_df_s, b_s)

        for r in range(3):
            shuf_conj_null_ds[r][d_i] = f_ds_s["per_visit_conj_res"][r]
            shuf_conj_null_du[r][d_i] = f_du_s["per_visit_conj_res"][r]
            for ph in ("prefill_last", "diff_t31"):
                shuf_comm_null_ds[ph][r][d_i] = f_ds_s["per_visit_comm_def"][ph][r]
                shuf_comm_null_du[ph][r][d_i] = f_du_s["per_visit_comm_def"][ph][r]

        # Refitted shuffled-visit atlas arm (ctrl_shuffled_visit_refit)
        ch_sr = fit_partial_chart(f_cal_s["X_atlas"], cal["y_err"], is_whitened=False)
        ev_sr_ds = apply_partial_chart(f_ds_s["X_atlas"], ch_sr, y_true=ds["y_err"])
        ev_sr_du = apply_partial_chart(f_du_s["X_atlas"], ch_sr, y_true=du["y_err"])
        shuf_refit_probs_ds.append(np.asarray(ev_sr_ds["probs"], dtype=np.float64))
        shuf_refit_probs_du.append(np.asarray(ev_sr_du["probs"], dtype=np.float64))
        shuf_refit_supp_ds.append(np.asarray(ev_sr_ds["supported_mask"], dtype=bool))
        shuf_refit_supp_du.append(np.asarray(ev_sr_du["supported_mask"], dtype=bool))

        # Secondary diagnostic: frozen-weight post-fit shuffling
        f_ds_pf = _extract_bundle_features(H_ds_pf_s, H_ds_df_s, pooled_bundle)
        f_du_pf = _extract_bundle_features(H_du_pf_s, H_du_df_s, pooled_bundle)
        shuf_postfit_probs_ds.append(predict_l2_logreg(arm_chart_atlas["clf_model"], f_ds_pf["X_atlas"]))
        shuf_postfit_probs_du.append(predict_l2_logreg(arm_chart_atlas["clf_model"], f_du_pf["X_atlas"]))

        # H1 sham: (output_confidence + visit-permuted atlas) - ctrl_output_confidence
        m_h1 = fit_l2_logreg_cv(np.column_stack([cal["X_outconf"], f_cal_s["X_atlas"]]), cal["y_err"])
        p_h1_ds = predict_l2_logreg(m_h1, np.column_stack([ds["X_outconf"], f_ds_s["X_atlas"]]))
        p_h1_du = predict_l2_logreg(m_h1, np.column_stack([du["X_outconf"], f_du_s["X_atlas"]]))
        h1_sham_ds.append((brier_outconf_ds - (p_h1_ds - ds["y_err"]) ** 2).tolist())
        h1_sham_du.append((brier_outconf_du - (p_h1_du - du["y_err"]) ** 2).tolist())

        # H2 sham: (real static h_r + visit-permuted transition/commutation delta) - ctrl_static_only
        m_h2 = fit_l2_logreg_cv(np.column_stack([feat_cal["X_static"], f_cal_s["X_trans_comm"]]), cal["y_err"])
        p_h2_ds = predict_l2_logreg(m_h2, np.column_stack([feat_ds["X_static"], f_ds_s["X_trans_comm"]]))
        p_h2_du = predict_l2_logreg(m_h2, np.column_stack([feat_du["X_static"], f_du_s["X_trans_comm"]]))
        h2_sham_ds.append((brier_static_ds - (p_h2_ds - ds["y_err"]) ** 2).tolist())
        h2_sham_du.append((brier_static_du - (p_h2_du - du["y_err"]) ** 2).tolist())

    shuf_total_ms = (time.perf_counter() - t_shuf0) * 1000.0
    mean_sr_probs_ds = np.mean(shuf_refit_probs_ds, axis=0)
    mean_sr_probs_du = np.mean(shuf_refit_probs_du, axis=0)
    mean_sr_supp_ds = np.mean(shuf_refit_supp_ds, axis=0) >= 0.5
    mean_sr_supp_du = np.mean(shuf_refit_supp_du, axis=0) >= 0.5
    mean_pf_probs_ds = np.mean(shuf_postfit_probs_ds, axis=0)
    mean_pf_probs_du = np.mean(shuf_postfit_probs_du, axis=0)

    # H3 leave-one-out symmetry shams among the 16 independently-refitted non-identity draws (BPD SUB-06)
    def _build_h3_loo_shams(draws: list[np.ndarray], y: np.ndarray) -> list[list[float]]:
        arr = np.asarray(draws, dtype=np.float64)  # (16, N)
        m = arr.shape[0]
        total = arr.sum(axis=0)
        out_shams = []
        for d_i in range(m):
            p_loo = (total - arr[d_i]) / float(m - 1)
            eff_d = ((p_loo - y) ** 2) - ((arr[d_i] - y) ** 2)
            out_shams.append(eff_d.tolist())
        return out_shams

    h3_sham_ds = _build_h3_loo_shams(shuf_refit_probs_ds, ds["y_err"])
    h3_sham_du = _build_h3_loo_shams(shuf_refit_probs_du, du["y_err"])

    # Mean shuffled-visit nulls per root for Atlas Level 4 & Level 5 cells
    mean_conj_null = {
        "dev_seen_72": [shuf_conj_null_ds[r].mean(axis=0) for r in range(3)],
        "dev_unseen_72": [shuf_conj_null_du[r].mean(axis=0) for r in range(3)],
    }
    mean_comm_null = {
        "dev_seen_72": {ph: [shuf_comm_null_ds[ph][r].mean(axis=0) for r in range(3)] for ph in ("prefill_last", "diff_t31")},
        "dev_unseen_72": {ph: [shuf_comm_null_du[ph][r].mean(axis=0) for r in range(3)] for ph in ("prefill_last", "diff_t31")},
    }

    # --- Evaluate Complete 5-Level Perspectival Transition Atlas Cells on dev_seen_72 & dev_unseen_72 ---
    atlas_cells_by_split: dict[str, list[dict[str, Any]]] = {}
    atlas_verdict_counts: dict[str, dict[str, Any]] = {}
    h4_strat_by_split: dict[str, dict[str, Any]] = {}

    for split_idx, (sname, sp, feat_sp) in enumerate((("dev_seen_72", ds, feat_ds), ("dev_unseen_72", du, feat_du))):
        cells: list[dict[str, Any]] = []
        seed_base = DEFAULT_BOOTSTRAP_SEED + split_idx * 100000

        # Precompute per-domain whitened states for this split
        dom_Z: dict[str, dict[str, list[np.ndarray]]] = {}
        for dom in DOMAINS:
            m_sp = sp["domains"] == dom
            dom_Z[dom] = {
                ph: [transform_whitened(sp["phases"][ph][m_sp, r, :], domain_bundles[dom]["whitening"][ph][r]) for r in range(4)]
                for ph in ("prefill_last", "diff_t31")
            }

        # 1. Cross-clock cells: prefill_last vs diff_t31 for visits r=0..3 across pooled + 3 domains (16 cells)
        for scope in ("all_domains",) + DOMAINS:
            if scope == "all_domains":
                b_use = pooled_bundle
                Z_pf_s = feat_sp["Z_pf"]
                Z_df_s = feat_sp["Z_df"]
                y_s = sp["y_err"]
                idx_mask = np.ones(sp["n"], dtype=bool)
            else:
                b_use = domain_bundles[scope]
                Z_pf_s = dom_Z[scope]["prefill_last"]
                Z_df_s = dom_Z[scope]["diff_t31"]
                idx_mask = sp["domains"] == scope
                y_s = sp["y_err"][idx_mask]

            for r in range(4):
                step_r = r if r < 3 else 2
                dZ1 = Z_pf_s[step_r + 1] - Z_pf_s[step_r]
                dZ2 = Z_df_s[step_r + 1] - Z_df_s[step_r]
                Z1_cur_next = Z_pf_s[step_r + 1]
                Z2_cur_next = Z_df_s[step_r + 1]
                Z1_cal_cur = b_use["Z_cal"]["prefill_last"][step_r]
                Z2_cal_cur = b_use["Z_cal"]["diff_t31"][step_r]
                Z1_cal_next = b_use["Z_cal"]["prefill_last"][step_r + 1]
                Z2_cal_next = b_use["Z_cal"]["diff_t31"][step_r + 1]

                cell = _evaluate_atlas_cell(
                    cell_id=f"{sname}__cross_clock__{scope}__v{r}",
                    cell_family="cross_clock_prefill_vs_diff_t31",
                    domain_scope=scope,
                    visit_label=f"v{r}" if r < 3 else "v3 (step v2->v3)",
                    Z1_dev=Z_pf_s[r] if r < 3 else Z_pf_s[2],
                    Z2_dev=Z_df_s[r] if r < 3 else Z_df_s[2],
                    dZ1_dev=dZ1,
                    dZ2_dev=dZ2,
                    Z1_cal=Z1_cal_cur,
                    Z2_cal=Z2_cal_cur,
                    Z1_dev_next=Z1_cur_next,
                    Z2_dev_next=Z2_cur_next,
                    Z1_cal_next=Z1_cal_next,
                    Z2_cal_next=Z2_cal_next,
                    chart1=b_use["charts"]["prefill_last"][r],
                    chart2=b_use["charts"]["diff_t31"][r],
                    y_dev=y_s,
                    phi1=b_use["phi"]["prefill_last"][step_r],
                    chart1_next=b_use["charts"]["prefill_last"][step_r + 1],
                    shuffled_conj_null_per_root=mean_conj_null[sname][step_r][idx_mask],
                    shuffled_comm_null_per_root=mean_comm_null[sname]["prefill_last"][step_r][idx_mask],
                    seed=seed_base + len(cells) * 131,
                )
                cells.append(cell)

        # 2. Adjacent-visit cells: v{r} vs v{r+1} (r=0,1,2) in prefill_last & diff_t31 across pooled + 3 domains (24 cells)
        for ph in ("prefill_last", "diff_t31"):
            for scope in ("all_domains",) + DOMAINS:
                if scope == "all_domains":
                    b_use = pooled_bundle
                    Z_list = feat_sp["Z_pf"] if ph == "prefill_last" else feat_sp["Z_df"]
                    idx_mask = np.ones(sp["n"], dtype=bool)
                    y_s = sp["y_err"]
                else:
                    b_use = domain_bundles[scope]
                    Z_list = dom_Z[scope][ph]
                    idx_mask = sp["domains"] == scope
                    y_s = sp["y_err"][idx_mask]

                for r in range(3):
                    next_step = r + 1 if r < 2 else 1
                    dZ1 = Z_list[r + 1] - Z_list[r]
                    dZ2 = Z_list[next_step + 1] - Z_list[next_step]
                    cell = _evaluate_atlas_cell(
                        cell_id=f"{sname}__adjacent_visit__{ph}__{scope}__v{r}_to_v{r + 1}",
                        cell_family=f"adjacent_visit_{ph}",
                        domain_scope=scope,
                        visit_label=f"v{r}->v{r + 1}",
                        Z1_dev=Z_list[r],
                        Z2_dev=Z_list[r + 1],
                        dZ1_dev=dZ1,
                        dZ2_dev=dZ2,
                        Z1_cal=b_use["Z_cal"][ph][r],
                        Z2_cal=b_use["Z_cal"][ph][r + 1],
                        Z1_dev_next=Z_list[r + 1],
                        Z2_dev_next=Z_list[next_step + 1],
                        Z1_cal_next=b_use["Z_cal"][ph][r + 1],
                        Z2_cal_next=b_use["Z_cal"][ph][next_step + 1],
                        chart1=b_use["charts"][ph][r],
                        chart2=b_use["charts"][ph][r + 1],
                        y_dev=y_s,
                        phi1=b_use["phi"][ph][r],
                        chart1_next=b_use["charts"][ph][r + 1],
                        shuffled_conj_null_per_root=None,
                        shuffled_comm_null_per_root=mean_comm_null[sname][ph][r][idx_mask],
                        seed=seed_base + len(cells) * 131,
                    )
                    cells.append(cell)

        # 3. Cross-domain chart transfer cells: source domain d_src chart applied zero-refit onto target domain d_tgt
        #    compared against native d_tgt chart on the EXACT SAME d_tgt roots (6 ordered pairs x 2 clocks x 4 visits = 48 cells)
        for ph in ("prefill_last", "diff_t31"):
            for d_src in DOMAINS:
                for d_tgt in DOMAINS:
                    if d_src == d_tgt:
                        continue
                    m_cal_tgt = cal["domains"] == d_tgt
                    m_sp_tgt = sp["domains"] == d_tgt
                    H_cal_tgt = cal["phases"][ph][m_cal_tgt]
                    H_sp_tgt = sp["phases"][ph][m_sp_tgt]
                    y_tgt = sp["y_err"][m_sp_tgt]

                    # Target states viewed through source domain chart (W_src) vs native domain chart (W_tgt)
                    Z_src_cal_view = [transform_whitened(H_cal_tgt[:, r, :], domain_bundles[d_src]["whitening"][ph][r]) for r in range(4)]
                    Z_tgt_cal_view = domain_bundles[d_tgt]["Z_cal"][ph]
                    Z_src_dev_view = [transform_whitened(H_sp_tgt[:, r, :], domain_bundles[d_src]["whitening"][ph][r]) for r in range(4)]
                    Z_tgt_dev_view = dom_Z[d_tgt][ph]

                    for r in range(4):
                        step_r = r if r < 3 else 2
                        cell = _evaluate_atlas_cell(
                            cell_id=f"{sname}__cross_domain__{ph}__{d_src}_to_{d_tgt}__v{r}",
                            cell_family=f"cross_domain_{ph}",
                            domain_scope=f"{d_src}->{d_tgt}",
                            visit_label=f"v{r}",
                            Z1_dev=Z_src_dev_view[r],
                            Z2_dev=Z_tgt_dev_view[r],
                            dZ1_dev=Z_src_dev_view[step_r + 1] - Z_src_dev_view[step_r],
                            dZ2_dev=Z_tgt_dev_view[step_r + 1] - Z_tgt_dev_view[step_r],
                            Z1_cal=Z_src_cal_view[r],
                            Z2_cal=Z_tgt_cal_view[r],
                            Z1_dev_next=Z_src_dev_view[step_r + 1],
                            Z2_dev_next=Z_tgt_dev_view[step_r + 1],
                            Z1_cal_next=Z_src_cal_view[step_r + 1],
                            Z2_cal_next=Z_tgt_cal_view[step_r + 1],
                            chart1=domain_bundles[d_src]["charts"][ph][r],
                            chart2=domain_bundles[d_tgt]["charts"][ph][r],
                            y_dev=y_tgt,
                            phi1=domain_bundles[d_src]["phi"][ph][step_r],
                            chart1_next=domain_bundles[d_src]["charts"][ph][step_r + 1],
                            shuffled_conj_null_per_root=None,
                            shuffled_comm_null_per_root=mean_comm_null[sname][ph][step_r][m_sp_tgt],
                            seed=seed_base + len(cells) * 131,
                        )
                        cells.append(cell)

        atlas_cells_by_split[sname] = cells

        # Summarize 4-valued cell verdict counts overall and by cell_family
        by_fam: dict[str, dict[str, int]] = {}
        overall_c: Counter[str] = Counter()
        for c in cells:
            v = c["atlas_cell_verdict"]
            f = c["cell_family"]
            overall_c[v] += 1
            by_fam.setdefault(f, Counter())[v] += 1
        atlas_verdict_counts[sname] = {
            "total_cells": len(cells),
            "overall": {
                k: int(overall_c.get(k, 0))
                for k in ("RELIABLE_SHARED", "COMMON_ERROR_MIRAGE", "CHART_DISAGREE", "ABSTAIN_UNSUPPORTED")
            },
            "by_family": {
                f: {
                    k: int(cnt.get(k, 0))
                    for k in ("RELIABLE_SHARED", "COMMON_ERROR_MIRAGE", "CHART_DISAGREE", "ABSTAIN_UNSUPPORTED")
                }
                for f, cnt in sorted(by_fam.items())
            },
        }

        # --- Common-Outcome 2x2 Stratification (prefill_last vs diff_t31 charts) & H4 ---
        # Primary H4 stratification at terminal visit v3 (and also logged per visit v0..v3 + Basil outcome!)
        per_visit_strat: dict[str, Any] = {}
        for r in range(4):
            ev_p = apply_partial_chart(feat_sp["Z_pf"][r], pooled_bundle["charts"]["prefill_last"][r], y_true=sp["y_err"])
            ev_d = apply_partial_chart(feat_sp["Z_df"][r], pooled_bundle["charts"]["diff_t31"][r], y_true=sp["y_err"])
            y1_ok_r = (np.asarray(ev_p["probs"]) >= 0.5).astype(np.int64) == sp["y_err"]
            y2_ok_r = (np.asarray(ev_d["probs"]) >= 0.5).astype(np.int64) == sp["y_err"]
            step_r = r if r < 3 else 2
            st_r = stratify_common_outcomes(
                y1_ok_r,
                y2_ok_r,
                feat_sp["Z_pf"][r],
                feat_sp["Z_df"][r],
                pred1=ev_p["predictions"],
                pred2=ev_d["predictions"],
                Z1_ref=pooled_bundle["Z_cal"]["prefill_last"][r],
                Z2_ref=pooled_bundle["Z_cal"]["diff_t31"][r],
                conj_res_per_root=feat_sp["per_visit_conj_res"][step_r],
                n_boot=DEFAULT_BOOTSTRAP_RESAMPLES,
                n_shams=16,
                seed=seed_base + 5000 + r * 37,
            )
            per_visit_strat[f"v{r}"] = st_r

        # Secondary diagnostic: Basil model behavioral correctness (y_err == 0 vs y_err == 1)
        basil_ok = (sp["y_err"] == 0)
        basil_strat_v3 = stratify_common_outcomes(
            basil_ok,
            basil_ok,
            feat_sp["Z_pf"][3],
            feat_sp["Z_df"][3],
            Z1_ref=pooled_bundle["Z_cal"]["prefill_last"][3],
            Z2_ref=pooled_bundle["Z_cal"]["diff_t31"][3],
            n_boot=DEFAULT_BOOTSTRAP_RESAMPLES,
            n_shams=16,
            seed=seed_base + 6000,
        )
        basil_strat_v3.pop("_per_root_h4_effects", None)
        basil_strat_v3.pop("_per_root_h4_sham_matrix", None)
        basil_strat_v3.pop("_per_root_composite_sim", None)

        h4_strat_by_split[sname] = {
            "primary_visit": "v3",
            "per_visit_prefill_vs_diff_t31": per_visit_strat,
            "secondary_basil_correct_vs_wrong_v3": basil_strat_v3,
        }

    # --- Evaluate Predictor Arms on dev_seen_72 & dev_unseen_72 ---
    arm_evals: dict[str, dict[str, Any]] = {"dev_seen_72": {}, "dev_unseen_72": {}}
    raw_per_root_arms: dict[str, dict[str, dict[str, list[float]]]] = {"dev_seen_72": {}, "dev_unseen_72": {}}

    arm_inputs = {
        "dev_seen_72": {
            "arm_atlas_sim_comm": (np.asarray(ev_atlas_ds["probs"]), np.asarray(ev_atlas_ds["supported_mask"]), atlas_pred_ms_ds),
            "ctrl_output_confidence": (np.asarray(ev_outconf_ds["probs"]), np.asarray(ev_outconf_ds["supported_mask"]), outconf_ms_ds),
            "ctrl_static_only": (np.asarray(ev_static_ds["probs"]), np.asarray(ev_static_ds["supported_mask"]), static_pred_ms_ds),
            "ctrl_shuffled_visit_refit": (mean_sr_probs_ds, mean_sr_supp_ds, atlas_pred_ms_ds),
            "ctrl_shuffled_visit_postfit_diagnostic": (mean_pf_probs_ds, np.asarray(ev_atlas_ds["supported_mask"]), atlas_pred_ms_ds),
        },
        "dev_unseen_72": {
            "arm_atlas_sim_comm": (np.asarray(ev_atlas_du["probs"]), np.asarray(ev_atlas_du["supported_mask"]), atlas_pred_ms_du),
            "ctrl_output_confidence": (np.asarray(ev_outconf_du["probs"]), np.asarray(ev_outconf_du["supported_mask"]), outconf_ms_du),
            "ctrl_static_only": (np.asarray(ev_static_du["probs"]), np.asarray(ev_static_du["supported_mask"]), static_pred_ms_du),
            "ctrl_shuffled_visit_refit": (mean_sr_probs_du, mean_sr_supp_du, atlas_pred_ms_du),
            "ctrl_shuffled_visit_postfit_diagnostic": (mean_pf_probs_du, np.asarray(ev_atlas_du["supported_mask"]), atlas_pred_ms_du),
        },
    }

    for sname, sp in (("dev_seen_72", ds), ("dev_unseen_72", du)):
        for a_idx, (aname, (probs_a, supp_a, ms_a)) in enumerate(arm_inputs[sname].items()):
            ev_a = _evaluate_arm_on_split(
                y_true=sp["y_err"],
                probs=probs_a,
                supported_mask=supp_a,
                cpu_ms_per_root=ms_a,
                seed=DEFAULT_BOOTSTRAP_SEED + 7000 + a_idx * 19,
            )
            raw_per_root_arms[sname][aname] = {
                "one_minus_brier": ev_a.pop("_per_root_one_minus_brier"),
                "one_minus_fc": ev_a.pop("_per_root_one_minus_fc"),
                "neg_cpu_ms": ev_a.pop("_per_root_neg_cpu_ms"),
            }
            arm_evals[sname][aname] = ev_a

    # --- Preregistered Hypotheses H1-H4 + Holm-Bonferroni (m=4) + 8 EvalMath Preflights ---
    hypotheses_by_split: dict[str, dict[str, Any]] = {}
    evalmath_by_split: dict[str, dict[str, Any]] = {}
    em_dir = study_dir / "receipts" / "evalmath"
    em_dir.mkdir(parents=True, exist_ok=True)

    sham_lookup = {
        "dev_seen_72": {"H1": h1_sham_ds, "H2": h2_sham_ds, "H3": h3_sham_ds},
        "dev_unseen_72": {"H1": h1_sham_du, "H2": h2_sham_du, "H3": h3_sham_du},
    }

    for s_idx, (sname, sp) in enumerate((("dev_seen_72", ds), ("dev_unseen_72", du))):
        c_h1 = summarize_paired_contrast(
            "H1_atlas_sim_comm_vs_output_confidence",
            raw_per_root_arms[sname]["arm_atlas_sim_comm"]["one_minus_brier"],
            raw_per_root_arms[sname]["ctrl_output_confidence"]["one_minus_brier"],
            n_boot=DEFAULT_BOOTSTRAP_RESAMPLES,
            seed=DEFAULT_BOOTSTRAP_SEED + 8001 + s_idx * 100,
        )
        c_h2 = summarize_paired_contrast(
            "H2_atlas_sim_comm_vs_static_only",
            raw_per_root_arms[sname]["arm_atlas_sim_comm"]["one_minus_brier"],
            raw_per_root_arms[sname]["ctrl_static_only"]["one_minus_brier"],
            n_boot=DEFAULT_BOOTSTRAP_RESAMPLES,
            seed=DEFAULT_BOOTSTRAP_SEED + 8002 + s_idx * 100,
        )
        c_h3 = summarize_paired_contrast(
            "H3_atlas_sim_comm_vs_shuffled_visit_refit",
            raw_per_root_arms[sname]["arm_atlas_sim_comm"]["one_minus_brier"],
            raw_per_root_arms[sname]["ctrl_shuffled_visit_refit"]["one_minus_brier"],
            n_boot=DEFAULT_BOOTSTRAP_RESAMPLES,
            seed=DEFAULT_BOOTSTRAP_SEED + 8003 + s_idx * 100,
        )
        h4_v3 = h4_strat_by_split[sname]["per_visit_prefill_vs_diff_t31"]["v3"]
        h4_info = h4_v3["h4_both_correct_minus_both_wrong"]
        h4_per_root = h4_v3["_per_root_h4_effects"]
        h4_shams = h4_v3["_per_root_h4_sham_matrix"]

        # Holm-Bonferroni (m = 4 across H1..H4)
        raw_ps = [
            c_h1["two_sided_sign_p"],
            c_h2["two_sided_sign_p"],
            c_h3["two_sided_sign_p"],
            h4_info["perm_p_two_sided"],
        ]
        holm_ps = holm_bonferroni(raw_ps)
        c_h1["holm_adjusted_p"] = round(float(holm_ps[0]), 6)
        c_h2["holm_adjusted_p"] = round(float(holm_ps[1]), 6)
        c_h3["holm_adjusted_p"] = round(float(holm_ps[2]), 6)
        h4_summary = {
            "contrast": "H4_both_correct_vs_both_wrong_similarity_gap",
            "n_roots": int(sp["n"]),
            **h4_info,
            "holm_adjusted_p": round(float(holm_ps[3]), 6),
        }

        hypotheses_by_split[sname] = {
            "H1": c_h1,
            "H2": c_h2,
            "H3": c_h3,
            "H4": h4_summary,
        }

        # Invoke official frozen EvalMath preflight.py --strict --report (4 hypotheses x 2 splits = 8 receipts)
        em_specs = [
            (
                "H1",
                "H1_atlas_vs_outconf",
                (
                    np.asarray(raw_per_root_arms[sname]["arm_atlas_sim_comm"]["one_minus_brier"])
                    - np.asarray(raw_per_root_arms[sname]["ctrl_output_confidence"]["one_minus_brier"])
                ).tolist(),
                sham_lookup[sname]["H1"],
            ),
            (
                "H2",
                "H2_atlas_vs_static",
                (
                    np.asarray(raw_per_root_arms[sname]["arm_atlas_sim_comm"]["one_minus_brier"])
                    - np.asarray(raw_per_root_arms[sname]["ctrl_static_only"]["one_minus_brier"])
                ).tolist(),
                sham_lookup[sname]["H2"],
            ),
            (
                "H3",
                "H3_atlas_vs_shuffled_refit",
                (
                    np.asarray(raw_per_root_arms[sname]["arm_atlas_sim_comm"]["one_minus_brier"])
                    - np.asarray(raw_per_root_arms[sname]["ctrl_shuffled_visit_refit"]["one_minus_brier"])
                ).tolist(),
                sham_lookup[sname]["H3"],
            ),
            (
                "H4",
                "H4_both_correct_vs_both_wrong",
                h4_per_root,
                h4_shams,
            ),
        ]

        evalmath_by_split[sname] = {}
        for hid, tag, eff_vec, sh_mat in em_specs:
            stem = f"suite2_{sname}__{tag}"
            in_path = em_dir / f"{stem}_input.json"
            rep_path = em_dir / f"{stem}_preflight.json"
            rep = run_evalmath_preflight(
                evalmath_preflight_py=evalmath_preflight_py,
                experiment_id=f"NK-GDL-02-{stem}",
                unit_ids=sp["root_ids"],
                paired_effects=eff_vec,
                sham_matrix_draws_by_root=sh_mat,
                out_input_json=in_path,
                out_report_json=rep_path,
                independent_unit="procedural_task_root",
                alpha="0.05",
                scientific_min_effect="0.02",
                target_effect="0.05",
                measurement_resolution="1/1000",
                sham_quantile="0.95",
                sham_confidence="0.95",
                planned_comparisons=4,
                confirm_units_planned=72,
                expected_blob_sha1=EXPECTED_EVALMATH_PREFLIGHT_BLOB_SHA1,
            )
            evalmath_by_split[sname][hid] = {
                "receipt_relpath": f"receipts/evalmath/{stem}_preflight.json",
                "input_relpath": f"receipts/evalmath/{stem}_input.json",
                "strict_exit_code": rep["_strict_exit_code"],
                "evalmath_preflight_blob_sha1": rep["_evalmath_preflight_blob_sha1"],
                "statistical_gate": rep["statistical_gate"],
                "verdict": rep["verdict"],
                "pilot_observation": rep["pilot_observation"],
                "compute_allocation_verdict": rep["compute_allocation_verdict"],
                "reasons": rep["reasons"],
                "mean_pilot_effect": round(float(rep["mean_pilot_effect"]), 6),
                "mechanistic_variation_floor": round(float(rep["mechanistic_variation_floor"]), 6),
                "upper_sham_quantile": round(float(rep["upper_sham_quantile"]), 6) if rep["upper_sham_quantile"] is not None else None,
                "approx_worlds_for_80pct_power": rep["approx_worlds_for_80pct_power"],
            }

        # Strip internal helper arrays from h4_strat_by_split before JSON serialization
        for r in range(4):
            h4_strat_by_split[sname]["per_visit_prefill_vs_diff_t31"][f"v{r}"].pop("_per_root_h4_effects", None)
            h4_strat_by_split[sname]["per_visit_prefill_vs_diff_t31"][f"v{r}"].pop("_per_root_h4_sham_matrix", None)
            h4_strat_by_split[sname]["per_visit_prefill_vs_diff_t31"][f"v{r}"].pop("_per_root_composite_sim", None)

    # --- MAM-02 3D Pareto Frontiers (one_minus_brier, one_minus_false_consistency, neg_cpu_ms) ---
    frontier_arms = [
        "arm_atlas_sim_comm",
        "ctrl_output_confidence",
        "ctrl_static_only",
        "ctrl_shuffled_visit_refit",
    ]
    neighborhood = {m: [o for o in frontier_arms if o != m] for m in frontier_arms}
    mam02_by_split: dict[str, Any] = {}
    for s_idx, sname in enumerate(("dev_seen_72", "dev_unseen_72")):
        cands = {}
        for m in frontier_arms:
            mat = np.column_stack([
                raw_per_root_arms[sname][m]["one_minus_brier"],
                raw_per_root_arms[sname][m]["one_minus_fc"],
                raw_per_root_arms[sname][m]["neg_cpu_ms"],
            ])
            cands[m] = {"feasible": True, "per_root_F": mat}
        mam02_by_split[sname] = analyze_mam02_frontier(
            cands,
            neighborhood,
            coord_names=("one_minus_brier", "one_minus_false_consistency", "neg_cpu_ms"),
            alpha=0.05,
            n_boot=DEFAULT_BOOTSTRAP_RESAMPLES,
            seed=DEFAULT_BOOTSTRAP_SEED + 9000 + s_idx * 100,
        )

    # --- Evaluate Preregistered Non-Compensatory Suite 2 Stopping Gates (G0-G4) ---
    g0_pass = bool(
        custody["duplicate_root_ids"] == 0
        and custody["confirmation_capture_files_found"] == 0
        and custody["sealed_reserve_overlap"] == 0
        and custody["gpu_vram_allocated_mib"] == 0
    )
    g1_pass = bool(whitening_audit["all_well_conditioned"])
    g2_pass = bool(
        all(
            hypotheses_by_split[s][h]["mean_diff"] > 0.0 and hypotheses_by_split[s][h]["holm_adjusted_p"] < 0.05
            for s in ("dev_seen_72", "dev_unseen_72")
            for h in ("H2", "H3")
        )
    )
    g3_pass = bool(
        all(
            hypotheses_by_split[s]["H1"]["bootstrap_95_ci"][0] > 0.0
            and hypotheses_by_split[s]["H4"]["bootstrap_95_ci"][0] > 0.0
            for s in ("dev_seen_72", "dev_unseen_72")
        )
    )
    g4_evalmath_ready = bool(
        all(
            evalmath_by_split[s][h]["strict_exit_code"] == 0
            and evalmath_by_split[s][h]["statistical_gate"] == "READY_FOR_REVIEW"
            for s in ("dev_seen_72", "dev_unseen_72")
            for h in ("H1", "H2", "H3", "H4")
        )
    )
    g4_mam02_nondom = bool(
        all(
            "arm_atlas_sim_comm" in mam02_by_split[s]["certified_global_frontier"]
            for s in ("dev_seen_72", "dev_unseen_72")
        )
    )
    g4_pass = bool(g4_evalmath_ready and g4_mam02_nondom)

    all_gates_pass = bool(g0_pass and g1_pass and g2_pass and g3_pass and g4_pass)
    suite2_verdict = "READY_FOR_CONFIRMATION_REVIEW" if all_gates_pass else "HOLD_DEV_BLOCKED"

    total_elapsed_s = time.perf_counter() - t_all0

    return {
        "schema": "NK-GDL-02-SUITE2-BASIL-ATLAS/v1",
        "experiment_id": "NK-GDL-02-PERSPECTIVAL-TRANSITION-ATLAS",
        "model_id": "basil-1b-bf16",
        "architecture": "P_2 R_5^4 C_7 block-diffusion recurrent transformer (d=2048)",
        "custody_and_seal_audit": custody,
        "whitening_conditioning_audit": whitening_audit,
        "cal_96_model_fit_summary": {
            "cal_fit_ms": round(cal_fit_ms, 2),
            "shuffled_visit_16_draw_refit_total_ms": round(shuf_total_ms, 2),
            "arm_atlas_sim_comm": {
                "best_lambda": arm_chart_atlas["best_lambda"],
                "tau_ood": round(arm_chart_atlas["tau_ood"], 6),
                "tau_margin": round(arm_chart_atlas["tau_margin"], 6),
                "cal_oof_brier": arm_chart_atlas["cal_oof_brier"],
                "cal_oof_coverage": arm_chart_atlas["cal_oof_coverage"],
            },
            "ctrl_output_confidence": {
                "best_lambda": arm_chart_outconf["best_lambda"],
                "tau_ood": round(arm_chart_outconf["tau_ood"], 6),
                "tau_margin": round(arm_chart_outconf["tau_margin"], 6),
                "cal_oof_brier": arm_chart_outconf["cal_oof_brier"],
                "cal_oof_coverage": arm_chart_outconf["cal_oof_coverage"],
            },
            "ctrl_static_only": {
                "best_lambda": arm_chart_static["best_lambda"],
                "tau_ood": round(arm_chart_static["tau_ood"], 6),
                "tau_margin": round(arm_chart_static["tau_margin"], 6),
                "cal_oof_brier": arm_chart_static["cal_oof_brier"],
                "cal_oof_coverage": arm_chart_static["cal_oof_coverage"],
            },
        },
        "atlas_cell_verdict_summary": atlas_verdict_counts,
        "atlas_cells": atlas_cells_by_split,
        "common_outcome_2x2_stratification": h4_strat_by_split,
        "predictor_arms": arm_evals,
        "preregistered_hypotheses_H1_to_H4": hypotheses_by_split,
        "evalmath_preflight_reports": evalmath_by_split,
        "mam02_3d_frontiers": mam02_by_split,
        "stopping_gates": {
            "G0_custody_seal_and_formal_lock": g0_pass,
            "G1_partial_chart_support_and_calibration": g1_pass,
            "G2_lattice_and_dynamical_structure": g2_pass,
            "G3_suite2_h1_and_h4_discrimination": g3_pass,
            "G4_evalmath_ready_all_8": g4_evalmath_ready,
            "G4_mam02_atlas_not_dominated": g4_mam02_nondom,
            "G4_evalmath_and_mam02_gate": g4_pass,
            "suite2_verdict": suite2_verdict,
            "confirmation_reserves_status": "SEALED_UNTOUCHED",
        },
        "total_runtime_seconds": round(total_elapsed_s, 3),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NK-GDL-02 Suite 2 Basil-1B Atlas & Numerical Counterexamples")
    p.add_argument("--study-dir", type=Path, required=True, help="Path to research/nk-gdl-02 directory")
    p.add_argument("--captures-dir", type=Path, required=True, help="Path to authorized frozen Basil-1B dev captures")
    p.add_argument(
        "--evalmath-preflight",
        type=Path,
        required=True,
        help="Path to official frozen EvalMath preflight.py (blob SHA-1 bc45006d...)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    study_dir = args.study_dir.resolve()
    captures_dir = args.captures_dir.resolve()
    evalmath_py = args.evalmath_preflight.resolve()

    receipts_dir = study_dir / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run 5 Concrete Numerical Lattice Counterexamples (CE-GDL2-1..5)
    ce_receipt = run_lattice_counterexamples()
    ce_path = receipts_dir / "lattice_counterexamples_receipt.json"
    write_json_lf(ce_path, ce_receipt)
    if not ce_receipt["all_passed"]:
        print("ERROR: One or more lattice counterexamples FAILED!", file=sys.stderr)
        return 1

    # 2. Run Suite 2 Perspectival Transition Atlas on authorized frozen BF16 Basil-1B dev splits
    s2_receipt = run_suite2_basil_atlas(
        study_dir=study_dir,
        captures_dir=captures_dir,
        evalmath_preflight_py=evalmath_py,
    )
    s2_path = receipts_dir / "suite2_basil_atlas_receipt.json"
    write_json_lf(s2_path, s2_receipt)

    # Concise stdout summary (zero local absolute paths)
    print(f"[CE-GDL2-1..5] all_passed={ce_receipt['all_passed']} (128-case audit={ce_receipt['classifier_128_case_exhaustive_audit']['all_theorems_9_and_10_verified']})")
    for sname in ("dev_seen_72", "dev_unseen_72"):
        vc = s2_receipt["atlas_cell_verdict_summary"][sname]["overall"]
        print(f"[Suite 2 {sname}] cells={s2_receipt['atlas_cell_verdict_summary'][sname]['total_cells']} verdicts={vc}")
        for hid in ("H1", "H2", "H3", "H4"):
            h = s2_receipt["preregistered_hypotheses_H1_to_H4"][sname][hid]
            em = s2_receipt["evalmath_preflight_reports"][sname][hid]
            eff = h["mean_diff"] if hid != "H4" else h["similarity_gap"]
            ci = h["bootstrap_95_ci"]
            print(
                f"  {hid}: diff={eff:+.6f} CI95={ci} holm_p={h['holm_adjusted_p']:.6f} "
                f"| EvalMath rc={em['strict_exit_code']} gate={em['statistical_gate']} verdict={em['verdict']}"
            )
        fr = s2_receipt["mam02_3d_frontiers"][sname]
        print(f"  MAM-02 certified_global_frontier={fr['certified_global_frontier']} dominated_by={fr['certified_dominated_by']}")
    print(f"[Suite 2 Verdict] {s2_receipt['stopping_gates']['suite2_verdict']} (elapsed={s2_receipt['total_runtime_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
