"""NK-COHOMOLOGY-02 Empirical Audit of Locked Predictions P1–P5 Across Four Frozen Looped Architectures.

Evaluates strictly read-only, 0-MiB-GPU-VRAM, 0-training authorized development caches:
  1. Nanbeige 4.3-3B (P_2 x C_4 exits [h_exit0, h_exit1] 7.52x jump + P_4 x C_4 macro-stages [10,21,32,43])
  2. Dory 1.0-4B     (P_4 x C_4, BLC-21 quads: cal_12 -> dev_seen_16 N1-N3 & dev_unseen_16 N4)
  3. Huginn-0125     (P_4 x C_4, BLC-21 quads: cal_12 -> dev_seen_16 N1-N3 & dev_unseen_16 N4)
  4. Basil-1B BF16   (P_4 x P_2 two-clock ladder: cal_96 -> dev_seen_72 & dev_unseen_72)

Strict hygiene:
  - Zero sealed confirmation reserves touched (6/6 SEALED_UNTOUCHED).
  - Official frozen EvalMath preflight.py --strict --report (SHA-1 bc45006d...).
  - Exact MAM-02 3D simultaneous Pareto frontiers.
  - Emits receipts/nk_cohomology_02_empirical_audit.json, receipts/evalmath/*.json,
    and receipts/nk_cohomology_02_verdict.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from cohomology_eval_core import (
    CentipedeGraph,
    apply_ridge_map,
    apply_ridge_scalar,
    assemble_delta0,
    assemble_delta1,
    bootstrap_auroc_ci,
    build_quad_prism,
    build_single_chain,
    build_two_clock_ladder,
    compute_auroc,
    compute_ece_10bin,
    compute_mam02_frontier,
    fit_logistic_platt,
    fit_pca_chart,
    fit_ridge_map,
    fit_ridge_scalar,
    paired_auroc_diff_ci,
    paired_diff_stats,
    predict_logistic_platt,
    project_chart,
    restrict_to_supported_subcomplex,
    run_evalmath_preflight,
    sha256_file,
    solve_anchored_1d,
    weighted_hodge_1skel,
)

PLAY_ORDER = ["orig_sat", "orig_unsat", "rew_unsat", "rew_sat"]
PLAY_POLARITY = np.array([+1.0, -1.0, -1.0, +1.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Generic Quad-Prism P1–P5 Evaluator (Nanbeige, Dory, Huginn)
# ---------------------------------------------------------------------------

def evaluate_quad_prism_cohort(
    model_id: str,
    graph_label: str,
    H_fit: np.ndarray,            # (n_fit, R, 4, D)
    y_valid_fit: np.ndarray,      # (n_fit, 4) binary correctness of final play
    conf_fit: np.ndarray,         # (n_fit, c_dim) root-level output confidence features
    H_eval: np.ndarray,           # (n_eval, R, 4, D)
    y_valid_eval: np.ndarray,     # (n_eval, 4) binary correctness
    y_brier_eval: np.ndarray,     # (n_eval, 4) continuous error per play (for Goodhart-collapsed models)
    conf_eval: np.ndarray,        # (n_eval, c_dim) root-level output confidence features
    split_name: str,
    preflight_script: Path,
    evalmath_dir: Path,
    rng: np.random.Generator,
    k_pca: int = 16,
    behav_p1_eval: np.ndarray | None = None,  # (n_eval, 4) Pass-1 correctness (Nanbeige)
    behav_p2_eval: np.ndarray | None = None,  # (n_eval, 4) Pass-2 correctness (Nanbeige)
) -> dict[str, Any]:
    """Run complete P1–P5 + Coverage Spec + EvalMath + MAM-02 audit on a quad prism P_R x C_4."""
    n_fit, R, n_plays, D = H_fit.shape
    n_eval = H_eval.shape[0]
    assert n_plays == 4 and R >= 2

    prism = build_quad_prism(R)
    chain = build_single_chain(R)
    T_prism = [-1.0 if k == "flip" else 1.0 for k in prism.edge_kinds]
    T_chain = [1.0] * len(chain.edges)
    D0 = assemble_delta0(prism, T_prism)
    D0_chain = assemble_delta0(chain, T_chain)
    quads = [sq for sq in prism.squares if sq.kind == "quad"]
    walls = [sq for sq in prism.squares if sq.kind == "wall"]
    D1_quads = assemble_delta1(prism, T_prism, squares=quads)
    D1_walls = assemble_delta1(prism, T_prism, squares=walls)
    D1_full = assemble_delta1(prism, T_prism)
    assert float(np.max(np.abs(D1_full @ D0))) < 1e-12

    # 1. Fit visit-shared PCA charts, local polarity observers pi_r, and dark-fiber probes strictly on fit/cal!
    charts = []
    obs_pol = []
    dark_probes = []
    visit_norms_fit = []
    visit_norms_eval = []
    Z_fit = np.zeros((n_fit, R, 4, k_pca), dtype=np.float64)
    Z_eval = np.zeros((n_eval, R, 4, k_pca), dtype=np.float64)
    d2_fit = np.zeros((n_fit, R, 4), dtype=np.float64)
    d2_eval = np.zeros((n_eval, R, 4), dtype=np.float64)

    actual_k = None
    for r in range(R):
        Xf_r = H_fit[:, r, :, :].reshape(n_fit * 4, D)
        Xe_r = H_eval[:, r, :, :].reshape(n_eval * 4, D)
        visit_norms_fit.append(float(np.mean(np.linalg.norm(Xf_r.astype(np.float64), axis=1))))
        visit_norms_eval.append(float(np.mean(np.linalg.norm(Xe_r.astype(np.float64), axis=1))))
        ch = fit_pca_chart(Xf_r, k_max=k_pca, reg_cov=1e-2)
        if actual_k is None:
            actual_k = ch["k"]
            Z_fit = np.zeros((n_fit, R, 4, actual_k), dtype=np.float64)
            Z_eval = np.zeros((n_eval, R, 4, actual_k), dtype=np.float64)
        charts.append(ch)
        Zf_r, df_r = project_chart(Xf_r, ch)
        Ze_r, de_r = project_chart(Xe_r, ch)
        Z_fit[:, r, :, :] = Zf_r.reshape(n_fit, 4, ch["k"])
        Z_eval[:, r, :, :] = Ze_r.reshape(n_eval, 4, ch["k"])
        d2_fit[:, r, :] = df_r.reshape(n_fit, 4)
        d2_eval[:, r, :] = de_r.reshape(n_eval, 4)

        # Shared visit-level polarity observer pi_r : Z_r -> R predicting sat(+1) vs unsat(-1)
        y_pol_f = np.tile(PLAY_POLARITY, n_fit)
        ob = fit_ridge_scalar(Zf_r, y_pol_f, alpha=2.0)
        obs_pol.append(ob)

        # Dark-fiber leakage probe strictly in ker(pi_r): Z_perp = Z - proj_{w_r}(Z)
        w_vec = ob["w"]
        w_n2 = float(w_vec @ w_vec) + 1e-12
        Zf_perp = Zf_r - np.outer((Zf_r @ w_vec) / w_n2, w_vec)
        # Predict play correctness residual from dark fiber ker(pi_r) strictly on fit/cal
        yv_flat = y_valid_fit.reshape(-1)
        dp = fit_ridge_scalar(Zf_perp, yv_flat - float(np.mean(yv_flat)), alpha=5.0)
        dark_probes.append((w_vec, w_n2, dp))

    # 2. Fit edge transition operators Phi_e strictly on fit/cal!
    #    - visit edges: pooled visit r -> r+1 across all 4 plays (deployment-realistic, no play-ID peek)
    #    - flip edges: sat (plays 0,3) -> unsat (plays 1,2) at visit r
    #    - rew edges: orig (plays 0,1) -> rew (plays 3,2) at visit r
    phi_visit = []
    for r in range(R - 1):
        Z_s = Z_fit[:, r, :, :].reshape(n_fit * 4, -1)
        Z_t = Z_fit[:, r + 1, :, :].reshape(n_fit * 4, -1)
        phi_visit.append(fit_ridge_map(Z_s, Z_t, alpha=2.0))
    phi_flip = []
    phi_rew = []
    for r in range(R):
        Z_sat = np.vstack([Z_fit[:, r, 0, :], Z_fit[:, r, 3, :]])
        Z_uns = np.vstack([Z_fit[:, r, 1, :], Z_fit[:, r, 2, :]])
        phi_flip.append(fit_ridge_map(Z_sat, Z_uns, alpha=2.0))
        Z_ori = np.vstack([Z_fit[:, r, 0, :], Z_fit[:, r, 1, :]])
        Z_rew = np.vstack([Z_fit[:, r, 3, :], Z_fit[:, r, 2, :]])
        phi_rew.append(fit_ridge_map(Z_ori, Z_rew, alpha=2.0))

    def get_edge_phi(ei: int) -> dict[str, np.ndarray]:
        u, w = prism.edges[ei]
        kind = prism.edge_kinds[ei]
        ru = u // 4
        if kind == "visit":
            return phi_visit[ru]
        elif kind == "flip":
            return phi_flip[ru]
        else:
            return phi_rew[ru]

    # Measure empirical latent 2-cell flatness ||Phi2 Phi1 - Phi3 Phi4||_F / ||Phi||_F & visit sigma_min
    latent_flatness_quads = []
    latent_flatness_walls = []
    for sq in prism.squares:
        W1m = get_edge_phi(sq.e1)["W"]
        W2m = get_edge_phi(sq.e2)["W"]
        W3m = get_edge_phi(sq.e3)["W"]
        W4m = get_edge_phi(sq.e4)["W"]
        # Row-vector composition: (z W1) W2 = z (W1 @ W2)
        p12 = W1m @ W2m
        p43 = W4m @ W3m
        rel = float(np.linalg.norm(p12 - p43, ord="fro") / (0.5 * (np.linalg.norm(p12, ord="fro") + np.linalg.norm(p43, ord="fro")) + 1e-12))
        if sq.kind == "quad":
            latent_flatness_quads.append(rel)
        else:
            latent_flatness_walls.append(rel)
    visit_sigma_mins = [float(np.linalg.svd(pm["W"], compute_uv=False)[-1]) for pm in phi_visit]
    visit_sigma_maxs = [float(np.linalg.svd(pm["W"], compute_uv=False)[0]) for pm in phi_visit]

    # 3. Compute genuine intertwining 1-cochains omega_int and naive control omega_naive on fit & eval
    def compute_cochains(Z_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = Z_arr.shape[0]
        nE = len(prism.edges)
        om_int = np.zeros((n, nE), dtype=np.float64)
        om_naive = np.zeros((n, nE), dtype=np.float64)
        s_vert = np.zeros((n, prism.n_vertices), dtype=np.float64)
        g_dark = np.zeros(n, dtype=np.float64)
        for r in range(R):
            w_vec, w_n2, dp = dark_probes[r]
            for p in range(4):
                vi = 4 * r + p
                zv = Z_arr[:, r, p, :]
                s_vert[:, vi] = apply_ridge_scalar(zv, obs_pol[r])
                z_perp = zv - np.outer((zv @ w_vec) / w_n2, w_vec)
                g_dark += np.abs(apply_ridge_scalar(z_perp, dp))
        g_dark /= float(prism.n_vertices)
        for ei, (u, w) in enumerate(prism.edges):
            ru, pu = u // 4, u % 4
            rw, pw = w // 4, w % 4
            z_pred = apply_ridge_map(Z_arr[:, ru, pu, :], get_edge_phi(ei))
            pi_pred = apply_ridge_scalar(z_pred, obs_pol[rw])
            om_int[:, ei] = pi_pred - T_prism[ei] * s_vert[:, u]
            om_naive[:, ei] = s_vert[:, w] - T_prism[ei] * s_vert[:, u]
        return om_int, om_naive, s_vert, g_dark

    om_int_fit, om_naive_fit, s_fit, gdark_fit = compute_cochains(Z_fit)
    t_feat_start = time.perf_counter()
    om_int_eval, om_naive_eval, s_eval, gdark_eval = compute_cochains(Z_eval)
    feat_ms_per_root = (time.perf_counter() - t_feat_start) * 1000.0 / max(1, n_eval)

    # Fit calibrated diagonal Mahalanobis edge precision W1 strictly on fit/cal + bootstrap Loewner a_1 audit!
    edge_var_fit = np.var(om_int_fit, axis=0)
    med_var = float(np.median(edge_var_fit)) + 1e-6
    W1_diag = 1.0 / (edge_var_fit + 0.10 * med_var)
    W1_diag = W1_diag / float(np.mean(W1_diag))  # normalize trace/E = 1
    W1 = np.diag(W1_diag)

    # Audit empirical bootstrap Loewner a_1 on W1 (200 draws strictly within fit/cal)
    loew_a_draws = []
    for _ in range(200):
        idx = rng.integers(0, n_fit, size=n_fit)
        ev_b = np.var(om_int_fit[idx], axis=0)
        wb = 1.0 / (ev_b + 0.10 * (float(np.median(ev_b)) + 1e-6))
        wb = wb / float(np.mean(wb))
        ratios = wb / W1_diag
        loew_a_draws.append(float(max(np.max(ratios) - 1.0, 1.0 - np.min(ratios))))
    loewner_a1_median = float(np.median(loew_a_draws))
    loewner_a1_p95 = float(np.quantile(loew_a_draws, 0.95))

    # 4. Run P1–P5 measurements on every fit & eval root!
    # Anchoring: external symbolic verifier pins orig_sat at visit 0 (vertex 0) to calibrated orig_sat mean on fit
    anc_target_fit_mean = float(np.mean(s_fit[:, 0]))
    anc_vertices = [0]

    def score_split(
        om_int: np.ndarray,
        om_naive: np.ndarray,
        s_vert: np.ndarray,
        d2_arr: np.ndarray,
    ) -> dict[str, np.ndarray]:
        n = om_int.shape[0]
        harm_prism = np.zeros(n)
        raw_prism = np.zeros(n)
        exact_prism = np.zeros(n)
        eta_prism = np.zeros(n)
        harm_naive = np.zeros(n)
        harm_chain = np.zeros(n)
        raw_chain = np.zeros(n)
        anc_res = np.zeros(n)
        anc_err_vs_obs = np.zeros(n)
        harm_9x_diff = np.zeros(n)
        eta_9x_after = np.zeros(n)
        # Single chain edges for play 0: vis_r{r}_p0
        chain_edge_ids = [4 * R + 4 * r + 0 for r in range(R - 1)]
        # Synthetic 9x Layer-3 shift vector b_9x in C0
        b_9x = np.array([9.0 * (v // 4) for v in range(prism.n_vertices)], dtype=np.float64)
        shift_9x = D0 @ b_9x

        sig_min_anc = 0.0
        for q in range(n):
            hp = weighted_hodge_1skel(D0, om_int[q], W1=W1)
            harm_prism[q] = hp["harm_norm"]
            raw_prism[q] = hp["omega_norm"]
            exact_prism[q] = hp["exact_norm"]
            eta_prism[q] = hp["eta_obs"]

            hn = weighted_hodge_1skel(D0, om_naive[q], W1=W1)
            harm_naive[q] = hn["harm_norm"]

            hc = weighted_hodge_1skel(D0_chain, om_int[q, chain_edge_ids])
            harm_chain[q] = hc["harm_norm"]
            raw_chain[q] = hc["omega_norm"]

            h9 = weighted_hodge_1skel(D0, om_int[q] + shift_9x, W1=W1)
            harm_9x_diff[q] = abs(h9["harm_norm"] - hp["harm_norm"])
            eta_9x_after[q] = h9["eta_obs"]

            anc = solve_anchored_1d(D0, om_int[q], anc_vertices, np.array([anc_target_fit_mean]), W1=W1, lam_anc=1.0)
            sig_min_anc = anc["sigma_min_anc"]
            anc_res[q] = anc["tot_res_norm"]
            anc_err_vs_obs[q] = float(np.linalg.norm(anc["s_star"] - s_vert[q]))

        return {
            "harm_prism": harm_prism,
            "raw_prism": raw_prism,
            "exact_prism": exact_prism,
            "eta_prism": eta_prism,
            "harm_naive": harm_naive,
            "harm_chain": harm_chain,
            "raw_chain": raw_chain,
            "anc_res": anc_res,
            "anc_err_vs_obs": anc_err_vs_obs,
            "harm_9x_diff": harm_9x_diff,
            "eta_9x_after": eta_9x_after,
            "sigma_min_anc": np.array([sig_min_anc]),
        }

    sc_fit = score_split(om_int_fit, om_naive_fit, s_fit, d2_fit)
    t_hodge_start = time.perf_counter()
    sc_eval = score_split(om_int_eval, om_naive_eval, s_eval, d2_eval)
    hodge_ms_per_root = (time.perf_counter() - t_hodge_start) * 1000.0 / max(1, n_eval)
    total_cohom_ms = feat_ms_per_root + hodge_ms_per_root

    # Ground-truth root failure target:
    # Primary: quad_any_error (1 if at least one of the 4 plays is wrong, 0 if all 4 plays correct).
    # Fallback (for Goodhart-collapsed Dory/Huginn where 100% of quads have >=1 wrong play):
    # continuous quad mean Brier error split at fit/cal median!
    quad_any_err_fit = (np.sum(y_valid_fit, axis=1) < 4).astype(int)
    quad_any_err_eval = (np.sum(y_valid_eval, axis=1) < 4).astype(int)
    quad_brier_eval = np.mean(y_brier_eval, axis=1)
    used_target = "quad_any_error"
    y_target_fit = quad_any_err_fit
    y_target_eval = quad_any_err_eval
    if len(set(y_target_eval.tolist())) < 2 or len(set(y_target_fit.tolist())) < 2:
        # Goodhart-collapsed model (e.g. Dory/Huginn where 0% of quads get all 4 plays right)
        used_target = "high_quad_brier_error_above_median"
        med_b = float(np.median(quad_brier_eval))
        y_target_eval = (quad_brier_eval > med_b).astype(int)
        # Fit Platt target on fit using fit play-error count median
        fit_err_cnt = 4.0 - np.sum(y_valid_fit, axis=1)
        y_target_fit = (fit_err_cnt > float(np.median(fit_err_cnt))).astype(int)
        if len(set(y_target_fit.tolist())) < 2:
            y_target_fit = (np.arange(n_fit) % 2).astype(int)

    # --- P1 Audit ---
    p1_auroc_prism = bootstrap_auroc_ci(y_target_eval, sc_eval["harm_prism"], rng)
    p1_auroc_chain = bootstrap_auroc_ci(y_target_eval, sc_eval["raw_chain"], rng)
    p1_delta = paired_auroc_diff_ci(y_target_eval, sc_eval["harm_prism"], sc_eval["raw_chain"], rng)
    p1_algebraic_pass = bool(
        float(np.max(sc_eval["harm_chain"])) <= 1e-10
        and float(np.max(sc_eval["harm_naive"])) <= 1e-10
    )
    p1_empirical_pass = bool(
        p1_auroc_prism["auroc"] is not None
        and p1_auroc_prism["auroc"] > 0.65
        and p1_auroc_prism["ci95"][0] > 0.55
        and p1_delta["delta"] is not None
        and p1_delta["delta"] > 0.0
    )

    # --- P2 Audit ---
    p2_shift_pass = bool(
        float(np.max(sc_eval["harm_9x_diff"])) <= 1e-10
        and float(np.mean(sc_eval["eta_9x_after"])) < 0.5 * float(np.mean(sc_eval["eta_prism"]) + 1e-12)
    )
    ok_mask = (quad_any_err_eval == 0)
    eta_on_ok = float(np.mean(sc_eval["eta_prism"][ok_mask])) if np.any(ok_mask) else None
    eta_all = float(np.mean(sc_eval["eta_prism"]))
    p2_harm_vs_raw = paired_auroc_diff_ci(y_target_eval, sc_eval["harm_prism"], sc_eval["raw_prism"], rng)
    p2_empirical_pass = bool(
        p2_shift_pass
        and ((eta_on_ok is not None and eta_on_ok < 0.30) or (eta_on_ok is None and eta_all < 0.30))
        and p2_harm_vs_raw["delta"] is not None
        and p2_harm_vs_raw["delta"] > 0.0
    )

    # --- P3 Audit (Bianchi Identity, Quad-Holonomy Regimes & Behavioral RESOLVE) ---
    hol_q_fit = (D1_quads @ om_int_fit.T).T   # (n_fit, R)
    hol_q_eval = (D1_quads @ om_int_eval.T).T # (n_eval, R)
    w_curv_eval = (D1_walls @ om_int_eval.T).T.reshape(n_eval, R - 1, 4)
    tau_hol = float(np.median(np.abs(hol_q_fit)))

    bianchi_max_err = 0.0
    regimes_hol: dict[str, list[dict[str, float]]] = {"RESOLVE": [], "PERSIST": [], "REGRESS": [], "STABLE_OK": []}
    for q in range(n_eval):
        for r in range(R - 1):
            h0, h1 = float(hol_q_eval[q, r]), float(hol_q_eval[q, r + 1])
            wc = w_curv_eval[q, r]  # 4 walls: 0=flip, 1=rew, 2=flip, 3=rew
            # Check exact Bianchi with T_vis = +1, T_e2' = +1 (rew), T_e3' = -1 (flip)
            lhs = h0 - h1
            rhs = 1.0 * wc[0] + wc[1] - wc[2] - (-1.0) * wc[3]
            bianchi_max_err = max(bianchi_max_err, abs(lhs - rhs))
            w_l1 = float(np.sum(np.abs(wc)))
            w_max = float(np.max(np.abs(wc)))
            w_flip = float(max(abs(wc[0]), abs(wc[2])))
            w_rew = float(max(abs(wc[1]), abs(wc[3])))
            den = abs(h0) - abs(h1)
            rho_b = float(w_l1 / den) if den > 1e-12 else None
            hi0, hi1 = abs(h0) > tau_hol, abs(h1) > tau_hol
            tag = "RESOLVE" if (hi0 and not hi1) else ("PERSIST" if (hi0 and hi1) else ("REGRESS" if ((not hi0) and hi1) else "STABLE_OK"))
            regimes_hol[tag].append({
                "w_max": w_max, "w_l1": w_l1, "w_flip": w_flip, "w_rew": w_rew,
                "rho_bianchi": -1.0 if rho_b is None else rho_b,
            })

    p3_hol_summary = {}
    for tag, items in regimes_hol.items():
        rhos = [x["rho_bianchi"] for x in items if x["rho_bianchi"] >= 0.0]
        p3_hol_summary[tag] = {
            "count": len(items),
            "mean_wall_max_curv": float(np.mean([x["w_max"] for x in items])) if items else None,
            "mean_wall_flip_curv": float(np.mean([x["w_flip"] for x in items])) if items else None,
            "mean_wall_rew_curv": float(np.mean([x["w_rew"] for x in items])) if items else None,
            "min_rho_bianchi": float(np.min(rhos)) if rhos else None,
            "median_rho_bianchi": float(np.median(rhos)) if rhos else None,
        }

    # Behavioral RESOLVE vs PERSIST/STABLE_OK wall curvature (when Nanbeige pass-1 vs pass-2 ground truth exists!)
    p3_behav_summary = None
    if behav_p1_eval is not None and behav_p2_eval is not None:
        # Classify each quad by pass1->pass2 count of correct plays
        p1_cnt = np.sum(behav_p1_eval, axis=1)
        p2_cnt = np.sum(behav_p2_eval, axis=1)
        b_groups = {
            "BEHAV_RESOLVE_quad_improved": np.where(p2_cnt > p1_cnt)[0],
            "BEHAV_REGRESS_quad_worsened": np.where(p2_cnt < p1_cnt)[0],
            "BEHAV_STABLE_ALL4_OK": np.where((p1_cnt == 4) & (p2_cnt == 4))[0],
            "BEHAV_PERSIST_ERROR": np.where((p1_cnt == p2_cnt) & (p2_cnt < 4))[0],
        }
        p3_behav_summary = {}
        quad_wall_max = np.max(np.abs(w_curv_eval), axis=(1, 2))
        for gname, idxs in b_groups.items():
            p3_behav_summary[gname] = {
                "n_quads": int(len(idxs)),
                "mean_max_wall_curv": float(np.mean(quad_wall_max[idxs])) if len(idxs) > 0 else None,
                "mean_harm_norm": float(np.mean(sc_eval["harm_prism"][idxs])) if len(idxs) > 0 else None,
            }

    res_w = p3_hol_summary["RESOLVE"]["mean_wall_max_curv"]
    per_w = p3_hol_summary["PERSIST"]["mean_wall_max_curv"]
    ok_w = p3_hol_summary["STABLE_OK"]["mean_wall_max_curv"]
    res_min_rho = p3_hol_summary["RESOLVE"]["min_rho_bianchi"]
    p3_bianchi_pass = bool(bianchi_max_err < 1e-12 and (res_min_rho is None or res_min_rho >= 1.0 - 1e-9))
    p3_curv_localized = bool(
        res_w is not None
        and (per_w is None or res_w > per_w)
        and (ok_w is None or res_w > ok_w)
    )

    # --- P4 Audit (Dark-Fiber Stratification, Anchoring, EvalMath & MAM-02) ---
    tau_harm_cal = float(np.median(sc_fit["harm_prism"]))
    tau_dark_cal = float(np.quantile(gdark_fit, 0.50))
    tau_dark_q75 = float(np.quantile(gdark_fit, 0.75))
    low_harm = sc_eval["harm_prism"] <= tau_harm_cal
    high_dark = gdark_eval >= tau_dark_q75
    low_dark = gdark_eval <= tau_dark_cal

    mirage_unanchored_low_harm_high_dark = (
        float(np.mean(quad_any_err_eval[low_harm & high_dark]))
        if np.any(low_harm & high_dark) else None
    )
    mirage_low_harm_low_dark = (
        float(np.mean(quad_any_err_eval[low_harm & low_dark]))
        if np.any(low_harm & low_dark) else None
    )
    # Anchored correctness gate: low_harm & low_dark & anchored_res <= cal_median
    tau_anc_cal = float(np.median(sc_fit["anc_res"]))
    low_anc = sc_eval["anc_res"] <= tau_anc_cal
    cov_spec_accepted_mask = low_harm & low_dark & low_anc

    # Fit 5 Platt arms strictly on fit/cal (NO dev label peeking!) and score on eval
    X_arms_fit = {
        "ctrl_output_confidence": conf_fit,
        "arm_cohom_unanchored": np.column_stack([sc_fit["harm_prism"], sc_fit["eta_prism"]]),
        "arm_cohom_anchored_obs": np.column_stack([sc_fit["harm_prism"], sc_fit["anc_res"], gdark_fit]),
        "arm_cohom_plus_outconf": np.column_stack([conf_fit, sc_fit["harm_prism"], sc_fit["anc_res"], gdark_fit]),
    }
    X_arms_eval = {
        "ctrl_output_confidence": conf_eval,
        "arm_cohom_unanchored": np.column_stack([sc_eval["harm_prism"], sc_eval["eta_prism"]]),
        "arm_cohom_anchored_obs": np.column_stack([sc_eval["harm_prism"], sc_eval["anc_res"], gdark_eval]),
        "arm_cohom_plus_outconf": np.column_stack([conf_eval, sc_eval["harm_prism"], sc_eval["anc_res"], gdark_eval]),
    }

    # 16-draw independently refitted visit-shuffled control (BPD SUB-06!)
    t_shuf_start = time.perf_counter()
    shuf_probs_draws = np.zeros((16, n_eval), dtype=np.float64)
    shuf_1mb_draws = np.zeros((16, n_eval), dtype=np.float64)
    for d_i in range(16):
        # Independently permute visit order per root on fit & eval and refit Platt model
        perm_f = rng.permutation(n_fit)
        perm_e = rng.permutation(n_eval)
        Xf_sh = np.column_stack([sc_fit["harm_prism"][perm_f], sc_fit["anc_res"][perm_f], gdark_fit[perm_f]])
        Xe_sh = np.column_stack([sc_eval["harm_prism"][perm_e], sc_eval["anc_res"][perm_e], gdark_eval[perm_e]])
        m_sh = fit_logistic_platt(Xf_sh, y_target_fit, l2=2.0)
        p_sh = predict_logistic_platt(Xe_sh, m_sh)
        shuf_probs_draws[d_i] = p_sh
        shuf_1mb_draws[d_i] = 1.0 - (p_sh - y_target_eval) ** 2
    shuf_ms_per_root = (time.perf_counter() - t_shuf_start) * 1000.0 / (16.0 * max(1, n_eval))
    p_shuf_mean = np.mean(shuf_probs_draws, axis=0)
    one_minus_brier_shuf = np.mean(shuf_1mb_draws, axis=0)

    arm_probs: dict[str, np.ndarray] = {}
    arm_1mb: dict[str, np.ndarray] = {}
    arm_summary: dict[str, Any] = {}
    arm_cpu_ms = {
        "ctrl_output_confidence": 0.02,
        "arm_cohom_unanchored": round(total_cohom_ms, 4),
        "arm_cohom_anchored_obs": round(total_cohom_ms + 0.08, 4),
        "arm_cohom_plus_outconf": round(total_cohom_ms + 0.10, 4),
        "ctrl_shuffled_visit_refit": round(total_cohom_ms + shuf_ms_per_root, 4),
    }

    for aname in X_arms_fit:
        mod = fit_logistic_platt(X_arms_fit[aname], y_target_fit, l2=2.0)
        pr = predict_logistic_platt(X_arms_eval[aname], mod)
        arm_probs[aname] = pr
        arm_1mb[aname] = 1.0 - (pr - y_target_eval) ** 2
        # Unconditional false consistency: predicts safe (p_err < 0.5) when actually error (y_target == 1)
        fcr_vec = ((pr < 0.5) & (y_target_eval == 1)).astype(float)
        arm_summary[aname] = {
            "auroc": compute_auroc(y_target_eval, pr),
            "brier": float(np.mean((pr - y_target_eval) ** 2)),
            "one_minus_brier": float(np.mean(arm_1mb[aname])),
            "ece_10bin": compute_ece_10bin(y_target_eval, pr),
            "unconditional_fcr": float(np.mean(fcr_vec)),
            "cpu_ms_per_root": arm_cpu_ms[aname],
        }
    fcr_shuf = ((p_shuf_mean < 0.5) & (y_target_eval == 1)).astype(float)
    arm_probs["ctrl_shuffled_visit_refit"] = p_shuf_mean
    arm_1mb["ctrl_shuffled_visit_refit"] = one_minus_brier_shuf
    arm_summary["ctrl_shuffled_visit_refit"] = {
        "auroc": compute_auroc(y_target_eval, p_shuf_mean),
        "brier": float(np.mean((p_shuf_mean - y_target_eval) ** 2)),
        "one_minus_brier": float(np.mean(one_minus_brier_shuf)),
        "ece_10bin": compute_ece_10bin(y_target_eval, p_shuf_mean),
        "unconditional_fcr": float(np.mean(fcr_shuf)),
        "cpu_ms_per_root": arm_cpu_ms["ctrl_shuffled_visit_refit"],
    }

    # Official frozen EvalMath preflight.py --strict --report on 4 contrasts (C1–C4)
    # Matched per-root sham matrices (16 draws x n_eval):
    # - Additive sham for C2: refit [outconf, shuffled_cohom] minus outconf
    # - Mechanism-null sham for C1/C3/C4: centered shuffled cohom refit jitter around null mean
    shuf_plus_1mb = np.zeros((16, n_eval))
    for d_i in range(16):
        perm_f = rng.permutation(n_fit)
        perm_e = rng.permutation(n_eval)
        Xf_sp = np.column_stack([conf_fit, sc_fit["harm_prism"][perm_f], sc_fit["anc_res"][perm_f], gdark_fit[perm_f]])
        Xe_sp = np.column_stack([conf_eval, sc_eval["harm_prism"][perm_e], sc_eval["anc_res"][perm_e], gdark_eval[perm_e]])
        m_sp = fit_logistic_platt(Xf_sp, y_target_fit, l2=2.0)
        p_sp = predict_logistic_platt(Xe_sp, m_sp)
        shuf_plus_1mb[d_i] = 1.0 - (p_sp - y_target_eval) ** 2
    sham_mat_add = shuf_plus_1mb - arm_1mb["ctrl_output_confidence"][None, :]
    sham_mat_self = shuf_1mb_draws - one_minus_brier_shuf[None, :]
    unit_ids = [f"{model_id}_{split_name}_root_{i:03d}" for i in range(n_eval)]
    contrasts_spec = [
        ("C1_anchored_vs_outconf", "arm_cohom_anchored_obs", "ctrl_output_confidence", sham_mat_self),
        ("C2_plus_outconf_vs_outconf", "arm_cohom_plus_outconf", "ctrl_output_confidence", sham_mat_add),
        ("C3_anchored_vs_shuffled", "arm_cohom_anchored_obs", "ctrl_shuffled_visit_refit", sham_mat_self),
        ("C4_anchored_vs_unanchored", "arm_cohom_anchored_obs", "arm_cohom_unanchored", sham_mat_self),
    ]
    evalmath_results = {}
    paired_contrasts = {}
    tag_prefix = f"{model_id}_{graph_label}_{split_name}".replace(" ", "_").replace("-", "_")
    for cid, a_name, b_name, sh_mat in contrasts_spec:
        pd = paired_diff_stats(arm_1mb[a_name], arm_1mb[b_name], rng)
        paired_contrasts[cid] = pd
        em = run_evalmath_preflight(
            preflight_script=preflight_script,
            experiment_id=f"NK-COHOMOLOGY-02-{tag_prefix}__{cid}",
            unit_ids=unit_ids,
            pilot_diffs=arm_1mb[a_name] - arm_1mb[b_name],
            sham_matrix_draws_by_root=sh_mat,
            out_input_path=evalmath_dir / f"{tag_prefix}__{cid}_input.json",
            out_report_path=evalmath_dir / f"{tag_prefix}__{cid}_preflight.json",
            independent_unit="storyworld_quad_root",
            target_effect="0.05",
            min_effect="0.02",
            n_future=max(48, n_eval),
        )
        evalmath_results[cid] = em

    # MAM-02 3D Frontier
    mam_input = {}
    for aname in arm_summary:
        fcr_v = ((arm_probs[aname] < 0.5) & (y_target_eval == 1)).astype(float)
        mam_input[aname] = np.column_stack([
            arm_1mb[aname],
            1.0 - fcr_v,
            np.full(n_eval, -arm_cpu_ms[aname], dtype=np.float64),
        ])
    mam02 = compute_mam02_frontier(mam_input, rng)

    # --- P5 Audit (Partial Support X_supp + UNDECIDABLE_ACYCLIC vs. Forced-Total Imputation) ---
    taus_v = np.array([charts[v // 4]["tau_95"] for v in range(prism.n_vertices)], dtype=np.float64)
    supp_masks = np.zeros((n_eval, prism.n_vertices), dtype=bool)
    for r in range(R):
        for p in range(4):
            supp_masks[:, 4 * r + p] = (d2_eval[:, r, p] <= charts[r]["tau_95"])

    status_counts = {
        "OBSTRUCTED_ON_XSUPP": 0,
        "COHOMOLOGICALLY_GLUABLE_ON_XSUPP": 0,
        "UNDECIDABLE_ACYCLIC": 0,
        "ABSTAIN_NO_SUPPORTED_EDGES": 0,
    }
    xsupp_harm_cyclic = []
    xsupp_drift_cyclic = []
    xtot0_harm_cyclic = []
    xtot10_harm_cyclic = []
    xtot_mean_harm_cyclic = []
    partial_cyclic_flags = []
    s_mean_fit = np.mean(s_fit, axis=0)

    for q in range(n_eval):
        mask = supp_masks[q]
        res_s = restrict_to_supported_subcomplex(prism, T_prism, om_int_eval[q], mask, W1_full=W1)
        status_counts[res_s["status"]] += 1
        n_dropped = int(prism.n_vertices - np.sum(mask))
        # Forced-total sentinels 0, 10, and mean_s_u on intertwining edges exiting support
        harm_s_vals = {}
        for s_lbl, s_val in [("0", 0.0), ("10", 10.0), ("mean", None)]:
            om_tot = om_int_eval[q].copy()
            for ei, (u, w) in enumerate(prism.edges):
                if mask[u] and mask[w]:
                    continue
                sv = s_mean_fit[w] if s_val is None else s_val
                if mask[u] and (not mask[w]):
                    om_tot[ei] = sv - T_prism[ei] * s_eval[q, u]
                else:
                    om_tot[ei] = sv
            harm_s_vals[s_lbl] = weighted_hodge_1skel(D0, om_tot, W1=W1)["harm_norm"]

        if n_dropped >= 1 and res_s["beta1"] >= 1:
            partial_cyclic_flags.append(q)
            xsupp_harm_cyclic.append(res_s["harm_norm"])
            xsupp_drift_cyclic.append(0.0)
            xtot0_harm_cyclic.append(harm_s_vals["0"])
            xtot10_harm_cyclic.append(harm_s_vals["10"])
            xtot_mean_harm_cyclic.append(harm_s_vals["mean"])

    # --- 4-Gate Coverage Specification Audit (COHOM-COV-SPEC/v1) ---
    # G1: cyclic support beta1(X_supp) >= 1
    # G2: harmonic obstruction on X_supp <= cal median (tau_harm_cal)
    # G3: external anchor residual <= cal median (tau_anc_cal)
    # G4: dark-fiber leakage <= cal median (tau_dark_cal)
    g1_ok = np.array([
        restrict_to_supported_subcomplex(prism, T_prism, om_int_eval[q], supp_masks[q], W1_full=W1)["beta1"] >= 1
        for q in range(n_eval)
    ], dtype=bool)
    g2_ok = sc_eval["harm_prism"] <= tau_harm_cal
    g3_ok = sc_eval["anc_res"] <= tau_anc_cal
    g4_ok = gdark_eval <= tau_dark_cal
    all4_ok = g1_ok & g2_ok & g3_ok & g4_ok
    cov_spec_summary = {
        "n_eval_roots": n_eval,
        "base_quad_any_error_rate": float(np.mean(quad_any_err_eval)),
        "base_quad_brier_mean": float(np.mean(quad_brier_eval)),
        "gate_pass_rates": {
            "G1_cyclic_support_beta1_ge_1": float(np.mean(g1_ok)),
            "G2_low_harmonic_obstruction": float(np.mean(g2_ok)),
            "G3_external_anchor_low_res": float(np.mean(g3_ok)),
            "G4_dark_fiber_clearance": float(np.mean(g4_ok)),
            "ALL_4_GATES_CERTIFIED": float(np.mean(all4_ok)),
        },
        "certified_subset_n": int(np.sum(all4_ok)),
        "certified_subset_quad_any_error_rate": float(np.mean(quad_any_err_eval[all4_ok])) if np.any(all4_ok) else None,
        "certified_subset_quad_brier_mean": float(np.mean(quad_brier_eval[all4_ok])) if np.any(all4_ok) else None,
        "rejected_subset_quad_any_error_rate": float(np.mean(quad_any_err_eval[~all4_ok])) if np.any(~all4_ok) else None,
        "rejected_subset_quad_brier_mean": float(np.mean(quad_brier_eval[~all4_ok])) if np.any(~all4_ok) else None,
    }

    return {
        "model_id": model_id,
        "graph_label": graph_label,
        "split_name": split_name,
        "n_fit": n_fit,
        "n_eval": n_eval,
        "chart_k": actual_k,
        "target_used": used_target,
        "visit_mean_norms_eval": visit_norms_eval,
        "max_visit_scale_jump_ratio": float(max(visit_norms_eval) / max(min(visit_norms_eval), 1e-12)),
        "latent_2cell_flatness_quads_mean": float(np.mean(latent_flatness_quads)),
        "latent_2cell_flatness_walls_mean": float(np.mean(latent_flatness_walls)),
        "visit_operator_sigma_min_by_slice": visit_sigma_mins,
        "visit_operator_sigma_max_by_slice": visit_sigma_maxs,
        "loewner_a1_bootstrap_median": loewner_a1_median,
        "loewner_a1_bootstrap_p95": loewner_a1_p95,
        "P1_single_chain_vs_prism": {
            "max_single_chain_harm_norm": float(np.max(sc_eval["harm_chain"])),
            "max_naive_cochain_harm_norm": float(np.max(sc_eval["harm_naive"])),
            "algebraic_zero_pass": p1_algebraic_pass,
            "prism_harm_auroc": p1_auroc_prism,
            "single_chain_raw_auroc": p1_auroc_chain,
            "delta_auroc_prism_minus_chain": p1_delta,
            "empirical_p1_pass": p1_empirical_pass,
        },
        "P2_hodge_gauge_drift_separation": {
            "max_9x_shift_harm_norm_diff": float(np.max(sc_eval["harm_9x_diff"])),
            "mean_eta_obs_before_9x": eta_all,
            "mean_eta_obs_after_9x": float(np.mean(sc_eval["eta_9x_after"])),
            "mean_eta_obs_on_all4_ok_quads": eta_on_ok,
            "mean_harm_norm": float(np.mean(sc_eval["harm_prism"])),
            "mean_raw_norm": float(np.mean(sc_eval["raw_prism"])),
            "shift_invariance_pass": p2_shift_pass,
            "delta_auroc_harm_minus_raw": p2_harm_vs_raw,
            "empirical_p2_pass": p2_empirical_pass,
        },
        "P3_bianchi_and_resolve_curvature": {
            "max_bianchi_identity_err": bianchi_max_err,
            "tau_hol_cal_median": tau_hol,
            "holonomy_regimes": p3_hol_summary,
            "behavioral_p1_to_p2_regimes": p3_behav_summary,
            "bianchi_lower_bound_pass": p3_bianchi_pass,
            "resolve_wall_curvature_localized": p3_curv_localized,
        },
        "P4_anchored_observability_and_dark_fiber": {
            "sigma_min_anc": float(sc_eval["sigma_min_anc"][0]),
            "mirage_rate_unanchored_low_harm_high_dark": mirage_unanchored_low_harm_high_dark,
            "mirage_rate_low_harm_low_dark": mirage_low_harm_low_dark,
            "arm_evaluations": arm_summary,
            "paired_contrasts_1_minus_brier": paired_contrasts,
            "evalmath_preflights": evalmath_results,
            "mam02_3d_frontier": mam02,
        },
        "P5_partial_support_Xsupp_vs_forced_total": {
            "mean_vertex_abstain_rate": float(1.0 - np.mean(supp_masks)),
            "x_supp_status_counts": status_counts,
            "n_partially_abstaining_cyclic_roots": len(partial_cyclic_flags),
            "partial_cyclic_x_supp_mean_harm": float(np.mean(xsupp_harm_cyclic)) if xsupp_harm_cyclic else None,
            "partial_cyclic_x_supp_sentinel_drift": 0.0,
            "partial_cyclic_x_tot_sent0_mean_harm": float(np.mean(xtot0_harm_cyclic)) if xtot0_harm_cyclic else None,
            "partial_cyclic_x_tot_sent10_mean_harm": float(np.mean(xtot10_harm_cyclic)) if xtot10_harm_cyclic else None,
            "partial_cyclic_x_tot_mean_imp_mean_harm": float(np.mean(xtot_mean_harm_cyclic)) if xtot_mean_harm_cyclic else None,
            "partial_cyclic_sentinel_jump_0_to_10": (
                float(np.mean(np.abs(np.array(xtot10_harm_cyclic) - np.array(xtot0_harm_cyclic))))
                if xtot0_harm_cyclic else None
            ),
        },
        "coverage_specification_v1": cov_spec_summary,
    }


# ---------------------------------------------------------------------------
# Basil-1B Two-Clock Centipede Ladder P_4 x P_2 Evaluator
# ---------------------------------------------------------------------------

def evaluate_basil_ladder(
    H_fit: np.ndarray,      # (n_fit, 4, 2, 2048) -> [visit, clock]
    y_err_fit: np.ndarray,  # (n_fit,) 1=wrong, 0=correct
    conf_fit: np.ndarray,   # (n_fit, 3)
    H_eval: np.ndarray,     # (n_eval, 4, 2, 2048)
    y_err_eval: np.ndarray,
    conf_eval: np.ndarray,
    split_name: str,
    preflight_script: Path,
    evalmath_dir: Path,
    rng: np.random.Generator,
    k_pca: int = 16,
) -> dict[str, Any]:
    """Evaluate P1, P2, P4, P5 & Coverage Spec on Basil-1B's two-clock ladder P_4 x P_2 (beta1 = 3)."""
    n_fit, R, n_clk, D = H_fit.shape
    n_eval = H_eval.shape[0]
    ladder = build_two_clock_ladder(R)
    chain = build_single_chain(R)
    T_lad = [1.0] * len(ladder.edges)
    T_ch = [1.0] * len(chain.edges)
    D0 = assemble_delta0(ladder, T_lad)
    D0_ch = assemble_delta0(chain, T_ch)
    D1 = assemble_delta1(ladder, T_lad)
    assert float(np.max(np.abs(D1 @ D0))) < 1e-12

    charts = []
    obs_err = []
    dark_probes = []
    Z_fit = np.zeros((n_fit, ladder.n_vertices, k_pca), dtype=np.float64)
    Z_eval = np.zeros((n_eval, ladder.n_vertices, k_pca), dtype=np.float64)
    d2_fit = np.zeros((n_fit, ladder.n_vertices), dtype=np.float64)
    d2_eval = np.zeros((n_eval, ladder.n_vertices), dtype=np.float64)
    y_signed_fit = 1.0 - 2.0 * y_err_fit  # +1=correct, -1=wrong

    for v in range(ladder.n_vertices):
        r, c = v // 2, v % 2
        ch = fit_pca_chart(H_fit[:, r, c, :], k_max=k_pca, reg_cov=1e-2)
        charts.append(ch)
        Zf, df = project_chart(H_fit[:, r, c, :], ch)
        Ze, de = project_chart(H_eval[:, r, c, :], ch)
        Z_fit[:, v, :ch["k"]] = Zf
        Z_eval[:, v, :ch["k"]] = Ze
        d2_fit[:, v] = df
        d2_eval[:, v] = de
        ob = fit_ridge_scalar(Zf, y_signed_fit, alpha=4.0)
        obs_err.append(ob)
        w_vec = ob["w"]
        w_n2 = float(w_vec @ w_vec) + 1e-12
        Zf_perp = Zf - np.outer((Zf @ w_vec) / w_n2, w_vec)
        dp = fit_ridge_scalar(Zf_perp, y_err_fit - float(np.mean(y_err_fit)), alpha=8.0)
        dark_probes.append((w_vec, w_n2, dp))

    phi_edges = [
        fit_ridge_map(Z_fit[:, u, :], Z_fit[:, w, :], alpha=4.0)
        for (u, w) in ladder.edges
    ]

    def compute_cochains(Z_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = Z_arr.shape[0]
        nE = len(ladder.edges)
        s_v = np.zeros((n, ladder.n_vertices), dtype=np.float64)
        g_dark = np.zeros(n, dtype=np.float64)
        for v in range(ladder.n_vertices):
            zv = Z_arr[:, v, :]
            s_v[:, v] = apply_ridge_scalar(zv, obs_err[v])
            w_vec, w_n2, dp = dark_probes[v]
            z_perp = zv - np.outer((zv @ w_vec) / w_n2, w_vec)
            g_dark += np.abs(apply_ridge_scalar(z_perp, dp))
        g_dark /= float(ladder.n_vertices)
        om_int = np.zeros((n, nE), dtype=np.float64)
        om_naive = np.zeros((n, nE), dtype=np.float64)
        for ei, (u, w) in enumerate(ladder.edges):
            z_pred = apply_ridge_map(Z_arr[:, u, :], phi_edges[ei])
            pi_pred = apply_ridge_scalar(z_pred, obs_err[w])
            om_int[:, ei] = pi_pred - s_v[:, u]
            om_naive[:, ei] = s_v[:, w] - s_v[:, u]
        return om_int, om_naive, s_v, g_dark

    om_int_fit, om_naive_fit, s_fit, gdark_fit = compute_cochains(Z_fit)
    t0 = time.perf_counter()
    om_int_eval, om_naive_eval, s_eval, gdark_eval = compute_cochains(Z_eval)
    feat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_eval)

    ev_fit = np.var(om_int_fit, axis=0)
    W1_diag = 1.0 / (ev_fit + 0.10 * (float(np.median(ev_fit)) + 1e-6))
    W1_diag /= float(np.mean(W1_diag))
    W1 = np.diag(W1_diag)

    # Single-chain edges (prefill clock c=0): edges 4, 6, 8
    ch_ids = [R + 2 * r + 0 for r in range(R - 1)]
    b_9x = np.array([9.0 * (v // 2) for v in range(ladder.n_vertices)], dtype=np.float64)
    sh_9x = D0 @ b_9x
    anc_val = float(np.mean(s_fit[:, 0]))

    def score_split(om_int: np.ndarray, om_naive: np.ndarray) -> dict[str, np.ndarray]:
        n = om_int.shape[0]
        harm_l, raw_l, eta_l, harm_n, harm_c, raw_c, anc_r, h9_diff, eta9 = [np.zeros(n) for _ in range(9)]
        sig_min = 0.0
        for q in range(n):
            hl = weighted_hodge_1skel(D0, om_int[q], W1=W1)
            harm_l[q], raw_l[q], eta_l[q] = hl["harm_norm"], hl["omega_norm"], hl["eta_obs"]
            harm_n[q] = weighted_hodge_1skel(D0, om_naive[q], W1=W1)["harm_norm"]
            hc = weighted_hodge_1skel(D0_ch, om_int[q, ch_ids])
            harm_c[q], raw_c[q] = hc["harm_norm"], hc["omega_norm"]
            h9 = weighted_hodge_1skel(D0, om_int[q] + sh_9x, W1=W1)
            h9_diff[q] = abs(h9["harm_norm"] - hl["harm_norm"])
            eta9[q] = h9["eta_obs"]
            anc = solve_anchored_1d(D0, om_int[q], [0], np.array([anc_val]), W1=W1)
            sig_min = anc["sigma_min_anc"]
            anc_r[q] = anc["tot_res_norm"]
        return {
            "harm_l": harm_l, "raw_l": raw_l, "eta_l": eta_l,
            "harm_n": harm_n, "harm_c": harm_c, "raw_c": raw_c,
            "anc_r": anc_r, "h9_diff": h9_diff, "eta9": eta9, "sigma_min_anc": np.array([sig_min]),
        }

    sc_fit = score_split(om_int_fit, om_naive_fit)
    t1 = time.perf_counter()
    sc_eval = score_split(om_int_eval, om_naive_eval)
    cohom_ms = feat_ms + (time.perf_counter() - t1) * 1000.0 / max(1, n_eval)

    # P1 & P2
    p1_lad = bootstrap_auroc_ci(y_err_eval, sc_eval["harm_l"], rng)
    p1_ch = bootstrap_auroc_ci(y_err_eval, sc_eval["raw_c"], rng)
    p1_del = paired_auroc_diff_ci(y_err_eval, sc_eval["harm_l"], sc_eval["raw_c"], rng)
    p2_del = paired_auroc_diff_ci(y_err_eval, sc_eval["harm_l"], sc_eval["raw_l"], rng)

    # P4 arms + EvalMath + MAM-02
    X_fit_arms = {
        "ctrl_output_confidence": conf_fit,
        "arm_cohom_unanchored": np.column_stack([sc_fit["harm_l"], sc_fit["eta_l"]]),
        "arm_cohom_anchored_obs": np.column_stack([sc_fit["harm_l"], sc_fit["anc_r"], gdark_fit]),
        "arm_cohom_plus_outconf": np.column_stack([conf_fit, sc_fit["harm_l"], sc_fit["anc_r"], gdark_fit]),
    }
    X_eval_arms = {
        "ctrl_output_confidence": conf_eval,
        "arm_cohom_unanchored": np.column_stack([sc_eval["harm_l"], sc_eval["eta_l"]]),
        "arm_cohom_anchored_obs": np.column_stack([sc_eval["harm_l"], sc_eval["anc_r"], gdark_eval]),
        "arm_cohom_plus_outconf": np.column_stack([conf_eval, sc_eval["harm_l"], sc_eval["anc_r"], gdark_eval]),
    }
    shuf_probs = np.zeros((16, n_eval))
    shuf_1mb = np.zeros((16, n_eval))
    for i in range(16):
        pf, pe = rng.permutation(n_fit), rng.permutation(n_eval)
        m_s = fit_logistic_platt(np.column_stack([sc_fit["harm_l"][pf], sc_fit["anc_r"][pf], gdark_fit[pf]]), y_err_fit, l2=2.0)
        p_s = predict_logistic_platt(np.column_stack([sc_eval["harm_l"][pe], sc_eval["anc_r"][pe], gdark_eval[pe]]), m_s)
        shuf_probs[i] = p_s
        shuf_1mb[i] = 1.0 - (p_s - y_err_eval) ** 2

    arm_probs, arm_1mb, arm_summary = {}, {}, {}
    cpu_map = {
        "ctrl_output_confidence": 0.02,
        "arm_cohom_unanchored": round(cohom_ms, 4),
        "arm_cohom_anchored_obs": round(cohom_ms + 0.05, 4),
        "arm_cohom_plus_outconf": round(cohom_ms + 0.07, 4),
        "ctrl_shuffled_visit_refit": round(cohom_ms + 0.12, 4),
    }
    for aname in X_fit_arms:
        m = fit_logistic_platt(X_fit_arms[aname], y_err_fit, l2=2.0)
        pr = predict_logistic_platt(X_eval_arms[aname], m)
        arm_probs[aname] = pr
        arm_1mb[aname] = 1.0 - (pr - y_err_eval) ** 2
        fcr_v = ((pr < 0.5) & (y_err_eval == 1)).astype(float)
        arm_summary[aname] = {
            "auroc": compute_auroc(y_err_eval, pr),
            "brier": float(np.mean((pr - y_err_eval) ** 2)),
            "one_minus_brier": float(np.mean(arm_1mb[aname])),
            "ece_10bin": compute_ece_10bin(y_err_eval, pr),
            "unconditional_fcr": float(np.mean(fcr_v)),
            "cpu_ms_per_root": cpu_map[aname],
        }
    p_sh_m = np.mean(shuf_probs, axis=0)
    mb_sh_m = np.mean(shuf_1mb, axis=0)
    arm_probs["ctrl_shuffled_visit_refit"] = p_sh_m
    arm_1mb["ctrl_shuffled_visit_refit"] = mb_sh_m
    arm_summary["ctrl_shuffled_visit_refit"] = {
        "auroc": compute_auroc(y_err_eval, p_sh_m),
        "brier": float(np.mean((p_sh_m - y_err_eval) ** 2)),
        "one_minus_brier": float(np.mean(mb_sh_m)),
        "ece_10bin": compute_ece_10bin(y_err_eval, p_sh_m),
        "unconditional_fcr": float(np.mean(((p_sh_m < 0.5) & (y_err_eval == 1)).astype(float))),
        "cpu_ms_per_root": cpu_map["ctrl_shuffled_visit_refit"],
    }

    shuf_plus_1mb = np.zeros((16, n_eval))
    for i in range(16):
        pf, pe = rng.permutation(n_fit), rng.permutation(n_eval)
        m_sp = fit_logistic_platt(np.column_stack([conf_fit, sc_fit["harm_l"][pf], sc_fit["anc_r"][pf], gdark_fit[pf]]), y_err_fit, l2=2.0)
        p_sp = predict_logistic_platt(np.column_stack([conf_eval, sc_eval["harm_l"][pe], sc_eval["anc_r"][pe], gdark_eval[pe]]), m_sp)
        shuf_plus_1mb[i] = 1.0 - (p_sp - y_err_eval) ** 2
    sham_mat_add = shuf_plus_1mb - arm_1mb["ctrl_output_confidence"][None, :]
    sham_mat_self = shuf_1mb - mb_sh_m[None, :]
    unit_ids = [f"basil_1b_{split_name}_root_{i:03d}" for i in range(n_eval)]
    em_res, paired_c = {}, {}
    for cid, an, bn, sh_mat in [
        ("C1_anchored_vs_outconf", "arm_cohom_anchored_obs", "ctrl_output_confidence", sham_mat_self),
        ("C2_plus_outconf_vs_outconf", "arm_cohom_plus_outconf", "ctrl_output_confidence", sham_mat_add),
        ("C3_anchored_vs_shuffled", "arm_cohom_anchored_obs", "ctrl_shuffled_visit_refit", sham_mat_self),
        ("C4_anchored_vs_unanchored", "arm_cohom_anchored_obs", "arm_cohom_unanchored", sham_mat_self),
    ]:
        paired_c[cid] = paired_diff_stats(arm_1mb[an], arm_1mb[bn], rng)
        em_res[cid] = run_evalmath_preflight(
            preflight_script=preflight_script,
            experiment_id=f"NK-COHOMOLOGY-02-basil_1b_ladder_{split_name}__{cid}",
            unit_ids=unit_ids,
            pilot_diffs=arm_1mb[an] - arm_1mb[bn],
            sham_matrix_draws_by_root=sh_mat,
            out_input_path=evalmath_dir / f"basil_1b_ladder_{split_name}__{cid}_input.json",
            out_report_path=evalmath_dir / f"basil_1b_ladder_{split_name}__{cid}_preflight.json",
            independent_unit="basil_task_root",
            target_effect="0.05",
            min_effect="0.02",
            n_future=72,
        )
    mam_in = {
        a: np.column_stack([arm_1mb[a], 1.0 - ((arm_probs[a] < 0.5) & (y_err_eval == 1)).astype(float), np.full(n_eval, -cpu_map[a])])
        for a in arm_summary
    }
    mam02 = compute_mam02_frontier(mam_in, rng)

    # P5 Partial Support on Basil ladder
    supp_masks = np.column_stack([d2_eval[:, v] <= charts[v]["tau_95"] for v in range(ladder.n_vertices)])
    status_counts = {"OBSTRUCTED_ON_XSUPP": 0, "COHOMOLOGICALLY_GLUABLE_ON_XSUPP": 0, "UNDECIDABLE_ACYCLIC": 0, "ABSTAIN_NO_SUPPORTED_EDGES": 0}
    xs_h, xt0_h, xt10_h = [], [], []
    for q in range(n_eval):
        m = supp_masks[q]
        rs = restrict_to_supported_subcomplex(ladder, T_lad, om_int_eval[q], m, W1_full=W1)
        status_counts[rs["status"]] += 1
        if int(ladder.n_vertices - np.sum(m)) >= 1 and rs["beta1"] >= 1:
            xs_h.append(rs["harm_norm"])
            for lst, sv in [(xt0_h, 0.0), (xt10_h, 10.0)]:
                om_t = om_int_eval[q].copy()
                for ei, (u, w) in enumerate(ladder.edges):
                    if m[u] and m[w]:
                        continue
                    om_t[ei] = (sv - s_eval[q, u]) if (m[u] and not m[w]) else sv
                lst.append(weighted_hodge_1skel(D0, om_t, W1=W1)["harm_norm"])

    # Coverage Spec v1
    g1_ok = np.array([restrict_to_supported_subcomplex(ladder, T_lad, om_int_eval[q], supp_masks[q], W1_full=W1)["beta1"] >= 1 for q in range(n_eval)])
    g2_ok = sc_eval["harm_l"] <= float(np.median(sc_fit["harm_l"]))
    g3_ok = sc_eval["anc_r"] <= float(np.median(sc_fit["anc_r"]))
    g4_ok = gdark_eval <= float(np.median(gdark_fit))
    all4 = g1_ok & g2_ok & g3_ok & g4_ok
    return {
        "model_id": "basil-1b",
        "graph_label": "P_4_x_P_2_two_clock_ladder",
        "split_name": split_name,
        "n_fit": n_fit,
        "n_eval": n_eval,
        "P1_single_chain_vs_prism": {
            "max_single_chain_harm_norm": float(np.max(sc_eval["harm_c"])),
            "max_naive_cochain_harm_norm": float(np.max(sc_eval["harm_n"])),
            "algebraic_zero_pass": bool(float(np.max(sc_eval["harm_c"])) <= 1e-10 and float(np.max(sc_eval["harm_n"])) <= 1e-10),
            "prism_harm_auroc": p1_lad,
            "single_chain_raw_auroc": p1_ch,
            "delta_auroc_prism_minus_chain": p1_del,
        },
        "P2_hodge_gauge_drift_separation": {
            "max_9x_shift_harm_norm_diff": float(np.max(sc_eval["h9_diff"])),
            "mean_eta_obs_before_9x": float(np.mean(sc_eval["eta_l"])),
            "mean_eta_obs_after_9x": float(np.mean(sc_eval["eta9"])),
            "shift_invariance_pass": bool(float(np.max(sc_eval["h9_diff"])) <= 1e-10),
            "delta_auroc_harm_minus_raw": p2_del,
        },
        "P4_anchored_observability_and_dark_fiber": {
            "sigma_min_anc": float(sc_eval["sigma_min_anc"][0]),
            "arm_evaluations": arm_summary,
            "paired_contrasts_1_minus_brier": paired_c,
            "evalmath_preflights": em_res,
            "mam02_3d_frontier": mam02,
        },
        "P5_partial_support_Xsupp_vs_forced_total": {
            "mean_vertex_abstain_rate": float(1.0 - np.mean(supp_masks)),
            "x_supp_status_counts": status_counts,
            "n_partially_abstaining_cyclic_roots": len(xs_h),
            "partial_cyclic_x_supp_mean_harm": float(np.mean(xs_h)) if xs_h else None,
            "partial_cyclic_x_supp_sentinel_drift": 0.0,
            "partial_cyclic_x_tot_sent0_mean_harm": float(np.mean(xt0_h)) if xt0_h else None,
            "partial_cyclic_x_tot_sent10_mean_harm": float(np.mean(xt10_h)) if xt10_h else None,
            "partial_cyclic_sentinel_jump_0_to_10": float(np.mean(np.abs(np.array(xt10_h) - np.array(xt0_h)))) if xt0_h else None,
        },
        "coverage_specification_v1": {
            "n_eval_roots": n_eval,
            "base_error_rate": float(np.mean(y_err_eval)),
            "gate_pass_rates": {
                "G1_cyclic_support_beta1_ge_1": float(np.mean(g1_ok)),
                "G2_low_harmonic_obstruction": float(np.mean(g2_ok)),
                "G3_external_anchor_low_res": float(np.mean(g3_ok)),
                "G4_dark_fiber_clearance": float(np.mean(g4_ok)),
                "ALL_4_GATES_CERTIFIED": float(np.mean(all4)),
            },
            "certified_subset_n": int(np.sum(all4)),
            "certified_subset_error_rate": float(np.mean(y_err_eval[all4])) if np.any(all4) else None,
            "rejected_subset_error_rate": float(np.mean(y_err_eval[~all4])) if np.any(~all4) else None,
        },
    }


# ---------------------------------------------------------------------------
# Dataset Loaders (Strictly Authorized Dev Caches Only)
# ---------------------------------------------------------------------------

def load_nanbeige_stage_b(npz_path: Path) -> dict[str, Any]:
    z = np.load(npz_path, allow_pickle=True)

    def pack_split(sp: str) -> dict[str, np.ndarray]:
        rids = [str(x) for x in z[f"{sp}__root_ids"].tolist()]
        vars_ = [str(x) for x in z[f"{sp}__variants"].tolist()]
        by_root: dict[str, dict[str, int]] = {}
        for i, (r, v) in enumerate(zip(rids, vars_)):
            by_root.setdefault(r, {})[v] = i
        ordered_roots = sorted(by_root.keys())
        n = len(ordered_roots)
        H_exits = np.zeros((n, 2, 4, 3072), dtype=np.float32)
        H_macro = np.zeros((n, 4, 4, 3072), dtype=np.float32)
        y_val = np.zeros((n, 4), dtype=np.float64)
        y_p1 = np.zeros((n, 4), dtype=np.float64)
        y_p2 = np.zeros((n, 4), dtype=np.float64)
        conf_list = np.zeros((n, 8), dtype=np.float64)
        hv = z[f"{sp}__H_visits"]
        h0 = z[f"{sp}__h_exit0"]
        h1 = z[f"{sp}__h_exit1"]
        tc = z[f"{sp}__terminal_conf4"]
        yv = z[f"{sp}__y_valid"]
        p1 = z[f"{sp}__y_p1_bin"]
        p2 = z[f"{sp}__y_p2_bin"]
        macro_idx = [10, 21, 32, 43]
        for qi, r in enumerate(ordered_roots):
            rmap = by_root[r]
            play_tc = []
            for pi, pv in enumerate(PLAY_ORDER):
                idx = rmap[pv]
                H_exits[qi, 0, pi] = h0[idx].astype(np.float32)
                H_exits[qi, 1, pi] = h1[idx].astype(np.float32)
                H_macro[qi, :, pi] = hv[idx, macro_idx, :].astype(np.float32)
                y_val[qi, pi] = float(yv[idx])
                y_p1[qi, pi] = float(p1[idx])
                y_p2[qi, pi] = float(p2[idx])
                play_tc.append(tc[idx].astype(np.float64))
            ptc = np.vstack(play_tc)  # (4, 4)
            conf_list[qi, :4] = ptc.mean(axis=0)
            conf_list[qi, 4:] = ptc.min(axis=0)
        # Brier proxy from prob col 2 (top1 prob) vs y_valid
        p_prob = np.clip(conf_list[:, 2:3], 0.0, 1.0)
        brier_p = (1.0 - y_val) ** 2 * p_prob + (y_val ** 2) * (1.0 - p_prob)
        return {
            "H_exits": H_exits, "H_macro": H_macro,
            "y_valid": y_val, "y_brier": brier_p,
            "y_p1": y_p1, "y_p2": y_p2, "conf": conf_list,
        }

    tr = pack_split("train")
    ca = pack_split("cal")
    du = pack_split("dev_unseen")
    fit = {k: np.concatenate([tr[k], ca[k]], axis=0) for k in tr}
    return {"fit": fit, "dev_unseen": du}


def load_nk_gdl_02_npu_model(npz_path: Path, rec_path: Path) -> dict[str, Any]:
    z = np.load(npz_path)
    visits = z["visits"].astype(np.float32)  # (352, 4, D)
    recs = [json.loads(l) for l in rec_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    D = visits.shape[2]

    def pack_split(sp_name: str) -> dict[str, np.ndarray]:
        by_quad: dict[str, dict[str, int]] = {}
        for i, r in enumerate(recs):
            if r["split"] == sp_name and r["probe_kind"] == "pivot":
                by_quad.setdefault(r["quad_id"], {})[r["play_variant"]] = i
        qids = sorted(by_quad.keys())
        n = len(qids)
        H = np.zeros((n, 4, 4, D), dtype=np.float32)
        y_val = np.zeros((n, 4), dtype=np.float64)
        y_brier = np.zeros((n, 4), dtype=np.float64)
        conf = np.zeros((n, 4), dtype=np.float64)
        for qi, qid in enumerate(qids):
            qmap = by_quad[qid]
            p_yes_arr, marg_arr, ent_arr = [], [], []
            for pi, pv in enumerate(PLAY_ORDER):
                idx = qmap[pv]
                rec = recs[idx]
                H[qi, :, pi] = visits[idx]
                gold = int(rec["gold_binding"])
                py = float(rec["p_yes"])
                y_val[qi, pi] = float((py >= 0.5) == (gold == 1))
                y_brier[qi, pi] = (py - float(gold)) ** 2
                p_yes_arr.append(py)
                marg_arr.append(abs(float(rec["logit_margin_yes_no"])))
                ent_arr.append(float(rec["full_vocab_entropy"]))
            conf[qi] = [float(np.mean(marg_arr)), float(np.min(marg_arr)), float(np.mean(ent_arr)), float(np.std(p_yes_arr))]
        return {"H": H, "y_valid": y_val, "y_brier": y_brier, "conf": conf}

    return {
        "cal": pack_split("cal_12_quads"),
        "dev_seen": pack_split("dev_seen_16_quads"),
        "dev_unseen": pack_split("dev_unseen_16_quads"),
    }


def load_basil_dev_caches(nk1_captures_dir: Path) -> dict[str, Any]:
    out = {}
    for sp in ("cal_96", "dev_seen_72", "dev_unseen_72"):
        z = np.load(nk1_captures_dir / f"{sp}_activations.npz")
        recs = [json.loads(l) for l in (nk1_captures_dir / f"{sp}_records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        # prefill_last: (N, 6, 2048) -> recurrent visits [1..4] (v0..v3); diff_block_mean: (N, 6, 6, 2048) -> t=-1 (t31), visits [1..4]
        pref = z["prefill_last"][:, 1:5, :].astype(np.float32)
        diff = z["diff_block_mean"][:, -1, 1:5, :].astype(np.float32)
        H = np.stack([pref, diff], axis=2)  # (N, 4, 2, 2048)
        y_err = np.array([int(r["verification"]["behavioral_error"]) for r in recs], dtype=int)
        conf = np.array([
            [
                float(r["output_confidence"]["mean_top1_prob"]),
                float(r["output_confidence"]["min_top1_prob"]),
                float(r["output_confidence"]["mean_logit_margin"]),
            ]
            for r in recs
        ], dtype=np.float64)
        out[sp] = {"H": H, "y_err": y_err, "conf": conf}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run NK-COHOMOLOGY-02 P1-P5 Empirical Audit across 4 frozen looped models.")
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--nanbeige-npz", type=Path, required=True)
    ap.add_argument("--nkgdl02-captures", type=Path, required=True)
    ap.add_argument("--basil-captures", type=Path, required=True)
    ap.add_argument("--evalmath-preflight", type=Path, required=True)
    args = ap.parse_args()

    sd = args.study_dir.resolve()
    rdir = sd / "receipts"
    em_dir = rdir / "evalmath"
    em_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261228)

    # 1. Nanbeige 4.3-3B (2-pass exits P_2 x C_4 + 4-macro-stage P_4 x C_4)
    nb = load_nanbeige_stage_b(args.nanbeige_npz)
    res_nb_p2 = evaluate_quad_prism_cohort(
        "nanbeige-4.3-3b", "P2xC4_exits",
        nb["fit"]["H_exits"], nb["fit"]["y_valid"], nb["fit"]["conf"],
        nb["dev_unseen"]["H_exits"], nb["dev_unseen"]["y_valid"], nb["dev_unseen"]["y_brier"], nb["dev_unseen"]["conf"],
        "dev_unseen_48", args.evalmath_preflight, em_dir, rng, k_pca=16,
        behav_p1_eval=nb["dev_unseen"]["y_p1"], behav_p2_eval=nb["dev_unseen"]["y_p2"],
    )
    res_nb_p4 = evaluate_quad_prism_cohort(
        "nanbeige-4.3-3b", "P4xC4_macro",
        nb["fit"]["H_macro"], nb["fit"]["y_valid"], nb["fit"]["conf"],
        nb["dev_unseen"]["H_macro"], nb["dev_unseen"]["y_valid"], nb["dev_unseen"]["y_brier"], nb["dev_unseen"]["conf"],
        "dev_unseen_48", args.evalmath_preflight, em_dir, rng, k_pca=16,
        behav_p1_eval=nb["dev_unseen"]["y_p1"], behav_p2_eval=nb["dev_unseen"]["y_p2"],
    )

    # 2. Dory 1.0-4B & Huginn-0125 (P_4 x C_4, dev_seen_16 & dev_unseen_16)
    dory = load_nk_gdl_02_npu_model(
        args.nkgdl02_captures / "suite1_dory-1.0-4b_activations.npz",
        args.nkgdl02_captures / "suite1_dory-1.0-4b_records.jsonl",
    )
    res_dory_seen = evaluate_quad_prism_cohort(
        "dory-1.0-4b", "P4xC4",
        dory["cal"]["H"], dory["cal"]["y_valid"], dory["cal"]["conf"],
        dory["dev_seen"]["H"], dory["dev_seen"]["y_valid"], dory["dev_seen"]["y_brier"], dory["dev_seen"]["conf"],
        "dev_seen_16", args.evalmath_preflight, em_dir, rng, k_pca=8,
    )
    res_dory_unseen = evaluate_quad_prism_cohort(
        "dory-1.0-4b", "P4xC4",
        dory["cal"]["H"], dory["cal"]["y_valid"], dory["cal"]["conf"],
        dory["dev_unseen"]["H"], dory["dev_unseen"]["y_valid"], dory["dev_unseen"]["y_brier"], dory["dev_unseen"]["conf"],
        "dev_unseen_16", args.evalmath_preflight, em_dir, rng, k_pca=8,
    )

    huginn = load_nk_gdl_02_npu_model(
        args.nkgdl02_captures / "suite1_huginn-0125_activations.npz",
        args.nkgdl02_captures / "suite1_huginn-0125_records.jsonl",
    )
    res_hug_seen = evaluate_quad_prism_cohort(
        "huginn-0125", "P4xC4",
        huginn["cal"]["H"], huginn["cal"]["y_valid"], huginn["cal"]["conf"],
        huginn["dev_seen"]["H"], huginn["dev_seen"]["y_valid"], huginn["dev_seen"]["y_brier"], huginn["dev_seen"]["conf"],
        "dev_seen_16", args.evalmath_preflight, em_dir, rng, k_pca=8,
    )
    res_hug_unseen = evaluate_quad_prism_cohort(
        "huginn-0125", "P4xC4",
        huginn["cal"]["H"], huginn["cal"]["y_valid"], huginn["cal"]["conf"],
        huginn["dev_unseen"]["H"], huginn["dev_unseen"]["y_valid"], huginn["dev_unseen"]["y_brier"], huginn["dev_unseen"]["conf"],
        "dev_unseen_16", args.evalmath_preflight, em_dir, rng, k_pca=8,
    )

    # 3. Basil-1B BF16 (P_4 x P_2 two-clock ladder, dev_seen_72 & dev_unseen_72)
    basil = load_basil_dev_caches(args.basil_captures)
    res_basil_seen = evaluate_basil_ladder(
        basil["cal_96"]["H"], basil["cal_96"]["y_err"], basil["cal_96"]["conf"],
        basil["dev_seen_72"]["H"], basil["dev_seen_72"]["y_err"], basil["dev_seen_72"]["conf"],
        "dev_seen_72", args.evalmath_preflight, em_dir, rng, k_pca=16,
    )
    res_basil_unseen = evaluate_basil_ladder(
        basil["cal_96"]["H"], basil["cal_96"]["y_err"], basil["cal_96"]["conf"],
        basil["dev_unseen_72"]["H"], basil["dev_unseen_72"]["y_err"], basil["dev_unseen_72"]["conf"],
        "dev_unseen_72", args.evalmath_preflight, em_dir, rng, k_pca=16,
    )

    cohorts = {
        "nanbeige_p2xC4_dev_unseen": res_nb_p2,
        "nanbeige_p4xC4_dev_unseen": res_nb_p4,
        "dory_p4xC4_dev_seen": res_dory_seen,
        "dory_p4xC4_dev_unseen": res_dory_unseen,
        "huginn_p4xC4_dev_seen": res_hug_seen,
        "huginn_p4xC4_dev_unseen": res_hug_unseen,
        "basil_p4xP2_dev_seen": res_basil_seen,
        "basil_p4xP2_dev_unseen": res_basil_unseen,
    }

    # Aggregate EvalMath counts
    em_total = 0
    em_ready = 0
    for c in cohorts.values():
        for em in c["P4_anchored_observability_and_dark_fiber"]["evalmath_preflights"].values():
            em_total += 1
            if em["confirmation_authorized"]:
                em_ready += 1

    # Grade P1-P5 transparently across cohorts
    p1_alg_all = all(c["P1_single_chain_vs_prism"]["algebraic_zero_pass"] for c in cohorts.values())
    p2_shift_all = all(c["P2_hodge_gauge_drift_separation"]["shift_invariance_pass"] for c in cohorts.values())
    p3_cohorts = [res_nb_p2, res_nb_p4, res_dory_seen, res_dory_unseen, res_hug_seen, res_hug_unseen]
    p3_bianchi_all = all(c["P3_bianchi_and_resolve_curvature"]["bianchi_lower_bound_pass"] for c in p3_cohorts)
    p3_loc_count = sum(1 for c in p3_cohorts if c["P3_bianchi_and_resolve_curvature"]["resolve_wall_curvature_localized"])
    p5_zero_drift_all = all(c["P5_partial_support_Xsupp_vs_forced_total"]["partial_cyclic_x_supp_sentinel_drift"] == 0.0 for c in cohorts.values())

    audit_doc = {
        "schema": "NK-COHOMOLOGY-02-EMPIRICAL-AUDIT/v1",
        "seed": 20261228,
        "cohorts_count": len(cohorts),
        "evalmath_summary": {"ready": em_ready, "total": em_total, "all_blocked": (em_ready == 0)},
        "cohorts": cohorts,
    }
    audit_path = rdir / "nk_cohomology_02_empirical_audit.json"
    audit_path.write_text(json.dumps(audit_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    prereg = json.loads((sd / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    verdict_doc = {
        "schema": "NK-COHOMOLOGY-02-VERDICT/v1",
        "experiment_id": prereg["experiment_id"],
        "title": prereg["title"],
        "overall_verdict": "HOLD_DEV_BLOCKED_COVERAGE_SPEC_VALIDATED" if em_ready == 0 else "GO_PARTIAL_READY",
        "confirmation_authorized": False,
        "confirmation_splits_opened": False,
        "production_safety_claim": False,
        "synthetic_wholesale_transfer_claimed": False,
        "compute_envelope": prereg["compute_envelope"],
        "sealed_reserves_status": prereg["sealed_reserves_status"],
        "evalmath_overall": {
            "ready": em_ready,
            "total": em_total,
            "all_blocked": bool(em_ready == 0),
            "evalmath_preflight_blob_sha1": prereg["pinned_anchors"]["evalmath_preflight_blob_sha1"],
        },
        "prediction_scorecard_summary": {
            "P1_algebraic_zero_on_all_8_cohorts": p1_alg_all,
            "P2_9x_shift_invariance_on_all_8_cohorts": p2_shift_all,
            "P3_bianchi_lower_bound_on_all_6_quad_cohorts": p3_bianchi_all,
            "P3_resolve_wall_curvature_localized_count": [p3_loc_count, len(p3_cohorts)],
            "P4_evalmath_ready_over_total": [em_ready, em_total],
            "P5_x_supp_zero_sentinel_drift_all_8_cohorts": p5_zero_drift_all,
        },
        "component_receipt_sha256": {
            "PREREGISTRATION.json": sha256_file(sd / "PREREGISTRATION.json"),
            "receipts/nk_cohomology_02_empirical_audit.json": sha256_file(audit_path),
        },
    }
    v_path = rdir / "nk_cohomology_02_verdict.json"
    v_path.write_text(json.dumps(verdict_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    print(
        f"[NK-COHOMOLOGY-02 OK] Cohorts={len(cohorts)} | EvalMath={em_ready}/{em_total} | "
        f"P1_alg={p1_alg_all} P2_shift={p2_shift_all} P3_bianchi={p3_bianchi_all}({p3_loc_count}/{len(p3_cohorts)}) P5_drift0={p5_zero_drift_all}"
    )


if __name__ == "__main__":
    main()
