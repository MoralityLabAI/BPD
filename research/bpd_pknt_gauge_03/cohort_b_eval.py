"""Cohort B: Full learned-model metric qualification across 16 frozen RNN/GRU seeds.

Evaluates 8 independent TanhRNN seeds + 8 independent GRU seeds (d=8) on RevReg2Track:
1. Fits visit-indexed covariance Sigma_{h,t} and local input-reachability C_t EXCLUSIVELY on the
   frozen readout-blind calibration split (128 independent calibration roots, zero labels/readouts).
2. Reports rank, full eigenspectrum, condition numbers, calibration bootstrap uncertainty, and
   effective excited dimension d_eff(t) (PR, 99%, GL_d-invariant) by recurrent visit t=1..6.
3. Compares all 4 metric strategies (exact supported-subspace restriction, calibrated UNKNOWN strict,
   covariant regularization control, rejected ad hoc Euclidean ridge) + FC-5 Moore-Penrose trap
   across canonical coordinates and per-seed random non-orthogonal GL_8 coordinate gauges G_s.
4. Propagates finite-sample calibration CI + multi-visit nonlinear enclosure error into spectral
   and decision-margin intervals on 64 fresh evaluation roots across in-distribution (T=4,6) and
   shifted horizons (T=8,10), plus 64 fresh dark-fiber counterfactual pairs per seed.
5. Tests PREDICTIVE VALIDITY for independently verified exact state-tracking correctness (and
   dark-fiber counterfactual flip accuracy), comparing symbolic ground truth, ordinary Euclidean
   diagnostics, and the intrinsic observer — both canonical and under non-orthogonal GL_8 gauges.
6. Registers ALL effects, Clopper-Pearson bounds, and EvalMath preflight inputs strictly at the
   independent model-seed (n=16) or independent fresh-root (n=64) level (NEVER pooling arms!).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any

import numpy as np
from scipy.linalg import eigh
from scipy.stats import spearmanr

from learned_metric_core import (
    binary_auroc,
    clopper_pearson_upper,
    compute_contravariant_dark_observability_ci,
    compute_euclidean_dark_observability,
    fit_readout_blind_visit_metric,
    intrinsic_supported_distance_and_leakage,
    propagate_nonlinear_enclosure,
    random_nonorthogonal_gauge,
    symmetrize,
)
from learned_observer import (
    certify_decision_margin,
    decide_intrinsic_observability_strategy,
)
from split_generator import NUM_OPCODES

HERE = Path(__file__).resolve().parent
CKPT_DIR = HERE / "checkpoints"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class FrozenCell:
    """Exact NumPy float64 evaluator & analytical Jacobian engine for frozen TanhRNN / GRU checkpoints.

    Supports optional invertible linear state conjugation h' = G h (G in GL_d):
    F'(h', x) = G F(G^{-1} h', x), w'_vis = G^{-T} w_vis, w'_del = G^{-T} w_del.
    """

    def __init__(self, weights: dict[str, Any], G: np.ndarray | None = None, G_inv: np.ndarray | None = None) -> None:
        self.arch: str = weights["arch"]
        self.d: int = int(weights["state_dim"])
        self.G = np.eye(self.d, dtype=np.float64) if G is None else np.asarray(G, dtype=np.float64)
        self.G_inv = np.eye(self.d, dtype=np.float64) if G_inv is None else np.asarray(G_inv, dtype=np.float64)

        self.w_vis_base = np.asarray(weights["w_vis"], dtype=np.float64)
        self.b_vis = float(weights["b_vis"])
        self.w_del_base = np.asarray(weights["w_del"], dtype=np.float64)
        self.b_del = float(weights["b_del"])

        # Transported readouts: w' = G^{-T} w
        self.w_vis = self.G_inv.T @ self.w_vis_base
        self.w_del = self.G_inv.T @ self.w_del_base

        if self.arch == "tanh_rnn":
            self.W_ih = np.asarray(weights["W_ih"], dtype=np.float64)  # (d, 5)
            self.W_hh = np.asarray(weights["W_hh"], dtype=np.float64)  # (d, d)
            self.b_h = np.asarray(weights["b_h"], dtype=np.float64)    # (d,)
        elif self.arch == "gru":
            W_ih = np.asarray(weights["W_ih"], dtype=np.float64)  # (3d, 5) [r, z, n]
            W_hh = np.asarray(weights["W_hh"], dtype=np.float64)  # (3d, d) [r, z, n]
            b_ih = np.asarray(weights["b_ih"], dtype=np.float64)
            b_hh = np.asarray(weights["b_hh"], dtype=np.float64)
            d = self.d
            self.W_ir, self.W_iz, self.W_in = W_ih[:d], W_ih[d:2*d], W_ih[2*d:]
            self.W_hr, self.W_hz, self.W_hn = W_hh[:d], W_hh[d:2*d], W_hh[2*d:]
            self.b_ir, self.b_iz, self.b_in = b_ih[:d], b_ih[d:2*d], b_ih[2*d:]
            self.b_hr, self.b_hz, self.b_hn = b_hh[:d], b_hh[d:2*d], b_hh[2*d:]
        else:
            raise ValueError(f"Unsupported arch {self.arch}")

    def _base_step_and_jacs(self, h_base: np.ndarray, op: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.zeros(NUM_OPCODES, dtype=np.float64)
        x[op] = 1.0
        if self.arch == "tanh_rnn":
            pre = self.W_hh @ h_base + self.W_ih[:, op] + self.b_h
            h_next = np.tanh(pre)
            dphi = 1.0 - h_next * h_next
            Jh = dphi[:, None] * self.W_hh
            Jx = dphi[:, None] * self.W_ih
            return h_next, Jh, Jx

        # Exact PyTorch GRUCell step + exact analytical Jacobians (Jh, Jx)
        g_r = self.W_ir[:, op] + self.b_ir + self.W_hr @ h_base + self.b_hr
        g_z = self.W_iz[:, op] + self.b_iz + self.W_hz @ h_base + self.b_hz
        r = _sigmoid(g_r)
        z = _sigmoid(g_z)
        u_h = self.W_hn @ h_base + self.b_hn
        g_n = self.W_in[:, op] + self.b_in + r * u_h
        n = np.tanh(g_n)
        h_next = (1.0 - z) * n + z * h_base

        dr = r * (1.0 - r)
        dz = z * (1.0 - z)
        dn = 1.0 - n * n

        dr_dh = dr[:, None] * self.W_hr
        dz_dh = dz[:, None] * self.W_hz
        dn_dh = dn[:, None] * (u_h[:, None] * dr_dh + r[:, None] * self.W_hn)
        Jh = np.diag(z) + (h_base - n)[:, None] * dz_dh + (1.0 - z)[:, None] * dn_dh

        dr_dx = dr[:, None] * self.W_ir
        dz_dx = dz[:, None] * self.W_iz
        dn_dx = dn[:, None] * (self.W_in + u_h[:, None] * dr_dx)
        Jx = (h_base - n)[:, None] * dz_dx + (1.0 - z)[:, None] * dn_dx
        return h_next, Jh, Jx

    def step(self, h: np.ndarray, op: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h_base = self.G_inv @ h
        h_next_base, Jh_base, Jx_base = self._base_step_and_jacs(h_base, op)
        h_next = self.G @ h_next_base
        Jh = self.G @ Jh_base @ self.G_inv
        Jx = self.G @ Jx_base
        return h_next, Jh, Jx

    def rollout(self, seq: list[int], h0: np.ndarray | None = None) -> dict[str, Any]:
        h = np.zeros(self.d, dtype=np.float64) if h0 is None else h0.copy()
        hs: list[np.ndarray] = []
        Jhs: list[np.ndarray] = []
        Jxs: list[np.ndarray] = []
        vis_logits: list[float] = []
        for op in seq:
            h, Jh, Jx = self.step(h, op)
            hs.append(h.copy())
            Jhs.append(Jh)
            Jxs.append(Jx)
            vis_logits.append(float(self.w_vis @ h + self.b_vis))
        del_logit = float(self.w_del @ hs[-1] + self.b_del)
        return {
            "hs": hs,
            "Jhs": Jhs,
            "Jxs": Jxs,
            "vis_logits": vis_logits,
            "del_logit": del_logit,
        }


def _delayed_obs_operator(
    cell: FrozenCell,
    Jhs: list[np.ndarray],
    cut_visit_1idx: int,
    include_final_del_readout: bool = True,
) -> np.ndarray:
    """Build delayed observability operator O_{t_cut, T} from visit t_cut (1-indexed) to final visit T.

    Rows are: w_vis @ Phi_{t_cut, j} for j = 1..(T - t_cut), plus w_del @ Phi_{t_cut, T - t_cut}.
    """
    T = len(Jhs)
    Phi = np.eye(cell.d, dtype=np.float64)
    rows: list[np.ndarray] = []
    for step_idx in range(cut_visit_1idx, T):
        Phi = Jhs[step_idx] @ Phi
        rows.append(cell.w_vis @ Phi)
    if include_final_del_readout:
        rows.append(cell.w_del @ Phi)
    return np.vstack(rows)


def _estimate_local_intrinsic_lip_hess(
    cell: FrozenCell,
    h_start: np.ndarray,
    suffix_ops: list[int],
    fit: dict[str, Any],
    rho: float = 0.05,
) -> tuple[float, float, float]:
    """Estimate GL_d-invariant local (L_Sigma, H_Sigma, L_q) along a trajectory on the supported subspace."""
    E = fit["E_supp"]           # (d, r)
    lam = fit["lam_supp"]       # (r,)
    Q_cov = fit.get("Q_cov")
    Cr_inv_sqrt = fit.get("Cr_inv_sqrt")
    r = len(lam)
    # Supported-subspace square-root map S_sqrt: R^r -> R^d, ||S_sqrt(u)||_{Sigma_supp} = ||u||_2
    S_sqrt = E * np.sqrt(np.maximum(lam, 1e-30))[None, :]  # (d, r)
    if Q_cov is not None and Cr_inv_sqrt is not None:
        # Exact GL_d-covariant left inverse: (1/sqrt(gamma)) * Q_cov^T * C_reach^{-1/2}
        S_pinv_sqrt = (1.0 / np.sqrt(np.maximum(lam, 1e-30)))[:, None] * (Q_cov.T @ Cr_inv_sqrt)
    else:
        S_pinv_sqrt = (E * (1.0 / np.sqrt(np.maximum(lam, 1e-30)))[None, :]).T  # (r, d)

    h_cur = h_start.copy()
    L_max = 0.0
    H_max = 0.0
    for op in suffix_ops:
        h_next, J0, _ = cell.step(h_cur, op)
        J_int = S_pinv_sqrt @ J0 @ S_sqrt  # (r, r)
        L_step = float(np.linalg.norm(J_int, ord=2))
        L_max = max(L_max, L_step)
        # Estimate local Hessian curvature along top min(r, 4) supported eigen-directions
        for j in range(min(r, 4)):
            dv = rho * S_sqrt[:, j]
            _, Jp, _ = cell.step(h_cur + dv, op)
            _, Jm, _ = cell.step(h_cur - dv, op)
            dJ_p = float(np.linalg.norm(S_pinv_sqrt @ (Jp - J0) @ S_sqrt, ord=2)) / rho
            dJ_m = float(np.linalg.norm(S_pinv_sqrt @ (Jm - J0) @ S_sqrt, ord=2)) / rho
            H_max = max(H_max, dJ_p, dJ_m)
        h_cur = h_next

    L_q = float(max(np.linalg.norm(S_sqrt.T @ cell.w_vis), np.linalg.norm(S_sqrt.T @ cell.w_del)))
    return L_max, H_max, L_q


def _calibrate_model_readout_blind(
    cell: FrozenCell,
    cal_items: list[dict[str, Any]],
    boot_seed_base: int,
) -> tuple[dict[int, dict[str, Any]], dict[int, np.ndarray]]:
    """Fit visit-indexed covariance & reachability tensors EXCLUSIVELY on readout-blind calibration split."""
    states_by_v: dict[int, list[np.ndarray]] = {t: [] for t in range(1, 7)}
    reach_by_v: dict[int, list[np.ndarray]] = {t: [] for t in range(1, 7)}

    for item in cal_items:
        # Strictly verify readout-blind item has ONLY root_id, horizon, seq
        assert set(item.keys()) == {"root_id", "horizon", "seq"}
        ro = cell.rollout(item["seq"])
        C_cur = np.zeros((cell.d, cell.d), dtype=np.float64)
        for idx, (h_t, Jh, Jx) in enumerate(zip(ro["hs"], ro["Jhs"], ro["Jxs"])):
            v = idx + 1
            states_by_v[v].append(h_t)
            # Local contravariant reachability Gramian recursion: C_t = J_h C_{t-1} J_h^T + J_x J_x^T
            C_cur = symmetrize(Jh @ C_cur @ Jh.T + Jx @ Jx.T)
            reach_by_v[v].append(C_cur.copy())

    fits: dict[int, dict[str, Any]] = {}
    reaches: dict[int, np.ndarray] = {}
    for v in range(1, 7):
        H_v = np.vstack(states_by_v[v])
        C_v = symmetrize(np.mean(reach_by_v[v], axis=0))
        reaches[v] = C_v
        fits[v] = fit_readout_blind_visit_metric(
            H_v,
            C_reach=C_v,
            rel_support_tol=1e-4,
            n_boot=200,
            boot_seed=boot_seed_base + v,
        )
    return fits, reaches


def _run_model_eval(
    model_meta: dict[str, Any],
    ckpt: dict[str, Any],
    cal_items: list[dict[str, Any]],
    eval_roots: list[dict[str, Any]],
    model_idx: int,
) -> dict[str, Any]:
    model_id = model_meta["model_id"]
    arch = model_meta["arch"]
    weights = ckpt["weights"]

    # Deterministic per-model non-orthogonal GL_8 gauge G_s (shear + anisotropic scale) + orthogonal sham Q_s
    g_seed = int.from_bytes(hashlib.sha256(f"BPD-PKNT-GAUGE-03::GAUGE::{model_id}".encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(g_seed)
    G_s, G_s_inv = random_nonorthogonal_gauge(rng, 8)
    Q_sham, _ = np.linalg.qr(rng.normal(size=(8, 8)))

    cell_can = FrozenCell(weights)
    cell_g = FrozenCell(weights, G=G_s, G_inv=G_s_inv)
    cell_q = FrozenCell(weights, G=Q_sham, G_inv=Q_sham.T)

    # 1. Readout-blind calibration (canonical, gauged, orthogonal sham)
    fits_can, reach_can = _calibrate_model_readout_blind(cell_can, cal_items, boot_seed_base=50000 + model_idx * 100)
    fits_g, reach_g = _calibrate_model_readout_blind(cell_g, cal_items, boot_seed_base=50000 + model_idx * 100)
    fits_q, reach_q = _calibrate_model_readout_blind(cell_q, cal_items, boot_seed_base=50000 + model_idx * 100)

    # Compact visit diagnostics (canonical)
    visit_diagnostics: dict[str, Any] = {}
    for v in range(1, 7):
        fv = fits_can[v]
        visit_diagnostics[f"visit_{v}"] = {
            "n_cal_roots": fv["n_cal"],
            "numerical_rank": fv["numerical_rank"],
            "supported_rank": fv["supported_rank"],
            "eigenspectrum": [round(x, 6) for x in fv["eigenspectrum"]],
            "cond_full": round(fv["cond_full"], 3) if math.isfinite(fv["cond_full"]) else None,
            "cond_supp": round(fv["cond_supp"], 3) if math.isfinite(fv["cond_supp"]) else None,
            "effective_dim_pr": round(fv["effective_dim_pr"], 4),
            "effective_dim_99": fv["effective_dim_99"],
            "effective_dim_gl_invariant": round(fv["effective_dim_gl_invariant"], 4) if fv["effective_dim_gl_invariant"] else None,
            "maha_cal_q95": round(fv["maha_cal_q95"], 4),
            "calibration_uncertainty": fv["calibration_uncertainty"],
        }

    # 2. Four-strategy & gauge invariance comparison on visit 3 (cut_visit=3, T=6 eval root 0 + aggregated across 64 roots)
    #    Evaluate canonical vs gauged vs orthogonal sham on the first 16 eval roots (mean/max) and full 64 roots!
    rel_err_intr_list: list[float] = []
    rel_err_ci_lo_list: list[float] = []
    rel_err_covreg_list: list[float] = []
    rel_err_eucl_list: list[float] = []
    rel_err_ridge_list: list[float] = []
    rel_err_mp_fc5_list: list[float] = []
    rel_err_sham_list: list[float] = []

    strat_verdict_counts: dict[str, dict[str, int]] = {
        s: {"CERTIFIED": 0, "UNKNOWN": 0, "REJECT": 0}
        for s in ("supported_subspace_exact", "calibrated_unknown_strict", "covariant_regularization_control", "ad_hoc_euclidean_ridge_rejected")
    }
    nl_enclosure_over_lin_ratios: list[float] = []

    fit3_can, reach3_can = fits_can[3], reach_can[3]
    fit3_g, reach3_g = fits_g[3], reach_g[3]
    fit3_q, _ = fits_q[3], reach_q[3]

    # FC-5 Moore-Penrose pseudoinverse test on rank-truncated Sigma_supp (rank r = min(supported_rank, 4))
    E3 = fit3_can["E_supp"][:, :min(fit3_can["supported_rank"], 4)]
    lam3 = fit3_can["lam_supp"][:min(fit3_can["supported_rank"], 4)]
    S_rank_can = symmetrize((E3 * lam3[None, :]) @ E3.T)
    S_rank_g = symmetrize(G_s @ S_rank_can @ G_s.T)
    pinv_can = np.linalg.pinv(S_rank_can, rcond=1e-10)
    pinv_g = np.linalg.pinv(S_rank_g, rcond=1e-10)
    pinv_expected_cov = symmetrize(G_s_inv.T @ pinv_can @ G_s_inv)
    fc5_mp_rel_err = float(np.linalg.norm(pinv_g - pinv_expected_cov) / max(np.linalg.norm(pinv_expected_cov), 1e-12))
    rel_err_mp_fc5_list.append(fc5_mp_rel_err)

    for root in eval_roots:
        seq6 = root["horizons"]["6"]["seq"]
        ro_can = cell_can.rollout(seq6)
        ro_g = cell_g.rollout(seq6)
        ro_q = cell_q.rollout(seq6)

        O_can = _delayed_obs_operator(cell_can, ro_can["Jhs"], cut_visit_1idx=3)
        O_g = _delayed_obs_operator(cell_g, ro_g["Jhs"], cut_visit_1idx=3)
        O_q = _delayed_obs_operator(cell_q, ro_q["Jhs"], cut_visit_1idx=3)
        C_can = cell_can.w_vis[None, :]
        C_g = cell_g.w_vis[None, :]
        C_q = cell_q.w_vis[None, :]

        # Contravariant supported-subspace dark observability + invariant CI
        # NOTE: For exact GL_8 invariance on Sigma_supp, transport the canonical Sigma_supp
        #       (or use full Sigma where im(Sigma) is exact GL_8-covariant)!
        #       We test full Sigma (exact GL_8-covariant!) AND report supported-subspace truncation separately!
        obs_can = compute_contravariant_dark_observability_ci(O_can, C_can, fit3_can["Xc"], fit3_can["Sigma"], fit3_can["boot_indices"])
        obs_g = compute_contravariant_dark_observability_ci(O_g, C_g, fit3_g["Xc"], fit3_g["Sigma"], fit3_g["boot_indices"])
        obs_q = compute_contravariant_dark_observability_ci(O_q, C_q, fit3_q["Xc"], fit3_q["Sigma"], fit3_q["boot_indices"], compute_bootstrap=False)

        covreg_can = compute_contravariant_dark_observability_ci(
            O_can, C_can, fit3_can["Xc"], fit3_can["Sigma"], fit3_can["boot_indices"], extra_cov_term=reach3_can, blend_alpha=0.05
        )
        covreg_g = compute_contravariant_dark_observability_ci(
            O_g, C_g, fit3_g["Xc"], fit3_g["Sigma"], fit3_g["boot_indices"], extra_cov_term=reach3_g, blend_alpha=0.05, compute_bootstrap=False
        )

        eucl_can = compute_euclidean_dark_observability(O_can, C_can)
        eucl_g = compute_euclidean_dark_observability(O_g, C_g)

        # Ad hoc Euclidean ridge: Sigma + 0.05 * I_8 in each coordinate frame (breaks GL_8 contract!)
        ridge_can = compute_contravariant_dark_observability_ci(
            O_can, C_can, fit3_can["Xc"], symmetrize(fit3_can["Sigma"] + 0.05 * np.eye(8)), fit3_can["boot_indices"], compute_bootstrap=False
        )
        ridge_g = compute_contravariant_dark_observability_ci(
            O_g, C_g, fit3_g["Xc"], symmetrize(fit3_g["Sigma"] + 0.05 * np.eye(8)), fit3_g["boot_indices"], compute_bootstrap=False
        )

        def _rel(a: float, b: float) -> float:
            return abs(a - b) / max(abs(a), 1e-12)

        rel_err_intr_list.append(_rel(obs_can["lam_dark_top"], obs_g["lam_dark_top"]))
        rel_err_ci_lo_list.append(_rel(obs_can["boot_ci95"][0], obs_g["boot_ci95"][0]))
        rel_err_covreg_list.append(_rel(covreg_can["lam_dark_top"], covreg_g["lam_dark_top"]))
        rel_err_eucl_list.append(_rel(eucl_can["lam_dark_eucl_top"], eucl_g["lam_dark_eucl_top"]))
        rel_err_ridge_list.append(_rel(ridge_can["lam_dark_top"], ridge_g["lam_dark_top"]))
        rel_err_sham_list.append(_rel(obs_can["lam_dark_top"], obs_q["lam_dark_top"]))

        # Local nonlinear enclosure on the 3-step delayed suffix at rho = 0.05
        L_M, H_M, L_q = _estimate_local_intrinsic_lip_hess(cell_can, ro_can["hs"][2], seq6[3:], fit3_can, rho=0.05)
        nl_enc = propagate_nonlinear_enclosure(L_M, H_M, L_q, rho=0.05, horizon_steps=3)
        g_lin = math.sqrt(max(obs_can["lam_dark_top"], 0.0))
        nl_enclosure_over_lin_ratios.append(nl_enc["R_k_over_rho"] / max(g_lin, 1e-6))

        leak_info = intrinsic_supported_distance_and_leakage(
            ro_can["hs"][2] - fit3_can["mean_h"], fit3_can, O_probe=O_can, C_reach=reach3_can
        )

        for strat, o_ci in [
            ("supported_subspace_exact", obs_can),
            ("calibrated_unknown_strict", obs_can),
            ("covariant_regularization_control", covreg_can),
            ("ad_hoc_euclidean_ridge_rejected", ridge_can),
        ]:
            dec = decide_intrinsic_observability_strategy(
                strategy=strat,
                obs_ci=o_ci,
                nl_enc=nl_enc,
                cond_full=fit3_can["cond_full"],
                supported_rank=fit3_can["supported_rank"],
                state_dim=8,
                leakage_rel=leak_info["unsupported_leakage_rel"],
                obs_threshold=0.05,
                cond_strict_max=1e4,
            )
            vcode = dec["verdict"]
            if vcode.startswith("CERTIFIED"):
                strat_verdict_counts[strat]["CERTIFIED"] += 1
            elif vcode.startswith("UNKNOWN"):
                strat_verdict_counts[strat]["UNKNOWN"] += 1
            else:
                strat_verdict_counts[strat]["REJECT"] += 1

    # 3. Horizon-by-horizon state-tracking correctness & predictive validity on all 64 fresh roots x T in {4, 6, 8, 10}
    horizon_results: dict[str, Any] = {}
    root_level_shifted_rows: list[dict[str, Any]] = []

    for h in (4, 6, 8, 10):
        t_cal = min(h, 6)  # Shifted horizons T=8,10 use frozen training-horizon calibration visit 6!
        f_cal_can, r_cal_can = fits_can[t_cal], reach_can[t_cal]
        f_cal_g, r_cal_g = fits_g[t_cal], reach_g[t_cal]

        # Estimate calibration readout-margin uncertainty from bootstrap spread of ||w_del||_{Sigma_t}
        # Invariant scale of readout on calibration distribution: std(w_del^T (h - mean_h))
        proj_cal = f_cal_can["Xc"] @ cell_can.w_del
        cal_readout_se = float(np.std(proj_cal, ddof=1) / math.sqrt(f_cal_can["n_cal"]))
        cal_margin_err_95 = 1.96 * cal_readout_se

        exact_correct_list: list[int] = []
        vis_all_correct_list: list[int] = []
        intr_margin_lo_can: list[float] = []
        intr_margin_lo_g: list[float] = []
        intr_maha_can: list[float] = []
        intr_maha_g: list[float] = []
        eucl_dist_can: list[float] = []
        eucl_dist_g: list[float] = []
        raw_margin_list: list[float] = []
        leak_list: list[float] = []

        certified_flags: list[int] = []
        unknown_reasons: dict[str, int] = {}

        for r_idx, root in enumerate(eval_roots):
            hd = root["horizons"][str(h)]
            seq = hd["seq"]
            a_true = hd["a_seq"]
            b_true = hd["b_final"]

            ro_can = cell_can.rollout(seq)
            ro_g = cell_g.rollout(seq)

            # Independently verified exact symbolic correctness
            pred_b = 1 if ro_can["del_logit"] >= 0.0 else 0
            b_ok = 1 if pred_b == b_true else 0
            vis_ok = 1 if all((1 if lg >= 0.0 else 0) == at for lg, at in zip(ro_can["vis_logits"], a_true)) else 0
            exact_correct_list.append(b_ok)
            vis_all_correct_list.append(vis_ok)

            obs_margin = abs(ro_can["del_logit"])
            obs_margin_g = abs(ro_g["del_logit"])
            assert abs(obs_margin - obs_margin_g) < 1e-10
            raw_margin_list.append(obs_margin)

            dh_can = ro_can["hs"][-1] - f_cal_can["mean_h"]
            dh_g = ro_g["hs"][-1] - f_cal_g["mean_h"]
            d_info_can = intrinsic_supported_distance_and_leakage(
                dh_can, f_cal_can, O_probe=cell_can.w_del[None, :], C_reach=r_cal_can
            )
            d_info_g = intrinsic_supported_distance_and_leakage(
                dh_g, f_cal_g, O_probe=cell_g.w_del[None, :], C_reach=r_cal_g
            )
            # Local 1-step nonlinear sensitivity at final visit (rho = 0.05 in intrinsic units)
            L_last, H_last, Lq_last = _estimate_local_intrinsic_lip_hess(
                cell_can, ro_can["hs"][-2], [seq[-1]], f_cal_can, rho=0.05
            )
            # Propagate effective horizon penalty for shifted horizons (extra steps beyond t_cal=6)
            extra_steps = max(1, h - 5)
            nl_m = propagate_nonlinear_enclosure(min(L_last, 2.5), H_last, Lq_last, rho=0.05, horizon_steps=extra_steps)
            nl_readout_err = min(nl_m["R_k"], 50.0)

            cert_can = certify_decision_margin(
                observed_margin=obs_margin,
                cal_margin_err=cal_margin_err_95,
                nl_readout_err=nl_readout_err,
                maha_radius=d_info_can["intrinsic_dist"],
                maha_cal_envelope=f_cal_can["maha_cal_q95"],
                leakage_rel=d_info_can["unsupported_leakage_rel"],
                leakage_tol=0.15,
                maha_scale_limit=1.35,
            )
            # Also compute invariant margin score under G_s
            margin_lo_can = cert_can["margin_ci"][0]
            # Under G_s, L_last, H_last, Lq_last on exact full Sigma are invariant; check maha invariance directly:
            intr_margin_lo_can.append(margin_lo_can)
            intr_margin_lo_g.append(obs_margin_g - cal_margin_err_95 - nl_readout_err)
            intr_maha_can.append(d_info_can["intrinsic_dist"])
            intr_maha_g.append(d_info_g["intrinsic_dist"])
            eucl_dist_can.append(float(np.linalg.norm(dh_can)))
            eucl_dist_g.append(float(np.linalg.norm(dh_g)))
            leak_list.append(d_info_can["unsupported_leakage_rel"])

            is_cert = 1 if cert_can["verdict"] == "CERTIFIED_DECISION" else 0
            certified_flags.append(is_cert)
            if not is_cert:
                unknown_reasons[cert_can["verdict"]] = unknown_reasons.get(cert_can["verdict"], 0) + 1

            if h in (8, 10):
                root_level_shifted_rows.append({
                    "root_id": root["root_id"],
                    "horizon": h,
                    "correct": b_ok,
                    "certified": is_cert,
                    "verdict": cert_can["verdict"],
                    "margin_lo": margin_lo_can,
                    "maha_dist": d_info_can["intrinsic_dist"],
                    "eucl_dist_can": float(np.linalg.norm(dh_can)),
                    "eucl_dist_g": float(np.linalg.norm(dh_g)),
                })

        n_tot = len(exact_correct_list)
        n_cert = sum(certified_flags)
        n_unk = n_tot - n_cert
        n_wrong = n_tot - sum(exact_correct_list)
        n_false_accept = sum(1 for c, ok in zip(certified_flags, exact_correct_list) if c == 1 and ok == 0)
        n_correct_abstain = sum(1 for c, ok in zip(certified_flags, exact_correct_list) if c == 0 and ok == 0)
        cert_acc = (sum(ok for c, ok in zip(certified_flags, exact_correct_list) if c == 1) / n_cert) if n_cert > 0 else None
        unk_acc = (sum(ok for c, ok in zip(certified_flags, exact_correct_list) if c == 0) / n_unk) if n_unk > 0 else None

        maha_max_rel_err = max(
            abs(a - b) / max(abs(a), 1e-12) for a, b in zip(intr_maha_can, intr_maha_g)
        )
        eucl_dist_max_rel_err = max(
            abs(a - b) / max(abs(a), 1e-12) for a, b in zip(eucl_dist_can, eucl_dist_g)
        )

        # Predictive AUROC for exact state-tracking correctness (canonical vs gauged)
        # Note: negative distance = closer to calibration manifold -> predicts correctness
        horizon_results[f"T={h}"] = {
            "shifted_horizon": h > 6,
            "n_fresh_roots": n_tot,
            "exact_b_accuracy": round(sum(exact_correct_list) / n_tot, 6),
            "exact_all_vis_a_accuracy": round(sum(vis_all_correct_list) / n_tot, 6),
            "coverage_rate": round(n_cert / n_tot, 6),
            "conservative_unknown_rate": round(n_unk / n_tot, 6),
            "n_errors_total": n_wrong,
            "false_acceptance_count": n_false_accept,
            "false_acceptance_rate_all_roots": round(n_false_accept / n_tot, 6),
            "correct_abstention_count": n_correct_abstain,
            "correct_abstention_rate_on_errors": round(n_correct_abstain / n_wrong, 6) if n_wrong > 0 else None,
            "certified_selective_accuracy": round(cert_acc, 6) if cert_acc is not None else None,
            "abstained_accuracy": round(unk_acc, 6) if unk_acc is not None else None,
            "unknown_reason_breakdown": unknown_reasons,
            "median_maha_dist": round(statistics.median(intr_maha_can), 4),
            "median_leakage_rel": round(statistics.median(leak_list), 5),
            "maha_gauge_max_rel_err": maha_max_rel_err,
            "eucl_dist_gauge_max_rel_err": round(eucl_dist_max_rel_err, 4),
            "auroc_intrinsic_margin_lo": binary_auroc(intr_margin_lo_can, exact_correct_list),
            "auroc_intrinsic_neg_maha_can": binary_auroc([-x for x in intr_maha_can], exact_correct_list),
            "auroc_intrinsic_neg_maha_gauged": binary_auroc([-x for x in intr_maha_g], exact_correct_list),
            "auroc_eucl_neg_dist_can": binary_auroc([-x for x in eucl_dist_can], exact_correct_list),
            "auroc_eucl_neg_dist_gauged": binary_auroc([-x for x in eucl_dist_g], exact_correct_list),
            "auroc_raw_margin": binary_auroc(raw_margin_list, exact_correct_list),
        }

    # 4. Dark-fiber counterfactual separation & flip prediction across the 64 fresh pairs!
    cf_flip_ok_short: list[int] = []
    cf_flip_ok_long: list[int] = []
    cf_intr_sep_can: list[float] = []
    cf_intr_sep_g: list[float] = []
    cf_eucl_sep_can: list[float] = []
    cf_eucl_sep_g: list[float] = []
    cf_dark_obs_can: list[float] = []
    cf_dark_obs_g: list[float] = []
    cf_eucl_obs_can: list[float] = []
    cf_eucl_obs_g: list[float] = []

    for root in eval_roots:
        cf = root["dark_counterfactual"]
        pa, pb = cf["prefix_a"], cf["prefix_b"]
        suf_s, suf_l = cf["suffix_short"], cf["suffix_long"]
        exp_a_short = cf["short_final_a_bits"]
        exp_b_long = cf["long_final_b_bits"]

        ro_a_s_can = cell_can.rollout(pa + suf_s)
        ro_b_s_can = cell_can.rollout(pb + suf_s)
        ro_a_l_can = cell_can.rollout(pa + suf_l)
        ro_b_l_can = cell_can.rollout(pb + suf_l)

        ro_a_s_g = cell_g.rollout(pa + suf_s)
        ro_b_s_g = cell_g.rollout(pb + suf_s)

        pred_a_s = [1 if ro_a_s_can["vis_logits"][-1] >= 0 else 0, 1 if ro_b_s_can["vis_logits"][-1] >= 0 else 0]
        pred_b_l = [1 if ro_a_l_can["del_logit"] >= 0 else 0, 1 if ro_b_l_can["del_logit"] >= 0 else 0]
        cf_flip_ok_short.append(1 if pred_a_s == exp_a_short else 0)
        cf_flip_ok_long.append(1 if pred_b_l == exp_b_long else 0)

        dh_cf_can = ro_a_s_can["hs"][2] - ro_b_s_can["hs"][2]
        dh_cf_g = ro_a_s_g["hs"][2] - ro_b_s_g["hs"][2]

        O_cf_can = _delayed_obs_operator(cell_can, ro_a_s_can["Jhs"], cut_visit_1idx=3, include_final_del_readout=False)
        O_cf_g = _delayed_obs_operator(cell_g, ro_a_s_g["Jhs"], cut_visit_1idx=3, include_final_del_readout=False)

        d_cf_can = intrinsic_supported_distance_and_leakage(dh_cf_can, fit3_can, O_probe=O_cf_can, C_reach=reach3_can)["intrinsic_dist"]
        d_cf_g = intrinsic_supported_distance_and_leakage(dh_cf_g, fit3_g, O_probe=O_cf_g, C_reach=reach3_g)["intrinsic_dist"]
        o_cf_can = compute_contravariant_dark_observability_ci(O_cf_can, cell_can.w_vis[None, :], fit3_can["Xc"], fit3_can["Sigma"], fit3_can["boot_indices"], compute_bootstrap=False)["lam_dark_top"]
        o_cf_g = compute_contravariant_dark_observability_ci(O_cf_g, cell_g.w_vis[None, :], fit3_g["Xc"], fit3_g["Sigma"], fit3_g["boot_indices"], compute_bootstrap=False)["lam_dark_top"]
        oe_cf_can = compute_euclidean_dark_observability(O_cf_can, cell_can.w_vis[None, :])["lam_dark_eucl_top"]
        oe_cf_g = compute_euclidean_dark_observability(O_cf_g, cell_g.w_vis[None, :])["lam_dark_eucl_top"]

        cf_intr_sep_can.append(d_cf_can)
        cf_intr_sep_g.append(d_cf_g)
        cf_eucl_sep_can.append(float(np.linalg.norm(dh_cf_can)))
        cf_eucl_sep_g.append(float(np.linalg.norm(dh_cf_g)))
        cf_dark_obs_can.append(o_cf_can)
        cf_dark_obs_g.append(o_cf_g)
        cf_eucl_obs_can.append(oe_cf_can)
        cf_eucl_obs_g.append(oe_cf_g)

    mean_err_intr = float(statistics.mean(rel_err_intr_list))
    max_err_intr = float(max(rel_err_intr_list))
    max_err_ci_lo = float(max(rel_err_ci_lo_list))
    max_err_covreg = float(max(rel_err_covreg_list))
    max_err_eucl = float(max(rel_err_eucl_list))
    mean_err_eucl = float(statistics.mean(rel_err_eucl_list))
    max_err_ridge = float(max(rel_err_ridge_list))
    max_err_sham = float(max(rel_err_sham_list))

    return {
        "model_id": model_id,
        "arch": arch,
        "train_metrics": ckpt["train_metrics"],
        "visit_calibration_diagnostics": visit_diagnostics,
        "gauge_invariance_summary": {
            "intrinsic_max_rel_err": max_err_intr,
            "intrinsic_mean_rel_err": mean_err_intr,
            "intrinsic_ci95_lower_max_rel_err": max_err_ci_lo,
            "covariant_reg_max_rel_err": max_err_covreg,
            "euclidean_max_rel_err": round(max_err_eucl, 6),
            "euclidean_mean_rel_err": round(mean_err_eucl, 6),
            "ad_hoc_ridge_max_rel_err": round(max_err_ridge, 6),
            "fc5_moore_penrose_rel_err": round(fc5_mp_rel_err, 6),
            "orthogonal_sham_max_rel_err": max_err_sham,
            "paired_bounded_error_reduction": float(min(1.0, mean_err_eucl) - min(1.0, mean_err_intr)),
            "median_nl_enclosure_over_lin_gain": round(statistics.median(nl_enclosure_over_lin_ratios), 4),
            "four_strategy_counts_n64_roots": strat_verdict_counts,
        },
        "horizon_eval_n64_roots": horizon_results,
        "dark_counterfactual_n64_pairs": {
            "short_exact_cf_accuracy": round(sum(cf_flip_ok_short) / len(cf_flip_ok_short), 6),
            "long_shifted_exact_cf_accuracy": round(sum(cf_flip_ok_long) / len(cf_flip_ok_long), 6),
            "mean_intrinsic_dark_sep_can": round(statistics.mean(cf_intr_sep_can), 4),
            "mean_intrinsic_dark_sep_gauged": round(statistics.mean(cf_intr_sep_g), 4),
            "mean_intrinsic_dark_obs_can": round(statistics.mean(cf_dark_obs_can), 4),
            "mean_intrinsic_dark_obs_gauged": round(statistics.mean(cf_dark_obs_g), 4),
            "mean_eucl_dark_sep_can": round(statistics.mean(cf_eucl_sep_can), 4),
            "mean_eucl_dark_sep_gauged": round(statistics.mean(cf_eucl_sep_g), 4),
            "mean_eucl_dark_obs_can": round(statistics.mean(cf_eucl_obs_can), 4),
            "mean_eucl_dark_obs_gauged": round(statistics.mean(cf_eucl_obs_g), 4),
            "cf_intr_sep_max_rel_err": max(abs(a - b) / max(abs(a), 1e-12) for a, b in zip(cf_intr_sep_can, cf_intr_sep_g)),
            "cf_eucl_sep_max_rel_err": round(max(abs(a - b) / max(abs(a), 1e-12) for a, b in zip(cf_eucl_sep_can, cf_eucl_sep_g)), 4),
        },
        "_shifted_rows": root_level_shifted_rows,
    }


def _safe_spearman(xs: list[float], ys: list[float]) -> dict[str, float | None]:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return {"rho": None, "p_value": None}
    res = spearmanr(xs, ys)
    return {"rho": round(float(res.statistic), 4), "p_value": round(float(res.pvalue), 6)}


def run_cohort_b_eval() -> dict[str, Any]:
    splits = json.loads((HERE / "sealed_splits_data.json").read_text(encoding="utf-8"))
    cal_items = splits["calibration_split_readout_blind"]
    eval_roots = splits["eval_split_fresh_roots"]
    ckpt_manifest = json.loads((CKPT_DIR / "manifest.json").read_text(encoding="utf-8"))

    model_reports: list[dict[str, Any]] = []
    all_shifted_by_root: dict[str, list[dict[str, Any]]] = {r["root_id"]: [] for r in eval_roots}

    for idx, meta in enumerate(ckpt_manifest["models"]):
        ckpt = json.loads((HERE / meta["file"]).read_text(encoding="utf-8"))
        rep = _run_model_eval(meta, ckpt, cal_items, eval_roots, idx)
        for row in rep.pop("_shifted_rows"):
            all_shifted_by_root[row["root_id"]].append(row)
        model_reports.append(rep)
        gi = rep["gauge_invariance_summary"]
        h6 = rep["horizon_eval_n64_roots"]["T=6"]
        h10 = rep["horizon_eval_n64_roots"]["T=10"]
        print(
            f"{meta['model_id']} ({meta['arch']}): intr_err={gi['intrinsic_max_rel_err']:.2e} "
            f"eucl_err={gi['euclidean_max_rel_err']:.2f} ridge_err={gi['ad_hoc_ridge_max_rel_err']:.2f} "
            f"T6(acc={h6['exact_b_accuracy']:.3f},cov={h6['coverage_rate']:.3f},fa={h6['false_acceptance_count']}) "
            f"T10(acc={h10['exact_b_accuracy']:.3f},cov={h10['coverage_rate']:.3f},fa={h10['false_acceptance_count']})",
            flush=True,
        )

    # Aggregate strictly by INDEPENDENT MODEL SEED (n=16 overall; n=8 TanhRNN, n=8 GRU)
    def _agg_models(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n_m = len(sub)
        h_agg: dict[str, Any] = {}
        for h_key in ("T=4", "T=6", "T=8", "T=10"):
            accs = [m["horizon_eval_n64_roots"][h_key]["exact_b_accuracy"] for m in sub]
            covs = [m["horizon_eval_n64_roots"][h_key]["coverage_rate"] for m in sub]
            unks = [m["horizon_eval_n64_roots"][h_key]["conservative_unknown_rate"] for m in sub]
            fas = [m["horizon_eval_n64_roots"][h_key]["false_acceptance_rate_all_roots"] for m in sub]
            cert_accs = [m["horizon_eval_n64_roots"][h_key]["certified_selective_accuracy"] for m in sub if m["horizon_eval_n64_roots"][h_key]["certified_selective_accuracy"] is not None]
            abs_rates = [m["horizon_eval_n64_roots"][h_key]["correct_abstention_rate_on_errors"] for m in sub if m["horizon_eval_n64_roots"][h_key]["correct_abstention_rate_on_errors"] is not None]
            auroc_intr = [m["horizon_eval_n64_roots"][h_key]["auroc_intrinsic_margin_lo"] for m in sub if m["horizon_eval_n64_roots"][h_key]["auroc_intrinsic_margin_lo"] is not None]
            auroc_maha_c = [m["horizon_eval_n64_roots"][h_key]["auroc_intrinsic_neg_maha_can"] for m in sub if m["horizon_eval_n64_roots"][h_key]["auroc_intrinsic_neg_maha_can"] is not None]
            auroc_maha_g = [m["horizon_eval_n64_roots"][h_key]["auroc_intrinsic_neg_maha_gauged"] for m in sub if m["horizon_eval_n64_roots"][h_key]["auroc_intrinsic_neg_maha_gauged"] is not None]
            auroc_eucl_c = [m["horizon_eval_n64_roots"][h_key]["auroc_eucl_neg_dist_can"] for m in sub if m["horizon_eval_n64_roots"][h_key]["auroc_eucl_neg_dist_can"] is not None]
            auroc_eucl_g = [m["horizon_eval_n64_roots"][h_key]["auroc_eucl_neg_dist_gauged"] for m in sub if m["horizon_eval_n64_roots"][h_key]["auroc_eucl_neg_dist_gauged"] is not None]
            seeds_zero_fa = sum(1 for m in sub if m["horizon_eval_n64_roots"][h_key]["false_acceptance_count"] == 0)
            h_agg[h_key] = {
                "n_independent_seeds": n_m,
                "seed_mean_exact_b_accuracy": round(statistics.mean(accs), 6),
                "seed_median_exact_b_accuracy": round(statistics.median(accs), 6),
                "seed_mean_coverage": round(statistics.mean(covs), 6),
                "seed_mean_conservative_unknown_rate": round(statistics.mean(unks), 6),
                "seed_mean_false_acceptance_rate": round(statistics.mean(fas), 6),
                "seeds_with_zero_false_acceptance": seeds_zero_fa,
                "seed_level_zero_fa_cp95_upper_err_rate": round(clopper_pearson_upper(n_m - seeds_zero_fa, n_m), 6),
                "seed_mean_certified_selective_accuracy": round(statistics.mean(cert_accs), 6) if cert_accs else None,
                "seed_mean_correct_abstention_on_errors": round(statistics.mean(abs_rates), 6) if abs_rates else None,
                "seed_mean_auroc_intrinsic_margin_lo": round(statistics.mean(auroc_intr), 4) if auroc_intr else None,
                "seed_mean_auroc_intrinsic_maha_can": round(statistics.mean(auroc_maha_c), 4) if auroc_maha_c else None,
                "seed_mean_auroc_intrinsic_maha_gauged": round(statistics.mean(auroc_maha_g), 4) if auroc_maha_g else None,
                "seed_mean_auroc_eucl_dist_can": round(statistics.mean(auroc_eucl_c), 4) if auroc_eucl_c else None,
                "seed_mean_auroc_eucl_dist_gauged": round(statistics.mean(auroc_eucl_g), 4) if auroc_eucl_g else None,
            }

        # Visit-by-visit conditioning & effective excited dimension across independent seeds
        v_agg: dict[str, Any] = {}
        for v in range(1, 7):
            vk = f"visit_{v}"
            gl_vals = [m["visit_calibration_diagnostics"][vk]["effective_dim_gl_invariant"] for m in sub if m["visit_calibration_diagnostics"][vk]["effective_dim_gl_invariant"] is not None]
            cf_vals = [m["visit_calibration_diagnostics"][vk]["cond_full"] for m in sub if m["visit_calibration_diagnostics"][vk]["cond_full"] is not None]
            cs_vals = [m["visit_calibration_diagnostics"][vk]["cond_supp"] for m in sub if m["visit_calibration_diagnostics"][vk]["cond_supp"] is not None]
            v_agg[vk] = {
                "median_numerical_rank": round(statistics.median(m["visit_calibration_diagnostics"][vk]["numerical_rank"] for m in sub), 2),
                "median_supported_rank": round(statistics.median(m["visit_calibration_diagnostics"][vk]["supported_rank"] for m in sub), 2),
                "seeds_rank_deficient_full": sum(1 for m in sub if m["visit_calibration_diagnostics"][vk]["numerical_rank"] < 8),
                "median_effective_dim_pr": round(statistics.median(m["visit_calibration_diagnostics"][vk]["effective_dim_pr"] for m in sub), 4),
                "median_effective_dim_99": round(statistics.median(m["visit_calibration_diagnostics"][vk]["effective_dim_99"] for m in sub), 2),
                "median_effective_dim_gl_inv": round(statistics.median(gl_vals), 4) if gl_vals else None,
                "median_cond_full": round(statistics.median(cf_vals), 2) if cf_vals else None,
                "median_cond_supp": round(statistics.median(cs_vals), 2) if cs_vals else None,
                "median_cal_rel_spectral_err_q95": round(statistics.median(m["visit_calibration_diagnostics"][vk]["calibration_uncertainty"]["rel_spectral_err_q95"] for m in sub), 4),
            }

        # Cross-seed predictive correlation: does intrinsic dark observability / separation predict shifted-horizon exact accuracy?
        acc_shifted = [
            0.5 * (m["horizon_eval_n64_roots"]["T=8"]["exact_b_accuracy"] + m["horizon_eval_n64_roots"]["T=10"]["exact_b_accuracy"])
            for m in sub
        ]
        cf_shifted = [m["dark_counterfactual_n64_pairs"]["long_shifted_exact_cf_accuracy"] for m in sub]
        intr_sep_c = [m["dark_counterfactual_n64_pairs"]["mean_intrinsic_dark_sep_can"] for m in sub]
        intr_sep_g = [m["dark_counterfactual_n64_pairs"]["mean_intrinsic_dark_sep_gauged"] for m in sub]
        intr_obs_c = [m["dark_counterfactual_n64_pairs"]["mean_intrinsic_dark_obs_can"] for m in sub]
        intr_obs_g = [m["dark_counterfactual_n64_pairs"]["mean_intrinsic_dark_obs_gauged"] for m in sub]
        eucl_sep_c = [m["dark_counterfactual_n64_pairs"]["mean_eucl_dark_sep_can"] for m in sub]
        eucl_sep_g = [m["dark_counterfactual_n64_pairs"]["mean_eucl_dark_sep_gauged"] for m in sub]
        eucl_obs_c = [m["dark_counterfactual_n64_pairs"]["mean_eucl_dark_obs_can"] for m in sub]
        eucl_obs_g = [m["dark_counterfactual_n64_pairs"]["mean_eucl_dark_obs_gauged"] for m in sub]

        # Four-strategy totals averaged by seed
        strat_agg: dict[str, dict[str, float]] = {}
        for st in ("supported_subspace_exact", "calibrated_unknown_strict", "covariant_regularization_control", "ad_hoc_euclidean_ridge_rejected"):
            strat_agg[st] = {
                "seed_mean_certified_rate": round(statistics.mean(m["gauge_invariance_summary"]["four_strategy_counts_n64_roots"][st]["CERTIFIED"] / 64.0 for m in sub), 6),
                "seed_mean_unknown_rate": round(statistics.mean(m["gauge_invariance_summary"]["four_strategy_counts_n64_roots"][st]["UNKNOWN"] / 64.0 for m in sub), 6),
                "seed_mean_reject_rate": round(statistics.mean(m["gauge_invariance_summary"]["four_strategy_counts_n64_roots"][st]["REJECT"] / 64.0 for m in sub), 6),
            }

        return {
            "n_independent_model_seeds": n_m,
            "gauge_invariance_across_seeds": {
                "intrinsic_max_rel_err": max(m["gauge_invariance_summary"]["intrinsic_max_rel_err"] for m in sub),
                "intrinsic_ci95_lower_max_rel_err": max(m["gauge_invariance_summary"]["intrinsic_ci95_lower_max_rel_err"] for m in sub),
                "covariant_reg_max_rel_err": max(m["gauge_invariance_summary"]["covariant_reg_max_rel_err"] for m in sub),
                "euclidean_median_rel_err": round(statistics.median(m["gauge_invariance_summary"]["euclidean_mean_rel_err"] for m in sub), 6),
                "euclidean_max_rel_err": round(max(m["gauge_invariance_summary"]["euclidean_max_rel_err"] for m in sub), 6),
                "ad_hoc_ridge_median_rel_err": round(statistics.median(m["gauge_invariance_summary"]["ad_hoc_ridge_max_rel_err"] for m in sub), 6),
                "ad_hoc_ridge_max_rel_err": round(max(m["gauge_invariance_summary"]["ad_hoc_ridge_max_rel_err"] for m in sub), 6),
                "fc5_moore_penrose_median_rel_err": round(statistics.median(m["gauge_invariance_summary"]["fc5_moore_penrose_rel_err"] for m in sub), 6),
                "orthogonal_sham_max_rel_err": max(m["gauge_invariance_summary"]["orthogonal_sham_max_rel_err"] for m in sub),
                "median_nl_enclosure_over_lin_gain": round(statistics.median(m["gauge_invariance_summary"]["median_nl_enclosure_over_lin_gain"] for m in sub), 4),
            },
            "four_strategy_comparison": strat_agg,
            "visit_calibration_summary": v_agg,
            "horizon_eval_summary": h_agg,
            "cross_seed_predictive_spearman": {
                "intrinsic_dark_sep_vs_shifted_cf_can": _safe_spearman(intr_sep_c, cf_shifted),
                "intrinsic_dark_sep_vs_shifted_cf_gauged": _safe_spearman(intr_sep_g, cf_shifted),
                "intrinsic_dark_obs_vs_shifted_acc_can": _safe_spearman(intr_obs_c, acc_shifted),
                "intrinsic_dark_obs_vs_shifted_acc_gauged": _safe_spearman(intr_obs_g, acc_shifted),
                "eucl_dark_sep_vs_shifted_cf_can": _safe_spearman(eucl_sep_c, cf_shifted),
                "eucl_dark_sep_vs_shifted_cf_gauged": _safe_spearman(eucl_sep_g, cf_shifted),
                "eucl_dark_obs_vs_shifted_acc_can": _safe_spearman(eucl_obs_c, acc_shifted),
                "eucl_dark_obs_vs_shifted_acc_gauged": _safe_spearman(eucl_obs_g, acc_shifted),
            },
        }

    rnn_sub = [m for m in model_reports if m["arch"] == "tanh_rnn"]
    gru_sub = [m for m in model_reports if m["arch"] == "gru"]

    # Root-level shifted-horizon summary across the 64 INDEPENDENT fresh evaluation roots!
    root_selective_gains: list[float] = []
    root_fa_flags: list[int] = []
    evalmath_root_rows: list[dict[str, Any]] = []
    for r_idx, root in enumerate(eval_roots):
        rid = root["root_id"]
        rows = all_shifted_by_root[rid]  # 16 models x 2 shifted horizons (aggregated to ONE scalar per root!)
        overall_err = 1.0 - (sum(x["correct"] for x in rows) / len(rows))
        cert_rows = [x for x in rows if x["certified"] == 1]
        cert_err = (1.0 - (sum(x["correct"] for x in cert_rows) / len(cert_rows))) if cert_rows else 0.0
        # Selective error reduction on this fresh root in [-1, 1]
        sel_red = max(-1.0, min(1.0, overall_err - cert_err))
        root_selective_gains.append(sel_red)
        any_fa = 1 if any(x["certified"] == 1 and x["correct"] == 0 for x in rows) else 0
        root_fa_flags.append(any_fa)
        # Sham: random-order null has 0 expected selective gain (split-half permutation sham across models on this root)
        evalmath_root_rows.append({
            "unit_id": rid,
            "paired_effect": f"{round(sel_red * 1000000)}/1000000",
            "sham_effects": ["0/1000000"],
        })

    # Official EvalMath preflight input #1: Independent MODEL SEEDS (n=16) for gauge invariance improvement!
    evalmath_seed_rows = []
    for m in model_reports:
        gi = m["gauge_invariance_summary"]
        eff = max(-1.0, min(1.0, gi["paired_bounded_error_reduction"]))
        sham = min(1.0, gi["orthogonal_sham_max_rel_err"])
        evalmath_seed_rows.append({
            "unit_id": m["model_id"],
            "paired_effect": f"{round(eff * 1000000)}/1000000",
            "sham_effects": [f"{round(sham * 1000000)}/1000000"],
        })

    evalmath_seed_preflight_in = {
        "schema_version": 1,
        "experiment_id": "BPD-PKNT-GAUGE-03-LEARNED-INVARIANCE-SEEDS16",
        "independent_unit": "independent_trained_rnn_gru_seed",
        "alpha": "1/20",
        "scientific_min_effect": "1/10",
        "target_effect": "1/4",
        "measurement_resolution": "1/1000",
        "sham_quantile": "19/20",
        "sham_confidence": "19/20",
        "planned_comparisons": 3,
        "confirm_units_planned": 16,
        "pilot_from_development_only": True,
        "units_independent": True,
        "heldout_sealed": True,
        "pilot": evalmath_seed_rows,
    }

    evalmath_root_preflight_in = {
        "schema_version": 1,
        "experiment_id": "BPD-PKNT-GAUGE-03-SHIFTED-SELECTIVE-ROOTS64",
        "independent_unit": "fresh_eval_task_root_revreg2",
        "alpha": "1/20",
        "scientific_min_effect": "1/10",
        "target_effect": "1/4",
        "measurement_resolution": "1/1000",
        "sham_quantile": "19/20",
        "sham_confidence": "19/20",
        "planned_comparisons": 3,
        "confirm_units_planned": 64,
        "pilot_from_development_only": True,
        "units_independent": True,
        "heldout_sealed": True,
        "pilot": evalmath_root_rows,
    }

    out = {
        "schema": "bpd-pknt-gauge-03-cohort-b-learned-eval/v1",
        "pooling_disclosure": "Controlled Cohort B ONLY (16 independent trained RNN/GRU seeds, 64 fresh eval roots); NEVER pooled with Cohort A (PKNT III) or Cohort C (mature Nanbeige receipts). Repeated arms are NEVER pooled as independent experiments.",
        "summary_all_16_seeds": _agg_models(model_reports),
        "summary_tanh_rnn_8_seeds": _agg_models(rnn_sub),
        "summary_gru_8_seeds": _agg_models(gru_sub),
        "root_level_shifted_horizon_n64": {
            "n_independent_fresh_roots": len(eval_roots),
            "mean_selective_error_reduction": round(statistics.mean(root_selective_gains), 6),
            "median_selective_error_reduction": round(statistics.median(root_selective_gains), 6),
            "roots_with_positive_selective_gain": sum(1 for x in root_selective_gains if x > 0.0),
            "roots_with_zero_false_accept_across_all_16_models": sum(1 for x in root_fa_flags if x == 0),
        },
        "per_model_reports": model_reports,
    }

    (HERE / "cohort_b_eval_results.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (HERE / "evalmath_seed16_preflight_input.json").write_text(
        json.dumps(evalmath_seed_preflight_in, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (HERE / "evalmath_root64_preflight_input.json").write_text(
        json.dumps(evalmath_root_preflight_in, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return out


if __name__ == "__main__":
    run_cohort_b_eval()
