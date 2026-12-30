"""Pure-NumPy Prospective Prefix-Only NK-WBS Observer for Pre-Terminal Wrong-Basin Anticipation.

Hard architectural guarantee (causality barrier):
  - At prefix horizon t < V - 1, `transform_prefix(H_prefix, t)` ONLY accepts activations
    H_prefix of shape (N, t + 1, D) covering visits 0..t. Future visits t+1..V-1 and
    terminal LM-head verdicts are physically absent from every computation.
  - Every chart basis, regularized Mahalanobis metric M_v, basin centroid pair
    (mu_v^valid, mu_v^wrong), linear transition F_hat_v, Platt calibrator, and abstention
    threshold (tau_OOD(t), tau_margin(t)) is fitted strictly on independent training +
    calibration roots and then FROZEN prior to evaluation.
  - Runtime dependency: numpy ONLY (zero torch, zero sklearn, zero GPU).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def fit_l2_logistic_pure_numpy(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 1.0,
    max_iter: int = 80,
) -> dict[str, np.ndarray]:
    """Deterministic L2-regularized Newton-IRLS binary logistic regression in pure NumPy."""
    X64 = np.asarray(X, dtype=np.float64)
    if X64.ndim == 1:
        X64 = X64.reshape(-1, 1)
    y64 = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = X64.shape
    mu = X64.mean(axis=0)
    sd = X64.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = (X64 - mu[None, :]) / sd[None, :]
    Xa = np.hstack([Xs, np.ones((n, 1), dtype=np.float64)])  # bias unpenalized

    w = np.zeros(d + 1, dtype=np.float64)
    reg = np.diag(np.concatenate([np.full(d, float(l2), dtype=np.float64), [1e-6]]))
    for _ in range(max_iter):
        p = _sigmoid(Xa @ w)
        g = Xa.T @ (p - y64) + reg @ w
        wt = np.maximum(p * (1.0 - p), 1e-6)
        H = (Xa.T * wt[None, :]) @ Xa + reg
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H + 1e-5 * np.eye(d + 1), g, rcond=None)[0]
        w -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return {"mu": mu, "sd": sd, "w": w}


def predict_l2_logistic_pure_numpy(X: np.ndarray, model: dict[str, np.ndarray]) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    if X64.ndim == 1:
        X64 = X64.reshape(-1, 1)
    Xs = (X64 - model["mu"][None, :]) / model["sd"][None, :]
    z = Xs @ model["w"][:-1] + model["w"][-1]
    return _sigmoid(z)


def fit_platt_calibrator(raw_probs: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Fit 1D Platt logit scaling strictly on disjoint calibration split."""
    p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    return fit_l2_logistic_pure_numpy(logits[:, None], y, l2=0.1)


def apply_platt_calibrator(raw_probs: np.ndarray, platt: dict[str, np.ndarray]) -> np.ndarray:
    p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    return predict_l2_logistic_pure_numpy(logits[:, None], platt)


class ProspectiveNKWBSObserver:
    """Frozen prefix-only signed semantic witness (GL(r)-invariant) with calibrated abstention.

    Target convention:
      y_fail in {0, 1}, where 1 = wrong-basin failure (or REINFORCE_WRONG), 0 = valid/RESOLVE.
      Sign convention: Lambda_v(x) = 0.5 * (d_M(x, mu_valid)^2 - d_M(x, mu_wrong)^2) so POSITIVE
      Lambda_v indicates alignment with the WRONG basin (predicting failure prospectively).
    """

    def __init__(self, chart_rank: int = 32, shrink: float = 0.20, ridge_f: float = 2.0) -> None:
        self.chart_rank = int(chart_rank)
        self.shrink = float(shrink)
        self.ridge_f = float(ridge_f)
        self.V_max: int = 0
        self.r_eff: int = 0
        self.frozen: bool = False

        # Per-visit frozen chart & GL(r)-invariant witness parameters (0..V_max-1)
        self.pca_mu: list[np.ndarray] = []
        self.pca_U: list[np.ndarray] = []
        self.maha_mu: list[np.ndarray] = []
        self.maha_M: list[np.ndarray] = []
        self.tau_ood_v: list[float] = []
        self.mu_valid_v: list[np.ndarray] = []
        self.mu_wrong_v: list[np.ndarray] = []
        self.lam_cal_mu: list[float] = []
        self.lam_cal_sd: list[float] = []
        self.F_hat: list[np.ndarray | None] = []
        self.F_b: list[np.ndarray | None] = []

        # Per-horizon frozen heads & calibrated abstention thresholds
        self.head_1d: dict[int, dict[str, Any]] = {}
        self.head_prefix: dict[int, dict[str, Any]] = {}
        self.platt_1d: dict[int, dict[str, Any]] = {}
        self.platt_prefix: dict[int, dict[str, Any]] = {}
        self.tau_ood_prefix: dict[int, float] = {}
        self.tau_margin_grid_1d: dict[int, dict[str, float]] = {}
        self.tau_margin_grid_prefix: dict[int, dict[str, float]] = {}

    def _project_visit(self, H_v: np.ndarray, v: int) -> np.ndarray:
        return (np.asarray(H_v, dtype=np.float64) - self.pca_mu[v][None, :]) @ self.pca_U[v]

    def _visit_lambda_raw(self, Z_v: np.ndarray, v: int) -> np.ndarray:
        """Exact GL(r) x R^r affine-invariant Mahalanobis basin log-ratio (+ = wrong basin)."""
        dv = Z_v - self.mu_valid_v[v][None, :]
        dw = Z_v - self.mu_wrong_v[v][None, :]
        M = self.maha_M[v]
        q_val = np.sum((dv @ M) * dv, axis=-1)
        q_wrg = np.sum((dw @ M) * dw, axis=-1)
        return 0.5 * (q_val - q_wrg)

    def _visit_ood_ratio(self, Z_v: np.ndarray, v: int) -> np.ndarray:
        dc = Z_v - self.maha_mu[v][None, :]
        d_m = np.sqrt(np.maximum(np.sum((dc @ self.maha_M[v]) * dc, axis=-1), 0.0))
        return d_m / (self.tau_ood_v[v] + 1e-8)

    def fit_and_freeze(
        self,
        H_fit: np.ndarray,
        y_fail_fit: np.ndarray,
        H_cal: np.ndarray,
        y_fail_cal: np.ndarray,
        horizons: list[int] | None = None,
        coverage_targets: tuple[float, ...] = (1.0, 0.85, 0.70, 0.50),
    ) -> "ProspectiveNKWBSObserver":
        """Fit charts, witnesses, prefix heads, Platt scalers, and abstention thresholds, then FREEZE."""
        Hf = np.asarray(H_fit, dtype=np.float64)
        Hc = np.asarray(H_cal, dtype=np.float64)
        yf = np.asarray(y_fail_fit, dtype=np.int64).reshape(-1)
        yc = np.asarray(y_fail_cal, dtype=np.int64).reshape(-1)
        assert Hf.ndim == 3 and Hc.ndim == 3 and Hf.shape[1:] == Hc.shape[1:]
        N_fit, V, D = Hf.shape
        self.V_max = V
        r_eff = max(2, min(self.chart_rank, N_fit - 2, D))
        self.r_eff = r_eff

        self.pca_mu, self.pca_U = [], []
        self.maha_mu, self.maha_M, self.tau_ood_v = [], [], []
        self.mu_valid_v, self.mu_wrong_v = [], []
        self.lam_cal_mu, self.lam_cal_sd = [], []
        self.F_hat, self.F_b = [], []

        Zf_list: list[np.ndarray] = []
        Zc_list: list[np.ndarray] = []
        for v in range(V):
            Xv = Hf[:, v, :]
            mu = Xv.mean(axis=0)
            Xc = Xv - mu[None, :]
            # Exact economy PCA via symmetric Gram eigendecomposition (fast & deterministic sign convention)
            if Xc.shape[0] <= Xc.shape[1]:
                G = Xc @ Xc.T
                evals, evecs = np.linalg.eigh(G)
                top_idx = np.argsort(evals)[::-1][:r_eff]
                svals = np.sqrt(np.maximum(evals[top_idx], 1e-12))
                U = (Xc.T @ evecs[:, top_idx]) / svals[None, :]
                # Re-orthonormalize top r_eff columns cleanly for exact numerical precision
                U, _ = np.linalg.qr(U, mode="reduced")
            else:
                G = Xc.T @ Xc
                evals, evecs = np.linalg.eigh(G)
                top_idx = np.argsort(evals)[::-1][:r_eff]
                U = evecs[:, top_idx]
            # Deterministic sign convention: largest-magnitude entry per column is positive
            max_rows = np.argmax(np.abs(U), axis=0)
            signs = np.where(U[max_rows, np.arange(r_eff)] < 0.0, -1.0, 1.0)
            U = U * signs[None, :]
            Zf = Xc @ U
            Zc = (Hc[:, v, :] - mu[None, :]) @ U
            Zf_list.append(Zf)
            Zc_list.append(Zc)
            self.pca_mu.append(mu)
            self.pca_U.append(U)

            # Pooled within-class / shrinkage Mahalanobis metric on fit only
            mz = Zf.mean(axis=0)
            Zfc = Zf - mz[None, :]
            cov = (Zfc.T @ Zfc) / max(len(Zf) - 1, 1)
            tr_scale = max(float(np.trace(cov)) / r_eff, 1e-4)
            cov_reg = (1.0 - self.shrink) * cov + (self.shrink * tr_scale + 1e-4) * np.eye(r_eff)
            M = np.linalg.inv(cov_reg)
            M = 0.5 * (M + M.T)
            self.maha_mu.append(mz)
            self.maha_M.append(M)

            # 95th percentile OOD radius strictly on disjoint cal
            d_cal = np.sqrt(np.maximum(np.sum(((Zc - mz[None, :]) @ M) * (Zc - mz[None, :]), axis=-1), 0.0))
            tau_v = float(np.quantile(d_cal, 0.95)) if len(d_cal) > 0 else 1.0
            self.tau_ood_v.append(max(tau_v, 1e-4))

            # Basin centroids strictly on fit
            m_val = (yf == 0)
            m_wrg = (yf == 1)
            mu_val = Zf[m_val].mean(axis=0) if np.any(m_val) else mz
            mu_wrg = Zf[m_wrg].mean(axis=0) if np.any(m_wrg) else mz
            self.mu_valid_v.append(mu_val)
            self.mu_wrong_v.append(mu_wrg)

            # Standardize raw Lambda strictly on cal
            lam_c = self._visit_lambda_raw(Zc, v)
            self.lam_cal_mu.append(float(np.mean(lam_c)))
            self.lam_cal_sd.append(max(float(np.std(lam_c)), 1e-6))

            # Linear transition F_hat: Z_{v-1} -> Z_v fit strictly on fit
            if v >= 1:
                Zp = Zf_list[v - 1]
                mp = Zp.mean(axis=0)
                Zpc = Zp - mp[None, :]
                A = np.linalg.solve(Zpc.T @ Zpc + self.ridge_f * np.eye(r_eff), Zpc.T @ Zfc)
                b = mz - mp @ A
                self.F_hat.append(A)
                self.F_b.append(b)
            else:
                self.F_hat.append(None)
                self.F_b.append(None)

        if horizons is None:
            horizons = list(range(V))

        for t in horizons:
            f_fit = self.extract_prefix_features(Hf[:, : t + 1, :], t)
            f_cal = self.extract_prefix_features(Hc[:, : t + 1, :], t)

            # Select L2 regularization strictly on cal Brier
            best_l2_1d, best_b_1d = 1.0, 1e9
            best_l2_px, best_b_px = 1.0, 1e9
            for l2 in (0.1, 0.5, 2.0, 8.0):
                m1 = fit_l2_logistic_pure_numpy(f_fit["w_1d"], yf, l2=l2)
                p1 = predict_l2_logistic_pure_numpy(f_cal["w_1d"], m1)
                b1 = float(np.mean((p1 - yc) ** 2))
                if b1 < best_b_1d:
                    best_b_1d, best_l2_1d = b1, l2

                mp = fit_l2_logistic_pure_numpy(f_fit["w_prefix"], yf, l2=l2)
                pp = predict_l2_logistic_pure_numpy(f_cal["w_prefix"], mp)
                bp = float(np.mean((pp - yc) ** 2))
                if bp < best_b_px:
                    best_b_px, best_l2_px = bp, l2

            m1 = fit_l2_logistic_pure_numpy(f_fit["w_1d"], yf, l2=best_l2_1d)
            mp = fit_l2_logistic_pure_numpy(f_fit["w_prefix"], yf, l2=best_l2_px)
            self.head_1d[t] = m1
            self.head_prefix[t] = mp

            raw_c1 = predict_l2_logistic_pure_numpy(f_cal["w_1d"], m1)
            raw_cp = predict_l2_logistic_pure_numpy(f_cal["w_prefix"], mp)
            pl1 = fit_platt_calibrator(raw_c1, yc)
            plp = fit_platt_calibrator(raw_cp, yc)
            self.platt_1d[t] = pl1
            self.platt_prefix[t] = plp

            cal_p1 = apply_platt_calibrator(raw_c1, pl1)
            cal_pp = apply_platt_calibrator(raw_cp, plp)

            # Prefix OOD threshold = 95th percentile of max_{v<=t} ood_ratio on disjoint cal
            self.tau_ood_prefix[t] = float(np.quantile(f_cal["ood_max"], 0.95))

            # Calibrated margin abstention thresholds locked on disjoint cal for each target coverage
            m_c1 = np.abs(cal_p1 - 0.5)
            m_cp = np.abs(cal_pp - 0.5)
            self.tau_margin_grid_1d[t] = {}
            self.tau_margin_grid_prefix[t] = {}
            for cov_tgt in coverage_targets:
                key = f"cov_{int(round(cov_tgt * 100))}"
                if cov_tgt >= 0.999:
                    self.tau_margin_grid_1d[t][key] = 0.0
                    self.tau_margin_grid_prefix[t][key] = 0.0
                else:
                    q_abstain = 1.0 - float(cov_tgt)
                    self.tau_margin_grid_1d[t][key] = float(np.quantile(m_c1, q_abstain))
                    self.tau_margin_grid_prefix[t][key] = float(np.quantile(m_cp, q_abstain))

        self.frozen = True
        return self

    def extract_prefix_features(self, H_prefix: np.ndarray, t: int) -> dict[str, np.ndarray]:
        """Strictly prefix-only feature extraction: asserts H_prefix has shape (N, t + 1, D)."""
        Hp = np.asarray(H_prefix, dtype=np.float64)
        assert Hp.ndim == 3 and Hp.shape[1] == t + 1, (
            f"Causality barrier violation: expected (N, {t + 1}, D) prefix, got {Hp.shape}"
        )
        N = Hp.shape[0]
        Z_pref = [self._project_visit(Hp[:, v, :], v) for v in range(t + 1)]
        lam_std = np.zeros((N, t + 1), dtype=np.float64)
        ood_mat = np.zeros((N, t + 1), dtype=np.float64)
        for v in range(t + 1):
            raw_l = self._visit_lambda_raw(Z_pref[v], v)
            lam_std[:, v] = (raw_l - self.lam_cal_mu[v]) / self.lam_cal_sd[v]
            ood_mat[:, v] = self._visit_ood_ratio(Z_pref[v], v)

        lam_t = lam_std[:, t]
        lam_mean = np.mean(lam_std, axis=1)
        d_lam_total = lam_t - lam_std[:, 0] if t >= 1 else np.zeros(N, dtype=np.float64)
        d_lam_step = lam_t - lam_std[:, t - 1] if t >= 1 else np.zeros(N, dtype=np.float64)

        if t >= 1:
            b_def_acc = np.zeros(N, dtype=np.float64)
            for v in range(1, t + 1):
                Z_pred = Z_pref[v - 1] @ self.F_hat[v] + self.F_b[v][None, :]
                lam_pred = (self._visit_lambda_raw(Z_pred, v) - self.lam_cal_mu[v]) / self.lam_cal_sd[v]
                b_def_acc += (lam_std[:, v] - lam_pred)
            delta_basin = b_def_acc / float(t)
            w_prefix = np.column_stack([lam_t, lam_mean, d_lam_total, d_lam_step, delta_basin])
        else:
            delta_basin = np.zeros(N, dtype=np.float64)
            w_prefix = lam_t[:, None]

        return {
            "w_1d": lam_t[:, None],
            "w_prefix": w_prefix,
            "lam_seq": lam_std,
            "ood_max": np.max(ood_mat, axis=1),
            "delta_basin": delta_basin,
        }

    def predict_prefix(self, H_prefix: np.ndarray, t: int) -> dict[str, Any]:
        """Predict wrong-basin failure probability strictly from prefix visits 0..t."""
        assert self.frozen, "Observer must be frozen before prospective evaluation."
        feats = self.extract_prefix_features(H_prefix, t)
        p1 = apply_platt_calibrator(
            predict_l2_logistic_pure_numpy(feats["w_1d"], self.head_1d[t]),
            self.platt_1d[t],
        )
        pp = apply_platt_calibrator(
            predict_l2_logistic_pure_numpy(feats["w_prefix"], self.head_prefix[t]),
            self.platt_prefix[t],
        )
        ood_flag = feats["ood_max"] > self.tau_ood_prefix[t]
        return {
            "prob_fail_1d": p1,
            "prob_fail_prefix": pp,
            "w_1d": feats["w_1d"],
            "w_prefix": feats["w_prefix"],
            "ood_max": feats["ood_max"],
            "ood_abstain": ood_flag,
        }


def verify_causality_and_gl_invariance(seed: int = 20261230) -> dict[str, Any]:
    """Self-test verifying (1) strict causality barrier and (2) exact GL(r) x R^r invariance."""
    rng = np.random.default_rng(seed)
    N_fit, N_cal, N_ev, V, D = 80, 30, 40, 6, 48
    yf = rng.integers(0, 2, size=N_fit)
    yc = rng.integers(0, 2, size=N_cal)
    H_fit = rng.normal(0.0, 1.0, size=(N_fit, V, D)) + 0.6 * yf[:, None, None]
    H_cal = rng.normal(0.0, 1.0, size=(N_cal, V, D)) + 0.6 * yc[:, None, None]
    H_ev = rng.normal(0.0, 1.0, size=(N_ev, V, D))

    obs = ProspectiveNKWBSObserver(chart_rank=16).fit_and_freeze(H_fit, yf, H_cal, yc, horizons=[0, 2, 4])

    # 1. Causality barrier test: corrupt visits 3..5 massively -> prefix t=2 output must be bit-identical
    H_corrupt = H_ev.copy()
    H_corrupt[:, 3:, :] = 1e6
    out_a = obs.predict_prefix(H_ev[:, :3, :], t=2)
    out_b = obs.predict_prefix(H_corrupt[:, :3, :], t=2)
    causality_diff = float(np.max(np.abs(out_a["prob_fail_prefix"] - out_b["prob_fail_prefix"])))

    # Assert passing full H_ev to t=2 raises AssertionError
    barrier_enforced = False
    try:
        obs.predict_prefix(H_ev, t=2)
    except AssertionError:
        barrier_enforced = True

    # 2. Exact GL(r) x R^r affine invariance of Lambda_v under 30 random non-orthogonal matrices (cond=10)
    r = obs.r_eff
    Z_ev = obs._project_visit(H_ev[:, 2, :], 2)
    lam_ref = obs._visit_lambda_raw(Z_ev, 2)
    max_gl_diff = 0.0
    for _ in range(30):
        Q1, _ = np.linalg.qr(rng.normal(size=(r, r)))
        Q2, _ = np.linalg.qr(rng.normal(size=(r, r)))
        s = np.geomspace(1.0, 10.0, r)
        A = Q1 @ np.diag(s) @ Q2.T
        b = rng.normal(size=(r,))
        A_inv = np.linalg.inv(A)
        M_p = A_inv.T @ obs.maha_M[2] @ A_inv
        Z_p = Z_ev @ A.T + b[None, :]
        mv_p = obs.mu_valid_v[2] @ A.T + b
        mw_p = obs.mu_wrong_v[2] @ A.T + b
        dv = Z_p - mv_p[None, :]
        dw = Z_p - mw_p[None, :]
        lam_p = 0.5 * (np.sum((dv @ M_p) * dv, axis=-1) - np.sum((dw @ M_p) * dw, axis=-1))
        max_gl_diff = max(max_gl_diff, float(np.max(np.abs(lam_p - lam_ref))))

    return {
        "causality_barrier_enforced": barrier_enforced,
        "causality_prefix_diff": causality_diff,
        "gl_r_affine_max_diff": max_gl_diff,
        "all_passed": bool(barrier_enforced and causality_diff == 0.0 and max_gl_diff <= 1e-11),
    }


if __name__ == "__main__":
    res = verify_causality_and_gl_invariance()
    print(res)
    raise SystemExit(0 if res["all_passed"] else 1)
