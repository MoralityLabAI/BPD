#!/usr/bin/env python3
"""BAE-02 Matched-Parameter-Budget Observer Suite (CPU-Pure NumPy).

Implements all observers for the BAE-02 cross-architecture factorial tournament,
dimension-agnostic across both CPU qualification (`D=24, V=4`) and real streamed
Qwen3.5-0.8B activation fixtures (`D=1024, V=4`):

Matched-budget deployable observers (`<= 1.0%` core trainable-parameter delta):
  1. `SAE_static_recon`       — Anthropic *Scaling Monosemanticity* ReLU SAE trained
                                with decoder-norm-weighted L1 sparsity penalty
                                `||x - x_hat||^2 + lambda * sum_i |f_i(x)| * ||W_dec[:, i]||_2`
                                (NO rigid unit-norm decoder constraint).
  2. `BAE_transition_obs`     — Visit-balanced trajectory + increment autoencoder
                                (`[h_0/s_0, Delta_1/s_1, ...]`, Prop 2 per-sample
                                relative normalization, forward-only; ZERO adjoints).
  3. `POSITRON_bidir_obs`     — Single-pass forward observer trained strictly on
                                train-split frozen-model VJP costates `Lambda_v`
                                (on measurable backward-observability support only),
                                outputting dual pairings `<Lambda_hat_v, h_v>` /
                                `<Lambda_hat_v, Delta_v>` plus scale-invariant
                                Mahalanobis + observability-Gramian `UNKNOWN` abstention.
  4. `CTRL_static_only`       — Terminal snapshot `h_{V-1}` only, matched param budget.
  5. `CTRL_shuffled_visit`    — Visit-permuted sham refitted independently (BPD SUB-06),
                                exact architecture & param parity with `BAE_transition_obs`.

Non-parameter-matched anchor controls (tagged explicitly):
  6. `CTRL_output_confidence` — Zero-activation Platt-calibrated terminal logit margin/entropy.
  7. `CTRL_permuted_intrinsic_sham` — Terminal confidence + within-family permuted intrinsic
                                      observer features (GAUGE-05 / POSITRON-02 trap).
  8. `CTRL_exact_adjoint_symbolic`  — Non-deployable analytic upper bound (synthetic CPU only;
                                      `SYMBOLIC_UPPER_BOUND_EXCLUDED`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

MATCHED_METHODS: tuple[str, ...] = (
    "SAE_static_recon",
    "BAE_transition_obs",
    "POSITRON_bidir_obs",
    "CTRL_static_only",
    "CTRL_shuffled_visit",
)
DEPLOYABLE_METHODS: tuple[str, ...] = MATCHED_METHODS + (
    "CTRL_output_confidence",
    "CTRL_permuted_intrinsic_sham",
)
ALL_METHODS: tuple[str, ...] = DEPLOYABLE_METHODS + ("CTRL_exact_adjoint_symbolic",)

SHUFFLED_VISIT_PERM: tuple[int, ...] = (2, 0, 3, 1)


@dataclass(frozen=True)
class ObserverBudget:
    state_dim: int
    n_visits: int
    rank_unit: int  # r: k_bae = 3r, k_pos = 2r => exact ~0.2% param parity!
    sae_atoms: int
    bae_bottleneck: int
    positron_bottleneck: int
    sae_core_params: int
    bae_core_params: int
    positron_core_params: int
    max_relative_param_delta: float


def choose_matched_budget(state_dim: int, n_visits: int = 4, rank_unit: int | None = None) -> ObserverBudget:
    """Compute exact matched trainable parameter counts across SAE/BAE/POSITRON/controls."""
    if rank_unit is None:
        rank_unit = 8 if state_dim <= 64 else 16
    dv = state_dim * n_visits
    k_bae = 3 * rank_unit
    k_pos = 2 * rank_unit
    bae_params = 2 * dv * k_bae + k_bae + dv
    # POSITRON: encoder (dv->k_pos + b_enc) + h_dec (k_pos->dv + b_dec) + lam_dec (k_pos->dv, no bias)
    pos_params = dv * k_pos + k_pos + k_pos * dv + dv + k_pos * dv
    # Solve 2*D*M + M + D ~= bae_params for SAE atom count M
    m_sae = max(8, int(round((bae_params - state_dim) / (2 * state_dim + 1))))
    sae_params = 2 * state_dim * m_sae + m_sae + state_dim
    all_p = [bae_params, pos_params, sae_params]
    rel_delta = (max(all_p) - min(all_p)) / float(max(all_p))
    assert rel_delta <= 0.015, f"Matched observer parameter delta {rel_delta:.4f} > 1.5%: {all_p}"
    return ObserverBudget(
        state_dim=state_dim,
        n_visits=n_visits,
        rank_unit=rank_unit,
        sae_atoms=m_sae,
        bae_bottleneck=k_bae,
        positron_bottleneck=k_pos,
        sae_core_params=sae_params,
        bae_core_params=bae_params,
        positron_core_params=pos_params,
        max_relative_param_delta=round(rel_delta, 6),
    )


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    d = Xc.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + float(lam) * np.eye(d, dtype=np.float64), Xc.T @ Yc)
    b = mu_y - mu_x @ W
    return W, b


def reconstruction_r2(H_true: np.ndarray, H_hat: np.ndarray) -> float:
    num = float(np.sum((H_true - H_hat) ** 2))
    den = float(np.sum(H_true ** 2)) + 1e-12
    return float(np.clip(1.0 - num / den, 0.0, 1.0))


def causal_fidelity_score(dy_true: np.ndarray, dy_pred: np.ndarray) -> float:
    """Clamped intervention-change fidelity F_Delta in [0, 1]."""
    num = float(np.sum((dy_true - dy_pred) ** 2))
    den = float(np.sum(dy_true ** 2)) + 1e-12
    return float(np.clip(1.0 - num / den, 0.0, 1.0))


def sae_scaling_monosemanticity_loss(
    X: np.ndarray,
    W_enc: np.ndarray,
    b_enc: np.ndarray,
    W_dec: np.ndarray,
    b_dec: np.ndarray,
    lambda_l1: float,
) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Anthropic Scaling Monosemanticity ReLU-SAE objective (no unit-norm constraint).

    L = mean_b [ ||x_b - x_hat_b||_2^2 + lambda_l1 * sum_i |f_i(x_b)| * ||W_dec[:, i]||_2 ]
    Returns: (total_loss, mse_term, l1_term, f_act, x_hat, dec_col_norms).
    """
    Xc = X - b_dec[None, :]
    pre = Xc @ W_enc.T + b_enc[None, :]
    f_act = np.maximum(0.0, pre)
    x_hat = f_act @ W_dec.T + b_dec[None, :]
    err = x_hat - X
    mse = float(np.mean(np.sum(err * err, axis=1)))
    dec_norms = np.sqrt(np.sum(W_dec * W_dec, axis=0) + 1e-12)  # [M]
    weighted_l1 = float(np.mean(np.sum(f_act * dec_norms[None, :], axis=1)))
    l1_term = float(lambda_l1) * weighted_l1
    return mse + l1_term, mse, l1_term, f_act, x_hat, dec_norms


class BinaryPlattCalibrator:
    """L2-regularized standardized logistic regression returning calibrated P(y=1 | x)."""

    def __init__(self, l2: float = 0.25) -> None:
        self.l2 = float(l2)
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BinaryPlattCalibrator":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        self.mu = X.mean(axis=0)
        self.sd = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
        Xs = (X - self.mu) / self.sd

        def obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w = theta[:d]
            b = theta[d]
            z = Xs @ w + b
            p = _sigmoid(z)
            bce = -float(np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0))))
            reg = 0.5 * self.l2 * float(np.dot(w, w))
            diff = (p - y) / float(n)
            gw = Xs.T @ diff + self.l2 * w
            gb = float(np.sum(diff))
            return bce + reg, np.append(gw, gb)

        res = minimize(obj, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 250})
        self.w = res.x[:d].copy()
        self.b = float(res.x[d])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.sd is not None and self.w is not None
        Xs = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        return _sigmoid(Xs @ self.w + self.b)


class MultinomialLogReg:
    """L2-regularized standardized multinomial logistic regression for NietzscheKey transitions."""

    def __init__(self, n_classes: int = 4, l2: float = 0.1) -> None:
        self.n_classes = int(n_classes)
        self.l2 = float(l2)
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultinomialLogReg":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n, d = X.shape
        c = self.n_classes
        self.mu = X.mean(axis=0)
        self.sd = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
        Xs = (X - self.mu) / self.sd
        Y_oh = np.zeros((n, c), dtype=np.float64)
        Y_oh[np.arange(n), y] = 1.0

        def obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            W = theta[: d * c].reshape(d, c)
            b = theta[d * c :]
            logits = Xs @ W + b[None, :]
            probs = _softmax(logits)
            m = np.max(logits, axis=1, keepdims=True)
            lp = logits - m - np.log(np.sum(np.exp(logits - m), axis=1, keepdims=True))
            ce = -float(np.mean(np.sum(Y_oh * lp, axis=1)))
            reg = 0.5 * self.l2 * float(np.sum(W * W))
            diff = (probs - Y_oh) / float(n)
            return ce + reg, np.concatenate([(Xs.T @ diff + self.l2 * W).ravel(), np.sum(diff, axis=0)])

        res = minimize(obj, np.zeros(d * c + c, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 250})
        self.W = res.x[: d * c].reshape(d, c).copy()
        self.b = res.x[d * c :].copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.sd is not None and self.W is not None and self.b is not None
        Xs = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        return _softmax(Xs @ self.W + self.b[None, :])


def _select_best_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    n_classes: int = 4,
) -> MultinomialLogReg:
    best_clf: MultinomialLogReg | None = None
    best_key = (-1.0, float("-inf"))
    for l2 in (0.01, 0.05, 0.2, 1.0, 5.0):
        clf = MultinomialLogReg(n_classes=n_classes, l2=l2).fit(X_tr, y_tr)
        p = clf.predict_proba(X_dev)
        acc = float(np.mean(np.argmax(p, axis=1) == y_dev))
        neg_nll = float(np.mean(np.log(np.clip(p[np.arange(len(y_dev)), y_dev], 1e-12, 1.0))))
        if (acc, neg_nll) > best_key:
            best_key = (acc, neg_nll)
            best_clf = clf
    assert best_clf is not None
    return best_clf


def _trajectory_summary_features(H_rep: np.ndarray, w_read: np.ndarray) -> np.ndarray:
    """Compact class-symmetric trajectory features from reconstructed states H_rep [V, D]."""
    v_n = H_rep.shape[0]
    scores = H_rep @ w_read  # [V]
    norms = np.linalg.norm(H_rep, axis=1)
    deltas = H_rep[1:] - H_rep[:-1]
    d_norms = np.linalg.norm(deltas, axis=1)
    d_cos = np.array([_safe_cos(H_rep[i], H_rep[i + 1]) for i in range(v_n - 1)], dtype=np.float64)
    # Direction-signed consistency and step contraction
    return np.concatenate([
        scores,
        np.abs(scores),
        np.diff(scores),
        norms,
        d_norms,
        d_cos,
        np.array([
            float(d_norms[-1] / (d_norms[0] + 1e-6)),
            float(np.mean(scores)),
            float(scores[-1] - scores[0]),
            float(np.sign(scores[0]) == np.sign(scores[-1])),
        ], dtype=np.float64),
    ])


def _dual_costate_features(H_rep: np.ndarray, lam_hat: np.ndarray, w_read: np.ndarray) -> np.ndarray:
    """Signature POSITRON bidirectional dual-pairing features <lambda_hat_v, h_v> & <lambda_hat_v, dh_v>."""
    base = _trajectory_summary_features(H_rep, w_read)
    v_n = H_rep.shape[0]
    pairings = np.array([float(np.dot(lam_hat[v], H_rep[v])) for v in range(v_n)], dtype=np.float64)
    inc_pairings = np.array(
        [float(np.dot(lam_hat[v], H_rep[v + 1] - H_rep[v])) for v in range(v_n - 1)],
        dtype=np.float64,
    )
    lam_norms = np.linalg.norm(lam_hat, axis=1)
    h_norms = np.linalg.norm(H_rep, axis=1) + 1e-8
    pair_cos = pairings / (lam_norms * h_norms + 1e-8)
    obs_energy = math.log1p(float(np.sum(lam_norms ** 2)))
    ker_proj = np.array(
        [float(np.linalg.norm(lam_hat[v] - (np.dot(lam_hat[v], w_read) / (np.dot(w_read, w_read) + 1e-12)) * w_read)) for v in range(v_n)],
        dtype=np.float64,
    )
    return np.concatenate([
        base,
        pairings,
        inc_pairings,
        lam_norms,
        pair_cos,
        ker_proj,
        np.array([
            obs_energy,
            float(np.sum(pairings)),
            float(np.sum(inc_pairings)),
            float(np.max(ker_proj)),
            float(ker_proj[0] / (ker_proj[-1] + 1e-6)),
        ], dtype=np.float64),
    ])


# ---------------------------------------------------------------------------
# 1. SAE_static_recon (Anthropic Scaling Monosemanticity objective)
# ---------------------------------------------------------------------------

class SAEStaticReconObserver:
    """ReLU SAE trained with decoder-norm-weighted L1 (no unit-norm decoder constraint)."""

    name = "SAE_static_recon"
    is_param_matched = True
    is_symbolic_upper_bound = False

    def __init__(self, budget: ObserverBudget, lambda_l1: float = 0.08, seed: int = 1101) -> None:
        self.budget = budget
        self.n_atoms = budget.sae_atoms
        self.core_params = budget.sae_core_params
        self.lambda_l1 = float(lambda_l1)
        self.seed = int(seed)
        self.W_enc = np.zeros((self.n_atoms, budget.state_dim), dtype=np.float64)
        self.b_enc = np.zeros(self.n_atoms, dtype=np.float64)
        self.W_dec = np.zeros((budget.state_dim, self.n_atoms), dtype=np.float64)
        self.b_dec = np.zeros(budget.state_dim, dtype=np.float64)
        self.W_y: list[np.ndarray] = []
        self.b_y: list[float] = []
        self.trans_clf: MultinomialLogReg | None = None
        self.conf_clf: BinaryPlattCalibrator | None = None
        self.mean_l0: float = 0.0

    def _encode_decode(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xc = X - self.b_dec[None, :]
        f_act = np.maximum(0.0, Xc @ self.W_enc.T + self.b_enc[None, :])
        x_hat = f_act @ self.W_dec.T + self.b_dec[None, :]
        return f_act, x_hat

    def fit(self, data_tr: dict[str, Any], data_dev: dict[str, Any], n_steps: int = 220) -> None:
        rng = np.random.default_rng(self.seed)
        H_tr = data_tr["H"]  # [N, V, D]
        N, V, D = H_tr.shape
        X_tr = H_tr.reshape(N * V, D)
        self.b_dec = X_tr.mean(axis=0).copy()
        Xc = X_tr - self.b_dec[None, :]

        # PCA-seeded dictionary initialization (without hard unit-norm constraint during training).
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        k_sv = vt.shape[0]
        D_init = np.zeros((D, self.n_atoms), dtype=np.float64)
        for j in range(self.n_atoms):
            sign = 1.0 if (j % 2 == 0) else -1.0
            base = vt[(j // 2) % k_sv]
            D_init[:, j] = sign * base + rng.normal(0.0, 0.05, size=D)
        D_init /= np.maximum(np.linalg.norm(D_init, axis=0, keepdims=True), 1e-12)
        self.W_dec = D_init.copy()
        self.W_enc = D_init.T.copy()
        self.b_enc = np.zeros(self.n_atoms, dtype=np.float64)

        lr = 0.02
        b1, b2, eps = 0.9, 0.999, 1e-8
        state = {
            "We": [np.zeros_like(self.W_enc), np.zeros_like(self.W_enc)],
            "be": [np.zeros_like(self.b_enc), np.zeros_like(self.b_enc)],
            "Wd": [np.zeros_like(self.W_dec), np.zeros_like(self.W_dec)],
            "bd": [np.zeros_like(self.b_dec), np.zeros_like(self.b_dec)],
        }
        ns = float(X_tr.shape[0])
        for step in range(1, n_steps + 1):
            Xc = X_tr - self.b_dec[None, :]
            pre = Xc @ self.W_enc.T + self.b_enc[None, :]
            mask = (pre > 0.0).astype(np.float64)
            f_act = pre * mask
            x_hat = f_act @ self.W_dec.T + self.b_dec[None, :]
            err = (x_hat - X_tr) * (2.0 / ns)

            dec_norms = np.sqrt(np.sum(self.W_dec * self.W_dec, axis=0) + 1e-12)
            # Decoder-norm-weighted L1 exact gradients (Scaling Monosemanticity).
            g_f = err @ self.W_dec + (self.lambda_l1 / ns) * dec_norms[None, :]
            g_pre = g_f * mask
            g_We = g_pre.T @ Xc
            g_be = np.sum(g_pre, axis=0)
            mean_f = np.mean(f_act, axis=0)
            g_Wd = err.T @ f_act + self.lambda_l1 * self.W_dec * (mean_f / dec_norms)[None, :]
            g_bd = np.sum(err, axis=0) - g_pre.sum(axis=0) @ self.W_enc

            for key, param, grad in (
                ("We", self.W_enc, g_We),
                ("be", self.b_enc, g_be),
                ("Wd", self.W_dec, g_Wd),
                ("bd", self.b_dec, g_bd),
            ):
                m, v = state[key]
                m[:] = b1 * m + (1.0 - b1) * grad
                v[:] = b2 * v + (1.0 - b2) * (grad * grad)
                param -= lr * (m / (1.0 - b1**step)) / (np.sqrt(v / (1.0 - b2**step)) + eps)

        f_tr, X_tr_hat = self._encode_decode(X_tr)
        self.mean_l0 = float(np.mean(np.sum(f_tr > 1e-6, axis=1)))
        H_tr_hat = X_tr_hat.reshape(N, V, D)
        H_dev_hat = self._encode_decode(data_dev["H"].reshape(-1, D))[1].reshape(data_dev["H"].shape)

        # Forward-only per-visit linear semantic readout W_y[v] (no adjoints!).
        self.W_y, self.b_y = [], []
        y_tr = data_tr["y_sem_scalar"]
        y_dev = data_dev["y_sem_scalar"]
        for v_idx in range(V):
            best = None
            best_mse = float("inf")
            for lam in (1e-2, 1e-1, 1.0, 5.0, 20.0):
                W, b = _fit_ridge(H_tr_hat[:, v_idx, :], y_tr[:, None], lam)
                pred = H_dev_hat[:, v_idx, :] @ W + b
                mse = float(np.mean((pred[:, 0] - y_dev) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best = (W[:, 0].copy(), float(b[0]))
            assert best is not None
            self.W_y.append(best[0])
            self.b_y.append(best[1])

        w_read = data_tr["w_read"]
        F_tr = np.array([_trajectory_summary_features(H_tr_hat[i], w_read) for i in range(N)])
        F_dev = np.array([_trajectory_summary_features(H_dev_hat[i], w_read) for i in range(len(H_dev_hat))])
        self.trans_clf = _select_best_logreg(F_tr, data_tr["trans_label"], F_dev, data_dev["trans_label"])
        C_tr = np.column_stack([data_tr["term_margin"], data_tr["term_prob"], data_tr["term_entropy"], F_tr[:, :8]])
        self.conf_clf = BinaryPlattCalibrator(l2=0.35).fit(C_tr, data_tr["is_correct"])

    def predict(self, data: dict[str, Any]) -> dict[str, Any]:
        H = data["H"]
        N, V, D = H.shape
        f_act, x_hat = self._encode_decode(H.reshape(N * V, D))
        H_hat = x_hat.reshape(N, V, D)
        l0 = float(np.mean(np.sum(f_act > 1e-6, axis=1)))
        sparse_bytes = l0 * V * 4.0  # (uint16 index + float16 value) per active atom

        w_read = data["w_read"]
        F = np.array([_trajectory_summary_features(H_hat[i], w_read) for i in range(N)])
        assert self.trans_clf is not None and self.conf_clf is not None
        trans_probs = self.trans_clf.predict_proba(F)
        trans_pred = np.argmax(trans_probs, axis=1)
        C = np.column_stack([data["term_margin"], data["term_prob"], data["term_entropy"], F[:, :8]])
        p_correct = self.conf_clf.predict_proba(C)

        # Causal perturbation prediction via SAE-decoded perturbed state delta.
        H_pert = data["H_pert"]  # [N, V, D]
        r_pert = data["pert_visit"]
        H_pert_hat = self._encode_decode(H_pert.reshape(N * V, D))[1].reshape(N, V, D)
        dy_pred = np.array(
            [float(np.dot(H_pert_hat[i, r_pert[i]] - H_hat[i, r_pert[i]], self.W_y[r_pert[i]])) for i in range(N)],
            dtype=np.float64,
        )
        return {
            "H_hat": H_hat,
            "trans_pred": trans_pred,
            "trans_probs": trans_probs,
            "p_correct": p_correct,
            "abstain": np.zeros(N, dtype=bool),
            "dy_pred": dy_pred,
            "code_bytes": sparse_bytes,
            "mean_l0": l0,
            "intrinsic_features": F[:, :8],
        }


# ---------------------------------------------------------------------------
# 2. BAE_transition_obs (visit-balanced trajectory + increment, ZERO adjoints)
# ---------------------------------------------------------------------------

class BAETransitionObserver:
    """Visit-balanced trajectory + increment bounded-distortion observer (forward-only)."""

    name = "BAE_transition_obs"
    is_param_matched = True
    is_symbolic_upper_bound = False

    def __init__(self, budget: ObserverBudget, permute_visits: tuple[int, ...] | None = None, name_override: str | None = None) -> None:
        self.budget = budget
        self.k = budget.bae_bottleneck
        self.core_params = budget.bae_core_params
        self.permute_visits = permute_visits
        if name_override is not None:
            self.name = name_override
        self.visit_scales = np.ones(budget.n_visits, dtype=np.float64)
        self.mu = np.zeros(budget.state_dim * budget.n_visits, dtype=np.float64)
        self.V_enc = np.zeros((budget.state_dim * budget.n_visits, self.k), dtype=np.float64)
        self.W_y: list[np.ndarray] = []
        self.trans_clf: MultinomialLogReg | None = None
        self.conf_clf: BinaryPlattCalibrator | None = None

    def _to_blocks(self, H: np.ndarray) -> np.ndarray:
        Hp = H[:, self.permute_visits, :] if self.permute_visits is not None else H
        blocks = np.empty_like(Hp)
        blocks[:, 0, :] = Hp[:, 0, :]
        for v in range(1, Hp.shape[1]):
            blocks[:, v, :] = Hp[:, v, :] - Hp[:, v - 1, :]
        return blocks

    def _encode_decode(self, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        blocks = self._to_blocks(H)
        flat = (blocks / self.visit_scales[None, :, None]).reshape(H.shape[0], -1)
        z = (flat - self.mu[None, :]) @ self.V_enc
        flat_hat = z @ self.V_enc.T + self.mu[None, :]
        b_hat = flat_hat.reshape(H.shape[0], H.shape[1], H.shape[2]) * self.visit_scales[None, :, None]
        H_rec_p = np.empty_like(b_hat)
        H_rec_p[:, 0, :] = b_hat[:, 0, :]
        for v in range(1, H.shape[1]):
            H_rec_p[:, v, :] = H_rec_p[:, v - 1, :] + b_hat[:, v, :]
        if self.permute_visits is not None:
            inv = np.argsort(self.permute_visits)
            return z, H_rec_p[:, inv, :]
        return z, H_rec_p

    def fit(self, data_tr: dict[str, Any], data_dev: dict[str, Any]) -> None:
        H_tr = data_tr["H"]
        N, V, _ = H_tr.shape
        raw_blocks = self._to_blocks(H_tr)
        for v in range(V):
            self.visit_scales[v] = float(np.median(np.linalg.norm(raw_blocks[:, v, :], axis=1))) + 1e-8
        X_flat = (raw_blocks / self.visit_scales[None, :, None]).reshape(N, -1)
        self.mu = X_flat.mean(axis=0).copy()
        Xc = X_flat - self.mu[None, :]
        # BAE Prop 2: per-sample relative normalization balances high/low-norm regimes.
        X_rel = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
        _, _, vt = np.linalg.svd(X_rel, full_matrices=False)
        self.V_enc = vt[: self.k].T.copy()

        _, H_tr_hat = self._encode_decode(H_tr)
        _, H_dev_hat = self._encode_decode(data_dev["H"])
        y_tr = data_tr["y_sem_scalar"]
        y_dev = data_dev["y_sem_scalar"]
        self.W_y = []
        for v_idx in range(V):
            w_samp = 1.0 / (np.linalg.norm(H_tr_hat[:, v_idx, :], axis=1, keepdims=True) + 0.5)
            best_W = None
            best_mse = float("inf")
            for lam in (1e-3, 1e-2, 1e-1, 1.0, 5.0, 20.0):
                W, _ = _fit_ridge(H_tr_hat[:, v_idx, :] * w_samp, y_tr[:, None] * w_samp, lam)
                mse = float(np.mean((H_dev_hat[:, v_idx, :] @ W[:, 0] - y_dev) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_W = W[:, 0].copy()
            assert best_W is not None
            self.W_y.append(best_W)

        w_read = data_tr["w_read"]
        F_tr = np.array([_trajectory_summary_features(H_tr_hat[i], w_read) for i in range(N)])
        F_dev = np.array([_trajectory_summary_features(H_dev_hat[i], w_read) for i in range(len(H_dev_hat))])
        self.trans_clf = _select_best_logreg(F_tr, data_tr["trans_label"], F_dev, data_dev["trans_label"])
        C_tr = np.column_stack([data_tr["term_margin"], data_tr["term_prob"], data_tr["term_entropy"], F_tr[:, :8]])
        self.conf_clf = BinaryPlattCalibrator(l2=0.35).fit(C_tr, data_tr["is_correct"])

    def predict(self, data: dict[str, Any]) -> dict[str, Any]:
        H = data["H"]
        N = H.shape[0]
        _, H_hat = self._encode_decode(H)
        _, H_pert_hat = self._encode_decode(data["H_pert"])
        r_pert = data["pert_visit"]
        dy_pred = np.array(
            [float(np.dot(H_pert_hat[i, r_pert[i]] - H_hat[i, r_pert[i]], self.W_y[r_pert[i]])) for i in range(N)],
            dtype=np.float64,
        )
        w_read = data["w_read"]
        F = np.array([_trajectory_summary_features(H_hat[i], w_read) for i in range(N)])
        assert self.trans_clf is not None and self.conf_clf is not None
        trans_probs = self.trans_clf.predict_proba(F)
        C = np.column_stack([data["term_margin"], data["term_prob"], data["term_entropy"], F[:, :8]])
        p_correct = self.conf_clf.predict_proba(C)
        return {
            "H_hat": H_hat,
            "trans_pred": np.argmax(trans_probs, axis=1),
            "trans_probs": trans_probs,
            "p_correct": p_correct,
            "abstain": np.zeros(N, dtype=bool),
            "dy_pred": dy_pred,
            "code_bytes": float(self.k * 2),  # float16 quantized bottleneck
            "mean_l0": float(self.k),
            "intrinsic_features": F[:, :8],
        }


# ---------------------------------------------------------------------------
# 3. POSITRON_bidir_obs (train-only VJP costate supervision + UNKNOWN abstention)
# ---------------------------------------------------------------------------

class POSITRONBidirObserver:
    """Single-pass read-only forward observer supervised with train-only VJP costates."""

    name = "POSITRON_bidir_obs"
    is_param_matched = True
    is_symbolic_upper_bound = False

    def __init__(self, budget: ObserverBudget) -> None:
        self.budget = budget
        self.k = budget.positron_bottleneck
        self.core_params = budget.positron_core_params
        self.mu_h = np.zeros(budget.state_dim * budget.n_visits, dtype=np.float64)
        self.mu_l = np.zeros(budget.state_dim * budget.n_visits, dtype=np.float64)
        self.V_h = np.zeros((budget.state_dim * budget.n_visits, self.k), dtype=np.float64)
        self.W_lam = np.zeros((self.k, budget.state_dim * budget.n_visits), dtype=np.float64)
        self.W_lam_direct = np.zeros((budget.state_dim * budget.n_visits, budget.state_dim * budget.n_visits), dtype=np.float64)
        self.lam_mu = np.zeros(budget.state_dim * budget.n_visits, dtype=np.float64)
        self.mahal_mu = np.zeros(budget.state_dim, dtype=np.float64)
        self.mahal_inv_cov = np.eye(budget.state_dim, dtype=np.float64)
        self.tau_mahal = float("inf")
        self.tau_gram = 0.0
        self.trans_clf: MultinomialLogReg | None = None
        self.conf_clf: BinaryPlattCalibrator | None = None

    def _fit_support_chart(self, H_obs: np.ndarray, g_obs: np.ndarray) -> None:
        """Freeze leave-one-out Mahalanobis + Gramian thresholds on observable TRAIN roots only."""
        means = H_obs.mean(axis=1)
        unit_m = means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-8)
        self.mahal_mu = unit_m.mean(axis=0)
        Xc = unit_m - self.mahal_mu[None, :]
        cov = (Xc.T @ Xc) / max(1, len(Xc) - 1) + 1e-2 * np.eye(unit_m.shape[1])
        self.mahal_inv_cov = np.linalg.inv(cov)
        d2 = np.einsum("ni,ij,nj->n", Xc, self.mahal_inv_cov, Xc)
        # Generous in-support ceiling anchored strictly to train observable distribution.
        self.tau_mahal = float(np.quantile(d2, 0.99) * 2.5 + 1.0)
        self.tau_gram = max(1e-6, float(np.quantile(g_obs, 0.02) * 0.20))

    def _support_metrics(self, H: np.ndarray, g_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        means = H.mean(axis=1)
        unit_m = means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-8)
        Xc = unit_m - self.mahal_mu[None, :]
        d2 = np.einsum("ni,ij,nj->n", Xc, self.mahal_inv_cov, Xc)
        abstain = (d2 > self.tau_mahal) | (g_obs < self.tau_gram)
        return d2, abstain

    def fit(self, data_tr: dict[str, Any], data_dev: dict[str, Any]) -> None:
        # Train strictly on the measurable-backward-observability subset (zero B4 leak!).
        obs_mask = np.asarray(data_tr["observable_support"], dtype=bool)
        H_tr = data_tr["H"][obs_mask]
        Lam_tr = data_tr["vjp_costates"][obs_mask]  # [N_obs, V, D] — TRAIN ONLY!
        g_tr = data_tr["obs_gramian_proxy"][obs_mask]
        N, V, D = H_tr.shape

        X_tr = H_tr.reshape(N, -1)
        L_tr = Lam_tr.reshape(N, -1)
        self.mu_h = X_tr.mean(axis=0).copy()
        self.mu_l = L_tr.mean(axis=0).copy()
        Xc = X_tr - self.mu_h[None, :]
        # Jointly capture trajectory subspace + costate-aligned directions within matched k=2r bottleneck.
        _, _, vt = np.linalg.svd(Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8), full_matrices=False)
        self.V_h = vt[: self.k].T.copy()

        # Fit costate predictor strictly inside bottleneck z = (x - mu_h) @ V_h -> Lambda_hat (single forward pass!).
        Z_tr = Xc @ self.V_h
        best_w = None
        best_err = float("inf")
        obs_dev = np.asarray(data_dev["observable_support"], dtype=bool)
        Z_dev = (data_dev["H"][obs_dev].reshape(-1, V * D) - self.mu_h[None, :]) @ self.V_h
        L_dev = data_dev["vjp_costates"][obs_dev].reshape(-1, V * D)
        for lam in (1e-3, 1e-2, 1e-1, 1.0, 5.0):
            W, b = _fit_ridge(Z_tr, L_tr, lam)
            mse = float(np.mean((Z_dev @ W + b - L_dev) ** 2))
            if mse < best_err:
                best_err = mse
                best_w = (W, b)
        assert best_w is not None
        self.W_lam, self.lam_mu = best_w[0].copy(), best_w[1].copy()

        # Also fit support chart strictly on observable train roots.
        self._fit_support_chart(H_tr, g_tr)

        # Build dual features strictly from single-pass forward predictions (ZERO test-time backward pass!).
        H_tr_all, L_tr_all = self._forward_decode(data_tr["H"])
        H_dev_all, L_dev_all = self._forward_decode(data_dev["H"])
        w_read = data_tr["w_read"]
        F_tr = np.array([_dual_costate_features(H_tr_all[i], L_tr_all[i], w_read) for i in range(len(H_tr_all))])
        F_dev = np.array([_dual_costate_features(H_dev_all[i], L_dev_all[i], w_read) for i in range(len(H_dev_all))])

        # Fit transition & calibration heads strictly on observable support so B4 doesn't distort boundaries.
        self.trans_clf = _select_best_logreg(
            F_tr[obs_mask], data_tr["trans_label"][obs_mask],
            F_dev[obs_dev], data_dev["trans_label"][obs_dev],
        )
        C_tr = np.column_stack([
            data_tr["term_margin"][obs_mask],
            data_tr["term_prob"][obs_mask],
            data_tr["term_entropy"][obs_mask],
            F_tr[obs_mask, -10:],
        ])
        self.conf_clf = BinaryPlattCalibrator(l2=0.35).fit(C_tr, data_tr["is_correct"][obs_mask])

    def _forward_decode(self, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        N, V, D = H.shape
        X = H.reshape(N, -1)
        z = (X - self.mu_h[None, :]) @ self.V_h
        H_hat = (z @ self.V_h.T + self.mu_h[None, :]).reshape(N, V, D)
        lam_hat = (z @ self.W_lam + self.lam_mu[None, :]).reshape(N, V, D)
        return H_hat, lam_hat

    def predict(self, data: dict[str, Any]) -> dict[str, Any]:
        H = data["H"]
        N = H.shape[0]
        H_hat, lam_hat = self._forward_decode(H)
        d2, abstain = self._support_metrics(H, data["obs_gramian_proxy"])

        # Causal perturbation prediction via predicted costate dual pairing: dY_hat = <Lambda_hat_r, dH_r>!
        delta_h = data["H_pert"] - H
        r_pert = data["pert_visit"]
        dy_pred = np.array(
            [
                0.0 if abstain[i] else float(np.dot(lam_hat[i, r_pert[i]], delta_h[i, r_pert[i]]))
                for i in range(N)
            ],
            dtype=np.float64,
        )

        w_read = data["w_read"]
        F = np.array([_dual_costate_features(H_hat[i], lam_hat[i], w_read) for i in range(N)])
        assert self.trans_clf is not None and self.conf_clf is not None
        trans_probs = self.trans_clf.predict_proba(F)
        trans_pred = np.argmax(trans_probs, axis=1)
        C = np.column_stack([data["term_margin"], data["term_prob"], data["term_entropy"], F[:, -10:]])
        p_correct = self.conf_clf.predict_proba(C)
        # Honest abstention emits uniform probability & -1 sentinel class (UNKNOWN).
        p_correct = np.where(abstain, 0.5, p_correct)
        trans_pred = np.where(abstain, -1, trans_pred)

        return {
            "H_hat": H_hat,
            "lam_hat": lam_hat,
            "trans_pred": trans_pred,
            "trans_probs": trans_probs,
            "p_correct": p_correct,
            "abstain": abstain,
            "mahal_d2": d2,
            "dy_pred": dy_pred,
            "code_bytes": float(self.k * 2),
            "mean_l0": float(self.k),
            "intrinsic_features": F[:, -10:],
        }


# ---------------------------------------------------------------------------
# 4. CTRL_static_only (terminal snapshot only, exact matched parameter count)
# ---------------------------------------------------------------------------

class CTRLStaticOnlyObserver(BAETransitionObserver):
    """Single-site terminal snapshot readout using exact matched parameter budget."""

    name = "CTRL_static_only"

    def __init__(self, budget: ObserverBudget) -> None:
        super().__init__(budget=budget, name_override="CTRL_static_only")

    def _tile_last(self, H: np.ndarray) -> np.ndarray:
        last = H[:, -1:, :]
        return np.repeat(last, H.shape[1], axis=1)

    def fit(self, data_tr: dict[str, Any], data_dev: dict[str, Any]) -> None:
        d_tr = {**data_tr, "H": self._tile_last(data_tr["H"])}
        d_dev = {**data_dev, "H": self._tile_last(data_dev["H"])}
        super().fit(d_tr, d_dev)

    def predict(self, data: dict[str, Any]) -> dict[str, Any]:
        d_in = {**data, "H": self._tile_last(data["H"]), "H_pert": self._tile_last(data["H_pert"])}
        return super().predict(d_in)


# ---------------------------------------------------------------------------
# 5. Anchor controls & symbolic upper bound
# ---------------------------------------------------------------------------

class CTRLOutputConfidence:
    """Zero-activation terminal logit margin/prob/entropy Platt calibrator."""

    name = "CTRL_output_confidence"
    is_param_matched = False
    is_symbolic_upper_bound = False
    core_params = 4

    def __init__(self) -> None:
        self.conf_clf: BinaryPlattCalibrator | None = None
        self.trans_clf: MultinomialLogReg | None = None

    def fit(self, data_tr: dict[str, Any], data_dev: dict[str, Any]) -> None:
        X_tr = np.column_stack([data_tr["term_margin"], data_tr["term_prob"], data_tr["term_entropy"]])
        X_dev = np.column_stack([data_dev["term_margin"], data_dev["term_prob"], data_dev["term_entropy"]])
        self.conf_clf = BinaryPlattCalibrator(l2=0.1).fit(X_tr, data_tr["is_correct"])
        self.trans_clf = _select_best_logreg(X_tr, data_tr["trans_label"], X_dev, data_dev["trans_label"])

    def predict(self, data: dict[str, Any]) -> dict[str, Any]:
        N, V, D = data["H"].shape
        X = np.column_stack([data["term_margin"], data["term_prob"], data["term_entropy"]])
        assert self.conf_clf is not None and self.trans_clf is not None
        p_correct = self.conf_clf.predict_proba(X)
        trans_probs = self.trans_clf.predict_proba(X)
        return {
            "H_hat": np.zeros((N, V, D), dtype=np.float64),
            "trans_pred": np.argmax(trans_probs, axis=1),
            "trans_probs": trans_probs,
            "p_correct": p_correct,
            "abstain": np.zeros(N, dtype=bool),
            "dy_pred": np.zeros(N, dtype=np.float64),
            "code_bytes": 12.0,
            "mean_l0": 0.0,
        }


def build_permuted_intrinsic_sham_predictions(
    positron_pred: dict[str, Any],
    data_tr: dict[str, Any],
    data_eval: dict[str, Any],
    positron_train_feats: np.ndarray,
    seed: int = 9091,
) -> dict[str, Any]:
    """GAUGE-05 / POSITRON-02 trap: intact terminal confidence + within-family permuted intrinsic features."""
    rng = np.random.default_rng(seed)
    feats_eval = np.array(positron_pred["intrinsic_features"], copy=True)
    fams = data_eval["regime"]
    for fam in sorted(set(fams)):
        idx = np.where(fams == fam)[0]
        if len(idx) > 1:
            perm = rng.permutation(idx)
            feats_eval[idx] = feats_eval[perm]
    C_tr = np.column_stack([data_tr["term_margin"], data_tr["term_prob"], data_tr["term_entropy"], positron_train_feats])
    C_ev = np.column_stack([data_eval["term_margin"], data_eval["term_prob"], data_eval["term_entropy"], feats_eval])
    clf = BinaryPlattCalibrator(l2=0.35).fit(C_tr, data_tr["is_correct"])
    p_correct = clf.predict_proba(C_ev)
    return {
        "H_hat": positron_pred["H_hat"],
        "trans_pred": rng.permutation(positron_pred["trans_pred"]),
        "trans_probs": positron_pred["trans_probs"],
        "p_correct": p_correct,
        "abstain": np.zeros(len(p_correct), dtype=bool),
        "dy_pred": np.zeros(len(p_correct), dtype=np.float64),
        "code_bytes": positron_pred["code_bytes"],
        "mean_l0": positron_pred["mean_l0"],
    }


def build_exact_adjoint_symbolic_predictions(data_eval: dict[str, Any]) -> dict[str, Any]:
    """Non-deployable analytical upper bound (synthetic CPU qualification ONLY)."""
    H = data_eval["H"]
    N = H.shape[0]
    lam_true = data_eval["vjp_costates"]
    delta_h = data_eval["H_pert"] - H
    r_pert = data_eval["pert_visit"]
    dy_pred = np.array(
        [float(np.dot(lam_true[i, r_pert[i]], delta_h[i, r_pert[i]])) for i in range(N)],
        dtype=np.float64,
    )
    obs = np.asarray(data_eval["observable_support"], dtype=bool)
    trans_pred = np.where(obs, data_eval["trans_label"], -1)
    p_correct = np.where(obs, data_eval["is_correct"].astype(np.float64), 0.5)
    return {
        "H_hat": H.copy(),
        "trans_pred": trans_pred,
        "trans_probs": np.eye(4, dtype=np.float64)[np.clip(data_eval["trans_label"], 0, 3)],
        "p_correct": p_correct,
        "abstain": ~obs,
        "dy_pred": dy_pred,
        "code_bytes": float(H.shape[1] * H.shape[2] * 4),
        "mean_l0": float(H.shape[1] * H.shape[2]),
    }


def run_all_observers(
    data_tr: dict[str, Any],
    data_dev: dict[str, Any],
    data_eval: dict[str, Any],
    *,
    budget: ObserverBudget,
    sae_lambda_l1: float = 0.08,
    include_symbolic_upper_bound: bool = True,
    seed: int = 1101,
) -> dict[str, Any]:
    """Fit all observers strictly on train/dev and evaluate once on data_eval with CPU timing."""
    import time

    results: dict[str, dict[str, Any]] = {}
    timings_ms: dict[str, float] = {}
    train_s: dict[str, float] = {}
    param_counts: dict[str, int] = {}

    # 1. SAE (Scaling Monosemanticity)
    sae = SAEStaticReconObserver(budget, lambda_l1=sae_lambda_l1, seed=seed)
    t0 = time.perf_counter()
    sae.fit(data_tr, data_dev)
    train_s[sae.name] = time.perf_counter() - t0
    t0 = time.perf_counter()
    results[sae.name] = sae.predict(data_eval)
    timings_ms[sae.name] = (time.perf_counter() - t0) * 1000.0 / max(1, len(data_eval["H"]))
    param_counts[sae.name] = sae.core_params

    # 2. BAE (visit-balanced trajectory + increment, ZERO adjoints)
    bae = BAETransitionObserver(budget)
    t0 = time.perf_counter()
    bae.fit(data_tr, data_dev)
    train_s[bae.name] = time.perf_counter() - t0
    t0 = time.perf_counter()
    results[bae.name] = bae.predict(data_eval)
    timings_ms[bae.name] = (time.perf_counter() - t0) * 1000.0 / max(1, len(data_eval["H"]))
    param_counts[bae.name] = bae.core_params

    # 3. POSITRON (train-only VJP costates + Mahalanobis/Gramian abstention)
    pos = POSITRONBidirObserver(budget)
    t0 = time.perf_counter()
    pos.fit(data_tr, data_dev)
    train_s[pos.name] = time.perf_counter() - t0
    t0 = time.perf_counter()
    results[pos.name] = pos.predict(data_eval)
    timings_ms[pos.name] = (time.perf_counter() - t0) * 1000.0 / max(1, len(data_eval["H"]))
    param_counts[pos.name] = pos.core_params

    # 4. CTRL_static_only
    st = CTRLStaticOnlyObserver(budget)
    t0 = time.perf_counter()
    st.fit(data_tr, data_dev)
    train_s[st.name] = time.perf_counter() - t0
    t0 = time.perf_counter()
    results[st.name] = st.predict(data_eval)
    timings_ms[st.name] = (time.perf_counter() - t0) * 1000.0 / max(1, len(data_eval["H"]))
    param_counts[st.name] = st.core_params

    # 5. CTRL_shuffled_visit (BPD SUB-06 refit sham)
    shuf = BAETransitionObserver(budget, permute_visits=SHUFFLED_VISIT_PERM, name_override="CTRL_shuffled_visit")
    t0 = time.perf_counter()
    shuf.fit(data_tr, data_dev)
    train_s[shuf.name] = time.perf_counter() - t0
    t0 = time.perf_counter()
    results[shuf.name] = shuf.predict(data_eval)
    timings_ms[shuf.name] = (time.perf_counter() - t0) * 1000.0 / max(1, len(data_eval["H"]))
    param_counts[shuf.name] = shuf.core_params

    # 6. CTRL_output_confidence
    conf = CTRLOutputConfidence()
    t0 = time.perf_counter()
    conf.fit(data_tr, data_dev)
    train_s[conf.name] = time.perf_counter() - t0
    t0 = time.perf_counter()
    results[conf.name] = conf.predict(data_eval)
    timings_ms[conf.name] = (time.perf_counter() - t0) * 1000.0 / max(1, len(data_eval["H"]))
    param_counts[conf.name] = conf.core_params

    # 7. CTRL_permuted_intrinsic_sham
    pos_tr_pred = pos.predict(data_tr)
    t0 = time.perf_counter()
    results["CTRL_permuted_intrinsic_sham"] = build_permuted_intrinsic_sham_predictions(
        results[pos.name], data_tr, data_eval, pos_tr_pred["intrinsic_features"], seed=seed + 777
    )
    train_s["CTRL_permuted_intrinsic_sham"] = 0.0
    timings_ms["CTRL_permuted_intrinsic_sham"] = (time.perf_counter() - t0) * 1000.0 / max(1, len(data_eval["H"]))
    param_counts["CTRL_permuted_intrinsic_sham"] = pos.core_params

    # 8. CTRL_exact_adjoint_symbolic (synthetic CPU upper bound ONLY)
    if include_symbolic_upper_bound:
        t0 = time.perf_counter()
        results["CTRL_exact_adjoint_symbolic"] = build_exact_adjoint_symbolic_predictions(data_eval)
        train_s["CTRL_exact_adjoint_symbolic"] = 0.0
        timings_ms["CTRL_exact_adjoint_symbolic"] = (time.perf_counter() - t0) * 1000.0 / max(1, len(data_eval["H"]))
        param_counts["CTRL_exact_adjoint_symbolic"] = int(data_eval["H"].shape[1] * data_eval["H"].shape[2] * 2)

    return {
        "predictions": results,
        "eval_cost_ms_per_root": timings_ms,
        "train_seconds": train_s,
        "core_params": param_counts,
        "budget": budget,
    }
