#!/usr/bin/env python3
"""Train, calibrate, and evaluate all 7 read-only observers for POSITRON-01.

Strict protocol:
  - Underlying synthetic recurrent model (`FrozenRecurrentModel`) is strictly FROZEN
    (writeable=False parameter tensors; SHA-256 bit-identity verified before & after).
  - Independent world roots: N_train = 128, N_dev = 32, N_heldout = 64 (balanced across
    all 4 regimes: 32/8/16 roots per regime).
  - Hyperparameters, ridge penalties, calibration temperature, and POSITRON partial-chart
    abstention threshold are selected strictly on N_dev and frozen before touching N_heldout.
  - Matched code storage (`code_bytes = 96`) physically enforced via dtype quantization
    across SAE_static_recon, BAE_transition_obs, POSITRON_bidir_obs, CTRL_static_only,
    and CTRL_shuffled_visit.
  - POSITRON_bidir_obs trains retrospective costates on N_train ONLY, then infers
    `Lambda_hat_r` in a single read-only forward pass at test time (zero backward passes!).
  - Outputs structured receipt matching `positron01.observer_qualification.v1` to
    `receipts/observer_qualification.json`.

CPU-only, pure NumPy/SciPy, deterministic, zero GPU VRAM.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

# Prevent OpenBLAS / OpenMP thread-pool thrashing on small 24x24 CPU matrices
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import minimize

from eval_stats import holm_bonferroni, summarize_paired_contrast
from synthetic_recurrent_env import (
    NUM_CLASSES,
    NUM_TRANSITIONS,
    NUM_VISITS,
    REGIMES,
    SEMANTIC_OUT_DIM,
    STATE_DIM,
    TRANSITION_LABELS,
    FrozenRecurrentModel,
    SyntheticRoot,
    generate_dataset_split,
    summarize_environment_diagnostics,
    verify_analytic_derivatives,
)

THIS_DIR = Path(__file__).resolve().parent
RECEIPT_PATH = THIS_DIR / "receipts" / "observer_qualification.json"

METHODS: list[str] = [
    "SAE_static_recon",
    "BAE_transition_obs",
    "POSITRON_bidir_obs",
    "CTRL_static_only",
    "CTRL_shuffled_visit",
    "CTRL_output_confidence",
    "CTRL_exact_adjoint_symbolic",
]

MATCHED_CODE_BYTES = 96


# ---------------------------------------------------------------------------
# Generic math, regression, classification, and scoring utilities
# ---------------------------------------------------------------------------

def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form L2-regularized linear regression Y ~ X @ W + b."""
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    d = Xc.shape[1]
    A = Xc.T @ Xc + float(lam) * np.eye(d, dtype=np.float64)
    W = np.linalg.solve(A, Xc.T @ Yc)
    b = mu_y - mu_x @ W
    return W, b


class StandardizedMultinomialLogReg:
    """L2-regularized multinomial logistic regression solved via exact L-BFGS-B."""

    def __init__(self, n_classes: int = NUM_CLASSES, l2: float = 1e-2) -> None:
        self.n_classes = int(n_classes)
        self.l2 = float(l2)
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "StandardizedMultinomialLogReg":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n, d = X.shape
        c = self.n_classes

        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd = np.where(self.sd < 1e-8, 1.0, self.sd)
        Xs = (X - self.mu) / self.sd

        Y_oh = np.zeros((n, c), dtype=np.float64)
        Y_oh[np.arange(n), y] = 1.0

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            W = theta[: d * c].reshape(d, c)
            b = theta[d * c :]
            logits = Xs @ W + b[None, :]
            probs = _softmax(logits)
            log_probs = logits - np.max(logits, axis=1, keepdims=True)
            log_probs = log_probs - np.log(np.sum(np.exp(log_probs), axis=1, keepdims=True))
            ce = -float(np.mean(np.sum(Y_oh * log_probs, axis=1)))
            reg = 0.5 * self.l2 * float(np.sum(W * W))
            diff = (probs - Y_oh) / float(n)
            gW = Xs.T @ diff + self.l2 * W
            gb = np.sum(diff, axis=0)
            return ce + reg, np.concatenate([gW.ravel(), gb])

        theta0 = np.zeros(d * c + c, dtype=np.float64)
        res = minimize(
            loss_and_grad,
            theta0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 250, "ftol": 1e-10},
        )
        self.W = res.x[: d * c].reshape(d, c).copy()
        self.b = res.x[d * c :].copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.sd is not None and self.W is not None and self.b is not None
        Xs = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        return _softmax(Xs @ self.W + self.b[None, :])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)


def _select_best_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    l2_grid: tuple[float, ...] = (1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0),
) -> StandardizedMultinomialLogReg:
    best_clf: StandardizedMultinomialLogReg | None = None
    best_acc = -1.0
    best_nll = float("inf")
    for l2 in l2_grid:
        clf = StandardizedMultinomialLogReg(n_classes=NUM_CLASSES, l2=l2).fit(X_tr, y_tr)
        probs = clf.predict_proba(X_dev)
        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == y_dev))
        nll = -float(np.mean(np.log(np.clip(probs[np.arange(len(y_dev)), y_dev], 1e-12, 1.0))))
        if (acc > best_acc + 1e-12) or (abs(acc - best_acc) <= 1e-12 and nll < best_nll):
            best_acc = acc
            best_nll = nll
            best_clf = clf
    assert best_clf is not None
    return best_clf


def reconstruction_fidelity_score(H_true: np.ndarray, H_hat: np.ndarray) -> float:
    """Clamped ambient trajectory reconstruction fidelity in [0, 1]."""
    num = float(np.sum((H_true - H_hat) ** 2))
    den = float(np.sum(H_true ** 2)) + 1e-12
    return float(np.clip(1.0 - num / den, 0.0, 1.0))


def causal_perturbation_fidelity_score(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    """Exact intervention-change fidelity F_Delta = clip(1 - ||dY - dY_hat||^2 / ||dY||^2, 0, 1)."""
    num = float(np.sum((Y_true - Y_pred) ** 2))
    den = float(np.sum(Y_true ** 2)) + 1e-12
    return float(np.clip(1.0 - num / den, 0.0, 1.0))


def _safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _visible_transition_features(
    model: FrozenRecurrentModel,
    H_rep: np.ndarray,
    step_r: int,
) -> np.ndarray:
    """Class-symmetric trajectory features derived strictly from an observer's decoded H_rep."""
    V = np.array([model.readout_semantic_2bit(H_rep[t]) for t in range(NUM_VISITS)], dtype=np.float64)
    L = np.array([model.readout_logits(H_rep[t]) for t in range(NUM_VISITS)], dtype=np.float64)
    P = _softmax(L)
    confs = np.max(P, axis=1)
    # Top-2 margin at each visit
    L_sorted = np.sort(L, axis=1)
    margins = L_sorted[:, -1] - L_sorted[:, -2]

    h_curr = H_rep[step_r]
    h_next = H_rep[step_r + 1]
    dh = h_next - h_curr
    v_curr = V[step_r]
    v_next = V[step_r + 1]
    v_term = V[-1]
    dv = v_next - v_curr

    # Dark-fiber orthogonal state norms (purely read-only from W_read)
    hk_curr = model.P_ker_read @ h_curr
    hk_next = model.P_ker_read @ h_next
    dhk = hk_next - hk_curr

    step_oh = np.zeros(NUM_TRANSITIONS, dtype=np.float64)
    step_oh[step_r] = 1.0

    feats = np.array(
        [
            float(np.linalg.norm(v_curr)),
            float(np.linalg.norm(v_next)),
            float(np.linalg.norm(v_term)),
            float(np.linalg.norm(dv)),
            float(np.dot(v_curr, v_next)),
            float(np.dot(v_curr, v_term)),
            float(np.dot(v_next, v_term)),
            _safe_cos(v_curr, v_next),
            _safe_cos(v_curr, v_term),
            _safe_cos(v_next, v_term),
            float(confs[step_r]),
            float(confs[step_r + 1]),
            float(confs[-1]),
            float(confs[step_r + 1] - confs[step_r]),
            float(margins[step_r]),
            float(margins[step_r + 1]),
            float(margins[-1]),
            float(np.linalg.norm(h_curr)),
            float(np.linalg.norm(h_next)),
            float(np.linalg.norm(dh)),
            float(np.linalg.norm(hk_curr)),
            float(np.linalg.norm(hk_next)),
            float(np.linalg.norm(dhk)),
            _safe_cos(hk_curr, hk_next),
            float(np.argmax(L[step_r]) == np.argmax(L[step_r + 1])),
            float(np.argmax(L[step_r]) == np.argmax(L[-1])),
            float(np.argmax(L[step_r + 1]) == np.argmax(L[-1])),
        ],
        dtype=np.float64,
    )
    return np.concatenate([feats, step_oh])


def _bidirectional_dual_features(
    model: FrozenRecurrentModel,
    H_rep: np.ndarray,
    Lambda_rep: np.ndarray,
    step_r: int,
) -> np.ndarray:
    """Signature POSITRON bidirectional dual-pairing features <Lambda_r, h_r> & <Lambda_r, Delta_r>.

    Pairs forward trajectory states/increments with the retrospective costate field
    Lambda_rep in 2D semantic space, yielding class-symmetric transition invariants that
    expose delayed-visible agreement and wrong-attractor saturation.
    """
    base = _visible_transition_features(model, H_rep, step_r)
    V = np.array([model.readout_semantic_2bit(H_rep[t]) for t in range(NUM_VISITS)], dtype=np.float64)
    P_ker = model.P_ker_read
    P_vis = np.eye(STATE_DIM, dtype=np.float64) - P_ker

    # Transported ker(W_read) delayed-visible votes at r = 0, 1, 2
    T_ker = np.array([Lambda_rep[t] @ (P_ker @ H_rep[t]) for t in range(NUM_TRANSITIONS)], dtype=np.float64)
    T_all = np.array([Lambda_rep[t] @ H_rep[t] for t in range(NUM_TRANSITIONS)], dtype=np.float64)
    T_inc = np.array(
        [Lambda_rep[t] @ (H_rep[t + 1] - H_rep[t]) for t in range(NUM_TRANSITIONS)], dtype=np.float64
    )

    lam_ker_norms = np.array(
        [float(np.linalg.norm(Lambda_rep[t] @ P_ker, ord="fro")) for t in range(NUM_TRANSITIONS)],
        dtype=np.float64,
    )
    lam_vis_norms = np.array(
        [float(np.linalg.norm(Lambda_rep[t] @ P_vis, ord="fro")) for t in range(NUM_TRANSITIONS)],
        dtype=np.float64,
    )
    lam_tot_norms = np.array(
        [float(np.linalg.norm(Lambda_rep[t], ord="fro")) for t in range(NUM_TRANSITIONS)],
        dtype=np.float64,
    )

    # Dual pairings for the current transition step_r -> step_r + 1
    v_curr = V[step_r]
    v_next = V[step_r + 1]
    v_term = V[-1]
    t_ker_curr = T_ker[step_r]
    t_ker_0 = T_ker[0]
    t_ker_2 = T_ker[2]
    t_inc_curr = T_inc[step_r]

    # Mean transported delayed-visible vote across trajectory
    t_ker_mean = np.mean(T_ker, axis=0)

    # Gramian / saturation diagnostics (critical for R3 wrong-attractor saturation & R4 collapse!)
    # Exact closed-form 2x2 singular values of L_ker (avoids slow LAPACK SVD call per step)
    sv_ratios = []
    for t in range(NUM_TRANSITIONS):
        lk = Lambda_rep[t] @ P_ker  # [2, 24]
        g00 = float(np.dot(lk[0], lk[0]))
        g11 = float(np.dot(lk[1], lk[1]))
        g01 = float(np.dot(lk[0], lk[1]))
        tr = g00 + g11
        disc = math.sqrt(max(0.0, (g00 - g11) ** 2 + 4.0 * g01 * g01))
        sv1 = math.sqrt(max(0.0, 0.5 * (tr + disc)))
        sv2 = math.sqrt(max(0.0, 0.5 * (tr - disc)))
        sv_ratios.append(sv1)
        sv_ratios.append(sv2)

    # Log-scale observability energies for scale stability across R1/R2/R3/R4
    dual = np.array(
        [
            float(np.dot(v_curr, t_ker_curr)),
            float(np.dot(v_next, t_ker_curr)),
            float(np.dot(v_term, t_ker_curr)),
            float(np.dot(v_curr, t_ker_mean)),
            float(np.dot(v_next, t_ker_mean)),
            float(np.dot(v_curr, t_ker_0)),
            float(np.dot(v_next, t_ker_0)),
            float(np.dot(v_curr, t_ker_2)),
            float(np.dot(v_next, t_ker_2)),
            _safe_cos(v_curr, t_ker_curr),
            _safe_cos(v_next, t_ker_curr),
            _safe_cos(v_curr, t_ker_mean),
            _safe_cos(v_next, t_ker_mean),
            _safe_cos(v_term, t_ker_mean),
            float(np.dot(v_curr, t_inc_curr)),
            float(np.dot(v_next, t_inc_curr)),
            _safe_cos(v_curr, t_inc_curr),
            _safe_cos(v_next, t_inc_curr),
            float(np.linalg.norm(t_ker_curr)),
            float(np.linalg.norm(t_ker_mean)),
            float(np.linalg.norm(t_inc_curr)),
            float(np.linalg.norm(T_all[step_r])),
            lam_ker_norms[0],
            lam_ker_norms[1],
            lam_ker_norms[2],
            lam_vis_norms[0],
            lam_vis_norms[1],
            lam_vis_norms[2],
            lam_ker_norms[step_r] / (lam_vis_norms[step_r] + 1e-6),
            lam_tot_norms[0] / (lam_tot_norms[2] + 1e-6),
            lam_ker_norms[0] / (lam_ker_norms[2] + 1e-6),
            math.log1p(float(np.sum(lam_ker_norms ** 2))),
            math.log1p(float(np.sum(lam_vis_norms ** 2))),
            *sv_ratios,
        ],
        dtype=np.float64,
    )
    return np.concatenate([base, dual])


# ---------------------------------------------------------------------------
# 1. SAE_static_recon (code_bytes = 96: 4 visits x Top-6 x (uint16 + float16))
# ---------------------------------------------------------------------------

class SAEStaticReconObserver:
    """Per-visit Top-6 Sparse Autoencoder trained purely on Euclidean reconstruction."""

    name = "SAE_static_recon"
    code_bytes = MATCHED_CODE_BYTES  # 4 visits * 6 atoms * (2B uint16 + 2B float16) = 96 bytes
    is_symbolic_upper_bound = False

    def __init__(self, n_atoms: int = 48, top_k: int = 6, seed: int = 1101) -> None:
        self.n_atoms = int(n_atoms)
        self.top_k = int(top_k)
        self.seed = int(seed)
        self.mu = np.zeros(STATE_DIM, dtype=np.float64)
        self.W_enc = np.zeros((n_atoms, STATE_DIM), dtype=np.float64)
        self.b_enc = np.zeros(n_atoms, dtype=np.float64)
        self.W_dec = np.zeros((STATE_DIM, n_atoms), dtype=np.float64)
        self.W_y: list[np.ndarray] = []
        self.b_y: list[np.ndarray] = []
        self.trans_clf: StandardizedMultinomialLogReg | None = None

    def _encode_batch(self, X: np.ndarray) -> np.ndarray:
        """Top-k ReLU encoding with physical uint16-index + float16-value quantization."""
        Xc = X - self.mu[None, :]
        pre = Xc @ self.W_enc.T + self.b_enc[None, :]
        act = np.maximum(0.0, pre)
        # Keep top_k largest activations per row
        n = act.shape[0]
        idx = np.argpartition(act, -self.top_k, axis=1)[:, -self.top_k :].astype(np.uint16)
        rows = np.arange(n)[:, None]
        vals = act[rows, idx].astype(np.float16).astype(np.float64)
        code = np.zeros_like(act)
        code[rows, idx] = vals
        return code

    def _decode_batch(self, code: np.ndarray) -> np.ndarray:
        return code @ self.W_dec.T + self.mu[None, :]

    def fit(
        self,
        model: FrozenRecurrentModel,
        train_roots: list[SyntheticRoot],
        dev_roots: list[SyntheticRoot],
    ) -> None:
        rng = np.random.default_rng(self.seed)
        X_tr = np.vstack([r.H for r in train_roots])  # [512, 24]
        self.mu = X_tr.mean(axis=0)
        Xc = X_tr - self.mu[None, :]

        # Initialize dictionary from normalized data samples + PCA directions so training converges cleanly
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        D_init = np.zeros((STATE_DIM, self.n_atoms), dtype=np.float64)
        for i in range(STATE_DIM):
            D_init[:, i] = vt[i]
            D_init[:, i + STATE_DIM] = -vt[i]
        D_init += rng.normal(0.0, 0.08, size=D_init.shape)
        D_init /= np.linalg.norm(D_init, axis=0, keepdims=True) + 1e-12

        self.W_dec = D_init.copy()
        self.W_enc = D_init.T.copy()
        self.b_enc = np.zeros(self.n_atoms, dtype=np.float64)

        # Adam optimization on Euclidean reconstruction MSE ||h - h_hat||^2
        lr = 0.015
        m_we = np.zeros_like(self.W_enc)
        v_we = np.zeros_like(self.W_enc)
        m_be = np.zeros_like(self.b_enc)
        v_be = np.zeros_like(self.b_enc)
        m_wd = np.zeros_like(self.W_dec)
        v_wd = np.zeros_like(self.W_dec)
        b1, b2, eps = 0.9, 0.999, 1e-8

        n_samples = Xc.shape[0]
        for step in range(1, 321):
            pre = Xc @ self.W_enc.T + self.b_enc[None, :]
            act = np.maximum(0.0, pre)
            idx = np.argpartition(act, -self.top_k, axis=1)[:, -self.top_k :]
            mask = np.zeros_like(act)
            rows = np.arange(n_samples)[:, None]
            mask[rows, idx] = (act[rows, idx] > 0.0).astype(np.float64)
            z = act * mask
            recon = z @ self.W_dec.T
            err = (recon - Xc) * (2.0 / float(n_samples))

            g_wd = err.T @ z
            g_z = err @ self.W_dec
            g_pre = g_z * mask
            g_we = g_pre.T @ Xc
            g_be = np.sum(g_pre, axis=0)

            for p, g, m, v in (
                (self.W_enc, g_we, m_we, v_we),
                (self.b_enc, g_be, m_be, v_be),
                (self.W_dec, g_wd, m_wd, v_wd),
            ):
                m[:] = b1 * m + (1.0 - b1) * g
                v[:] = b2 * v + (1.0 - b2) * (g * g)
                m_hat = m / (1.0 - b1**step)
                v_hat = v / (1.0 - b2**step)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

            # Unit-norm decoder columns
            norms = np.linalg.norm(self.W_dec, axis=0, keepdims=True)
            self.W_dec /= np.maximum(norms, 1e-12)

        # Fit read-only per-visit forward linear map W_y[r]: SAE-decoded h_hat_r -> y_sem(h_3)
        # using relative sample weighting (so high-norm R2 doesn't crush R1/R3 probe scale).
        # Select best L2 ridge lambda strictly on N_dev.
        self.W_y = []
        self.b_y = []
        H_tr_hat = np.array([self._decode_batch(self._encode_batch(r.H)) for r in train_roots])
        H_dev_hat = np.array([self._decode_batch(self._encode_batch(r.H)) for r in dev_roots])
        Y_tr_sem = np.array([r.y_sem_terminal for r in train_roots], dtype=np.float64)
        Y_dev_sem = np.array([r.y_sem_terminal for r in dev_roots], dtype=np.float64)
        for v_idx in range(NUM_TRANSITIONS):
            w_tr = 1.0 / (np.linalg.norm(H_tr_hat[:, v_idx, :], axis=1, keepdims=True) + 0.5)
            X_r = H_tr_hat[:, v_idx, :] * w_tr
            Y_r = Y_tr_sem * w_tr
            X_d = H_dev_hat[:, v_idx, :]
            best_mse = float("inf")
            best_wb = None
            for lam in (1e-3, 1e-2, 1e-1, 1.0, 5.0, 20.0):
                W, b = _fit_ridge(X_r, Y_r, lam)
                pred = X_d @ W
                mse = float(np.mean((pred - Y_dev_sem) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_wb = (W, b)
            assert best_wb is not None
            self.W_y.append(best_wb[0])
            self.b_y.append(best_wb[1])

        # Fit semantic transition classifier strictly from decoded SAE trajectory + code norms
        X_clf_tr, y_clf_tr = self._build_trans_dataset(model, train_roots)
        X_clf_dev, y_clf_dev = self._build_trans_dataset(model, dev_roots)
        self.trans_clf = _select_best_logreg(X_clf_tr, y_clf_tr, X_clf_dev, y_clf_dev)

    def _trans_features_for_root(
        self, model: FrozenRecurrentModel, codes: np.ndarray, H_hat: np.ndarray, step_r: int
    ) -> np.ndarray:
        base = _visible_transition_features(model, H_hat, step_r)
        a_curr = codes[step_r]
        a_next = codes[step_r + 1]
        extra = np.array(
            [
                float(np.linalg.norm(a_curr)),
                float(np.linalg.norm(a_next)),
                float(np.linalg.norm(a_next - a_curr)),
                _safe_cos(a_curr, a_next),
                float(np.sum((a_curr > 0) & (a_next > 0))) / float(self.top_k),
            ],
            dtype=np.float64,
        )
        return np.concatenate([base, extra])

    def _build_trans_dataset(
        self, model: FrozenRecurrentModel, roots: list[SyntheticRoot]
    ) -> tuple[np.ndarray, np.ndarray]:
        feats = []
        labels = []
        for root in roots:
            codes = self._encode_batch(root.H)
            H_hat = self._decode_batch(codes)
            for r in range(NUM_TRANSITIONS):
                feats.append(self._trans_features_for_root(model, codes, H_hat, r))
                labels.append(int(root.transitions[r]))
        return np.array(feats, dtype=np.float64), np.array(labels, dtype=np.int64)

    def predict_root(
        self, model: FrozenRecurrentModel, root: SyntheticRoot
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        codes = self._encode_batch(root.H)
        H_hat = self._decode_batch(codes)
        assert self.trans_clf is not None
        X_t = np.array(
            [self._trans_features_for_root(model, codes, H_hat, r) for r in range(NUM_TRANSITIONS)],
            dtype=np.float64,
        )
        tau_hat = self.trans_clf.predict(X_t)

        # Batched SAE reconstructed perturbation shifts: Dec(Enc(h_r + delta_h)) - Dec(Enc(h_r))
        n_p = len(root.perturbations)
        H_pert_batch = np.array(
            [root.H[p.visit_idx] + p.delta_h for p in root.perturbations], dtype=np.float64
        )
        H_pert_hat = self._decode_batch(self._encode_batch(H_pert_batch))
        Y_pred = np.empty((n_p, SEMANTIC_OUT_DIM), dtype=np.float64)
        for k, pert in enumerate(root.perturbations):
            r = pert.visit_idx
            delta_h_hat = H_pert_hat[k] - H_hat[r]
            Y_pred[k] = delta_h_hat @ self.W_y[r]
        return H_hat, tau_hat, Y_pred, False


# ---------------------------------------------------------------------------
# 2. BAE_transition_obs (code_bytes = 96: 24 float32 visit-balanced trajectory + increment chart)
# ---------------------------------------------------------------------------

class BAETransitionObserver:
    """Visit-balanced trajectory + increment bounded-distortion observer (forward-only, no adjoints).

    Encodes the visit-balanced trajectory + increment vector `[h_0/s_0, Delta_1/s_1,
    Delta_2/s_2, Delta_3/s_3]` into a smooth, strictly matched 24-float32 (96-byte)
    bounded-distortion bottleneck trained via BAE Proposition 2 per-sample relative
    normalization (preventing both cross-visit norm starvation and high-amplitude regime
    starvation, with zero discrete Top-k support switching). Strictly forward-only:
    uses ZERO retrospective adjoint supervision.
    """

    name = "BAE_transition_obs"
    code_bytes = MATCHED_CODE_BYTES  # 24 float32 = 96 bytes
    is_symbolic_upper_bound = False

    def __init__(self, code_dim: int = 24) -> None:
        assert code_dim * 4 == MATCHED_CODE_BYTES
        self.code_dim = int(code_dim)
        self.visit_scales = np.ones(NUM_VISITS, dtype=np.float64)
        self.mu_flat = np.zeros(NUM_VISITS * STATE_DIM, dtype=np.float64)
        self.V_bae = np.zeros((NUM_VISITS * STATE_DIM, code_dim), dtype=np.float64)
        self.W_y: list[np.ndarray] = []
        self.trans_clf: StandardizedMultinomialLogReg | None = None

    def _traj_to_scaled_flat(self, H: np.ndarray) -> np.ndarray:
        blocks = np.stack([H[0], H[1] - H[0], H[2] - H[1], H[3] - H[2]], axis=0)
        scaled = blocks / self.visit_scales[:, None]
        return scaled.ravel()

    def _encode_trajectory(self, H: np.ndarray) -> np.ndarray:
        flat = self._traj_to_scaled_flat(H)
        return ((flat - self.mu_flat) @ self.V_bae).astype(np.float32)  # exact 24 float32 = 96 bytes

    def _decode_trajectory(self, code_f32: np.ndarray) -> np.ndarray:
        flat_hat = code_f32.astype(np.float64) @ self.V_bae.T + self.mu_flat
        blocks_hat = flat_hat.reshape(NUM_VISITS, STATE_DIM) * self.visit_scales[:, None]
        H_hat = np.empty((NUM_VISITS, STATE_DIM), dtype=np.float64)
        H_hat[0] = blocks_hat[0]
        for r in range(1, NUM_VISITS):
            H_hat[r] = H_hat[r - 1] + blocks_hat[r]
        return H_hat

    def fit(
        self,
        model: FrozenRecurrentModel,
        train_roots: list[SyntheticRoot],
        dev_roots: list[SyntheticRoot],
    ) -> None:
        # 1. Visit-balanced scaling across h_0, Delta_1, Delta_2, Delta_3 (BAE Prop 2)
        raw_blocks = np.array(
            [np.stack([r.H[0], r.H[1] - r.H[0], r.H[2] - r.H[1], r.H[3] - r.H[2]], axis=0) for r in train_roots],
            dtype=np.float64,
        )  # [N_train, 4, 24]
        for b_idx in range(NUM_VISITS):
            norms = np.linalg.norm(raw_blocks[:, b_idx, :], axis=1)
            self.visit_scales[b_idx] = float(np.median(norms)) + 1e-8

        # 2. Relative-normalized trajectory SVD (equal weight per root so R2 dark fibers don't starve R1/R3)
        X_tr_flat = np.array([self._traj_to_scaled_flat(r.H) for r in train_roots], dtype=np.float64)
        self.mu_flat = X_tr_flat.mean(axis=0)
        Xc = X_tr_flat - self.mu_flat[None, :]
        row_norms = np.linalg.norm(Xc, axis=1, keepdims=True)
        X_rel = Xc / np.maximum(row_norms, 1e-8)
        _, _, vt = np.linalg.svd(X_rel, full_matrices=False)
        self.V_bae = vt[: self.code_dim].T.copy()  # [96, 24]

        # 3. Fit forward-only relative-weighted visit-to-terminal readout W_y[r] (ZERO adjoints!)
        H_tr_hat = np.array([self._decode_trajectory(self._encode_trajectory(r.H)) for r in train_roots])
        H_dev_hat = np.array([self._decode_trajectory(self._encode_trajectory(r.H)) for r in dev_roots])
        Y_tr_sem = np.array([r.y_sem_terminal for r in train_roots], dtype=np.float64)
        Y_dev_sem = np.array([r.y_sem_terminal for r in dev_roots], dtype=np.float64)

        self.W_y = []
        for v_idx in range(NUM_TRANSITIONS):
            w_tr = 1.0 / (np.linalg.norm(H_tr_hat[:, v_idx, :], axis=1, keepdims=True) + 0.5)
            X_r = H_tr_hat[:, v_idx, :] * w_tr
            Y_r = Y_tr_sem * w_tr
            X_d = H_dev_hat[:, v_idx, :]
            best_mse = float("inf")
            best_W = None
            for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 5.0, 20.0):
                W, _ = _fit_ridge(X_r, Y_r, lam)
                mse = float(np.mean((X_d @ W - Y_dev_sem) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_W = W
            assert best_W is not None
            self.W_y.append(best_W)

        # 4. Fit semantic transition classifier strictly on BAE code + decoded trajectory
        X_clf_tr, y_clf_tr = self._build_trans_dataset(model, train_roots)
        X_clf_dev, y_clf_dev = self._build_trans_dataset(model, dev_roots)
        self.trans_clf = _select_best_logreg(X_clf_tr, y_clf_tr, X_clf_dev, y_clf_dev)

    def _trans_features_for_root(
        self, model: FrozenRecurrentModel, code_f32: np.ndarray, H_hat: np.ndarray, step_r: int
    ) -> np.ndarray:
        base = _visible_transition_features(model, H_hat, step_r)
        c = code_f32.astype(np.float64)
        extra = np.array(
            [
                float(np.linalg.norm(c)),
                float(np.linalg.norm(c[:8])),
                float(np.linalg.norm(c[8:16])),
                float(np.linalg.norm(c[16:])),
            ],
            dtype=np.float64,
        )
        return np.concatenate([base, extra])

    def _build_trans_dataset(
        self, model: FrozenRecurrentModel, roots: list[SyntheticRoot]
    ) -> tuple[np.ndarray, np.ndarray]:
        feats = []
        labels = []
        for root in roots:
            code = self._encode_trajectory(root.H)
            H_hat = self._decode_trajectory(code)
            for r in range(NUM_TRANSITIONS):
                feats.append(self._trans_features_for_root(model, code, H_hat, r))
                labels.append(int(root.transitions[r]))
        return np.array(feats, dtype=np.float64), np.array(labels, dtype=np.int64)

    def predict_root(
        self, model: FrozenRecurrentModel, root: SyntheticRoot
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        code = self._encode_trajectory(root.H)
        H_hat = self._decode_trajectory(code)
        assert self.trans_clf is not None
        X_t = np.array(
            [self._trans_features_for_root(model, code, H_hat, r) for r in range(NUM_TRANSITIONS)],
            dtype=np.float64,
        )
        tau_hat = self.trans_clf.predict(X_t)

        # Smooth bounded-distortion forward perturbation response through BAE's 96-byte projector
        Y_pred = np.empty((len(root.perturbations), SEMANTIC_OUT_DIM), dtype=np.float64)
        for k, pert in enumerate(root.perturbations):
            r = pert.visit_idx
            H_pert = root.H.copy()
            H_pert[r] = H_pert[r] + pert.delta_h
            H_pert_hat = self._decode_trajectory(self._encode_trajectory(H_pert))
            delta_h_hat = H_pert_hat[r] - H_hat[r]
            Y_pred[k] = delta_h_hat @ self.W_y[r]
        return H_hat, tau_hat, Y_pred, False


# ---------------------------------------------------------------------------
# 3. POSITRON_bidir_obs (code_bytes = 96: 12 fwd causal + 8 costate + 4 ambient float32)
# ---------------------------------------------------------------------------

class POSITRONBidirectionalObserver:
    """Learned bidirectional read-only observer with matched 96-byte code and UNKNOWN abstention.

    Training (on N_train frozen trajectories ONLY):
      1. Estimates the delayed-visible observability subspace `U_obs` via the empirical
         training retrospective Gramian `G_train = E[sum_r Lambda_r^T Lambda_r]`,
         automatically annihilating orthogonal dark-fiber nuisance modes (`ker(G_train)`).
      2. Learns a strictly matched 24-float32 (96-byte) joint bottleneck code:
           - `z_fwd` (12 float32): visit-balanced causal trajectory + increment code
           - `z_adj` ( 8 float32): learned retrospective costate field code (`Lambda_hat_r`)
           - `z_amb` ( 4 float32): orthogonal ambient summary for forward reconstruction
      3. Calibrates the partial-chart `UNKNOWN` abstention threshold `tau_obs` strictly on
         N_dev using predicted delayed-visible observability energy `E_delay_obs(H)`.

    Inference (strictly single forward read-only pass — ZERO backward passes through Phi!):
      Encodes `H -> z_pos (96 bytes)` -> decodes `(H_hat, Lambda_hat)` -> checks
      partial-chart observability `E_delay_obs >= tau_obs` -> outputs `(H_hat, tau_hat, Lambda_hat @ delta_h)`
      or abstains cleanly (`UNKNOWN`) on zero-observability dark-fiber trajectories.
    """

    name = "POSITRON_bidir_obs"
    code_bytes = MATCHED_CODE_BYTES  # (12 + 8 + 4) * 4 bytes = 96 bytes
    is_symbolic_upper_bound = False

    def __init__(self, d_obs: int = 12, k_fwd: int = 12, k_adj: int = 8, k_amb: int = 4) -> None:
        assert (k_fwd + k_adj + k_amb) * 4 == MATCHED_CODE_BYTES
        self.d_obs = int(d_obs)
        self.k_fwd = int(k_fwd)
        self.k_adj = int(k_adj)
        self.k_amb = int(k_amb)

        # Learned training-only observability basis
        self.U_obs: np.ndarray = np.zeros((STATE_DIM, d_obs), dtype=np.float64)
        # Forward causal trajectory chart
        self.mu_u_flat: np.ndarray = np.zeros(NUM_VISITS * d_obs, dtype=np.float64)
        self.V_fwd: np.ndarray = np.zeros((NUM_VISITS * d_obs, k_fwd), dtype=np.float64)
        # Ambient orthogonal dark-fiber summary chart
        self.mu_amb_flat: np.ndarray = np.zeros(NUM_VISITS * STATE_DIM, dtype=np.float64)
        self.V_amb: np.ndarray = np.zeros((NUM_VISITS * STATE_DIM, k_amb), dtype=np.float64)
        # Retrospective costate field encoder (single forward pass!) and decoder
        self.mu_feat: np.ndarray = np.zeros(1, dtype=np.float64)
        self.sd_feat: np.ndarray = np.ones(1, dtype=np.float64)
        self.W_adj_enc: np.ndarray = np.zeros((1, k_adj), dtype=np.float64)
        self.b_adj_enc: np.ndarray = np.zeros(k_adj, dtype=np.float64)
        self.mu_lam_u: np.ndarray = np.zeros(NUM_TRANSITIONS * SEMANTIC_OUT_DIM * d_obs, dtype=np.float64)
        self.V_adj: np.ndarray = np.zeros((NUM_TRANSITIONS * SEMANTIC_OUT_DIM * d_obs, k_adj), dtype=np.float64)

        # Partial-chart UNKNOWN abstention threshold calibrated on N_dev
        self.tau_obs: float = 1.0
        self.trans_clf: StandardizedMultinomialLogReg | None = None

    def _nonlinear_causal_features(self, U: np.ndarray) -> np.ndarray:
        """Visit-balanced linear + even-saturation features of U = H @ U_obs [4, 12].

        Even saturation terms `tanh(u)^2` and visit norms capture the exact `sech^2`
        Jacobian nonlinearity of Phi without running any backward pass at test time.
        """
        u_flat = U.ravel()  # 48
        dU = np.diff(U, axis=0)  # [3, 12]
        du_flat = dU.ravel()  # 36
        # Multi-scale even saturation basis capturing tanh'(a*z) = 1 - tanh^2(a*z)
        sq1 = np.tanh(1.2 * U).ravel() ** 2  # 48
        sq2 = np.tanh(1.8 * U).ravel() ** 2  # 48
        sq3 = np.tanh(2.5 * U).ravel() ** 2  # 48
        dsq = np.tanh(1.5 * dU).ravel() ** 2  # 36
        # Visit-wise L2 energies and cross-visit inner products
        visit_norms = np.linalg.norm(U, axis=1)  # 4
        inc_norms = np.linalg.norm(dU, axis=1)   # 3
        cross = np.array(
            [
                float(np.dot(U[0], U[1])),
                float(np.dot(U[1], U[2])),
                float(np.dot(U[2], U[3])),
                float(np.dot(U[0], U[3])),
            ],
            dtype=np.float64,
        )
        return np.concatenate([u_flat, du_flat, sq1, sq2, sq3, dsq, visit_norms, inc_norms, cross])

    def _encode_to_code(self, H: np.ndarray) -> np.ndarray:
        """Single forward read-only pass encoding H [4, 24] -> strictly 24 float32 (96 bytes)."""
        U = H @ self.U_obs  # [4, 12] (zero dark-fiber leakage!)
        u_flat = U.ravel()
        z_fwd = ((u_flat - self.mu_u_flat) @ self.V_fwd).astype(np.float32)  # 12 float32

        feat = self._nonlinear_causal_features(U)
        feat_s = (feat - self.mu_feat) / self.sd_feat
        z_adj = (feat_s @ self.W_adj_enc + self.b_adj_enc).astype(np.float32)  # 8 float32

        # Orthogonal ambient residual projection for forward reconstruction budget
        H_orth = H - U @ self.U_obs.T
        z_amb = ((H_orth.ravel() - self.mu_amb_flat) @ self.V_amb).astype(np.float32)  # 4 float32

        return np.concatenate([z_fwd, z_adj, z_amb]).astype(np.float32)  # exact 24 float32 = 96 bytes

    def _decode_from_code(self, code_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Decode (H_hat [4, 24], Lambda_hat [3, 2, 24]) strictly from 96-byte code."""
        c = code_f32.astype(np.float64)
        z_fwd = c[: self.k_fwd]
        z_adj = c[self.k_fwd : self.k_fwd + self.k_adj]
        z_amb = c[self.k_fwd + self.k_adj :]

        u_flat_hat = z_fwd @ self.V_fwd.T + self.mu_u_flat
        U_hat = u_flat_hat.reshape(NUM_VISITS, self.d_obs)

        h_amb_flat = z_amb @ self.V_amb.T + self.mu_amb_flat
        H_amb_hat = h_amb_flat.reshape(NUM_VISITS, STATE_DIM)
        H_hat = U_hat @ self.U_obs.T + H_amb_hat

        lam_u_flat = z_adj @ self.V_adj.T + self.mu_lam_u
        Lam_u = lam_u_flat.reshape(NUM_TRANSITIONS, SEMANTIC_OUT_DIM, self.d_obs)
        Lambda_hat = np.einsum("rkd,md->rkm", Lam_u, self.U_obs)  # [3, 2, 24]
        return H_hat, Lambda_hat

    @staticmethod
    def _delayed_observability_energy(model: FrozenRecurrentModel, Lambda_hat: np.ndarray) -> float:
        """Estimated delayed-visible observability energy sum_r ||Lambda_hat_r @ P_ker_read||_F^2."""
        total = 0.0
        for r in range(NUM_TRANSITIONS):
            lk = Lambda_hat[r] @ model.P_ker_read
            total += float(np.sum(lk * lk))
        return total

    def fit(
        self,
        model: FrozenRecurrentModel,
        train_roots: list[SyntheticRoot],
        dev_roots: list[SyntheticRoot],
    ) -> None:
        # 1. Empirical training retrospective observability Gramian (train_roots ONLY!)
        G_train = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
        for root in train_roots:
            for r in range(NUM_TRANSITIONS):
                lam = root.exact_lambdas[r]
                G_train += lam.T @ lam
        G_train /= float(len(train_roots) * NUM_TRANSITIONS)
        evals, evecs = np.linalg.eigh(G_train)
        order = np.argsort(evals)[::-1]
        self.U_obs = np.ascontiguousarray(evecs[:, order[: self.d_obs]], dtype=np.float64)

        # 2. Forward causal trajectory chart (12 float32s)
        U_tr = np.array([(r.H @ self.U_obs).ravel() for r in train_roots], dtype=np.float64)
        self.mu_u_flat = U_tr.mean(axis=0)
        _, _, vt_u = np.linalg.svd(U_tr - self.mu_u_flat[None, :], full_matrices=False)
        self.V_fwd = vt_u[: self.k_fwd].T.copy()

        # 3. Ambient orthogonal dark-fiber summary chart (4 float32s)
        H_orth_tr = np.array(
            [(r.H - (r.H @ self.U_obs) @ self.U_obs.T).ravel() for r in train_roots],
            dtype=np.float64,
        )
        self.mu_amb_flat = H_orth_tr.mean(axis=0)
        _, _, vt_a = np.linalg.svd(H_orth_tr - self.mu_amb_flat[None, :], full_matrices=False)
        self.V_amb = vt_a[: self.k_amb].T.copy()

        # 4. Retrospective costate field bottleneck (8 float32s) trained on N_train adjoints ONLY
        Lam_u_tr = np.array(
            [np.einsum("rkm,md->rkd", r.exact_lambdas, self.U_obs).ravel() for r in train_roots],
            dtype=np.float64,
        )
        Lam_u_dev = np.array(
            [np.einsum("rkm,md->rkd", r.exact_lambdas, self.U_obs).ravel() for r in dev_roots],
            dtype=np.float64,
        )
        self.mu_lam_u = Lam_u_tr.mean(axis=0)
        _, _, vt_l = np.linalg.svd(Lam_u_tr - self.mu_lam_u[None, :], full_matrices=False)
        self.V_adj = vt_l[: self.k_adj].T.copy()
        Z_adj_tr_target = (Lam_u_tr - self.mu_lam_u[None, :]) @ self.V_adj  # [N_train, 8]

        F_tr = np.array([self._nonlinear_causal_features(r.H @ self.U_obs) for r in train_roots], dtype=np.float64)
        F_dev = np.array([self._nonlinear_causal_features(r.H @ self.U_obs) for r in dev_roots], dtype=np.float64)
        self.mu_feat = F_tr.mean(axis=0)
        self.sd_feat = F_tr.std(axis=0)
        self.sd_feat = np.where(self.sd_feat < 1e-8, 1.0, self.sd_feat)
        F_tr_s = (F_tr - self.mu_feat) / self.sd_feat
        F_dev_s = (F_dev - self.mu_feat) / self.sd_feat

        # Tune ridge regularization strictly on N_dev costate reconstruction MSE
        best_mse = float("inf")
        best_wb = None
        for lam in (1e-2, 1e-1, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 60.0):
            W, b = _fit_ridge(F_tr_s, Z_adj_tr_target, lam)
            Z_dev_pred = (F_dev_s @ W + b[None, :]).astype(np.float32).astype(np.float64)
            Lam_dev_pred = Z_dev_pred @ self.V_adj.T + self.mu_lam_u[None, :]
            mse = float(np.mean((Lam_dev_pred - Lam_u_dev) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_wb = (W, b)
        assert best_wb is not None
        self.W_adj_enc, self.b_adj_enc = best_wb

        # 5. Calibrate partial-chart UNKNOWN abstention threshold tau_obs strictly on N_dev
        # Observable support is defined strictly by the frozen model's own delayed-visible Gramian
        # on N_dev (positive vs collapsed zero-observability Gramian), never using heldout data.
        dev_energies = []
        dev_is_obs = []
        for r in dev_roots:
            code = self._encode_to_code(r.H)
            _, lam_hat = self._decode_from_code(code)
            dev_energies.append(self._delayed_observability_energy(model, lam_hat))
            dev_is_obs.append(r.delayed_gramian_norm > 1e-3)
        obs_vals = [e for e, flag in zip(dev_energies, dev_is_obs) if flag]
        unobs_vals = [e for e, flag in zip(dev_energies, dev_is_obs) if not flag]
        if obs_vals and unobs_vals:
            lo = max(unobs_vals)
            hi = min(obs_vals)
            # Geometric midpoint when separated; otherwise quantile midpoint
            if hi > lo and lo > 0.0:
                self.tau_obs = float(math.sqrt(lo * hi))
            else:
                self.tau_obs = float(0.5 * (lo + hi))
        else:
            self.tau_obs = 1.0

        # 6. Fit bidirectional semantic transition classifier on observable training roots
        # (Unobservable zero-Gramian trajectories are abstained via partial-chart gate!)
        obs_train = [r for r in train_roots if r.delayed_gramian_norm > 1e-3]
        obs_dev = [r for r in dev_roots if r.delayed_gramian_norm > 1e-3]
        X_clf_tr, y_clf_tr = self._build_trans_dataset(model, obs_train)
        X_clf_dev, y_clf_dev = self._build_trans_dataset(model, obs_dev)
        self.trans_clf = _select_best_logreg(X_clf_tr, y_clf_tr, X_clf_dev, y_clf_dev)

    def _build_trans_dataset(
        self, model: FrozenRecurrentModel, roots: list[SyntheticRoot]
    ) -> tuple[np.ndarray, np.ndarray]:
        feats = []
        labels = []
        for root in roots:
            code = self._encode_to_code(root.H)
            H_hat, Lambda_hat = self._decode_from_code(code)
            for r in range(NUM_TRANSITIONS):
                feats.append(_bidirectional_dual_features(model, H_hat, Lambda_hat, r))
                labels.append(int(root.transitions[r]))
        return np.array(feats, dtype=np.float64), np.array(labels, dtype=np.int64)

    def predict_trajectory_and_perts(
        self,
        model: FrozenRecurrentModel,
        H_obs: np.ndarray,
        perturbations: list[Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Single read-only forward pass from H_obs (zero backward passes through Phi)."""
        code = self._encode_to_code(H_obs)
        H_hat, Lambda_hat = self._decode_from_code(code)
        e_obs = self._delayed_observability_energy(model, Lambda_hat)
        abstained = bool(e_obs < self.tau_obs)

        if abstained:
            # Partial-chart UNKNOWN abstention: refuses to hallucinate transitions or causal shifts
            tau_hat = np.full(NUM_TRANSITIONS, -1, dtype=np.int64)
            Y_pred = np.zeros((len(perturbations), SEMANTIC_OUT_DIM), dtype=np.float64)
            return H_hat, tau_hat, Y_pred, True

        assert self.trans_clf is not None
        X_t = np.array(
            [_bidirectional_dual_features(model, H_hat, Lambda_hat, r) for r in range(NUM_TRANSITIONS)],
            dtype=np.float64,
        )
        tau_hat = self.trans_clf.predict(X_t)
        Y_pred = np.empty((len(perturbations), SEMANTIC_OUT_DIM), dtype=np.float64)
        for k, pert in enumerate(perturbations):
            Y_pred[k] = Lambda_hat[pert.visit_idx] @ pert.delta_h
        return H_hat, tau_hat, Y_pred, False

    def predict_root(
        self, model: FrozenRecurrentModel, root: SyntheticRoot
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        return self.predict_trajectory_and_perts(model, root.H, root.perturbations)


# ---------------------------------------------------------------------------
# 4. CTRL_static_only (code_bytes = 96: terminal visit h_3 only)
# ---------------------------------------------------------------------------

class StaticOnlyControl:
    """Single terminal-visit static readout baseline observing h_3 only."""

    name = "CTRL_static_only"
    code_bytes = MATCHED_CODE_BYTES  # 24 float32 (h_3) = 96 bytes
    is_symbolic_upper_bound = False

    def __init__(self) -> None:
        self.W_rec: np.ndarray = np.zeros((STATE_DIM, NUM_VISITS * STATE_DIM), dtype=np.float64)
        self.b_rec: np.ndarray = np.zeros(NUM_VISITS * STATE_DIM, dtype=np.float64)
        self.W_y: np.ndarray = np.zeros((STATE_DIM, SEMANTIC_OUT_DIM), dtype=np.float64)
        self.trans_clf: StandardizedMultinomialLogReg | None = None

    @staticmethod
    def _static_features(model: FrozenRecurrentModel, h3: np.ndarray, step_r: int) -> np.ndarray:
        logits = model.readout_logits(h3)
        probs = _softmax(logits)
        v_term = model.readout_semantic_2bit(h3)
        l_sorted = np.sort(logits)
        hk = model.P_ker_read @ h3
        step_oh = np.zeros(NUM_TRANSITIONS, dtype=np.float64)
        step_oh[step_r] = 1.0
        feats = np.array(
            [
                float(np.linalg.norm(v_term)),
                float(np.max(probs)),
                float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)))),
                float(l_sorted[-1] - l_sorted[-2]),
                float(np.linalg.norm(h3)),
                float(np.linalg.norm(hk)),
            ],
            dtype=np.float64,
        )
        return np.concatenate([feats, step_oh])

    def fit(
        self,
        model: FrozenRecurrentModel,
        train_roots: list[SyntheticRoot],
        dev_roots: list[SyntheticRoot],
    ) -> None:
        X_tr = np.array([r.H[-1].astype(np.float32).astype(np.float64) for r in train_roots])
        Y_tr_rec = np.array([r.H.ravel() for r in train_roots], dtype=np.float64)
        X_dev = np.array([r.H[-1].astype(np.float32).astype(np.float64) for r in dev_roots])
        Y_dev_rec = np.array([r.H.ravel() for r in dev_roots], dtype=np.float64)

        best_mse = float("inf")
        for lam in (1e-1, 1.0, 5.0, 20.0, 100.0):
            W, b = _fit_ridge(X_tr, Y_tr_rec, lam)
            mse = float(np.mean((X_dev @ W + b[None, :] - Y_dev_rec) ** 2))
            if mse < best_mse:
                best_mse = mse
                self.W_rec, self.b_rec = W, b

        # Static readout sensitivity: terminal readout head C_2bit @ W_read (blind to ker(W_read)!)
        self.W_y = (model.C_2bit @ model.W_read).T.copy()  # [24, 2]

        X_clf_tr, y_clf_tr = [], []
        for root in train_roots:
            h3 = root.H[-1].astype(np.float32).astype(np.float64)
            for r in range(NUM_TRANSITIONS):
                X_clf_tr.append(self._static_features(model, h3, r))
                y_clf_tr.append(int(root.transitions[r]))
        X_clf_dev, y_clf_dev = [], []
        for root in dev_roots:
            h3 = root.H[-1].astype(np.float32).astype(np.float64)
            for r in range(NUM_TRANSITIONS):
                X_clf_dev.append(self._static_features(model, h3, r))
                y_clf_dev.append(int(root.transitions[r]))
        self.trans_clf = _select_best_logreg(
            np.array(X_clf_tr), np.array(y_clf_tr), np.array(X_clf_dev), np.array(y_clf_dev)
        )

    def predict_root(
        self, model: FrozenRecurrentModel, root: SyntheticRoot
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        h3 = root.H[-1].astype(np.float32).astype(np.float64)
        # True static baseline assumes trajectory stays stationary at terminal visit h_3
        H_hat = np.tile(h3[None, :], (NUM_VISITS, 1))
        assert self.trans_clf is not None
        X_t = np.array([self._static_features(model, h3, r) for r in range(NUM_TRANSITIONS)])
        tau_hat = self.trans_clf.predict(X_t)

        # Static terminal sensitivity applied directly to delta_h (misses delayed-visible transport!)
        Y_pred = np.empty((len(root.perturbations), SEMANTIC_OUT_DIM), dtype=np.float64)
        for k, pert in enumerate(root.perturbations):
            Y_pred[k] = pert.delta_h @ self.W_y
        return H_hat, tau_hat, Y_pred, False


# ---------------------------------------------------------------------------
# 5. CTRL_shuffled_visit (code_bytes = 96: POSITRON evaluated under permuted visits)
# ---------------------------------------------------------------------------

class ShuffledVisitControl:
    """Negative temporal-order control: exact trained POSITRON evaluated on permuted visits."""

    name = "CTRL_shuffled_visit"
    code_bytes = MATCHED_CODE_BYTES
    is_symbolic_upper_bound = False

    # Fixed set of non-identity derangements of [0, 1, 2, 3] (no visit stays in place!)
    DERANGEMENTS: tuple[tuple[int, int, int, int], ...] = (
        (1, 0, 3, 2),
        (1, 2, 3, 0),
        (1, 3, 0, 2),
        (2, 0, 3, 1),
        (2, 3, 0, 1),
        (2, 3, 1, 0),
        (3, 0, 1, 2),
        (3, 2, 0, 1),
        (3, 2, 1, 0),
    )

    def __init__(self, positron_obs: POSITRONBidirectionalObserver) -> None:
        self.positron = positron_obs

    def predict_root(
        self, model: FrozenRecurrentModel, root: SyntheticRoot
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        perm = list(self.DERANGEMENTS[root.root_id % len(self.DERANGEMENTS)])
        inv_perm = [0] * NUM_VISITS
        for slot, orig_visit in enumerate(perm):
            inv_perm[orig_visit] = slot
        H_shuf = root.H[perm]
        code = self.positron._encode_to_code(H_shuf)
        H_hat, Lambda_hat = self.positron._decode_from_code(code)
        e_obs = self.positron._delayed_observability_energy(model, Lambda_hat)
        abstained = bool(e_obs < self.positron.tau_obs)
        if abstained:
            tau_hat = np.full(NUM_TRANSITIONS, -1, dtype=np.int64)
            Y_pred = np.zeros((len(root.perturbations), SEMANTIC_OUT_DIM), dtype=np.float64)
            return H_hat, tau_hat, Y_pred, True

        assert self.positron.trans_clf is not None
        X_t = np.array(
            [_bidirectional_dual_features(model, H_hat, Lambda_hat, r) for r in range(NUM_TRANSITIONS)],
            dtype=np.float64,
        )
        tau_hat = self.positron.trans_clf.predict(X_t)
        C_read = model.C_2bit @ model.W_read
        Y_pred = np.empty((len(root.perturbations), SEMANTIC_OUT_DIM), dtype=np.float64)
        for k, pert in enumerate(root.perturbations):
            # Look up the scrambled visit slot where h_{pert.visit_idx} was placed in H_shuf
            slot = inv_perm[pert.visit_idx]
            if slot < NUM_TRANSITIONS:
                Y_pred[k] = Lambda_hat[slot] @ pert.delta_h
            else:
                # Placed at terminal slot 3 -> observer thinks it's terminal readout directly
                Y_pred[k] = C_read @ pert.delta_h
        return H_hat, tau_hat, Y_pred, False


# ---------------------------------------------------------------------------
# 6. CTRL_output_confidence (code_bytes = 16: calibrated terminal logits/confidence only)
# ---------------------------------------------------------------------------

class OutputConfidenceControl:
    """Calibrated terminal output confidence baseline (from frozen model logits only)."""

    name = "CTRL_output_confidence"
    code_bytes = 16  # 4 terminal logits float32 = 16 bytes
    is_symbolic_upper_bound = False

    def __init__(self) -> None:
        self.temperature: float = 1.0
        self.W_rec: np.ndarray = np.zeros((4, NUM_VISITS * STATE_DIM), dtype=np.float64)
        self.b_rec: np.ndarray = np.zeros(NUM_VISITS * STATE_DIM, dtype=np.float64)
        self.conf_scale: float = 0.5
        self.trans_clf: StandardizedMultinomialLogReg | None = None

    def _conf_features(self, logits_f32: np.ndarray, step_r: int) -> np.ndarray:
        lg = logits_f32.astype(np.float64)
        probs = _softmax(lg / self.temperature)
        p_max = float(np.max(probs))
        ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
        ls = np.sort(lg)
        margin = float(ls[-1] - ls[-2])
        step_oh = np.zeros(NUM_TRANSITIONS, dtype=np.float64)
        step_oh[step_r] = 1.0
        return np.concatenate(
            [
                np.array([p_max, ent, margin, float(np.linalg.norm(lg))], dtype=np.float64),
                step_oh,
            ]
        )

    def fit(
        self,
        model: FrozenRecurrentModel,
        train_roots: list[SyntheticRoot],
        dev_roots: list[SyntheticRoot],
    ) -> None:
        # 1. Calibrate temperature T strictly on N_dev terminal validity
        dev_logits = np.array([r.logits_terminal for r in dev_roots], dtype=np.float64)
        dev_valid = np.array([float(int(r.s_states[-1]) == int(r.s_target)) for r in dev_roots])
        best_brier = float("inf")
        best_T = 1.0
        for T in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
            p_max = np.max(_softmax(dev_logits / T), axis=1)
            brier = float(np.mean((p_max - dev_valid) ** 2))
            if brier < best_brier:
                best_brier = brier
                best_T = T
        self.temperature = best_T

        # 2. Linear reconstruction baseline from 4 terminal logits only
        X_tr = np.array([r.logits_terminal.astype(np.float32).astype(np.float64) for r in train_roots])
        Y_tr_rec = np.array([r.H.ravel() for r in train_roots], dtype=np.float64)
        self.W_rec, self.b_rec = _fit_ridge(X_tr, Y_tr_rec, lam=1.0)

        # 3. Calibrate scalar readout gain on N_dev perturbations
        C_read = model.C_2bit @ model.W_read
        best_err = float("inf")
        for sc in (0.1, 0.25, 0.4, 0.6, 0.8, 1.0):
            errs = []
            for r in dev_roots:
                p_max = float(np.max(_softmax(r.logits_terminal / self.temperature)))
                for p in r.perturbations:
                    pred = (sc * p_max) * (C_read @ p.delta_h)
                    errs.append(float(np.sum((pred - p.true_delta_y) ** 2)))
            mean_err = float(np.mean(errs))
            if mean_err < best_err:
                best_err = mean_err
                self.conf_scale = sc

        # 4. Fit semantic transition classifier from calibrated confidence features only
        X_clf_tr, y_clf_tr = [], []
        for root in train_roots:
            lg = root.logits_terminal.astype(np.float32)
            for r in range(NUM_TRANSITIONS):
                X_clf_tr.append(self._conf_features(lg, r))
                y_clf_tr.append(int(root.transitions[r]))
        X_clf_dev, y_clf_dev = [], []
        for root in dev_roots:
            lg = root.logits_terminal.astype(np.float32)
            for r in range(NUM_TRANSITIONS):
                X_clf_dev.append(self._conf_features(lg, r))
                y_clf_dev.append(int(root.transitions[r]))
        self.trans_clf = _select_best_logreg(
            np.array(X_clf_tr), np.array(y_clf_tr), np.array(X_clf_dev), np.array(y_clf_dev)
        )

    def predict_root(
        self, model: FrozenRecurrentModel, root: SyntheticRoot
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        lg = root.logits_terminal.astype(np.float32)
        lg64 = lg.astype(np.float64)
        H_hat = (lg64 @ self.W_rec + self.b_rec).reshape(NUM_VISITS, STATE_DIM)
        assert self.trans_clf is not None
        X_t = np.array([self._conf_features(lg, r) for r in range(NUM_TRANSITIONS)])
        tau_hat = self.trans_clf.predict(X_t)

        # Confidence-scaled terminal readout sensitivity (blind to ker(W_read) & fooled by wrong attractors)
        p_max = float(np.max(_softmax(lg64 / self.temperature)))
        C_read = model.C_2bit @ model.W_read
        gain = self.conf_scale * p_max
        Y_pred = np.empty((len(root.perturbations), SEMANTIC_OUT_DIM), dtype=np.float64)
        for k, pert in enumerate(root.perturbations):
            Y_pred[k] = gain * (C_read @ pert.delta_h)
        return H_hat, tau_hat, Y_pred, False


# ---------------------------------------------------------------------------
# 7. CTRL_exact_adjoint_symbolic (code_bytes = 960, is_symbolic_upper_bound = True)
# ---------------------------------------------------------------------------

class ExactAdjointSymbolicControl:
    """Exact white-box backpropagated adjoint symbolic reference upper bound."""

    name = "CTRL_exact_adjoint_symbolic"
    code_bytes = (NUM_VISITS * STATE_DIM + NUM_TRANSITIONS * SEMANTIC_OUT_DIM * STATE_DIM) * 4  # 960 bytes
    is_symbolic_upper_bound = True

    def __init__(self) -> None:
        self.trans_clf: StandardizedMultinomialLogReg | None = None

    def fit(
        self,
        model: FrozenRecurrentModel,
        train_roots: list[SyntheticRoot],
        dev_roots: list[SyntheticRoot],
    ) -> None:
        obs_train = [r for r in train_roots if r.delayed_gramian_norm > 1e-3]
        obs_dev = [r for r in dev_roots if r.delayed_gramian_norm > 1e-3]
        X_clf_tr, y_clf_tr = [], []
        for root in obs_train:
            for r in range(NUM_TRANSITIONS):
                X_clf_tr.append(_bidirectional_dual_features(model, root.H, root.exact_lambdas, r))
                y_clf_tr.append(int(root.transitions[r]))
        X_clf_dev, y_clf_dev = [], []
        for root in obs_dev:
            for r in range(NUM_TRANSITIONS):
                X_clf_dev.append(_bidirectional_dual_features(model, root.H, root.exact_lambdas, r))
                y_clf_dev.append(int(root.transitions[r]))
        self.trans_clf = _select_best_logreg(
            np.array(X_clf_tr), np.array(y_clf_tr), np.array(X_clf_dev), np.array(y_clf_dev)
        )

    def predict_root(
        self, model: FrozenRecurrentModel, root: SyntheticRoot
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        # Recompute exact Jacobians & backward adjoints at test time (reflects true symbolic cost!)
        lambdas = model.exact_adjoints(root.H, root.x)
        H_hat = root.H.copy()
        assert self.trans_clf is not None
        X_t = np.array(
            [_bidirectional_dual_features(model, H_hat, lambdas, r) for r in range(NUM_TRANSITIONS)],
            dtype=np.float64,
        )
        tau_hat = self.trans_clf.predict(X_t)

        Y_pred = np.empty((len(root.perturbations), SEMANTIC_OUT_DIM), dtype=np.float64)
        for k, pert in enumerate(root.perturbations):
            Y_pred[k] = lambdas[pert.visit_idx] @ pert.delta_h
        return H_hat, tau_hat, Y_pred, False


# ---------------------------------------------------------------------------
# Evaluation harness & receipt builder
# ---------------------------------------------------------------------------

def evaluate_observer_on_roots(
    model: FrozenRecurrentModel,
    observer: Any,
    roots: list[SyntheticRoot],
    timing_repeats: int = 5,
) -> dict[str, Any]:
    """Evaluate a strictly frozen observer across all independent held-out roots."""
    recon_list: list[float] = []
    sem_list: list[float] = []
    causal_list: list[float] = []
    cost_ms_list: list[float] = []
    abstain_list: list[float] = []
    regime_idx_list: list[int] = []

    for root in roots:
        # Warm single call to collect outputs
        H_hat, tau_hat, Y_pred, abstained = observer.predict_root(model, root)

        # Clean microsecond wall-clock timing averaged over timing_repeats calls
        t0 = time.perf_counter()
        for _ in range(timing_repeats):
            observer.predict_root(model, root)
        dt_ms = ((time.perf_counter() - t0) * 1000.0) / float(timing_repeats)

        recon_fid = reconstruction_fidelity_score(root.H, H_hat)
        if abstained:
            # Honest UNKNOWN abstention never claims hallucinated credit
            sem_val = 0.0
            causal_fid = 0.0
        else:
            sem_val = float(np.mean(tau_hat == root.transitions))
            Y_true = np.array([p.true_delta_y for p in root.perturbations], dtype=np.float64)
            causal_fid = causal_perturbation_fidelity_score(Y_true, Y_pred)

        recon_list.append(recon_fid)
        sem_list.append(sem_val)
        causal_list.append(causal_fid)
        cost_ms_list.append(float(dt_ms))
        abstain_list.append(1.0 if abstained else 0.0)
        regime_idx_list.append(int(root.regime_idx))

    return {
        "reconstruction_fidelity": float(np.mean(recon_list)),
        "semantic_transition_validity": float(np.mean(sem_list)),
        "causal_perturbation_fidelity": float(np.mean(causal_list)),
        "cost_ms": float(np.mean(cost_ms_list)),
        "code_bytes": int(observer.code_bytes),
        "is_symbolic_upper_bound": bool(observer.is_symbolic_upper_bound),
        "abstention_rate": float(np.mean(abstain_list)),
        "per_root": {
            "reconstruction_fidelity": recon_list,
            "semantic_transition_validity": sem_list,
            "causal_perturbation_fidelity": causal_list,
            "cost_ms": cost_ms_list,
            "regime_index": regime_idx_list,
        },
        "_per_root_abstain": abstain_list,
    }


def _summarize_regime_slice(method_res: dict[str, Any], target_regime_idx: int) -> dict[str, Any]:
    pr = method_res["per_root"]
    idxs = [i for i, r_i in enumerate(pr["regime_index"]) if r_i == target_regime_idx]
    abstain_all = method_res["_per_root_abstain"]
    return {
        "n_roots": len(idxs),
        "reconstruction_fidelity": float(np.mean([pr["reconstruction_fidelity"][i] for i in idxs])),
        "semantic_transition_validity": float(np.mean([pr["semantic_transition_validity"][i] for i in idxs])),
        "causal_perturbation_fidelity": float(np.mean([pr["causal_perturbation_fidelity"][i] for i in idxs])),
        "cost_ms": float(np.mean([pr["cost_ms"][i] for i in idxs])),
        "code_bytes": int(method_res["code_bytes"]),
        "is_symbolic_upper_bound": bool(method_res["is_symbolic_upper_bound"]),
        "abstention_rate": float(np.mean([abstain_all[i] for i in idxs])),
    }


def main() -> dict[str, Any]:
    t_start = time.perf_counter()

    # 1. Instantiate strictly frozen recurrent system and record pre-training SHA-256
    model = FrozenRecurrentModel(seed=20260101)
    sha_before = model.params_sha256()

    # 2. Generate strictly independent train / dev / heldout world roots
    train_roots = generate_dataset_split(
        model, split="train", n_roots=128, base_seed=100000, include_perturbations=False
    )
    dev_roots = generate_dataset_split(model, split="dev", n_roots=32, base_seed=200000)
    heldout_roots = generate_dataset_split(model, split="heldout", n_roots=64, base_seed=300000)

    # Verify exact analytical derivatives against central finite differences
    deriv_check = verify_analytic_derivatives(model, heldout_roots)
    env_diag = summarize_environment_diagnostics(model, heldout_roots)

    # 3. Train & dev-calibrate all read-only observers (never touching heldout_roots!)
    sae = SAEStaticReconObserver(n_atoms=48, top_k=6, seed=1101)
    sae.fit(model, train_roots, dev_roots)

    bae = BAETransitionObserver(code_dim=24)
    bae.fit(model, train_roots, dev_roots)

    positron = POSITRONBidirectionalObserver(d_obs=12, k_fwd=10, k_adj=10, k_amb=4)
    positron.fit(model, train_roots, dev_roots)

    ctrl_static = StaticOnlyControl()
    ctrl_static.fit(model, train_roots, dev_roots)

    ctrl_shuffled = ShuffledVisitControl(positron)

    ctrl_conf = OutputConfidenceControl()
    ctrl_conf.fit(model, train_roots, dev_roots)

    ctrl_exact = ExactAdjointSymbolicControl()
    ctrl_exact.fit(model, train_roots, dev_roots)

    # 4. Verify frozen underlying model parameters are bit-identical after all observer training
    sha_after = model.params_sha256()
    weights_bit_identical = bool(sha_before == sha_after)
    assert weights_bit_identical, f"Frozen model weights mutated! {sha_before} != {sha_after}"

    observers = [
        sae,
        bae,
        positron,
        ctrl_static,
        ctrl_shuffled,
        ctrl_conf,
        ctrl_exact,
    ]
    assert [o.name for o in observers] == METHODS

    # 5. Evaluate all 7 strictly frozen observers on N_heldout = 64 independent roots
    raw_results: dict[str, dict[str, Any]] = {}
    for obs in observers:
        raw_results[obs.name] = evaluate_observer_on_roots(model, obs, heldout_roots)

    # Build by_regime summary
    by_regime: dict[str, dict[str, Any]] = {}
    for r_idx, reg_name in enumerate(REGIMES):
        by_regime[reg_name] = {
            m: _summarize_regime_slice(raw_results[m], r_idx) for m in METHODS
        }

    # Strip internal scratch field before serializing by_method_overall
    by_method_overall: dict[str, Any] = {}
    for m in METHODS:
        d = {k: v for k, v in raw_results[m].items() if not k.startswith("_")}
        by_method_overall[m] = d

    # 6. Verify all 4 explicit negative results & controls
    sae_r2 = by_regime["R2_dark_fiber_dissociation"]["SAE_static_recon"]
    pos_r2 = by_regime["R2_dark_fiber_dissociation"]["POSITRON_bidir_obs"]
    r2_dissoc_pass = bool(
        sae_r2["reconstruction_fidelity"] > 0.80
        and sae_r2["causal_perturbation_fidelity"] < 0.55
        and pos_r2["causal_perturbation_fidelity"] > sae_r2["causal_perturbation_fidelity"] + 0.30
    )

    r4_reg = by_regime["R4_unobservable_negative"]
    max_sem_r4 = max(r4_reg[m]["semantic_transition_validity"] for m in METHODS)
    max_causal_r4 = max(r4_reg[m]["causal_perturbation_fidelity"] for m in METHODS)
    pos_r4_abstain = float(r4_reg["POSITRON_bidir_obs"]["abstention_rate"])
    pos_r123_abstain = float(
        np.mean(
            [
                by_regime[reg]["POSITRON_bidir_obs"]["abstention_rate"]
                for reg in REGIMES[:3]
            ]
        )
    )
    r4_gram_max = float(env_diag["R4_unobservable_negative"]["max_delayed_visible_gramian_norm"])
    # On 16 held-out roots (48 transitions), 4-class chance is 0.25 (95% upper binom bound ~0.38)
    r4_neg_pass = bool(
        r4_gram_max < 1e-10
        and max_sem_r4 <= 0.40
        and max_causal_r4 <= 0.15
        and pos_r4_abstain >= 0.85
        and pos_r123_abstain <= 0.05
        and r4_reg["POSITRON_bidir_obs"]["semantic_transition_validity"] <= 0.25
        and r4_reg["POSITRON_bidir_obs"]["causal_perturbation_fidelity"] <= 0.10
    )

    pos_ov = by_method_overall["POSITRON_bidir_obs"]
    shuf_ov = by_method_overall["CTRL_shuffled_visit"]
    pos_r123_sem = float(np.mean([by_regime[reg]["POSITRON_bidir_obs"]["semantic_transition_validity"] for reg in REGIMES[:3]]))
    shuf_r123_sem = float(np.mean([by_regime[reg]["CTRL_shuffled_visit"]["semantic_transition_validity"] for reg in REGIMES[:3]]))
    pos_r123_causal = float(np.mean([by_regime[reg]["POSITRON_bidir_obs"]["causal_perturbation_fidelity"] for reg in REGIMES[:3]]))
    shuf_r123_causal = float(np.mean([by_regime[reg]["CTRL_shuffled_visit"]["causal_perturbation_fidelity"] for reg in REGIMES[:3]]))
    shuffled_destroys_pass = bool(
        (pos_ov["semantic_transition_validity"] - shuf_ov["semantic_transition_validity"]) > 0.20
        and (pos_ov["causal_perturbation_fidelity"] - shuf_ov["causal_perturbation_fidelity"]) > 0.25
    )

    negative_results_verified = {
        "R2_sae_high_recon_low_causal_dissociation": r2_dissoc_pass,
        "R2_dissociation_metrics": {
            "sae_r2_reconstruction_fidelity": float(sae_r2["reconstruction_fidelity"]),
            "sae_r2_causal_perturbation_fidelity": float(sae_r2["causal_perturbation_fidelity"]),
            "positron_r2_reconstruction_fidelity": float(pos_r2["reconstruction_fidelity"]),
            "positron_r2_causal_perturbation_fidelity": float(pos_r2["causal_perturbation_fidelity"]),
            "sae_recon_minus_causal_gap": float(
                sae_r2["reconstruction_fidelity"] - sae_r2["causal_perturbation_fidelity"]
            ),
            "threshold_sae_recon_gt": 0.80,
            "threshold_sae_causal_lt": 0.55,
        },
        "R4_unobservable_negative_all_observers_bounded": r4_neg_pass,
        "R4_negative_metrics": {
            "max_semantic_validity_across_all_methods_r4": float(max_sem_r4),
            "max_causal_fidelity_across_all_methods_r4": float(max_causal_r4),
            "positron_r4_abstention_rate": pos_r4_abstain,
            "positron_r123_mean_abstention_rate": pos_r123_abstain,
            "positron_r4_semantic_validity": float(r4_reg["POSITRON_bidir_obs"]["semantic_transition_validity"]),
            "positron_r4_causal_fidelity": float(r4_reg["POSITRON_bidir_obs"]["causal_perturbation_fidelity"]),
            "exact_adjoint_r4_causal_fidelity": float(r4_reg["CTRL_exact_adjoint_symbolic"]["causal_perturbation_fidelity"]),
            "r4_max_delayed_visible_gramian_norm": r4_gram_max,
            "positron_dev_calibrated_tau_obs": float(positron.tau_obs),
        },
        "shuffled_visit_destroys_positron_validity": shuffled_destroys_pass,
        "shuffled_visit_metrics": {
            "positron_overall_semantic_validity": float(pos_ov["semantic_transition_validity"]),
            "shuffled_overall_semantic_validity": float(shuf_ov["semantic_transition_validity"]),
            "positron_overall_causal_fidelity": float(pos_ov["causal_perturbation_fidelity"]),
            "shuffled_overall_causal_fidelity": float(shuf_ov["causal_perturbation_fidelity"]),
            "positron_r123_semantic_validity": pos_r123_sem,
            "shuffled_r123_semantic_validity": shuf_r123_sem,
            "positron_r123_causal_fidelity": pos_r123_causal,
            "shuffled_r123_causal_fidelity": shuf_r123_causal,
        },
        "underlying_model_weights_bit_identical_after_training": weights_bit_identical,
        "frozen_model_sha256_before": sha_before,
        "frozen_model_sha256_after": sha_after,
    }

    # 7. Paired independent-root statistical contrasts (N = 64 overall, N = 48 observable R1-R3)
    baselines = [
        "SAE_static_recon",
        "BAE_transition_obs",
        "CTRL_static_only",
        "CTRL_shuffled_visit",
        "CTRL_output_confidence",
    ]
    contrasts_overall: list[dict[str, Any]] = []
    for metric_key in ("causal_perturbation_fidelity", "semantic_transition_validity"):
        sub_list = []
        for idx, base_m in enumerate(baselines):
            c = summarize_paired_contrast(
                f"POSITRON_vs_{base_m}__{metric_key}",
                by_method_overall["POSITRON_bidir_obs"]["per_root"][metric_key],
                by_method_overall[base_m]["per_root"][metric_key],
                seed=20261225 + idx * 31,
            )
            sub_list.append(c)
        adj_ps = holm_bonferroni([c["two_sided_sign_p"] for c in sub_list])
        for c, ap in zip(sub_list, adj_ps):
            c["holm_bonferroni_p"] = float(ap)
            contrasts_overall.append(c)

    r123_idxs = [
        i
        for i, r_i in enumerate(by_method_overall["POSITRON_bidir_obs"]["per_root"]["regime_index"])
        if r_i < 3
    ]
    contrasts_observable_r123: list[dict[str, Any]] = []
    for metric_key in ("causal_perturbation_fidelity", "semantic_transition_validity"):
        sub_list = []
        pos_vals = [by_method_overall["POSITRON_bidir_obs"]["per_root"][metric_key][i] for i in r123_idxs]
        for idx, base_m in enumerate(baselines):
            base_vals = [by_method_overall[base_m]["per_root"][metric_key][i] for i in r123_idxs]
            c = summarize_paired_contrast(
                f"POSITRON_vs_{base_m}__{metric_key}__R1_R3",
                pos_vals,
                base_vals,
                seed=20261299 + idx * 37,
            )
            sub_list.append(c)
        adj_ps = holm_bonferroni([c["two_sided_sign_p"] for c in sub_list])
        for c, ap in zip(sub_list, adj_ps):
            c["holm_bonferroni_p"] = float(ap)
            contrasts_observable_r123.append(c)

    total_wall_sec = float(time.perf_counter() - t_start)

    receipt: dict[str, Any] = {
        "schema_version": "positron01.observer_qualification.v1",
        "n_heldout_roots": len(heldout_roots),
        "regimes": list(REGIMES),
        "methods": list(METHODS),
        "protocol": {
            "n_train_roots": len(train_roots),
            "n_dev_roots": len(dev_roots),
            "n_heldout_roots": len(heldout_roots),
            "n_visits": NUM_VISITS,
            "state_dim": STATE_DIM,
            "n_perturbations_per_root": len(heldout_roots[0].perturbations),
            "matched_learned_code_bytes": MATCHED_CODE_BYTES,
            "device": "cpu",
            "gpu_vram_mib": 0,
            "total_wall_seconds": total_wall_sec,
            "transition_labels": list(TRANSITION_LABELS),
        },
        "by_method_overall": by_method_overall,
        "by_regime": by_regime,
        "negative_results_verified": negative_results_verified,
        "paired_contrasts_overall_n64": contrasts_overall,
        "paired_contrasts_observable_r123_n48": contrasts_observable_r123,
        "environment_diagnostics": {
            "derivative_verification": deriv_check,
            "by_regime": env_diag,
        },
    }

    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(
        json.dumps(receipt, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Concise console summary
    print(f"Completed in {total_wall_sec:.2f}s (CPU-only, 0 MiB VRAM)")
    print(f"Frozen model SHA-256 bit-identical: {weights_bit_identical} ({sha_before[:16]}...)")
    print("\nOverall (N=64 held-out roots):")
    print(f"{'Method':<30} {'Bytes':>5} {'Recon':>7} {'SemVal':>7} {'Causal':>7} {'Abst':>6} {'ms':>7}")
    for m in METHODS:
        d = by_method_overall[m]
        print(
            f"{m:<30} {d['code_bytes']:>5d} {d['reconstruction_fidelity']:>7.4f} "
            f"{d['semantic_transition_validity']:>7.4f} {d['causal_perturbation_fidelity']:>7.4f} "
            f"{d['abstention_rate']:>6.3f} {d['cost_ms']:>7.4f}"
        )

    for reg in REGIMES:
        print(f"\nRegime [{reg}] (N=16 held-out roots):")
        print(f"{'Method':<30} {'Recon':>7} {'SemVal':>7} {'Causal':>7} {'Abst':>6}")
        for m in METHODS:
            d = by_regime[reg][m]
            print(
                f"{m:<30} {d['reconstruction_fidelity']:>7.4f} "
                f"{d['semantic_transition_validity']:>7.4f} {d['causal_perturbation_fidelity']:>7.4f} "
                f"{d['abstention_rate']:>6.3f}"
            )

    print("\nNegative results verified:")
    for k in (
        "R2_sae_high_recon_low_causal_dissociation",
        "R4_unobservable_negative_all_observers_bounded",
        "shuffled_visit_destroys_positron_validity",
        "underlying_model_weights_bit_identical_after_training",
    ):
        print(f"  {k}: {negative_results_verified[k]}")

    return receipt


if __name__ == "__main__":
    main()
