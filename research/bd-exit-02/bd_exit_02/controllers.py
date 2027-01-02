#!/usr/bin/env python3
"""BD-EXIT-02 Frozen Controllers: tuned-margin, 6-feature JVP-flux, and selective-JVP uncertain-band gate.

Strictly train-only model weights & cal-only thresholds (zero test access!).
Supports heterogeneous output schemas cleanly (`sc_binary` 2-class vs `gimme_json` 5/9-class)
without ever using family IDs or ground-truth labels at inference time.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest

MARGIN_FEAT_NAMES: tuple[str, ...] = (
    "abs_margin_probe",
    "entropy_probe",
    "margin_delta_probe",
    "margin_sign_flip_probe",
    "margin_sign_streak_probe",
)

JVP6_FEAT_NAMES: tuple[str, ...] = (
    "jvp_transport_resid",
    "jvp_tangent_gain",
    "jvp_tangent_cos",
    "jvp_ortho_flux",
    "jvp_ortho_gain",
    "jvp_readout_flux",
)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=-1, keepdims=True)
    e = np.exp(np.clip(logits - m, -40.0, 40.0))
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)


def fit_binary_l2_logistic(X: np.ndarray, y: np.ndarray, reg: float = 1.0) -> tuple[np.ndarray, float]:
    n, d = X.shape
    yf = y.astype(np.float64)
    if n == 0 or np.all(yf == yf[0]):
        b0 = 6.0 if (n > 0 and yf[0] > 0.5) else -6.0
        return np.zeros(d, dtype=np.float64), float(b0)

    def obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:d], theta[d]
        z = X @ w + b
        loss = float(np.mean(np.logaddexp(0.0, z) - yf * z) + 0.5 * (reg / n) * np.dot(w, w))
        diff = (_sigmoid(z) - yf) / n
        return loss, np.concatenate([X.T @ diff + (reg / n) * w, [float(diff.sum())]])

    res = minimize(obj_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 400})
    return res.x[:d].astype(np.float64), float(res.x[d])


def fit_multiclass_l2_logistic(X: np.ndarray, y: np.ndarray, n_classes: int, reg: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic multiclass L2 softmax regression for tuned-lens digit readout probes."""
    n, d = X.shape
    Y = np.eye(n_classes, dtype=np.float64)[y.astype(np.int64)]

    def obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        W = theta[: d * n_classes].reshape(d, n_classes)
        b = theta[d * n_classes :]
        logits = X @ W + b
        P = _softmax(logits)
        logp = np.log(np.clip(P, 1e-12, 1.0))
        loss = float(-np.sum(Y * logp) / n + 0.5 * (reg / n) * np.sum(W * W))
        diff = (P - Y) / n
        gW = X.T @ diff + (reg / n) * W
        gb = diff.sum(axis=0)
        return loss, np.concatenate([gW.ravel(), gb])

    res = minimize(obj_grad, np.zeros((d + 1) * n_classes), jac=True, method="L-BFGS-B", options={"maxiter": 250})
    return res.x[: d * n_classes].reshape(d, n_classes).astype(np.float64), res.x[d * n_classes :].astype(np.float64)


def fit_standardized_logistic_cv(
    X: np.ndarray,
    y: np.ndarray,
    root_ids: Sequence[str],
    feature_names: Sequence[str],
    reg_grid: tuple[float, ...] = (0.5, 2.0, 8.0, 32.0),
    n_folds: int = 4,
) -> dict[str, Any]:
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y, dtype=np.int64)
    uniq_r = sorted(set(root_ids))
    r2f = {r: i % n_folds for i, r in enumerate(uniq_r)}
    folds = np.array([r2f[r] for r in root_ids], dtype=np.int32)

    best_reg = reg_grid[0]
    best_nll = float("inf")
    for reg in reg_grid:
        nlls = []
        for f in range(n_folds):
            tr, va = folds != f, folds == f
            if not np.any(va) or np.all(y[tr] == y[tr][0]):
                continue
            mu_f = X[tr].mean(axis=0)
            sd_f = np.where(X[tr].std(axis=0) < 1e-6, 1.0, X[tr].std(axis=0))
            w_f, b_f = fit_binary_l2_logistic((X[tr] - mu_f) / sd_f, y[tr], reg)
            z_va = ((X[va] - mu_f) / sd_f) @ w_f + b_f
            nlls.append(float(np.mean(np.logaddexp(0.0, z_va) - y[va] * z_va)))
        mn = float(np.mean(nlls)) if nlls else float("inf")
        if mn < best_nll:
            best_nll = mn
            best_reg = reg

    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) < 1e-6, 1.0, X.std(axis=0))
    w, b = fit_binary_l2_logistic((X - mu) / sd, y, best_reg)
    return {
        "feature_names": list(feature_names),
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "weights": w.tolist(),
        "bias": float(b),
        "reg": float(best_reg),
        "n_rows": int(len(y)),
        "pos_rate": float(y.mean()),
    }


def eval_logistic_score(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.asarray(model["mean"], dtype=np.float64)
    sd = np.asarray(model["std"], dtype=np.float64)
    w = np.asarray(model["weights"], dtype=np.float64)
    b = float(model["bias"])
    return _sigmoid(np.clip((arr - mu) / sd, -8.0, 8.0) @ w + b)


def fit_tuned_lens_heads_per_step(
    h_train: np.ndarray,
    y_train: np.ndarray,
    n_cands_arr: np.ndarray,
    reg_multiclass: float = 100.0,
) -> list[dict[str, Any]]:
    """Fit train-only linear tuned-lens readout heads per step, grouped by schema arity (2 vs 5 vs 9)."""
    n_plays, n_steps, d = h_train.shape
    out: list[dict[str, Any]] = []
    arities = sorted({int(x) for x in n_cands_arr.tolist()})
    for s in range(n_steps):
        step_heads: dict[str, Any] = {}
        for nc in arities:
            mask = n_cands_arr == nc
            Hs = h_train[mask, s, :].astype(np.float64)
            ys = y_train[mask].astype(np.int64)
            mu = Hs.mean(axis=0)
            sd = np.where(Hs.std(axis=0) < 1e-6, 1.0, Hs.std(axis=0))
            Xs = np.clip((Hs - mu) / sd, -8.0, 8.0)
            if nc == 2:
                w, b = fit_binary_l2_logistic(Xs, ys, reg=reg_multiclass)
                w_raw = w / sd
                b_raw = float(b - np.dot(mu / sd, w))
                step_heads[str(nc)] = {"kind": "binary", "w": w_raw.tolist(), "b": b_raw}
            else:
                W, b = fit_multiclass_l2_logistic(Xs, ys, nc, reg=reg_multiclass)
                W_raw = W / sd[:, None]
                b_raw = b - (mu / sd) @ W
                step_heads[str(nc)] = {"kind": "multiclass", "n_classes": nc, "W": W_raw.tolist(), "b": b_raw.tolist()}
        out.append(step_heads)
    return out


def tuned_lens_step_summary(head: dict[str, Any], h_vec: np.ndarray) -> tuple[float, float, int]:
    """Return `(abs_margin, entropy_norm, pred_class)` for a single hidden vector."""
    hv = np.asarray(h_vec, dtype=np.float64)
    if head["kind"] == "binary":
        z = float(hv @ np.asarray(head["w"], dtype=np.float64) + float(head["b"]))
        p1 = float(_sigmoid(np.array([z]))[0])
        p1 = min(max(p1, 1e-12), 1.0 - 1e-12)
        ent = -(p1 * math.log(p1) + (1.0 - p1) * math.log(1.0 - p1)) / math.log(2.0)
        return abs(z), ent, (1 if z > 0.0 else 0)
    lg = hv @ np.asarray(head["W"], dtype=np.float64) + np.asarray(head["b"], dtype=np.float64)
    top2 = np.sort(lg)[-2:]
    margin = float(top2[1] - top2[0])
    P = np.clip(_softmax(lg[None, :])[0], 1e-12, 1.0)
    ent = float(-np.sum(P * np.log(P)) / math.log(float(head["n_classes"])))
    return margin, ent, int(np.argmax(lg))


def build_margin_features_sequence(heads: list[dict[str, Any]], h_seq: np.ndarray, n_cands: int) -> np.ndarray:
    """Return `[n_steps, 5]` causal tuned-lens margin features for 1 play."""
    n_steps = h_seq.shape[0]
    feats = np.zeros((n_steps, 5), dtype=np.float64)
    prev_m = 0.0
    prev_c = -1
    streak = 0
    for s in range(n_steps):
        m, ent, pred = tuned_lens_step_summary(heads[s][str(n_cands)], h_seq[s])
        if s == 0:
            dm = m
            flip = 0.0
            streak = 1
        else:
            dm = abs(m - prev_m)
            flip = 1.0 if pred != prev_c else 0.0
            streak = 1 if pred != prev_c else streak + 1
        feats[s] = [m, ent, dm, flip, float(streak)]
        prev_m = m
        prev_c = pred
    return feats


def paired_root_bootstrap_ni(
    acc_a: Sequence[int],
    acc_b: Sequence[int],
    root_ids: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 20270201,
) -> dict[str, Any]:
    """Paired delta (A - B) with 2,000-rep root-cluster bootstrap 95% CI and exact McNemar p."""
    da = np.asarray(acc_a, dtype=np.float64)
    db = np.asarray(acc_b, dtype=np.float64)
    diffs = da - db
    wins = int(np.sum(diffs > 0))
    losses = int(np.sum(diffs < 0))
    ties = int(np.sum(diffs == 0))
    p_mc = float(binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0

    by_r: dict[str, list[float]] = {}
    for r, d in zip(root_ids, diffs):
        by_r.setdefault(r, []).append(float(d))
    roots = sorted(by_r.keys())
    rmeans = np.array([np.mean(by_r[r]) for r in roots], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(roots), size=(n_boot, len(roots)))
    bmeans = rmeans[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(bmeans, 0.025)), float(np.quantile(bmeans, 0.975))
    return {
        "n_plays": len(diffs),
        "n_roots": len(roots),
        "delta": round(float(diffs.mean()), 5),
        "ci_95": [round(ci_lo, 5), round(ci_hi, 5)],
        "ni_pass_2pp": bool(ci_lo >= -0.02),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mcnemar_p": round(p_mc, 6),
    }


def json_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
