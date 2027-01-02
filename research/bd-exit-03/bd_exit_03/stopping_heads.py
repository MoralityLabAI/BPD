#!/usr/bin/env python3
"""BD-EXIT-03: Cheap Learned Stopping Heads Distilled from Offline JVP Teacher (ZERO online JVP).

All models fit strictly on `train` (96 roots, 192 plays) using 4-fold root-grouped CV;
all 1-parameter scalar thresholds (`tau`) calibrate strictly on `cal` (72 roots, 144 plays).

Controllers:
  1. `tuned_margin`      : exact #492 margin-only baseline (5 causal tuned-lens features, shared L2-logistic)
  2. `tuned_margin_ps`   : stronger per-step margin-only baseline (5 causal tuned-lens features, per-step CV L2-logistic)
  3. `h0_prompt_ctrl`    : static prompt/difficulty shortcut control (per-step linear head on step-0 `h_0` ONLY)
  4. `jvp_surr_only`     : pure offline JVP surrogate (`[h_s, dh_s, traj]` -> centered CV Ridge `jvp6_hat` -> frozen #492 `jvp6_model`; ZERO direct label training in student!)
  5. `lin_jvp_distill`   : cheap per-step linear stopping head (`[h_s, dh_s, traj]` -> `1` logit) trained on soft JVP distillation + self-consistency (`0.5*y_match + 0.5*p_jvp`)
  6. `lin_direct_match`  : matched linear NO-JVP ablation (`[h_s, dh_s, traj]` -> `1` logit, trained ONLY on `y_match`)
  7. `mlp_jvp_mt`        : cheap 32-hidden multi-task MLP (`[h_s, dh_s, traj] -> 32 -> (stop_logit, jvp6_hat)`) distilled from offline `jvp6` + `p_jvp` + `y_match`; aux head dropped at inference
  8. `mlp_direct_match`  : matched 32-hidden MLP NO-JVP ablation (trained ONLY on `y_match`, identical capacity & inference cost)
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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

TRAJ_FEAT_NAMES: tuple[str, ...] = (
    "log1p_norm_h",
    "log1p_disp_dh",
    "rel_disp_dh",
    "cos_h_prev",
)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=-1, keepdims=True)
    e = np.exp(np.clip(logits - m, -40.0, 40.0))
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)


def json_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_cheap_traj_features(H: np.ndarray) -> np.ndarray:
    """Compute causal 4-dim cheap trajectory summary from `H: [N, S, D]` (0 extra blocks)."""
    N, S, _ = H.shape
    out = np.zeros((N, S, 4), dtype=np.float64)
    norms = np.linalg.norm(H, axis=-1) + 1e-8
    for s in range(S):
        if s == 0:
            disp = norms[:, s]
            rel_disp = np.ones(N, dtype=np.float64)
            cos = np.zeros(N, dtype=np.float64)
        else:
            diff = H[:, s] - H[:, s - 1]
            disp = np.linalg.norm(diff, axis=-1)
            rel_disp = disp / norms[:, s - 1]
            cos = np.sum(H[:, s] * H[:, s - 1], axis=-1) / (norms[:, s] * norms[:, s - 1])
        out[:, s, 0] = np.log1p(norms[:, s])
        out[:, s, 1] = np.log1p(disp)
        out[:, s, 2] = rel_disp
        out[:, s, 3] = cos
    return out


def build_step_state_matrix(H: np.ndarray, traj: np.ndarray, s: int) -> np.ndarray:
    """Build `[N, 2*D + 4]` causal state feature matrix `[h_s, dh_s, traj_s]`."""
    h_s = H[:, s].astype(np.float64)
    dh_s = (H[:, s] - H[:, s - 1]).astype(np.float64) if s > 0 else np.zeros_like(h_s)
    return np.concatenate([h_s, dh_s, traj[:, s]], axis=1)


def fit_binary_l2_logistic(X: np.ndarray, y: np.ndarray, reg: float = 1.0) -> tuple[np.ndarray, float]:
    n, d = X.shape
    yf = np.asarray(y, dtype=np.float64)
    if n == 0 or np.allclose(yf, yf[0]):
        p0 = float(np.clip(yf[0] if n > 0 else 0.5, 1e-4, 1.0 - 1e-4))
        return np.zeros(d, dtype=np.float64), float(math.log(p0 / (1.0 - p0)))

    def obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:d], theta[d]
        z = X @ w + b
        loss = float(np.mean(np.logaddexp(0.0, z) - yf * z) + 0.5 * (reg / n) * np.dot(w, w))
        diff = (_sigmoid(z) - yf) / n
        return loss, np.concatenate([X.T @ diff + (reg / n) * w, [float(diff.sum())]])

    res = minimize(obj_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 400})
    return res.x[:d].astype(np.float64), float(res.x[d])


def fit_multiclass_l2_logistic(X: np.ndarray, y: np.ndarray, n_classes: int, reg: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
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


def make_root_folds(root_ids: Sequence[str], n_folds: int = 4) -> np.ndarray:
    uniq_r = sorted(set(root_ids))
    r2f = {r: i % n_folds for i, r in enumerate(uniq_r)}
    return np.array([r2f[r] for r in root_ids], dtype=np.int32)


def fit_standardized_logistic_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    feature_names: Sequence[str],
    reg_grid: tuple[float, ...] = (0.5, 2.0, 8.0, 32.0),
) -> dict[str, Any]:
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y, dtype=np.float64)
    n_folds = int(folds.max()) + 1

    best_reg, best_nll = reg_grid[0], float("inf")
    for reg in reg_grid:
        nlls = []
        for f in range(n_folds):
            tr, va = folds != f, folds == f
            if not np.any(va):
                continue
            mu_f = X[tr].mean(axis=0)
            sd_f = np.where(X[tr].std(axis=0) < 1e-6, 1.0, X[tr].std(axis=0))
            Xt = np.clip((X[tr] - mu_f) / sd_f, -8.0, 8.0)
            Xv = np.clip((X[va] - mu_f) / sd_f, -8.0, 8.0)
            w_f, b_f = fit_binary_l2_logistic(Xt, y[tr], reg)
            z_va = Xv @ w_f + b_f
            nlls.append(float(np.mean(np.logaddexp(0.0, z_va) - y[va] * z_va)))
        mn = float(np.mean(nlls)) if nlls else float("inf")
        if mn < best_nll:
            best_nll, best_reg = mn, reg

    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) < 1e-6, 1.0, X.std(axis=0))
    Xs = np.clip((X - mu) / sd, -8.0, 8.0)
    w, b = fit_binary_l2_logistic(Xs, y, best_reg)
    return {
        "kind": "linear_standardized",
        "feature_names": list(feature_names),
        "mean": mu.astype(np.float32).tolist(),
        "std": sd.astype(np.float32).tolist(),
        "weights": w.astype(np.float32).tolist(),
        "bias": float(b),
        "reg": float(best_reg),
        "cv_nll": round(float(best_nll), 6),
        "n_rows": int(len(y)),
    }


def eval_linear_standardized(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.asarray(model["mean"], dtype=np.float64)
    sd = np.asarray(model["std"], dtype=np.float64)
    w = np.asarray(model["weights"], dtype=np.float64)
    b = float(model["bias"])
    return _sigmoid(np.clip((arr - mu) / sd, -8.0, 8.0) @ w + b)


def fit_centered_ridge_cv(
    X: np.ndarray,
    Y: np.ndarray,
    folds: np.ndarray,
    lam_grid: tuple[float, ...] = (20.0, 100.0, 500.0, 2000.0, 8000.0),
) -> dict[str, Any]:
    """Fit dual L2-ridge with target centering (`Y_hat = clip((X-mu)/sd) @ W + b_y`) via root-grouped CV."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Y = np.asarray(Y, dtype=np.float64)
    n_folds = int(folds.max()) + 1

    best_lam, best_mse = lam_grid[0], float("inf")
    for lam in lam_grid:
        mses = []
        for f in range(n_folds):
            tr, va = folds != f, folds == f
            mu_f = X[tr].mean(0)
            sd_f = np.where(X[tr].std(0) < 1e-6, 1.0, X[tr].std(0))
            Xt = np.clip((X[tr] - mu_f) / sd_f, -8.0, 8.0)
            Xv = np.clip((X[va] - mu_f) / sd_f, -8.0, 8.0)
            ymu = Y[tr].mean(0, keepdims=True)
            K = Xt @ Xt.T + lam * np.eye(len(Xt))
            alpha = np.linalg.solve(K, Y[tr] - ymu)
            pred = (Xv @ Xt.T) @ alpha + ymu
            mses.append(float(np.mean((pred - Y[va]) ** 2)))
        mn = float(np.mean(mses))
        if mn < best_mse:
            best_mse, best_lam = mn, lam

    mu = X.mean(0)
    sd = np.where(X.std(0) < 1e-6, 1.0, X.std(0))
    Xt = np.clip((X - mu) / sd, -8.0, 8.0)
    ymu = Y.mean(0, keepdims=True)
    K = Xt @ Xt.T + best_lam * np.eye(len(Xt))
    alpha = np.linalg.solve(K, Y - ymu)
    W = Xt.T @ alpha  # [D, out_dim]
    return {
        "kind": "centered_ridge",
        "mean": mu.astype(np.float32).tolist(),
        "std": sd.astype(np.float32).tolist(),
        "W": W.astype(np.float32).tolist(),
        "b": ymu[0].astype(np.float32).tolist(),
        "lam": float(best_lam),
        "cv_mse": round(float(best_mse), 6),
    }


def compose_jvp_surrogate_to_linear_head(ridge: dict[str, Any], jvp6_model: dict[str, Any]) -> dict[str, Any]:
    """Fold pure offline-JVP ridge surrogate (`x -> jvp6_hat_std`) + frozen teacher `jvp6_model` into ONE linear stop head!

    Because `jvp6_hat_std` is already standardized by `jvp6_model`'s `(mean, std)` and `jvp6_model`
    applies `sigmoid(jvp6_hat_std @ w_j + b_j)`, composing `W_ridge @ w_j` produces an exact
    single-vector linear stopping head (`2052 -> 1`, 8 KB, <0.03 ms on GPU, ZERO online JVP).
    Note: exact equivalence holds when `jvp6_hat_std` stays within `[-8, 8]`; we also keep explicit
    `W` + `b` in the bundle for exact clipped evaluation parity.
    """
    W_r = np.asarray(ridge["W"], dtype=np.float64)
    b_r = np.asarray(ridge["b"], dtype=np.float64)
    w_j = np.asarray(jvp6_model["weights"], dtype=np.float64)
    b_j = float(jvp6_model["bias"])
    return {
        "kind": "jvp_surrogate_composed",
        "mean": ridge["mean"],
        "std": ridge["std"],
        "W_jvp": ridge["W"],
        "b_jvp": ridge["b"],
        "teacher_w": w_j.astype(np.float32).tolist(),
        "teacher_b": float(b_j),
        "folded_weights": (W_r @ w_j).astype(np.float32).tolist(),
        "folded_bias": float(b_r @ w_j + b_j),
        "lam": float(ridge["lam"]),
        "cv_mse": float(ridge["cv_mse"]),
    }


def eval_jvp_surrogate(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.asarray(model["mean"], dtype=np.float64)
    sd = np.asarray(model["std"], dtype=np.float64)
    W_jvp = np.asarray(model["W_jvp"], dtype=np.float64)
    b_jvp = np.asarray(model["b_jvp"], dtype=np.float64)
    w_t = np.asarray(model["teacher_w"], dtype=np.float64)
    b_t = float(model["teacher_b"])
    xs = np.clip((arr - mu) / sd, -8.0, 8.0)
    jhat_s = np.clip(xs @ W_jvp + b_jvp, -8.0, 8.0)
    return _sigmoid(jhat_s @ w_t + b_t)


def _train_one_mlp(
    Xt: np.ndarray,
    ym: np.ndarray,
    pj: np.ndarray,
    Jtr_s: np.ndarray,
    *,
    use_jvp: bool,
    d_hid: int,
    wd: float,
    aux_w: float,
    seed: int,
    steps: int = 240,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    xt_t = torch.tensor(Xt, dtype=torch.float32)
    ym_t = torch.tensor(ym, dtype=torch.float32)
    pj_t = torch.tensor(pj, dtype=torch.float32)
    jt_t = torch.tensor(Jtr_s, dtype=torch.float32)

    fc1 = nn.Linear(Xt.shape[1], d_hid)
    drop = nn.Dropout(0.25)
    h_stop = nn.Linear(d_hid, 1)
    h_jvp = nn.Linear(d_hid, 6)
    params = list(fc1.parameters()) + list(h_stop.parameters()) + (list(h_jvp.parameters()) if use_jvp else [])
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=wd)

    fc1.train()
    drop.train()
    h_stop.train()
    h_jvp.train()
    for _ in range(steps):
        opt.zero_grad()
        z = drop(F.silu(fc1(xt_t)))
        logit = h_stop(z).squeeze(-1)
        if use_jvp:
            y_soft = 0.5 * ym_t + 0.5 * pj_t
            loss = F.binary_cross_entropy_with_logits(logit, y_soft) + aux_w * F.mse_loss(h_jvp(z), jt_t)
        else:
            loss = F.binary_cross_entropy_with_logits(logit, ym_t)
        loss.backward()
        opt.step()

    with torch.no_grad():
        W1 = fc1.weight.detach().cpu().numpy().astype(np.float32)  # [d_hid, D]
        b1 = fc1.bias.detach().cpu().numpy().astype(np.float32)    # [d_hid]
        w2 = h_stop.weight.detach().cpu().numpy().reshape(-1).astype(np.float32)  # [d_hid]
        b2 = float(h_stop.bias.detach().cpu().item())
    return W1, b1, w2, b2


def _eval_mlp_raw(xs: np.ndarray, W1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: float) -> np.ndarray:
    h = xs @ W1.T + b1[None, :]
    silu = h / (1.0 + np.exp(-np.clip(h, -35.0, 35.0)))
    return _sigmoid(silu @ w2 + b2)


def fit_mlp_stop_head_cv(
    X: np.ndarray,
    y_match: np.ndarray,
    p_jvp: np.ndarray,
    Jtr_s: np.ndarray,
    folds: np.ndarray,
    *,
    use_jvp: bool,
    seed: int = 20270301,
    d_hid: int = 32,
    wd_grid: tuple[float, ...] = (0.05, 0.2, 0.8),
    aux_w: float = 0.5,
) -> dict[str, Any]:
    """Fit cheap 32-hidden stopping MLP via 4-fold root-grouped CV on `train` (aux JVP head dropped at inference)."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    ym = np.asarray(y_match, dtype=np.float64)
    pj = np.asarray(p_jvp, dtype=np.float64)
    Js = np.asarray(Jtr_s, dtype=np.float64)
    n_folds = int(folds.max()) + 1

    best_wd, best_nll = wd_grid[0], float("inf")
    for wi, wd in enumerate(wd_grid):
        nlls = []
        for f in range(n_folds):
            tr, va = folds != f, folds == f
            mu_f = X[tr].mean(0)
            sd_f = np.where(X[tr].std(0) < 1e-6, 1.0, X[tr].std(0))
            Xt = np.clip((X[tr] - mu_f) / sd_f, -8.0, 8.0)
            Xv = np.clip((X[va] - mu_f) / sd_f, -8.0, 8.0)
            W1, b1, w2, b2 = _train_one_mlp(
                Xt, ym[tr], pj[tr], Js[tr],
                use_jvp=use_jvp, d_hid=d_hid, wd=wd, aux_w=aux_w, seed=seed + wi * 31 + f,
            )
            p_va = np.clip(_eval_mlp_raw(Xv, W1, b1, w2, b2), 1e-6, 1.0 - 1e-6)
            # Evaluate CV NLL against target convergence `ym[va]` for apples-to-apples model selection!
            nlls.append(float(-np.mean(ym[va] * np.log(p_va) + (1.0 - ym[va]) * np.log(1.0 - p_va))))
        mn = float(np.mean(nlls))
        if mn < best_nll:
            best_nll, best_wd = mn, wd

    mu = X.mean(0)
    sd = np.where(X.std(0) < 1e-6, 1.0, X.std(0))
    Xs = np.clip((X - mu) / sd, -8.0, 8.0)
    W1, b1, w2, b2 = _train_one_mlp(
        Xs, ym, pj, Js,
        use_jvp=use_jvp, d_hid=d_hid, wd=best_wd, aux_w=aux_w, seed=seed + 999,
    )
    return {
        "kind": "mlp_stop_head",
        "use_jvp": bool(use_jvp),
        "d_hid": int(d_hid),
        "wd": float(best_wd),
        "aux_w": float(aux_w if use_jvp else 0.0),
        "cv_nll": round(float(best_nll), 6),
        "mean": mu.astype(np.float32).tolist(),
        "std": sd.astype(np.float32).tolist(),
        "W1": W1.tolist(),
        "b1": b1.tolist(),
        "w2": w2.tolist(),
        "b2": float(b2),
    }


def eval_mlp_stop_head(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.asarray(model["mean"], dtype=np.float64)
    sd = np.asarray(model["std"], dtype=np.float64)
    W1 = np.asarray(model["W1"], dtype=np.float64)
    b1 = np.asarray(model["b1"], dtype=np.float64)
    w2 = np.asarray(model["w2"], dtype=np.float64)
    b2 = float(model["b2"])
    xs = np.clip((arr - mu) / sd, -8.0, 8.0)
    return _eval_mlp_raw(xs, W1, b1, w2, b2)


def fit_tuned_lens_heads_per_step(
    h_train: np.ndarray,
    y_train: np.ndarray,
    n_cands_arr: np.ndarray,
    reg_multiclass: float = 100.0,
) -> list[dict[str, Any]]:
    _, n_steps, _ = h_train.shape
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
                step_heads[str(nc)] = {"kind": "binary", "w": w_raw.astype(np.float32).tolist(), "b": b_raw}
            else:
                W, b = fit_multiclass_l2_logistic(Xs, ys, nc, reg=reg_multiclass)
                W_raw = W / sd[:, None]
                b_raw = b - (mu / sd) @ W
                step_heads[str(nc)] = {
                    "kind": "multiclass",
                    "n_classes": nc,
                    "W": W_raw.astype(np.float32).tolist(),
                    "b": b_raw.astype(np.float32).tolist(),
                }
        out.append(step_heads)
    return out


def tuned_lens_step_summary(head: dict[str, Any], h_vec: np.ndarray) -> tuple[float, float, int]:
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


def macs_stopping_head(kind: str, in_dim: int = 2052, d_hid: int = 32) -> int:
    """Exact MACs per decision boundary for cheap stopping heads (0 extra transformer blocks)."""
    if kind in ("linear_standardized", "jvp_surrogate_composed"):
        return int(in_dim) if kind == "linear_standardized" else int(in_dim * 6 + 6)
    if kind == "mlp_stop_head":
        return int(in_dim * d_hid + d_hid)
    raise ValueError(kind)


def paired_root_bootstrap_ni(
    acc_a: Sequence[int],
    acc_b: Sequence[int],
    root_ids: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 20270301,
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
        "superior_0pp": bool(ci_lo > 0.0),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mcnemar_p": round(p_mc, 6),
    }
