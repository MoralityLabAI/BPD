"""Part A of NK-SPIRAL-BEHOLDER-GPU-01: Real-Model GPU Empirical Audit of NK-SPIRAL-01 (R1-R6).

Evaluates all 6 unsealed multi-visit looped-model activation banks on CUDA:
  1. nb43 (6 x 3072, train_fit / train_cal / dev + frozen lm_head)
  2. inky (6 x 2304, train_fit / train_cal / dev)
  3. nb43_44v (44 x 3072, train_fit / train_cal / dev; macro-8 GPU MLP/Jacobian + full 44-visit linear R1/R2/R3/R4/R6)
  4. basil (6 x 2048, train_fit / train_cal / dev_seen / dev_unseen)
  5. dory (4 x 2560, pivot probes: train_fit / dev_seen / dev_unseen)
  6. huginn (4 x 5280, pivot probes: train_fit / dev_seen / dev_unseen; degenerate-output geometry-only bank)

Strict hygiene:
  - All bank reads go through SealedReserveGuard (zero sealed/confirm reads).
  - Zero local paths in script defaults or JSON output receipt.
  - All statistics, standardization, charts, metrics, ridge tuning, probes, and Kraft innovation ranks fit strictly on train_fit / train_cal.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# Import shared firewall module from the same directory without modifying it.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from bank_loader_firewall import (  # noqa: E402
    SealedReserveGuard,
    load_basil_dev,
    load_centipede_inky,
    load_centipede_nb43,
    load_nb43_stage_b_44v,
    load_nk_gdl_02_bank,
)

# Exact global Lipschitz constant of SiLU(u) = u * sigmoid(u): max_u |SiLU'(u)| at u ~= 2.39935728.
L_SILU_EXACT = 1.0998393185

MACRO8_VISITS_44V = [0, 6, 13, 21, 22, 28, 35, 43]
TRANS_CLASS_NAMES = {
    0: "RESOLVE",
    1: "REGRESS",
    2: "PRESERVE_VALID",
    3: "REINFORCE_WRONG",
}
H_NEW_HYPOTHESIS_FLAG = (
    "H-NEW finite combinatorial weighting hypothesis; "
    "NOT derived from uncomputable Chaitin Omega or arithmetic shtuka theory"
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_float(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def silu_derivative(u: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(u)
    return s * (1.0 + u * (1.0 - s))


def summary_stats(arr: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "q95": None, "max": None, "min": None}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "q95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
        "min": float(np.min(arr)),
    }


def eval_binary_probe(
    Z_fit: np.ndarray,
    y_fit: np.ndarray,
    Z_eval: np.ndarray,
    y_eval: np.ndarray,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Fit StandardScaler + L2 LogisticRegression strictly on train_fit and evaluate AUROC & 1-Brier on eval."""
    if len(np.unique(y_fit)) < 2 or len(np.unique(y_eval)) < 2:
        return {"auroc": None, "one_minus_brier": None, "brier": None, "acc": None, "n_eval": int(len(y_eval))}
    scaler = StandardScaler()
    Xf = scaler.fit_transform(np.asarray(Z_fit, dtype=np.float64))
    Xe = scaler.transform(np.asarray(Z_eval, dtype=np.float64))
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    clf.fit(Xf, y_fit)
    probs = clf.predict_proba(Xe)[:, 1]
    auroc = float(roc_auc_score(y_eval, probs))
    brier = float(np.mean((probs - y_eval.astype(np.float64)) ** 2))
    acc = float(np.mean((probs >= 0.5).astype(np.int64) == y_eval))
    return {
        "auroc": auroc,
        "one_minus_brier": float(1.0 - brier),
        "brier": brier,
        "acc": acc,
        "n_eval": int(len(y_eval)),
    }


# ---------------------------------------------------------------------------
# Chart Space Construction (Per-Visit Standardized, Fit Strictly on train_fit)
# ---------------------------------------------------------------------------
def build_chart_space(
    bank: dict[str, Any],
    r_c: int,
    device: torch.device,
) -> dict[str, Any]:
    """Fit per-visit isotropic RMS standardization and shared top-r_c chart basis strictly on train_fit (VRAM-streamed)."""
    H_fit = bank["train_fit"]["H"]  # (N_fit, V, D)
    N_fit, V, D = H_fit.shape

    # Stream visit-by-visit on GPU in float64 so peak VRAM stays tiny (< 250 MiB even for 44 x 3072 banks)
    mu_list = []
    rms_list = []
    cov = torch.zeros((D, D), device=device, dtype=torch.float64)
    for v in range(V):
        hv = torch.from_numpy(H_fit[:, v, :]).to(device=device, dtype=torch.float64)  # (N_fit, D)
        mu_v = hv.mean(dim=0, keepdim=True)
        hc = hv - mu_v
        rms_v = torch.sqrt((hc * hc).sum(dim=1).mean()) + 1e-8
        h_std = hc / rms_v
        cov.addmm_(h_std.T, h_std)
        mu_list.append(mu_v.squeeze(0))
        rms_list.append(rms_v)
        del hv, hc, h_std

    cov.div_(float(N_fit * V))
    cov = 0.5 * (cov + cov.T)
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals_s = torch.clamp(evals[order], min=0.0)
    U_c = evecs[:, order[:r_c]].T.contiguous()  # (r_c, D)
    ev_shared = float(evals_s[:r_c].sum().item() / max(evals_s.sum().item(), 1e-12))
    del cov, evals, evecs, order, evals_s

    # Project all available splits visit-by-visit strictly using train_fit (mu_v, rms_v, U_c)
    per_visit_ev: list[float] = []
    splits: dict[str, dict[str, Any]] = {}
    U_c_T = U_c.T.contiguous()  # (D, r_c)
    for sp in ("train_fit", "train_cal", "dev", "dev_seen", "dev_unseen"):
        if sp in bank:
            H_sp_np = bank[sp]["H"]
            N_sp = H_sp_np.shape[0]
            X_sp = np.empty((N_sp, V, r_c), dtype=np.float64)
            for v in range(V):
                hv = torch.from_numpy(H_sp_np[:, v, :]).to(device=device, dtype=torch.float64)
                h_std = (hv - mu_list[v][None, :]) / rms_list[v]
                xv = h_std @ U_c_T  # (N_sp, r_c)
                if sp == "train_fit":
                    tot = float((h_std * h_std).sum().item())
                    cap = float((xv * xv).sum().item())
                    per_visit_ev.append(cap / max(tot, 1e-12))
                X_sp[:, v, :] = xv.cpu().numpy()
                del hv, h_std, xv
            entry = dict(bank[sp])
            entry["X"] = X_sp
            entry.pop("H", None)
            entry.pop("H_diff", None)
            splits[sp] = entry

    U_c_np = U_c.cpu().numpy().astype(np.float64)
    rms_np = np.array([float(r.item()) for r in rms_list], dtype=np.float64)
    res: dict[str, Any] = {
        "bank_id": bank["bank_id"],
        "V": V,
        "D": D,
        "r_c": r_c,
        "U_c": U_c_np,
        "rms_v": rms_np,
        "ev_shared": ev_shared,
        "ev_per_visit_mean": float(np.mean(per_visit_ev)),
        "ev_per_visit_min": float(np.min(per_visit_ev)),
        "ev_per_visit_last": float(per_visit_ev[-1]),
        "splits": splits,
    }
    if "readout_tf_dir" in bank:
        w_raw = bank["readout_tf_dir"].astype(np.float64)
        nw = bank["readout_norm_weight"].astype(np.float64)
        w_eff = w_raw * nw
        res["readout_tf_dir_raw"] = w_raw
        res["readout_tf_dir_eff"] = w_eff
        res["readout_chart_capture_raw"] = float(np.linalg.norm(U_c_np @ w_raw) / (np.linalg.norm(w_raw) + 1e-12))
        res["readout_chart_capture_eff"] = float(np.linalg.norm(U_c_np @ w_eff) / (np.linalg.norm(w_eff) + 1e-12))
    del U_c, U_c_T, mu_list, rms_list
    torch.cuda.empty_cache()
    return res


def subset_chart_visits(chart: dict[str, Any], visits: list[int], new_bank_id: str) -> dict[str, Any]:
    """Subsample visits of an already-fitted chart space (zero refitting)."""
    idx = np.asarray(visits, dtype=np.int64)
    new_splits = {}
    for sp, d in chart["splits"].items():
        nd = dict(d)
        nd["X"] = d["X"][:, idx, :].copy()
        new_splits[sp] = nd
    out = {
        "bank_id": new_bank_id,
        "V": len(visits),
        "D": chart["D"],
        "r_c": chart["r_c"],
        "U_c": chart["U_c"],
        "rms_v": chart["rms_v"][idx].copy(),
        "ev_shared": chart["ev_shared"],
        "ev_per_visit_mean": chart["ev_per_visit_mean"],
        "ev_per_visit_min": chart["ev_per_visit_min"],
        "ev_per_visit_last": chart["ev_per_visit_last"],
        "visits_selected": list(visits),
        "splits": new_splits,
    }
    for k in ("readout_tf_dir_raw", "readout_tf_dir_eff", "readout_chart_capture_raw", "readout_chart_capture_eff"):
        if k in chart:
            out[k] = chart[k]
    return out


# ---------------------------------------------------------------------------
# Mahalanobis Metrics, Support Thresholds, and Linear Ridge Transitions
# ---------------------------------------------------------------------------
def _fit_mahalanobis_single(
    X_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit centered regularized covariance Sigma_v, metric M_v = (Sigma_v + lam I)^{-1}, and symmetric square roots."""
    N, r_c = X_v.shape
    mu = X_v.mean(axis=0)
    Xc = X_v - mu
    Sigma = (Xc.T @ Xc) / max(N - 1, 1)
    Sigma = 0.5 * (Sigma + Sigma.T)
    lam = max(0.05 * float(np.trace(Sigma)) / float(r_c), 1e-4)
    Sreg = Sigma + lam * np.eye(r_c, dtype=np.float64)
    evals, evecs = np.linalg.eigh(Sreg)
    evals = np.maximum(evals, 1e-10)
    M = (evecs * (1.0 / evals)[None, :]) @ evecs.T
    M = 0.5 * (M + M.T)
    M_half = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
    M_inv_half = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
    return mu, Sigma, M, M_half, M_inv_half, lam


def mahalanobis_dist(X_v: np.ndarray, mu: np.ndarray, M: np.ndarray) -> np.ndarray:
    Xc = X_v - mu[None, :]
    q = np.einsum("ni,ij,nj->n", Xc, M, Xc)
    return np.sqrt(np.maximum(q, 0.0))


def fit_metrics_and_support(chart: dict[str, Any]) -> dict[str, Any]:
    """Fit visit-wise Mahalanobis metrics on train_fit and 95th-percentile tau_OOD on train_cal (or group-OOF)."""
    X_fit = chart["splits"]["train_fit"]["X"]
    N_fit, V, r_c = X_fit.shape
    mus, Sigmas, Ms, M_halfs, M_inv_halfs, lams = [], [], [], [], [], []
    for v in range(V):
        mu, Sig, M, Mh, Mih, lam = _fit_mahalanobis_single(X_fit[:, v, :])
        mus.append(mu)
        Sigmas.append(Sig)
        Ms.append(M)
        M_halfs.append(Mh)
        M_inv_halfs.append(Mih)
        lams.append(lam)

    has_cal = "train_cal" in chart["splits"]
    tau_ood = np.zeros(V, dtype=np.float64)
    cal_dists = []
    if has_cal:
        X_cal = chart["splits"]["train_cal"]["X"]
        for v in range(V):
            d = mahalanobis_dist(X_cal[:, v, :], mus[v], Ms[v])
            tau_ood[v] = float(np.quantile(d, 0.95))
            cal_dists.append(d)
        cal_source = "train_cal"
    else:
        # Strict 4-fold group-disjoint OOF by root_idx on train_fit (zero peeking at dev)
        ridx = chart["splits"]["train_fit"]["root_idx"]
        uniq_roots = np.unique(ridx)
        n_folds = min(4, len(uniq_roots))
        fold_map = {int(r): (i % n_folds) for i, r in enumerate(uniq_roots)}
        folds = np.array([fold_map[int(r)] for r in ridx], dtype=np.int64)
        for v in range(V):
            oof_d = np.zeros(N_fit, dtype=np.float64)
            for f in range(n_folds):
                tr_m = folds != f
                va_m = folds == f
                mu_f, _, M_f, _, _, _ = _fit_mahalanobis_single(X_fit[tr_m, v, :])
                oof_d[va_m] = mahalanobis_dist(X_fit[va_m, v, :], mu_f, M_f)
            tau_ood[v] = float(np.quantile(oof_d, 0.95))
            cal_dists.append(oof_d)
        cal_source = f"{n_folds}fold_group_oof_train_fit"

    # Compute support masks for each dev split
    dev_support: dict[str, dict[str, Any]] = {}
    for sp in ("dev", "dev_seen", "dev_unseen"):
        if sp in chart["splits"]:
            X_sp = chart["splits"][sp]["X"]
            mask = np.zeros((X_sp.shape[0], V), dtype=bool)
            for v in range(V):
                d = mahalanobis_dist(X_sp[:, v, :], mus[v], Ms[v])
                mask[:, v] = d <= tau_ood[v]
            dev_support[sp] = {
                "mask_nv": mask,
                "per_visit_rate": [float(mask[:, v].mean()) for v in range(V)],
                "all_visits_rate": float(mask.all(axis=1).mean()),
                "mean_visit_rate": float(mask.mean()),
            }

    return {
        "mu": mus,
        "Sigma": Sigmas,
        "M": Ms,
        "M_half": M_halfs,
        "M_inv_half": M_inv_halfs,
        "lam": lams,
        "tau_ood": tau_ood,
        "cal_source": cal_source,
        "dev_support": dev_support,
    }


def _solve_ridge(Xv: np.ndarray, Xn: np.ndarray, alpha: float) -> np.ndarray:
    """Solve min_F ||Xn - Xv F^T||_F^2 + N*alpha*||F||_F^2 -> returns F (r_c, r_c)."""
    N, r_c = Xv.shape
    C = (Xv.T @ Xv) / float(N)
    B = (Xv.T @ Xn) / float(N)
    F_T = np.linalg.solve(C + alpha * np.eye(r_c, dtype=np.float64), B)
    return F_T.T


def fit_linear_dynamics(chart: dict[str, Any]) -> dict[str, Any]:
    """Fit ridge linear transitions F_v (r_c, r_c) strictly on train_fit, tuning alpha on train_cal or group-OOF."""
    X_fit = chart["splits"]["train_fit"]["X"]
    N_fit, V, r_c = X_fit.shape
    has_cal = "train_cal" in chart["splits"]
    X_cal = chart["splits"]["train_cal"]["X"] if has_cal else None
    ridx = chart["splits"]["train_fit"]["root_idx"]
    uniq_roots = np.unique(ridx)
    n_folds = min(4, len(uniq_roots))
    fold_map = {int(r): (i % n_folds) for i, r in enumerate(uniq_roots)}
    folds = np.array([fold_map[int(r)] for r in ridx], dtype=np.int64)

    grid_mults = [1e-3, 1e-2, 5e-2, 2e-1, 1.0]
    F_list: list[np.ndarray] = []
    chosen_alphas: list[float] = []
    for v in range(V - 1):
        Xv = X_fit[:, v, :]
        Xn = X_fit[:, v + 1, :]
        mean_var = max(float(np.mean(np.sum(Xv * Xv, axis=1))) / float(r_c), 1e-6)
        best_alpha = grid_mults[2] * mean_var
        best_mse = float("inf")
        for mult in grid_mults:
            alpha = mult * mean_var
            if has_cal and X_cal is not None:
                F_cand = _solve_ridge(Xv, Xn, alpha)
                pred = X_cal[:, v, :] @ F_cand.T
                mse = float(np.mean((X_cal[:, v + 1, :] - pred) ** 2))
            else:
                mse_sum = 0.0
                for f in range(n_folds):
                    tr_m = folds != f
                    va_m = folds == f
                    F_cand = _solve_ridge(Xv[tr_m], Xn[tr_m], alpha)
                    pred = Xv[va_m] @ F_cand.T
                    mse_sum += float(np.sum((Xn[va_m] - pred) ** 2))
                mse = mse_sum / float(N_fit * r_c)
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha
        F_v = _solve_ridge(Xv, Xn, best_alpha)
        F_list.append(F_v)
        chosen_alphas.append(float(best_alpha))

    # Evaluate linear dynamics R^2 on dev splits
    dev_r2: dict[str, dict[str, Any]] = {}
    for sp in ("dev", "dev_seen", "dev_unseen"):
        if sp in chart["splits"]:
            X_sp = chart["splits"][sp]["X"]
            r2s = []
            for v in range(V - 1):
                pred = X_sp[:, v, :] @ F_list[v].T
                y = X_sp[:, v + 1, :]
                ss_res = float(np.sum((y - pred) ** 2))
                ss_tot = float(np.sum((y - y.mean(axis=0, keepdims=True)) ** 2))
                r2s.append(1.0 - ss_res / max(ss_tot, 1e-12))
            dev_r2[sp] = {"per_step": r2s, "mean": float(np.mean(r2s)), "min": float(np.min(r2s))}

    return {"F": F_list, "alphas": chosen_alphas, "dev_r2": dev_r2}


# ---------------------------------------------------------------------------
# GPU Nonlinear Latent Dynamics (2-layer ResMLP: r_c -> 192 -> r_c, SiLU)
# ---------------------------------------------------------------------------
class ResMLPDynamicsStep(nn.Module):
    def __init__(self, r_c: int, hidden: int = 192, F_init: np.ndarray | None = None) -> None:
        super().__init__()
        self.skip = nn.Linear(r_c, r_c, bias=True)
        self.fc1 = nn.Linear(r_c, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, r_c, bias=True)
        if F_init is not None:
            with torch.no_grad():
                self.skip.weight.copy_(torch.from_numpy(F_init).float())
                self.skip.bias.zero_()
                self.fc2.weight.mul_(0.05)
                self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.fc2(F.silu(self.fc1(x)))

    @torch.no_grad()
    def exact_jacobian_f64(self, x_f64: torch.Tensor) -> torch.Tensor:
        """Exact analytic Jacobian D F_psi(x) in float64: returns (B, r_c, r_c)."""
        W_skip = self.skip.weight.detach().double()
        W1 = self.fc1.weight.detach().double()
        b1 = self.fc1.bias.detach().double()
        W2 = self.fc2.weight.detach().double()
        pre = x_f64 @ W1.T + b1[None, :]  # (B, H)
        ds = silu_derivative(pre)  # (B, H)
        # J = W_skip + W2 @ diag(ds) @ W1
        J_nl = torch.einsum("oh,bh,hi->boi", W2, ds, W1)
        return J_nl + W_skip[None, :, :]


def train_nonlinear_dynamics_gpu(
    chart: dict[str, Any],
    lin_dyn: dict[str, Any],
    device: torch.device,
    seed: int = 20261230,
    epochs: int = 250,
    hidden: int = 192,
) -> dict[str, Any]:
    """Train all V-1 GPU 2-layer ResMLP latent dynamics F_{psi,v} in parallel via batched bmm (cal early-stopping)."""
    set_all_seeds(seed)
    X_fit = torch.from_numpy(chart["splits"]["train_fit"]["X"]).to(device=device, dtype=torch.float32)
    has_cal = "train_cal" in chart["splits"]
    X_cal = (
        torch.from_numpy(chart["splits"]["train_cal"]["X"]).to(device=device, dtype=torch.float32)
        if has_cal
        else None
    )
    N_fit, V, r_c = X_fit.shape
    T = V - 1
    wd = 1e-3 if N_fit >= 200 else 1e-2

    # Initialize T individual modules identically, then stack into batched parameters (T, ...)
    steps = nn.ModuleList([ResMLPDynamicsStep(r_c, hidden=hidden, F_init=lin_dyn["F"][v]) for v in range(T)]).to(device)
    W_skip = nn.Parameter(torch.stack([steps[v].skip.weight.detach() for v in range(T)], dim=0))  # (T, r_c, r_c)
    b_skip = nn.Parameter(torch.stack([steps[v].skip.bias.detach() for v in range(T)], dim=0).unsqueeze(1))  # (T, 1, r_c)
    W1 = nn.Parameter(torch.stack([steps[v].fc1.weight.detach() for v in range(T)], dim=0))  # (T, H, r_c)
    b1 = nn.Parameter(torch.stack([steps[v].fc1.bias.detach() for v in range(T)], dim=0).unsqueeze(1))  # (T, 1, H)
    W2 = nn.Parameter(torch.stack([steps[v].fc2.weight.detach() for v in range(T)], dim=0))  # (T, r_c, H)
    b2 = nn.Parameter(torch.stack([steps[v].fc2.bias.detach() for v in range(T)], dim=0).unsqueeze(1))  # (T, 1, r_c)
    params = [W_skip, b_skip, W1, b1, W2, b2]

    X_in_tr = X_fit[:, :-1, :].permute(1, 0, 2).contiguous()  # (T, N_fit, r_c)
    X_tg_tr = X_fit[:, 1:, :].permute(1, 0, 2).contiguous()   # (T, N_fit, r_c)
    X_in_ca = X_cal[:, :-1, :].permute(1, 0, 2).contiguous() if (has_cal and X_cal is not None) else None
    X_tg_ca = X_cal[:, 1:, :].permute(1, 0, 2).contiguous() if (has_cal and X_cal is not None) else None

    def _batched_fwd(Xin: torch.Tensor) -> torch.Tensor:
        h = F.silu(torch.bmm(Xin, W1.transpose(1, 2)) + b1)
        return torch.bmm(Xin, W_skip.transpose(1, 2)) + b_skip + torch.bmm(h, W2.transpose(1, 2)) + b2

    best_params = [p.detach().clone() for p in params]
    best_val = torch.full((T,), float("inf"), device=device)
    if has_cal and X_in_ca is not None and X_tg_ca is not None:
        with torch.no_grad():
            best_val = ((_batched_fwd(X_in_ca) - X_tg_ca) ** 2).mean(dim=(1, 2))

    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        pred = _batched_fwd(X_in_tr)
        # Sum of per-step MSE -> exact decoupled gradient for each transition v
        loss = ((pred - X_tg_tr) ** 2).mean(dim=(1, 2)).sum()
        loss.backward()
        # Per-transition gradient norm clipping at 5.0 (decoupled across v)
        with torch.no_grad():
            sq_norm = torch.zeros(T, device=device)
            for p in params:
                if p.grad is not None:
                    sq_norm += p.grad.reshape(T, -1).pow(2).sum(dim=1)
            scale = torch.clamp(5.0 / (sq_norm.sqrt() + 1e-8), max=1.0)
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(scale.view([T] + [1] * (p.ndim - 1)))
        opt.step()
        sched.step()

        if has_cal and X_in_ca is not None and X_tg_ca is not None and ((ep + 1) % 10 == 0 or ep == epochs - 1):
            with torch.no_grad():
                vloss = ((_batched_fwd(X_in_ca) - X_tg_ca) ** 2).mean(dim=(1, 2))
                imp = vloss < best_val
                if imp.any():
                    best_val = torch.where(imp, vloss, best_val)
                    for bi, p in enumerate(params):
                        mask_p = imp.view([T] + [1] * (p.ndim - 1))
                        best_params[bi] = torch.where(mask_p, p.detach(), best_params[bi])

    final_params = best_params if has_cal else [p.detach() for p in params]
    with torch.no_grad():
        for v in range(T):
            steps[v].skip.weight.copy_(final_params[0][v])
            steps[v].skip.bias.copy_(final_params[1][v, 0])
            steps[v].fc1.weight.copy_(final_params[2][v])
            steps[v].fc1.bias.copy_(final_params[3][v, 0])
            steps[v].fc2.weight.copy_(final_params[4][v])
            steps[v].fc2.bias.copy_(final_params[5][v, 0])
            steps[v].eval()

    # Self-check analytic Jacobian vs finite-diff on 1 sample of step 0
    with torch.no_grad():
        x0 = X_fit[:4, 0, :].double()
        J_ana = steps[0].exact_jacobian_f64(x0)
        eps = 1e-4
        v_dir = torch.randn(4, r_c, device=device, dtype=torch.float64)
        v_dir = v_dir / v_dir.norm(dim=1, keepdim=True)

        def _fwd64(m: ResMLPDynamicsStep, z: torch.Tensor) -> torch.Tensor:
            return (
                z @ m.skip.weight.detach().double().T
                + m.skip.bias.detach().double()
                + F.silu(z @ m.fc1.weight.detach().double().T + m.fc1.bias.detach().double())
                @ m.fc2.weight.detach().double().T
                + m.fc2.bias.detach().double()
            )

        fd = (_fwd64(steps[0], x0 + eps * v_dir) - _fwd64(steps[0], x0 - eps * v_dir)) / (2.0 * eps)
        jvp = torch.einsum("boi,bi->bo", J_ana, v_dir)
        jac_err = float((fd - jvp).abs().max().item())
        assert jac_err < 1e-4, f"ResMLPDynamicsStep analytic Jacobian mismatch: {jac_err}"

    # Evaluate dev R^2
    dev_r2: dict[str, dict[str, Any]] = {}
    for sp in ("dev", "dev_seen", "dev_unseen"):
        if sp in chart["splits"]:
            X_sp = torch.from_numpy(chart["splits"][sp]["X"]).to(device=device, dtype=torch.float32)
            r2s = []
            with torch.no_grad():
                for v in range(T):
                    pred = steps[v](X_sp[:, v, :]).double()
                    y = X_sp[:, v + 1, :].double()
                    ss_res = float(((y - pred) ** 2).sum().item())
                    ss_tot = float(((y - y.mean(dim=0, keepdim=True)) ** 2).sum().item())
                    r2s.append(1.0 - ss_res / max(ss_tot, 1e-12))
            dev_r2[sp] = {"per_step": r2s, "mean": float(np.mean(r2s)), "min": float(np.min(r2s))}

    return {"modules": steps, "dev_r2": dev_r2, "jacobian_fd_check_max_err": jac_err}


# ---------------------------------------------------------------------------
# Linear Semiconjugacy Comparator (Lin-Semi: M_v-orthonormalized + Euc-ortho)
# ---------------------------------------------------------------------------
def evaluate_linear_semiconjugacy(
    chart: dict[str, Any],
    metrics: dict[str, Any],
    lin_dyn: dict[str, Any],
    k: int,
    mode: str = "m_ortho",
    custom_subspaces: list[np.ndarray] | None = None,
    compute_probes: bool = True,
    compute_ker_and_cal: bool = True,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Build linear semiconjugacy observer P_v, induced G_v = P_{v+1} F_v P_v^{+M_v}, and audit on dev splits.

    mode == 'm_ortho': P_v M_v^{-1} P_v^T = I_k (Mahalanobis-whitened; matches unit-variance MLP-Semi-SN scale & L_j <= 1).
    mode == 'euc_ortho': P_v P_v^T = I_k (Euclidean-orthonormal rows with minimum-M_v-norm right inverse P_v^{+M_v}).
    custom_subspaces: optional list of (r_c, k) orthonormal column bases Q_v per visit (e.g., from R6 weighted PCA).
    """
    X_fit = chart["splits"]["train_fit"]["X"]
    N_fit, V, r_c = X_fit.shape
    F_list = lin_dyn["F"]

    P_list: list[np.ndarray] = []
    Ppinv_list: list[np.ndarray] = []
    D_list: list[np.ndarray] = []
    Q_list: list[np.ndarray] = []

    for v in range(V):
        if custom_subspaces is not None:
            Q = custom_subspaces[v]  # (r_c, k)
        else:
            evals, evecs = np.linalg.eigh(metrics["Sigma"][v])
            idx = np.argsort(evals)[::-1]
            Q = evecs[:, idx[:k]]  # (r_c, k)
        Q_list.append(Q)

        Minv = metrics["Sigma"][v] + metrics["lam"][v] * np.eye(r_c, dtype=np.float64)
        if mode == "m_ortho":
            # Orthonormalize P_v in the M_v^{-1} inner product: P_v M_v^{-1} P_v^T = I_k
            Gmat = Q.T @ Minv @ Q
            Gmat = 0.5 * (Gmat + Gmat.T)
            ge, gv = np.linalg.eigh(Gmat)
            ge = np.maximum(ge, 1e-10)
            W_whiten = (gv * (1.0 / np.sqrt(ge))[None, :]) @ gv.T
            P = W_whiten @ Q.T  # (k, r_c)
            Ppinv = Minv @ P.T  # exact since P Minv P^T = I_k
        elif mode == "euc_ortho":
            P = Q.T  # (k, r_c)
            PM = P @ Minv @ P.T
            PM = 0.5 * (PM + PM.T)
            Ppinv = Minv @ P.T @ np.linalg.inv(PM + 1e-12 * np.eye(k))
        else:
            raise ValueError(f"Unknown mode: {mode}")

        P_list.append(P)
        Ppinv_list.append(Ppinv)

        # Linear ridge decoder D_v: R^k -> R^{r_c} fit strictly on train_fit
        Zf = X_fit[:, v, :] @ P.T  # (N_fit, k)
        Cz = (Zf.T @ Zf) / float(N_fit)
        reg_d = 1e-4 * max(float(np.trace(Cz)) / float(k), 1e-6)
        D_T = np.linalg.solve(Cz + reg_d * np.eye(k), (Zf.T @ X_fit[:, v, :]) / float(N_fit))
        D_list.append(D_T.T)  # (r_c, k)

    # Induced G_v, Lipschitz L_v, and ker-chain residual
    G_list: list[np.ndarray] = []
    L_list: list[float] = []
    ker_euc_list: list[float] = []
    ker_m_list: list[float] = []
    for v in range(V - 1):
        G_v = P_list[v + 1] @ F_list[v] @ Ppinv_list[v]
        G_list.append(G_v)
        L_v = float(np.linalg.svd(G_v, compute_uv=False)[0])
        L_list.append(L_v)

        if compute_ker_and_cal:
            # Euclidean kernel basis N_v of P_v (r_c, r_c - k)
            _, _, VtP = np.linalg.svd(P_list[v], full_matrices=True)
            N_v_euc = VtP[k:].T
            # Raw Euclidean ker-chain residual ||P_{v+1} F_v N_v||_2 / (||F_v||_2 + eps)
            # Plus normalized by ||P_{v+1}||_2 so it is scale-invariant when P is M-whitened
            f_norm = float(np.linalg.svd(F_list[v], compute_uv=False)[0])
            p_norm = float(np.linalg.svd(P_list[v + 1], compute_uv=False)[0])
            num_euc = float(np.linalg.svd(P_list[v + 1] @ F_list[v] @ N_v_euc, compute_uv=False)[0])
            ker_euc_list.append(num_euc / (f_norm * max(p_norm, 1e-12) + 1e-12))

            # Exact M_v-metric ker-chain residual: lift into whitened coordinates y_v = M_v^{1/2} x_v
            P_tilde_v = P_list[v] @ metrics["M_inv_half"][v]  # (k, r_c)
            _, _, VtM = np.linalg.svd(P_tilde_v, full_matrices=True)
            N_v_m = metrics["M_inv_half"][v] @ VtM[k:].T  # M_v-orthonormal kernel basis
            F_tilde_v = metrics["M_half"][v + 1] @ F_list[v] @ metrics["M_inv_half"][v]
            ft_norm = float(np.linalg.svd(F_tilde_v, compute_uv=False)[0])
            p_tilde_next = P_list[v + 1] @ metrics["M_inv_half"][v + 1]
            pt_norm = float(np.linalg.svd(p_tilde_next, compute_uv=False)[0])
            num_m = float(np.linalg.svd(P_list[v + 1] @ F_list[v] @ N_v_m, compute_uv=False)[0])
            ker_m_list.append(num_m / (ft_norm * max(pt_norm, 1e-12) + 1e-12))

    # Precompute telescope weights prod_{j > v} L_j
    tail_prods = np.ones(V - 1, dtype=np.float64)
    for v in range(V - 2, -1, -1):
        if v == V - 2:
            tail_prods[v] = 1.0
        else:
            tail_prods[v] = tail_prods[v + 1] * L_list[v + 1]

    def _eval_split(X_sp: np.ndarray, mask_nv: np.ndarray | None) -> dict[str, Any]:
        N_sp = X_sp.shape[0]
        Z = [X_sp[:, v, :] @ P_list[v].T for v in range(V)]
        # Per-visit one-step defect on real trajectory and surrogate trajectory
        d_real = np.zeros((N_sp, V - 1), dtype=np.float64)
        d_surr = np.zeros((N_sp, V - 1), dtype=np.float64)
        for v in range(V - 1):
            z_pred = Z[v] @ G_list[v].T
            d_real[:, v] = np.linalg.norm(Z[v + 1] - z_pred, axis=1)
            z_surr = (X_sp[:, v, :] @ F_list[v].T) @ P_list[v + 1].T
            d_surr[:, v] = np.linalg.norm(z_surr - z_pred, axis=1)

        # Rollout from v=0 to v=V-1
        z_roll = Z[0].copy()
        for v in range(V - 1):
            z_roll = z_roll @ G_list[v].T
        e_V_vec = np.linalg.norm(Z[V - 1] - z_roll, axis=1)
        TC_vec = d_real @ tail_prods

        # Supported masks
        if mask_nv is not None:
            step_supp = mask_nv[:, :-1] & mask_nv[:, 1:]
            traj_supp = mask_nv.all(axis=1)
        else:
            step_supp = np.ones((N_sp, V - 1), dtype=bool)
            traj_supp = np.ones(N_sp, dtype=bool)

        per_visit_delta = []
        delta_mean_supp_vec = []
        delta_q95_supp_vec = []
        delta_max_supp_vec = []
        for v in range(V - 1):
            sm = step_supp[:, v]
            vals_s = d_real[sm, v] if sm.any() else d_real[:, v]
            st_s = summary_stats(vals_s)
            st_all = summary_stats(d_real[:, v])
            rms_z = float(np.sqrt(np.mean(np.sum(Z[v + 1] ** 2, axis=1))))
            per_visit_delta.append({
                "step": v,
                "supported_count": int(sm.sum()),
                "delta_mean_supported": st_s["mean"],
                "delta_q95_supported": st_s["q95"],
                "delta_max_supported": st_s["max"],
                "delta_mean_all": st_all["mean"],
                "delta_rel_mean_all": float(st_all["mean"] / max(rms_z, 1e-12)),
                "delta_surr_mean_all": float(np.mean(d_surr[:, v])),
            })
            delta_mean_supp_vec.append(st_s["mean"])
            delta_q95_supp_vec.append(st_s["q95"])
            delta_max_supp_vec.append(st_s["max"])

        # Telescope bounds: exact trajectory-matched (all & supported)
        tc_all_mean = float(np.mean(TC_vec))
        eV_all_mean = float(np.mean(e_V_vec))
        rms_zV = float(np.sqrt(np.mean(np.sum(Z[V - 1] ** 2, axis=1))))

        if traj_supp.any():
            eV_supp_mean = float(np.mean(e_V_vec[traj_supp]))
            tc_supp_mean = float(np.mean(TC_vec[traj_supp]))
            eV_supp_max = float(np.max(e_V_vec[traj_supp]))
            tc_supp_max = float(np.max(TC_vec[traj_supp]))
        else:
            eV_supp_mean = eV_all_mean
            tc_supp_mean = tc_all_mean
            eV_supp_max = float(np.max(e_V_vec))
            tc_supp_max = float(np.max(TC_vec))

        # Decoder reconstruction R^2 across visits
        rec_r2s = []
        for v in range(V):
            X_hat = Z[v] @ D_list[v].T
            y = X_sp[:, v, :]
            ss_res = float(np.sum((y - X_hat) ** 2))
            ss_tot = float(np.sum((y - y.mean(axis=0, keepdims=True)) ** 2))
            rec_r2s.append(1.0 - ss_res / max(ss_tot, 1e-12))

        return {
            "n_traj": int(N_sp),
            "n_traj_all_visits_supported": int(traj_supp.sum()),
            "delta_mean_across_steps_supported": float(np.mean(delta_mean_supp_vec)),
            "delta_q95_max_step_supported": float(np.max(delta_q95_supp_vec)),
            "delta_max_supported": float(np.max(delta_max_supp_vec)),
            "delta_mean_across_steps_all": float(np.mean(d_real)),
            "delta_max_all": float(np.max(d_real)),
            "delta_surr_mean_all": float(np.mean(d_surr)),
            "e_V_mean_all": eV_all_mean,
            "e_V_median_all": float(np.median(e_V_vec)),
            "e_V_max_all": float(np.max(e_V_vec)),
            "e_V_rel_rms_all": float(eV_all_mean / max(rms_zV, 1e-12)),
            "TC_V_mean_all": tc_all_mean,
            "TC_V_max_all": float(np.max(TC_vec)),
            "slack_mean_all": float(tc_all_mean / max(eV_all_mean, 1e-9)),
            "e_V_mean_supported": eV_supp_mean,
            "TC_V_mean_supported": tc_supp_mean,
            "slack_mean_supported": float(tc_supp_mean / max(eV_supp_mean, 1e-9)),
            "e_V_max_supported": eV_supp_max,
            "TC_V_max_supported": tc_supp_max,
            "bound_holds_fraction": float(np.mean(e_V_vec <= TC_vec + 1e-6)),
            "rms_zV": rms_zV,
            "decoder_r2_mean": float(np.mean(rec_r2s)),
            "decoder_r2_last": float(rec_r2s[-1]),
            "per_visit_delta": per_visit_delta if V <= 10 else per_visit_delta[:3] + per_visit_delta[-3:],
            "_traj_d_mean": d_real.mean(axis=1),
            "_traj_e_V": e_V_vec,
            "_traj_TC_V": TC_vec,
        }

    # Calibration trajectory defect median (for CE-W audit)
    cal_delta_median: float | None = None
    if compute_ker_and_cal:
        if "train_cal" in chart["splits"]:
            cal_eval = _eval_split(chart["splits"]["train_cal"]["X"], None)
            cal_delta_median = float(np.median(cal_eval["_traj_d_mean"]))
        else:
            fit_eval = _eval_split(X_fit, None)
            cal_delta_median = float(np.median(fit_eval["_traj_d_mean"]))

    # Evaluate dev splits
    dev_results: dict[str, Any] = {}
    traj_arrays: dict[str, dict[str, np.ndarray]] = {}
    Z_fit_last = X_fit[:, V - 1, :] @ P_list[V - 1].T
    y_fit = chart["splits"]["train_fit"]["y_ok"]

    for sp in ("dev", "dev_seen", "dev_unseen"):
        if sp in chart["splits"]:
            X_sp = chart["splits"][sp]["X"]
            mask_nv = metrics["dev_support"][sp]["mask_nv"]
            ev = _eval_split(X_sp, mask_nv)
            traj_arrays[sp] = {
                "d_mean": ev.pop("_traj_d_mean"),
                "e_V": ev.pop("_traj_e_V"),
                "TC_V": ev.pop("_traj_TC_V"),
            }
            if compute_probes:
                Z_sp_last = X_sp[:, V - 1, :] @ P_list[V - 1].T
                ev["dev_linear_probe"] = eval_binary_probe(
                    Z_fit_last, y_fit, Z_sp_last, chart["splits"][sp]["y_ok"], seed=seed
                )
            dev_results[sp] = ev

    # Frozen lm_head alignment for nb43
    lm_head_align = None
    if "readout_tf_dir_eff" in chart:
        U_c = chart["U_c"]  # (r_c, D)
        # Orthonormal basis of row space of P_{V-1} @ U_c in ambient R^D
        B_amb = P_list[V - 1] @ U_c  # (k, D)
        Q_amb, _ = np.linalg.qr(B_amb.T)  # (D, k)
        w_eff = chart["readout_tf_dir_eff"]
        w_raw = chart["readout_tf_dir_raw"]
        w_eff_c = U_c @ w_eff
        Q_c, _ = np.linalg.qr(P_list[V - 1].T)  # (r_c, k)
        # Also decoded-readout correlation on dev
        X_dv_last = chart["splits"]["dev"]["X"][:, V - 1, :]
        X_hat_last = (X_dv_last @ P_list[V - 1].T) @ D_list[V - 1].T
        s_true = X_dv_last @ w_eff_c
        s_dec = X_hat_last @ w_eff_c
        corr = float(np.corrcoef(s_true, s_dec)[0, 1]) if np.std(s_dec) > 1e-12 else 0.0
        lm_head_align = {
            "ambient_subspace_cosine_eff": float(np.linalg.norm(Q_amb.T @ w_eff) / (np.linalg.norm(w_eff) + 1e-12)),
            "ambient_subspace_cosine_raw": float(np.linalg.norm(Q_amb.T @ w_raw) / (np.linalg.norm(w_raw) + 1e-12)),
            "chart_relative_cosine_eff": float(np.linalg.norm(Q_c.T @ w_eff_c) / (np.linalg.norm(w_eff_c) + 1e-12)),
            "decoded_readout_corr_dev": corr,
        }

    return {
        "mode": mode,
        "k": k,
        "L_per_step": L_list,
        "L_max": float(np.max(L_list)),
        "L_mean": float(np.mean(L_list)),
        "L_prod_all": float(np.prod(L_list)),
        "ker_chain_residual_m_metric_mean": float(np.mean(ker_m_list)) if ker_m_list else None,
        "ker_chain_residual_m_metric_max": float(np.max(ker_m_list)) if ker_m_list else None,
        "ker_chain_residual_euc_mean": float(np.mean(ker_euc_list)) if ker_euc_list else None,
        "ker_chain_residual_euc_max": float(np.max(ker_euc_list)) if ker_euc_list else None,
        "cal_delta_median": cal_delta_median,
        "lm_head_alignment": lm_head_align,
        "dev_splits": dev_results,
        "_traj_arrays": traj_arrays,
    }


# ---------------------------------------------------------------------------
# Nonlinear GPU Comparator (MLP-Semi-SN: ResMLP P + SN-MLP G + MLP Decoder D)
# ---------------------------------------------------------------------------
class ResMLPObserver(nn.Module):
    def __init__(self, r_c: int, k: int, hidden: int) -> None:
        super().__init__()
        self.skip = nn.Linear(r_c, k, bias=True)
        self.fc1 = nn.Linear(r_c, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, k, bias=True)
        with torch.no_grad():
            self.fc2.weight.mul_(0.1)
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.fc2(F.silu(self.fc1(x)))

    @torch.no_grad()
    def exact_jacobian_f64(self, x_f64: torch.Tensor) -> torch.Tensor:
        """Exact analytic Jacobian DP(x) in float64: (B, k, r_c)."""
        W_skip = self.skip.weight.detach().double()
        W1 = self.fc1.weight.detach().double()
        b1 = self.fc1.bias.detach().double()
        W2 = self.fc2.weight.detach().double()
        pre = x_f64 @ W1.T + b1[None, :]
        ds = silu_derivative(pre)
        J_nl = torch.einsum("kh,bh,hi->bki", W2, ds, W1)
        return J_nl + W_skip[None, :, :]


class SNMLPTransition(nn.Module):
    """2-layer Spectrally Normalized ResMLP transition G_{phi,v}: R^k -> R^k with exact analytic Lipschitz bound."""

    def __init__(self, k: int, hidden: int) -> None:
        super().__init__()
        self.skip = nn.utils.parametrizations.spectral_norm(nn.Linear(k, k, bias=False), n_power_iterations=1)
        self.fc1 = nn.utils.parametrizations.spectral_norm(nn.Linear(k, hidden, bias=True), n_power_iterations=1)
        self.fc2 = nn.utils.parametrizations.spectral_norm(nn.Linear(hidden, k, bias=True), n_power_iterations=1)
        self.alpha_logit = nn.Parameter(torch.tensor(0.5))
        self.log_gain = nn.Parameter(torch.tensor(0.0))

    def _scales(self) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.sigmoid(self.alpha_logit)
        gain = F.softplus(self.log_gain + math.log(math.e - 1.0))  # ~1.0 at init
        return alpha, gain

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        alpha, gain = self._scales()
        # Divide nonlinear branch by L_SILU_EXACT so convex combination has ~1.0 base Lipschitz
        nl = self.fc2(F.silu(self.fc1(z))) / L_SILU_EXACT
        return gain * (alpha * self.skip(z) + (1.0 - alpha) * nl)

    @torch.no_grad()
    def exact_sn_lipschitz(self) -> float:
        alpha, gain = self._scales()
        a = float(alpha.item())
        g = float(gain.item())
        s_skip = float(torch.linalg.svdvals(self.skip.weight.detach().double())[0].item())
        s_1 = float(torch.linalg.svdvals(self.fc1.weight.detach().double())[0].item())
        s_2 = float(torch.linalg.svdvals(self.fc2.weight.detach().double())[0].item())
        return g * (a * s_skip + (1.0 - a) * s_2 * s_1)

    @torch.no_grad()
    def exact_jacobian_f64(self, z_f64: torch.Tensor) -> torch.Tensor:
        """Exact analytic Jacobian DG(z) in float64: (B, k, k)."""
        alpha, gain = self._scales()
        a = float(alpha.item())
        g = float(gain.item())
        W_skip = self.skip.weight.detach().double()
        W1 = self.fc1.weight.detach().double()
        b1 = self.fc1.bias.detach().double()
        W2 = self.fc2.weight.detach().double()
        pre = z_f64 @ W1.T + b1[None, :]
        ds = silu_derivative(pre)
        J_nl = torch.einsum("kh,bh,hi->bki", W2, ds, W1) / L_SILU_EXACT
        return g * (a * W_skip[None, :, :] + (1.0 - a) * J_nl)


class MLPDecoder(nn.Module):
    def __init__(self, k: int, r_c: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(k, hidden),
            nn.SiLU(),
            nn.Linear(hidden, r_c),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MLPSemiSNModel(nn.Module):
    def __init__(self, V: int, r_c: int, k: int) -> None:
        super().__init__()
        h_obs = 128 if r_c >= 64 else 64
        h_g = 64 if k >= 16 else 32
        self.V = V
        self.r_c = r_c
        self.k = k
        self.P = nn.ModuleList([ResMLPObserver(r_c, k, h_obs) for _ in range(V)])
        self.G = nn.ModuleList([SNMLPTransition(k, h_g) for _ in range(V - 1)])
        self.D = nn.ModuleList([MLPDecoder(k, r_c, h_obs) for _ in range(V)])


def vicreg_var_cov_loss(Z: torch.Tensor) -> torch.Tensor:
    """Anti-collapse variance floor >= 1.0 + off-diagonal decorrelation + zero-mean centering."""
    B, k = Z.shape
    mean = Z.mean(dim=0)
    Zc = Z - mean[None, :]
    std = torch.sqrt(Zc.var(dim=0, unbiased=False) + 1e-4)
    # Strong VICReg variance hinge (25x weight inside L_var/cov so 0.1 * L_var/cov enforces std >= 1 against L_comm)
    var_loss = 25.0 * torch.mean(F.relu(1.0 - std) ** 2)
    cov = (Zc.T @ Zc) / max(float(B - 1), 1.0)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / float(k)
    mean_loss = torch.mean(mean ** 2)
    return var_loss + cov_loss + mean_loss


def _batched_sn_weights(
    W: torch.Tensor, u: torch.Tensor, n_iter: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized spectral normalization on W of shape (B, out, in) and u of shape (B, out, 1)."""
    with torch.no_grad():
        u_cur = u
        for _ in range(n_iter):
            v = F.normalize(torch.bmm(W.transpose(1, 2), u_cur), dim=1, eps=1e-12)
            u_cur = F.normalize(torch.bmm(W, v), dim=1, eps=1e-12)
        u.copy_(u_cur)
    # Differentiable Rayleigh quotient sigma = u^T W v
    v_det = F.normalize(torch.bmm(W.detach().transpose(1, 2), u), dim=1, eps=1e-12)
    sigma = torch.bmm(u.transpose(1, 2), torch.bmm(W, v_det)).clamp(min=1e-6)  # (B, 1, 1)
    return W / sigma, sigma


def vicreg_var_cov_loss_batched(Z: torch.Tensor) -> torch.Tensor:
    """Vectorized full-rank anti-collapse loss on Z (S, V, N, k): variance floor >= 1 + strong Cov(Z) ~= I_k."""
    S, V, N, k = Z.shape
    mean = Z.mean(dim=2, keepdim=True)  # (S, V, 1, k)
    Zc = Z - mean
    std = torch.sqrt(Zc.var(dim=2, unbiased=False) + 1e-4)  # (S, V, k)
    var_loss = 25.0 * (F.relu(1.0 - std) ** 2).mean(dim=2)  # (S, V)
    Zc_flat = Zc.reshape(S * V, N, k)
    cov = torch.bmm(Zc_flat.transpose(1, 2), Zc_flat) / max(float(N - 1), 1.0)  # (S*V, k, k)
    eye = torch.eye(k, device=Z.device, dtype=Z.dtype).unsqueeze(0)
    # Full covariance-identity Frobenius penalty prevents both variance collapse and rank-1 collinear collapse
    cov_loss = 15.0 * ((cov - eye) ** 2).sum(dim=(1, 2)).reshape(S, V) / float(k)
    mean_loss = 5.0 * (mean.squeeze(2) ** 2).mean(dim=2)  # (S, V)
    return (var_loss + cov_loss + mean_loss).mean(dim=1)  # (S,)


def train_and_eval_mlp_semi_sn(
    chart: dict[str, Any],
    metrics: dict[str, Any],
    nl_dyn: dict[str, Any],
    k: int,
    seeds: list[int],
    device: torch.device,
    epochs: int = 250,
) -> dict[str, Any]:
    """Train all seeds of GPU MLP-Semi-SN simultaneously via batched bmm, then run exact float64 audit per seed."""
    X_fit_np = chart["splits"]["train_fit"]["X"]
    N_fit, V, r_c = X_fit_np.shape
    T = V - 1
    S = len(seeds)
    h_obs = 128 if r_c >= 64 else 64
    h_g = 64 if k >= 16 else 32

    X_fit_t = torch.from_numpy(X_fit_np).to(device=device, dtype=torch.float32)  # (N_fit, V, r_c)
    x_norm_sq = torch.clamp((X_fit_t ** 2).sum(dim=2).mean(dim=0), min=1e-6)  # (V,)
    has_cal = "train_cal" in chart["splits"]
    X_cal_t = (
        torch.from_numpy(chart["splits"]["train_cal"]["X"]).to(device=device, dtype=torch.float32)
        if has_cal
        else None
    )
    y_fit = chart["splits"]["train_fit"]["y_ok"]

    # Build independent seed-seeded initial models and stack into batched tensors (S, V, ...) / (S, T, ...)
    init_models = []
    for seed in seeds:
        set_all_seeds(seed)
        init_models.append(MLPSemiSNModel(V=V, r_c=r_c, k=k).to(device))

    P_Wskip = nn.Parameter(torch.stack([torch.stack([m.P[v].skip.weight.detach() for v in range(V)]) for m in init_models]))
    P_bskip = nn.Parameter(torch.stack([torch.stack([m.P[v].skip.bias.detach() for v in range(V)]) for m in init_models]).unsqueeze(2))
    P_W1 = nn.Parameter(torch.stack([torch.stack([m.P[v].fc1.weight.detach() for v in range(V)]) for m in init_models]))
    P_b1 = nn.Parameter(torch.stack([torch.stack([m.P[v].fc1.bias.detach() for v in range(V)]) for m in init_models]).unsqueeze(2))
    P_W2 = nn.Parameter(torch.stack([torch.stack([m.P[v].fc2.weight.detach() for v in range(V)]) for m in init_models]))
    P_b2 = nn.Parameter(torch.stack([torch.stack([m.P[v].fc2.bias.detach() for v in range(V)]) for m in init_models]).unsqueeze(2))

    D_W1 = nn.Parameter(torch.stack([torch.stack([m.D[v].net[0].weight.detach() for v in range(V)]) for m in init_models]))
    D_b1 = nn.Parameter(torch.stack([torch.stack([m.D[v].net[0].bias.detach() for v in range(V)]) for m in init_models]).unsqueeze(2))
    D_W2 = nn.Parameter(torch.stack([torch.stack([m.D[v].net[2].weight.detach() for v in range(V)]) for m in init_models]))
    D_b2 = nn.Parameter(torch.stack([torch.stack([m.D[v].net[2].bias.detach() for v in range(V)]) for m in init_models]).unsqueeze(2))

    G_Wskip = nn.Parameter(torch.stack([torch.stack([m.G[v].skip.parametrizations.weight.original.detach() for v in range(T)]) for m in init_models]))
    G_W1 = nn.Parameter(torch.stack([torch.stack([m.G[v].fc1.parametrizations.weight.original.detach() for v in range(T)]) for m in init_models]))
    G_b1 = nn.Parameter(torch.stack([torch.stack([m.G[v].fc1.bias.detach() for v in range(T)]) for m in init_models]).unsqueeze(2))
    G_W2 = nn.Parameter(torch.stack([torch.stack([m.G[v].fc2.parametrizations.weight.original.detach() for v in range(T)]) for m in init_models]))
    G_b2 = nn.Parameter(torch.stack([torch.stack([m.G[v].fc2.bias.detach() for v in range(T)]) for m in init_models]).unsqueeze(2))
    G_alpha = nn.Parameter(torch.full((S, T, 1, 1), 0.5, device=device))
    G_lgain = nn.Parameter(torch.zeros((S, T, 1, 1), device=device))

    # Power-iteration left singular vectors u for batched SN (S*T, out, 1)
    set_all_seeds(seeds[0])
    u_skip = F.normalize(torch.randn(S * T, k, 1, device=device), dim=1)
    u_1 = F.normalize(torch.randn(S * T, h_g, 1, device=device), dim=1)
    u_2 = F.normalize(torch.randn(S * T, k, 1, device=device), dim=1)

    all_params = [
        P_Wskip, P_bskip, P_W1, P_b1, P_W2, P_b2,
        D_W1, D_b1, D_W2, D_b2,
        G_Wskip, G_W1, G_b1, G_W2, G_b2, G_alpha, G_lgain,
    ]
    opt = torch.optim.AdamW(all_params, lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    # Pre-shape X_fit for (S*V, N_fit, r_c)
    X_sv = X_fit_t.permute(1, 0, 2).unsqueeze(0).expand(S, V, N_fit, r_c).reshape(S * V, N_fit, r_c).contiguous()
    x_norm_sv = x_norm_sq.view(1, V)

    for _ep in range(epochs):
        opt.zero_grad(set_to_none=True)

        # 1. Observer P across all S seeds and V visits in 3 batched matmuls
        P_h = F.silu(torch.bmm(X_sv, P_W1.reshape(S * V, h_obs, r_c).transpose(1, 2)) + P_b1.reshape(S * V, 1, h_obs))
        Z_sv = (
            torch.bmm(X_sv, P_Wskip.reshape(S * V, k, r_c).transpose(1, 2))
            + P_bskip.reshape(S * V, 1, k)
            + torch.bmm(P_h, P_W2.reshape(S * V, k, h_obs).transpose(1, 2))
            + P_b2.reshape(S * V, 1, k)
        )
        Z = Z_sv.reshape(S, V, N_fit, k)

        # 2. Vectorized spectral normalization of all S*T G matrices once per epoch
        Ws_sn, _ = _batched_sn_weights(G_Wskip.reshape(S * T, k, k), u_skip, n_iter=1)
        W1_sn, _ = _batched_sn_weights(G_W1.reshape(S * T, h_g, k), u_1, n_iter=1)
        W2_sn, _ = _batched_sn_weights(G_W2.reshape(S * T, k, h_g), u_2, n_iter=1)
        alpha = torch.sigmoid(G_alpha)  # (S, T, 1, 1)
        gain = F.softplus(G_lgain + math.log(math.e - 1.0))  # (S, T, 1, 1)

        # 3. One-step commutator L_comm across all S*T steps simultaneously
        Z_in = Z[:, :-1, :, :].reshape(S * T, N_fit, k)
        g_h = F.silu(torch.bmm(Z_in, W1_sn.transpose(1, 2)) + G_b1.reshape(S * T, 1, h_g))
        g_nl = (torch.bmm(g_h, W2_sn.transpose(1, 2)) + G_b2.reshape(S * T, 1, k)) / L_SILU_EXACT
        g_sk = torch.bmm(Z_in, Ws_sn.transpose(1, 2))
        a_st = alpha.reshape(S * T, 1, 1)
        g_st = gain.reshape(S * T, 1, 1)
        Z_pred_comm = (g_st * (a_st * g_sk + (1.0 - a_st) * g_nl)).reshape(S, T, N_fit, k)
        l_comm_s = ((Z_pred_comm - Z[:, 1:, :, :]) ** 2).mean(dim=(1, 2, 3))  # (S,)

        # 4. Multi-step rollout L_tele batched across S seeds (T tiny steps)
        Ws_4 = Ws_sn.reshape(S, T, k, k)
        W1_4 = W1_sn.reshape(S, T, h_g, k)
        W2_4 = W2_sn.reshape(S, T, k, h_g)
        z_roll = Z[:, 0, :, :]  # (S, N_fit, k)
        l_tele_acc = torch.zeros(S, device=device)
        for v in range(T):
            gh_r = F.silu(torch.bmm(z_roll, W1_4[:, v].transpose(1, 2)) + G_b1[:, v])
            gnl_r = (torch.bmm(gh_r, W2_4[:, v].transpose(1, 2)) + G_b2[:, v]) / L_SILU_EXACT
            gsk_r = torch.bmm(z_roll, Ws_4[:, v].transpose(1, 2))
            z_roll = gain[:, v] * (alpha[:, v] * gsk_r + (1.0 - alpha[:, v]) * gnl_r)
            l_tele_acc = l_tele_acc + ((z_roll - Z[:, v + 1, :, :]) ** 2).mean(dim=(1, 2))
        l_tele_s = l_tele_acc / float(T)

        # 5. Decoder L_rec across all S*V simultaneously
        D_h = F.silu(torch.bmm(Z_sv, D_W1.reshape(S * V, h_obs, k).transpose(1, 2)) + D_b1.reshape(S * V, 1, h_obs))
        X_hat_sv = torch.bmm(D_h, D_W2.reshape(S * V, r_c, h_obs).transpose(1, 2)) + D_b2.reshape(S * V, 1, r_c)
        rec_mse_sv = ((X_hat_sv - X_sv) ** 2).sum(dim=2).mean(dim=1).reshape(S, V) / x_norm_sv
        l_rec_s = rec_mse_sv.mean(dim=1)  # (S,)

        # 6. Anti-collapse VICReg L_var/cov
        l_vc_s = vicreg_var_cov_loss_batched(Z)  # (S,)

        # Sum across seeds so per-seed gradients are strictly decoupled
        loss = (l_comm_s + 0.5 * l_tele_s + 0.5 * l_rec_s + 0.1 * l_vc_s).sum()
        loss.backward()

        # Per-seed gradient norm clipping at 5.0
        with torch.no_grad():
            sq_norm = torch.zeros(S, device=device)
            for p in all_params:
                if p.grad is not None:
                    sq_norm += p.grad.reshape(S, -1).pow(2).sum(dim=1)
            gscale = torch.clamp(5.0 / (sq_norm.sqrt() + 1e-8), max=1.0)
            for p in all_params:
                if p.grad is not None:
                    p.grad.mul_(gscale.view([S] + [1] * (p.ndim - 1)))
        opt.step()
        sched.step()

    # Final exact normalized weights using converged u vectors (then exact float64 SVD for L_sn!)
    with torch.no_grad():
        Ws_final, _ = _batched_sn_weights(G_Wskip.detach().reshape(S * T, k, k), u_skip, n_iter=5)
        W1_final, _ = _batched_sn_weights(G_W1.detach().reshape(S * T, h_g, k), u_1, n_iter=5)
        W2_final, _ = _batched_sn_weights(G_W2.detach().reshape(S * T, k, h_g), u_2, n_iter=5)
        Ws_final = Ws_final.reshape(S, T, k, k)
        W1_final = W1_final.reshape(S, T, h_g, k)
        W2_final = W2_final.reshape(S, T, k, h_g)

    # Unpack trained weights cleanly into per-seed eval modules so exact float64 evaluation is unchanged
    seed_runs: list[dict[str, Any]] = []
    first_seed_traj_arrays: dict[str, dict[str, np.ndarray]] = {}
    first_seed_cal_delta_median: float | None = None

    for s_idx, seed in enumerate(seeds):
        model = init_models[s_idx]
        with torch.no_grad():
            for v in range(V):
                model.P[v].skip.weight.copy_(P_Wskip[s_idx, v])
                model.P[v].skip.bias.copy_(P_bskip[s_idx, v, 0])
                model.P[v].fc1.weight.copy_(P_W1[s_idx, v])
                model.P[v].fc1.bias.copy_(P_b1[s_idx, v, 0])
                model.P[v].fc2.weight.copy_(P_W2[s_idx, v])
                model.P[v].fc2.bias.copy_(P_b2[s_idx, v, 0])
                model.D[v].net[0].weight.copy_(D_W1[s_idx, v])
                model.D[v].net[0].bias.copy_(D_b1[s_idx, v, 0])
                model.D[v].net[2].weight.copy_(D_W2[s_idx, v])
                model.D[v].net[2].bias.copy_(D_b2[s_idx, v, 0])
            for v in range(T):
                # Remove parametrization and install exact realized SN weights for deterministic float64 eval
                torch.nn.utils.parametrize.remove_parametrizations(model.G[v].skip, "weight", leave_parametrized=False)
                torch.nn.utils.parametrize.remove_parametrizations(model.G[v].fc1, "weight", leave_parametrized=False)
                torch.nn.utils.parametrize.remove_parametrizations(model.G[v].fc2, "weight", leave_parametrized=False)
                model.G[v].skip.weight.copy_(Ws_final[s_idx, v])
                model.G[v].fc1.weight.copy_(W1_final[s_idx, v])
                model.G[v].fc1.bias.copy_(G_b1[s_idx, v, 0])
                model.G[v].fc2.weight.copy_(W2_final[s_idx, v])
                model.G[v].fc2.bias.copy_(G_b2[s_idx, v, 0])
                model.G[v].alpha_logit.copy_(G_alpha[s_idx, v].squeeze())
                model.G[v].log_gain.copy_(G_lgain[s_idx, v].squeeze())
        model.eval()

        # Verify analytic Jacobian of G_0 against finite differences (first seed only)
        if s_idx == 0:
            with torch.no_grad():
                z0_chk = model.P[0](X_fit_t[:4, 0, :]).double()
                JG = model.G[0].exact_jacobian_f64(z0_chk)
                eps = 1e-4
                vd = torch.randn(4, k, device=device, dtype=torch.float64)
                vd = vd / vd.norm(dim=1, keepdim=True)

                def _g64(m: SNMLPTransition, z: torch.Tensor) -> torch.Tensor:
                    a, g = m._scales()
                    a_f, g_f = float(a.item()), float(g.item())
                    ws = m.skip.weight.detach().double()
                    w1 = m.fc1.weight.detach().double()
                    b1 = m.fc1.bias.detach().double()
                    w2 = m.fc2.weight.detach().double()
                    b2 = m.fc2.bias.detach().double()
                    nl = (F.silu(z @ w1.T + b1) @ w2.T + b2) / L_SILU_EXACT
                    return g_f * (a_f * (z @ ws.T) + (1.0 - a_f) * nl)

                fd = (_g64(model.G[0], z0_chk + eps * vd) - _g64(model.G[0], z0_chk - eps * vd)) / (2.0 * eps)
                jvp = torch.einsum("bki,bi->bk", JG, vd)
                g_err = float((fd - jvp).abs().max().item())
                assert g_err < 1e-4, f"SNMLPTransition analytic Jacobian mismatch: {g_err}"

        # Exact analytic SN Lipschitz constants
        L_sn = [model.G[v].exact_sn_lipschitz() for v in range(V - 1)]
        tail_sn = np.ones(V - 1, dtype=np.float64)
        for v in range(V - 2, -1, -1):
            tail_sn[v] = 1.0 if v == V - 2 else tail_sn[v + 1] * L_sn[v + 1]

        # Calibration defect median (for CE-W audit)
        with torch.no_grad():
            X_c = X_cal_t if (has_cal and X_cal_t is not None) else X_fit_t
            Zc = [model.P[v](X_c[:, v, :]).double() for v in range(V)]
            d_cal = np.stack(
                [torch.linalg.norm(Zc[v + 1] - model.G[v](Zc[v].float()).double(), dim=1).cpu().numpy() for v in range(V - 1)],
                axis=1,
            )
            cal_delta_median = float(np.median(d_cal.mean(axis=1)))
            Z_fit_last_np = model.P[V - 1](X_fit_t[:, V - 1, :]).cpu().numpy().astype(np.float64)

        if s_idx == 0:
            first_seed_cal_delta_median = cal_delta_median

        # Evaluate across dev splits
        dev_out: dict[str, Any] = {}
        for sp in ("dev", "dev_seen", "dev_unseen"):
            if sp not in chart["splits"]:
                continue
            X_sp_np = chart["splits"][sp]["X"]
            X_sp_t = torch.from_numpy(X_sp_np).to(device=device, dtype=torch.float32)
            X_sp_f64 = X_sp_t.double()
            mask_nv = metrics["dev_support"][sp]["mask_nv"]
            step_supp = mask_nv[:, :-1] & mask_nv[:, 1:]
            traj_supp = mask_nv.all(axis=1)

            with torch.no_grad():
                Zs_f32 = [model.P[v](X_sp_t[:, v, :]) for v in range(V)]
                Zs_f64 = [z.double() for z in Zs_f32]

                # Rollout first so we can sample empirical local Jacobian along both true & rolled-out states
                z_roll_hist = [Zs_f64[0]]
                z_roll = Zs_f32[0]
                for v in range(V - 1):
                    z_roll = model.G[v](z_roll)
                    z_roll_hist.append(z_roll.double())
                e_V_vec = torch.linalg.norm(Zs_f64[V - 1] - z_roll_hist[V - 1], dim=1).cpu().numpy()

                # One-step defects & empirical local Jacobian max spectral norm on true, rolled-out & midpoint states
                d_real = np.zeros((X_sp_np.shape[0], V - 1), dtype=np.float64)
                L_emp = []
                for v in range(V - 1):
                    z_pred = model.G[v](Zs_f32[v]).double()
                    d_real[:, v] = torch.linalg.norm(Zs_f64[v + 1] - z_pred, dim=1).cpu().numpy()
                    z_mid = 0.5 * (Zs_f64[v] + z_roll_hist[v])
                    z_eval_pts = torch.cat([Zs_f64[v], z_roll_hist[v], z_mid], dim=0)
                    JG_dev_np = model.G[v].exact_jacobian_f64(z_eval_pts).cpu().numpy()
                    smax = np.linalg.svd(JG_dev_np, compute_uv=False)[:, 0]
                    L_emp.append(float(smax.max()))

                # Verify exact SN bound >= empirical local Jacobian
                for v in range(V - 1):
                    assert L_emp[v] <= L_sn[v] + 1e-6, f"L_emp {L_emp[v]} exceeded L_sn {L_sn[v]}"

                tail_emp = np.ones(V - 1, dtype=np.float64)
                for v in range(V - 2, -1, -1):
                    tail_emp[v] = 1.0 if v == V - 2 else tail_emp[v + 1] * L_emp[v + 1]

                TC_sn_vec = d_real @ tail_sn
                TC_emp_vec = d_real @ tail_emp

                # Decoder reconstruction R^2
                rec_r2s = []
                for v in range(V):
                    xh = model.D[v](Zs_f32[v]).double()
                    y = X_sp_f64[:, v, :]
                    ss_res = float(((y - xh) ** 2).sum().item())
                    ss_tot = float(((y - y.mean(dim=0, keepdim=True)) ** 2).sum().item())
                    rec_r2s.append(1.0 - ss_res / max(ss_tot, 1e-12))

                # Anti-collapse diagnostics on terminal observer Z_{V-1}
                zV = Zs_f64[V - 1]
                zV_c = zV - zV.mean(dim=0, keepdim=True)
                z_stds = torch.sqrt(zV_c.var(dim=0, unbiased=False) + 1e-12)
                cov_z = (zV_c.T @ zV_c) / max(float(zV.shape[0] - 1), 1.0)
                ez = torch.clamp(torch.linalg.eigvalsh(cov_z), min=0.0)
                eff_rank = float((ez.sum() ** 2 / (ez.pow(2).sum() + 1e-12)).item())
                rms_zV = float(torch.sqrt((zV ** 2).sum(dim=1).mean()).item())

                # Nonlinear tangent ker-chain leakage on dev samples (compute Jacobians on GPU, batched float64 SVD on CPU LAPACK)
                ker_nl_rel_steps = []
                ker_nl_raw_steps = []
                for v in range(V - 1):
                    JP_v = model.P[v].exact_jacobian_f64(X_sp_f64[:, v, :])  # (N, k, r_c)
                    JP_next = model.P[v + 1].exact_jacobian_f64(X_sp_f64[:, v + 1, :])  # (N, k, r_c)
                    JF_v = nl_dyn["modules"][v].exact_jacobian_f64(X_sp_f64[:, v, :])  # (N, r_c, r_c)
                    M_comp_np = torch.bmm(JP_next, JF_v).cpu().numpy()  # (N, k, r_c)
                    JP_v_np = JP_v.cpu().numpy()
                    JP_next_np = JP_next.cpu().numpy()
                    JF_v_np = JF_v.cpu().numpy()
                    _, _, Vh = np.linalg.svd(JP_v_np, full_matrices=True)
                    N_v = np.swapaxes(Vh[:, k:, :], 1, 2)  # (N, r_c, r_c - k)
                    M_ker_np = np.matmul(M_comp_np, N_v)  # (N, k, r_c - k)
                    s_ker = np.linalg.svd(M_ker_np, compute_uv=False)[:, 0]
                    s_comp = np.linalg.svd(M_comp_np, compute_uv=False)[:, 0]
                    s_jp = np.linalg.svd(JP_next_np, compute_uv=False)[:, 0]
                    s_jf = np.linalg.svd(JF_v_np, compute_uv=False)[:, 0]
                    ker_nl_rel_steps.append(float(np.mean(s_ker / (s_comp + 1e-12))))
                    ker_nl_raw_steps.append(float(np.mean(s_ker / (s_jp * s_jf + 1e-12))))

                # Optional nb43 decoded readout correlation
                lm_dec_corr = None
                if "readout_tf_dir_eff" in chart and sp == "dev":
                    w_eff_c = torch.from_numpy(chart["U_c"] @ chart["readout_tf_dir_eff"]).to(
                        device=device, dtype=torch.float64
                    )
                    xh_last = model.D[V - 1](Zs_f32[V - 1]).double()
                    s_true = (X_sp_f64[:, V - 1, :] @ w_eff_c).cpu().numpy()
                    s_dec = (xh_last @ w_eff_c).cpu().numpy()
                    lm_dec_corr = float(np.corrcoef(s_true, s_dec)[0, 1]) if np.std(s_dec) > 1e-12 else 0.0

                Z_sp_last_np = Zs_f64[V - 1].cpu().numpy()

            probe = eval_binary_probe(Z_fit_last_np, y_fit, Z_sp_last_np, chart["splits"][sp]["y_ok"], seed=seed)

            delta_mean_supp = []
            delta_q95_supp = []
            delta_max_supp = []
            for v in range(V - 1):
                sm = step_supp[:, v]
                vals_s = d_real[sm, v] if sm.any() else d_real[:, v]
                delta_mean_supp.append(float(np.mean(vals_s)))
                delta_q95_supp.append(float(np.quantile(vals_s, 0.95)))
                delta_max_supp.append(float(np.max(vals_s)))

            eV_mean = float(np.mean(e_V_vec))
            tc_sn_mean = float(np.mean(TC_sn_vec))
            tc_emp_mean = float(np.mean(TC_emp_vec))
            eV_supp_mean = float(np.mean(e_V_vec[traj_supp])) if traj_supp.any() else eV_mean
            tc_sn_supp_mean = float(np.mean(TC_sn_vec[traj_supp])) if traj_supp.any() else tc_sn_mean
            tc_emp_supp_mean = float(np.mean(TC_emp_vec[traj_supp])) if traj_supp.any() else tc_emp_mean

            dev_out[sp] = {
                "L_sn_per_step": L_sn,
                "L_emp_per_step": L_emp,
                "L_sn_max": float(np.max(L_sn)),
                "L_emp_max": float(np.max(L_emp)),
                "delta_mean_supported": float(np.mean(delta_mean_supp)),
                "delta_q95_max_step_supported": float(np.max(delta_q95_supp)),
                "delta_max_supported": float(np.max(delta_max_supp)),
                "delta_mean_all": float(np.mean(d_real)),
                "delta_rel_rms_all": float(np.mean(d_real) / max(rms_zV, 1e-12)),
                "e_V_mean_all": eV_mean,
                "e_V_rel_rms_all": float(eV_mean / max(rms_zV, 1e-12)),
                "TC_sn_mean_all": tc_sn_mean,
                "TC_emp_mean_all": tc_emp_mean,
                "slack_sn_mean_all": float(tc_sn_mean / max(eV_mean, 1e-9)),
                "slack_emp_mean_all": float(tc_emp_mean / max(eV_mean, 1e-9)),
                "e_V_mean_supported": eV_supp_mean,
                "TC_sn_mean_supported": tc_sn_supp_mean,
                "TC_emp_mean_supported": tc_emp_supp_mean,
                "sn_bound_holds_fraction": float(np.mean(e_V_vec <= TC_sn_vec + 1e-6)),
                "emp_bound_holds_fraction": float(np.mean(e_V_vec <= TC_emp_vec + 1e-6)),
                "decoder_r2_mean": float(np.mean(rec_r2s)),
                "decoder_r2_last": float(rec_r2s[-1]),
                "tangent_ker_chain_rel_mean": float(np.mean(ker_nl_rel_steps)),
                "tangent_ker_chain_rel_per_step": ker_nl_rel_steps,
                "tangent_ker_chain_raw_mean": float(np.mean(ker_nl_raw_steps)),
                "zV_std_min": float(z_stds.min().item()),
                "zV_std_mean": float(z_stds.mean().item()),
                "zV_rms_norm": rms_zV,
                "zV_effective_rank": eff_rank,
                "dev_linear_probe": probe,
                "decoded_readout_corr_dev": lm_dec_corr,
            }

            if s_idx == 0:
                first_seed_traj_arrays[sp] = {
                    "d_mean": d_real.mean(axis=1),
                    "e_V": e_V_vec,
                    "TC_sn": TC_sn_vec,
                    "TC_emp": TC_emp_vec,
                }

        seed_runs.append({"seed": seed, "cal_delta_median": cal_delta_median, "dev_splits": dev_out})
        del model
    del init_models, all_params, opt, sched
    torch.cuda.empty_cache()

    # Aggregate 3-seed means & stds per dev split
    agg: dict[str, Any] = {}
    metric_keys = [
        "L_sn_max",
        "L_emp_max",
        "delta_mean_supported",
        "delta_q95_max_step_supported",
        "delta_max_supported",
        "delta_mean_all",
        "delta_rel_rms_all",
        "e_V_mean_all",
        "e_V_rel_rms_all",
        "TC_sn_mean_all",
        "TC_emp_mean_all",
        "slack_sn_mean_all",
        "slack_emp_mean_all",
        "sn_bound_holds_fraction",
        "emp_bound_holds_fraction",
        "decoder_r2_mean",
        "decoder_r2_last",
        "tangent_ker_chain_rel_mean",
        "tangent_ker_chain_raw_mean",
        "zV_std_min",
        "zV_std_mean",
        "zV_rms_norm",
        "zV_effective_rank",
    ]
    for sp in ("dev", "dev_seen", "dev_unseen"):
        if sp not in chart["splits"]:
            continue
        sp_agg: dict[str, Any] = {}
        for mk in metric_keys:
            vals = [r["dev_splits"][sp][mk] for r in seed_runs]
            sp_agg[mk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        aurocs = [r["dev_splits"][sp]["dev_linear_probe"]["auroc"] for r in seed_runs]
        om_briers = [r["dev_splits"][sp]["dev_linear_probe"]["one_minus_brier"] for r in seed_runs]
        sp_agg["dev_probe_auroc"] = {
            "mean": float(np.mean(aurocs)) if all(a is not None for a in aurocs) else None,
            "std": float(np.std(aurocs)) if all(a is not None for a in aurocs) else None,
        }
        sp_agg["dev_probe_one_minus_brier"] = {
            "mean": float(np.mean(om_briers)) if all(b is not None for b in om_briers) else None,
            "std": float(np.std(om_briers)) if all(b is not None for b in om_briers) else None,
        }
        if seed_runs[0]["dev_splits"][sp]["decoded_readout_corr_dev"] is not None:
            cs = [r["dev_splits"][sp]["decoded_readout_corr_dev"] for r in seed_runs]
            sp_agg["decoded_readout_corr_dev"] = {"mean": float(np.mean(cs)), "std": float(np.std(cs))}
        agg[sp] = sp_agg

    return {
        "k": k,
        "epochs": epochs,
        "seeds": seeds,
        "aggregate_over_seeds": agg,
        "per_seed": seed_runs,
        "_seed0_cal_delta_median": first_seed_cal_delta_median,
        "_seed0_traj_arrays": first_seed_traj_arrays,
    }


# ---------------------------------------------------------------------------
# R2 & R3: Local Jacobian Eigenmodes & Real-LLM CE-W Wrong-Answer Attractor
# ---------------------------------------------------------------------------
def bin_eigenvalues(eigvals: np.ndarray) -> dict[str, Any]:
    """Bin exact float64 complex eigenvalues lambda = r e^{i theta} into prompt categories."""
    ev = np.asarray(eigvals, dtype=np.complex128).ravel()
    r = np.abs(ev)
    sin_abs = np.abs(np.imag(ev)) / np.maximum(r, 1e-15)
    n = max(int(ev.size), 1)

    inward_spiral = (r < 0.95) & (sin_abs > 1e-3)
    slow_inward_spiral = (r >= 0.95) & (r < 1.0) & (sin_abs > 1e-3)
    real_contracting = (r < 1.0) & (sin_abs <= 1e-3)
    neutral_prompt_band = np.abs(r - 1.0) <= 0.05  # [0.95, 1.05] (note: [0.95,1.0) overlaps slow_inward/real_contracting)
    neutral_ge1_band = (r >= 1.0) & (r <= 1.05)  # disjoint complement to r < 1 and r > 1.05
    outward = r > 1.05

    return {
        "n_modes": int(ev.size),
        "r_max": float(np.max(r)),
        "r_median": float(np.median(r)),
        "r_mean": float(np.mean(r)),
        "frac_inward_spiral_r_lt_0p95": float(inward_spiral.sum() / n),
        "frac_slow_inward_spiral_0p95_to_1": float(slow_inward_spiral.sum() / n),
        "frac_real_contracting_r_lt_1": float(real_contracting.sum() / n),
        "frac_neutral_abs_r_minus_1_le_0p05": float(neutral_prompt_band.sum() / n),
        "frac_neutral_1_to_1p05_disjoint": float(neutral_ge1_band.sum() / n),
        "frac_outward_r_gt_1p05": float(outward.sum() / n),
        "frac_total_contracting_r_lt_1": float((r < 1.0).sum() / n),
        "frac_complex_oscillatory": float((sin_abs > 1e-3).sum() / n),
    }


def compute_holonomy(F_list: list[np.ndarray]) -> np.ndarray:
    H = np.eye(F_list[0].shape[0], dtype=np.float64)
    for F_v in F_list:
        H = F_v @ H
    return H


def run_r2_r3_eigenmodes_and_cew(
    chart: dict[str, Any],
    lin_dyn: dict[str, Any],
    lin_semi: dict[str, Any],
    nl_dyn: dict[str, Any] | None,
    mlp_semi: dict[str, Any] | None,
    device: torch.device,
    run_per_sample_nl_jac: bool = False,
) -> dict[str, Any]:
    """Run exact float64 eigenmode audit (R2) and Real-LLM CE-W wrong-answer attractor audit (R3)."""
    F_list = lin_dyn["F"]
    V = chart["V"]
    per_visit_eigs = []
    all_step_eigs = []
    for v, F_v in enumerate(F_list):
        ev = np.linalg.eigvals(F_v.astype(np.float64))
        all_step_eigs.append(ev)
        per_visit_eigs.append({"step": v, **bin_eigenvalues(ev)})

    H_full = compute_holonomy(F_list)
    ev_H_full = np.linalg.eigvals(H_full)
    r2_out: dict[str, Any] = {
        "linear_step_jacobians_pooled": bin_eigenvalues(np.concatenate(all_step_eigs)),
        "linear_step_jacobians_per_step": per_visit_eigs if V <= 10 else per_visit_eigs[:3] + per_visit_eigs[-3:],
        "linear_full_holonomy": bin_eigenvalues(ev_H_full),
    }

    # Pass-wise holonomies for 2-pass banks
    if chart["bank_id"] == "nb43" and V == 6:
        H_p0 = compute_holonomy(F_list[:2])
        H_p1 = compute_holonomy(F_list[3:5])
        r2_out["linear_pass0_holonomy_v0_to_v2"] = bin_eigenvalues(np.linalg.eigvals(H_p0))
        r2_out["linear_pass1_holonomy_v3_to_v5"] = bin_eigenvalues(np.linalg.eigvals(H_p1))
    elif chart["bank_id"] == "nb43_44v_full44" and V == 44:
        H_p0 = compute_holonomy(F_list[:21])
        H_p1 = compute_holonomy(F_list[22:43])
        r2_out["linear_pass0_holonomy_v0_to_v21"] = bin_eigenvalues(np.linalg.eigvals(H_p0))
        r2_out["linear_pass1_holonomy_v22_to_v43"] = bin_eigenvalues(np.linalg.eigvals(H_p1))

    # Per-sample local Jacobian of F_{psi,v} on dev (for nb43, inky, nb43_44v_macro8)
    per_sample_r_max_hol: np.ndarray | None = None
    per_sample_r_max_step_mean: np.ndarray | None = None
    per_sample_r_max_step_max: np.ndarray | None = None

    if run_per_sample_nl_jac and nl_dyn is not None and "dev" in chart["splits"]:
        X_dev_f64 = torch.from_numpy(chart["splits"]["dev"]["X"]).to(device=device, dtype=torch.float64)
        N_dev = X_dev_f64.shape[0]
        r_c = chart["r_c"]
        H_sample = torch.eye(r_c, device=device, dtype=torch.float64).unsqueeze(0).expand(N_dev, r_c, r_c).clone()
        step_r_max_mat = np.zeros((N_dev, V - 1), dtype=np.float64)
        nl_step_eigs_all = []
        with torch.no_grad():
            for v in range(V - 1):
                J_v = nl_dyn["modules"][v].exact_jacobian_f64(X_dev_f64[:, v, :])  # (N_dev, r_c, r_c)
                H_sample = torch.bmm(J_v, H_sample)
                ev_v = np.linalg.eigvals(J_v.cpu().numpy())  # exact float64 LAPACK batched eigvals
                step_r_max_mat[:, v] = np.max(np.abs(ev_v), axis=1)
                nl_step_eigs_all.append(ev_v.ravel())
            ev_H_sample = np.linalg.eigvals(H_sample.cpu().numpy())  # (N_dev, r_c)

        per_sample_r_max_hol = np.max(np.abs(ev_H_sample), axis=1)
        per_sample_r_max_step_mean = step_r_max_mat.mean(axis=1)
        per_sample_r_max_step_max = step_r_max_mat.max(axis=1)

        r2_out["nonlinear_per_sample_dev_step_jacobians"] = bin_eigenvalues(np.concatenate(nl_step_eigs_all))
        r2_out["nonlinear_per_sample_dev_holonomy"] = bin_eigenvalues(ev_H_sample.ravel())
        r2_out["nonlinear_per_sample_dev_r_max_holonomy_stats"] = summary_stats(per_sample_r_max_hol)
        r2_out["nonlinear_per_sample_dev_r_max_step_mean_stats"] = summary_stats(per_sample_r_max_step_mean)

    # R3: Real-LLM CE-W Wrong-Answer Attractor Audit (on banks with symbolic y_trans)
    r3_out: dict[str, Any] | None = None
    if "dev" in chart["splits"] and "y_trans" in chart["splits"]["dev"]:
        y_trans = chart["splits"]["dev"]["y_trans"]
        lin_tr = lin_semi["_traj_arrays"]["dev"]
        lin_cal_med = lin_semi["cal_delta_median"]
        lin_hol_rmax = float(np.max(np.abs(ev_H_full)))

        def _stratify(
            d_mean: np.ndarray,
            e_V: np.ndarray,
            TC_V: np.ndarray,
            cal_med: float,
            r_max_hol_arr: np.ndarray,
            r_max_step_arr: np.ndarray | None,
        ) -> dict[str, Any]:
            by_cls: dict[str, Any] = {}
            for cid, cname in TRANS_CLASS_NAMES.items():
                m = y_trans == cid
                n_c = int(m.sum())
                if n_c == 0:
                    by_cls[cname] = {"n_traj": 0}
                    continue
                low_def = d_mean[m] <= cal_med
                contr_hol = r_max_hol_arr[m] < 1.0
                joint_cew = low_def & contr_hol
                entry: dict[str, Any] = {
                    "n_traj": n_c,
                    "delta_mean": {"mean": float(np.mean(d_mean[m])), "median": float(np.median(d_mean[m]))},
                    "e_V": {"mean": float(np.mean(e_V[m])), "median": float(np.median(e_V[m]))},
                    "TC_V": {"mean": float(np.mean(TC_V[m])), "median": float(np.median(TC_V[m]))},
                    "local_r_max_holonomy": {
                        "mean": float(np.mean(r_max_hol_arr[m])),
                        "median": float(np.median(r_max_hol_arr[m])),
                    },
                    "frac_low_defect_le_cal_median": float(low_def.mean()),
                    "frac_contracting_holonomy_r_lt_1": float(contr_hol.mean()),
                    "frac_low_defect_AND_contracting": float(joint_cew.mean()),
                    "count_low_defect_AND_contracting": int(joint_cew.sum()),
                }
                if r_max_step_arr is not None:
                    entry["local_r_max_step_mean"] = {
                        "mean": float(np.mean(r_max_step_arr[m])),
                        "median": float(np.median(r_max_step_arr[m])),
                    }
                    entry["frac_low_defect_AND_step_mean_r_lt_1"] = float((low_def & (r_max_step_arr[m] < 1.0)).mean())
                by_cls[cname] = entry

            # Direct comparison: REINFORCE_WRONG (3) vs PRESERVE_VALID (2) defect distribution
            m_rw = y_trans == 3
            m_pv = y_trans == 2
            defect_sep = None
            if m_rw.any() and m_pv.any():
                u_stat, p_val = mannwhitneyu(d_mean[m_rw], d_mean[m_pv], alternative="two-sided")
                # AUROC of using higher defect to flag REINFORCE_WRONG over PRESERVE_VALID
                y_sub = np.concatenate([np.ones(int(m_rw.sum())), np.zeros(int(m_pv.sum()))])
                s_sub = np.concatenate([d_mean[m_rw], d_mean[m_pv]])
                defect_sep = {
                    "auroc_defect_flags_reinforce_wrong_vs_preserve_valid": float(roc_auc_score(y_sub, s_sub)),
                    "mannwhitney_u": float(u_stat),
                    "mannwhitney_p": float(p_val),
                }

            return {
                "cal_delta_median_threshold": cal_med,
                "by_transition_class": by_cls,
                "ce_w_witness_reinforce_wrong_fraction": by_cls["REINFORCE_WRONG"].get(
                    "frac_low_defect_AND_contracting"
                ),
                "ce_w_witness_reinforce_wrong_count": by_cls["REINFORCE_WRONG"].get(
                    "count_low_defect_AND_contracting"
                ),
                "defect_only_discrimination_rw_vs_pv": defect_sep,
            }

        r_hol_use = (
            per_sample_r_max_hol
            if per_sample_r_max_hol is not None
            else np.full(len(y_trans), lin_hol_rmax, dtype=np.float64)
        )
        r3_out = {
            "linear_observer_ce_w": _stratify(
                lin_tr["d_mean"],
                lin_tr["e_V"],
                lin_tr["TC_V"],
                lin_cal_med,
                r_hol_use,
                per_sample_r_max_step_mean,
            )
        }
        if mlp_semi is not None and "dev" in mlp_semi["_seed0_traj_arrays"]:
            mt = mlp_semi["_seed0_traj_arrays"]["dev"]
            r3_out["mlp_semi_sn_observer_ce_w"] = _stratify(
                mt["d_mean"],
                mt["e_V"],
                mt["TC_sn"],
                float(mlp_semi["_seed0_cal_delta_median"]),
                r_hol_use,
                per_sample_r_max_step_mean,
            )

    return {"R2_eigenmodes": r2_out, "R3_ce_w_audit": r3_out}


# ---------------------------------------------------------------------------
# R4: Closed vs Open Chart-Change Trace-Power Witnesses (m = 1..4)
# ---------------------------------------------------------------------------
def _trace_power_witness(H: np.ndarray, g0: np.ndarray, gV: np.ndarray) -> dict[str, Any]:
    """Compare H' = gV H g0^{-1} against H on tr(H^m) for m=1..4 and det ratio."""
    H = H.astype(np.float64)
    g0 = g0.astype(np.float64)
    gV = gV.astype(np.float64)
    g0_inv = np.linalg.inv(g0)
    Hp = gV @ H @ g0_inv

    rel_errs = {}
    tr_H_dict = {}
    tr_Hp_dict = {}
    Hm = np.eye(H.shape[0], dtype=np.float64)
    Hpm = np.eye(H.shape[0], dtype=np.float64)
    for m in range(1, 5):
        Hm = Hm @ H
        Hpm = Hpm @ Hp
        tH = float(np.trace(Hm))
        tHp = float(np.trace(Hpm))
        tr_H_dict[f"m{m}"] = safe_float(tH)
        tr_Hp_dict[f"m{m}"] = safe_float(tHp)
        rel_errs[f"m{m}"] = safe_float(abs(tHp - tH) / (abs(tH) + 1e-12))

    # Exact determinant ratio via slogdet(gV) - slogdet(g0) (immune to det(H) underflow!)
    s0, ld0 = np.linalg.slogdet(g0)
    sV, ldV = np.linalg.slogdet(gV)
    log_det_ratio = float(ldV - ld0)
    sign_ratio = float(sV * s0)
    # Also direct slogdet(H') - slogdet(H) when non-underflowed
    sH, ldH = np.linalg.slogdet(H)
    sHp, ldHp = np.linalg.slogdet(Hp)
    direct_log_ratio = float(ldHp - ldH) if (math.isfinite(ldH) and math.isfinite(ldHp)) else None
    det_ratio_val = sign_ratio * math.exp(log_det_ratio) if abs(log_det_ratio) < 300.0 else None

    return {
        "trace_rel_err": rel_errs,
        "trace_H": tr_H_dict,
        "trace_Hp": tr_Hp_dict,
        "gauge_det_ratio_sign": sign_ratio,
        "gauge_log_abs_det_ratio": log_det_ratio,
        "gauge_log10_abs_det_ratio": float(log_det_ratio / math.log(10.0)),
        "gauge_det_ratio": safe_float(det_ratio_val),
        "direct_holonomy_log_abs_det_ratio": safe_float(direct_log_ratio),
    }


def _empirical_procrustes_and_rms(chart: dict[str, Any], v_a: int, v_b: int) -> tuple[np.ndarray, float]:
    """Fit orthogonal Procrustes R aligning visit v_a to v_b on train_fit and return (R, rms_b / rms_a)."""
    X_fit = chart["splits"]["train_fit"]["X"]
    Xa = X_fit[:, v_a, :]
    Xb = X_fit[:, v_b, :]
    M = Xb.T @ Xa
    U, _, Vt = np.linalg.svd(M, full_matrices=True)
    R = U @ Vt  # orthogonal (r_c, r_c)
    rms_ratio = float(chart["rms_v"][v_b] / max(chart["rms_v"][v_a], 1e-12))
    return R, rms_ratio


def run_r4_gauge_witnesses(chart: dict[str, Any], lin_dyn: dict[str, Any], seed: int = 20261230) -> dict[str, Any]:
    """Run closed vs open chart-change trace-power witnesses (m=1..4) on full holonomy (and pass-0/pass-1)."""
    rng = np.random.default_rng(seed)
    F_list = lin_dyn["F"]
    V = chart["V"]
    r_c = chart["r_c"]

    def _audit_segment(seg_name: str, F_seg: list[np.ndarray], v_start: int, v_end: int) -> dict[str, Any]:
        H = compute_holonomy(F_seg)
        R_proc, rms_ratio = _empirical_procrustes_and_rms(chart, v_start, v_end)

        # Closed gauge: nontrivial orthogonal + scaling g_V = g_0
        Q_rand, _ = np.linalg.qr(rng.standard_normal((r_c, r_c)))
        diag_scale = np.exp(rng.uniform(-0.5, 0.5, size=r_c))
        g_closed_orth_scale = rms_ratio * R_proc
        g_closed_general = Q_rand @ np.diag(diag_scale) @ R_proc

        I_rc = np.eye(r_c, dtype=np.float64)
        g_open_proc_rms = rms_ratio * R_proc
        g_open_proc_orth = R_proc

        return {
            "segment": seg_name,
            "v_start": v_start,
            "v_end": v_end,
            "empirical_rms_ratio": rms_ratio,
            "empirical_procrustes_frobenius_from_I": float(np.linalg.norm(R_proc - I_rc, ord="fro")),
            "closed_gauge_orth_plus_rms": _trace_power_witness(H, g_closed_orth_scale, g_closed_orth_scale),
            "closed_gauge_general_gl": _trace_power_witness(H, g_closed_general, g_closed_general),
            "open_jump_empirical_procrustes_plus_rms": _trace_power_witness(H, I_rc, g_open_proc_rms),
            "open_jump_empirical_procrustes_orth_only": _trace_power_witness(H, I_rc, g_open_proc_orth),
        }

    out: dict[str, Any] = {"full_loop": _audit_segment("full_loop", F_list, 0, V - 1)}

    if chart["bank_id"] == "nb43" and V == 6:
        out["cross_pass_exit_jump_v2_to_v5"] = _audit_segment("full_loop_with_v2_v5_jump", F_list, 2, 5)
    elif chart["bank_id"] == "inky" and V == 6:
        out["cross_pass_exit_jump_v1_to_v5"] = _audit_segment("full_loop_with_v1_v5_jump", F_list, 1, 5)
    elif chart["bank_id"] == "nb43_44v_full44" and V == 44:
        out["pass0_v0_to_v21"] = _audit_segment("pass0_v0_to_v21", F_list[:21], 0, 21)
        out["pass1_v22_to_v43"] = _audit_segment("pass1_v22_to_v43", F_list[22:43], 22, 43)
        out["cross_pass_exit_jump_v21_to_v43"] = _audit_segment("full44_with_v21_v43_jump", F_list, 21, 43)

    return out


# ---------------------------------------------------------------------------
# R6: H-NEW Stopped-Omega / Zeta Weighting vs Uniform, Ordinary PCA & 30 Shams
# ---------------------------------------------------------------------------
def canonical_kraft_lengths(V: int) -> np.ndarray:
    """Exact Kraft-tight prefix-free integer code lengths (1, 2, ..., V-1, V-1) with sum 2^{-L} == 1.0."""
    lengths = np.arange(1, V + 1, dtype=np.int64)
    lengths[-1] = V - 1
    kraft_sum = float(np.sum(2.0 ** (-lengths.astype(np.float64))))
    assert abs(kraft_sum - 1.0) < 1e-12, f"Kraft sum violation: {kraft_sum}"
    return lengths


def weights_from_kraft_lengths(lengths: np.ndarray, kind: str, zeta_s: float = 2.0) -> tuple[np.ndarray, float]:
    L = np.asarray(lengths, dtype=np.float64)
    kraft_sum = float(np.sum(2.0 ** (-L)))
    assert kraft_sum <= 1.0 + 1e-12, f"Invalid Kraft-<=1 lengths: sum={kraft_sum}"
    if kind == "omega":
        raw = 2.0 ** (-L)
    elif kind == "zeta":
        raw = L ** (-zeta_s)
    else:
        raise ValueError(f"Unknown weighting kind: {kind}")
    w = raw / np.sum(raw)
    return w, kraft_sum


def sample_random_kraft_shams(V: int, n_shams: int, seed: int) -> list[np.ndarray]:
    """Generate n_shams distinct valid Kraft-<=1 integer code-length vectors of length V."""
    rng = np.random.default_rng(seed)
    base = canonical_kraft_lengths(V)
    shams: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()

    if V >= 6:
        # Exact entropy-matched random permutations of canonical Kraft-tight multiset (sum 2^{-L} == 1.0)
        attempts = 0
        while len(shams) < n_shams and attempts < 5000:
            attempts += 1
            perm = rng.permutation(base)
            key = tuple(int(x) for x in perm)
            if key not in seen:
                seen.add(key)
                shams.append(perm)
    else:
        # For V=4, canonical (1,2,3,3) has only 12 distinct permutations; draw 30 distinct valid Kraft-<=1 vectors in {1..5}^V
        pool = []
        for tup in itertools.product(range(1, 6), repeat=V):
            ksum = sum(2.0 ** (-x) for x in tup)
            if 0.5 <= ksum <= 1.0 + 1e-12:
                pool.append(np.array(tup, dtype=np.int64))
        idx = rng.choice(len(pool), size=min(n_shams, len(pool)), replace=False)
        shams = [pool[int(i)] for i in idx]

    assert len(shams) == n_shams
    for s in shams:
        assert float(np.sum(2.0 ** (-s.astype(np.float64)))) <= 1.0 + 1e-12
    return shams


def run_r6_omega_zeta(
    chart: dict[str, Any],
    metrics: dict[str, Any],
    lin_dyn: dict[str, Any],
    k: int,
    seed: int = 20261230,
    n_shams: int = 30,
) -> dict[str, Any]:
    """Run R6 across ordinary_pca, uniform, omega/zeta surprise & boundary, and 30 matched random Kraft shams."""
    X_fit = chart["splits"]["train_fit"]["X"]
    V = chart["V"]
    r_c = chart["r_c"]
    Sigmas = metrics["Sigma"]
    base_lengths = canonical_kraft_lengths(V)

    # 1. Unsupervised step innovation on train_fit ONLY: ||x_v^std - x_{v-1}^std||_2
    innov = np.zeros(V, dtype=np.float64)
    for v in range(1, V):
        innov[v] = float(np.mean(np.linalg.norm(X_fit[:, v, :] - X_fit[:, v - 1, :], axis=1)))
    # Assign shortest Kraft code lengths to highest-innovation visits (v=0 has 0 incoming step innovation)
    order_surp = np.argsort(-innov, kind="mergesort")
    lengths_surprise = np.zeros(V, dtype=np.int64)
    for rank_i, v_idx in enumerate(order_surp):
        lengths_surprise[int(v_idx)] = base_lengths[rank_i]

    # 2. Deterministic reverse-depth Kraft prior peaking at terminal visit v = V - 1
    lengths_boundary = np.zeros(V, dtype=np.int64)
    for rank_i, v_idx in enumerate(range(V - 1, -1, -1)):
        lengths_boundary[v_idx] = base_lengths[rank_i]

    # 3. Ordinary PCA (unstandardized ambient-variance weighted) & Uniform
    rms_sq = chart["rms_v"] ** 2
    w_ord = rms_sq / np.sum(rms_sq)
    w_unif = np.full(V, 1.0 / float(V), dtype=np.float64)

    w_omega_surp, ks_os = weights_from_kraft_lengths(lengths_surprise, "omega")
    w_zeta_surp, ks_zs = weights_from_kraft_lengths(lengths_surprise, "zeta")
    w_omega_bnd, ks_ob = weights_from_kraft_lengths(lengths_boundary, "omega")
    w_zeta_bnd, ks_zb = weights_from_kraft_lengths(lengths_boundary, "zeta")

    def _eval_weights(
        w: np.ndarray,
        kraft_sum: float | None = None,
        compute_ker: bool = True,
    ) -> dict[str, Any]:
        Cw = np.zeros((r_c, r_c), dtype=np.float64)
        for v in range(V):
            Cw += float(w[v]) * Sigmas[v]
        Cw = 0.5 * (Cw + Cw.T)
        evals, evecs = np.linalg.eigh(Cw)
        idx = np.argsort(evals)[::-1]
        Qw = evecs[:, idx[:k]]  # shared k-dim subspace (r_c, k)

        res = evaluate_linear_semiconjugacy(
            chart=chart,
            metrics=metrics,
            lin_dyn=lin_dyn,
            k=k,
            mode="m_ortho",
            custom_subspaces=[Qw for _ in range(V)],
            compute_probes=True,
            compute_ker_and_cal=compute_ker,
            seed=seed,
        )
        out_sp: dict[str, Any] = {}
        for sp, dv in res["dev_splits"].items():
            out_sp[sp] = {
                "delta_max_supported": dv["delta_max_supported"],
                "delta_max_all": dv["delta_max_all"],
                "delta_mean_supported": dv["delta_mean_across_steps_supported"],
                "e_V_mean_all": dv["e_V_mean_all"],
                "TC_V_mean_all": dv["TC_V_mean_all"],
                "slack_mean_all": dv["slack_mean_all"],
                "decoder_r2_mean": dv["decoder_r2_mean"],
                "auroc": dv["dev_linear_probe"]["auroc"],
                "one_minus_brier": dv["dev_linear_probe"]["one_minus_brier"],
            }
        return {
            "kraft_sum": kraft_sum,
            "L_max": res["L_max"],
            "ker_chain_residual_m_metric_mean": res["ker_chain_residual_m_metric_mean"],
            "lm_head_alignment": res["lm_head_alignment"],
            "dev_splits": out_sp,
        }

    named_methods = {
        "ordinary_pca": _eval_weights(w_ord, None),
        "uniform": _eval_weights(w_unif, None),
        "omega_surprise": _eval_weights(w_omega_surp, ks_os),
        "zeta_surprise": _eval_weights(w_zeta_surp, ks_zs),
        "omega_boundary": _eval_weights(w_omega_bnd, ks_ob),
        "zeta_boundary": _eval_weights(w_zeta_bnd, ks_zb),
    }

    # 30 matched random Kraft-<=1 shams for both Omega and Zeta
    sham_lengths = sample_random_kraft_shams(V=V, n_shams=n_shams, seed=seed + 77)
    sham_summaries: dict[str, Any] = {}
    for kind in ("omega", "zeta"):
        sham_runs = []
        for sl in sham_lengths:
            ws, ks = weights_from_kraft_lengths(sl, kind)
            sham_runs.append(_eval_weights(ws, ks, compute_ker=False))

        sp_agg: dict[str, Any] = {}
        for sp in ("dev", "dev_seen", "dev_unseen"):
            if sp not in chart["splits"]:
                continue
            sp_agg[sp] = {}
            for mk in (
                "delta_max_supported",
                "delta_max_all",
                "delta_mean_supported",
                "e_V_mean_all",
                "TC_V_mean_all",
                "decoder_r2_mean",
                "auroc",
                "one_minus_brier",
            ):
                vals = np.array([r["dev_splits"][sp][mk] for r in sham_runs], dtype=np.float64)
                sp_agg[sp][mk] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "q05": float(np.quantile(vals, 0.05)),
                    "median": float(np.median(vals)),
                    "q95": float(np.quantile(vals, 0.95)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }

        lm_agg = None
        if sham_runs[0]["lm_head_alignment"] is not None:
            lm_agg = {}
            for lk in ("ambient_subspace_cosine_eff", "chart_relative_cosine_eff", "decoded_readout_corr_dev"):
                vals = np.array([r["lm_head_alignment"][lk] for r in sham_runs], dtype=np.float64)
                lm_agg[lk] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "q05": float(np.quantile(vals, 0.05)),
                    "q95": float(np.quantile(vals, 0.95)),
                }

        sham_summaries[f"{kind}_random_sham_30"] = {
            "n_shams": n_shams,
            "all_kraft_le_1": True,
            "lm_head_alignment": lm_agg,
            "dev_splits": sp_agg,
        }

    # Explicit beats-p95-sham checks for omega/zeta surprise & boundary
    beats_sham_checks: dict[str, Any] = {}
    for sp in ("dev", "dev_seen", "dev_unseen"):
        if sp not in chart["splits"]:
            continue
        sp_chk: dict[str, Any] = {}
        for variant in ("surprise", "boundary"):
            for kind in ("omega", "zeta"):
                mname = f"{kind}_{variant}"
                sname = f"{kind}_random_sham_30"
                m_res = named_methods[mname]["dev_splits"][sp]
                s_res = sham_summaries[sname]["dev_splits"][sp]
                entry_chk = {
                    "auroc_beats_sham_p95": bool(m_res["auroc"] > s_res["auroc"]["q95"]),
                    "auroc_minus_sham_mean": float(m_res["auroc"] - s_res["auroc"]["mean"]),
                    "one_minus_brier_beats_sham_p95": bool(
                        m_res["one_minus_brier"] > s_res["one_minus_brier"]["q95"]
                    ),
                    "e_V_beats_sham_q05_lower": bool(m_res["e_V_mean_all"] < s_res["e_V_mean_all"]["q05"]),
                    "TC_V_beats_sham_q05_lower": bool(m_res["TC_V_mean_all"] < s_res["TC_V_mean_all"]["q05"]),
                    "delta_max_beats_sham_q05_lower": bool(
                        m_res["delta_max_supported"] < s_res["delta_max_supported"]["q05"]
                    ),
                }
                if named_methods[mname]["lm_head_alignment"] is not None:
                    m_lm = named_methods[mname]["lm_head_alignment"]["ambient_subspace_cosine_eff"]
                    s_lm = sham_summaries[sname]["lm_head_alignment"]["ambient_subspace_cosine_eff"]
                    entry_chk["lm_head_cosine_beats_sham_p95"] = bool(m_lm > s_lm["q95"])
                    entry_chk["lm_head_cosine_minus_sham_mean"] = float(m_lm - s_lm["mean"])
                sp_chk[mname] = entry_chk
        beats_sham_checks[sp] = sp_chk

    return {
        "hypothesis_flag": H_NEW_HYPOTHESIS_FLAG,
        "train_fit_step_innovations": [float(x) for x in innov],
        "lengths_surprise": [int(x) for x in lengths_surprise],
        "lengths_boundary": [int(x) for x in lengths_boundary],
        "methods": named_methods,
        "shams": sham_summaries,
        "beats_matched_random_kraft_sham_checks": beats_sham_checks,
    }


# ---------------------------------------------------------------------------
# Full Bank Pipeline
# ---------------------------------------------------------------------------
def run_full_bank_audit(
    chart: dict[str, Any],
    k: int,
    seeds: list[int],
    device: torch.device,
    epochs: int,
    run_mlp: bool = True,
    run_r4: bool = True,
    run_per_sample_nl_jac: bool = False,
    degenerate_output_geometry_only: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(
        f"[PartA] Running bank={chart['bank_id']} V={chart['V']} D={chart['D']} "
        f"r_c={chart['r_c']} k={k} run_mlp={run_mlp} ...",
        flush=True,
    )

    t_step = time.perf_counter()
    metrics = fit_metrics_and_support(chart)
    lin_dyn = fit_linear_dynamics(chart)

    # Full chart-space (r_c dim) terminal linear probe baseline for semantic reference
    full_chart_probes: dict[str, Any] = {}
    X_fit = chart["splits"]["train_fit"]["X"]
    y_fit = chart["splits"]["train_fit"]["y_ok"]
    for sp in ("dev", "dev_seen", "dev_unseen"):
        if sp in chart["splits"]:
            full_chart_probes[sp] = eval_binary_probe(
                X_fit[:, -1, :], y_fit, chart["splits"][sp]["X"][:, -1, :], chart["splits"][sp]["y_ok"], seed=seeds[0]
            )

    # R1 Linear semiconjugacy (primary M_v-orthonormalized + secondary Euclidean-orthonormal comparator)
    lin_semi_m = evaluate_linear_semiconjugacy(
        chart=chart, metrics=metrics, lin_dyn=lin_dyn, k=k, mode="m_ortho", seed=seeds[0]
    )
    lin_semi_euc = evaluate_linear_semiconjugacy(
        chart=chart, metrics=metrics, lin_dyn=lin_dyn, k=k, mode="euc_ortho", seed=seeds[0]
    )
    t_lin = time.perf_counter() - t_step
    print(f"  [PartA] {chart['bank_id']} step=lin done in {t_lin:.1f}s", flush=True)

    # R1/R5 GPU Nonlinear dynamics + 3-seed MLP-Semi-SN
    nl_dyn = None
    mlp_semi = None
    nl_dyn_summary = None
    t_nld = 0.0
    t_mlp = 0.0
    if run_mlp:
        ts = time.perf_counter()
        nl_dyn = train_nonlinear_dynamics_gpu(chart, lin_dyn, device=device, seed=seeds[0], epochs=epochs)
        t_nld = time.perf_counter() - ts
        print(f"  [PartA] {chart['bank_id']} step=nl_dyn done in {t_nld:.1f}s", flush=True)
        nl_dyn_summary = {
            "dev_r2": nl_dyn["dev_r2"],
            "jacobian_fd_check_max_err": nl_dyn["jacobian_fd_check_max_err"],
        }
        ts = time.perf_counter()
        mlp_semi = train_and_eval_mlp_semi_sn(
            chart=chart,
            metrics=metrics,
            nl_dyn=nl_dyn,
            k=k,
            seeds=seeds,
            device=device,
            epochs=epochs,
        )
        t_mlp = time.perf_counter() - ts
        print(f"  [PartA] {chart['bank_id']} step=mlp_sn done in {t_mlp:.1f}s", flush=True)

    # R2 & R3
    ts = time.perf_counter()
    r2_r3 = run_r2_r3_eigenmodes_and_cew(
        chart=chart,
        lin_dyn=lin_dyn,
        lin_semi=lin_semi_m,
        nl_dyn=nl_dyn,
        mlp_semi=mlp_semi,
        device=device,
        run_per_sample_nl_jac=run_per_sample_nl_jac,
    )
    t_r23 = time.perf_counter() - ts
    print(f"  [PartA] {chart['bank_id']} step=r2_r3 done in {t_r23:.1f}s", flush=True)

    # R4
    ts = time.perf_counter()
    r4 = run_r4_gauge_witnesses(chart, lin_dyn, seed=seeds[0]) if run_r4 else None
    t_r4 = time.perf_counter() - ts
    print(f"  [PartA] {chart['bank_id']} step=r4 done in {t_r4:.1f}s", flush=True)

    # R6
    ts = time.perf_counter()
    r6 = run_r6_omega_zeta(chart, metrics, lin_dyn, k=k, seed=seeds[0], n_shams=30)
    t_r6 = time.perf_counter() - ts
    print(
        f"[PartA] {chart['bank_id']} breakdown: lin={t_lin:.1f}s nl_dyn={t_nld:.1f}s "
        f"mlp_sn={t_mlp:.1f}s r2_r3={t_r23:.1f}s r4={t_r4:.1f}s r6={t_r6:.1f}s",
        flush=True,
    )

    # Strip internal numpy arrays before JSON output
    lin_semi_m_clean = {kk: vv for kk, vv in lin_semi_m.items() if not kk.startswith("_")}
    lin_semi_euc_clean = {kk: vv for kk, vv in lin_semi_euc.items() if not kk.startswith("_")}
    mlp_semi_clean = (
        {kk: vv for kk, vv in mlp_semi.items() if not kk.startswith("_")} if mlp_semi is not None else None
    )

    # Free GPU modules
    if nl_dyn is not None:
        del nl_dyn
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    print(f"[PartA] Finished bank={chart['bank_id']} in {elapsed:.1f}s", flush=True)

    return {
        "bank_id": chart["bank_id"],
        "degenerate_output_geometry_only": degenerate_output_geometry_only,
        "geometry_note": (
            "Huginn-0125 is explicitly flagged as a degenerate-output geometry-only bank; "
            "evaluate geometry/semiconjugacy only, not semantic accuracy."
            if degenerate_output_geometry_only
            else None
        ),
        "V": chart["V"],
        "D": chart["D"],
        "r_c": chart["r_c"],
        "k": k,
        "visits_selected": chart.get("visits_selected"),
        "split_sizes": {sp: int(d["X"].shape[0]) for sp, d in chart["splits"].items()},
        "chart_variance_explained": {
            "shared": chart["ev_shared"],
            "per_visit_mean": chart["ev_per_visit_mean"],
            "per_visit_min": chart["ev_per_visit_min"],
            "per_visit_last": chart["ev_per_visit_last"],
            "readout_chart_capture_eff": chart.get("readout_chart_capture_eff"),
            "readout_chart_capture_raw": chart.get("readout_chart_capture_raw"),
        },
        "support_and_mahalanobis": {
            "cal_source": metrics["cal_source"],
            "tau_ood_min": float(np.min(metrics["tau_ood"])),
            "tau_ood_max": float(np.max(metrics["tau_ood"])),
            "dev_support_coverage": {
                sp: {
                    "mean_visit_rate": v["mean_visit_rate"],
                    "all_visits_rate": v["all_visits_rate"],
                }
                for sp, v in metrics["dev_support"].items()
            },
        },
        "dynamics_fit": {
            "linear_ridge_dev_r2": lin_dyn["dev_r2"],
            "nonlinear_resmlp_dev_r2": nl_dyn_summary,
        },
        "full_chart_terminal_probe": full_chart_probes,
        "R1_R5_semiconjugacy": {
            "lin_semi_m_ortho": lin_semi_m_clean,
            "lin_semi_euc_ortho": lin_semi_euc_clean,
            "mlp_semi_sn": mlp_semi_clean,
        },
        "R2_eigenmodes": r2_r3["R2_eigenmodes"],
        "R3_ce_w_audit": r2_r3["R3_ce_w_audit"],
        "R4_gauge_witnesses": r4,
        "R6_h_new_omega_zeta": r6,
        "elapsed_seconds": float(elapsed),
    }


def _assert_no_local_paths(serialized_json: str) -> None:
    patterns = [
        r"[A-Za-z]:\\",
        r"[A-Za-z]:/",
        r"Users[\\/]",
        r"OneDrive",
        r"centipede_blc_bae_01_cache",
        r"nietzsche_key_01_work",
        r"nk_gdl_02_work",
        r"bonsai-npu-models",
    ]
    for pat in patterns:
        m = re.search(pat, serialized_json, flags=re.IGNORECASE)
        if m is not None:
            raise ValueError(f"Receipt hygiene violation: matched forbidden local path pattern '{pat}' -> '{m.group(0)}'")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Part A of NK-SPIRAL-BEHOLDER-GPU-01: RTX 5080 GPU Empirical Audit of NK-SPIRAL-01 (R1-R6)."
    )
    parser.add_argument("--centipede-dir", type=Path, required=True, help="Directory holding nb43 and inky_ndif caches.")
    parser.add_argument("--nb43-stageb", type=Path, required=True, help="Path to stage_b_npu_features.npz.")
    parser.add_argument("--basil-dir", type=Path, required=True, help="Directory holding Basil unsealed captures.")
    parser.add_argument("--nkgdl02-dir", type=Path, required=True, help="Directory holding Dory/Huginn Suite 1 captures.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON receipt path.")
    parser.add_argument("--epochs", type=int, default=250, help="MLP training epochs (default: 250).")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[20261230, 20261231, 20261232],
        help="Random seeds for 3-seed GPU runs.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Part A GPU audit.")

    device = torch.device("cuda:0")
    _ = torch.zeros(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    guard = SealedReserveGuard()

    # Resolve nb43 / inky subdirectories under --centipede-dir cleanly
    nb43_dir = args.centipede_dir / "nb43" if (args.centipede_dir / "nb43").is_dir() else args.centipede_dir
    inky_dir = args.centipede_dir / "inky_ndif" if (args.centipede_dir / "inky_ndif").is_dir() else args.centipede_dir

    # Load all 6 unsealed banks strictly through SealedReserveGuard
    bank_nb43 = load_centipede_nb43(nb43_dir, guard)
    bank_inky = load_centipede_inky(inky_dir, guard)
    bank_nb43_44v = load_nb43_stage_b_44v(args.nb43_stageb, guard)
    bank_basil = load_basil_dev(args.basil_dir, guard)
    bank_dory = load_nk_gdl_02_bank(args.nkgdl02_dir, "dory-1.0-4b", guard)
    bank_dory["bank_id"] = "dory"
    bank_huginn = load_nk_gdl_02_bank(args.nkgdl02_dir, "huginn-0125", guard)
    bank_huginn["bank_id"] = "huginn"

    # Build standardized chart spaces strictly on train_fit
    chart_nb43 = build_chart_space(bank_nb43, r_c=64, device=device)
    del bank_nb43
    chart_inky = build_chart_space(bank_inky, r_c=64, device=device)
    del bank_inky
    chart_nb43_44v_full = build_chart_space(bank_nb43_44v, r_c=64, device=device)
    chart_nb43_44v_full["bank_id"] = "nb43_44v_full44"
    chart_nb43_44v_macro8 = subset_chart_visits(chart_nb43_44v_full, MACRO8_VISITS_44V, "nb43_44v_macro8")
    del bank_nb43_44v
    chart_basil = build_chart_space(bank_basil, r_c=64, device=device)
    del bank_basil
    chart_dory = build_chart_space(bank_dory, r_c=32, device=device)
    del bank_dory
    chart_huginn = build_chart_space(bank_huginn, r_c=32, device=device)
    del bank_huginn

    # Run all audits
    banks_out: dict[str, Any] = {}
    banks_out["nb43"] = run_full_bank_audit(
        chart_nb43, k=16, seeds=args.seeds, device=device, epochs=args.epochs,
        run_mlp=True, run_r4=True, run_per_sample_nl_jac=True, degenerate_output_geometry_only=False,
    )
    banks_out["inky"] = run_full_bank_audit(
        chart_inky, k=16, seeds=args.seeds, device=device, epochs=args.epochs,
        run_mlp=True, run_r4=True, run_per_sample_nl_jac=True, degenerate_output_geometry_only=False,
    )
    banks_out["nb43_44v_macro8"] = run_full_bank_audit(
        chart_nb43_44v_macro8, k=16, seeds=args.seeds, device=device, epochs=args.epochs,
        run_mlp=True, run_r4=True, run_per_sample_nl_jac=True, degenerate_output_geometry_only=False,
    )
    banks_out["nb43_44v_full44"] = run_full_bank_audit(
        chart_nb43_44v_full, k=16, seeds=args.seeds, device=device, epochs=args.epochs,
        run_mlp=False, run_r4=True, run_per_sample_nl_jac=False, degenerate_output_geometry_only=False,
    )
    banks_out["basil"] = run_full_bank_audit(
        chart_basil, k=16, seeds=args.seeds, device=device, epochs=args.epochs,
        run_mlp=True, run_r4=True, run_per_sample_nl_jac=False, degenerate_output_geometry_only=False,
    )
    banks_out["dory"] = run_full_bank_audit(
        chart_dory, k=8, seeds=args.seeds, device=device, epochs=args.epochs,
        run_mlp=True, run_r4=False, run_per_sample_nl_jac=False, degenerate_output_geometry_only=False,
    )
    banks_out["huginn"] = run_full_bank_audit(
        chart_huginn, k=8, seeds=args.seeds, device=device, epochs=args.epochs,
        run_mlp=True, run_r4=False, run_per_sample_nl_jac=False, degenerate_output_geometry_only=True,
    )

    peak_alloc_bytes = int(torch.cuda.max_memory_allocated(device))
    peak_res_bytes = int(torch.cuda.max_memory_reserved(device))
    total_elapsed = float(time.perf_counter() - t_start)

    guard_summary = guard.summary()
    assert guard_summary["protected_sealed_reserves_reads"] == 0

    receipt: dict[str, Any] = {
        "schema": "NK-SPIRAL-BEHOLDER-GPU-01-PART-A/v1",
        "experiment_id": "NK-SPIRAL-BEHOLDER-GPU-01",
        "part": "A_NK_SPIRAL_01_REAL_GPU",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seeds": list(args.seeds),
        "epochs": int(args.epochs),
        "hypothesis_flag_r6": H_NEW_HYPOTHESIS_FLAG,
        "hardware_and_runtime": {
            "gpu_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "peak_memory_allocated_bytes": peak_alloc_bytes,
            "peak_memory_allocated_mib": float(peak_alloc_bytes / (1024.0 ** 2)),
            "peak_memory_reserved_bytes": peak_res_bytes,
            "peak_memory_reserved_mib": float(peak_res_bytes / (1024.0 ** 2)),
            "peak_vram_under_2gib": bool(peak_alloc_bytes < 2 * (1024 ** 3)),
            "total_elapsed_seconds": total_elapsed,
        },
        "sealed_reserve_firewall": guard_summary,
        "banks": banks_out,
    }

    serialized = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    _assert_no_local_paths(serialized)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(serialized)

    print(
        f"[PartA] DONE in {total_elapsed:.1f}s | peak_alloc={peak_alloc_bytes / (1024**2):.1f} MiB | "
        f"sealed_reads={guard_summary['protected_sealed_reserves_reads']} | receipt written cleanly.",
        flush=True,
    )


if __name__ == "__main__":
    main()
