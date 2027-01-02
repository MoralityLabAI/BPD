"""Strictly Separate BPD vs. BAE Comparison, Calibration & Paired Root Statistics (`CATERPILLAR-CACHE-02`).

Kept strictly isolated from `fused_static_gate.py` so the cheap GPU-native static boundary-state
systems gate stands cleanly on its own, while BPD-20d vs temporal BAE vs `CTRL_SHUFFLED_BAE` are
audited separately on identical fresh roots!
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import beta as beta_dist, binomtest, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def binary_entropy_from_margin(m: np.ndarray) -> np.ndarray:
    p = 1.0 / (1.0 + np.exp(-np.clip(m, -30.0, 30.0)))
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def make_fixed_sketch(hidden_dim: int, sketch_dim: int = 64, seed: int = 2028011) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((hidden_dim, sketch_dim)).astype(np.float32))
    return q[:, :sketch_dim].astype(np.float32)


class BoundaryBAE(nn.Module):
    """Compact unsupervised Bounded Autoencoder (TopK-16 + next-boundary transition) for separate BAE audit."""

    def __init__(self, in_dim: int = 128, dict_dim: int = 64, topk: int = 16) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.dict_dim = dict_dim
        self.topk = topk
        self.enc = nn.Linear(in_dim, dict_dim)
        self.dec = nn.Linear(dict_dim, in_dim)
        self.trans = nn.Sequential(
            nn.Linear(dict_dim, dict_dim),
            nn.GELU(),
            nn.Linear(dict_dim, dict_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.enc(x))
        vals, idx = torch.topk(pre, k=min(self.topk, self.dict_dim), dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode(x_seq)
        recon = self.dec(z)
        z_pred_next = self.trans(z[:, :-1, :])
        return z, recon, z_pred_next

    @torch.no_grad()
    def extract_boundary_features(self, x_seq: torch.Tensor) -> np.ndarray:
        self.eval()
        z, recon, z_pred = self.forward(x_seq)
        N, K, _ = x_seq.shape
        x_norm2 = x_seq.pow(2).sum(dim=-1).clamp_min(1e-8)
        recon_err = (x_seq - recon).pow(2).sum(dim=-1) / x_norm2
        z_norm2 = z.pow(2).sum(dim=-1).clamp_min(1e-8)
        z_norm = z_norm2.sqrt()
        trans_err = torch.zeros((N, K), device=x_seq.device)
        lat_drift = torch.zeros((N, K), device=x_seq.device)
        if K > 1:
            trans_err[:, 1:] = (z[:, 1:, :] - z_pred).pow(2).sum(dim=-1) / z_norm2[:, 1:]
            lat_drift[:, 1:] = (z[:, 1:, :] - z[:, :-1, :]).norm(dim=-1) / z_norm[:, 1:]
        sparsity = z.abs().sum(dim=-1) / z_norm
        gen = torch.Generator(device="cpu").manual_seed(2028019)
        P_z, _ = torch.linalg.qr(torch.randn((self.dict_dim, 8), generator=gen))
        z_proj = z @ P_z.to(x_seq.device)
        feats = torch.cat([recon_err.unsqueeze(-1), trans_err.unsqueeze(-1), lat_drift.unsqueeze(-1), sparsity.unsqueeze(-1), z_proj], dim=-1)
        return feats.cpu().numpy().astype(np.float32)


def train_boundary_bae(
    x_train_seq: np.ndarray,
    *,
    shuffle_visits: bool = False,
    epochs: int = 80,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[BoundaryBAE, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    N, K, D = x_train_seq.shape
    mu = x_train_seq.mean(axis=(0, 1), keepdims=True)
    sd = x_train_seq.std(axis=(0, 1), keepdims=True) + 1e-6
    xn = ((x_train_seq - mu) / sd).astype(np.float32)

    model = BoundaryBAE(in_dim=D, dict_dim=64, topk=16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed + (999 if shuffle_visits else 0))
    x_t = torch.from_numpy(xn)
    tokens_exposed = 0
    final_loss = 0.0
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(N)
        ep_loss = 0.0
        n_b = 0
        for s0 in range(0, N, batch_size):
            idx = perm[s0 : s0 + batch_size]
            xb = x_t[idx]
            if shuffle_visits:
                xb_s = xb.clone()
                for bi in range(xb.shape[0]):
                    xb_s[bi] = xb[bi, rng.permutation(K)]
                xb = xb_s
            opt.zero_grad()
            z, rec, zp = model(xb)
            loss = F.mse_loss(rec, xb) + 0.5 * F.mse_loss(zp, z[:, 1:, :].detach())
            loss.backward()
            opt.step()
            tokens_exposed += int(xb.shape[0] * K)
            ep_loss += float(loss.item())
            n_b += 1
        final_loss = ep_loss / max(1, n_b)
    model.eval()
    return model, {
        "shuffle_visits": shuffle_visits,
        "trainable_params": sum(p.numel() for p in model.parameters()),
        "epochs": epochs,
        "tokens_exposed": tokens_exposed,
        "bytes_exposed_fp16": tokens_exposed * D * 2,
        "final_loss": round(final_loss, 6),
        "norm_mean": mu.squeeze().tolist(),
        "norm_std": sd.squeeze().tolist(),
    }


def fit_reliability_clf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    root_ids_train: list[str],
) -> tuple[StandardScaler, LogisticRegression, float]:
    uniq = sorted(set(root_ids_train))
    r2f = {r: (i % 5) for i, r in enumerate(uniq)}
    folds = np.array([r2f[r] for r in root_ids_train])
    scaler = StandardScaler().fit(X_train)
    Xs = scaler.transform(X_train)
    if len(np.unique(y_train)) < 2:
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(np.vstack([Xs, np.zeros((1, Xs.shape[1]), dtype=Xs.dtype)]), np.append(y_train, 1 - int(y_train[0])))
        return scaler, clf, 1.0
    best_c, best_ll = 0.2, -1e9
    for c_val in (0.01, 0.05, 0.2, 1.0, 3.0):
        lls = []
        for f in range(5):
            tr, va = (folds != f), (folds == f)
            if len(np.unique(y_train[tr])) < 2:
                continue
            m = LogisticRegression(C=c_val, max_iter=1000, random_state=42).fit(Xs[tr], y_train[tr])
            p = np.clip(m.predict_proba(Xs[va])[:, 1], 1e-6, 1.0 - 1e-6)
            lls.append(float(np.mean(y_train[va] * np.log(p) + (1.0 - y_train[va]) * np.log(1.0 - p))))
        sc = float(np.mean(lls)) if lls else -1e9
        if sc > best_ll:
            best_ll, best_c = sc, c_val
    clf = LogisticRegression(C=best_c, max_iter=1000, random_state=42).fit(Xs, y_train)
    return scaler, clf, best_c


def apply_sequential_threshold_policy(
    scores_nk: np.ndarray,
    thresholds_k: Sequence[float],
    tail_ok_nk: np.ndarray,
    full_ok_n: np.ndarray,
    gross_saved_k: Sequence[int],
) -> dict[str, Any]:
    """Generic online-causal sequential boundary exit policy returning chosen_k, saved, and exact_ok."""
    N, K = scores_nk.shape
    chosen_k = np.full(N, K, dtype=int)
    saved = np.zeros(N, dtype=np.float32)
    out_ok = full_ok_n.copy()
    for i in range(N):
        for k in range(K):
            if scores_nk[i, k] >= thresholds_k[k]:
                chosen_k[i] = k
                saved[i] = float(gross_saved_k[k])
                out_ok[i] = tail_ok_nk[i, k]
                break
    return {"chosen_k": chosen_k, "saved": saved, "out_ok": out_ok}


def calibrate_threshold_for_budget(
    scores_cal: np.ndarray,
    gross_saved_k: Sequence[int],
    target_saved: float,
) -> float:
    flat = np.unique(scores_cal.ravel())
    if len(flat) > 400:
        flat = np.unique(np.quantile(flat, np.linspace(0.0, 1.0, 300)))
    cands = np.concatenate([flat, [1e9]])
    best_tau, best_err = 1e9, 1e9
    N, K = scores_cal.shape
    for tau in cands:
        sav = 0.0
        for i in range(N):
            for k in range(K):
                if scores_cal[i, k] >= tau:
                    sav += float(gross_saved_k[k])
                    break
        err = abs((sav / N) - target_saved)
        if err < best_err:
            best_err, best_tau = err, float(tau)
    return best_tau


def calibrate_conformal_threshold(
    scores_cal: np.ndarray,
    tail_agree_cal: np.ndarray,
    root_ids_cal: list[str],
    gross_saved_k: Sequence[int],
    *,
    alpha: float = 0.05,
    mode: str = "empirical_play",
    delta: float = 0.10,
) -> float:
    flat = np.unique(scores_cal.ravel())
    if len(flat) > 400:
        flat = np.unique(np.quantile(flat, np.linspace(0.0, 1.0, 300)))
    cands = np.concatenate([flat, [1e9]])

    uniq_roots = sorted(set(root_ids_cal))
    r2idx = {r: [i for i, rr in enumerate(root_ids_cal) if rr == r] for r in uniq_roots}
    N, K = scores_cal.shape

    best_tau, best_sav = 1e9, -1.0
    for tau in cands:
        agree = np.ones(N, dtype=int)
        sav = 0.0
        for i in range(N):
            for k in range(K):
                if scores_cal[i, k] >= tau:
                    agree[i] = int(tail_agree_cal[i, k])
                    sav += float(gross_saved_k[k])
                    break
        mean_sav = sav / N
        if mode == "empirical_play":
            risk = float(np.mean(1 - agree))
            ok = (risk <= alpha)
        elif mode == "clopper_pearson_root":
            r_err = sum(1 for r in uniq_roots if any(agree[idx] == 0 for idx in r2idx[r]))
            n_r = len(uniq_roots)
            ucb = 1.0 if r_err == n_r else float(beta_dist.ppf(1.0 - delta, r_err + 1, n_r - r_err))
            ok = (ucb <= alpha)
        else:
            raise ValueError(mode)
        if ok and mean_sav > best_sav:
            best_sav, best_tau = mean_sav, float(tau)
    return best_tau


def paired_root_contrast(
    a_root: Sequence[float],
    b_root: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 202801,
) -> dict[str, Any]:
    a = np.asarray(a_root, dtype=np.float64)
    b = np.asarray(b_root, dtype=np.float64)
    d = a - b
    n = len(d)
    wins = int(np.sum(d > 1e-12))
    losses = int(np.sum(d < -1e-12))
    ties = n - wins - losses
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    ci95 = [round(float(np.quantile(boot, 0.025)), 6), round(float(np.quantile(boot, 0.975)), 6)]
    sign_p = float(binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0
    try:
        wilc_p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
    except Exception:
        wilc_p = sign_p
    return {
        "n_roots": n,
        "mean_diff": round(float(d.mean()), 6),
        "ci95": ci95,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_p": round(sign_p, 8),
        "wilcoxon_p": round(wilc_p, 8),
    }


def holm_bonferroni(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, float(pvals[i]) * (m - rank))
        running = max(running, val)
        adj[i] = round(running, 8)
    return adj
