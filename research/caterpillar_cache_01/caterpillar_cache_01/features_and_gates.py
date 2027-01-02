"""Strictly Online-Causal BPD/BAE Boundary Observers, Conformal Risk Calibration & Paired Statistics.

Zero future leakage: every feature computed at boundary `k in {0, 1, 2, 3}` (`after_visit in {19, 23, 27, 31}`)
uses ONLY activations/residuals already produced up to `after_visit`!

Observer families compared:
  1. `RESID_NORM`        : scalar relative displacement `||Delta_stage_prev|| / ||h_k||` (simple residual-norm threshold)
  2. `INPUT_DRIFT`       : FoldRT-style convergence heuristic `||h_k - h_prev_same_stage|| / ||h_k||` & input cosine
  3. `BPD_BOUNDARY`      : full online-causal BPD geometric + physical SVD-32 + logit-lens + train-only tuned-lens
  4. `BAE_BOUNDARY`      : compact unsupervised Bounded Autoencoder (TopK-16 transition + recon surprise, trained ONLY on `train`!)
  5. `CTRL_SHUFFLED_BAE` : Anti-Goodhart #481/#482 matched-capacity BAE trained on visit-shuffled sequences
  6. `BAE_BPD_COMBINED`  : combined BAE surprise/latents + BPD boundary features
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import beta as beta_dist, binomtest, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BOUNDARY_VISITS: tuple[int, ...] = (19, 23, 27, 31)
BOUNDARY_GROSS_SAVED: tuple[int, ...] = (16, 12, 8, 4)

BPD_FEATURE_NAMES: tuple[str, ...] = (
    "resid_norm_rel",          # 0: ||Delta_stage|| / ||h_k||
    "resid_norm_abs",          # 1: log1p(||Delta_stage||)
    "h_norm_ratio_p4",         # 2: ||h_k|| / ||h_P4||
    "stage_angle_cos",         # 3: cos(h_k, Delta_stage)
    "cum_tortuosity",          # 4: sum ||Delta_j|| / ||h_k - h_P4||
    "in_drift_rel",            # 5: ||h_k - h_prev_same_stage|| / ||h_k||
    "in_cos_prev_occ",         # 6: cos(h_k, h_prev_same_stage)
    "prev_stage_cos",          # 7: mean per-layer cos(Delta_curr, Delta_prev) of just-finished stage (or Cycle-1 M4/A4)
    "prev_stage_rel_err",      # 8: mean per-layer rel err of just-finished stage vs prior occ
    "svd32_energy_frac",       # 9: fraction of ||Delta_stage||^2 captured in top-32 physical SVD basis
    "svd32_cos_prev",          # 10: cosine of SVD-32 projections vs prior occ
    "lens_abs_margin",         # 11: |logit_lens(ACTIVE) - logit_lens(VOID)| at boundary k
    "lens_entropy",            # 12: binary entropy of logit_lens prob at boundary k
    "lens_margin_delta",       # 13: margin_k - margin_{k-1}
    "lens_flip_prev",          # 14: 1 if sign(margin_k) != sign(margin_{k-1}) else 0
    "probe_abs_margin",        # 15: train-only linear tuned-lens |margin|
    "probe_entropy",           # 16: train-only linear tuned-lens entropy
    "probe_delta",             # 17: probe_margin_k - probe_margin_{k-1}
    "probe_lens_agree",        # 18: 1 if sign(probe) == sign(lens) else 0
    "probe_flip_prev",         # 19: 1 if sign(probe_k) != sign(probe_{k-1}) else 0
)


def _binary_entropy_from_margin(m: np.ndarray) -> np.ndarray:
    p = 1.0 / (1.0 + np.exp(-np.clip(m, -30.0, 30.0)))
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


class BoundaryBAE(nn.Module):
    """Compact unsupervised Bounded Autoencoder (BAE) on boundary trajectory tokens `[h_proj (64), d_proj (64)] = 128d`.

    Strictly unsupervised (trained ONLY on `train` boundary trajectories with zero task or outcome labels!).
    Uses a fixed seeded orthonormal random sketch `R in R^{H x 64}` (no data leakage, exact O(H*64) runtime = < 0.02 ms!)
    followed by a TopK-16 sparse/bounded latent encoder (`d_in=128 -> d_dict=64 -> TopK(16) -> d_in=128`) plus
    a learned next-boundary transition map `T: R^{64} -> R^{64}` predicting `z_{k+1}` from `z_k`!
    """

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
        if self.topk < self.dict_dim:
            vals, idx = torch.topk(pre, k=self.topk, dim=-1)
            z = torch.zeros_like(pre)
            z.scatter_(-1, idx, vals)
            return z
        return pre

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_seq: [N, K, in_dim]
        z = self.encode(x_seq)
        recon = self.dec(z)
        z_pred_next = self.trans(z[:, :-1, :])
        return z, recon, z_pred_next

    @torch.no_grad()
    def extract_boundary_features(self, x_seq: torch.Tensor) -> np.ndarray:
        """Return online-causal BAE features `[N, K, 4 + dict_dim_pca_or_summary]`:
        Per boundary k:
          - recon_rel_mse: ||x_k - recon_k||^2 / (||x_k||^2 + 1e-8)
          - trans_surprise: ||z_k - T(z_{k-1})||^2 / (||z_k||^2 + 1e-8)  (0 at k=0)
          - latent_drift: ||z_k - z_{k-1}||_2 / (||z_k||_2 + 1e-8)       (0 at k=0)
          - active_l1_norm: ||z_k||_1 / ||z_k||_2
          - plus z_k (dict_dim compressed representation projected to 8 fixed random dims for compact probing -> 12d total)
        """
        self.eval()
        z, recon, z_pred = self.forward(x_seq)
        N, K, D = x_seq.shape
        x_norm2 = x_seq.pow(2).sum(dim=-1).clamp_min(1e-8)
        recon_err = (x_seq - recon).pow(2).sum(dim=-1) / x_norm2  # [N, K]

        z_norm2 = z.pow(2).sum(dim=-1).clamp_min(1e-8)
        z_norm = z_norm2.sqrt()
        trans_err = torch.zeros((N, K), device=x_seq.device)
        lat_drift = torch.zeros((N, K), device=x_seq.device)
        if K > 1:
            trans_err[:, 1:] = (z[:, 1:, :] - z_pred).pow(2).sum(dim=-1) / z_norm2[:, 1:]
            lat_drift[:, 1:] = (z[:, 1:, :] - z[:, :-1, :]).norm(dim=-1) / z_norm[:, 1:]
        sparsity_ratio = z.abs().sum(dim=-1) / z_norm  # [N, K]

        # Deterministic fixed orthonormal 8d readout of z_k (zero extra train leakage)
        gen = torch.Generator(device="cpu").manual_seed(2027911)
        P_z, _ = torch.linalg.qr(torch.randn((self.dict_dim, 8), generator=gen))
        z_proj = z @ P_z.to(x_seq.device)  # [N, K, 8]

        feats = torch.cat(
            [
                recon_err.unsqueeze(-1),
                trans_err.unsqueeze(-1),
                lat_drift.unsqueeze(-1),
                sparsity_ratio.unsqueeze(-1),
                z_proj,
            ],
            dim=-1,
        )
        return feats.cpu().numpy().astype(np.float32)  # [N, K, 12]


def make_fixed_sketch(hidden_dim: int, sketch_dim: int = 64, seed: int = 2027901) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((hidden_dim, sketch_dim)).astype(np.float32)
    q, _ = np.linalg.qr(mat)
    return q[:, :sketch_dim].astype(np.float32)


def train_boundary_bae(
    x_train_seq: np.ndarray,
    *,
    shuffle_visits: bool = False,
    epochs: int = 80,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[BoundaryBAE, dict[str, Any]]:
    """Train BoundaryBAE strictly unsupervised on `train` boundary sequences `[N, K, 128]`.

    If `shuffle_visits=True`, trains the Anti-Goodhart `CTRL_SHUFFLED_BAE` sham with matched
    parameter count and matched token/byte exposure over randomly permuted boundary steps!
    """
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
                # Independent random permutation of K boundary steps per sequence
                xb_s = xb.clone()
                for bi in range(xb.shape[0]):
                    p_k = rng.permutation(K)
                    xb_s[bi] = xb[bi, p_k]
                xb = xb_s
            opt.zero_grad()
            z, rec, zp = model(xb)
            loss_rec = F.mse_loss(rec, xb)
            loss_tr = F.mse_loss(zp, z[:, 1:, :].detach())
            loss = loss_rec + 0.5 * loss_tr
            loss.backward()
            opt.step()
            tokens_exposed += int(xb.shape[0] * K)
            ep_loss += float(loss.item())
            n_b += 1
        final_loss = ep_loss / max(1, n_b)

    model.eval()
    meta = {
        "shuffle_visits": shuffle_visits,
        "trainable_params": sum(p.numel() for p in model.parameters()),
        "epochs": epochs,
        "tokens_exposed": tokens_exposed,
        "bytes_exposed_fp16": tokens_exposed * D * 2,
        "final_loss": round(final_loss, 6),
        "norm_mean": mu.squeeze().tolist(),
        "norm_std": sd.squeeze().tolist(),
    }
    return model, meta


def fit_tuned_lens_probes(
    h_train: np.ndarray,
    y_train: np.ndarray,
    h_eval_dict: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Fit train-only L2 logistic tuned-lens probes at each boundary `k in 0..K-1` (zero leakage!).

    `h_train`: `[N_tr, K, H]`, `y_train`: `[N_tr]` (binary 0/1 full-depth prediction or GT on train).
    Returns per-split probe signed margins `[N_sp, K]` and serializable probe weights for live CUDA gating!
    """
    N_tr, K, H = h_train.shape
    margins_out: dict[str, np.ndarray] = {sp: np.zeros((arr.shape[0], K), dtype=np.float32) for sp, arr in h_eval_dict.items()}
    probe_params: list[dict[str, Any]] = []
    for k in range(K):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(h_train[:, k, :].astype(np.float32))
        clf = LogisticRegression(C=0.05, max_iter=1000, random_state=42 + k)
        clf.fit(X_tr, y_train)
        for sp, arr in h_eval_dict.items():
            Xs = scaler.transform(arr[:, k, :].astype(np.float32))
            margins_out[sp][:, k] = clf.decision_function(Xs).astype(np.float32)
        # Fold scaler into a single linear vector w_eff, b_eff for O(H) live CUDA inference!
        w_eff = (clf.coef_[0] / scaler.scale_).astype(np.float32)
        b_eff = float(clf.intercept_[0] - np.dot(clf.coef_[0], scaler.mean_ / scaler.scale_))
        probe_params.append({"boundary_idx": k, "w_eff": w_eff, "b_eff": b_eff})
    return margins_out, probe_params


def fit_boundary_reliability_clf(
    X_train: np.ndarray,
    y_safe_train: np.ndarray,
    root_ids_train: list[str],
) -> tuple[StandardScaler, LogisticRegression, float]:
    """Fit L2 logistic reliability classifier (`P(safe_reuse | boundary_obs)`) via 5-fold root-grouped CV on `train`."""
    uniq_roots = sorted(set(root_ids_train))
    root_to_fold = {r: (i % 5) for i, r in enumerate(uniq_roots)}
    folds = np.array([root_to_fold[r] for r in root_ids_train])

    scaler = StandardScaler().fit(X_train)
    Xs = scaler.transform(X_train)

    if len(np.unique(y_safe_train)) < 2:
        # Degenerate all-safe or all-unsafe boundary on train
        clf = LogisticRegression(C=1.0, max_iter=500)
        # Add tiny synthetic opposite row strictly to keep API uniform, never used if constant
        X_aug = np.vstack([Xs, np.zeros((1, Xs.shape[1]), dtype=Xs.dtype)])
        y_aug = np.append(y_safe_train, 1 - int(y_safe_train[0]))
        clf.fit(X_aug, y_aug)
        return scaler, clf, 1.0

    best_c, best_ll = 0.3, -1e9
    for c_val in (0.01, 0.05, 0.1, 0.3, 1.0, 3.0):
        lls = []
        for f in range(5):
            tr_m = folds != f
            va_m = folds == f
            if len(np.unique(y_safe_train[tr_m])) < 2:
                continue
            m = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
            m.fit(Xs[tr_m], y_safe_train[tr_m])
            p = np.clip(m.predict_proba(Xs[va_m])[:, 1], 1e-6, 1.0 - 1e-6)
            yv = y_safe_train[va_m]
            lls.append(float(np.mean(yv * np.log(p) + (1.0 - yv) * np.log(1.0 - p))))
        score = float(np.mean(lls)) if lls else -1e9
        if score > best_ll:
            best_ll = score
            best_c = c_val

    clf = LogisticRegression(C=best_c, max_iter=1000, random_state=42)
    clf.fit(Xs, y_safe_train)
    return scaler, clf, best_c


# ---------------------------------------------------------------------------
# Online-Causal Sequential Policy Execution, Calibration & Paired Root Stats
# ---------------------------------------------------------------------------

def apply_sequential_threshold_policy(
    scores_nk: np.ndarray,
    thresholds_k: Sequence[float],
    tail_preds_nk: np.ndarray,
    full_preds_n: np.ndarray,
    *,
    gross_saved_k: Sequence[int] = BOUNDARY_GROSS_SAVED,
    overhead_per_eval: float = 0.0,
) -> dict[str, Any]:
    """Execute sequential online-causal Caterpillar policy across boundaries `k = 0..K-1`.

    At boundary `k`, if `scores_nk[i, k] >= thresholds_k[k]`, prompt `i` REUSES the remaining Cycle-2 tail
    (saving `gross_saved_k[k]` visits) and stops evaluating further boundaries. Otherwise it REQUIRES EXACT
    RECOMPUTATION of the next stage and proceeds to boundary `k+1` (or runs `FULL_EXACT` if all `k` fail).
    """
    N, K = scores_nk.shape
    chosen_k = np.full(N, K, dtype=np.int32)  # K means FULL_EXACT (0 saved)
    preds = full_preds_n.copy()
    gross_saved = np.zeros(N, dtype=np.float64)
    n_evals = np.zeros(N, dtype=np.int32)

    for i in range(N):
        for k in range(K):
            n_evals[i] += 1
            if scores_nk[i, k] >= thresholds_k[k]:
                chosen_k[i] = k
                preds[i] = tail_preds_nk[i, k]
                gross_saved[i] = float(gross_saved_k[k])
                break

    net_saved = gross_saved - n_evals * float(overhead_per_eval)
    return {
        "chosen_k": chosen_k,
        "preds": preds,
        "gross_saved": gross_saved,
        "net_saved": net_saved,
        "n_evals": n_evals,
    }


def calibrate_single_threshold_for_budget(
    scores_cal: np.ndarray,
    tail_preds_cal: np.ndarray,
    full_preds_cal: np.ndarray,
    target_saved: float,
    *,
    gross_saved_k: Sequence[int] = BOUNDARY_GROSS_SAVED,
    overhead_per_eval: float = 0.0,
) -> float:
    """Find scalar threshold `tau` (applied uniformly across `k=0..K-1`) whose `cal` mean net saved visits
    closest matches `target_saved` (ties broken by higher exact agreement on `cal`)."""
    flat = np.unique(np.concatenate([scores_cal.ravel(), np.array([-1e9, 1e9])]))
    if len(flat) > 400:
        flat = np.unique(np.quantile(scores_cal.ravel(), np.linspace(0.0, 1.0, 300)))
        flat = np.concatenate([[-1e9], flat, [1e9]])

    best_tau = 1e9
    best_key = (1e9, 1e9)
    for tau in flat:
        res = apply_sequential_threshold_policy(
            scores_cal, [float(tau)] * scores_cal.shape[1], tail_preds_cal, full_preds_cal,
            gross_saved_k=gross_saved_k, overhead_per_eval=overhead_per_eval,
        )
        m_net = float(np.mean(res["net_saved"]))
        disagr = float(np.mean(res["preds"] != full_preds_cal))
        key = (abs(m_net - target_saved), disagr)
        if key < best_key:
            best_key = key
            best_tau = float(tau)
    return best_tau


def calibrate_conformal_threshold(
    scores_cal: np.ndarray,
    tail_preds_cal: np.ndarray,
    full_preds_cal: np.ndarray,
    root_ids_cal: list[str],
    *,
    alpha: float,
    mode: str = "empirical_play",
    delta: float = 0.10,
    gross_saved_k: Sequence[int] = BOUNDARY_GROSS_SAVED,
    overhead_per_eval: float = 0.0,
) -> float:
    """Calibrate scalar threshold `tau` strictly on `cal` to maximize net saved visits while keeping
    disagreement risk <= `alpha` (`empirical_play` split-conformal OR `clopper_pearson_root` UCB <= alpha)."""
    flat = np.unique(scores_cal.ravel())
    if len(flat) > 400:
        flat = np.unique(np.quantile(flat, np.linspace(0.0, 1.0, 300)))
    cands = np.concatenate([flat, [1e9]])

    uniq_roots = sorted(set(root_ids_cal))
    n_roots = len(uniq_roots)
    root_to_idxs = {r: [i for i, rr in enumerate(root_ids_cal) if rr == r] for r in uniq_roots}

    best_tau = 1e9
    best_net = -1e9
    for tau in cands:
        res = apply_sequential_threshold_policy(
            scores_cal, [float(tau)] * scores_cal.shape[1], tail_preds_cal, full_preds_cal,
            gross_saved_k=gross_saved_k, overhead_per_eval=overhead_per_eval,
        )
        m_net = float(np.mean(res["net_saved"]))
        if mode == "empirical_play":
            # Finite-sample split-conformal play-level upper bound: (k + 1) / (N + 1) <= alpha
            k_bad = int(np.sum(res["preds"] != full_preds_cal))
            risk = (k_bad + 1.0) / (len(full_preds_cal) + 1.0)
            ok = risk <= alpha
        elif mode == "clopper_pearson_root":
            # Root-level exact Clopper-Pearson upper confidence bound <= alpha at confidence 1 - delta
            k_bad_roots = sum(
                1 for r, idxs in root_to_idxs.items() if any(res["preds"][i] != full_preds_cal[i] for i in idxs)
            )
            ucb = 1.0 if k_bad_roots == n_roots else float(beta_dist.ppf(1.0 - delta, k_bad_roots + 1, n_roots - k_bad_roots))
            ok = ucb <= alpha
        else:
            raise ValueError(mode)
        if ok and m_net > best_net:
            best_net = m_net
            best_tau = float(tau)
    return best_tau


def paired_root_contrast(
    vals_a_per_root: Sequence[float],
    vals_b_per_root: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired root-cluster bootstrap 95% CI, W/T/L, exact two-sided sign test, and Wilcoxon p."""
    a = np.asarray(vals_a_per_root, dtype=np.float64)
    b = np.asarray(vals_b_per_root, dtype=np.float64)
    diffs = a - b
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    wins = int(np.sum(diffs > 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    ties = int(n - wins - losses)
    sign_p = float(binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0
    nz = diffs[np.abs(diffs) > 1e-12]
    wilc_p = float(wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    return {
        "n_roots": n,
        "mean_diff": round(float(np.mean(diffs)), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "sign_p": round(sign_p, 8),
        "wilcoxon_p": round(wilc_p, 8),
    }


def holm_bonferroni(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 8)
    return adj
