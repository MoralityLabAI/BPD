"""Statistical evaluation, multiplicity control, and read-only behavioral code probes for BAE-01.

Implements:
- Paired item/root-level bootstrap 95% confidence intervals and Wilcoxon signed-rank tests.
- Holm-Bonferroni family-wise error rate adjustment.
- Read-only stored-code behavioral probes (L2 logistic regression for oracle correctness and
  ridge regression for clean answer-token logit margin & entropy), fitted strictly on `train`
  and evaluated on `dev` / `sealed_confirm`.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler


def paired_difference_stats(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Paired statistics for `diff = a - b` across independent roots/items."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    assert va.shape == vb.shape and va.ndim == 1
    diff = va - vb
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])

    if np.all(np.abs(diff) < 1e-15):
        p_val = 1.0
    else:
        try:
            _, p_val = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            p_val = float(p_val)
        except Exception:
            p_val = 1.0

    return {
        "n_units": int(n),
        "mean_a": round(float(np.mean(va)), 6),
        "mean_b": round(float(np.mean(vb)), 6),
        "mean_diff_a_minus_b": round(float(np.mean(diff)), 6),
        "median_diff_a_minus_b": round(float(np.median(diff)), 6),
        "ci95_lo": round(float(ci_lo), 6),
        "ci95_hi": round(float(ci_hi), 6),
        "wilcoxon_p": round(p_val, 6),
        "frac_a_lt_b": round(float(np.mean(va < vb)), 5),
        "frac_a_gt_b": round(float(np.mean(va > vb)), 5),
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank_idx, (name, p) in enumerate(items):
        val = min(1.0, (m - rank_idx) * float(p))
        running_max = max(running_max, val)
        adj[name] = round(running_max, 6)
    return adj


def evaluate_readonly_behavioral_probes(
    Z_train: np.ndarray,
    y_corr_train: np.ndarray,
    y_margin_train: np.ndarray,
    y_ent_train: np.ndarray,
    Z_eval: np.ndarray,
    y_corr_eval: np.ndarray,
    y_margin_eval: np.ndarray,
    y_ent_eval: np.ndarray,
) -> dict[str, Any]:
    """Fit read-only linear probes on stored compressed codes Z (train -> eval).

    Measures how faithfully the stored compressed code retains independently observable benign
    behavior (oracle correctness, clean top-1 logit margin, clean entropy) compared to full state.
    """
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xtr = scaler.fit_transform(np.asarray(Z_train, dtype=np.float64))
    Xev = scaler.transform(np.asarray(Z_eval, dtype=np.float64))

    yc_tr = np.asarray(y_corr_train, dtype=np.int64)
    yc_ev = np.asarray(y_corr_eval, dtype=np.int64)
    ym_tr = np.asarray(y_margin_train, dtype=np.float64)
    ym_ev = np.asarray(y_margin_eval, dtype=np.float64)
    ye_tr = np.asarray(y_ent_train, dtype=np.float64)
    ye_ev = np.asarray(y_ent_eval, dtype=np.float64)

    out: dict[str, Any] = {"code_feature_dim": int(Xtr.shape[1])}
    if len(np.unique(yc_tr)) >= 2 and len(np.unique(yc_ev)) >= 2:
        clf = LogisticRegression(C=0.1, max_iter=500, random_state=42)
        clf.fit(Xtr, yc_tr)
        probs = clf.predict_proba(Xev)[:, 1]
        out["oracle_correct_auroc"] = round(float(roc_auc_score(yc_ev, probs)), 5)
        out["oracle_correct_brier"] = round(float(brier_score_loss(yc_ev, probs)), 5)
    else:
        out["oracle_correct_auroc"] = None
        out["oracle_correct_brier"] = None

    reg_m = Ridge(alpha=10.0)
    reg_m.fit(Xtr, ym_tr)
    pred_m = reg_m.predict(Xev)
    out["margin_mae"] = round(float(mean_absolute_error(ym_ev, pred_m)), 5)
    out["margin_r2"] = round(
        float(1.0 - np.sum((ym_ev - pred_m) ** 2) / max(float(np.sum((ym_ev - ym_ev.mean()) ** 2)), 1e-12)),
        5,
    )

    reg_e = Ridge(alpha=10.0)
    reg_e.fit(Xtr, ye_tr)
    pred_e = reg_e.predict(Xev)
    out["entropy_mae"] = round(float(mean_absolute_error(ye_ev, pred_e)), 5)
    out["entropy_r2"] = round(
        float(1.0 - np.sum((ye_ev - pred_e) ** 2) / max(float(np.sum((ye_ev - ye_ev.mean()) ** 2)), 1e-12)),
        5,
    )
    return out
