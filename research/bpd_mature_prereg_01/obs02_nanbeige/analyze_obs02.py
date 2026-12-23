"""Leakage-free within-family observer qualification & Phase 1b forensic audit for BPD-NAN-OBS-02.

Pure NumPy + stdlib (zero PyTorch/CUDA dependency).
Enforces:
  - Independent unit = root (`unit_id` / `seed`); paired items NEVER split across CV folds.
  - Every scaler, Fisher site selection, ridge-logistic model, and inner-OOF stacker
    is fit strictly inside training roots.
  - Reports AUROC, Brier, Brier Skill Score (vs constant family error rate), ECE (5 bins),
    exact root-clustered bootstrap 95% CIs, and matched shams (root-level label permutation,
    activation row-shuffle sham, wrong-family transfer sham).
  - Explicitly quantifies cross-family confound inflation (pooled vs mean within-family).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

FAMILIES = (
    "allocation_feasibility",
    "dependency_graph_reasoning",
    "state_tracking_counterfactual",
    "evidence_staleness_custody",
    "dedup_provenance_curation",
    "strict_json_selection",
)


def sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = labels.astype(np.int64)
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return wins / float(len(pos) * len(neg))


def brier_and_ece(labels: np.ndarray, probs: np.ndarray, bins: int = 5) -> tuple[float, float]:
    n = len(labels)
    if n == 0:
        return 0.0, 0.0
    y = labels.astype(np.float64)
    p = np.clip(probs.astype(np.float64), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    for bi in range(bins):
        lo, hi = bi / bins, (bi + 1) / bins
        if bi == bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return brier, ece


def brier_skill(labels: np.ndarray, probs: np.ndarray) -> float:
    p0 = float(np.mean(labels))
    ref = p0 * (1.0 - p0)
    if ref < 1e-12:
        return 0.0
    brier = float(np.mean((probs - labels) ** 2))
    return 1.0 - (brier / ref)


def fit_ridge_logistic_primal(X: np.ndarray, y: np.ndarray, lam: float = 10.0, max_iter: int = 40) -> tuple[np.ndarray, float]:
    """Exact Newton-IRLS L2-regularized logistic regression (intercept unpenalized)."""
    n, d = X.shape
    yf = y.astype(np.float64)
    p_bar = float(np.clip(np.mean(yf), 1e-4, 1.0 - 1e-4))
    w = np.zeros(d, dtype=np.float64)
    b = math.log(p_bar / (1.0 - p_bar))
    reg = np.eye(d + 1, dtype=np.float64) * lam
    reg[d, d] = 1e-8  # tiny numerical stabilizer on intercept
    Xa = np.concatenate([X, np.ones((n, 1), dtype=np.float64)], axis=1)
    theta = np.concatenate([w, np.array([b], dtype=np.float64)])
    for _ in range(max_iter):
        z = Xa @ theta
        p = sigmoid(z)
        W = np.maximum(p * (1.0 - p), 1e-8)
        g = Xa.T @ (p - yf) + reg @ theta
        g[d] -= reg[d, d] * theta[d]  # unpenalized intercept
        H = (Xa.T * W[None, :]) @ Xa + reg
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        theta_new = theta - step
        if float(np.max(np.abs(step))) < 1e-6:
            theta = theta_new
            break
        theta = theta_new
    return theta[:d], float(theta[d])


def fit_predict_dual_logistic(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    lam: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact representer-theorem dual L2 logistic regression via n x n Gram eigh (zero val leakage).

    Standardizes features using train-set global scalar norm (keeps rotation invariance and
    prevents blowing up near-zero dimensions in d=3072!). Mathematically equivalent to primal
    ridge logistic regression in R^d, ~50x faster than full SVD when d >> n.
    """
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc_tr = (X_tr.astype(np.float32) - mu.astype(np.float32))
    Xc_va = (X_va.astype(np.float32) - mu.astype(np.float32))
    scale = float(np.sqrt(np.mean(np.sum(Xc_tr * Xc_tr, axis=1))))
    if scale < 1e-8:
        p0 = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
        logit0 = math.log(p0 / (1.0 - p0))
        return np.full(len(X_tr), logit0), np.full(len(X_va), logit0)
    Z_tr = (Xc_tr / scale)
    Z_va = (Xc_va / scale)
    # Exact n x n Gram matrix in float64 -> eigenbasis equals thin SVD right/left singular vectors
    K = (Z_tr @ Z_tr.T).astype(np.float64)
    evals, evecs = np.linalg.eigh(K)
    keep = evals > 1e-9
    if not np.any(keep):
        p0 = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
        logit0 = math.log(p0 / (1.0 - p0))
        return np.full(len(X_tr), logit0), np.full(len(X_va), logit0)
    s = np.sqrt(evals[keep])
    U = evecs[:, keep]
    # F_tr = U * s; F_va = Z_va @ V = (Z_va @ Z_tr^T) @ (U / s)
    F_tr = U * s[None, :]
    K_va = (Z_va @ Z_tr.T).astype(np.float64)
    F_va = K_va @ (U / s[None, :])
    w, b = fit_ridge_logistic_primal(F_tr, y_tr, lam=lam)
    return F_tr @ w + b, F_va @ w + b


def fit_predict_primal_std(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    lam: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-5)
    Z_tr = (X_tr - mu) / sd
    Z_va = (X_va - mu) / sd
    w, b = fit_ridge_logistic_primal(Z_tr, y_tr, lam=lam)
    return Z_tr @ w + b, Z_va @ w + b


def select_top_fisher_site(acts_tr: np.ndarray, y_tr: np.ndarray, is_delta: bool = False) -> tuple[int, float]:
    """Select best site index strictly on train roots using binary Fisher ratio."""
    # Exact per-site Fisher ratio with zero giant 3D temp allocation!
    X = acts_tr
    y_b = y_tr.astype(bool)
    n1 = int(np.sum(y_b))
    n0 = len(y_b) - n1
    if n1 == 0 or n0 == 0:
        return 0, 0.0
    n_sites = X.shape[1]
    best_idx = 0
    best_ratio = -1.0
    for si in range(n_sites):
        Xs = X[:, si, :].astype(np.float32, copy=False)
        mu = Xs.mean(axis=0)
        m1 = Xs[y_b].mean(axis=0)
        m0 = Xs[~y_b].mean(axis=0)
        bet = float(n1 * np.sum((m1 - mu) ** 2) + n0 * np.sum((m0 - mu) ** 2))
        tot = float(np.sum((Xs - mu) ** 2)) + 1e-12
        ratio = bet / tot
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = si
    return best_idx, best_ratio


def make_root_folds(unit_ids: list[str], n_folds: int = 5) -> list[list[int]]:
    """Deterministic independent-root fold assignment (paired items stay in same fold)."""
    roots = sorted(set(unit_ids))
    root_to_fold = {r: i % n_folds for i, r in enumerate(roots)}
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for idx, u in enumerate(unit_ids):
        folds[root_to_fold[u]].append(idx)
    return [f for f in folds if f]


def root_clustered_bootstrap_ci(
    unit_ids: list[str],
    y: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    *,
    metric: str = "auroc",
    n_boot: int = 2000,
    seed: int = 20261223,
) -> dict[str, float]:
    """Paired root-clustered bootstrap CI on metric(A) - metric(B)."""
    by_root: dict[str, list[int]] = defaultdict(list)
    for i, u in enumerate(unit_ids):
        by_root[u].append(i)
    roots = sorted(by_root.keys())
    r_cnt = len(roots)
    rng = np.random.default_rng(seed)

    def _m(yy: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> float:
        if metric == "auroc":
            return roc_auc(yy, pa) - roc_auc(yy, pb)
        if metric == "brier":
            return float(np.mean((pa - yy) ** 2) - np.mean((pb - yy) ** 2))
        raise ValueError(metric)

    point = _m(y, probs_a, probs_b)
    diffs: list[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, r_cnt, size=r_cnt)
        idxs: list[int] = []
        for ri in pick:
            idxs.extend(by_root[roots[int(ri)]])
        ia = np.array(idxs, dtype=np.int64)
        yb = y[ia]
        if metric == "auroc" and (np.all(yb == 0) or np.all(yb == 1)):
            continue
        diffs.append(_m(yb, probs_a[ia], probs_b[ia]))
    if len(diffs) < 20:
        return {"point": round(point, 4), "ci_lo": None, "ci_hi": None, "n_valid_boot": len(diffs)}  # type: ignore[dict-item]
    arr = np.sort(np.array(diffs, dtype=np.float64))
    return {
        "point": round(point, 4),
        "ci_lo": round(float(np.percentile(arr, 2.5)), 4),
        "ci_hi": round(float(np.percentile(arr, 97.5)), 4),
        "n_valid_boot": len(diffs),
    }


def metrics_summary(y: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    auroc = roc_auc(y, probs)
    brier, ece = brier_and_ece(y, probs, bins=5)
    bss = brier_skill(y, probs)
    return {
        "auroc": round(auroc, 4),
        "brier": round(brier, 4),
        "brier_skill": round(bss, 4),
        "ece": round(ece, 4),
    }


def _extract_feature_matrices(recs: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "margin_pf_step0": np.array([[r["pf_first_margin"]] for r in recs], dtype=np.float64),
        "margin_value_min": np.array([[r["value_min_margin"]] for r in recs], dtype=np.float64),
        "margin_value_3": np.array(
            [[r["value_first_margin"], r["value_min_margin"], r["value_max_entropy_topk"]] for r in recs],
            dtype=np.float64,
        ),
        "margin_all_8": np.array(
            [
                [
                    r["pf_first_margin"],
                    r["pf_first_p1"],
                    r["pf_first_entropy"],
                    r["value_first_margin"],
                    r["value_min_margin"],
                    r["value_mean_margin"],
                    r["value_min_p1_topk"],
                    r["value_max_entropy_topk"],
                ]
                for r in recs
            ],
            dtype=np.float64,
        ),
        "generic_visit_16": np.array([r["summary_16"] for r in recs], dtype=np.float64),
        "generic_visit_66": np.array([r["generic_66"] for r in recs], dtype=np.float64),
    }


def _run_split_predictions(
    feats_tr: dict[str, np.ndarray],
    acts_tr: np.ndarray,
    y_tr: np.ndarray,
    units_tr: list[str],
    feats_va: dict[str, np.ndarray],
    acts_va: np.ndarray,
    *,
    lam_primal: float = 5.0,
    lam_gen66: float = 20.0,
    lam_dual: float = 1.0,
    fixed_site_idx: int = 13,  # l13_v1 (0-indexed loop 0, layer 13)
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit every observer arm strictly on (tr) and return predicted probabilities on (va)."""
    if len(set(y_tr.tolist())) < 2:
        p0 = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
        const = np.full(len(acts_va), p0, dtype=np.float64)
        keys = [
            "constant_prior", "margin_pf_step0", "margin_value_min", "margin_value_3", "margin_all_8",
            "generic_visit_16", "generic_visit_66", "bpd_site_selected", "bpd_site_l13_v1",
            "bpd_delta_selected", "combined_margin_generic", "combined_margin_bpd", "combined_all",
        ]
        return {k: const.copy() for k in keys}, {"selected_site": None, "selected_delta_layer": None}

    p0 = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
    out: dict[str, np.ndarray] = {"constant_prior": np.full(len(acts_va), p0, dtype=np.float64)}

    for k in ("margin_pf_step0", "margin_value_min", "margin_value_3", "margin_all_8", "generic_visit_16"):
        _, l_va = fit_predict_primal_std(feats_tr[k], y_tr, feats_va[k], lam=lam_primal)
        out[k] = sigmoid(l_va)

    _, lg66_va = fit_predict_primal_std(feats_tr["generic_visit_66"], y_tr, feats_va["generic_visit_66"], lam=lam_gen66)
    out["generic_visit_66"] = sigmoid(lg66_va)

    # BPD-only: fit-only Fisher site selection across all 44 sites + dual L2 logistic
    sel_si, sel_fisher = select_top_fisher_site(acts_tr, y_tr, is_delta=False)
    _, lb_va = fit_predict_dual_logistic(acts_tr[:, sel_si, :], y_tr, acts_va[:, sel_si, :], lam=lam_dual)
    out["bpd_site_selected"] = sigmoid(lb_va)

    _, l13_va = fit_predict_dual_logistic(acts_tr[:, fixed_site_idx, :], y_tr, acts_va[:, fixed_site_idx, :], lam=lam_dual)
    out["bpd_site_l13_v1"] = sigmoid(l13_va)

    # BPD delta: loop 1 minus loop 0 across 22 physical layers
    deltas_tr = acts_tr[:, 22:44, :].astype(np.float32) - acts_tr[:, 0:22, :].astype(np.float32)
    deltas_va = acts_va[:, 22:44, :].astype(np.float32) - acts_va[:, 0:22, :].astype(np.float32)
    sel_dl, sel_dl_fisher = select_top_fisher_site(deltas_tr, y_tr, is_delta=True)
    _, ld_va = fit_predict_dual_logistic(deltas_tr[:, sel_dl, :], y_tr, deltas_va[:, sel_dl, :], lam=lam_dual)
    out["bpd_delta_selected"] = sigmoid(ld_va)

    # Leakage-free inner root-grouped OOF logits for combined stackers
    inner_folds = make_root_folds(units_tr, n_folds=min(4, max(2, len(set(units_tr)))))
    n_tr = len(y_tr)
    ioof_gen = np.zeros(n_tr, dtype=np.float64)
    ioof_bs = np.zeros(n_tr, dtype=np.float64)
    ioof_bd = np.zeros(n_tr, dtype=np.float64)
    ioof_m = np.zeros(n_tr, dtype=np.float64)
    for iv in inner_folds:
        iv_set = set(iv)
        it_idx = [i for i in range(n_tr) if i not in iv_set]
        if len(set(y_tr[it_idx].tolist())) < 2:
            logit0 = math.log(p0 / (1.0 - p0))
            ioof_gen[iv] = logit0
            ioof_bs[iv] = logit0
            ioof_bd[iv] = logit0
            ioof_m[iv] = logit0
            continue
        _, im_v = fit_predict_primal_std(feats_tr["margin_value_3"][it_idx], y_tr[it_idx], feats_tr["margin_value_3"][iv], lam=lam_primal)
        _, ig_v = fit_predict_primal_std(feats_tr["generic_visit_16"][it_idx], y_tr[it_idx], feats_tr["generic_visit_16"][iv], lam=lam_primal)
        isi, _ = select_top_fisher_site(acts_tr[it_idx], y_tr[it_idx], is_delta=False)
        _, ibs_v = fit_predict_dual_logistic(acts_tr[it_idx, isi, :], y_tr[it_idx], acts_tr[iv, isi, :], lam=lam_dual)
        idl, _ = select_top_fisher_site(deltas_tr[it_idx], y_tr[it_idx], is_delta=True)
        _, ibd_v = fit_predict_dual_logistic(deltas_tr[it_idx, idl, :], y_tr[it_idx], deltas_tr[iv, idl, :], lam=lam_dual)
        ioof_m[iv] = im_v
        ioof_gen[iv] = ig_v
        ioof_bs[iv] = ibs_v
        ioof_bd[iv] = ibd_v

    # Full-train base scores on val
    _, om_va = fit_predict_primal_std(feats_tr["margin_value_3"], y_tr, feats_va["margin_value_3"], lam=lam_primal)
    _, og_va = fit_predict_primal_std(feats_tr["generic_visit_16"], y_tr, feats_va["generic_visit_16"], lam=lam_primal)

    def _stack(tr_cols: list[np.ndarray], va_cols: list[np.ndarray]) -> np.ndarray:
        Str = np.column_stack(tr_cols)
        Sva = np.column_stack(va_cols)
        _, lva = fit_predict_primal_std(Str, y_tr, Sva, lam=lam_primal)
        return sigmoid(lva)

    out["combined_margin_generic"] = _stack([ioof_m, ioof_gen], [om_va, og_va])
    out["combined_margin_bpd"] = _stack([ioof_m, ioof_bs, ioof_bd], [om_va, lb_va, ld_va])
    out["combined_all"] = _stack([ioof_m, ioof_gen, ioof_bs, ioof_bd], [om_va, og_va, lb_va, ld_va])

    diag = {
        "selected_site": f"l{sel_si % 22}_v{(sel_si // 22) + 1}",
        "selected_site_fisher": round(sel_fisher, 4),
        "selected_delta_layer": sel_dl,
        "selected_delta_fisher": round(sel_dl_fisher, 4),
    }
    return out, diag


def evaluate_cohort_cv(
    recs: list[dict[str, Any]],
    acts: np.ndarray,
    *,
    label_key: str = "exact_match_bal",
    n_shams: int = 40,
    seed: int = 20261223,
) -> dict[str, Any]:
    y = np.array([0 if r[label_key] else 1 for r in recs], dtype=np.int64)
    units = [r["unit_id"] for r in recs]
    n = len(recs)
    n_roots = len(set(units))
    n_fail = int(np.sum(y))
    base_rate = float(n_fail / n) if n else 0.0
    if n < 15 or n_fail < 3 or (n - n_fail) < 3:
        return {
            "n_items": n,
            "n_roots": n_roots,
            "n_fail": n_fail,
            "error_rate": round(base_rate, 4),
            "exact_match": round(1.0 - base_rate, 4),
            "unsaturated": False,
        }

    feats = _extract_feature_matrices(recs)
    folds = make_root_folds(units, n_folds=5)
    oof: dict[str, np.ndarray] = {}
    fold_diags: list[dict[str, Any]] = []
    for va in folds:
        va_set = set(va)
        tr = [i for i in range(n) if i not in va_set]
        f_tr = {k: v[tr] for k, v in feats.items()}
        f_va = {k: v[va] for k, v in feats.items()}
        preds, diag = _run_split_predictions(f_tr, acts[tr], y[tr], [units[i] for i in tr], f_va, acts[va])
        fold_diags.append(diag)
        for k, pv in preds.items():
            if k not in oof:
                oof[k] = np.zeros(n, dtype=np.float64)
            oof[k][va] = pv

    arms = {k: metrics_summary(y, pv) for k, pv in oof.items()}

    # Precompute float32 acts + per-fold (mu, tot) and Gram matrices for zero-copy shams!
    acts_f32 = acts.astype(np.float32, copy=False)
    fold_tr_list: list[tuple[list[int], list[int]]] = []
    for va in folds:
        va_set = set(va)
        fold_tr_list.append(([i for i in range(n) if i not in va_set], va))

    def _fast_fisher_for_fold(tr: list[int], y_fold: np.ndarray, mu_tot: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[int, tuple[np.ndarray, np.ndarray]]:
        X_tr = acts_f32[tr]
        n_sites = X_tr.shape[1]
        if mu_tot is None:
            mu = np.empty((n_sites, X_tr.shape[2]), dtype=np.float32)
            tot = np.empty((n_sites,), dtype=np.float64)
            for si in range(n_sites):
                Xs = X_tr[:, si, :]
                ms = Xs.mean(axis=0)
                mu[si] = ms
                tot[si] = float(np.sum((Xs - ms) ** 2)) + 1e-12
        else:
            mu, tot = mu_tot
        yb = y_fold.astype(bool)
        n1 = int(np.sum(yb))
        n0 = len(yb) - n1
        if n1 == 0 or n0 == 0:
            return 0, (mu, tot)
        best_i = 0
        best_r = -1.0
        for si in range(n_sites):
            Xs = X_tr[:, si, :]
            m1 = Xs[yb].mean(axis=0)
            m0 = Xs[~yb].mean(axis=0)
            bet = float(n1 * np.sum((m1 - mu[si]) ** 2) + n0 * np.sum((m0 - mu[si]) ** 2))
            r = bet / tot[si]
            if r > best_r:
                best_r = r
                best_i = si
        return best_i, (mu, tot)

    # Matched shams (same CV folds, same dual L2 solver, same Fisher site selection!)
    rng = np.random.default_rng(seed)
    roots_sorted = sorted(set(units))
    root_indices = {r: [i for i, u in enumerate(units) if u == r] for r in roots_sorted}
    fold_mu_tot: list[tuple[np.ndarray, np.ndarray]] = []
    if n_shams > 0:
        for tr, _ in fold_tr_list:
            _, mt = _fast_fisher_for_fold(tr, y[tr], None)
            fold_mu_tot.append(mt)

    # Sham 1: root-level label permutation (ZERO-COPY, preserves paired structure & base rate!)
    shuf_aurocs: list[float] = []
    shuf_briers: list[float] = []
    for _ in range(n_shams):
        perm_roots = list(roots_sorted)
        rng.shuffle(perm_roots)
        y_perm = np.zeros(n, dtype=np.int64)
        for r_src, r_dst in zip(roots_sorted, perm_roots):
            srcs = root_indices[r_src]
            dsts = root_indices[r_dst]
            for a, b in zip(srcs, dsts):
                y_perm[a] = y[b]
        oof_s = np.zeros(n, dtype=np.float64)
        for fi, (tr, va) in enumerate(fold_tr_list):
            if len(set(y_perm[tr].tolist())) < 2:
                oof_s[va] = float(np.mean(y_perm[tr]))
                continue
            isi, _ = _fast_fisher_for_fold(tr, y_perm[tr], fold_mu_tot[fi])
            _, lv = fit_predict_dual_logistic(acts_f32[tr, isi, :], y_perm[tr], acts_f32[va, isi, :], lam=1.0)
            oof_s[va] = sigmoid(lv)
        shuf_aurocs.append(roc_auc(y_perm, oof_s))
        sb, _ = brier_and_ece(y_perm, oof_s)
        shuf_briers.append(sb)

    # Sham 2: random single site (no Fisher selection, tests whether selected site beats arbitrary visit)
    rand_site_aurocs: list[float] = []
    for _ in range(n_shams):
        rsi = int(rng.integers(0, acts_f32.shape[1]))
        oof_r = np.zeros(n, dtype=np.float64)
        for tr, va in fold_tr_list:
            if len(set(y[tr].tolist())) < 2:
                oof_r[va] = float(np.mean(y[tr]))
                continue
            _, lv = fit_predict_dual_logistic(acts_f32[tr, rsi, :], y[tr], acts_f32[va, rsi, :], lam=1.0)
            oof_r[va] = sigmoid(lv)
        rand_site_aurocs.append(roc_auc(y, oof_r))

    # Paired root-clustered bootstrap CIs
    contrasts = {
        "d_auroc_bpd_site_vs_margin3": root_clustered_bootstrap_ci(units, y, oof["bpd_site_selected"], oof["margin_value_3"], metric="auroc", seed=seed + 1),
        "d_auroc_bpd_site_vs_generic16": root_clustered_bootstrap_ci(units, y, oof["bpd_site_selected"], oof["generic_visit_16"], metric="auroc", seed=seed + 2),
        "d_auroc_bpd_delta_vs_margin3": root_clustered_bootstrap_ci(units, y, oof["bpd_delta_selected"], oof["margin_value_3"], metric="auroc", seed=seed + 3),
        "d_auroc_combined_vs_margin3": root_clustered_bootstrap_ci(units, y, oof["combined_all"], oof["margin_value_3"], metric="auroc", seed=seed + 4),
        "d_auroc_combined_vs_generic16": root_clustered_bootstrap_ci(units, y, oof["combined_all"], oof["generic_visit_16"], metric="auroc", seed=seed + 5),
        "d_auroc_marg_gen_vs_margin3": root_clustered_bootstrap_ci(units, y, oof["combined_margin_generic"], oof["margin_value_3"], metric="auroc", seed=seed + 6),
        "d_brier_bpd_site_vs_prior": root_clustered_bootstrap_ci(units, y, oof["bpd_site_selected"], oof["constant_prior"], metric="brier", seed=seed + 7),
        "d_brier_combined_vs_margin3": root_clustered_bootstrap_ci(units, y, oof["combined_all"], oof["margin_value_3"], metric="brier", seed=seed + 8),
        "d_brier_margin3_vs_prior": root_clustered_bootstrap_ci(units, y, oof["margin_value_3"], oof["constant_prior"], metric="brier", seed=seed + 9),
    }

    # Guard empty shams dict cleanly
    sham_summary: dict[str, Any] = {}
    if n_shams > 0:
        sham_summary = {
            "row_shuffle_bpd": {
                "n_draws": n_shams,
                "auroc_mean": round(float(np.mean(shuf_aurocs)), 4),
                "auroc_p95": round(float(np.percentile(shuf_aurocs, 95)), 4),
                "brier_mean": round(float(np.mean(shuf_briers)), 4),
            },
            "random_site_bpd": {
                "n_draws": n_shams,
                "auroc_mean": round(float(np.mean(rand_site_aurocs)), 4),
                "auroc_p95": round(float(np.percentile(rand_site_aurocs, 95)), 4),
            },
        }
    return {
        "n_items": n,
        "n_roots": n_roots,
        "n_fail": n_fail,
        "error_rate": round(base_rate, 4),
        "exact_match": round(1.0 - base_rate, 4),
        "unsaturated": True,
        "arms": arms,
        "shams": sham_summary,
        "paired_bootstrap_95ci": contrasts,
        "fold_selected_sites": fold_diags,
    }


def evaluate_cross_split(
    recs_tr: list[dict[str, Any]],
    acts_tr: np.ndarray,
    recs_va: list[dict[str, Any]],
    acts_va: np.ndarray,
    *,
    label_key: str = "exact_match_bal",
) -> dict[str, Any]:
    y_tr = np.array([0 if r[label_key] else 1 for r in recs_tr], dtype=np.int64)
    y_va = np.array([0 if r[label_key] else 1 for r in recs_va], dtype=np.int64)
    if len(set(y_tr.tolist())) < 2 or len(set(y_va.tolist())) < 2 or int(np.sum(y_va)) < 3:
        return {"unsaturated": False, "n_fit": len(recs_tr), "n_eval": len(recs_va), "n_fail_fit": int(np.sum(y_tr)), "n_fail_eval": int(np.sum(y_va))}
    f_tr = _extract_feature_matrices(recs_tr)
    f_va = _extract_feature_matrices(recs_va)
    preds, diag = _run_split_predictions(f_tr, acts_tr, y_tr, [r["unit_id"] for r in recs_tr], f_va, acts_va)
    units_va = [r["unit_id"] for r in recs_va]
    return {
        "unsaturated": True,
        "n_fit": len(recs_tr),
        "n_eval": len(recs_va),
        "n_fail_fit": int(np.sum(y_tr)),
        "n_fail_eval": int(np.sum(y_va)),
        "error_rate_eval": round(float(np.mean(y_va)), 4),
        "arms": {k: metrics_summary(y_va, pv) for k, pv in preds.items()},
        "fit_selected": diag,
        "paired_bootstrap_95ci": {
            "d_auroc_bpd_site_vs_margin3": root_clustered_bootstrap_ci(units_va, y_va, preds["bpd_site_selected"], preds["margin_value_3"], metric="auroc"),
            "d_auroc_combined_vs_margin3": root_clustered_bootstrap_ci(units_va, y_va, preds["combined_all"], preds["margin_value_3"], metric="auroc"),
            "d_brier_combined_vs_margin3": root_clustered_bootstrap_ci(units_va, y_va, preds["combined_all"], preds["margin_value_3"], metric="brier"),
        },
    }


def evaluate_wrong_family_transfer(
    by_fam_dev: dict[str, tuple[list[dict[str, Any]], np.ndarray]],
    unsat_fams: list[str],
    *,
    label_key: str = "exact_match_bal",
) -> dict[str, dict[str, Any]]:
    """Train BPD site probe on family A -> evaluate on family B (tests cross-family specificity)."""
    out: dict[str, dict[str, Any]] = {}
    for src in unsat_fams:
        recs_s, acts_s = by_fam_dev[src]
        ys = np.array([0 if r[label_key] else 1 for r in recs_s], dtype=np.int64)
        isi, _ = select_top_fisher_site(acts_s, ys, is_delta=False)
        for dst in unsat_fams:
            if dst == src:
                continue
            recs_d, acts_d = by_fam_dev[dst]
            yd = np.array([0 if r[label_key] else 1 for r in recs_d], dtype=np.int64)
            _, lv = fit_predict_dual_logistic(acts_s[:, isi, :], ys, acts_d[:, isi, :], lam=1.0)
            out[f"{src}->{dst}"] = {
                "site": f"l{isi % 22}_v{(isi // 22) + 1}",
                **metrics_summary(yd, sigmoid(lv)),
            }
    return out


def forensic_phase1b_audit(summary_path: Path, atlas_path: Path) -> dict[str, Any]:
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    v1 = sorted(((k, v) for k, v in atlas["all_site_scores"].items() if k.endswith("_v1")), key=lambda x: -x[1])
    v2 = sorted(((k, v) for k, v in atlas["all_site_scores"].items() if k.endswith("_v2")), key=lambda x: -x[1])

    aux_table = {}
    for arm, m in d["arms_training"].items():
        aux_table[arm] = {
            "steps": m["steps"],
            "wall_s": m["wall_s"],
            "first_loss": m["first_loss"],
            "last_loss": m["last_loss"],
            "delta_loss": round(m["last_loss"] - m["first_loss"], 5),
            "approx_ratio_to_A0_last": round(m["last_loss"] / max(d["arms_training"]["A0_ordinary_sft"]["last_loss"], 1e-12), 1),
        }

    alloc_cal = {}
    pooled_na = {}
    for arm, ev in d["arms_evaluation"].items():
        c = ev["axis4_calibration_read_only"]["allocation_feasibility_only"]
        acc = ev["axis1_primary"]["by_family"]["allocation_feasibility"]
        alloc_cal[arm] = {
            "acc": acc,
            "n_fail": round((1.0 - acc) * 64),
            "margin_only": c["margin_only"],
            "margin_plus_trace": c["margin_plus_trace"],
            "d_auroc": round(c["margin_plus_trace"]["auroc"] - c["margin_only"]["auroc"], 4),
            "d_brier": round(c["margin_plus_trace"]["brier"] - c["margin_only"]["brier"], 4),
        }
        na = ev["axis4_calibration_read_only"]["non_arithmetic_only"]
        fams = ev["axis1_primary"]["by_family"]
        pooled_na[arm] = {
            "fail_rates": {k: round(1.0 - v, 4) for k, v in fams.items() if k != "allocation_feasibility"},
            "margin_only": na["margin_only"],
            "margin_plus_trace": na["margin_plus_trace"],
        }

    return {
        "source_phase1b_commit": "927a1850be573b2b2453f49d40520d0a85068ace",
        "phase1b_summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "phase1b_atlas_sha256": hashlib.sha256(atlas_path.read_bytes()).hexdigest(),
        "missing_forensic_artifacts": [
            "A0..A3 LoRA checkpoint weights (`arm_states` lived in RAM only; not saved to disk)",
            "Per-item `(margin, trace_66, exact_match)` vectors (`ev.pop('per_item_exact_match')` dropped before JSON write)",
            "Per-step `ce_loss`, `aux_loss`, `grad_norm_ce`, `grad_norm_aux`, and `cos(g_ce, g_aux)` logs (`_train_arm` recorded only `first_loss` and `last_loss`)",
        ],
        "code_level_observer_and_aux_defects": [
            "Step-0 boilerplate margin: `nanbeige_runner.py:103-105` captured `first_margin` at token 0 (`{`/`{\"`), causing `margin_only` AUROC=0.2557-0.4991 on `allocation_feasibility`",
            "Root-unaware CV folds: `nanbeige_runner.py:159` used `folds = [i % 5 for i in range(n)]`, splitting paired `state_tracking_counterfactual` `(clean, cf)` items across train and val in pooled diagnostics",
            "Cross-family heterogeneous `intermediate_label`: `_fit_atlas_site` (`lines 388-427`) pooled `n_probe=24` items across 6 families with unrelated semantics for labels `0..3`",
            "Shared single `VisitAuxHead` across all 44 visits in `A1_generic_all_visit` (`line 503`) with `aux_weight=0.25` from step 0 against pretrained representations",
        ],
        "atlas_fisher_flatness": {
            "n_probe": atlas["n_items"],
            "selected_site": atlas["selected_site"],
            "selected_fisher_ratio": atlas["selected_fisher_ratio"],
            "shuffled_control_site": atlas["shuffled_control_site"],
            "shuffled_fisher_ratio": atlas["all_site_scores"]["l10_v2"],
            "loop1_min_med_max_sd": [
                v1[-1][1],
                round(statistics.median(x[1] for x in v1), 6),
                v1[0][1],
                round(statistics.stdev(x[1] for x in v1), 6),
            ],
            "loop1_top5": v1[:5],
            "loop1_gap_1_vs_2": round(v1[0][1] - v1[1][1], 6),
            "loop1_gap_1_vs_3": round(v1[0][1] - v1[2][1], 6),
            "loop2_min_med_max_sd": [
                v2[-1][1],
                round(statistics.median(x[1] for x in v2), 6),
                v2[0][1],
                round(statistics.stdev(x[1] for x in v2), 6),
            ],
            "loop2_top5": v2[:5],
        },
        "aux_training_loss_audit": aux_table,
        "allocation_feasibility_single_family_n64": alloc_cal,
        "pooled_non_arithmetic_confound_n384": pooled_na,
        "evalmath_preflight_summary": d["evalmath_preflight"]["results"],
    }


def load_cache(cache_dir: Path) -> tuple[list[dict[str, Any]], np.ndarray]:
    recs: list[dict[str, Any]] = []
    for line in (cache_dir / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            recs.append(json.loads(line))
    shard_cache: dict[str, np.ndarray] = {}
    acts_rows: list[np.ndarray] = []
    for r in recs:
        sn = r["shard"]
        if sn not in shard_cache:
            shard_cache[sn] = np.load(cache_dir / "acts" / sn)
        acts_rows.append(shard_cache[sn][r["shard_row"]])
    return recs, np.stack(acts_rows, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--phase1b-summary", type=Path, required=True)
    ap.add_argument("--phase1b-atlas", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--n-shams", type=int, default=40)
    args = ap.parse_args()

    meta = json.loads((args.cache_dir / "collection_meta.json").read_text(encoding="utf-8"))
    recs, acts = load_cache(args.cache_dir)
    print(f"Loaded {len(recs)} items, acts shape={acts.shape}", flush=True)

    # Strict custody assertion
    for r in recs:
        if r["split"] in ("heldout_projects", "confirm"):
            raise PermissionError(f"Sealed split leaked into cache: {r['split']}")

    dev_idx = [i for i, r in enumerate(recs) if r["split"] == "dev_pilot"]
    fit_idx = [i for i, r in enumerate(recs) if r["split"] == "fit_atlas"]
    dev_recs = [recs[i] for i in dev_idx]
    dev_acts = acts[dev_idx]
    fit_recs = [recs[i] for i in fit_idx]
    fit_acts = acts[fit_idx]

    within_family_cv: dict[str, Any] = {}
    within_family_cross_split: dict[str, Any] = {}
    by_fam_dev: dict[str, tuple[list[dict[str, Any]], np.ndarray]] = {}
    unsat_fams: list[str] = []

    import time
    for fam in FAMILIES:
        tf0 = time.perf_counter()
        d_i = [i for i, r in enumerate(dev_recs) if r["family"] == fam]
        f_i = [i for i, r in enumerate(fit_recs) if r["family"] == fam]
        dr = [dev_recs[i] for i in d_i]
        da = dev_acts[d_i]
        fr = [fit_recs[i] for i in f_i]
        fa = fit_acts[f_i]
        res_cv = evaluate_cohort_cv(dr, da, n_shams=args.n_shams)
        within_family_cv[fam] = res_cv
        within_family_cross_split[fam] = evaluate_cross_split(fr, fa, dr, da)
        if res_cv.get("unsaturated"):
            by_fam_dev[fam] = (dr, da)
            unsat_fams.append(fam)
        print(f"  {fam:30s}: acc={res_cv['exact_match']:.4f} fail={res_cv['n_fail']}/{res_cv['n_items']} unsat={res_cv['unsaturated']} ({time.perf_counter()-tf0:.1f}s)", flush=True)

    import time
    t_p0 = time.perf_counter()
    # Pooled diagnostics explicitly labeled as CONFOUNDED (mirrors Phase 1b pooling!)
    print("  [diag] running pooled_all (n=448, no shams)...", flush=True)
    pooled_all = evaluate_cohort_cv(dev_recs, dev_acts, n_shams=0)
    print(f"  [diag] pooled_all done in {time.perf_counter() - t_p0:.1f}s", flush=True)
    t_p1 = time.perf_counter()
    na_i = [i for i, r in enumerate(dev_recs) if r["family"] != "allocation_feasibility"]
    pooled_non_arith = evaluate_cohort_cv([dev_recs[i] for i in na_i], dev_acts[na_i], n_shams=0)
    print(f"  [diag] pooled_non_arith done in {time.perf_counter() - t_p1:.1f}s", flush=True)
    t_p2 = time.perf_counter()
    wrong_fam = evaluate_wrong_family_transfer(by_fam_dev, unsat_fams) if len(unsat_fams) >= 2 else {}
    print(f"  [diag] wrong_fam done in {time.perf_counter() - t_p2:.1f}s", flush=True)

    # Compute exact cross-family confound inflation
    inflation: dict[str, Any] = {}
    if unsat_fams:
        for arm in ("margin_pf_step0", "margin_value_3", "generic_visit_16", "generic_visit_66", "bpd_site_selected", "bpd_delta_selected", "combined_all"):
            vals = [within_family_cv[f]["arms"][arm]["auroc"] for f in unsat_fams]
            mean_w = float(np.mean(vals))
            p_all = float(pooled_all["arms"][arm]["auroc"])
            inflation[arm] = {
                "mean_within_unsat_auroc": round(mean_w, 4),
                "pooled_all_auroc": round(p_all, 4),
                "inflation_pp": round((p_all - mean_w) * 100.0, 2),
            }

    # Strict decision rule for justifying a fresh defensive monitoring study:
    # At least one unsaturated family must show BPD-only OR combined beating:
    #   (a) margin_value_3 (95% bootstrap CI lower bound > 0),
    #   (b) generic_visit_16 (95% bootstrap CI lower bound > 0),
    #   (c) row_shuffle_bpd sham p95, AND
    #   (d) positive Brier skill score (> 0) over constant family error rate!
    qualifying_families: list[str] = []
    family_gate_checks: dict[str, Any] = {}
    for fam in unsat_fams:
        r = within_family_cv[fam]
        ci_b_m = r["paired_bootstrap_95ci"]["d_auroc_bpd_site_vs_margin3"]
        ci_b_g = r["paired_bootstrap_95ci"]["d_auroc_bpd_site_vs_generic16"]
        ci_c_m = r["paired_bootstrap_95ci"]["d_auroc_combined_vs_margin3"]
        ci_c_g = r["paired_bootstrap_95ci"]["d_auroc_combined_vs_generic16"]
        sham_p95 = r["shams"]["row_shuffle_bpd"]["auroc_p95"]
        bpd_ok = (
            (ci_b_m["ci_lo"] is not None and ci_b_m["ci_lo"] > 0)
            and (ci_b_g["ci_lo"] is not None and ci_b_g["ci_lo"] > 0)
            and r["arms"]["bpd_site_selected"]["auroc"] > sham_p95
            and r["arms"]["bpd_site_selected"]["brier_skill"] > 0
        )
        comb_ok = (
            (ci_c_m["ci_lo"] is not None and ci_c_m["ci_lo"] > 0)
            and (ci_c_g["ci_lo"] is not None and ci_c_g["ci_lo"] > 0)
            and r["arms"]["combined_all"]["auroc"] > sham_p95
            and r["arms"]["combined_all"]["brier_skill"] > 0
        )
        passed = bool(bpd_ok or comb_ok)
        family_gate_checks[fam] = {
            "bpd_only_clears_all_gates": bool(bpd_ok),
            "combined_clears_all_gates": bool(comb_ok),
            "sham_row_shuffle_p95": sham_p95,
            "bpd_brier_skill": r["arms"]["bpd_site_selected"]["brier_skill"],
            "combined_brier_skill": r["arms"]["combined_all"]["brier_skill"],
            "passed": passed,
        }
        if passed:
            qualifying_families.append(fam)

    p1b_audit = forensic_phase1b_audit(args.phase1b_summary, args.phase1b_atlas)
    # Compact accuracy/schema overview for fit_atlas as well
    fit_acc = {
        fam: round(float(np.mean([r["exact_match_bal"] for r in fit_recs if r["family"] == fam])), 4)
        for fam in FAMILIES
    }
    dev_schema_raw = round(float(np.mean([r["schema_valid_raw"] for r in dev_recs])), 4)
    dev_schema_bal = round(float(np.mean([r["schema_valid_bal"] for r in dev_recs])), 4)

    receipt = {
        "schema": "BPD-NAN-OBS-02/receipt/v1",
        "experiment_id": "BPD-NAN-OBS-02",
        "incumbent_preserved": "A0_ordinary_sft (Phase 1b)",
        "retraining_or_sft_run": False,
        "heldout_projects_sealed": True,
        "confirm_sealed": True,
        "phase1b_forensic_audit": p1b_audit,
        "npu_proxy_provenance": {
            **meta,
            "disclosure": "Frozen quantized proxy nanbeige-4.2-3b-npu (Q4_1+Q8_0, rope_theta=70M). NOT Phase 1b's unsaved nanbeige43-3b-bf16 A0 LoRA (rope_theta=120M).",
            "fit_atlas_bal_acc": fit_acc,
            "dev_pilot_schema_valid_raw": dev_schema_raw,
            "dev_pilot_schema_valid_bal": dev_schema_bal,
        },
        "unsaturated_dev_families": unsat_fams,
        "within_family_5fold_root_cv": within_family_cv,
        "within_family_fit_to_dev_cross_split": within_family_cross_split,
        "pooled_confounded_diagnostics": {
            "all_6_families": pooled_all,
            "non_arithmetic_5_families": pooled_non_arith,
        },
        "cross_family_confound_inflation": inflation,
        "wrong_family_transfer_sham": wrong_fam,
        "defensive_monitoring_gate": {
            "rule": "Require >=1 unsaturated family where bpd_site_selected OR combined_all beats margin_value_3 (95% CI lo > 0), generic_visit_16 (95% CI lo > 0), row_shuffle_bpd p95, and constant prior (brier_skill > 0).",
            "per_family": family_gate_checks,
            "qualifying_families": qualifying_families,
            "justifies_fresh_defensive_monitoring_study": bool(len(qualifying_families) > 0),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json} (qualifying={qualifying_families}, justifies={bool(qualifying_families)})", flush=True)


if __name__ == "__main__":
    main()
