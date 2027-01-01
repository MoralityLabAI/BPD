"""Phase 2 Analysis Engine for DELI-OVERLAY-02:
  1. Independent-root statistics (paired root bootstrap, exact two-sided sign test, Holm-Bonferroni, AUROC)
  2. Identical-scale physical-block cross-visit overlays (`100M_Q2_ord`, plus matched `30M_Q2_ord` vs `30M_Q1_ord`!)
  3. Plain component maps first (correct vs incorrect, answer-changing vs answer-preserving flip specificity per task!)
  4. Anti-Goodhart #481 matched-rank readout-blind codec ladder (`Plain -> PCA -> SAE -> BAE -> Shuffled-BAE -> Ridge Ceiling`)
  5. Strict train-fold-only (`cv_fold != 3`, 48 roots) localization target export per task family (`kv_recall` & `logic_dependency`)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .bf16_runner import Q1_PHYSICAL_ORDER, Q2_PHYSICAL_ORDER, STAGE_BY_PHYS, build_visit_metadata, get_physical_order


def exact_two_sided_sign_p(diffs: list[float], tol: float = 1e-12) -> tuple[int, int, int, float]:
    wins = sum(1 for d in diffs if d > tol)
    losses = sum(1 for d in diffs if d < -tol)
    ties = len(diffs) - wins - losses
    n = wins + losses
    if n == 0:
        return wins, ties, losses, 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, j) for j in range(k + 1)) / (2.0 ** n)
    return wins, ties, losses, float(min(1.0, 2.0 * tail))


def paired_root_bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 20270101) -> tuple[float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.shape[0]
    if n <= 1:
        val = float(arr[0]) if n == 1 else 0.0
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, p_values[idx] * (m - rank)))
        adj[idx] = running
    return adj


def binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    inv = np.empty_like(ranks)
    inv[order] = ranks
    pos_sum = float(inv[y == 1].sum())
    return float((pos_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def summarize_paired_roots(diffs: list[float], seed: int = 20270101) -> dict[str, Any]:
    wins, ties, losses, p = exact_two_sided_sign_p(diffs)
    lo, hi = paired_root_bootstrap_ci(diffs, seed=seed)
    return {
        "n_roots": len(diffs),
        "mean": round(float(np.mean(diffs)), 6) if diffs else 0.0,
        "median": round(float(np.median(diffs)), 6) if diffs else 0.0,
        "std": round(float(np.std(diffs, ddof=1)), 6) if len(diffs) >= 2 else 0.0,
        "bootstrap_95_ci": [round(lo, 6), round(hi, 6)],
        "ci_excludes_zero_pos": bool(lo > 0.0),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "two_sided_sign_p": round(p, 6),
    }


def _safe_cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = np.sum(a * b, axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
    return num / den


def build_root_quads(plays: list[dict[str, Any]], family: str) -> list[dict[str, Any]]:
    by_root: dict[str, dict[str, int]] = {}
    for idx, pl in enumerate(plays):
        if pl["task_family"] != family:
            continue
        by_root.setdefault(pl["root_id"], {})[pl["variant"]] = idx
    out = []
    for rid in sorted(by_root):
        vm = by_root[rid]
        if all(k in vm for k in ("orig_A", "flip_B", "preserve_A", "preserve_B")):
            out.append({
                "root_id": rid,
                "family": family,
                "flip_edges": [(vm["orig_A"], vm["flip_B"]), (vm["preserve_A"], vm["preserve_B"])],
                "preserve_edges": [(vm["orig_A"], vm["preserve_A"]), (vm["flip_B"], vm["preserve_B"])],
                "play_indices": [vm["orig_A"], vm["flip_B"], vm["preserve_A"], vm["preserve_B"]],
            })
    return out


def compute_shared_physical_scales_multi(banks: dict[str, tuple[str, dict[str, np.ndarray]]]) -> dict[str, np.ndarray]:
    """Compute ONE shared RMS reference scale per physical block `phys in 0..23` across all compared checkpoints."""
    scales: dict[str, np.ndarray] = {}
    for comp in ("resid_post_f16", "mixer_out_f16", "mlp_out_f16"):
        s_phys = np.ones((24,), dtype=np.float64)
        for phys in range(24):
            pooled = []
            for _name, (arm, bank) in banks.items():
                order = get_physical_order(arm)
                vs = [i for i, p in enumerate(order) if p == phys]
                arr = bank[comp][:, vs, :].astype(np.float32)
                pooled.append(np.linalg.norm(arr, axis=-1).ravel())
            cat = np.concatenate(pooled)
            s_phys[phys] = max(float(np.sqrt(np.mean(cat * cat))), 1e-6)
        scales[comp.replace("_f16", "")] = s_phys
    return scales


def analyze_checkpoint_plain_maps(
    ckpt_name: str,
    arm: str,
    plays: list[dict[str, Any]],
    records: dict[str, Any],
    bank: dict[str, np.ndarray],
    scales: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Identical-scale visit maps, physical-block cross-visit reuse, and per-family flip-vs-preserve specificity."""
    order = get_physical_order(arm)
    v_meta = build_visit_metadata(arm)
    mix = bank["mixer_out_f16"].astype(np.float32)
    mlp = bank["mlp_out_f16"].astype(np.float32)
    res = bank["resid_post_f16"].astype(np.float32)
    mix_svd = bank["mix_svd_f32"].astype(np.float64)
    mlp_svd = bank["mlp_svd_f32"].astype(np.float64)
    ll_res = bank["ll_resid_f32"].astype(np.float64)
    ll_mix = bank["ll_mixer_f32"].astype(np.float64)
    ll_mlp = bank["ll_mlp_f32"].astype(np.float64)

    gold_sign = np.array([1.0 if p["answer_class"] == "A" else -1.0 for p in plays], dtype=np.float64)
    corr_mask = np.array([bool(records[p["play_id"]]["decision_correct"]) for p in plays], dtype=bool)
    fam_arr = np.array([p["task_family"] for p in plays])

    by_family_maps: dict[str, list[dict[str, Any]]] = {}
    for fam in ("kv_recall", "logic_dependency"):
        quads = build_root_quads(plays, fam)
        fmask = fam_arr == fam
        c_idx = fmask & corr_mask
        w_idx = fmask & (~corr_mask)

        rows = []
        for vm in v_meta:
            v = vm["visit_idx"]
            phys = vm["phys_idx"]
            s_res, s_mix, s_mlp = scales["resid_post"][phys], scales["mixer_out"][phys], scales["mlp_out"][phys]

            e_res = np.linalg.norm(res[fmask, v], axis=-1) / s_res
            e_mix = np.linalg.norm(mix[fmask, v], axis=-1) / s_mix
            e_mlp = np.linalg.norm(mlp[fmask, v], axis=-1) / s_mlp

            # Gold-aligned logit-lens contribution per play
            gm_res = gold_sign * ll_res[:, v]
            gm_mix = gold_sign * ll_mix[:, v]
            gm_mlp = gold_sign * ll_mlp[:, v]

            def _cw(arr: np.ndarray) -> float:
                if c_idx.sum() == 0 or w_idx.sum() == 0:
                    return 0.0
                return float(np.mean(arr[c_idx]) - np.mean(arr[w_idx]))

            # Balanced counterfactual contrast across all 32 roots in this family:
            # Answer-changing displacement & signed logit-lens shift vs Answer-preserving displacement & shift!
            f_dmix, p_dmix, f_dmlp, p_dmlp, f_dres, p_dres = [], [], [], [], [], []
            f_lmix, p_lmix, f_lmlp, p_lmlp = [], [], [], []
            for q in quads:
                f_dmix.append(float(np.mean([np.linalg.norm(mix[a, v] - mix[b, v]) / s_mix for a, b in q["flip_edges"]])))
                p_dmix.append(float(np.mean([np.linalg.norm(mix[a, v] - mix[b, v]) / s_mix for a, b in q["preserve_edges"]])))
                f_dmlp.append(float(np.mean([np.linalg.norm(mlp[a, v] - mlp[b, v]) / s_mlp for a, b in q["flip_edges"]])))
                p_dmlp.append(float(np.mean([np.linalg.norm(mlp[a, v] - mlp[b, v]) / s_mlp for a, b in q["preserve_edges"]])))
                f_dres.append(float(np.mean([np.linalg.norm(res[a, v] - res[b, v]) / s_res for a, b in q["flip_edges"]])))
                p_dres.append(float(np.mean([np.linalg.norm(res[a, v] - res[b, v]) / s_res for a, b in q["preserve_edges"]])))
                # Signed answer-aligned shift (A - B) on flip edges vs |shift| on preserve edges!
                f_lmix.append(float(np.mean([ll_mix[a, v] - ll_mix[b, v] for a, b in q["flip_edges"]])))
                p_lmix.append(float(np.mean([abs(ll_mix[a, v] - ll_mix[b, v]) for a, b in q["preserve_edges"]])))
                f_lmlp.append(float(np.mean([ll_mlp[a, v] - ll_mlp[b, v] for a, b in q["flip_edges"]])))
                p_lmlp.append(float(np.mean([abs(ll_mlp[a, v] - ll_mlp[b, v]) for a, b in q["preserve_edges"]])))

            rows.append({
                "visit_idx": v,
                "phys_idx": phys,
                "occ": vm["occ"],
                "stage": vm["stage"],
                "layer_type": vm["layer_type"],
                "scaled_energy_resid": round(float(np.mean(e_res)), 5),
                "scaled_energy_mixer": round(float(np.mean(e_mix)), 5),
                "scaled_energy_mlp": round(float(np.mean(e_mlp)), 5),
                "mean_gm_resid": round(float(np.mean(gm_res[fmask])), 5),
                "mean_gm_mixer": round(float(np.mean(gm_mix[fmask])), 5),
                "mean_gm_mlp": round(float(np.mean(gm_mlp[fmask])), 5),
                "correct_minus_wrong_gm_mixer": round(_cw(gm_mix), 5),
                "correct_minus_wrong_gm_mlp": round(_cw(gm_mlp), 5),
                "flip_disp_mixer": round(float(np.mean(f_dmix)), 5),
                "pres_disp_mixer": round(float(np.mean(p_dmix)), 5),
                "flip_minus_pres_disp_mixer": round(float(np.mean(np.array(f_dmix) - np.array(p_dmix))), 5),
                "flip_disp_mlp": round(float(np.mean(f_dmlp)), 5),
                "pres_disp_mlp": round(float(np.mean(p_dmlp)), 5),
                "flip_minus_pres_disp_mlp": round(float(np.mean(np.array(f_dmlp) - np.array(p_dmlp))), 5),
                "flip_signed_ll_mixer": round(float(np.mean(f_lmix)), 5),
                "pres_abs_ll_mixer": round(float(np.mean(p_lmix)), 5),
                "flip_minus_pres_ll_mixer": round(float(np.mean(np.array(f_lmix) - np.array(p_lmix))), 5),
                "flip_signed_ll_mlp": round(float(np.mean(f_lmlp)), 5),
                "pres_abs_ll_mlp": round(float(np.mean(p_lmlp)), 5),
                "flip_minus_pres_ll_mlp": round(float(np.mean(np.array(f_lmlp) - np.array(p_lmlp))), 5),
            })
        by_family_maps[fam] = rows

    # Physical-block cross-visit reuse across repeated occurrences (`occ 0` vs `occ 1..k`)
    phys_reuse = []
    for phys in range(24):
        vs = [i for i, p in enumerate(order) if p == phys]
        if len(vs) <= 1:
            continue
        v0 = vs[0]
        pairs = []
        for occ in range(1, len(vs)):
            vc = vs[occ]
            pairs.append({
                "pair": f"occ0_v{v0}_vs_occ{occ}_v{vc}",
                "cos_resid_post": round(float(np.mean(_safe_cos_rows(res[:, v0], res[:, vc]))), 5),
                "cos_mixer_out": round(float(np.mean(_safe_cos_rows(mix[:, v0], mix[:, vc]))), 5),
                "cos_mlp_out": round(float(np.mean(_safe_cos_rows(mlp[:, v0], mlp[:, vc]))), 5),
                "cos_mlp_svd32": round(float(np.mean(_safe_cos_rows(mlp_svd[:, v0], mlp_svd[:, vc]))), 5),
                "scaled_energy_resid_occ0": round(float(np.mean(np.linalg.norm(res[:, v0], axis=-1) / scales["resid_post"][phys])), 5),
                "scaled_energy_resid_occ_k": round(float(np.mean(np.linalg.norm(res[:, vc], axis=-1) / scales["resid_post"][phys])), 5),
            })
        phys_reuse.append({
            "phys_idx": phys,
            "stage": STAGE_BY_PHYS[phys],
            "layer_type": "full_attention" if ((phys + 1) % 4 == 0) else "linear_attention",
            "visits": vs,
            "cross_occ_reuse": pairs,
        })

    return {
        "ckpt_name": ckpt_name,
        "arm": arm,
        "by_family_visit_maps": by_family_maps,
        "physical_block_cross_occ_reuse": phys_reuse,
    }


# ---------------------------------------------------------------------------
# Anti-Goodhart #481 Matched-Rank Readout-Blind Codec Ladder
# ---------------------------------------------------------------------------

def _per_visit_normalize(H_tr: np.ndarray, H_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = H_tr.mean(axis=0, keepdims=True)
    tr_c = H_tr - mu
    sd = np.sqrt(np.mean(tr_c * tr_c, axis=(0, 2), keepdims=True) + 1e-8)
    return tr_c / sd, (H_ev - mu) / sd


def _bae_view(Hn: np.ndarray, rms: np.ndarray | None = None, perm: tuple[int, ...] | None = None) -> tuple[np.ndarray, np.ndarray]:
    if perm is not None:
        Hn = Hn[:, list(perm), :]
    N, V, D = Hn.shape
    out = np.empty_like(Hn)
    out[:, 0, :] = Hn[:, 0, :]
    for v in range(1, V):
        out[:, v, :] = Hn[:, v, :] - Hn[:, v - 1, :]
    if rms is None:
        rms = np.sqrt(np.mean(out * out, axis=(0, 2), keepdims=True) + 1e-8)
    return (out / rms).reshape(N, V * D), rms


def _fit_svd_ae(X_tr: np.ndarray, k: int) -> dict[str, np.ndarray]:
    mu = X_tr.mean(axis=0)
    _, _, Vt = np.linalg.svd(X_tr - mu[None, :], full_matrices=False)
    return {"mu": mu, "V_k": Vt[:k].T}


def _apply_svd_ae(mod: dict[str, np.ndarray], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Z = (X - mod["mu"][None, :]) @ mod["V_k"]
    return Z, Z @ mod["V_k"].T + mod["mu"][None, :]


def _fit_topk_sae(X_tr: np.ndarray, n_atoms: int, top_k: int, lam: float = 0.015, steps: int = 120, lr: float = 0.03, seed: int = 2027) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    N, D = X_tr.shape
    b_dec = X_tr.mean(axis=0).astype(np.float64)
    _, _, Vt = np.linalg.svd(X_tr - b_dec[None, :], full_matrices=False)
    W_dec = np.zeros((D, n_atoms), dtype=np.float64)
    r0 = min(n_atoms, Vt.shape[0])
    W_dec[:, :r0] = Vt[:r0].T
    if n_atoms > r0:
        ex = rng.normal(0.0, 1.0, size=(D, n_atoms - r0))
        ex /= np.linalg.norm(ex, axis=0, keepdims=True) + 1e-12
        W_dec[:, r0:] = ex
    W_enc = W_dec.T.copy()
    b_enc = np.zeros((n_atoms,), dtype=np.float64)

    params = [W_enc, b_enc, W_dec, b_dec]
    m_a = [np.zeros_like(p) for p in params]
    v_a = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        Xc = X_tr - b_dec[None, :]
        pre = Xc @ W_enc.T + b_enc[None, :]
        f = np.maximum(0.0, pre)
        if top_k < n_atoms:
            kth = np.partition(f, n_atoms - top_k, axis=1)[:, n_atoms - top_k : n_atoms - top_k + 1]
            mask = (f >= kth) & (f > 0.0)
            f = f * mask
        else:
            mask = f > 0.0
        err = (f @ W_dec.T + b_dec[None, :]) - X_tr
        dn = np.sqrt(np.sum(W_dec * W_dec, axis=0) + 1e-12)
        inv_n = 1.0 / float(N)
        gx = (2.0 * inv_n) * err
        gWd = gx.T @ f + lam * (W_dec / dn[None, :]) * np.mean(f, axis=0)[None, :]
        gf = gx @ W_dec + (lam * inv_n) * dn[None, :]
        gp = gf * mask
        grads = [gp.T @ Xc, np.sum(gp, axis=0), gWd, np.sum(gx, axis=0) - np.sum(gp @ W_enc, axis=0)]
        for i, (p, g) in enumerate(zip(params, grads)):
            gn = float(np.linalg.norm(g))
            if gn > 10.0:
                g = g * (10.0 / gn)
            m_a[i] = 0.9 * m_a[i] + 0.1 * g
            v_a[i] = 0.999 * v_a[i] + 0.001 * (g * g)
            p -= lr * (m_a[i] / (1.0 - 0.9 ** t)) / (np.sqrt(v_a[i] / (1.0 - 0.999 ** t)) + 1e-8)
    return {"W_enc": W_enc, "b_enc": b_enc, "W_dec": W_dec, "b_dec": b_dec, "top_k": np.array([top_k])}


def _apply_sae(mod: dict[str, np.ndarray], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    W_enc, b_enc, W_dec, b_dec = mod["W_enc"], mod["b_enc"], mod["W_dec"], mod["b_dec"]
    top_k = int(mod["top_k"][0])
    n_atoms = W_enc.shape[0]
    f = np.maximum(0.0, (X - b_dec[None, :]) @ W_enc.T + b_enc[None, :])
    if top_k < n_atoms:
        kth = np.partition(f, n_atoms - top_k, axis=1)[:, n_atoms - top_k : n_atoms - top_k + 1]
        f = f * ((f >= kth) & (f > 0.0))
    return f, f @ W_dec.T + b_dec[None, :]


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 2.0) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
    Xs = (X - mu) / sd
    n, d = Xs.shape

    def obj(th: np.ndarray):
        w, b = th[:d], th[d]
        z = np.clip(Xs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -float(np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0))))
        loss += 0.5 * (l2 / max(1.0, float(n))) * float(np.dot(w, w))
        diff = (p - y) / float(n)
        return loss, np.append(Xs.T @ diff + (l2 / max(1.0, float(n))) * w, float(np.sum(diff)))

    res = minimize(obj, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return res.x[:d], float(res.x[d]), mu, sd


def _pred_logistic(X: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((X - mu) / sd) @ w + b


def run_codec_ladder_for_checkpoint(
    ckpt_name: str,
    arm: str,
    bundle: dict[str, Any],
    records: dict[str, Any],
    bank: dict[str, np.ndarray],
    *,
    active_rank_k: int = 16,
    sae_atoms: int = 64,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Anti-Goodhart #481 matched-rank codec ladder on 4-fold root-grouped CV (separate per task family!).

    Probe windows follow BAE-02 exact role-matched protocol:
      - Q1: [19, 27, 31, 35] (`A4_exit4, B4_exit2, M4_exit1, M4_exit2`, physical layers 7, 11, 15, 15)
      - Q2: [11, 15, 19, 35] (`A4_c1_exit2, B4_c1_exit, M4_c1_exit, M4_c2_exit`, physical layers 7, 11, 15, 15)
    """
    win = [19, 27, 31, 35] if arm.upper() == "Q1" else [11, 15, 19, 35]
    plays = bundle["plays"]
    root_fold = {r["root_id"]: int(r["cv_fold"]) for r in bundle["roots"]}
    methods = (
        "Plain_Component_Map",
        "PCA_MatchedRank",
        "SAE_Static_Recon",
        "BAE_Transition_Obs",
        "CTRL_Shuffled_Visit_BAE",
        "Ridge_Supervised_Ceiling",
    )

    out_by_fam: dict[str, Any] = {}
    exported_dirs: dict[str, np.ndarray] = {}

    for fam in ("kv_recall", "logic_dependency"):
        f_idxs = [i for i, p in enumerate(plays) if p["task_family"] == fam]
        f_plays = [plays[i] for i in f_idxs]
        folds = np.array([root_fold[p["root_id"]] for p in f_plays], dtype=np.int64)
        y_class = np.array([int(p["answer_class"] == "A") for p in f_plays], dtype=np.int64)
        y_corr = np.array([int(records[p["play_id"]]["decision_correct"]) for p in f_plays], dtype=np.int64)

        H_all = bank["resid_post_f16"][f_idxs][:, win, :].astype(np.float64)
        plain_all = np.concatenate(
            [bank["mix_svd_f32"][f_idxs][:, win, :], bank["mlp_svd_f32"][f_idxs][:, win, :]], axis=-1
        ).reshape(len(f_plays), -1).astype(np.float64)

        quads = build_root_quads(f_plays, fam)
        quads_by_fold = {f: [q for q in quads if root_fold[q["root_id"]] == f] for f in range(4)}

        oof_cls = {m: np.zeros(len(f_plays)) for m in methods}
        oof_cor = {m: np.zeros(len(f_plays)) for m in methods}
        r2s = {m: [] for m in methods}
        edge_aurocs = {m: [] for m in methods}
        flip_gaps_by_root: dict[str, dict[str, float]] = {m: {} for m in methods}

        V = len(win)
        for fold in range(4):
            ev_m = folds == fold
            tr_m = ~ev_m
            H_tr_n, H_ev_n = _per_visit_normalize(H_all[tr_m], H_all[ev_m])
            N_tr, _, D = H_tr_n.shape
            N_ev = H_ev_n.shape[0]
            X_tr_f, X_ev_f = H_tr_n.reshape(N_tr, V * D), H_ev_n.reshape(N_ev, V * D)

            # 1. Plain Component Map
            pl_m = _fit_svd_ae(plain_all[tr_m], active_rank_k)
            Z_pl_tr, _ = _apply_svd_ae(pl_m, plain_all[tr_m])
            Z_pl_ev, P_hat_ev = _apply_svd_ae(pl_m, plain_all[ev_m])
            r2_pl = float(np.clip(1.0 - np.sum((plain_all[ev_m] - P_hat_ev) ** 2) / (np.sum((plain_all[ev_m] - plain_all[tr_m].mean(0)) ** 2) + 1e-12), 0.0, 1.0))

            # 2. PCA_MatchedRank
            pc_m = _fit_svd_ae(X_tr_f, active_rank_k)
            Z_pc_tr, _ = _apply_svd_ae(pc_m, X_tr_f)
            Z_pc_ev, Xh_pc = _apply_svd_ae(pc_m, X_ev_f)
            r2_pc = float(np.clip(1.0 - np.sum((X_ev_f - Xh_pc) ** 2) / (np.sum(X_ev_f ** 2) + 1e-12), 0.0, 1.0))

            # 3. SAE_Static_Recon (readout-blind, exact active rank parity k/V per visit)
            sae_m = _fit_topk_sae(
                H_tr_n.reshape(N_tr * V, D), n_atoms=sae_atoms, top_k=max(2, active_rank_k // V),
                lam=0.015, steps=120, lr=0.03, seed=202701 + fold * 13 + (0 if fam == "kv_recall" else 100),
            )
            Fs_tr, _ = _apply_sae(sae_m, H_tr_n.reshape(N_tr * V, D))
            Fs_ev, Hh_sae = _apply_sae(sae_m, H_ev_n.reshape(N_ev * V, D))
            Z_sae_tr, Z_sae_ev = Fs_tr.reshape(N_tr, V * sae_atoms), Fs_ev.reshape(N_ev, V * sae_atoms)
            r2_sae = float(np.clip(1.0 - np.sum((H_ev_n.reshape(N_ev * V, D) - Hh_sae) ** 2) / (np.sum(H_ev_n ** 2) + 1e-12), 0.0, 1.0))

            # 4. BAE_Transition_Obs
            B_tr, rms_b = _bae_view(H_tr_n, rms=None, perm=None)
            B_ev, _ = _bae_view(H_ev_n, rms=rms_b, perm=None)
            bae_m = _fit_svd_ae(B_tr, active_rank_k)
            Z_b_tr, _ = _apply_svd_ae(bae_m, B_tr)
            Z_b_ev, Bh_ev = _apply_svd_ae(bae_m, B_ev)
            r2_bae = float(np.clip(1.0 - np.sum((B_ev - Bh_ev) ** 2) / (np.sum(B_ev ** 2) + 1e-12), 0.0, 1.0))

            # 5. CTRL_Shuffled_Visit_BAE
            Bs_tr, rms_bs = _bae_view(H_tr_n, rms=None, perm=(2, 0, 3, 1))
            Bs_ev, _ = _bae_view(H_ev_n, rms=rms_bs, perm=(2, 0, 3, 1))
            baes_m = _fit_svd_ae(Bs_tr, active_rank_k)
            Z_bs_tr, _ = _apply_svd_ae(baes_m, Bs_tr)
            Z_bs_ev, Bsh_ev = _apply_svd_ae(baes_m, Bs_ev)
            r2_baes = float(np.clip(1.0 - np.sum((Bs_ev - Bsh_ev) ** 2) / (np.sum(Bs_ev ** 2) + 1e-12), 0.0, 1.0))

            # 6. Ridge_Supervised_Ceiling (explicitly separated, NOT readout-blind)
            mu_s = X_tr_f.mean(0, keepdims=True)
            _, _, Vt_s = np.linalg.svd(X_tr_f - mu_s, full_matrices=False)
            Z_sup_tr, Z_sup_ev = (X_tr_f - mu_s) @ Vt_s.T, (X_ev_f - mu_s) @ Vt_s.T

            ev_global = np.where(ev_m)[0]
            g2l = {int(g): l for l, g in enumerate(ev_global)}

            views = {
                "Plain_Component_Map": (Z_pl_tr, Z_pl_ev, r2_pl),
                "PCA_MatchedRank": (Z_pc_tr, Z_pc_ev, r2_pc),
                "SAE_Static_Recon": (Z_sae_tr, Z_sae_ev, r2_sae),
                "BAE_Transition_Obs": (Z_b_tr, Z_b_ev, r2_bae),
                "CTRL_Shuffled_Visit_BAE": (Z_bs_tr, Z_bs_ev, r2_baes),
                "Ridge_Supervised_Ceiling": (Z_sup_tr, Z_sup_ev, 1.0),
            }
            for m_name, (Ztr, Zev, r2v) in views.items():
                r2s[m_name].append(r2v)
                wl, bl, mul, sdl = _fit_logistic(Ztr, y_class[tr_m], l2=2.0)
                sl_ev = _pred_logistic(Zev, wl, bl, mul, sdl)
                oof_cls[m_name][ev_m] = sl_ev

                wc, bc, muc, sdc = _fit_logistic(Ztr, y_corr[tr_m], l2=2.0)
                oof_cor[m_name][ev_m] = _pred_logistic(Zev, wc, bc, muc, sdc)

                fl_s, pr_s = [], []
                for q in quads_by_fold[fold]:
                    fv = float(np.mean([sl_ev[g2l[a]] - sl_ev[g2l[b]] for a, b in q["flip_edges"]]))
                    pv = float(np.mean([abs(sl_ev[g2l[a]] - sl_ev[g2l[b]]) for a, b in q["preserve_edges"]]))
                    flip_gaps_by_root[m_name][q["root_id"]] = fv - pv
                    fl_s.append(abs(fv))
                    pr_s.append(pv)
                edge_aurocs[m_name].append(
                    binary_auroc(np.array([1] * len(fl_s) + [0] * len(pr_s)), np.array(fl_s + pr_s))
                )

                # Export train-fold-only semantic directions for fold 3 held-out live ablation!
                if fold == 3 and m_name in ("SAE_Static_Recon", "BAE_Transition_Obs"):
                    w_unit = wl / sdl
                    if m_name == "SAE_Static_Recon":
                        w_mat = w_unit.reshape(V, sae_atoms)
                        d_h = sae_m["W_dec"] @ w_mat[-1]
                        d_h = d_h / (np.linalg.norm(d_h) + 1e-12)
                        exported_dirs[f"{ckpt_name}__{fam}__sae_dir"] = d_h.astype(np.float32)
                    elif m_name == "BAE_Transition_Obs":
                        d_tr = (bae_m["V_k"] @ w_unit).reshape(V, D)[-1]
                        d_tr = d_tr / (np.linalg.norm(d_tr) + 1e-12)
                        exported_dirs[f"{ckpt_name}__{fam}__bae_dir"] = d_tr.astype(np.float32)

        rids = sorted(flip_gaps_by_root["Plain_Component_Map"].keys())
        fam_res: dict[str, Any] = {"probe_visits": win, "active_rank_k": active_rank_k, "methods": {}, "paired_contrasts": {}}
        for m in methods:
            fam_res["methods"][m] = {
                "readout_blind": m != "Ridge_Supervised_Ceiling",
                "label_tag": "SUPERVISED_CEILING_NOT_READOUT_BLIND" if m == "Ridge_Supervised_Ceiling" else "EQUAL_INFO_READOUT_BLIND",
                "mean_recon_r2": round(float(np.mean(r2s[m])), 5),
                "oof_answer_class_auroc": round(binary_auroc(y_class, oof_cls[m]), 5),
                "oof_correct_auroc": round(binary_auroc(y_corr, oof_cor[m]), 5),
                "mean_fold_flip_vs_preserve_auroc": round(float(np.mean(edge_aurocs[m])), 5),
                "flip_minus_preserve_gap_root_paired": summarize_paired_roots([flip_gaps_by_root[m][r] for r in rids]),
            }
        for mt, mc in [
            ("SAE_Static_Recon", "Plain_Component_Map"),
            ("BAE_Transition_Obs", "Plain_Component_Map"),
            ("BAE_Transition_Obs", "SAE_Static_Recon"),
            ("BAE_Transition_Obs", "CTRL_Shuffled_Visit_BAE"),
            ("BAE_Transition_Obs", "PCA_MatchedRank"),
        ]:
            diffs = [flip_gaps_by_root[mt][r] - flip_gaps_by_root[mc][r] for r in rids]
            fam_res["paired_contrasts"][f"{mt}_vs_{mc}"] = summarize_paired_roots(diffs)
        out_by_fam[fam] = fam_res

    return {"ckpt_name": ckpt_name, "arm": arm, "probe_visits": win, "by_family": out_by_fam}, exported_dirs
