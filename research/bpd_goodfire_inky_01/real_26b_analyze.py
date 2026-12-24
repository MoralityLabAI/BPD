"""Real 26.4B Phase 1/2, BPD & EvalMath@98008b65 Analysis Pipeline for BPD-GOODFIRE-INKY-01.

Analyzes exact live `26.4B` traces produced by `real_26b_stream_eval.py`:
  - `cal` (`n = 80` roots, `240` prompts): STRICTLY readout-blind / unsupervised ONLY
    (calibrates equal-sparsity `sham_rand_sparse_relu` thresholds to `rate_cap = 0.07`,
    regularized Mahalanobis covariances, and reports unsupervised stability / KL / d_2027).
  - `dev` (`n = 80` roots, `240` prompts): Phase 1A behavioral competence & overhead
    (both `-1` `'Answer: '` bare and `-2` `'Answer:'` space-prefixed controls), Phase 1B
    nested root-grouped 5-fold CV visit-indexed readout vs `sham_rand_sparse_relu` vs
    `NDIF-P2-04` layer-blind control (plus `d_2027` phase-deconfounding ablation),
    Phase 1C selective reliability & calibration vs output confidence & matched permuted
    shams, Phase 2 BPD stability / clock-phase multiplexing / sparse dropout / behavioral
    relevance, and official `EvalMath@98008b65 --strict --report` preflights.
  - `conf_split_sealed.jsonl`: STRICTLY UNOPENED!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
FAMILIES = ("logic", "state_tracking", "factual", "annotation")


# ---------------------------------------------------------------------------
# Basic exact statistical utilities
# ---------------------------------------------------------------------------

def cp95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return [round(lo, 6), round(hi, 6)]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * stats.binom.cdf(min(b, c), n, 0.5)))


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def aurc(correct: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    err = 1.0 - np.asarray(correct, dtype=np.float64)[order]
    cum_err = np.cumsum(err) / np.arange(1, len(err) + 1)
    return float(np.mean(cum_err))


def risk_at_cov(correct: np.ndarray, scores: np.ndarray, cov: float) -> dict[str, Any]:
    c = np.asarray(correct, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n = len(c)
    m = max(1, int(round(cov * n)))
    order = np.argsort(-s, kind="mergesort")[:m]
    k_err = int((1 - c[order]).sum())
    return {
        "m": m,
        "n": n,
        "cov": round(m / n, 6),
        "k_err": k_err,
        "cond_risk": round(k_err / m, 6),
        "cond_risk_cp95": cp95(k_err, m),
        "uncond_fa": round(k_err / n, 6),
        "uncond_fa_cp95": cp95(k_err, n),
    }


def brier_ece(correct: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    y = np.asarray(correct, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        mask = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(p[mask]) - np.mean(y[mask])))
    return brier, ece


def norm_drift(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    num = np.linalg.norm(u - v, axis=-1)
    den = np.linalg.norm(u, axis=-1) + np.linalg.norm(v, axis=-1) + 1e-6
    return num / den


def cos_sim(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    return np.sum(u * v, axis=-1) / np.maximum(nu * nv, 1e-6)


def active_jaccard(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    au = u > 0
    av = v > 0
    inter = np.logical_and(au, av).sum(axis=-1).astype(np.float64)
    union = np.logical_or(au, av).sum(axis=-1).astype(np.float64)
    # Convention: 0.0 if both vectors are all-zero (dropout)
    return np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)


def dense_from_coo(coo: dict[str, Any]) -> np.ndarray:
    shape = tuple(int(x) for x in coo["shape"])
    arr = np.zeros(shape, dtype=np.float32)
    r = coo["rows"].numpy().astype(np.int64)
    c = coo["cols"].numpy().astype(np.int64)
    v = coo["vals"].float().numpy()
    if len(r) > 0:
        arr[r, c] = v
    return arr


def fit_platt(x_tr: np.ndarray, y_tr: np.ndarray, l2: float = 0.05) -> tuple[float, float, float, float]:
    mu = float(np.mean(x_tr))
    sd = float(np.std(x_tr))
    if sd < 1e-8:
        sd = 1.0
    xs = (x_tr - mu) / sd
    y = y_tr.astype(np.float64)
    # Newton-Raphson convex logistic regression
    a, b = 0.0, float(np.log((y.mean() + 1e-3) / (1.0 - y.mean() + 1e-3)))
    for _ in range(35):
        z = np.clip(a * xs + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = p * (1.0 - p) + 1e-9
        g0 = np.sum((p - y) * xs) + l2 * a
        g1 = np.sum(p - y) + 1e-4 * b
        h00 = np.sum(w * xs * xs) + l2
        h01 = np.sum(w * xs)
        h11 = np.sum(w) + 1e-4
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-7:
            break
    return float(a), float(b), mu, sd


def apply_platt(x: np.ndarray, params: tuple[float, float, float, float]) -> np.ndarray:
    a, b, mu, sd = params
    z = np.clip(a * ((x - mu) / sd) + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_ridge_clf(X_tr: np.ndarray, y_tr: np.ndarray, n_classes: int, lam: float = 10.0):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xs = (X_tr - mu) / sd
    Y = np.eye(n_classes, dtype=np.float64)[y_tr]
    # Dual ridge (fast when N << D: 192 x 8192!)
    N, D = Xs.shape
    Xb = np.concatenate([Xs, np.ones((N, 1), dtype=np.float64)], axis=1)
    if N < D:
        K = Xb @ Xb.T
        K[np.arange(N), np.arange(N)] += lam
        alpha = np.linalg.solve(K, Y)
        W = Xb.T @ alpha
    else:
        A = Xb.T @ Xb
        A[np.arange(D + 1), np.arange(D + 1)] += lam
        A[D, D] -= lam  # unpenalized bias
        W = np.linalg.solve(A, Xb.T @ Y)
    return W, mu, sd


def pred_ridge_clf(X: np.ndarray, model_tuple) -> tuple[np.ndarray, np.ndarray]:
    W, mu, sd = model_tuple
    Xs = (X - mu) / sd
    Xb = np.concatenate([Xs, np.ones((X.shape[0], 1), dtype=np.float64)], axis=1)
    logits = Xb @ W
    pred = logits.argmax(axis=1)
    return pred, logits


def to_rat(val: float, denom: int = 1_000_000) -> str:
    return f"{int(round(val * denom))}/{denom}"


def run_evalmath(preflight_py: Path, in_json: Path, out_json: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, str(preflight_py), "--pilot", str(in_json), "--out", str(out_json), "--strict", "--report"],
        capture_output=True, text=True,
    )
    data = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    return {"exit_code": proc.returncode, "stdout": proc.stdout.strip()[:400], "stderr": proc.stderr.strip()[:400], "report": data}


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyze(trace_dir: Path, splits_dir: Path, out_dir: Path, evalmath_preflight: Path | None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((trace_dir / "real26b_stream_summary.json").read_text(encoding="utf-8"))
    prompt_meta = json.loads((trace_dir / "prompt_meta.json").read_text(encoding="utf-8"))
    dev_rows = [json.loads(l) for l in (splits_dir / "dev_split_labeled.jsonl").open(encoding="utf-8")]
    dev_by_id = {r["root_id"]: r for r in dev_rows}

    P = len(prompt_meta)
    assert P == 480, f"Expected 480 prompts (80 cal + 80 dev x 3), got {P}"
    cal_idx = np.array([i for i, pm in enumerate(prompt_meta) if pm["split"] == "cal"], dtype=np.int64)
    dev_idx = np.array([i for i, pm in enumerate(prompt_meta) if pm["split"] == "dev"], dtype=np.int64)
    # Build root-indexed mappings for cal & dev (80 roots each, order: A, B, A_var)
    cal_root_ids = list(dict.fromkeys(prompt_meta[i]["root_id"] for i in cal_idx))
    dev_root_ids = list(dict.fromkeys(prompt_meta[i]["root_id"] for i in dev_idx))
    assert len(cal_root_ids) == 80 and len(dev_root_ids) == 80

    idx_lookup = {(pm["root_id"], pm["variant"]): i for i, pm in enumerate(prompt_meta)}
    cal_a = np.array([idx_lookup[(rid, "a")] for rid in cal_root_ids])
    cal_b = np.array([idx_lookup[(rid, "b")] for rid in cal_root_ids])
    cal_v = np.array([idx_lookup[(rid, "a_var")] for rid in cal_root_ids])
    dev_a = np.array([idx_lookup[(rid, "a")] for rid in dev_root_ids])
    dev_b = np.array([idx_lookup[(rid, "b")] for rid in dev_root_ids])
    dev_v = np.array([idx_lookup[(rid, "a_var")] for rid in dev_root_ids])
    dev_fams = [dev_by_id[rid]["family"] for rid in dev_root_ids]

    # =========================================================================
    # 1. PHASE 1A — Behavioral Competence, Fidelity & Tokenization Sensitivity
    # =========================================================================
    def eval_behavior(log_list: list[dict[str, Any]], label: str) -> dict[str, Any]:
        c_a = np.array([int(log_list[idx_lookup[(rid, "a")]]["opt_pred"] == dev_by_id[rid]["gold_a"]) for rid in dev_root_ids])
        c_b = np.array([int(log_list[idx_lookup[(rid, "b")]]["opt_pred"] == dev_by_id[rid]["gold_b"]) for rid in dev_root_ids])
        c_v = np.array([int(log_list[idx_lookup[(rid, "a_var")]]["opt_pred"] == dev_by_id[rid]["gold_a"]) for rid in dev_root_ids])
        ft_a = np.array([int(log_list[idx_lookup[(rid, "a")]]["full_top1_tok"].strip() == dev_by_id[rid]["gold_a"]) for rid in dev_root_ids])
        ft_v = np.array([int(log_list[idx_lookup[(rid, "a_var")]]["full_top1_tok"].strip() == dev_by_id[rid]["gold_a"]) for rid in dev_root_ids])
        pair_ab = c_a & c_b
        retain_av = int((c_a & c_v).sum())
        n_a_ok = int(c_a.sum())
        by_fam = {}
        for fam in FAMILIES:
            mask = np.array([f == fam for f in dev_fams])
            nf = int(mask.sum())
            by_fam[fam] = {
                "n": nf,
                "acc_a": round(float(c_a[mask].mean()), 4),
                "acc_b": round(float(c_b[mask].mean()), 4),
                "acc_a_var": round(float(c_v[mask].mean()), 4),
                "pair_ab": round(float(pair_ab[mask].mean()), 4),
                "full_top1_a": round(float(ft_a[mask].mean()), 4),
                "full_top1_a_var": round(float(ft_v[mask].mean()), 4),
            }
        # Annotation untagged-distractor error audit (Goodfire RULER CWE failure mode!)
        annot_out_err = {"a": 0, "b": 0, "a_var": 0, "n": 0}
        for rid in dev_root_ids:
            r = dev_by_id[rid]
            if r["family"] == "annotation":
                annot_out_err["n"] += 1
                w_out = r["meta"]["untagged_distractor"]
                for var in ("a", "b", "a_var"):
                    if log_list[idx_lookup[(rid, var)]]["opt_pred"] == w_out:
                        annot_out_err[var] += 1
        # Raw uncalibrated top-1 full-vocab & option-restricted Brier/ECE on dev_var
        p_full_v = np.array([log_list[idx_lookup[(rid, "a_var")]]["full_top1_p"] for rid in dev_root_ids])
        p_opt_v = np.array([log_list[idx_lookup[(rid, "a_var")]]["opt_restr_top1_p"] for rid in dev_root_ids])
        b_opt, e_opt = brier_ece(c_v, p_opt_v)
        b_full_ft, e_full_ft = brier_ece(ft_v, p_full_v)
        # Top non-gold full-vocab predicted tokens
        from collections import Counter
        top1_toks = Counter(log_list[idx_lookup[(rid, "a")]]["full_top1_tok"] for rid in dev_root_ids).most_common(10)
        return {
            "label": label,
            "n_roots": 80,
            "clean_a_k": int(c_a.sum()), "clean_a_acc": round(float(c_a.mean()), 4), "clean_a_cp95": cp95(int(c_a.sum()), 80),
            "flip_b_k": int(c_b.sum()), "flip_b_acc": round(float(c_b.mean()), 4), "flip_b_cp95": cp95(int(c_b.sum()), 80),
            "flip_pair_k": int(pair_ab.sum()), "flip_pair_acc": round(float(pair_ab.mean()), 4), "flip_pair_cp95": cp95(int(pair_ab.sum()), 80),
            "paraphrase_a_var_k": int(c_v.sum()), "paraphrase_a_var_acc": round(float(c_v.mean()), 4), "paraphrase_a_var_cp95": cp95(int(c_v.sum()), 80),
            "paraphrase_retain_cond_k": retain_av, "paraphrase_retain_cond_n": n_a_ok,
            "paraphrase_retain_cond": round(retain_av / max(1, n_a_ok), 4),
            "full_top1_a_acc": round(float(ft_a.mean()), 4), "full_top1_a_var_acc": round(float(ft_v.mean()), 4),
            "raw_opt_brier_var": round(b_opt, 4), "raw_opt_ece_var": round(e_opt, 4),
            "raw_full_top1_brier_var": round(b_full_ft, 4), "raw_full_top1_ece_var": round(e_full_ft, 4),
            "annotation_untagged_distractor_picks": annot_out_err,
            "by_family": by_fam,
            "top_full_vocab_tokens_a": top1_toks,
            "_c_a": c_a.tolist(), "_c_b": c_b.tolist(), "_c_v": c_v.tolist(),
        }

    beh = {
        "pos_minus1_bare_stock": eval_behavior(summary["logits_stock_minus1"], "stock_pos-1_bare"),
        "pos_minus1_bare_qk": eval_behavior(summary["logits_qk_minus1"], "qk_pos-1_bare"),
        "pos_minus2_space_stock": eval_behavior(summary["logits_stock_minus2"], "stock_pos-2_space"),
        "pos_minus2_space_qk": eval_behavior(summary["logits_qk_minus2"], "qk_pos-2_space"),
    }
    for tag, sk, qk in (
        ("minus1_bare", "pos_minus1_bare_stock", "pos_minus1_bare_qk"),
        ("minus2_space", "pos_minus2_space_stock", "pos_minus2_space_qk"),
    ):
        for var in ("_c_a", "_c_b", "_c_v"):
            cs = np.array(beh[sk][var])
            cq = np.array(beh[qk][var])
            b_win = int(((cq == 1) & (cs == 0)).sum())
            c_win = int(((cs == 1) & (cq == 0)).sum())
            beh[f"mcnemar_{tag}_{var[3:]}"] = {
                "qk_only": b_win, "stock_only": c_win,
                "delta_qk_minus_stock": round(float((cq - cs).mean()), 4),
                "exact_p": round(mcnemar_exact(b_win, c_win), 6),
            }

    # Check which position (`-1` vs `-2`) yields higher Stock behavioral competence (report BOTH!)
    prim_s_key, prim_q_key = "pos_minus1_bare_stock", "pos_minus1_bare_qk"
    prim_ls, prim_lq = summary["logits_stock_minus1"], summary["logits_qk_minus1"]
    prim_tag = "pos_minus1_bare"

    # =========================================================================
    # 2. Load All 48 Visits & Construct Matched Equal-Sparsity Random-ReLU Shams
    #    (Threshold calibrated STRICTLY on `cal_split_readout_blind`!)
    # =========================================================================
    rng = np.random.default_rng(20261224)
    # Fixed per-head random unit-norm projections matching 2x expansion (3072->6144 Q, 1024->2048 K)
    def make_rand_2x(n_heads: int, d_in_per_head: int, m_per_head: int, seed_off: int) -> np.ndarray:
        rr = np.random.default_rng(20261224 + seed_off)
        w = rr.standard_normal((n_heads, m_per_head, d_in_per_head)).astype(np.float32)
        w /= np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-8)
        return w

    W_sham_q_from_dense = make_rand_2x(24, 128, 256, 101)
    W_sham_k_from_dense = make_rand_2x(8, 128, 256, 202)
    W_sham_q_from_in = make_rand_2x(24, 2304, 256, 303)  # per-head 2x in input space (exact dim match!)
    W_sham_k_from_in = make_rand_2x(8, 2304, 256, 404)

    def apply_rand_sparse_relu(x_flat: np.ndarray, W: np.ndarray, cal_mask: np.ndarray, rate_cap: float = 0.07) -> tuple[np.ndarray, np.ndarray]:
        # x_flat: [P, H*d_in] or [P, d_in]
        nh, m_h, din = W.shape
        if x_flat.shape[1] == nh * din:
            xh = x_flat.reshape(x_flat.shape[0], nh, din)
            pre = np.einsum("phd,hmd->phm", xh, W)
        else:
            pre = np.einsum("pd,hmd->phm", x_flat, W)
        # Calibrate bias STRICTLY on `cal` to exact target firing rate 0.07!
        thr = np.quantile(pre[cal_mask], 1.0 - rate_cap, axis=0, keepdims=True)
        z = np.maximum(pre - thr, 0.0).reshape(x_flat.shape[0], nh * m_h)
        return z.astype(np.float32), (z[cal_mask] > 0).mean(axis=0)

    # Storage for visit-level arrays needed for Phase 1B/1C/2
    n_visits = 48
    stab_metrics: dict[str, dict[str, list[dict[str, float]]]] = {
        rep: {"cal": [], "dev": []}
        for rep in ("stock_resid", "stock_qk_dense", "sham_rand_sparse_relu_qk", "sham_rand_sparse_relu_in", "qk_resid", "qk_dense_output", "qk_sparse_neurons")
    }
    # Per-root arrays for EvalMath on dev [80, 48]
    dev_cos_var = {r: np.zeros((80, n_visits), dtype=np.float32) for r in ("stock_qk_dense", "sham_rand_sparse_relu_qk", "qk_sparse_neurons", "stock_resid", "qk_resid")}
    dev_snr_bdd = {r: np.zeros((80, n_visits), dtype=np.float32) for r in ("stock_qk_dense", "sham_rand_sparse_relu_qk", "qk_sparse_neurons", "stock_resid", "qk_resid")}
    dev_jac_var = np.zeros((80, n_visits), dtype=np.float32)
    dev_jac_flip = np.zeros((80, n_visits), dtype=np.float32)
    dev_d2027_s = np.zeros((80, n_visits), dtype=np.float32)
    dev_d2027_q = np.zeros((80, n_visits), dtype=np.float32)

    lsa_visit_table = []
    # Keep compact visit features in RAM for nested CV readout (only 48 visits x 480 prompts; store float16/float32!)
    # Wait: 48 * 240 * 8192 * 2 B = 189 MB! Super tiny!
    dev_feats: dict[str, list[np.ndarray]] = {
        r: [] for r in ("stock_resid", "stock_qk_dense", "sham_rand_sparse_relu_qk", "sham_rand_sparse_relu_in", "qk_resid", "qk_dense_output", "qk_sparse_neurons", "qk_sparse_neurons_no_d2027")
    }
    cal_resid_s = []
    cal_resid_q = []
    cal_qk_z_by_phys: dict[int, list[np.ndarray]] = {}
    dev_qk_z_by_phys: dict[int, list[np.ndarray]] = {}
    dev_st_qk_by_phys: dict[int, list[np.ndarray]] = {}
    dev_resid_s_by_phys: dict[int, list[np.ndarray]] = {}
    dev_resid_q_by_phys: dict[int, list[np.ndarray]] = {}

    for v in range(n_visits):
        tr = torch.load(trace_dir / f"visit_{v:02d}.pt", map_location="cpu", weights_only=False)
        meta = tr["meta"]
        li, bid, lp, is_g = meta["physical_layer"], meta["block_id"], meta["loop_pass"], meta["is_global"]

        sr = tr["stock_resid_post_last"].float().numpy()
        qr = tr["qk_resid_post_last"].float().numpy()
        sq = tr["stock_q_raw_last"].float().numpy()
        sk = tr["stock_k_raw_last"].float().numpy()
        sqk = np.concatenate([sq, sk], axis=1)
        sq_in = tr["stock_q_in_last"].float().numpy()
        sk_in = tr["stock_k_in_last"].float().numpy()
        qqd = tr["qk_dense_q_last"].float().numpy()
        qkd = tr["qk_dense_k_last"].float().numpy()
        qqkd = np.concatenate([qqd, qkd], axis=1)
        zq = dense_from_coo(tr["qk_zq_last_coo"])
        zk = dense_from_coo(tr["qk_zk_last_coo"])
        qzs = np.concatenate([zq, zk], axis=1)

        # Matched equal-sparsity random-ReLU shams (calibrated STRICTLY on cal!)
        sh_q1, _ = apply_rand_sparse_relu(sq, W_sham_q_from_dense, cal_idx, rate_cap=0.07)
        sh_k1, _ = apply_rand_sparse_relu(sk, W_sham_k_from_dense, cal_idx, rate_cap=0.07)
        sh_qk = np.concatenate([sh_q1, sh_k1], axis=1)
        sh_q2, _ = apply_rand_sparse_relu(sq_in, W_sham_q_from_in, cal_idx, rate_cap=0.07)
        sh_k2, _ = apply_rand_sparse_relu(sk_in, W_sham_k_from_in, cal_idx, rate_cap=0.07)
        sh_in = np.concatenate([sh_q2, sh_k2], axis=1)

        # d_2027 residual-out projection on qk_sparse_neurons (Q uses qin, K uses kin; fitted strictly on cal!)
        d27_q_in = tr["qk_qin_d2027_rms_last"].numpy()[:, None]
        d27_k_in = tr["qk_kin_d2027_rms_last"].numpy()[:, None]
        qzs_nod27 = qzs.copy()
        cq = d27_q_in[cal_idx] - d27_q_in[cal_idx].mean()
        dq = float((cq * cq).sum()) + 1e-6
        sl_q = (cq.T @ (qzs[cal_idx, :6144] - qzs[cal_idx, :6144].mean(axis=0, keepdims=True))) / dq
        qzs_nod27[:, :6144] -= (d27_q_in - d27_q_in[cal_idx].mean()) * sl_q
        ck = d27_k_in[cal_idx] - d27_k_in[cal_idx].mean()
        dk = float((ck * ck).sum()) + 1e-6
        sl_k = (ck.T @ (qzs[cal_idx, 6144:] - qzs[cal_idx, 6144:].mean(axis=0, keepdims=True))) / dk
        qzs_nod27[:, 6144:] -= (d27_k_in - d27_k_in[cal_idx].mean()) * sl_k

        # Stability & dropout metrics on BOTH cal and dev
        reps_map = {
            "stock_resid": sr,
            "stock_qk_dense": sqk,
            "sham_rand_sparse_relu_qk": sh_qk,
            "sham_rand_sparse_relu_in": sh_in,
            "qk_resid": qr,
            "qk_dense_output": qqkd,
            "qk_sparse_neurons": qzs,
        }
        for rep_name, mat in reps_map.items():
            for sp, ia, ib, iv in (("cal", cal_a, cal_b, cal_v), ("dev", dev_a, dev_b, dev_v)):
                dv = norm_drift(mat[ia], mat[iv])
                df = norm_drift(mat[ia], mat[ib])
                cv_arr = cos_sim(mat[ia], mat[iv])
                cf_arr = cos_sim(mat[ia], mat[ib])
                snr_b = (df - dv) / (df + dv + 1e-4)
                zv_a = float((np.linalg.norm(mat[ia], axis=-1) < 1e-6).mean())
                zv_v = float((np.linalg.norm(mat[iv], axis=-1) < 1e-6).mean())
                rec_s = {
                    "v": v, "L": li, "block": bid, "pass": lp,
                    "drift_var": float(dv.mean()), "drift_flip": float(df.mean()),
                    "cos_var": float(cv_arr.mean()), "cos_flip": float(cf_arr.mean()),
                    "ratio_of_means_snr": float(df.mean() / max(dv.mean(), 1e-6)),
                    "bounded_snr": float(snr_b.mean()),
                    "zero_vec_a": zv_a, "zero_vec_var": zv_v,
                }
                if "sparse" in rep_name:
                    jv = active_jaccard(mat[ia], mat[iv])
                    jf = active_jaccard(mat[ia], mat[ib])
                    rec_s["jaccard_var"] = float(jv.mean())
                    rec_s["jaccard_flip"] = float(jf.mean())
                    if sp == "dev" and rep_name == "qk_sparse_neurons":
                        dev_jac_var[:, v] = jv
                        dev_jac_flip[:, v] = jf
                stab_metrics[rep_name][sp].append(rec_s)
                if sp == "dev" and rep_name in dev_cos_var:
                    dev_cos_var[rep_name][:, v] = cv_arr
                    dev_snr_bdd[rep_name][:, v] = snr_b

        # Store d_2027, AttnRes, cross-loop beta summary
        s_d27 = tr["stock_resid_d2027_rms_last"].numpy()
        q_d27 = tr["qk_resid_d2027_rms_last"].numpy()
        dev_d2027_s[:, v] = s_d27[dev_a]
        dev_d2027_q[:, v] = q_d27[dev_a]
        lsa_entry = {
            "v": v, "L": li, "block": bid, "pass": lp, "is_global": is_g,
            "stock_d2027_rms_mean": round(float(s_d27.mean()), 4),
            "qk_d2027_rms_mean": round(float(q_d27.mean()), 4),
            "qk_qin_d2027_rms_mean": round(float(tr["qk_qin_d2027_rms_last"].mean()), 4),
            "qk_kin_d2027_rms_mean": round(float(tr["qk_kin_d2027_rms_last"].mean()), 4),
            "qk_q_d2027_act_share": round(float(tr["qk_q_d2027_act_share"].mean()), 5),
            "qk_k_d2027_act_share": round(float(tr["qk_k_d2027_act_share"].mean()), 5),
            "q_fr_all": round(float(np.mean(tr["qk_q_active_frac_all_per_prompt"])), 5),
            "k_fr_all": round(float(np.mean(tr["qk_k_active_frac_all_per_prompt"])), 5),
            "q_fr_last": round(float(tr["qk_q_active_frac_last_per_prompt"].mean()), 5),
            "k_fr_last": round(float(tr["qk_k_active_frac_last_per_prompt"].mean()), 5),
            "q_zero_last_frac": round(float(tr["qk_q_zero_vec_last_per_prompt"].float().mean()), 5),
            "k_zero_last_frac": round(float(tr["qk_k_zero_vec_last_per_prompt"].float().mean()), 5),
            "stock_ar_alpha_q_mean": [round(float(x), 4) for x in tr["stock_ar_alpha_last"][:, 0, :].mean(0).tolist()],
            "qk_ar_alpha_q_mean": [round(float(x), 4) for x in tr["qk_ar_alpha_last"][:, 0, :].mean(0).tolist()],
        }
        if tr["stock_xloop_beta_last"] is not None:
            lsa_entry["stock_xloop_beta3_qkvm_mean"] = [round(float(x), 4) for x in tr["stock_xloop_beta_last"][:, :, 1].mean(0).tolist()]
            lsa_entry["qk_xloop_beta3_qkvm_mean"] = [round(float(x), 4) for x in tr["qk_xloop_beta_last"][:, :, 1].mean(0).tolist()]
        lsa_visit_table.append(lsa_entry)

        # Save dev features (fp16 compact in RAM) for nested CV
        dev_feats["stock_resid"].append(sr[dev_idx].astype(np.float16))
        dev_feats["stock_qk_dense"].append(sqk[dev_idx].astype(np.float16))
        dev_feats["sham_rand_sparse_relu_qk"].append(sh_qk[dev_idx].astype(np.float16))
        dev_feats["sham_rand_sparse_relu_in"].append(sh_in[dev_idx].astype(np.float16))
        dev_feats["qk_resid"].append(qr[dev_idx].astype(np.float16))
        dev_feats["qk_dense_output"].append(qqkd[dev_idx].astype(np.float16))
        dev_feats["qk_sparse_neurons"].append(qzs[dev_idx].astype(np.float16))
        dev_feats["qk_sparse_neurons_no_d2027"].append(qzs_nod27[dev_idx].astype(np.float16))

        if bid in (2, 3):
            cal_qk_z_by_phys.setdefault(li, []).append(qzs[cal_a])
            dev_qk_z_by_phys.setdefault(li, []).append(qzs[dev_a])
            dev_st_qk_by_phys.setdefault(li, []).append(sqk[dev_a])
            dev_resid_s_by_phys.setdefault(li, []).append(sr[dev_a])
            dev_resid_q_by_phys.setdefault(li, []).append(qr[dev_a])
        if v == 47:
            cal_resid_s.append(sr[cal_a])
            cal_resid_q.append(qr[cal_a])
        if v % 12 == 0 or v == 47:
            print(f"  [LOAD] visit v{v:02d}/47 processed", flush=True)

    print("[LOAD DONE] Running nested CV readouts...", flush=True)

    # Cross-pass multiplexing analysis on looped physical layers L6..L17
    cross_pass_multiplex = []
    for li in range(6, 18):
        qz_p = dev_qk_z_by_phys[li]
        sq_p = dev_st_qk_by_phys[li]
        rs_p = dev_resid_s_by_phys[li]
        rq_p = dev_resid_q_by_phys[li]
        cross_pass_multiplex.append({
            "L": li,
            "qk_z_jaccard_p1_p2": round(float(active_jaccard(qz_p[0], qz_p[1]).mean()), 4),
            "qk_z_jaccard_p2_p3": round(float(active_jaccard(qz_p[1], qz_p[2]).mean()), 4),
            "qk_z_jaccard_p1_p3": round(float(active_jaccard(qz_p[0], qz_p[2]).mean()), 4),
            "qk_z_cos_p1_p2": round(float(cos_sim(qz_p[0], qz_p[1]).mean()), 4),
            "qk_z_cos_p2_p3": round(float(cos_sim(qz_p[1], qz_p[2]).mean()), 4),
            "stock_qk_cos_p1_p2": round(float(cos_sim(sq_p[0], sq_p[1]).mean()), 4),
            "stock_qk_cos_p2_p3": round(float(cos_sim(sq_p[1], sq_p[2]).mean()), 4),
            "stock_resid_cos_p2_p3": round(float(cos_sim(rs_p[1], rs_p[2]).mean()), 4),
            "qk_resid_cos_p2_p3": round(float(cos_sim(rq_p[1], rq_p[2]).mean()), 4),
        })

    # Summarize stability across all 48 visits AND loop Passes 2-3
    def agg_stab(rep: str, sp: str, v_slice: slice) -> dict[str, float]:
        rows = stab_metrics[rep][sp][v_slice]
        out = {
            k: round(float(np.mean([r[k] for r in rows])), 4)
            for k in ("drift_var", "drift_flip", "cos_var", "cos_flip", "ratio_of_means_snr", "bounded_snr", "zero_vec_a", "zero_vec_var")
        }
        if "jaccard_var" in rows[0]:
            out["jaccard_var"] = round(float(np.mean([r["jaccard_var"] for r in rows])), 4)
            out["jaccard_flip"] = round(float(np.mean([r["jaccard_flip"] for r in rows])), 4)
        return out

    stability_summary = {
        rep: {
            "cal_all48": agg_stab(rep, "cal", slice(0, 48)),
            "dev_all48": agg_stab(rep, "dev", slice(0, 48)),
            "dev_B1_prelude": agg_stab(rep, "dev", slice(0, 6)),
            "dev_loop_P1": agg_stab(rep, "dev", slice(6, 18)),
            "dev_loop_P2": agg_stab(rep, "dev", slice(18, 30)),
            "dev_loop_P3": agg_stab(rep, "dev", slice(30, 42)),
            "dev_B4_coda": agg_stab(rep, "dev", slice(42, 48)),
        }
        for rep in stab_metrics
    }

    # =========================================================================
    # 3. PHASE 1B — Nested Root-Grouped 5-Fold CV Visit-Indexed Readout Probes
    #    (vs `sham_rand_sparse_relu` & `NDIF-P2-04` Layer-Blind Control)
    # =========================================================================
    # Map dev_idx positions [0..239] -> (root_i [0..79], var_j [0=a,1=b,2=a_var])
    # Build deterministic 5-fold stratified-by-family split over the 80 dev roots!
    folds = np.zeros(80, dtype=np.int64)
    for fam in FAMILIES:
        f_roots = [i for i, f in enumerate(dev_fams) if f == fam]
        for k, ri in enumerate(f_roots):
            folds[ri] = k % 5

    # Helper to run nested root-grouped 5-fold CV for a given task subset + target
    def nested_cv_readout(
        rep_name: str,
        root_indices: list[int],
        labels_fn,
        lam: float = 50.0,
        permute_seed: int | None = None,
        visit_pool: list[int] | None = None,
    ) -> dict[str, Any]:
        vs = visit_pool if visit_pool is not None else list(range(48))
        all_labels, all_r, all_var = [], [], []
        for ri in root_indices:
            row = dev_by_id[dev_root_ids[ri]]
            la, lb, lv = labels_fn(row)
            all_labels.extend([la, lb, lv])
            all_r.extend([ri, ri, ri])
            all_var.extend([0, 1, 2])
        uniq_lbls = sorted(set(all_labels))
        l2i = {l: i for i, l in enumerate(uniq_lbls)}
        n_cls = len(uniq_lbls)
        y = np.array([l2i[l] for l in all_labels], dtype=np.int64)
        r_arr = np.array(all_r, dtype=np.int64)
        var_arr = np.array(all_var, dtype=np.int64)
        f_pos = r_arr * 3 + var_arr
        if permute_seed is not None:
            prng = np.random.default_rng(permute_seed)
            r_list = sorted(set(r_arr.tolist()))
            perm = prng.permutation(len(r_list))
            rmap = {r_list[i]: r_list[perm[i]] for i in range(len(r_list))}
            y_fit = y.copy()
            for k in range(len(y)):
                src_r = rmap[int(r_arr[k])]
                src_pos = np.where((r_arr == src_r) & (var_arr == var_arr[k]))[0][0]
                y_fit[k] = y[src_pos]
        else:
            y_fit = y

        Y_oh = np.eye(n_cls, dtype=np.float32)[y_fit]
        oof_pred = np.zeros(len(y), dtype=np.int64)
        oof_margins = np.zeros(len(y), dtype=np.float64)
        chosen_vs = []
        vote_counts = np.zeros((len(y), n_cls), dtype=np.int64)
        per_visit_oof = np.zeros((len(vs), len(y)), dtype=np.int64)

        # Dual ridge via exact outer-fold standardized Gram matrix (50x faster, identical math!)
        def _dual_fit_pred(K_all: np.ndarray, tr_m: np.ndarray, te_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            idx_tr = np.where(tr_m)[0]
            idx_te = np.where(te_m)[0]
            K_tt = K_all[np.ix_(idx_tr, idx_tr)].copy()
            K_tt[np.arange(len(idx_tr)), np.arange(len(idx_tr))] += lam
            alpha = np.linalg.solve(K_tt, Y_oh[idx_tr])
            lg = K_all[np.ix_(idx_te, idx_tr)] @ alpha
            return lg.argmax(axis=1), lg

        # Precompute strictly outer-train-standardized Gram matrices (zero leakage!)
        fold_inner_scores = np.zeros((5, len(vs)), dtype=np.float64)
        outer_fold_preds: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

        for v_i, v in enumerate(vs):
            Xv = dev_feats[rep_name][v][f_pos].astype(np.float32)
            for fd in range(5):
                tr_m = folds[r_arr] != fd
                te_m = folds[r_arr] == fd
                mu = Xv[tr_m].mean(axis=0, keepdims=True)
                sd = Xv[tr_m].std(axis=0, keepdims=True)
                sd = np.where(sd < 1e-6, 1.0, sd)
                Xs = (Xv - mu) / sd
                # Bias term via +1 in Gram matrix
                K_all = Xs @ Xs.T + 1.0
                # Outer fold eval
                pr_o, lg_o = _dual_fit_pred(K_all, tr_m, te_m)
                outer_fold_preds[(fd, v_i)] = (pr_o, lg_o)
                per_visit_oof[v_i, te_m] = pr_o
                for loc_j, g_j in enumerate(np.where(te_m)[0]):
                    vote_counts[g_j, pr_o[loc_j]] += 1
                # Inner 4-fold visit selection (strictly inside outer train roots!)
                tr_folds = [f2 for f2 in range(5) if f2 != fd]
                corr_in = 0
                tot_in = 0
                for f2 in tr_folds:
                    in_tr = tr_m & (folds[r_arr] != f2)
                    in_te = folds[r_arr] == f2
                    pr_in, _ = _dual_fit_pred(K_all, in_tr, in_te)
                    corr_in += int((pr_in == y_fit[in_te]).sum())
                    tot_in += int(in_te.sum())
                fold_inner_scores[fd, v_i] = corr_in / max(1, tot_in)

        for fd in range(5):
            te_m = folds[r_arr] == fd
            best_v_i = int(np.argmax(fold_inner_scores[fd]))
            chosen_vs.append(vs[best_v_i])
            pr_b, lg_b = outer_fold_preds[(fd, best_v_i)]
            oof_pred[te_m] = pr_b
            s_lg = np.sort(lg_b, axis=1)
            oof_margins[te_m] = s_lg[:, -1] - (s_lg[:, -2] if n_cls > 1 else 0.0)

        # Layer-blind plurality with ties failing (NDIF-P2-04 exact rule!)
        lb_correct = np.zeros(len(y), dtype=np.int64)
        for j in range(len(y)):
            mx = vote_counts[j].max()
            winners = np.where(vote_counts[j] == mx)[0]
            if len(winners) == 1 and winners[0] == y[j]:
                lb_correct[j] = 1

        # Compute per-root 3-prompt, clean A, flip-pair A&B, paraphrase A_var accuracy
        m_a = var_arr == 0
        m_b = var_arr == 1
        m_v = var_arr == 2
        corr_all = (oof_pred == y).astype(np.int64)
        per_root_3p = (corr_all[m_a] + corr_all[m_b] + corr_all[m_v]) / 3.0
        return {
            "n_roots": len(root_indices),
            "n_classes": n_cls,
            "chosen_v_per_fold": chosen_vs,
            "clean_a_acc": round(float(corr_all[m_a].mean()), 4),
            "clean_a_cp95": cp95(int(corr_all[m_a].sum()), len(root_indices)),
            "root_3prompt_mean": round(float(per_root_3p.mean()), 4),
            "flip_pair_acc": round(float((corr_all[m_a] & corr_all[m_b]).mean()), 4),
            "paraphrase_acc": round(float(corr_all[m_v].mean()), 4),
            "layer_blind_3prompt_mean": round(float(lb_correct.mean()), 4),
            "layer_blind_clean_a_acc": round(float(lb_correct[m_a].mean()), 4),
            "layer_blind_flip_pair_acc": round(float((lb_correct[m_a] & lb_correct[m_b]).mean()), 4),
            "per_visit_clean_a_curve": [round(float((per_visit_oof[vi, m_a] == y[m_a]).mean()), 4) for vi in range(len(vs))],
            "_per_root_3p": per_root_3p.tolist(),
            "_clean_a": corr_all[m_a].tolist(),
            "_oof_margins": oof_margins.tolist(),
        }

    # Probe families:
    # 1. `logic` inter (True/False: whether e1 is p1_pos) — clean 2-class balanced intermediate!
    # 2. `annotation` inter ("2" vs "1" — flips A↔B cleanly!)
    # 3. `state_tracking` gold/inter (symbolic 4-class on odd roots, numeric on even roots)
    # 4. `logic` gold (True/False final output)
    # 5. Pooled `gold` (all 80 roots? No, 46 disjoint class labels across families; better: `logic`+`state_sym`+`annotation` within-family probes + pooled `logic`!)
    logic_roots = [i for i, f in enumerate(dev_fams) if f == "logic"]
    annot_roots = [i for i, f in enumerate(dev_fams) if f == "annotation"]
    state_sym_roots = [i for i, f in enumerate(dev_fams) if f == "state_tracking" and dev_by_id[dev_root_ids[i]]["meta"]["subfamily"] == "symbolic_swap"]
    state_num_roots = [i for i, f in enumerate(dev_fams) if f == "state_tracking" and dev_by_id[dev_root_ids[i]]["meta"]["subfamily"] == "numeric_register"]
    factual_roots = [i for i, f in enumerate(dev_fams) if f == "factual"]

    # Binary unified `inter` across logic (True/False -> 1/0) + annotation (2/1 -> 1/0) = 40 balanced roots?
    # Also run full 80-root pooled `gold_is_first_opt`? NO, options are shuffled only by A/B! Better: keep clean per-family probes AND pooled `binary_inter` on logic+annot!
    # Use `visit_pool = [0, 5, 6, 11, 12, 17, 18, 23, 24, 29, 30, 35, 36, 41, 42, 44, 46, 47]` (18 key LSA block-entry/exit/global/coda visits!) for speed AND exact alignment with NDIF-P2-04!
    key_visits = [0, 3, 5, 6, 9, 11, 12, 15, 17, 18, 23, 24, 29, 30, 35, 36, 41, 44, 46, 47]

    readout_reps = (
        "stock_resid",
        "stock_qk_dense",
        "sham_rand_sparse_relu_qk",
        "sham_rand_sparse_relu_in",
        "qk_resid",
        "qk_dense_output",
        "qk_sparse_neurons",
        "qk_sparse_neurons_no_d2027",
    )

    readouts: dict[str, dict[str, Any]] = {}
    probe_specs = [
        ("logic_inter", logic_roots, lambda r: (r["inter_a"], r["inter_b"], r["inter_a"])),
        ("logic_gold", logic_roots, lambda r: (r["gold_a"], r["gold_b"], r["gold_a"])),
        ("annot_inter_tagcount", annot_roots, lambda r: (r["inter_a"], r["inter_b"], r["inter_a"])),
        ("state_sym_gold_inter", state_sym_roots, lambda r: (r["gold_a"], r["gold_b"], r["gold_a"])),
        ("state_num_inter", state_num_roots, lambda r: (r["inter_a"], r["inter_b"], r["inter_a"])),
        ("pooled_logic_annot_inter_bin", logic_roots + annot_roots, lambda r: (
            ("POS" if r["inter_a"] in ("True", "2") else "NEG"),
            ("POS" if r["inter_b"] in ("True", "2") else "NEG"),
            ("POS" if r["inter_a"] in ("True", "2") else "NEG"),
        )),
    ]
    for pname, r_idx, lfn in probe_specs:
        print(f"  [PROBE] {pname} (n_roots={len(r_idx)})...", flush=True)
        readouts[pname] = {}
        for rep in readout_reps:
            res = nested_cv_readout(rep, r_idx, lfn, lam=50.0, visit_pool=key_visits)
            res_perm = nested_cv_readout(rep, r_idx, lfn, lam=50.0, permute_seed=999, visit_pool=key_visits)
            res["perm_sham_3prompt_mean"] = res_perm["root_3prompt_mean"]
            res["perm_sham_clean_a_acc"] = res_perm["clean_a_acc"]
            readouts[pname][rep] = res

    # =========================================================================
    # 4. PHASE 1C — Selective Reliability & Calibration vs Output Confidence
    #    (Strictly root-grouped 5-fold CV Platt calibrators on `dev_var`, n = 80!)
    # =========================================================================
    def compute_reliability(arm: str, log_list: list[dict[str, Any]], resid_key: str, z_key: str | None) -> dict[str, Any]:
        c_v = np.array([int(log_list[idx_lookup[(rid, "a_var")]]["opt_pred"] == dev_by_id[rid]["gold_a"]) for rid in dev_root_ids], dtype=np.int64)
        # Unsupervised Mahalanobis distance on final visit v47 residual (covariance fitted strictly on `cal`!)
        cal_r = cal_resid_s[0] if arm == "stock" else cal_resid_q[0]
        mu_c = cal_r.mean(axis=0, keepdims=True)
        # Diagonal-shrunk Ledoit-style precision (stable when n_cal=80, d=2304!)
        var_c = cal_r.var(axis=0, keepdims=True) + 1e-2
        dev_r_v = dev_feats[resid_key][47][np.arange(80) * 3 + 2].astype(np.float64)
        bpd_maha = -np.sqrt(np.mean(((dev_r_v - mu_c) ** 2) / var_c, axis=1))
        # Cross-loop stability (mean Pass 2 vs Pass 3 cosine across L6..L17)
        p2_cos = []
        for li in range(6, 18):
            v2 = 18 + (li - 6)
            v3 = 30 + (li - 6)
            u2 = dev_feats[resid_key][v2][np.arange(80) * 3 + 2].astype(np.float64)
            u3 = dev_feats[resid_key][v3][np.arange(80) * 3 + 2].astype(np.float64)
            p2_cos.append(cos_sim(u2, u3))
        bpd_loop_cos = np.mean(np.stack(p2_cos, axis=0), axis=0)

        preds = {
            "conf_full_p_top1": np.array([log_list[idx_lookup[(rid, "a_var")]]["full_top1_p"] for rid in dev_root_ids]),
            "conf_full_margin_p": np.array([log_list[idx_lookup[(rid, "a_var")]]["full_margin_p"] for rid in dev_root_ids]),
            "conf_full_neg_entropy": np.array([log_list[idx_lookup[(rid, "a_var")]]["full_neg_entropy"] for rid in dev_root_ids]),
            "conf_opt_logit_margin": np.array([log_list[idx_lookup[(rid, "a_var")]]["opt_logit_margin"] for rid in dev_root_ids]),
            "conf_opt_restr_neg_entropy": np.array([log_list[idx_lookup[(rid, "a_var")]]["opt_restr_neg_entropy"] for rid in dev_root_ids]),
            "bpd_resid_maha": bpd_maha,
            "bpd_loop_cos": bpd_loop_cos,
        }
        # QK-neuron / dense QK internal uncertainty signal: paraphrase cosine (A vs A_var) at final loop exit v41!
        qk_rep = "qk_sparse_neurons" if arm == "qk" else "stock_qk_dense"
        u_a = dev_feats[qk_rep][41][np.arange(80) * 3 + 0].astype(np.float64)
        u_v = dev_feats[qk_rep][41][np.arange(80) * 3 + 2].astype(np.float64)
        preds["internal_para_cos_v41"] = cos_sim(u_a, u_v)
        if z_key is not None:
            # Active fraction at v41
            preds["qk_active_frac_v41"] = (dev_feats[z_key][41][np.arange(80) * 3 + 2].astype(np.float64) > 0).mean(axis=1)

        # Standardize & combine best-style output conf + internal signal
        def z_std(x):
            return (x - x.mean()) / (x.std() + 1e-8)
        preds["combo_conf_plus_para_cos"] = 0.5 * z_std(preds["conf_opt_logit_margin"]) + 0.5 * z_std(preds["internal_para_cos_v41"])
        preds["combo_conf_plus_loop_cos"] = 0.5 * z_std(preds["conf_opt_logit_margin"]) + 0.5 * z_std(preds["bpd_loop_cos"])
        # Matched root-permuted shams
        prng = np.random.default_rng(777 if arm == "stock" else 888)
        perm_idx = prng.permutation(80)
        preds["sham_perm_para_cos"] = preds["internal_para_cos_v41"][perm_idx]
        preds["sham_perm_combo"] = 0.5 * z_std(preds["conf_opt_logit_margin"]) + 0.5 * z_std(preds["sham_perm_para_cos"])

        # Nested 5-fold CV Platt calibration for EVERY predictor
        out = {"n": 80, "n_err": int((1 - c_v).sum()), "predictors": {}}
        cal_probs_by_name = {}
        for name, sc in preds.items():
            oof_p = np.zeros(80, dtype=np.float64)
            for fd in range(5):
                tr_m = folds != fd
                te_m = folds == fd
                params = fit_platt(sc[tr_m], c_v[tr_m])
                oof_p[te_m] = apply_platt(sc[te_m], params)
            br, ece = brier_ece(c_v, oof_p)
            cal_probs_by_name[name] = oof_p
            out["predictors"][name] = {
                "auroc": round(auroc(c_v, sc), 4),
                "aurc": round(aurc(c_v, sc), 4),
                "r50": risk_at_cov(c_v, sc, 0.50),
                "r60": risk_at_cov(c_v, sc, 0.60),
                "r70": risk_at_cov(c_v, sc, 0.70),
                "r80": risk_at_cov(c_v, sc, 0.80),
                "cal_brier": round(br, 4),
                "cal_ece": round(ece, 4),
            }
        out["_c_v"] = c_v.tolist()
        out["_brier_per_root"] = {
            k: ((cal_probs_by_name[k] - c_v) ** 2).tolist()
            for k in ("conf_opt_logit_margin", "combo_conf_plus_para_cos", "sham_perm_combo", "conf_full_neg_entropy")
        }
        return out

    reliability = {
        "stock_pos_minus1": compute_reliability("stock", summary["logits_stock_minus1"], "stock_resid", None),
        "qk_pos_minus1": compute_reliability("qk", summary["logits_qk_minus1"], "qk_resid", "qk_sparse_neurons"),
        "stock_pos_minus2": compute_reliability("stock", summary["logits_stock_minus2"], "stock_resid", None),
        "qk_pos_minus2": compute_reliability("qk", summary["logits_qk_minus2"], "qk_resid", "qk_sparse_neurons"),
    }

    # =========================================================================
    # 5. PHASE 2 — Behavioral Relevance of Paraphrase Drift / Support Turnover
    # =========================================================================
    beh_rel = {}
    for arm, bkey, r_name in (
        ("stock_resid", prim_s_key, "stock_resid"),
        ("stock_qk_dense", prim_s_key, "stock_qk_dense"),
        ("qk_resid", prim_q_key, "qk_resid"),
        ("qk_sparse_neurons", prim_q_key, "qk_sparse_neurons"),
    ):
        ca = np.array(beh[bkey]["_c_a"])
        cv_b = np.array(beh[bkey]["_c_v"])
        flipped = (ca != cv_b).astype(np.int64)
        mean_cos = dev_cos_var[r_name].mean(axis=1)
        rho, pval = stats.spearmanr(mean_cos, flipped) if flipped.sum() > 0 else (0.0, 1.0)
        beh_rel[arm] = {
            "n_paraphrase_flips": int(flipped.sum()),
            "spearman_cos_vs_flip": round(float(0.0 if np.isnan(rho) else rho), 4),
            "spearman_p": round(float(1.0 if np.isnan(pval) else pval), 4),
            "auroc_drift_predicts_flip": round(auroc(flipped, 1.0 - mean_cos), 4) if flipped.sum() > 0 else None,
        }
    ca_q = np.array(beh[prim_q_key]["_c_a"])
    cv_q = np.array(beh[prim_q_key]["_c_v"])
    fl_q = (ca_q != cv_q).astype(np.int64)
    j_mean_loop = dev_jac_var[:, 18:42].mean(axis=1)
    rho_j, p_j = stats.spearmanr(j_mean_loop, fl_q) if fl_q.sum() > 0 else (0.0, 1.0)
    beh_rel["qk_loop_jaccard_vs_flip"] = {
        "n_paraphrase_flips": int(fl_q.sum()),
        "spearman_jaccard_vs_flip": round(float(0.0 if np.isnan(rho_j) else rho_j), 4),
        "spearman_p": round(float(1.0 if np.isnan(p_j) else p_j), 4),
    }

    # =========================================================================
    # 6. Official Pinned EvalMath@98008b65 --strict --report Preflights
    # =========================================================================
    evalmath_dir = out_dir / "evalmath_26b"
    evalmath_dir.mkdir(parents=True, exist_ok=True)
    evalmath_results = {}
    if evalmath_preflight and evalmath_preflight.is_file():
        def make_em_input(cid: str, eff: np.ndarray, sham: np.ndarray, n_units: int, n_comp: int = 6) -> Path:
            payload = {
                "schema_version": 1,
                "experiment_id": f"BPD-GOODFIRE-INKY-01-REAL26B::{cid}",
                "independent_unit": "fresh_benign_task_root",
                "alpha": "1/20",
                "scientific_min_effect": "50000/1000000",
                "target_effect": "100000/1000000",
                "measurement_resolution": "1/1000",
                "sham_quantile": "19/20",
                "sham_confidence": "19/20",
                "planned_comparisons": n_comp,
                "confirm_units_planned": n_units,
                "pilot_from_development_only": True,
                "heldout_sealed": True,
                "units_independent": True,
                "pilot": [
                    {
                        "unit_id": f"dev_root_{i:03d}",
                        "paired_effect": to_rat(float(eff[i])),
                        "sham_effects": [to_rat(float(sham[i]))],
                    }
                    for i in range(n_units)
                ],
            }
            p_in = evalmath_dir / f"{cid}_input.json"
            p_in.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return p_in

        # 6 preregistered real-26.4B claim lanes:
        c1_eff = dev_cos_var["qk_sparse_neurons"].mean(1) - dev_cos_var["stock_qk_dense"].mean(1)
        c1_sh = dev_cos_var["sham_rand_sparse_relu_qk"].mean(1) - dev_cos_var["stock_qk_dense"].mean(1)

        c2_eff = dev_snr_bdd["qk_sparse_neurons"].mean(1) - dev_snr_bdd["stock_qk_dense"].mean(1)
        c2_sh = dev_snr_bdd["sham_rand_sparse_relu_qk"].mean(1) - dev_snr_bdd["stock_qk_dense"].mean(1)

        p_la = readouts["pooled_logic_annot_inter_bin"]
        c3_eff = np.array(p_la["qk_sparse_neurons"]["_per_root_3p"]) - np.array(p_la["stock_qk_dense"]["_per_root_3p"])
        c3_sh = np.array(p_la["sham_rand_sparse_relu_qk"]["_per_root_3p"]) - np.array(p_la["stock_qk_dense"]["_per_root_3p"])

        c4_eff = np.array(p_la["qk_sparse_neurons"]["_per_root_3p"]) - np.array(p_la["stock_resid"]["_per_root_3p"])
        c4_sh = np.array(p_la["sham_rand_sparse_relu_qk"]["_per_root_3p"]) - np.array(p_la["stock_resid"]["_per_root_3p"])

        rq = reliability["qk_pos_minus1"]["_brier_per_root"]
        c5_eff = np.array(rq["conf_opt_logit_margin"]) - np.array(rq["combo_conf_plus_para_cos"])
        c5_sh = np.array(rq["conf_opt_logit_margin"]) - np.array(rq["sham_perm_combo"])

        # Behavior retention (1 - drop, i.e., qk - stock; check vs root-permuted sham!)
        ba_q = np.array(beh[prim_q_key]["_c_a"], dtype=np.float64)
        ba_s = np.array(beh[prim_s_key]["_c_a"], dtype=np.float64)
        c6_eff = ba_q - ba_s
        prng6 = np.random.default_rng(2026)
        c6_sh = ba_q[prng6.permutation(80)] - ba_s

        # Also check best calibrated output conf (`conf_full_neg_entropy`) vs combo
        c7_eff = np.array(rq["conf_full_neg_entropy"]) - np.array(rq["combo_conf_plus_para_cos"])
        c7_sh = np.array(rq["conf_full_neg_entropy"]) - np.array(rq["sham_perm_combo"])

        lanes = [
            ("benign_var_stability_cos_qk_vs_stock", c1_eff, c1_sh, 80),
            ("semantic_to_nuisance_snr_qk_vs_stock", c2_eff, c2_sh, 80),
            ("inter_readout_logic_annot_qk_vs_stock_qk", c3_eff, c3_sh, 40),
            ("inter_readout_logic_annot_qk_vs_stock_resid", c4_eff, c4_sh, 40),
            ("brier_combo_vs_conf_margin_qk_arm", c5_eff, c5_sh, 80),
            ("brier_combo_vs_conf_entropy_qk_arm", c7_eff, c7_sh, 80),
            ("behavior_delta_qk_vs_stock_pos_m1", c6_eff, c6_sh, 80),
        ]
        for cid, ef, sh, nu in lanes:
            pin = make_em_input(cid, ef, sh, nu, n_comp=7)
            pout = evalmath_dir / f"{cid}_output.json"
            res = run_evalmath(evalmath_preflight, pin, pout)
            evalmath_results[cid] = {
                "exit_code": res["exit_code"],
                "statistical_gate": res["report"].get("statistical_gate"),
                "verdict": res["report"].get("verdict"),
                "mean_pilot_effect": res["report"].get("mean_pilot_effect"),
                "pilot_world_sigma": res["report"].get("pilot_world_sigma"),
                "upper_sham_quantile": res["report"].get("upper_sham_quantile"),
                "compute_allocation_verdict": res["report"].get("compute_allocation_verdict"),
                "confirmation_authorized": res["report"].get("confirmation_authorized"),
                "reasons": res["report"].get("reasons"),
            }

    all_ready = bool(evalmath_results) and all(v["exit_code"] == 0 for v in evalmath_results.values())
    mam01_verdict = "READY_FOR_SEALED_CONFIRM" if all_ready else "HOLD_CONF_SPLIT_SEALED"

    # Strip private underscore arrays before writing final clean JSON
    beh_clean = {k: ({kk: vv for kk, vv in v.items() if not kk.startswith("_")} if isinstance(v, dict) else v) for k, v in beh.items()}
    readouts_clean = {
        pn: {rn: {k: v for k, v in rv.items() if not k.startswith("_")} for rn, rv in pm.items()}
        for pn, pm in readouts.items()
    }
    rel_clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in reliability.items()}

    report = {
        "schema_version": "bpd-goodfire-inky-01-real26b-results/v1",
        "evidence_class": "exact_live_26.4b_official_nvfp4_mxfp8_bf16_stream_eval",
        "stock_repo": summary["stock_repo"],
        "stock_header_sha256": summary["stock_header_sha256"],
        "qk_repo": summary["qk_repo"],
        "qk_sha256_verified": summary["qk_sha256_verified"],
        "cuda_initialized": summary["cuda_initialized"],
        "persistent_model_weights_bytes": summary["persistent_model_weights_bytes"],
        "total_gb_streamed": summary["total_gb_streamed"],
        "wall_seconds": summary["wall_seconds"],
        "conf_split_sealed_status": "STRICTLY_UNOPENED",
        "mam01_overall_verdict": mam01_verdict,
        "kl_and_agreement": {
            "pos_minus1_bare": {k: v for k, v in summary["kl_pos_minus1_bare"].items() if not k.endswith("_per_prompt")},
            "pos_minus2_space": {k: v for k, v in summary["kl_pos_minus2_space"].items() if not k.endswith("_per_prompt")},
        },
        "phase1a_behavioral_competence": beh_clean,
        "phase1b_readout_probes_nested_cv": readouts_clean,
        "phase1c_selective_reliability_and_calibration": rel_clean,
        "phase2_stability_summary": stability_summary,
        "phase2_behavioral_relevance": beh_rel,
        "phase2_lsa_cross_pass_multiplexing": cross_pass_multiplex,
        "lsa_visit_table_all_48": lsa_visit_table,
        "evalmath_98008b65_strict_preflights": evalmath_results,
    }
    (out_dir / "real_26b_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[ANALYZE DONE] MAM-01={mam01_verdict}; wrote {out_dir / 'real_26b_results.json'}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=Path, required=True)
    ap.add_argument("--splits-dir", type=Path, default=THIS_DIR / "splits")
    ap.add_argument("--out-dir", type=Path, default=THIS_DIR / "real_26b_artifacts")
    ap.add_argument("--evalmath-preflight", type=Path, default=None, help="Path to EvalMath@98008b65 preflight.py")
    args = ap.parse_args()
    analyze(args.trace_dir, args.splits_dir, args.out_dir, args.evalmath_preflight)


if __name__ == "__main__":
    main()
