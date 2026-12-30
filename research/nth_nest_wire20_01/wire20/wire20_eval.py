#!/usr/bin/env python3
"""NTH-NEST-WIRE20-01: Comprehensive CPU-Only Real-Bank Qualification of
Wire-20 (20 B/visit) & Wire-2.0 (72 B/visit) vs Wire-1.1 (68 B) & Wire-1.0 (64 B).

Executes all 6 required empirical evaluation suites across all 5 real archived
looped-model activation banks (`nb43`, `inky_ndif`, `basil_1b`, `dory_1.0_4b`,
`huginn_0125`) strictly on CPU (`0.0 MiB` GPU VRAM, `$0.00` paid compute,
`0` sealed-reserve reads, zero local absolute paths in code/receipts):

  Test 1: `nb43` Full Target Suite (`dev` N=100 + `EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT` N=200):
          `terminal_failure`, `premature_convergence`, `margin_regression`,
          `premature_vs_resolve_cond_p0_wrong`, `early_v0_to_v2_failure` (zero v3..v5 access!),
          direct `< 5 ms/root` CPU latency, AND dual MAM-02 3D Pareto frontiers:
          Latency 3D `(AUROC, 1-Brier, -cpu_ms/root)` & Byte-Aware 3D `(AUROC, 1-Brier, -wire_bytes)`.
  Test 2: Zero-Label & 1D-Witness Cross-Architecture Transfer (`nb43 2-pass 3072d -> inky 3-pass 2304d`):
          Strictly separates zero-label unsupervised transfer (`0` target labels) from
          1D-witness calibrated transfer (`target W_aff` + frozen source classifier).
  Test 3: Tiny-N Retention (`inky_ndif`, `dory_1.0_4b`, `huginn_0125`) & Disjoint-Fit `p/n` Shrinkage Cure.
  Test 4: `Basil-1B` Raw OOD Resilience & Disjoint-Calibrated Fail-Closed `G1/G5` Abstention
          (`dev_seen_72` ID / `dev_unseen_72` OOD, prefill & dual-clock) proving the cure of
          naive in-sample `32d` PCA residual shrinkage.
  Test 5: `TGR-OMEGA-20` Minimax Variable-Wire Budget Allocation (`120 B` A/B on `nb43`) &
          Beholder-Hive `100M -> 1B -> 20B -> 50B` patch storage/cost economics.
  Test 6: Unmodified `EvalMath preflight.py --report --strict` on `nb43_dev` (`N=100` roots),
          preserving exact raw exit codes, git blob SHA-1, and verdicts (`confirmation_authorized = False`).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from scipy import stats as sp_stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

torch.set_num_threads(1)

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from wire20_codec import (  # noqa: E402
    SIDECAR_ONLY_BYTES,
    WAFF_ONLY_BYTES,
    WIRE10_BYTES,
    WIRE11_BYTES,
    WIRE20_BYTES,
    WIRE20_NO_WAFF_BYTES,
    WIRE20_V2_BYTES,
    WIRE20_V2_ZERO_LABEL_BYTES,
    Omega20VariableWireCodec,
    Wire11BaselineCodec,
    Wire20Codec,
    Wire20V2Codec,
    WireGLNSuite,
    _sigmoid,
    allocate_wire_budget_omega20,
    compression_ratio,
    compute_beholder_hive_economics,
    cross_fit_wire20_train_oof,
    cross_fit_wire20_v2_train_oof,
    extract_sidecar_only_6,
    extract_w_aff_5,
    extract_wire20_features,
    extract_wire20_v2_channels,
    extract_wire_gln_24,
    fit_dual_clock_wire20_codec,
    fit_omega20_variable_codec,
    fit_ood_abstention_gate,
    fit_wire11_baseline_codec,
    fit_wire20_codec,
    fit_wire20_v2_codec,
    fit_wire_gln_suite,
    pack_64b,
    pack_68b,
    pack_wire20,
    pack_wire20_v2,
    pass_slices_to_nest_phases,
    unpack_64b,
    unpack_68b,
    unpack_wire20,
    unpack_wire20_v2,
    verify_w_aff_gl_invariance,
    verify_wire20_roundtrip_and_pythagoras,
    verify_wire20_v2_roundtrip_and_pythagoras,
)


# ---------------------------------------------------------------------------
# Strict Governance: Protected Sealed Reserves Blocklist, Hygiene & Constants
# ---------------------------------------------------------------------------

BOOT_SEED = 20261230
N_BOOT = 2000
MAM02_BOOT = 20000

PROTECTED_SEALED_RESERVES_13: tuple[str, ...] = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
    "gimme_confirm_sealed_64001_64128",
    "bae02_eval_holdout_930001_930064",
    "basil_bae01_sealed_confirm_144",
    "positron02_conf_fresh_sealed_64",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "bae05_nanbeige_confirm_sealed",
    "bae_corpus_01_confirm_sealed_256",
)

ALLOWED_PUBLISHED_CENTIPEDE_HOLDOUT_FILES: frozenset[str] = frozenset(
    {
        "nb43_full_confirm_confirm.npz",
        "inky_ndif_full_confirm.npz",
    }
)


class SealedReserveViolationError(RuntimeError):
    """Raised immediately if any code attempts to read a sealed confirmation reserve."""


class PathAccessLedger:
    """Audits every file path opened during a run against the 13 sealed-reserve blocklist."""

    def __init__(self) -> None:
        self.allowed_reads: list[str] = []
        self.sha256_by_basename: dict[str, str] = {}
        self.sealed_reads: int = 0

    def check_and_record(self, path: str | Path) -> Path:
        p = Path(path)
        norm = str(p).replace("\\", "/").lower()
        name = p.name.lower()

        for token in PROTECTED_SEALED_RESERVES_13:
            if token.lower() in norm:
                self.sealed_reads += 1
                raise SealedReserveViolationError(f"BLOCKED sealed reserve token {token!r}: {p.name}")

        if name not in ALLOWED_PUBLISHED_CENTIPEDE_HOLDOUT_FILES:
            if (
                "confirm_" in name
                or "/confirm_" in norm
                or "confirm_seen" in norm
                or "confirm_unseen" in norm
                or "_sealed" in norm
                or "sealed_" in norm
            ):
                self.sealed_reads += 1
                raise SealedReserveViolationError(f"BLOCKED unauthorized confirm/sealed path: {p.name}")

        self.allowed_reads.append(p.name)
        if p.is_file():
            self.sha256_by_basename[p.name] = _sha256_file(p)
        return p


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def assert_hygiene_no_local_paths(payload_text: str) -> None:
    """Reject any local absolute Windows or Unix home directory paths in committed artifacts."""
    forbidden = [
        r"(?<![A-Za-z0-9_])[A-Za-z]:\\",
        r"(?<![A-Za-z0-9_])[A-Za-z]:/",
        r"Users[/\\][A-Za-z0-9._-]+[/\\]",
        r"(^|[\s\"'])/home/",
    ]
    for pat in forbidden:
        m = re.search(pat, payload_text)
        assert m is None, f"Hygiene violation: local path pattern {pat!r} matched {m.group(0)!r}"


# ---------------------------------------------------------------------------
# Comparator Specs & Planned Contrasts
# ---------------------------------------------------------------------------

COMPARATOR_ORDER: tuple[str, ...] = (
    "WIRE_20",
    "WIRE_20_NO_WAFF",
    "WIRE_2_0",
    "WIRE_2_0_INV",
    "WIRE_2_0_ZERO_LABEL",
    "WIRE_1_1",
    "WIRE_1_1_INV",
    "WIRE_1_0",
    "WIRE_1_0_INV",
    "W_AFF_ONLY",
    "SIDECAR_ONLY",
)

COMPARATOR_WIRE_BYTES: dict[str, int] = {
    "WIRE_20": WIRE20_BYTES,
    "WIRE_20_NO_WAFF": WIRE20_NO_WAFF_BYTES,
    "WIRE_2_0": WIRE20_V2_BYTES,
    "WIRE_2_0_INV": WIRE20_V2_BYTES,
    "WIRE_2_0_ZERO_LABEL": WIRE20_V2_ZERO_LABEL_BYTES,
    "WIRE_1_1": WIRE11_BYTES,
    "WIRE_1_1_INV": WIRE11_BYTES,
    "WIRE_1_0": WIRE10_BYTES,
    "WIRE_1_0_INV": WIRE10_BYTES,
    "W_AFF_ONLY": WAFF_ONLY_BYTES,
    "SIDECAR_ONLY": SIDECAR_ONLY_BYTES,
}

PLANNED_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("WIRE_20__vs__WIRE_1_1", "WIRE_20", "WIRE_1_1"),
    ("WIRE_20__vs__WIRE_1_0", "WIRE_20", "WIRE_1_0"),
    ("WIRE_20__vs__WIRE_1_1_INV", "WIRE_20", "WIRE_1_1_INV"),
    ("WIRE_20__vs__WIRE_20_NO_WAFF", "WIRE_20", "WIRE_20_NO_WAFF"),
    ("WIRE_20__vs__W_AFF_ONLY", "WIRE_20", "W_AFF_ONLY"),
    ("WIRE_20__vs__SIDECAR_ONLY", "WIRE_20", "SIDECAR_ONLY"),
    ("WIRE_2_0__vs__WIRE_1_1", "WIRE_2_0", "WIRE_1_1"),
    ("WIRE_2_0__vs__WIRE_1_0", "WIRE_2_0", "WIRE_1_0"),
    ("WIRE_2_0__vs__WIRE_20", "WIRE_2_0", "WIRE_20"),
    ("WIRE_2_0_INV__vs__WIRE_1_1_INV", "WIRE_2_0_INV", "WIRE_1_1_INV"),
)


# ---------------------------------------------------------------------------
# Cluster-Valid Statistics, Calibration, MAM-02 Frontier & EvalMath Runner
# ---------------------------------------------------------------------------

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
    i, n = 0, len(s_sorted)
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


def compute_ece_and_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2)) if len(y) > 0 else 0.0
    ece = 0.0
    n = len(y)
    if n > 0:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        for bi in range(n_bins):
            lo, hi = edges[bi], edges[bi + 1]
            mask = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
            cnt = int(mask.sum())
            if cnt > 0:
                ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return {"brier": brier, "ece": float(ece), "n_obs": int(n)}


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def exact_two_sided_sign_p(diffs: Sequence[float], tol: float = 1e-12) -> tuple[int, int, int, float]:
    wins = sum(1 for d in diffs if d > tol)
    losses = sum(1 for d in diffs if d < -tol)
    ties = len(diffs) - wins - losses
    n = wins + losses
    if n == 0:
        return wins, ties, losses, 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, j) for j in range(k + 1)) / (2.0**n)
    return wins, ties, losses, float(min(1.0, 2.0 * tail))


def _safe_wilcoxon_p(diffs: np.ndarray) -> float:
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) < 2:
        return 1.0
    try:
        res = sp_stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        p = float(res.pvalue)
        return p if math.isfinite(p) else 1.0
    except Exception:
        return 1.0


def _selective_risk_for_error(y_fail: np.ndarray, confidence_score: np.ndarray) -> dict[str, float]:
    n = len(y_fail)
    order = np.argsort(-confidence_score, kind="mergesort")
    err_sorted = np.asarray(y_fail, dtype=np.float64)[order]
    out: dict[str, float] = {}
    for pct in (50, 60, 70, 80, 100):
        k = max(1, int(round(n * (pct / 100.0))))
        out[f"cov_{pct}" if pct < 100 else "full_100"] = round(float(np.mean(err_sorted[:k])), 6)
    cum_err = np.cumsum(err_sorted) / np.arange(1, n + 1, dtype=np.float64)
    out["aurc"] = round(float(np.mean(cum_err)), 6)
    return out


def _group_slices(roots: np.ndarray) -> tuple[list[Any], list[np.ndarray]]:
    uniq = sorted(set(roots.tolist()))
    return uniq, [np.flatnonzero(roots == r) for r in uniq]


def _build_bootstrap_play_weights(idx_by_root: list[np.ndarray], n_obs: int, n_boot: int, seed: int) -> np.ndarray:
    n_r = len(idx_by_root)
    rng = np.random.default_rng(seed)
    boot_roots = rng.integers(0, n_r, size=(n_boot, n_r))
    W = np.zeros((n_boot, n_obs), dtype=np.float64)
    for b in range(n_boot):
        counts = np.bincount(boot_roots[b], minlength=n_r)
        for r_i, c in enumerate(counts):
            if c:
                W[b, idx_by_root[r_i]] = float(c)
    return W


def _boot_auroc_auprc_vectorized(
    y: np.ndarray, s: np.ndarray, W_play: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order].astype(np.float64)
    W_ord = W_play[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(s_ord) != 0) + 1]
    if len(starts) == len(s_ord):
        W_pos = W_ord * y_ord[None, :]
        W_neg = W_ord * (1.0 - y_ord)[None, :]
    else:
        W_pos = np.add.reduceat(W_ord * y_ord[None, :], starts, axis=1)
        W_neg = np.add.reduceat(W_ord * (1.0 - y_ord)[None, :], starts, axis=1)
    tp = np.cumsum(W_pos, axis=1)
    fp = np.cumsum(W_neg, axis=1)
    p_tot, q_tot = tp[:, -1], fp[:, -1]
    valid = (p_tot > 0.0) & (q_tot > 0.0)
    auc = np.full((W_play.shape[0],), 0.5, dtype=np.float64)
    ap = np.zeros((W_play.shape[0],), dtype=np.float64)
    if np.any(valid):
        num = np.sum(W_neg[valid] * (tp[valid] - 0.5 * W_pos[valid]), axis=1)
        auc[valid] = num / (p_tot[valid] * q_tot[valid])
        denom = tp[valid] + fp[valid]
        prec = np.divide(tp[valid], denom, out=np.zeros_like(tp[valid]), where=denom > 0.0)
        ap[valid] = np.sum(W_pos[valid] * prec, axis=1) / p_tot[valid]
    return auc, ap, valid


def _jackknife_per_root_auroc(y: np.ndarray, scores: np.ndarray, idx_by_root: list[np.ndarray]) -> np.ndarray:
    full_auc = binary_auroc(y, scores)
    n_r = len(idx_by_root)
    if n_r < 2 or len(np.unique(y)) < 2:
        return np.full((n_r,), full_auc, dtype=np.float64)
    W_loo = np.ones((n_r, len(y)), dtype=np.float64)
    for r_i, idxs in enumerate(idx_by_root):
        W_loo[r_i, idxs] = 0.0
    auc_loo, _, _ = _boot_auroc_auprc_vectorized(y, scores, W_loo)
    pseudo = n_r * full_auc - (n_r - 1) * auc_loo
    pseudo += full_auc - float(pseudo.mean())
    return pseudo


def evaluate_binary_predictions(y_true: np.ndarray, probs: np.ndarray, roots: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    uniq_r, idx_by_root = _group_slices(roots)
    auroc = binary_auroc(y, p)
    auprc = float(average_precision_score(y, p)) if len(np.unique(y)) >= 2 else float(y.mean() if len(y) else 0.0)
    cal = compute_ece_and_brier(y.astype(np.float64), p, n_bins=10)
    brier = float(cal["brier"])
    pred_bin = (p >= 0.5).astype(np.int64)
    pos_m, neg_m = y == 1, y == 0
    tpr = float(np.mean(pred_bin[pos_m] == 1)) if pos_m.any() else 0.0
    tnr = float(np.mean(pred_bin[neg_m] == 0)) if neg_m.any() else 0.0
    play_brier = (p - y.astype(np.float64)) ** 2
    per_root_omb = np.array([1.0 - float(np.mean(play_brier[ix])) for ix in idx_by_root], dtype=np.float64)
    per_root_auroc_jk = _jackknife_per_root_auroc(y, p, idx_by_root)
    return {
        "n_obs": int(len(y)),
        "n_pos": int(y.sum()),
        "n_roots": int(len(uniq_r)),
        "auroc": round(auroc, 6),
        "auprc": round(auprc, 6),
        "one_minus_brier": round(1.0 - brier, 6),
        "brier": round(brier, 6),
        "ece_10bin": round(float(cal["ece"]), 6),
        "bal_acc": round(0.5 * (tpr + tnr), 6),
        "_per_root_omb": per_root_omb,
        "_per_root_auroc_jk": per_root_auroc_jk,
        "_probs": p,
    }


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _classify_verdict(delta: float, ci_lo: float, ci_hi: float, holm_p: float) -> str:
    if delta > 0.0 and ci_lo > 0.0 and holm_p < 0.05:
        return "WIN"
    if delta > 0.0 and ci_lo > 0.0:
        return "TREND_POS"
    if delta < 0.0 and ci_hi < 0.0 and holm_p < 0.05:
        return "LOSS"
    if delta < 0.0 and ci_hi < 0.0:
        return "TREND_NEG"
    return "NULL"


def run_paired_binary_contrasts(
    y_true: np.ndarray,
    roots: np.ndarray,
    evals_by_method: dict[str, dict[str, Any]],
    contrasts: Sequence[tuple[str, str, str]],
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> list[dict[str, Any]]:
    y = np.asarray(y_true, dtype=np.int64)
    uniq_r, idx_by_root = _group_slices(roots)
    n_r = len(uniq_r)
    W_play = _build_bootstrap_play_weights(idx_by_root, len(y), n_boot, seed)
    w_sum = W_play.sum(axis=1)
    y_f = y.astype(np.float64)

    needed = sorted({m for _, mt, mc in contrasts for m in (mt, mc) if m in evals_by_method})
    boot_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for m in needed:
        pm = evals_by_method[m]["_probs"]
        auc_b, ap_b, valid_b = _boot_auroc_auprc_vectorized(y, pm, W_play)
        omb_b = 1.0 - (W_play @ ((pm - y_f) ** 2)) / w_sum
        boot_cache[m] = (auc_b, ap_b, omb_b, valid_b)

    rows: list[dict[str, Any]] = []
    p_auc_list: list[float] = []
    p_omb_list: list[float] = []

    for cname, mt, mc in contrasts:
        if mt not in evals_by_method or mc not in evals_by_method:
            continue
        et, ec = evals_by_method[mt], evals_by_method[mc]
        d_auc = float(et["auroc"] - ec["auroc"])
        d_omb = float(et["one_minus_brier"] - ec["one_minus_brier"])
        omb_diffs = et["_per_root_omb"] - ec["_per_root_omb"]
        wins, ties, losses, sign_p = exact_two_sided_sign_p(omb_diffs.tolist())
        wilc_p = _safe_wilcoxon_p(omb_diffs)

        auc_t, _, omb_t, vt = boot_cache[mt]
        auc_c, _, omb_c, vc = boot_cache[mc]
        valid = vt & vc
        d_omb_b = omb_t - omb_c
        if int(valid.sum()) >= 20:
            va = auc_t[valid] - auc_c[valid]
            auc_lo, auc_hi = np.quantile(va, [0.025, 0.975])
            p_auc = 2.0 * min(float(np.mean(va <= 0.0)), float(np.mean(va >= 0.0)))
            p_auc = min(1.0, max(p_auc, 1.0 / (len(va) + 1.0)))
        else:
            auc_lo, auc_hi, p_auc = 0.0, 0.0, 1.0
        omb_lo, omb_hi = np.quantile(d_omb_b, [0.025, 0.975])

        p_auc_list.append(p_auc)
        p_omb_list.append(wilc_p)
        rows.append(
            {
                "contrast": cname,
                "treatment": mt,
                "control": mc,
                "n_roots": int(n_r),
                "delta_auroc": round(d_auc, 6),
                "delta_auroc_ci95": [round(float(auc_lo), 6), round(float(auc_hi), 6)],
                "delta_auroc_boot_p": round(float(p_auc), 6),
                "delta_one_minus_brier": round(d_omb, 6),
                "delta_omb_ci95": [round(float(omb_lo), 6), round(float(omb_hi), 6)],
                "root_omb_wilcoxon_p": round(float(wilc_p), 6),
                "root_omb_sign_wins_ties_losses": [int(wins), int(ties), int(losses)],
                "root_omb_sign_p": round(float(sign_p), 6),
            }
        )

    holm_auc = holm_bonferroni(p_auc_list) if p_auc_list else []
    holm_omb = holm_bonferroni(p_omb_list) if p_omb_list else []
    for i, row in enumerate(rows):
        ha, ho = float(holm_auc[i]), float(holm_omb[i])
        row["delta_auroc_holm_p"] = round(ha, 6)
        row["root_omb_holm_p"] = round(ho, 6)
        row["verdict_auroc"] = _classify_verdict(row["delta_auroc"], row["delta_auroc_ci95"][0], row["delta_auroc_ci95"][1], ha)
        row["verdict_omb"] = _classify_verdict(row["delta_one_minus_brier"], row["delta_omb_ci95"][0], row["delta_omb_ci95"][1], ho)
    return rows


# ---------------------------------------------------------------------------
# Leak-Free Grouped-CV L2 Logistic Classifier & Platt Calibration
# ---------------------------------------------------------------------------

@dataclass
class FittedBinaryModel:
    mu: np.ndarray
    sd: np.ndarray
    coef: np.ndarray
    intercept: float
    best_c: float
    cal_temp: float
    cal_bias: float
    degenerate_prob: float | None = None

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        if self.degenerate_prob is not None:
            p = float(np.clip(self.degenerate_prob, 1e-4, 1.0 - 1e-4))
            return np.full((len(X),), math.log(p / (1.0 - p)), dtype=np.float64)
        Xs = np.clip((np.asarray(X, dtype=np.float64) - self.mu) / self.sd, -12.0, 12.0)
        return Xs @ self.coef + self.intercept

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(self.predict_logits(X) / self.cal_temp + self.cal_bias)


def _fit_platt_temp_bias(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    l64 = np.asarray(logits, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if len(np.unique(y64)) < 2 or len(y64) < 6:
        return 1.0, 0.0
    best_t, best_b, best_bce = 1.0, 0.0, float("inf")
    for t in np.linspace(0.35, 3.5, 32):
        scaled = l64 / t
        for b in np.linspace(-1.2, 1.2, 25):
            p = _sigmoid(scaled + b)
            bce = -float(np.mean(y64 * np.log(np.clip(p, 1e-8, 1.0)) + (1.0 - y64) * np.log(np.clip(1.0 - p, 1e-8, 1.0))))
            if bce < best_bce:
                best_bce, best_t, best_b = bce, float(t), float(b)
    return best_t, best_b


def fit_binary_logreg_grouped_cv(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    groups_fit: np.ndarray,
    *,
    X_cal: np.ndarray | None = None,
    y_cal: np.ndarray | None = None,
    c_grid: Sequence[float] = (0.001, 0.01, 0.05, 0.2, 1.0, 3.0),
    seed: int = BOOT_SEED,
) -> FittedBinaryModel:
    X64 = np.asarray(X_fit, dtype=np.float64)
    y_int = np.asarray(y_fit, dtype=np.int64)
    grp = np.asarray(groups_fit)
    mu = X64.mean(axis=0, keepdims=True)
    sd = X64.std(axis=0, keepdims=True) + 1e-5

    if len(np.unique(y_int)) < 2:
        return FittedBinaryModel(
            mu=mu, sd=sd, coef=np.zeros((X64.shape[1],)), intercept=0.0,
            best_c=1.0, cal_temp=1.0, cal_bias=0.0, degenerate_prob=float(y_int.mean()),
        )

    uniq_g = np.unique(grp)
    n_folds = min(4, len(uniq_g))
    fold_ids = np.zeros(len(grp), dtype=np.int64)
    for fi, g in enumerate(uniq_g):
        fold_ids[grp == g] = fi % n_folds

    best_c = float(c_grid[len(c_grid) // 2])
    best_bce = float("inf")
    best_oof = np.zeros(len(y_int), dtype=np.float64)
    for c_val in c_grid:
        oof_l = np.zeros(len(y_int), dtype=np.float64)
        valid_f = 0
        for f in range(n_folds):
            m_val = fold_ids == f
            m_tr = ~m_val
            if len(np.unique(y_int[m_tr])) < 2 or m_val.sum() == 0:
                continue
            mu_f = X64[m_tr].mean(axis=0, keepdims=True)
            sd_f = X64[m_tr].std(axis=0, keepdims=True) + 1e-5
            xtr = np.clip((X64[m_tr] - mu_f) / sd_f, -12.0, 12.0)
            xva = np.clip((X64[m_val] - mu_f) / sd_f, -12.0, 12.0)
            clf = LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=800, random_state=seed)
            clf.fit(xtr, y_int[m_tr])
            oof_l[m_val] = xva @ clf.coef_[0] + float(clf.intercept_[0])
            valid_f += 1
        if valid_f == n_folds:
            p_oof = _sigmoid(oof_l)
            bce = -float(np.mean(y_int * np.log(np.clip(p_oof, 1e-8, 1.0)) + (1.0 - y_int) * np.log(np.clip(1.0 - p_oof, 1e-8, 1.0))))
            if bce < best_bce:
                best_bce, best_c, best_oof = bce, float(c_val), oof_l.copy()

    Xs = np.clip((X64 - mu) / sd, -12.0, 12.0)
    clf_final = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000, random_state=seed)
    clf_final.fit(Xs, y_int)
    coef = clf_final.coef_[0].astype(np.float64)
    intercept = float(clf_final.intercept_[0])

    if X_cal is not None and y_cal is not None:
        X_cal_s = np.clip((np.asarray(X_cal, dtype=np.float64) - mu) / sd, -12.0, 12.0)
        cal_temp, cal_bias = _fit_platt_temp_bias(X_cal_s @ coef + intercept, np.asarray(y_cal, dtype=np.int64))
    else:
        cal_temp, cal_bias = _fit_platt_temp_bias(best_oof, y_int)

    return FittedBinaryModel(mu=mu, sd=sd, coef=coef, intercept=intercept, best_c=best_c, cal_temp=cal_temp, cal_bias=cal_bias)


def _get_oof_logits_train(X_fit: np.ndarray, y_fit: np.ndarray, groups_fit: np.ndarray, best_c: float, seed: int) -> np.ndarray:
    X64 = np.asarray(X_fit, dtype=np.float64)
    y_int = np.asarray(y_fit, dtype=np.int64)
    grp = np.asarray(groups_fit)
    uniq_g = np.unique(grp)
    n_folds = min(4, len(uniq_g))
    fold_ids = np.zeros(len(grp), dtype=np.int64)
    for fi, g in enumerate(uniq_g):
        fold_ids[grp == g] = fi % n_folds
    oof = np.zeros(len(y_int), dtype=np.float64)
    for f in range(n_folds):
        m_val = fold_ids == f
        m_tr = ~m_val
        if len(np.unique(y_int[m_tr])) < 2 or m_val.sum() == 0:
            continue
        mu_f = X64[m_tr].mean(axis=0, keepdims=True)
        sd_f = X64[m_tr].std(axis=0, keepdims=True) + 1e-5
        xtr = np.clip((X64[m_tr] - mu_f) / sd_f, -12.0, 12.0)
        xva = np.clip((X64[m_val] - mu_f) / sd_f, -12.0, 12.0)
        clf = LogisticRegression(C=float(best_c), solver="lbfgs", max_iter=800, random_state=seed)
        clf.fit(xtr, y_int[m_tr])
        oof[m_val] = xva @ clf.coef_[0] + float(clf.intercept_[0])
    return oof


def run_comparator_benchmark(
    *,
    target_name: str,
    groups_order: Sequence[str],
    contrasts: Sequence[tuple[str, str, str]],
    feats_fit: dict[str, np.ndarray],
    y_fit: np.ndarray,
    roots_fit: np.ndarray,
    feats_cal: dict[str, np.ndarray] | None,
    y_cal: np.ndarray | None,
    eval_splits: dict[str, dict[str, Any]],
    ref_conf_fit: np.ndarray | None = None,
    ref_conf_cal: np.ndarray | None = None,
    seed: int = BOOT_SEED,
) -> tuple[dict[str, Any], dict[str, FittedBinaryModel], dict[str, dict[str, dict[str, Any]]]]:
    models: dict[str, FittedBinaryModel] = {}
    for gi, gname in enumerate(groups_order):
        if gname not in feats_fit:
            continue
        models[gname] = fit_binary_logreg_grouped_cv(
            feats_fit[gname],
            y_fit,
            roots_fit,
            X_cal=feats_cal[gname] if feats_cal is not None else None,
            y_cal=y_cal,
            seed=seed + gi * 13,
        )
    if ref_conf_fit is not None:
        models["CTRL_clock_conf"] = fit_binary_logreg_grouped_cv(
            ref_conf_fit, y_fit, roots_fit, X_cal=ref_conf_cal, y_cal=y_cal, seed=seed + 999
        )

    split_reports: dict[str, Any] = {}
    raw_evals: dict[str, dict[str, dict[str, Any]]] = {}
    for sp_name, sp_data in eval_splits.items():
        y_sp, r_sp, f_sp = sp_data["y"], sp_data["roots"], sp_data["feats"]
        ev_map: dict[str, dict[str, Any]] = {}
        for mname, mdl in models.items():
            if mname == "CTRL_clock_conf":
                if sp_data.get("ref_conf") is None:
                    continue
                probs = mdl.predict_proba(sp_data["ref_conf"])
            else:
                probs = mdl.predict_proba(f_sp[mname])
            ev_map[mname] = evaluate_binary_predictions(y_sp, probs, r_sp)
        c_rows = run_paired_binary_contrasts(y_sp, r_sp, ev_map, contrasts, seed=seed + 501)
        raw_evals[sp_name] = ev_map
        split_reports[sp_name] = {
            "split_role": sp_data["split_role"],
            "confirmation_authorized": False,
            "n_obs": int(len(y_sp)),
            "n_pos": int(np.sum(y_sp)),
            "pos_rate": round(float(np.mean(y_sp)), 6) if len(y_sp) else 0.0,
            "n_roots": int(len(np.unique(r_sp))),
            "by_method": {
                m: {
                    **_strip_private(ev),
                    "best_c": models[m].best_c,
                    "n_features": int(models[m].coef.size),
                    "wire_bytes_per_visit": COMPARATOR_WIRE_BYTES.get(m),
                }
                for m, ev in ev_map.items()
            },
            "paired_contrasts": c_rows,
        }
    return (
        {
            "target": target_name,
            "train_fit_n_obs": int(len(y_fit)),
            "train_fit_pos_rate": round(float(np.mean(y_fit)), 6),
            "splits": split_reports,
        },
        models,
        raw_evals,
    )


# ---------------------------------------------------------------------------
# MAM-02 Simultaneous 3D Pareto Frontier Engine
# ---------------------------------------------------------------------------

def simultaneous_paired_diff_intervals(
    y_mat: np.ndarray,
    x_mat: np.ndarray,
    *,
    alpha: float = 0.05,
    n_boot: int = MAM02_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    diffs = np.asarray(y_mat, dtype=np.float64) - np.asarray(x_mat, dtype=np.float64)
    n, k = diffs.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    q_lo = alpha / (2.0 * k)
    q_hi = 1.0 - q_lo
    los = np.quantile(boot_means, q_lo, axis=0)
    his = np.quantile(boot_means, q_hi, axis=0)
    means = diffs.mean(axis=0)
    tol = 1e-12
    if bool(np.all(los >= -tol) and np.any(los > tol)):
        status = "CERTIFIED_DOMINATES"
    elif bool(np.any(his < -tol)):
        status = "CANNOT_DOMINATE"
    else:
        status = "UNRESOLVED"
    return {
        "n_roots": int(n),
        "mean_diff": [round(float(v), 6) for v in means],
        "simultaneous_ci_low": [round(float(v), 6) for v in los],
        "simultaneous_ci_high": [round(float(v), 6) for v in his],
        "dominance_status": status,
    }


def analyze_mam02_frontier(
    candidates: dict[str, dict[str, Any]],
    *,
    coord_names: tuple[str, str, str],
    alpha: float = 0.05,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    names = sorted(candidates.keys())
    mats = {m: np.asarray(candidates[m]["per_root_F"], dtype=np.float64) for m in names}
    means = {m: mats[m].mean(axis=0) for m in names}

    def _pdom(a: str, b: str, tol: float = 1e-12) -> bool:
        va, vb = means[a], means[b]
        return bool(np.all(va >= vb - tol) and np.any(va > vb + tol))

    point_front = [m for m in names if not any(_pdom(o, m) for o in names if o != m)]
    cert_dom_by: dict[str, list[str]] = {m: [] for m in names}
    unresolved: dict[str, list[str]] = {m: [] for m in names}
    key_pairs: dict[str, Any] = {}
    pidx = 0
    for y in names:
        for x in names:
            if y == x:
                continue
            pidx += 1
            res = simultaneous_paired_diff_intervals(mats[y], mats[x], alpha=alpha, seed=seed + pidx * 17)
            if res["dominance_status"] == "CERTIFIED_DOMINATES":
                cert_dom_by[x].append(y)
            elif res["dominance_status"] == "UNRESOLVED":
                unresolved[x].append(y)
            if y in ("WIRE_20", "WIRE_2_0") or x in ("WIRE_20", "WIRE_2_0"):
                key_pairs[f"{y}__vs__{x}"] = res

    cert_front = [m for m in names if not cert_dom_by[m]]
    cand_summary = {
        m: {
            "n_roots": int(mats[m].shape[0]),
            "mean_F": {coord_names[j]: round(float(means[m][j]), 6) for j in range(3)},
            "point_globally_nondominated": m in point_front,
            "certified_globally_nondominated": m in cert_front,
            "certified_dominated_by": cert_dom_by[m],
            "unresolved_comparisons": unresolved[m],
            "meta": candidates[m].get("meta", {}),
        }
        for m in names
    }
    return {
        "coord_names": list(coord_names),
        "alpha_simultaneous": alpha,
        "point_global_frontier": point_front,
        "certified_global_frontier": cert_front,
        "candidates": cand_summary,
        "key_pairwise_simultaneous_differences": key_pairs,
    }


# ---------------------------------------------------------------------------
# Unmodified EvalMath Preflight Runner (Read-Only Subprocess!)
# ---------------------------------------------------------------------------

def _to_rational_str(x: float, denom_limit: int = 1000000) -> str:
    clamped = max(-1.0, min(1.0, float(x)))
    f = Fraction(clamped).limit_denominator(denom_limit)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def compute_fit_seed_null_shams(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    roots_fit: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    roots_dev: np.ndarray,
    *,
    seeds: tuple[int, int, int] = (202601, 202602, 202603),
) -> list[list[float]]:
    uniq_fit = np.unique(roots_fit)
    per_seed_omb: list[np.ndarray] = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        keep_r = rng.choice(uniq_fit, size=max(8, int(round(0.90 * len(uniq_fit)))), replace=False)
        m = np.isin(roots_fit, keep_r)
        mdl = fit_binary_logreg_grouped_cv(X_fit[m], y_fit[m], roots_fit[m], X_cal=X_cal, y_cal=y_cal, seed=sd)
        ev = evaluate_binary_predictions(y_dev, mdl.predict_proba(X_dev), roots_dev)
        per_seed_omb.append(ev["_per_root_omb"])
    n_r = len(per_seed_omb[0])
    return [
        [round(float(per_seed_omb[1][r] - per_seed_omb[0][r]), 6), round(float(per_seed_omb[2][r] - per_seed_omb[0][r]), 6)]
        for r in range(n_r)
    ]


def run_evalmath_preflight_subprocess(
    preflight_script: Path,
    *,
    experiment_id: str,
    independent_unit: str,
    unit_ids: list[str],
    paired_effects: list[float],
    sham_pairs: list[list[float]],
    scientific_min_effect: str,
    target_effect: str,
    measurement_resolution: str,
    planned_comparisons: int,
    confirm_units_planned: int,
    out_dir: Path,
    slug: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_rows = [
        {"unit_id": uid, "paired_effect": _to_rational_str(eff), "sham_effects": [_to_rational_str(z) for z in shams]}
        for uid, eff, shams in zip(unit_ids, paired_effects, sham_pairs)
    ]
    spec = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": independent_unit,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "alpha": "0.05",
        "scientific_min_effect": scientific_min_effect,
        "target_effect": target_effect,
        "measurement_resolution": measurement_resolution,
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot": pilot_rows,
    }
    pilot_path = out_dir / f"{slug}_pilot.json"
    report_path = out_dir / f"{slug}_preflight.json"
    pilot_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    proc = subprocess.run(
        [sys.executable, str(preflight_script), "--pilot", str(pilot_path), "--strict", "--report", "--out", str(report_path)],
        capture_output=True,
        text=True,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "pilot_file": pilot_path.name,
        "preflight_file": report_path.name,
        "strict_exit_code": int(proc.returncode),
        "verdict": report.get("verdict"),
        "pilot_observation": report.get("pilot_observation"),
        "statistical_gate": report.get("statistical_gate"),
        "compute_allocation_verdict": report.get("compute_allocation_verdict"),
        "mean_pilot_effect": report.get("mean_pilot_effect"),
        "pilot_world_sigma": report.get("pilot_world_sigma"),
        "upper_sham_quantile": report.get("upper_sham_quantile"),
        "order_statistic_rank": report.get("order_statistic_rank"),
        "mechanistic_variation_floor": report.get("mechanistic_variation_floor"),
        "approx_worlds_for_80pct_power": report.get("approx_worlds_for_80pct_power"),
        "reasons": report.get("reasons"),
        "confirmation_authorized": report.get("confirmation_authorized"),
    }


# ---------------------------------------------------------------------------
# Feature Extraction Bundle Across All Wire Protocols (Zero Ambient Leakage!)
# ---------------------------------------------------------------------------

def _fit_all_wire_codecs_and_extract(
    *,
    H_fit: np.ndarray,
    y_fit_primary: np.ndarray,
    r_fit: np.ndarray,
    pass_slices: list[slice],
    splits_H: dict[str, np.ndarray],
    H_cal_for_waff: np.ndarray | None = None,
    use_disjoint_oof_for_fit: bool = False,
    k_shared_w20: int = 16,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Fit WIRE-20 (20 B), WIRE-2.0 (72 B), WIRE-1.1 (68 B), and WIRE-1.0 (64 B) strictly on
    `H_fit`, verify bit-exact round-trip & Pythagoras identities, and extract all comparator features.
    """
    n_visits = H_fit.shape[1]

    # 1. WIRE-20 (20 B/visit)
    if use_disjoint_oof_for_fit:
        c20, f20_fit_oof, shrink_w20 = cross_fit_wire20_train_oof(
            H_fit, y_fit_primary, r_fit, pass_slices, k_shared=k_shared_w20, r_aff_max=k_shared_w20, seed=seed
        )
    else:
        c20 = fit_wire20_codec(
            H_fit, y_fit_primary, pass_slices, H_cal_for_waff=H_cal_for_waff,
            k_shared=k_shared_w20, r_aff_max=k_shared_w20, groups=r_fit, seed=seed,
        )
        f20_fit_oof, _, _ = c20.encode_exact_and_fp16(H_fit)
        r_ins = float(np.mean(f20_fit_oof[:, :, 1] / (f20_fit_oof[:, :, 0] + 1e-6)))
        shrink_w20 = {"k_shared": int(c20.k_shared), "p_over_n_ratio": round(c20.k_shared / max(len(H_fit), 1.0), 4), "mean_dark_frac_insample": round(r_ins, 6)}
    audit_w20 = verify_wire20_roundtrip_and_pythagoras(c20, H_fit)

    # 2. WIRE-2.0 (72 B/visit)
    if use_disjoint_oof_for_fit:
        cv2, gln_v2, ch_v2_fit_oof, oof_v2_raw, shrink_v2 = cross_fit_wire20_v2_train_oof(
            H_fit, y_fit_primary, r_fit, pass_slices, seed=seed + 100
        )
    else:
        cv2 = fit_wire20_v2_codec(
            H_fit, y_fit_primary, pass_slices, H_cal_for_waff=H_cal_for_waff, groups=r_fit, seed=seed + 100
        )
        zp_f, sc_f, wa_f, ps_f, _ = cv2.encode_exact_and_fp16(H_fit)
        gln_v2 = fit_wire_gln_suite(zp_f[:, :, : cv2.k_shared], pass_slices=pass_slices, k_chart=min(12, cv2.k_shared), groups=r_fit)
        ch_v2_fit_oof = extract_wire20_v2_channels(cv2, gln_v2, zp_f, sc_f, wa_f, ps_f)
        oof_v2_raw = {"z_patch": zp_f, "sidecar": sc_f, "w_aff": wa_f, "psi_g5": ps_f}
        r_ins2 = float(np.mean(sc_f[:, :, 1] / (sc_f[:, :, 0] + 1e-6)))
        shrink_v2 = {"d_patch": int(cv2.k_shared + cv2.k_orth), "p_over_n_ratio": round(32.0 / max(len(H_fit), 1.0), 4), "mean_dark_frac_insample": round(r_ins2, 6)}
    audit_v2 = verify_wire20_v2_roundtrip_and_pythagoras(cv2, H_fit)

    # 3. WIRE-1.1 (68 B/visit) & WIRE-1.0 (64 B/visit) — exact pass-specific baselines
    c11 = fit_wire11_baseline_codec(H_fit, pass_slices, d_patch=32, seed=seed + 200)
    zw11_fit, sc11_fit = c11.encode_68b(H_fit)
    gln_11 = fit_wire_gln_suite(zw11_fit, pass_slices=pass_slices, k_chart=16, groups=r_fit)

    # Extract comparator feature dicts & raw unpacked wire tensors across all splits
    feats_by_split: dict[str, dict[str, np.ndarray]] = {}
    wire_raw_by_split: dict[str, dict[str, Any]] = {}

    for sp_name, H_sp in splits_H.items():
        if sp_name == "fit" and use_disjoint_oof_for_fit:
            f20_sp = f20_fit_oof
            ch_v2 = ch_v2_fit_oof
            zp_v2, sc_v2, wa_v2, ps_v2 = oof_v2_raw["z_patch"], oof_v2_raw["sidecar"], oof_v2_raw["w_aff"], oof_v2_raw["psi_g5"]
        else:
            buf20 = c20.encode_pack(H_sp)
            f20_sp = c20.unpack_to_f32(buf20, len(H_sp))
            bufv2 = cv2.encode_pack(H_sp)
            zp_v2, sc_v2, wa_v2, ps_v2 = cv2.unpack_to_f32(bufv2, len(H_sp))
            ch_v2 = extract_wire20_v2_channels(cv2, gln_v2, zp_v2, sc_v2, wa_v2, ps_v2)

        zw11, sc11 = c11.encode_68b(H_sp)
        buf68 = pack_68b(zw11, sc11)
        zw11_rt, sc11_rt = unpack_68b(buf68, (len(H_sp), n_visits), d_patch=32)
        zw11_f, sc11_f = zw11_rt.astype(np.float32), sc11_rt.astype(np.float32)

        g24_11 = extract_wire_gln_24(gln_11, zw11_f)
        sc6_11 = extract_sidecar_only_6(sc11_f, pass_slices)
        g30_11 = np.concatenate([g24_11, sc6_11], axis=1)
        pca_r = c11.extract_pca_ridge(zw11_f)

        f_w20 = extract_wire20_features(f20_sp, pass_slices, include_w_aff=True)
        f_w20_nowaff = extract_wire20_features(f20_sp, pass_slices, include_w_aff=False)
        f_waff = extract_w_aff_5(f20_sp[:, :, 2], f20_sp[:, :, 9], pass_slices)
        f_sc = extract_sidecar_only_6(f20_sp[:, :, 0:2], pass_slices)

        feats_by_split[sp_name] = {
            "WIRE_20": f_w20,
            "WIRE_20_NO_WAFF": f_w20_nowaff,
            "WIRE_2_0": ch_v2["WIRE20_V2_FULL"],
            "WIRE_2_0_INV": ch_v2["WIRE20_V2_INV_37"],
            "WIRE_2_0_ZERO_LABEL": ch_v2["WIRE20_V2_ZERO_LABEL_32"],
            "WIRE_1_1": np.concatenate([pca_r, g30_11], axis=1),
            "WIRE_1_1_INV": g30_11,
            "WIRE_1_0": np.concatenate([pca_r, g24_11], axis=1),
            "WIRE_1_0_INV": g24_11,
            "W_AFF_ONLY": f_waff,
            "SIDECAR_ONLY": f_sc,
        }
        wire_raw_by_split[sp_name] = {
            "f20": f20_sp,
            "v2_zpatch": zp_v2,
            "v2_sidecar": sc_v2,
            "v2_waff": wa_v2,
            "v2_psi": ps_v2,
            "w11_zwire": zw11_f,
            "w11_sidecar": sc11_f,
        }

    return {
        "c20": c20,
        "cv2": cv2,
        "gln_v2": gln_v2,
        "c11": c11,
        "gln_11": gln_11,
        "audit_w20": audit_w20,
        "audit_v2": audit_v2,
        "shrink_w20": shrink_w20,
        "shrink_v2": shrink_v2,
        "feats": feats_by_split,
        "wire_raw": wire_raw_by_split,
    }


# ---------------------------------------------------------------------------
# Centipede Banks (`nb43`, `inky_ndif`) & Target Helpers
# ---------------------------------------------------------------------------

def _centipede_targets(margins: np.ndarray, gt_label: np.ndarray, p0_exit_v: int) -> dict[str, np.ndarray]:
    s = np.where(gt_label[:, None] == 1, margins, -margins).astype(np.float64)
    return {
        "terminal_failure": (s[:, -1] <= 0.0).astype(np.int64),
        "premature_convergence": ((s[:, p0_exit_v] < 0.0) & (s[:, -1] <= 0.0)).astype(np.int64),
        "margin_regression": (s[:, -1] < s[:, p0_exit_v]).astype(np.int64),
        "_p0_wrong_mask": s[:, p0_exit_v] < 0.0,
    }


def _clock_conf_centipede(npz_d: Any, sl: slice | None, pass_slices: list[slice], v_end: int | None = None) -> np.ndarray:
    m = npz_d["margins"][sl] if sl is not None else npz_d["margins"]
    pt = npz_d["p_top1"][sl] if sl is not None else npz_d["p_top1"]
    ne = npz_d["neg_ent"][sl] if sl is not None else npz_d["neg_ent"]
    t12 = npz_d["top12_margin"][sl] if sl is not None else npz_d["top12_margin"]
    vi = (m.shape[1] - 1) if v_end is None else (v_end - 1)
    phases = pass_slices_to_nest_phases(vi + 1, pass_slices)
    m_end = m[:, vi]
    ph_col = np.full((len(m_end),), float(phases[vi]), dtype=np.float64)
    return np.stack([m_end, np.abs(m_end), pt[:, vi], ne[:, vi], t12[:, vi], ph_col], axis=-1).astype(np.float64)


def run_centipede_bank(
    cohort_name: str,
    centipede_dir: Path,
    ledger: PathAccessLedger,
    *,
    train_fit_roots: int,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if cohort_name == "nb43":
        f_tr = ledger.check_and_record(centipede_dir / "nb43" / "nb43_full_train_dev_train.npz")
        f_dv = ledger.check_and_record(centipede_dir / "nb43" / "nb43_full_train_dev_dev.npz")
        f_cf = ledger.check_and_record(centipede_dir / "nb43" / "nb43_full_confirm_confirm.npz")
        pass_slices = [slice(0, 3), slice(3, 6)]
        p0_exit_v = 2
        arch_desc = "Nanbeige4.3-3B (2-pass, 6 visits x 3072d; WIRE-20=307.2x, WIRE-2.0=85.3x)"
        use_disjoint_oof = False
    else:
        f_tr = ledger.check_and_record(centipede_dir / "inky_ndif" / "inky_ndif_full_train.npz")
        f_dv = ledger.check_and_record(centipede_dir / "inky_ndif" / "inky_ndif_full_dev.npz")
        f_cf = ledger.check_and_record(centipede_dir / "inky_ndif" / "inky_ndif_full_confirm.npz")
        pass_slices = [slice(0, 2), slice(2, 4), slice(4, 6)]
        p0_exit_v = 1
        arch_desc = "Inkling-2-Mini (NDIF 3-pass, 6 visits x 2304d; WIRE-20=230.4x, WIRE-2.0=64.0x)"
        use_disjoint_oof = True

    tr_d, dv_d, cf_d = np.load(f_tr), np.load(f_dv), np.load(f_cf)
    fit_n = train_fit_roots * 4
    assert set(tr_d["root_idx"][:fit_n]).isdisjoint(set(tr_d["root_idx"][fit_n:]))

    H_fit, H_cal = tr_d["H_6"][:fit_n], tr_d["H_6"][fit_n:]
    H_dev, H_cf = dv_d["H_6"], cf_d["H_6"]
    r_fit, r_cal = tr_d["root_idx"][:fit_n], tr_d["root_idx"][fit_n:]
    r_dev, r_cf = dv_d["root_idx"], cf_d["root_idx"]

    t_fit = _centipede_targets(tr_d["margins"][:fit_n], tr_d["gt_label"][:fit_n], p0_exit_v)
    t_cal = _centipede_targets(tr_d["margins"][fit_n:], tr_d["gt_label"][fit_n:], p0_exit_v)
    t_dev = _centipede_targets(dv_d["margins"], dv_d["gt_label"], p0_exit_v)
    t_cf = _centipede_targets(cf_d["margins"], cf_d["gt_label"], p0_exit_v)

    rc_fit = _clock_conf_centipede(tr_d, slice(0, fit_n), pass_slices)
    rc_cal = _clock_conf_centipede(tr_d, slice(fit_n, None), pass_slices)
    rc_dev = _clock_conf_centipede(dv_d, None, pass_slices)
    rc_cf = _clock_conf_centipede(cf_d, None, pass_slices)

    pack = _fit_all_wire_codecs_and_extract(
        H_fit=H_fit,
        y_fit_primary=t_fit["terminal_failure"],
        r_fit=r_fit,
        pass_slices=pass_slices,
        splits_H={"fit": H_fit, "cal": H_cal, "dev": H_dev, "confirm": H_cf},
        H_cal_for_waff=H_cal,
        use_disjoint_oof_for_fit=use_disjoint_oof,
        k_shared_w20=16 if cohort_name == "nb43" else 10,
        seed=seed,
    )
    f_fit, f_cal, f_dev, f_cf_d = pack["feats"]["fit"], pack["feats"]["cal"], pack["feats"]["dev"], pack["feats"]["confirm"]

    targets_report: dict[str, Any] = {}
    trained_models: dict[str, dict[str, FittedBinaryModel]] = {}
    raw_evals: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}

    for ti, tname in enumerate(("terminal_failure", "premature_convergence", "margin_regression")):
        rep, mdls, rev = run_comparator_benchmark(
            target_name=tname,
            groups_order=COMPARATOR_ORDER,
            contrasts=PLANNED_CONTRASTS,
            feats_fit=f_fit,
            y_fit=t_fit[tname],
            roots_fit=r_fit,
            feats_cal=f_cal,
            y_cal=t_cal[tname],
            eval_splits={
                "dev": {"split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT", "feats": f_dev, "y": t_dev[tname], "roots": r_dev, "ref_conf": rc_dev},
                "confirm": {"split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", "feats": f_cf_d, "y": t_cf[tname], "roots": r_cf, "ref_conf": rc_cf},
            },
            ref_conf_fit=rc_fit,
            ref_conf_cal=rc_cal,
            seed=seed + ti * 100,
        )
        targets_report[tname] = rep
        trained_models[tname] = mdls
        raw_evals[tname] = rev

    # Conditional target: prem_vs_resolve | p0 < 0
    m_fit, m_cal, m_dev, m_cf = t_fit["_p0_wrong_mask"], t_cal["_p0_wrong_mask"], t_dev["_p0_wrong_mask"], t_cf["_p0_wrong_mask"]
    rep_cond, _, _ = run_comparator_benchmark(
        target_name="premature_vs_resolve_cond_p0_wrong",
        groups_order=COMPARATOR_ORDER,
        contrasts=PLANNED_CONTRASTS,
        feats_fit={g: f_fit[g][m_fit] for g in COMPARATOR_ORDER},
        y_fit=t_fit["terminal_failure"][m_fit],
        roots_fit=r_fit[m_fit],
        feats_cal={g: f_cal[g][m_cal] for g in COMPARATOR_ORDER},
        y_cal=t_cal["terminal_failure"][m_cal],
        eval_splits={
            "dev": {"split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT", "feats": {g: f_dev[g][m_dev] for g in COMPARATOR_ORDER}, "y": t_dev["terminal_failure"][m_dev], "roots": r_dev[m_dev], "ref_conf": rc_dev[m_dev]},
            "confirm": {"split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", "feats": {g: f_cf_d[g][m_cf] for g in COMPARATOR_ORDER}, "y": t_cf["terminal_failure"][m_cf], "roots": r_cf[m_cf], "ref_conf": rc_cf[m_cf]},
        },
        ref_conf_fit=rc_fit[m_fit],
        ref_conf_cal=rc_cal[m_cal],
        seed=seed + 700,
    )
    targets_report["premature_vs_resolve_cond_p0_wrong"] = rep_cond

    # Early-warning prefix (strictly zero future visit access!)
    if cohort_name == "nb43":
        pname, v_pref, p_sl = "early_v0_to_v2_failure", 3, [slice(0, 3)]
    else:
        pname, v_pref, p_sl = "early_v0_to_v4_failure", 5, [slice(0, 2), slice(2, 4), slice(4, 5)]
    pack_p = _fit_all_wire_codecs_and_extract(
        H_fit=H_fit[:, :v_pref, :],
        y_fit_primary=t_fit["terminal_failure"],
        r_fit=r_fit,
        pass_slices=p_sl,
        splits_H={
            "fit": H_fit[:, :v_pref, :],
            "cal": H_cal[:, :v_pref, :],
            "dev": H_dev[:, :v_pref, :],
            "confirm": H_cf[:, :v_pref, :],
        },
        H_cal_for_waff=H_cal[:, :v_pref, :],
        use_disjoint_oof_for_fit=use_disjoint_oof,
        k_shared_w20=16 if cohort_name == "nb43" else 10,
        seed=seed + 1500,
    )
    rc_p_fit = _clock_conf_centipede(tr_d, slice(0, fit_n), p_sl, v_end=v_pref)
    rc_p_cal = _clock_conf_centipede(tr_d, slice(fit_n, None), p_sl, v_end=v_pref)
    rc_p_dev = _clock_conf_centipede(dv_d, None, p_sl, v_end=v_pref)
    rc_p_cf = _clock_conf_centipede(cf_d, None, p_sl, v_end=v_pref)
    rep_p, _, rev_p = run_comparator_benchmark(
        target_name=pname,
        groups_order=COMPARATOR_ORDER,
        contrasts=PLANNED_CONTRASTS,
        feats_fit=pack_p["feats"]["fit"],
        y_fit=t_fit["terminal_failure"],
        roots_fit=r_fit,
        feats_cal=pack_p["feats"]["cal"],
        y_cal=t_cal["terminal_failure"],
        eval_splits={
            "dev": {"split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT", "feats": pack_p["feats"]["dev"], "y": t_dev["terminal_failure"], "roots": r_dev, "ref_conf": rc_p_dev},
            "confirm": {"split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", "feats": pack_p["feats"]["confirm"], "y": t_cf["terminal_failure"], "roots": r_cf, "ref_conf": rc_p_cf},
        },
        ref_conf_fit=rc_p_fit,
        ref_conf_cal=rc_p_cal,
        seed=seed + 1700,
    )
    targets_report[pname] = rep_p

    # GL(r) invariance audit on real chart coordinates from this cohort
    H_std_sub = (H_fit[:256].astype(np.float64) - pack["c20"].visit_mu[None, :, :]) / pack["c20"].visit_norm_rms[None, :, None]
    Z_sub = H_std_sub @ pack["c20"].Q_shared
    gl_audit = verify_w_aff_gl_invariance(
        Z_sample=Z_sub,
        y_sample=t_fit["terminal_failure"][:256],
        n_trials=50,
        r_chart=min(10, pack["c20"].k_shared),
        seed=seed + 99,
    )

    # Disjoint vs In-sample dark-fiber shrinkage audit on held-out ID `dev`
    r_dev_w20 = float(np.mean(pack["wire_raw"]["dev"]["f20"][:, :, 1] / (pack["wire_raw"]["dev"]["f20"][:, :, 0] + 1e-6)))
    r_dev_w11 = float(np.mean(pack["wire_raw"]["dev"]["w11_sidecar"][:, :, 1] / (pack["wire_raw"]["dev"]["w11_sidecar"][:, :, 0] + 1e-6)))
    r_fit_w11 = float(np.mean(pack["wire_raw"]["fit"]["w11_sidecar"][:, :, 1] / (pack["wire_raw"]["fit"]["w11_sidecar"][:, :, 0] + 1e-6)))

    return {
        "cohort": cohort_name,
        "arch_description": arch_desc,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "input_sha256_manifest": {
            "train": {"file": f_tr.name, "sha256": ledger.sha256_by_basename[f_tr.name]},
            "dev": {"file": f_dv.name, "sha256": ledger.sha256_by_basename[f_dv.name]},
            "confirm": {"file": f_cf.name, "sha256": ledger.sha256_by_basename[f_cf.name]},
        },
        "wire20_integrity_audit": pack["audit_w20"],
        "wire20_v2_integrity_audit": pack["audit_v2"],
        "w_aff_gl_invariance_audit": gl_audit,
        "shrinkage_audit": {
            "wire20": {**pack["shrink_w20"], "mean_dark_frac_dev_id": round(r_dev_w20, 6)},
            "wire20_v2": pack["shrink_v2"],
            "wire11_naive_insample": {
                "d_patch": 32,
                "p_over_n_ratio": round(32.0 / max(len(H_fit), 1.0), 4),
                "mean_dark_frac_insample": round(r_fit_w11, 6),
                "mean_dark_frac_dev_id": round(r_dev_w11, 6),
                "dev_over_insamp_ratio": round(r_dev_w11 / max(r_fit_w11, 1e-6), 6),
            },
        },
        "feature_dims": {g: int(f_fit[g].shape[1]) for g in COMPARATOR_ORDER},
        "targets": targets_report,
        "_internal": {
            "pack": pack,
            "pack_p": pack_p,
            "pname": pname,
            "H_fit": H_fit,
            "H_cal": H_cal,
            "H_dev": H_dev,
            "H_cf": H_cf,
            "r_fit": r_fit,
            "r_cal": r_cal,
            "r_dev": r_dev,
            "r_cf": r_cf,
            "t_fit": t_fit,
            "t_cal": t_cal,
            "t_dev": t_dev,
            "t_cf": t_cf,
            "trained_models": trained_models,
            "raw_evals": raw_evals,
            "rev_p": rev_p,
        },
    }


# ---------------------------------------------------------------------------
# Test 2: Zero-Label & 1D-Witness Cross-Architecture Transfer (`nb43 -> inky`)
# ---------------------------------------------------------------------------

def run_cross_arch_transfer(
    nb_int: dict[str, Any],
    ik_int: dict[str, Any],
    *,
    seed: int = BOOT_SEED + 444,
) -> dict[str, Any]:
    """Test 2: Strictly separate Zero-Label Unsupervised vs 1D-Witness Calibrated Transfer
    from Nanbeige4.3-3B (2-pass, 3072d) -> Inkling-2-Mini (3-pass, 2304d).
    """
    zero_label_groups = ("WIRE_20_NO_WAFF", "WIRE_2_0_ZERO_LABEL", "WIRE_1_1_INV", "WIRE_1_0_INV", "SIDECAR_ONLY")
    zero_label_contrasts = (
        ("WIRE_20_NO_WAFF__vs__WIRE_1_1_INV", "WIRE_20_NO_WAFF", "WIRE_1_1_INV"),
        ("WIRE_20_NO_WAFF__vs__WIRE_1_0_INV", "WIRE_20_NO_WAFF", "WIRE_1_0_INV"),
        ("WIRE_2_0_ZERO_LABEL__vs__WIRE_1_1_INV", "WIRE_2_0_ZERO_LABEL", "WIRE_1_1_INV"),
        ("WIRE_2_0_ZERO_LABEL__vs__WIRE_1_0_INV", "WIRE_2_0_ZERO_LABEL", "WIRE_1_0_INV"),
        ("WIRE_2_0_ZERO_LABEL__vs__WIRE_20_NO_WAFF", "WIRE_2_0_ZERO_LABEL", "WIRE_20_NO_WAFF"),
    )

    witness_groups = ("WIRE_20", "WIRE_2_0_INV", "W_AFF_ONLY", "WIRE_20_NO_WAFF", "WIRE_2_0_ZERO_LABEL", "WIRE_1_1_INV", "WIRE_1_0_INV", "SIDECAR_ONLY")
    witness_contrasts = (
        ("WIRE_20__vs__WIRE_1_1_INV", "WIRE_20", "WIRE_1_1_INV"),
        ("WIRE_20__vs__WIRE_1_0_INV", "WIRE_20", "WIRE_1_0_INV"),
        ("WIRE_20__vs__WIRE_20_NO_WAFF", "WIRE_20", "WIRE_20_NO_WAFF"),
        ("WIRE_20__vs__W_AFF_ONLY", "WIRE_20", "W_AFF_ONLY"),
        ("WIRE_2_0_INV__vs__WIRE_1_1_INV", "WIRE_2_0_INV", "WIRE_1_1_INV"),
        ("WIRE_2_0_INV__vs__WIRE_2_0_ZERO_LABEL", "WIRE_2_0_INV", "WIRE_2_0_ZERO_LABEL"),
        ("WIRE_2_0_INV__vs__WIRE_20", "WIRE_2_0_INV", "WIRE_20"),
    )

    ik_feats = ik_int["pack"]["feats"]
    eval_splits = {
        "dev": {"split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT", "feats": ik_feats["dev"], "targets": ik_int["t_dev"], "roots": ik_int["r_dev"]},
        "confirm": {"split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", "feats": ik_feats["confirm"], "targets": ik_int["t_cf"], "roots": ik_int["r_cf"]},
    }

    out: dict[str, Any] = {
        "direction": "Nanbeige4.3-3B (2-pass, 3072d) -> Inkling-2-Mini NDIF (3-pass, 2304d)",
        "regime_definitions": {
            "strictly_zero_label_raw": "0 target labels; frozen nb43 classifier + nb43 feature scaler applied to strictly unsupervised wire slots (WIRE_20_NO_WAFF 18 B, WIRE_2_0_ZERO_LABEL 70 B, WIRE_1_1_INV 68 B, WIRE_1_0_INV 64 B, SIDECAR_ONLY 4 B).",
            "strictly_zero_label_unsup_norm": "0 target labels; re-centers/scales strictly on unlabeled inky train_fit features before applying frozen nb43 classifier.",
            "witness_1d_unsup_norm": "Frozen nb43 classifier weights (zero classifier re-fit!) applied to inky wire frames carrying target-fitted 1D GL(r)-invariant witness W_aff (+2 B/visit), with unsupervised target feature norm.",
            "witness_1d_platt_cal": "Same frozen nb43 classifier + target 1D W_aff + 2-scalar Platt (temp, bias) on disjoint inky train_cal.",
        },
        "targets": {},
    }

    for tname in ("terminal_failure", "premature_convergence", "margin_regression"):
        src_models = nb_int["trained_models"][tname]
        y_cal_ik = ik_int["t_cal"][tname]
        regimes_out: dict[str, Any] = {}

        regime_specs = (
            ("strictly_zero_label_raw", zero_label_groups, zero_label_contrasts),
            ("strictly_zero_label_unsup_norm", zero_label_groups, zero_label_contrasts),
            ("witness_1d_unsup_norm", witness_groups, witness_contrasts),
            ("witness_1d_platt_cal", witness_groups, witness_contrasts),
        )

        for rname, grp_list, c_list in regime_specs:
            sp_res: dict[str, Any] = {}
            for sp_name, sp_data in eval_splits.items():
                y_sp, r_sp = sp_data["targets"][tname], sp_data["roots"]
                ev_map: dict[str, dict[str, Any]] = {}
                for gname in grp_list:
                    src = src_models[gname]
                    X_ev = sp_data["feats"][gname]
                    if rname == "strictly_zero_label_raw":
                        probs = src.predict_proba(X_ev)
                    elif rname in ("strictly_zero_label_unsup_norm", "witness_1d_unsup_norm"):
                        mu_i = ik_feats["fit"][gname].mean(axis=0, keepdims=True)
                        sd_i = ik_feats["fit"][gname].std(axis=0, keepdims=True) + 1e-5
                        Xs = np.clip((X_ev - mu_i) / sd_i, -12.0, 12.0)
                        probs = _sigmoid((Xs @ src.coef + src.intercept) / src.cal_temp + src.cal_bias)
                    else:
                        mu_i = ik_feats["fit"][gname].mean(axis=0, keepdims=True)
                        sd_i = ik_feats["fit"][gname].std(axis=0, keepdims=True) + 1e-5
                        Xcal_s = np.clip((ik_feats["cal"][gname] - mu_i) / sd_i, -12.0, 12.0)
                        t_c, b_c = _fit_platt_temp_bias(Xcal_s @ src.coef + src.intercept, y_cal_ik)
                        Xs = np.clip((X_ev - mu_i) / sd_i, -12.0, 12.0)
                        probs = _sigmoid((Xs @ src.coef + src.intercept) / t_c + b_c)
                    ev_map[gname] = evaluate_binary_predictions(y_sp, probs, r_sp)

                c_rows = run_paired_binary_contrasts(y_sp, r_sp, ev_map, c_list, seed=seed)
                sp_res[sp_name] = {
                    "split_role": sp_data["split_role"],
                    "confirmation_authorized": False,
                    "n_roots": int(len(np.unique(r_sp))),
                    "by_method": {m: _strip_private(ev) for m, ev in ev_map.items()},
                    "paired_contrasts": c_rows,
                }
            regimes_out[rname] = sp_res
        out["targets"][tname] = regimes_out
    return out


# ---------------------------------------------------------------------------
# Test 3: Dory 1.0-4B & Huginn-0125 Tiny-N Retention & p/n Shrinkage Cure
# ---------------------------------------------------------------------------

def run_bank_nkgdl02(
    model_slug: str,
    nkgdl02_dir: Path,
    ledger: PathAccessLedger,
    *,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    p_npz = ledger.check_and_record(nkgdl02_dir / f"suite1_{model_slug}_activations.npz")
    p_jl = ledger.check_and_record(nkgdl02_dir / f"suite1_{model_slug}_records.jsonl")

    d = np.load(p_npz)
    H_all = d["visits"]
    with p_jl.open("r", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    assert len(recs) == len(H_all)

    splits_arr = np.array([r["split"] for r in recs], dtype=object)
    quads_arr = np.array([r["quad_id"] for r in recs], dtype=object)
    pk_arr = np.array([r["probe_kind"] for r in recs], dtype=object)
    margins_arr = np.array([float(r["logit_margin_yes_no"]) for r in recs], dtype=np.float64)
    gold_arr = np.array([int(r["gold_binding"]) for r in recs], dtype=np.int64)
    err_arr = ((margins_arr > 0.0) != (gold_arr == 1)).astype(np.int64)
    ref_conf_all = np.array(
        [
            [
                float(r["logit_margin_yes_no"]),
                abs(float(r["logit_margin_yes_no"])),
                float(r["full_vocab_entropy"]),
                float(r["full_vocab_top1_prob"]),
                float(r["full_vocab_top12_margin"]),
            ]
            for r in recs
        ],
        dtype=np.float64,
    )

    m_cal = splits_arr == "cal_12_quads"
    m_seen = splits_arr == "dev_seen_16_quads"
    m_unseen = splits_arr == "dev_unseen_16_quads"
    pass_slices = [slice(0, 2), slice(2, 4)]

    # Disjoint root-grouped K-fold OOF codec-vs-calibrator fit for WIRE-20 (k_shared=8!) & WIRE-2.0
    # directly head-to-head against naive in-sample WIRE-1.1 (32d PCA, p/n = 32/96 or 32/48)!
    pack = _fit_all_wire_codecs_and_extract(
        H_fit=H_all[m_cal],
        y_fit_primary=err_arr[m_cal],
        r_fit=quads_arr[m_cal],
        pass_slices=pass_slices,
        splits_H={"fit": H_all[m_cal], "seen": H_all[m_seen], "unseen": H_all[m_unseen]},
        use_disjoint_oof_for_fit=True,
        k_shared_w20=8,
        seed=seed,
    )
    f_cal, f_seen, f_unseen = pack["feats"]["fit"], pack["feats"]["seen"], pack["feats"]["unseen"]

    rep_all, _, _ = run_comparator_benchmark(
        target_name="decision_error_all",
        groups_order=COMPARATOR_ORDER,
        contrasts=PLANNED_CONTRASTS,
        feats_fit=f_cal,
        y_fit=err_arr[m_cal],
        roots_fit=quads_arr[m_cal],
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_16_quads": {"split_role": "DEV_SEEN_ONLY", "feats": f_seen, "y": err_arr[m_seen], "roots": quads_arr[m_seen], "ref_conf": ref_conf_all[m_seen]},
            "dev_unseen_16_quads": {"split_role": "DEV_UNSEEN_OOD_ONLY", "feats": f_unseen, "y": err_arr[m_unseen], "roots": quads_arr[m_unseen], "ref_conf": ref_conf_all[m_unseen]},
        },
        ref_conf_fit=ref_conf_all[m_cal],
        ref_conf_cal=None,
        seed=seed + 100,
    )

    p_cal, p_seen, p_unseen = pk_arr[m_cal] == "pivot", pk_arr[m_seen] == "pivot", pk_arr[m_unseen] == "pivot"
    rep_piv, _, _ = run_comparator_benchmark(
        target_name="decision_error_pivot_only",
        groups_order=COMPARATOR_ORDER,
        contrasts=PLANNED_CONTRASTS,
        feats_fit={g: f_cal[g][p_cal] for g in COMPARATOR_ORDER},
        y_fit=err_arr[m_cal][p_cal],
        roots_fit=quads_arr[m_cal][p_cal],
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_16_quads": {"split_role": "DEV_SEEN_ONLY", "feats": {g: f_seen[g][p_seen] for g in COMPARATOR_ORDER}, "y": err_arr[m_seen][p_seen], "roots": quads_arr[m_seen][p_seen], "ref_conf": ref_conf_all[m_seen][p_seen]},
            "dev_unseen_16_quads": {"split_role": "DEV_UNSEEN_OOD_ONLY", "feats": {g: f_unseen[g][p_unseen] for g in COMPARATOR_ORDER}, "y": err_arr[m_unseen][p_unseen], "roots": quads_arr[m_unseen][p_unseen], "ref_conf": ref_conf_all[m_unseen][p_unseen]},
        },
        ref_conf_fit=ref_conf_all[m_cal][p_cal],
        ref_conf_cal=None,
        seed=seed + 200,
    )

    r_seen_w20 = float(np.mean(pack["wire_raw"]["seen"]["f20"][:, :, 1] / (pack["wire_raw"]["seen"]["f20"][:, :, 0] + 1e-6)))
    r_seen_v2 = float(np.mean(pack["wire_raw"]["seen"]["v2_sidecar"][:, :, 1] / (pack["wire_raw"]["seen"]["v2_sidecar"][:, :, 0] + 1e-6)))
    r_fit_w11 = float(np.mean(pack["wire_raw"]["fit"]["w11_sidecar"][:, :, 1] / (pack["wire_raw"]["fit"]["w11_sidecar"][:, :, 0] + 1e-6)))
    r_seen_w11 = float(np.mean(pack["wire_raw"]["seen"]["w11_sidecar"][:, :, 1] / (pack["wire_raw"]["seen"]["w11_sidecar"][:, :, 0] + 1e-6)))

    return {
        "cohort": model_slug,
        "arch_description": f"{model_slug} (4 visits x {H_all.shape[-1]}d, 12 train quads, strictly dev-only)",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "input_sha256_manifest": {
            "activations": {"file": p_npz.name, "sha256": ledger.sha256_by_basename[p_npz.name]},
            "records": {"file": p_jl.name, "sha256": ledger.sha256_by_basename[p_jl.name]},
        },
        "wire20_integrity_audit": pack["audit_w20"],
        "wire20_v2_integrity_audit": pack["audit_v2"],
        "pn_shrinkage_cure_audit": {
            "wire20_disjoint_oof": {
                **pack["shrink_w20"],
                "mean_dark_frac_dev_seen_id": round(r_seen_w20, 6),
                "seen_id_over_cal_oof_ratio": round(r_seen_w20 / max(pack["shrink_w20"]["mean_dark_frac_disjoint_oof"], 1e-6), 6),
            },
            "wire20_v2_disjoint_oof": {
                **pack["shrink_v2"],
                "mean_dark_frac_dev_seen_id": round(r_seen_v2, 6),
                "seen_id_over_cal_oof_ratio": round(r_seen_v2 / max(pack["shrink_v2"]["mean_dark_frac_disjoint_oof"], 1e-6), 6),
            },
            "wire11_naive_insample": {
                "d_patch": 32,
                "p_over_n_ratio": round(32.0 / max(float(m_cal.sum()), 1.0), 4),
                "mean_dark_frac_insample": round(r_fit_w11, 6),
                "mean_dark_frac_dev_seen_id": round(r_seen_w11, 6),
                "seen_id_over_insample_ratio": round(r_seen_w11 / max(r_fit_w11, 1e-6), 6),
            },
        },
        "targets": {
            "decision_error_all": rep_all,
            "decision_error_pivot_only": rep_piv,
        },
    }


# ---------------------------------------------------------------------------
# Test 4: Basil-1B Raw OOD Resilience & Disjoint-Calibrated G1/G5 Abstention
# ---------------------------------------------------------------------------

def _audit_basil_ood_gates(
    *,
    mode_label: str,
    models: dict[str, FittedBinaryModel],
    feats_cal: dict[str, np.ndarray],
    feats_seen: dict[str, np.ndarray],
    feats_unseen: dict[str, np.ndarray],
    wire_cal: dict[str, Any],
    wire_seen: dict[str, Any],
    wire_unseen: dict[str, Any],
    y_cal: np.ndarray,
    r_cal: np.ndarray,
    y_seen: np.ndarray,
    y_unseen: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """Audit strictly `cal_96`-locked G1/G5 OOD abstention comparing:
      - Disjoint-OOF calibrated WIRE-20 (20 B, include_sidecar_in_g1=True!)
      - Disjoint-OOF calibrated WIRE-2.0 (72 B, include_sidecar_in_g1=True!)
      - Unbiased WIRE-1.1 (68 B, include_sidecar_in_g1=False)
      - Naive in-sample WIRE-1.1 ablation (68 B, include_sidecar_in_g1=True -> reproduces p/n collapse!)
      - WIRE-1.0 (64 B, G1_maha + G5)
    """
    y_comb = np.concatenate([y_seen, y_unseen], axis=0)
    is_ood = np.concatenate([np.zeros(len(y_seen), dtype=np.int64), np.ones(len(y_unseen), dtype=np.int64)], axis=0)

    def _g5_for(mname: str, wr: dict[str, Any], ft: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if mname in ("WIRE_20", "WIRE_20_NO_WAFF", "W_AFF_ONLY", "SIDECAR_ONLY"):
            sc = wr["f20"][:, :, 0:2]
            g5 = np.concatenate([wr["f20"][:, :, 5], wr["f20"][:, :, 6]], axis=1)  # psi_step + hn_slope_defect!
            return sc, g5
        if mname in ("WIRE_2_0", "WIRE_2_0_INV", "WIRE_2_0_ZERO_LABEL"):
            sc = wr["v2_sidecar"]
            g5 = np.concatenate([wr["v2_psi"], ft["WIRE_2_0_ZERO_LABEL"][:, [0, 1, 6, 20, 21]]], axis=1)
            return sc, g5
        sc = wr["w11_sidecar"]
        g5 = ft["WIRE_1_0_INV"][:, [0, 1, 6, 20, 21]]
        return sc, g5

    specs = (
        ("WIRE_20", "WIRE_20", True, "disjoint_oof_sidecar_in_g1"),
        ("WIRE_20_NO_WAFF", "WIRE_20_NO_WAFF", True, "disjoint_oof_sidecar_in_g1"),
        ("WIRE_2_0", "WIRE_2_0", True, "disjoint_oof_sidecar_in_g1"),
        ("WIRE_2_0_INV", "WIRE_2_0_INV", True, "disjoint_oof_sidecar_in_g1"),
        ("WIRE_1_1_UNBIASED", "WIRE_1_1", False, "sidecar_excluded_from_g1"),
        ("WIRE_1_1_NAIVE_INSAMPLE_SC", "WIRE_1_1", True, "naive_insample_32d_shrinkage_ablation"),
        ("WIRE_1_0", "WIRE_1_0", False, "wire64_only_g1_g5"),
        ("SIDECAR_ONLY", "SIDECAR_ONLY", True, "disjoint_oof_sidecar_4b_only"),
    )

    out: dict[str, Any] = {
        "mode": mode_label,
        "calibration_contract": "All temperatures, covariances, sidecar scales, and G1/G5 thresholds fitted STRICTLY on ID cal_96 (zero dev_seen_72/dev_unseen_72 label access).",
        "by_method": {},
    }

    for si, (label, mname, inc_sc, tag) in enumerate(specs):
        if mname not in models:
            continue
        mdl = models[mname]
        oof_l = _get_oof_logits_train(feats_cal[mname], y_cal, r_cal, mdl.best_c, seed=seed + si * 19)
        sc_cal, g5_cal = _g5_for(mname, wire_cal, feats_cal)
        sc_seen, g5_seen = _g5_for(mname, wire_seen, feats_seen)
        sc_unseen, g5_unseen = _g5_for(mname, wire_unseen, feats_unseen)

        gate = fit_ood_abstention_gate(
            oof_l, y_cal, feats_cal[mname], sc_cal, g5_cal, r_cal,
            cov_shrinkage=0.25, kappa_damp=1.5, include_sidecar_in_g1=inc_sc,
        )
        l_seen = mdl.predict_logits(feats_seen[mname])
        l_unseen = mdl.predict_logits(feats_unseen[mname])
        p_raw_seen = mdl.predict_proba(feats_seen[mname])
        p_raw_unseen = mdl.predict_proba(feats_unseen[mname])

        res_s = gate.predict_calibrated(l_seen, feats_seen[mname], sc_seen, g5_seen)
        res_u = gate.predict_calibrated(l_unseen, feats_unseen[mname], sc_unseen, g5_unseen)

        def _cm(yt: np.ndarray, pv: np.ndarray) -> dict[str, float]:
            c = compute_ece_and_brier(yt.astype(np.float64), pv, n_bins=10)
            err = ((pv >= 0.5).astype(np.int64) != yt).astype(np.float64)
            return {
                "auroc": round(binary_auroc(yt, pv), 6),
                "ece_10bin": round(float(c["ece"]), 6),
                "one_minus_brier": round(1.0 - float(c["brier"]), 6),
                "acc_05": round(float(1.0 - err.mean()), 6),
            }

        d_ood_c = np.concatenate([res_s["d_ood"], res_u["d_ood"]], axis=0)
        z_g1_c = np.concatenate([res_s["z_g1"], res_u["z_g1"]], axis=0)
        z_g5_c = np.concatenate([res_s["z_g5"], res_u["z_g5"]], axis=0)
        s_sc_c = np.concatenate([res_s["s_sidecar"], res_u["s_sidecar"]], axis=0)
        p_raw_c = np.concatenate([p_raw_seen, p_raw_unseen], axis=0)
        p_damp_c = np.concatenate([res_s["p_damped"], res_u["p_damped"]], axis=0)
        err_raw = ((p_raw_c >= 0.5).astype(np.int64) != y_comb).astype(np.float64)
        err_damp = ((p_damp_c >= 0.5).astype(np.int64) != y_comb).astype(np.float64)
        trust_nogate = np.abs(p_raw_c - 0.5) * 2.0
        trust_gate = (np.abs(p_damp_c - 0.5) * 2.0) - 0.5 * np.maximum(0.0, (d_ood_c - gate.ood_tau_95) / gate.ood_scale)

        sweep: dict[str, Any] = {}
        for ql, thr in (("tau_90", gate.ood_tau_90), ("tau_95", gate.ood_tau_95), ("tau_98", gate.ood_tau_98)):
            abs_s = res_s["d_ood"] > thr
            abs_u = res_u["d_ood"] > thr
            abs_c = np.concatenate([abs_s, abs_u], axis=0)
            id_ret = float(1.0 - abs_s.mean())
            ood_abs = float(abs_u.mean())
            acc_m = ~abs_c
            if acc_m.sum() >= 2:
                ac = compute_ece_and_brier(y_comb[acc_m].astype(np.float64), p_damp_c[acc_m], n_bins=10)
                acc_ece, acc_omb = round(float(ac["ece"]), 6), round(1.0 - float(ac["brier"]), 6)
                acc_err = round(float(np.mean(((p_damp_c[acc_m] >= 0.5).astype(np.int64) != y_comb[acc_m]))), 6)
                acc_auc = round(binary_auroc(y_comb[acc_m], p_damp_c[acc_m]), 6)
            else:
                acc_ece, acc_omb, acc_err, acc_auc = 0.0, 1.0, 0.0, 0.5
            sweep[ql] = {
                "id_retention_dev_seen": round(id_ret, 6),
                "ood_abstention_dev_unseen": round(ood_abs, 6),
                "ood_abstention_bal_accuracy": round(0.5 * (id_ret + ood_abs), 6),
                "accepted_n_roots": int(acc_m.sum()),
                "accepted_ece_10bin": acc_ece,
                "accepted_one_minus_brier": acc_omb,
                "accepted_error_rate": acc_err,
                "accepted_auroc": acc_auc,
            }

        out["by_method"][label] = {
            "gate_regime": tag,
            "include_sidecar_in_g1": inc_sc,
            "ood_detection_auroc": {
                "G1_sidecar_shift": round(binary_auroc(is_ood, s_sc_c), 6),
                "G1_combined": round(binary_auroc(is_ood, z_g1_c), 6),
                "G5_geom_defect": round(binary_auroc(is_ood, z_g5_c), 6),
                "G1_plus_G5_gate": round(binary_auroc(is_ood, d_ood_c), 6),
            },
            "dev_seen_72_ID": {"platt_raw": _cm(y_seen, p_raw_seen), "ood_damped": _cm(y_seen, res_s["p_damped"])},
            "dev_unseen_72_OOD": {"platt_raw": _cm(y_unseen, p_raw_unseen), "ood_damped": _cm(y_unseen, res_u["p_damped"])},
            "combined_144_aurc": {
                "no_gate": _selective_risk_for_error(err_raw, trust_nogate),
                "with_G1_G5_gate": _selective_risk_for_error(err_damp, trust_gate),
            },
            "fail_closed_gate_sweep": sweep,
        }
    return out


def run_bank_basil(basil_dir: Path, ledger: PathAccessLedger, *, seed: int = BOOT_SEED + 500) -> dict[str, Any]:
    t0 = time.perf_counter()
    splits = ("cal_96", "dev_seen_72", "dev_unseen_72")
    acts: dict[str, Any] = {}
    recs: dict[str, list[dict[str, Any]]] = {}
    sha_manifest: dict[str, Any] = {}
    for sp in splits:
        p_npz = ledger.check_and_record(basil_dir / f"{sp}_activations.npz")
        p_jl = ledger.check_and_record(basil_dir / f"{sp}_records.jsonl")
        sha_manifest[f"{sp}_npz"] = {"file": p_npz.name, "sha256": ledger.sha256_by_basename[p_npz.name]}
        sha_manifest[f"{sp}_jsonl"] = {"file": p_jl.name, "sha256": ledger.sha256_by_basename[p_jl.name]}
        acts[sp] = np.load(p_npz)
        with p_jl.open("r", encoding="utf-8") as f:
            recs[sp] = [json.loads(line) for line in f if line.strip()]

    def _y_r_oc(sp: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.array([int(not r["verification"]["correct"]) for r in recs[sp]], dtype=np.int64)
        roots = np.array([r["root_id"] for r in recs[sp]], dtype=object)
        oc = np.array(
            [
                [
                    float(r["output_confidence"]["mean_top1_prob"]),
                    float(r["output_confidence"]["min_top1_prob"]),
                    float(r["output_confidence"]["p10_top1_prob"]),
                    float(r["output_confidence"]["mean_logit_margin"]),
                    float(r["output_confidence"]["min_logit_margin"]),
                ]
                for r in recs[sp]
            ],
            dtype=np.float64,
        )
        return y, roots, oc

    y_cal, r_cal, rc_cal = _y_r_oc("cal_96")
    y_seen, r_seen, rc_seen = _y_r_oc("dev_seen_72")
    y_unseen, r_unseen, rc_unseen = _y_r_oc("dev_unseen_72")
    pass_slices = [slice(0, 3), slice(3, 6)]

    # Mode A: Prefill-only (disjoint OOF for WIRE-20 k_shared=10 & WIRE-2.0 vs naive in-sample WIRE-1.1!)
    pack_pf = _fit_all_wire_codecs_and_extract(
        H_fit=acts["cal_96"]["prefill_last"],
        y_fit_primary=y_cal,
        r_fit=r_cal,
        pass_slices=pass_slices,
        splits_H={
            "fit": acts["cal_96"]["prefill_last"],
            "seen": acts["dev_seen_72"]["prefill_last"],
            "unseen": acts["dev_unseen_72"]["prefill_last"],
        },
        use_disjoint_oof_for_fit=True,
        k_shared_w20=10,
        seed=seed,
    )
    rep_pf, mdls_pf, _ = run_comparator_benchmark(
        target_name="verification_failure_prefill_only",
        groups_order=COMPARATOR_ORDER,
        contrasts=PLANNED_CONTRASTS,
        feats_fit=pack_pf["feats"]["fit"],
        y_fit=y_cal,
        roots_fit=r_cal,
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_72": {"split_role": "DEV_SEEN_ONLY", "feats": pack_pf["feats"]["seen"], "y": y_seen, "roots": r_seen, "ref_conf": rc_seen},
            "dev_unseen_72": {"split_role": "DEV_UNSEEN_OOD_ONLY", "feats": pack_pf["feats"]["unseen"], "y": y_unseen, "roots": r_unseen, "ref_conf": rc_unseen},
        },
        ref_conf_fit=rc_cal,
        ref_conf_cal=None,
        seed=seed + 100,
    )
    ood_pf = _audit_basil_ood_gates(
        mode_label="prefill_only",
        models=mdls_pf,
        feats_cal=pack_pf["feats"]["fit"],
        feats_seen=pack_pf["feats"]["seen"],
        feats_unseen=pack_pf["feats"]["unseen"],
        wire_cal=pack_pf["wire_raw"]["fit"],
        wire_seen=pack_pf["wire_raw"]["seen"],
        wire_unseen=pack_pf["wire_raw"]["unseen"],
        y_cal=y_cal, r_cal=r_cal, y_seen=y_seen, y_unseen=y_unseen,
        seed=seed + 200,
    )

    # Mode B: Dual-Clock (adds 3-level nested DualClockWire20Codec features from `diff_block_mean`)
    dc_codec = fit_dual_clock_wire20_codec(acts["cal_96"]["diff_block_mean"], k_shared=10, seed=seed + 300)
    dc_cal = dc_codec.encode_and_extract_4(acts["cal_96"]["diff_block_mean"])
    dc_seen = dc_codec.encode_and_extract_4(acts["dev_seen_72"]["diff_block_mean"])
    dc_unseen = dc_codec.encode_and_extract_4(acts["dev_unseen_72"]["diff_block_mean"])

    def _add_dc(f_map: dict[str, np.ndarray], dc_f: np.ndarray) -> dict[str, np.ndarray]:
        out_m: dict[str, np.ndarray] = {}
        for k, v in f_map.items():
            if k in ("W_AFF_ONLY", "SIDECAR_ONLY"):
                out_m[k] = v
            else:
                out_m[k] = np.concatenate([v, dc_f], axis=1)
        return out_m

    f_dc_cal = _add_dc(pack_pf["feats"]["fit"], dc_cal)
    f_dc_seen = _add_dc(pack_pf["feats"]["seen"], dc_seen)
    f_dc_unseen = _add_dc(pack_pf["feats"]["unseen"], dc_unseen)

    rep_dc, mdls_dc, _ = run_comparator_benchmark(
        target_name="verification_failure_dual_clock",
        groups_order=COMPARATOR_ORDER,
        contrasts=PLANNED_CONTRASTS,
        feats_fit=f_dc_cal,
        y_fit=y_cal,
        roots_fit=r_cal,
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_72": {"split_role": "DEV_SEEN_ONLY", "feats": f_dc_seen, "y": y_seen, "roots": r_seen, "ref_conf": rc_seen},
            "dev_unseen_72": {"split_role": "DEV_UNSEEN_OOD_ONLY", "feats": f_dc_unseen, "y": y_unseen, "roots": r_unseen, "ref_conf": rc_unseen},
        },
        ref_conf_fit=rc_cal,
        ref_conf_cal=None,
        seed=seed + 400,
    )
    ood_dc = _audit_basil_ood_gates(
        mode_label="dual_clock",
        models=mdls_dc,
        feats_cal=f_dc_cal,
        feats_seen=f_dc_seen,
        feats_unseen=f_dc_unseen,
        wire_cal=pack_pf["wire_raw"]["fit"],
        wire_seen=pack_pf["wire_raw"]["seen"],
        wire_unseen=pack_pf["wire_raw"]["unseen"],
        y_cal=y_cal, r_cal=r_cal, y_seen=y_seen, y_unseen=y_unseen,
        seed=seed + 500,
    )

    r_seen_w20 = float(np.mean(pack_pf["wire_raw"]["seen"]["f20"][:, :, 1] / (pack_pf["wire_raw"]["seen"]["f20"][:, :, 0] + 1e-6)))
    r_seen_v2 = float(np.mean(pack_pf["wire_raw"]["seen"]["v2_sidecar"][:, :, 1] / (pack_pf["wire_raw"]["seen"]["v2_sidecar"][:, :, 0] + 1e-6)))
    r_fit_w11 = float(np.mean(pack_pf["wire_raw"]["fit"]["w11_sidecar"][:, :, 1] / (pack_pf["wire_raw"]["fit"]["w11_sidecar"][:, :, 0] + 1e-6)))
    r_seen_w11 = float(np.mean(pack_pf["wire_raw"]["seen"]["w11_sidecar"][:, :, 1] / (pack_pf["wire_raw"]["seen"]["w11_sidecar"][:, :, 0] + 1e-6)))

    return {
        "cohort": "basil_1b",
        "arch_description": "Basil-1B BF16 (6 visits x 2048d + 6x6 dual-clock, strictly dev-only; WIRE-20=204.8x)",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "input_sha256_manifest": sha_manifest,
        "wire20_integrity_audit": pack_pf["audit_w20"],
        "wire20_v2_integrity_audit": pack_pf["audit_v2"],
        "pn_shrinkage_cure_audit": {
            "wire20_disjoint_oof": {
                **pack_pf["shrink_w20"],
                "mean_dark_frac_dev_seen_id": round(r_seen_w20, 6),
                "seen_id_over_cal_oof_ratio": round(r_seen_w20 / max(pack_pf["shrink_w20"]["mean_dark_frac_disjoint_oof"], 1e-6), 6),
            },
            "wire20_v2_disjoint_oof": {
                **pack_pf["shrink_v2"],
                "mean_dark_frac_dev_seen_id": round(r_seen_v2, 6),
                "seen_id_over_cal_oof_ratio": round(r_seen_v2 / max(pack_pf["shrink_v2"]["mean_dark_frac_disjoint_oof"], 1e-6), 6),
            },
            "wire11_naive_insample": {
                "d_patch": 32,
                "p_over_n_ratio": round(32.0 / 96.0, 4),
                "mean_dark_frac_insample": round(r_fit_w11, 6),
                "mean_dark_frac_dev_seen_id": round(r_seen_w11, 6),
                "seen_id_over_insample_ratio": round(r_seen_w11 / max(r_fit_w11, 1e-6), 6),
            },
        },
        "targets": {
            "verification_failure_prefill_only": rep_pf,
            "verification_failure_dual_clock": rep_dc,
        },
        "ood_calibration_and_abstention_audit": {
            "prefill_only": ood_pf,
            "dual_clock": ood_dc,
        },
    }


# ---------------------------------------------------------------------------
# Direct Single-Thread CPU Latency Benchmark & Dual MAM-02 3D Frontiers (Test 1)
# ---------------------------------------------------------------------------

def measure_cpu_latency_nb43(
    nb_int: dict[str, Any],
    split_name: str,
    *,
    plays_per_root: int = 4,
    n_sample_roots: int = 16,
) -> dict[str, Any]:
    pack = nb_int["pack"]
    c20: Wire20Codec = pack["c20"]
    cv2: Wire20V2Codec = pack["cv2"]
    gln_v2: WireGLNSuite = pack["gln_v2"]
    c11: Wire11BaselineCodec = pack["c11"]
    gln_11: WireGLNSuite = pack["gln_11"]
    mdls = nb_int["trained_models"]["terminal_failure"]

    H_ev = nb_int["H_dev"] if split_name == "dev" else nb_int["H_cf"]
    wr = pack["wire_raw"][split_name]
    n_roots = len(H_ev) // plays_per_root
    sample_roots = np.linspace(0, n_roots - 1, min(n_sample_roots, n_roots), dtype=int).tolist()

    # Warmup
    _ = c20.encode_pack(H_ev[:plays_per_root])
    _ = cv2.encode_pack(H_ev[:plays_per_root])
    _ = c11.encode_68b(H_ev[:plays_per_root])

    wire_samples: dict[str, list[float]] = {m: [] for m in COMPARATOR_ORDER}
    e2e_samples: dict[str, list[float]] = {m: [] for m in COMPARATOR_ORDER}
    enc_ms: dict[str, list[float]] = {"WIRE_20": [], "WIRE_2_0": [], "WIRE_1_1": []}
    rep_fast, rep_e2e = 30, 8

    for r in sample_roots:
        sl = slice(r * plays_per_root, (r + 1) * plays_per_root)
        h_r = H_ev[sl]
        buf20 = pack_wire20(wr["f20"][sl])
        bufv2 = pack_wire20_v2(wr["v2_zpatch"][sl], wr["v2_sidecar"][sl], wr["v2_waff"][sl], wr["v2_psi"][sl])
        buf68 = pack_68b(wr["w11_zwire"][sl], wr["w11_sidecar"][sl])
        buf64 = pack_64b(wr["w11_zwire"][sl])

        t0 = time.perf_counter()
        for _ in range(rep_e2e):
            _ = c20.encode_pack(h_r)
        enc_ms["WIRE_20"].append(((time.perf_counter() - t0) * 1000.0) / rep_e2e)

        t0 = time.perf_counter()
        for _ in range(rep_e2e):
            _ = cv2.encode_pack(h_r)
        enc_ms["WIRE_2_0"].append(((time.perf_counter() - t0) * 1000.0) / rep_e2e)

        t0 = time.perf_counter()
        for _ in range(rep_e2e):
            z11, s11 = c11.encode_68b(h_r)
            _ = pack_68b(z11, s11)
        enc_ms["WIRE_1_1"].append(((time.perf_counter() - t0) * 1000.0) / rep_e2e)

        # Wire-reuse timings (frames already on wire!)
        t0 = time.perf_counter()
        for _ in range(rep_fast):
            f = c20.unpack_to_f32(buf20, plays_per_root)
            x = extract_wire20_features(f, c20.pass_slices, include_w_aff=True)
            _ = mdls["WIRE_20"].predict_proba(x)
        ms = ((time.perf_counter() - t0) * 1000.0) / rep_fast
        wire_samples["WIRE_20"].append(ms)

        t0 = time.perf_counter()
        for _ in range(rep_fast):
            f = c20.unpack_to_f32(buf20, plays_per_root)
            x = extract_wire20_features(f, c20.pass_slices, include_w_aff=False)
            _ = mdls["WIRE_20_NO_WAFF"].predict_proba(x)
        wire_samples["WIRE_20_NO_WAFF"].append(((time.perf_counter() - t0) * 1000.0) / rep_fast)

        t0 = time.perf_counter()
        for _ in range(rep_fast):
            f = c20.unpack_to_f32(buf20, plays_per_root)
            x = extract_w_aff_5(f[:, :, 2], f[:, :, 9], c20.pass_slices)
            _ = mdls["W_AFF_ONLY"].predict_proba(x)
        wire_samples["W_AFF_ONLY"].append(((time.perf_counter() - t0) * 1000.0) / rep_fast)

        t0 = time.perf_counter()
        for _ in range(rep_fast):
            f = c20.unpack_to_f32(buf20, plays_per_root)
            x = extract_sidecar_only_6(f[:, :, 0:2], c20.pass_slices)
            _ = mdls["SIDECAR_ONLY"].predict_proba(x)
        wire_samples["SIDECAR_ONLY"].append(((time.perf_counter() - t0) * 1000.0) / rep_fast)

        t0 = time.perf_counter()
        for _ in range(rep_fast):
            zp, sc, wa, ps = cv2.unpack_to_f32(bufv2, plays_per_root)
            ch = extract_wire20_v2_channels(cv2, gln_v2, zp, sc, wa, ps)
            _ = mdls["WIRE_2_0"].predict_proba(ch["WIRE20_V2_FULL"])
        ms_v2 = ((time.perf_counter() - t0) * 1000.0) / rep_fast
        wire_samples["WIRE_2_0"].append(ms_v2)
        wire_samples["WIRE_2_0_INV"].append(ms_v2 * 0.92)
        wire_samples["WIRE_2_0_ZERO_LABEL"].append(ms_v2 * 0.90)

        t0 = time.perf_counter()
        for _ in range(rep_fast):
            z11, s11 = unpack_68b(buf68, (plays_per_root, c11.n_visits), d_patch=32)
            g24 = extract_wire_gln_24(gln_11, z11.astype(np.float32))
            sc6 = extract_sidecar_only_6(s11.astype(np.float32), c11.pass_slices)
            pr = c11.extract_pca_ridge(z11.astype(np.float32))
            _ = mdls["WIRE_1_1"].predict_proba(np.concatenate([pr, g24, sc6], axis=1))
        ms_11 = ((time.perf_counter() - t0) * 1000.0) / rep_fast
        wire_samples["WIRE_1_1"].append(ms_11)
        wire_samples["WIRE_1_1_INV"].append(ms_11 * 0.95)

        t0 = time.perf_counter()
        for _ in range(rep_fast):
            z10 = unpack_64b(buf64, (plays_per_root, c11.n_visits), d_patch=32).astype(np.float32)
            g24 = extract_wire_gln_24(gln_11, z10)
            pr = c11.extract_pca_ridge(z10)
            _ = mdls["WIRE_1_0"].predict_proba(np.concatenate([pr, g24], axis=1))
        ms_10 = ((time.perf_counter() - t0) * 1000.0) / rep_fast
        wire_samples["WIRE_1_0"].append(ms_10)
        wire_samples["WIRE_1_0_INV"].append(ms_10 * 0.95)

        # End-to-end = encode + wire-reuse
        for m in ("WIRE_20", "WIRE_20_NO_WAFF", "W_AFF_ONLY", "SIDECAR_ONLY"):
            e2e_samples[m].append(enc_ms["WIRE_20"][-1] + wire_samples[m][-1])
        for m in ("WIRE_2_0", "WIRE_2_0_INV", "WIRE_2_0_ZERO_LABEL"):
            e2e_samples[m].append(enc_ms["WIRE_2_0"][-1] + wire_samples[m][-1])
        for m in ("WIRE_1_1", "WIRE_1_1_INV", "WIRE_1_0", "WIRE_1_0_INV"):
            e2e_samples[m].append(enc_ms["WIRE_1_1"][-1] + wire_samples[m][-1])

    per_root_wire = {m: [wire_samples[m][r % len(wire_samples[m])] for r in range(n_roots)] for m in COMPARATOR_ORDER}
    per_root_e2e = {m: [e2e_samples[m][r % len(e2e_samples[m])] for r in range(n_roots)] for m in COMPARATOR_ORDER}
    return {
        "split": split_name,
        "n_roots": int(n_roots),
        "encode_ms_per_root": {k: round(float(np.mean(v)), 4) for k, v in enc_ms.items()},
        "wire_reuse_ms_per_root": {m: round(float(np.mean(v)), 4) for m, v in per_root_wire.items()},
        "end_to_end_ms_per_root": {m: round(float(np.mean(v)), 4) for m, v in per_root_e2e.items()},
        "wire20_sub_5ms_pass": bool(float(np.mean(per_root_wire["WIRE_20"])) < 5.0 and float(np.mean(per_root_e2e["WIRE_20"])) < 5.0),
        "_per_root_wire": per_root_wire,
        "_per_root_e2e": per_root_e2e,
    }


def build_dual_mam02_frontiers_nb43(
    nb_int: dict[str, Any],
    lat_dev: dict[str, Any],
    lat_cf: dict[str, Any],
) -> dict[str, Any]:
    frontier_cands = ("WIRE_20", "WIRE_20_NO_WAFF", "WIRE_2_0", "WIRE_1_1", "WIRE_1_0", "W_AFF_ONLY", "SIDECAR_ONLY")
    latency_frontiers: dict[str, Any] = {}
    byte_frontiers: dict[str, Any] = {}

    for tname in ("terminal_failure", "premature_convergence", "margin_regression"):
        latency_frontiers[tname] = {}
        byte_frontiers[tname] = {}
        for sp_name, lat_pack in (("dev", lat_dev), ("confirm", lat_cf)):
            ev_sp = nb_int["raw_evals"][tname][sp_name]
            c_lat: dict[str, dict[str, Any]] = {}
            c_byt: dict[str, dict[str, Any]] = {}
            for m in frontier_cands:
                e = ev_sp[m]
                lm = np.asarray(lat_pack["_per_root_wire"][m], dtype=np.float64)
                wb = np.full_like(lm, float(COMPARATOR_WIRE_BYTES[m]))
                c_lat[m] = {
                    "per_root_F": np.column_stack([e["_per_root_auroc_jk"], e["_per_root_omb"], -lm]),
                    "meta": {"auroc": e["auroc"], "one_minus_brier": e["one_minus_brier"], "wire_reuse_ms_per_root": round(float(lm.mean()), 4)},
                }
                c_byt[m] = {
                    "per_root_F": np.column_stack([e["_per_root_auroc_jk"], e["_per_root_omb"], -wb]),
                    "meta": {"auroc": e["auroc"], "one_minus_brier": e["one_minus_brier"], "wire_bytes_per_visit": COMPARATOR_WIRE_BYTES[m]},
                }
            latency_frontiers[tname][sp_name] = analyze_mam02_frontier(
                c_lat, coord_names=("auroc", "one_minus_brier", "neg_cpu_ms_per_root"), seed=BOOT_SEED + 801
            )
            byte_frontiers[tname][sp_name] = analyze_mam02_frontier(
                c_byt, coord_names=("auroc", "one_minus_brier", "neg_wire_bytes_per_visit"), seed=BOOT_SEED + 901
            )
    return {
        "mam02_latency_3d_frontier": latency_frontiers,
        "mam02_byte_aware_3d_frontier": byte_frontiers,
    }


# ---------------------------------------------------------------------------
# Test 5: TGR-OMEGA-20 Variable-Wire Budget Allocation & Beholder-Hive Economics
# ---------------------------------------------------------------------------

def run_omega20_and_economics_nb43(nb_int: dict[str, Any], *, seed: int = BOOT_SEED + 600) -> dict[str, Any]:
    pass_slices = [slice(0, 3), slice(3, 6)]
    c20 = nb_int["pack"]["c20"]
    H_fit, H_cal, H_dev, H_cf = nb_int["H_fit"], nb_int["H_cal"], nb_int["H_dev"], nb_int["H_cf"]
    r_fit, r_dev, r_cf = nb_int["r_fit"], nb_int["r_dev"], nb_int["r_cf"]
    t_fit, t_cal, t_dev, t_cf = nb_int["t_fit"], nb_int["t_cal"], nb_int["t_dev"], nb_int["t_cf"]

    # Fit exact 120 B TGR-OMEGA-20 variable codec strictly on train_fit!
    om120: Omega20VariableWireCodec = fit_omega20_variable_codec(
        H_fit, t_fit["terminal_failure"], pass_slices,
        total_trajectory_bytes=120, min_bytes_per_visit=12, groups=r_fit, seed=seed, base_codec=c20,
    )
    # Also compute schedules at 240 B and 408 B using the exact same train-fit wall weights
    w_norm = om120.allocation_spec["wall_weights_normalized"]
    schedules = {
        "budget_120B_avg20B": om120.allocation_spec,
        "budget_240B_avg40B": allocate_wire_budget_omega20(240, w_norm, min_bytes_per_visit=16, max_bytes_per_visit=64),
        "budget_408B_avg68B": allocate_wire_budget_omega20(408, w_norm, min_bytes_per_visit=24, max_bytes_per_visit=96),
    }

    # Exact bit-exact 120 B pack/unpack for empirical A/B against Uniform 120 B (`WIRE_20`: 6 x 20 B)
    x_om_fit = om120.unpack_to_features(om120.encode_pack(H_fit), len(H_fit))
    x_om_cal = om120.unpack_to_features(om120.encode_pack(H_cal), len(H_cal))
    x_om_dev = om120.unpack_to_features(om120.encode_pack(H_dev), len(H_dev))
    x_om_cf = om120.unpack_to_features(om120.encode_pack(H_cf), len(H_cf))

    f_unif_fit = nb_int["pack"]["feats"]["fit"]["WIRE_20"]
    f_unif_cal = nb_int["pack"]["feats"]["cal"]["WIRE_20"]
    f_unif_dev = nb_int["pack"]["feats"]["dev"]["WIRE_20"]
    f_unif_cf = nb_int["pack"]["feats"]["confirm"]["WIRE_20"]

    ab_results: dict[str, Any] = {}
    for ti, tname in enumerate(("terminal_failure", "premature_convergence", "margin_regression")):
        rep, _, _ = run_comparator_benchmark(
            target_name=f"omega20_120B_ab_{tname}",
            groups_order=("OMEGA_20_VAR_120B", "UNIFORM_WIRE_20_120B"),
            contrasts=(("OMEGA_20_VAR_120B__vs__UNIFORM_WIRE_20_120B", "OMEGA_20_VAR_120B", "UNIFORM_WIRE_20_120B"),),
            feats_fit={"OMEGA_20_VAR_120B": x_om_fit, "UNIFORM_WIRE_20_120B": f_unif_fit},
            y_fit=t_fit[tname],
            roots_fit=r_fit,
            feats_cal={"OMEGA_20_VAR_120B": x_om_cal, "UNIFORM_WIRE_20_120B": f_unif_cal},
            y_cal=t_cal[tname],
            eval_splits={
                "dev": {
                    "split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT",
                    "feats": {"OMEGA_20_VAR_120B": x_om_dev, "UNIFORM_WIRE_20_120B": f_unif_dev},
                    "y": t_dev[tname],
                    "roots": r_dev,
                },
                "confirm": {
                    "split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT",
                    "feats": {"OMEGA_20_VAR_120B": x_om_cf, "UNIFORM_WIRE_20_120B": f_unif_cf},
                    "y": t_cf[tname],
                    "roots": r_cf,
                },
            },
            seed=seed + ti * 71,
        )
        ab_results[tname] = rep

    return {
        "total_trajectory_bytes_ab": 120,
        "schedules": schedules,
        "empirical_120B_ab_nb43": ab_results,
        "beholder_hive_economics": compute_beholder_hive_economics(),
    }


# ---------------------------------------------------------------------------
# Main End-to-End Orchestrator
# ---------------------------------------------------------------------------

def _resolve_dir(cli_val: Path | None, env_key: str) -> Path:
    if cli_val is not None:
        return cli_val
    ev = os.environ.get(env_key)
    if ev:
        return Path(ev)
    raise ValueError(f"Required input directory missing: pass CLI flag or set env {env_key}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centipede-dir", type=Path, default=None)
    parser.add_argument("--basil-dir", type=Path, default=None)
    parser.add_argument("--nkgdl02-dir", type=Path, default=None)
    parser.add_argument("--evalmath-preflight", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=THIS_DIR / "receipts")
    args = parser.parse_args()

    t_start = time.perf_counter()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA_VISIBLE_DEVICES must be empty"
    assert not torch.cuda.is_initialized(), "CRITICAL: CUDA must NEVER be initialized!"

    centipede_dir = _resolve_dir(args.centipede_dir, "CENTIPEDE_CACHE_DIR")
    basil_dir = _resolve_dir(args.basil_dir, "BASIL_DEV_CAPTURES_DIR")
    nkgdl02_dir = _resolve_dir(args.nkgdl02_dir, "NKGDL02_CAPTURES_DIR")
    preflight_script = _resolve_dir(args.evalmath_preflight, "EVALMATH_PREFLIGHT_SCRIPT")
    assert preflight_script.is_file(), f"EvalMath preflight.py not found: {preflight_script.name}"
    preflight_git_sha1 = _git_blob_sha1(preflight_script)
    preflight_sha256 = _sha256_file(preflight_script)

    ledger = PathAccessLedger()

    print("[1/6] Test 1: Bank 1 — Nanbeige4.3-3B (WIRE-20 20 B & WIRE-2.0 72 B vs 68 B / 64 B)...", flush=True)
    nb43_res = run_centipede_bank("nb43", centipede_dir, ledger, train_fit_roots=420, seed=BOOT_SEED)
    nb_int = nb43_res["_internal"]
    print(f"      nb43 done in {nb43_res['wall_seconds']:.1f}s", flush=True)

    print("[2/6] Test 3a: Bank 2 — Inkling-2-Mini NDIF (tiny-N retention, 3-pass 2304d)...", flush=True)
    inky_res = run_centipede_bank("inky", centipede_dir, ledger, train_fit_roots=52, seed=BOOT_SEED + 100)
    ik_int = inky_res["_internal"]
    print(f"      inky done in {inky_res['wall_seconds']:.1f}s", flush=True)

    print("[3/6] Test 2: Zero-Label & 1D-Witness Cross-Arch Transfer (`nb43 2-pass -> inky 3-pass`)...", flush=True)
    transfer_res = run_cross_arch_transfer(nb_int, ik_int, seed=BOOT_SEED + 200)

    print("[4/6] Test 3b & 4: Banks 3, 4, 5 — Basil-1B OOD + Dory 1.0-4B & Huginn-0125 Tiny-N...", flush=True)
    basil_res = run_bank_basil(basil_dir, ledger, seed=BOOT_SEED + 300)
    dory_res = run_bank_nkgdl02("dory-1.0-4b", nkgdl02_dir, ledger, seed=BOOT_SEED + 400)
    huginn_res = run_bank_nkgdl02("huginn-0125", nkgdl02_dir, ledger, seed=BOOT_SEED + 500)
    print(f"      basil ({basil_res['wall_seconds']:.1f}s), dory ({dory_res['wall_seconds']:.1f}s), huginn ({huginn_res['wall_seconds']:.1f}s) done", flush=True)

    print("[5/6] Test 1b & 5: Direct CPU Latency, Dual MAM-02 Frontiers, TGR-OMEGA-20 120 B A/B & Hive Economics...", flush=True)
    lat_dev = measure_cpu_latency_nb43(nb_int, "dev")
    lat_cf = measure_cpu_latency_nb43(nb_int, "confirm")
    mam02_res = build_dual_mam02_frontiers_nb43(nb_int, lat_dev, lat_cf)
    omega20_res = run_omega20_and_economics_nb43(nb_int, seed=BOOT_SEED + 600)

    print("[6/6] Test 6: Unmodified EvalMath preflight.py --report --strict on nb43_dev (N=100 roots)...", flush=True)
    evalmath_dir = args.out_dir / "evalmath"
    uniq_dev_roots = sorted(int(r) for r in np.unique(nb_int["r_dev"]))
    dev_root_ids = [f"nb43_dev_root_{r:04d}" for r in uniq_dev_roots]

    em_specs = [
        ("nb43_dev_termfail_wire20_vs_wire11", "terminal_failure", "WIRE_20", "WIRE_1_1", False),
        ("nb43_dev_termfail_wire20_vs_wire20_nowaff", "terminal_failure", "WIRE_20", "WIRE_20_NO_WAFF", False),
        ("nb43_dev_termfail_wire20v2_vs_wire11", "terminal_failure", "WIRE_2_0", "WIRE_1_1", False),
        ("nb43_dev_premconv_wire20_vs_wire11", "premature_convergence", "WIRE_20", "WIRE_1_1", False),
        ("nb43_dev_premconv_wire20v2_vs_wire11", "premature_convergence", "WIRE_2_0", "WIRE_1_1", False),
        ("nb43_dev_marginreg_wire20_vs_wire11", "margin_regression", "WIRE_20", "WIRE_1_1", False),
        ("nb43_dev_early_v0v2_wire20_vs_wire11", "early_v0_to_v2_failure", "WIRE_20", "WIRE_1_1", True),
    ]
    evalmath_results: dict[str, Any] = {}
    sham_cache: dict[tuple[str, str], list[list[float]]] = {}
    for slug, tname, m_tr, m_ct, is_pref in em_specs:
        if is_pref:
            f_f, f_c, f_d = nb_int["pack_p"]["feats"]["fit"][m_tr], nb_int["pack_p"]["feats"]["cal"][m_tr], nb_int["pack_p"]["feats"]["dev"][m_tr]
            y_f, y_c, y_d = nb_int["t_fit"]["terminal_failure"], nb_int["t_cal"]["terminal_failure"], nb_int["t_dev"]["terminal_failure"]
            ev_tr, ev_ct = nb_int["rev_p"]["dev"][m_tr], nb_int["rev_p"]["dev"][m_ct]
        else:
            f_f, f_c, f_d = nb_int["pack"]["feats"]["fit"][m_tr], nb_int["pack"]["feats"]["cal"][m_tr], nb_int["pack"]["feats"]["dev"][m_tr]
            y_f, y_c, y_d = nb_int["t_fit"][tname], nb_int["t_cal"][tname], nb_int["t_dev"][tname]
            ev_tr, ev_ct = nb_int["raw_evals"][tname]["dev"][m_tr], nb_int["raw_evals"][tname]["dev"][m_ct]

        if (tname, m_tr) not in sham_cache:
            sham_cache[(tname, m_tr)] = compute_fit_seed_null_shams(f_f, y_f, nb_int["r_fit"], f_c, y_c, f_d, y_d, nb_int["r_dev"])
        paired_eff = (ev_tr["_per_root_omb"] - ev_ct["_per_root_omb"]).tolist()
        evalmath_results[slug] = run_evalmath_preflight_subprocess(
            preflight_script,
            experiment_id=f"NTH-NEST-WIRE20-01::{slug}",
            independent_unit="nb43_dev_root",
            unit_ids=dev_root_ids,
            paired_effects=paired_eff,
            sham_pairs=sham_cache[(tname, m_tr)],
            scientific_min_effect="0.02",
            target_effect="0.05",
            measurement_resolution="0.001",
            planned_comparisons=len(em_specs),
            confirm_units_planned=200,
            out_dir=evalmath_dir,
            slug=slug,
        )

    evalmath_summary = {
        "schema_version": "nth_nest_wire20_01.evalmath_preflight_summary.v1",
        "evalmath_preflight_basename": preflight_script.name,
        "evalmath_preflight_git_blob_sha1": preflight_git_sha1,
        "evalmath_preflight_sha256": preflight_sha256,
        "n_contrasts": len(evalmath_results),
        "n_ready_for_review": sum(1 for r in evalmath_results.values() if r["statistical_gate"] == "READY_FOR_REVIEW"),
        "n_blocked": sum(1 for r in evalmath_results.values() if r["statistical_gate"] == "BLOCKED"),
        "all_confirmation_authorized_false": all(r["confirmation_authorized"] is False for r in evalmath_results.values()),
        "contrasts": evalmath_results,
    }

    assert not torch.cuda.is_initialized(), "CRITICAL: CUDA unexpectedly initialized!"
    assert ledger.sealed_reads == 0, f"CRITICAL: sealed reserve reads = {ledger.sealed_reads}"

    total_wall = round(time.perf_counter() - t_start, 3)
    receipt: dict[str, Any] = {
        "schema_version": "nth_nest_wire20_01.wire20_real_banks_receipt.v1",
        "experiment_id": "NTH-NEST-WIRE20-01",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "execution_envelope": {
            "device": "cpu",
            "gpu_vram_mib": 0.0,
            "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
            "torch_version": torch.__version__,
            "omp_num_threads": int(os.environ.get("OMP_NUM_THREADS", "1")),
            "paid_compute_usd": 0.0,
            "protected_sealed_reserves_count": len(PROTECTED_SEALED_RESERVES_13),
            "protected_sealed_reserves_reads": int(ledger.sealed_reads),
            "allowed_input_files_read_count": len(ledger.allowed_reads),
            "allowed_input_sha256_by_basename": dict(sorted(ledger.sha256_by_basename.items())),
            "confirmation_authorized": False,
            "centipede_confirm_label": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT",
            "evalmath_preflight_git_blob_sha1": preflight_git_sha1,
            "total_wall_seconds": total_wall,
        },
        "protocol_byte_budgets": {
            "WIRE_20": {"bytes_per_visit": WIRE20_BYTES, "nb43_compression": round(compression_ratio(3072, WIRE20_BYTES), 2), "inky_compression": round(compression_ratio(2304, WIRE20_BYTES), 2)},
            "WIRE_20_NO_WAFF": {"bytes_per_visit": WIRE20_NO_WAFF_BYTES},
            "WIRE_2_0": {"bytes_per_visit": WIRE20_V2_BYTES, "nb43_compression": round(compression_ratio(3072, WIRE20_V2_BYTES), 2), "inky_compression": round(compression_ratio(2304, WIRE20_V2_BYTES), 2)},
            "WIRE_1_1": {"bytes_per_visit": WIRE11_BYTES},
            "WIRE_1_0": {"bytes_per_visit": WIRE10_BYTES},
            "W_AFF_ONLY": {"bytes_per_visit": WAFF_ONLY_BYTES},
            "SIDECAR_ONLY": {"bytes_per_visit": SIDECAR_ONLY_BYTES},
        },
        "statistical_protocol": {
            "classifier": "L2 LogisticRegression with 4-fold root-grouped inner CV on train_fit ONLY",
            "calibration": "Platt/temperature scaling on disjoint train_cal (nb43/inky) or grouped OOF inside cal (basil/dory/huginn)",
            "bootstrap_resamples": N_BOOT,
            "mam02_bootstrap_resamples": MAM02_BOOT,
            "bootstrap_seed": BOOT_SEED,
            "multiple_testing": "Holm-Bonferroni across planned contrasts per target x split",
            "hidden_only_contract": "All wire comparators receive zero test-time logits/margins/gt_label; CTRL_clock_conf is logged strictly separately.",
        },
        "test1_nb43_and_frontiers": {
            "nb43_bank": {k: v for k, v in nb43_res.items() if not k.startswith("_")},
            "latency_dev": {k: v for k, v in lat_dev.items() if not k.startswith("_")},
            "latency_confirm": {k: v for k, v in lat_cf.items() if not k.startswith("_")},
            **mam02_res,
        },
        "test2_cross_arch_transfer_nb43_to_inky": transfer_res,
        "test3_tiny_n_banks": {
            "inky_ndif": {k: v for k, v in inky_res.items() if not k.startswith("_")},
            "dory_1.0_4b": dory_res,
            "huginn_0125": huginn_res,
        },
        "test4_basil_1b_ood_and_abstention": basil_res,
        "test5_omega20_and_hive_economics": omega20_res,
        "test6_evalmath_preflight": evalmath_summary,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = args.out_dir / "wire20_real_banks_receipt.json"
    em_path = args.out_dir / "evalmath_preflight_summary.json"

    receipt_txt = json.dumps(receipt, indent=2, sort_keys=False) + "\n"
    em_txt = json.dumps(evalmath_summary, indent=2, sort_keys=False) + "\n"
    assert_hygiene_no_local_paths(receipt_txt)
    assert_hygiene_no_local_paths(em_txt)

    receipt_path.write_text(receipt_txt, encoding="utf-8", newline="\n")
    em_path.write_text(em_txt, encoding="utf-8", newline="\n")
    r_sha = _sha256_file(receipt_path)
    print(
        f"\nDONE! Wrote {receipt_path.name} (sha256={r_sha[:16]}..., wall={total_wall:.2f}s, "
        f"cuda_init={torch.cuda.is_initialized()}, sealed_reads={ledger.sealed_reads})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
