#!/usr/bin/env python3
"""CENTIPEDE-BLC-BAE-01: BLC Transition Supervision Protocol (`centipede.verified_transition.v1`).

Constructs strictly externally verified, non-circular transition labels from:
  1. Exact symbolic Stagecraft forward state transitions + backward symbolic obligations `(O1, O2, O3)`
  2. Frozen base-model native early-exit readouts at every visit `v in {0..5}`:
       `margin_v = lm_head(model.norm(h_v))[True] - lm_head(model.norm(h_v))[False]`
       (zero trained probe parameters, strictly read-only!)
  3. Locked commitment margin threshold `tau_margin` (calibrated strictly on TRAIN split):
       - `VERIFIED_OK`    : `|margin_v| >= tau_margin` AND `(margin_v > 0) == O3_gt`
       - `VERIFIED_WRONG` : `|margin_v| >= tau_margin` AND `(margin_v > 0) != O3_gt`
       - `UNCERTAIN`      : `|margin_v| < tau_margin`

Never attributes terminal correctness (`v=5`) to an unobserved intermediate state (`v<5`)!

Four mutually exclusive, exhaustive BLC transition classes across `v-1 -> v` (for `v=0`, predecessor is `UNCERTAIN`):
  - `0 = RESOLUTION`   : `{VERIFIED_WRONG, UNCERTAIN} -> VERIFIED_OK` (obligation newly resolved & verified)
  - `1 = PRESERVATION` : `VERIFIED_OK -> VERIFIED_OK` (verified obligation preserved across block/pass)
  - `2 = REGRESSION`   : `VERIFIED_OK -> {VERIFIED_WRONG, UNCERTAIN}` (previously verified state lost/broken)
  - `3 = UNKNOWN`      : `{VERIFIED_WRONG, UNCERTAIN} -> {VERIFIED_WRONG, UNCERTAIN}` (no verified resolution)

Also defines the **early-detection target**: at visit `v` (especially Pass-0 exit `v=2`, Pass-1 B07 `v=3`,
Pass-1 B14 `v=4`), predict the **Pass-0 -> Pass-1 / terminal transition class** (`terminal_transition_class`
comparing Pass-0 exit `v=2` against Pass-1 exit `v=5`) AND whether the trajectory ends in verified correctness
(`terminal_ok`) or experiences regression (`any_regression`)!
"""
from __future__ import annotations

from typing import Any

import numpy as np

STATUS_VERIFIED_OK = 1
STATUS_VERIFIED_WRONG = -1
STATUS_UNCERTAIN = 0

TRANSITION_NAMES: tuple[str, ...] = ("RESOLUTION", "PRESERVATION", "REGRESSION", "UNKNOWN")
TRANS_RESOLUTION = 0
TRANS_PRESERVATION = 1
TRANS_REGRESSION = 2
TRANS_UNKNOWN = 3


def calibrate_margin_threshold(train_margins: np.ndarray, *, target_uncertain_quantile: float = 0.20, min_tau: float = 0.15, max_tau: float = 1.50) -> float:
    """Lock commitment margin threshold `tau_margin` strictly from TRAIN frozen readout margins (label-free!)."""
    abs_m = np.abs(np.asarray(train_margins, dtype=np.float64)).reshape(-1)
    if abs_m.size == 0:
        return 0.25
    q = float(np.quantile(abs_m, target_uncertain_quantile))
    return round(float(np.clip(q, min_tau, max_tau)), 4)


def verify_visit_statuses(
    visit_margins: np.ndarray,  # [N, V]
    gt_labels: np.ndarray,      # [N] in {0, 1}
    tau_margin: float,
) -> np.ndarray:
    """Map each (play, visit) frozen readout margin + exact oracle ground truth into ternary verification status."""
    m = np.asarray(visit_margins, dtype=np.float64)
    y = np.asarray(gt_labels, dtype=np.int64)[:, None]  # [N, 1]
    N, V = m.shape
    status = np.full((N, V), STATUS_UNCERTAIN, dtype=np.int64)
    confident = np.abs(m) >= float(tau_margin)
    pred = (m > 0.0).astype(np.int64)
    status[confident & (pred == y)] = STATUS_VERIFIED_OK
    status[confident & (pred != y)] = STATUS_VERIFIED_WRONG
    return status


def label_transition_step(prev_status: np.ndarray, curr_status: np.ndarray) -> np.ndarray:
    """Exact 4-class BLC transition rule: RESOLUTION / PRESERVATION / REGRESSION / UNKNOWN."""
    prev = np.asarray(prev_status, dtype=np.int64)
    curr = np.asarray(curr_status, dtype=np.int64)
    out = np.full_like(curr, TRANS_UNKNOWN)
    prev_ok = prev == STATUS_VERIFIED_OK
    curr_ok = curr == STATUS_VERIFIED_OK
    out[(~prev_ok) & curr_ok] = TRANS_RESOLUTION
    out[prev_ok & curr_ok] = TRANS_PRESERVATION
    out[prev_ok & (~curr_ok)] = TRANS_REGRESSION
    out[(~prev_ok) & (~curr_ok)] = TRANS_UNKNOWN
    return out


def build_blc_transition_targets(
    visit_margins: np.ndarray,  # [N, 6] frozen native early-exit margins
    gt_o3: np.ndarray,          # [N] exact oracle terminal SAT/Active label
    gt_o1: np.ndarray,          # [N] exact oracle intermediate precondition O1
    gt_o2: np.ndarray,          # [N] exact oracle intermediate binding O2
    *,
    tau_margin: float,
    explicit_o1_margins: np.ndarray | None = None,  # optional live Nanbeige margins on prompt_o1
    explicit_o2_margins: np.ndarray | None = None,  # optional live Nanbeige margins on prompt_o2
) -> dict[str, Any]:
    """Build complete externally verified BLC transition dataset and unobserved-state audit."""
    m = np.asarray(visit_margins, dtype=np.float64)
    y3 = np.asarray(gt_o3, dtype=np.int64)
    y1 = np.asarray(gt_o1, dtype=np.int64)
    y2 = np.asarray(gt_o2, dtype=np.int64)
    N, V = m.shape
    assert V == 6, f"Expected 6 visits, got {V}"

    status = verify_visit_statuses(m, y3, tau_margin)  # [N, 6]
    # Per-visit stepwise transitions (for v=0, predecessor is UNCERTAIN)
    step_trans = np.zeros((N, V), dtype=np.int64)
    prev0 = np.full(N, STATUS_UNCERTAIN, dtype=np.int64)
    step_trans[:, 0] = label_transition_step(prev0, status[:, 0])
    for v in range(1, V):
        step_trans[:, v] = label_transition_step(status[:, v - 1], status[:, v])

    # Cross-pass macro transition: Pass-0 exit (v=2) -> Pass-1 exit (v=5)
    # This is the key recurrent transition across InterLoopRMSNorm!
    pass_trans = label_transition_step(status[:, 2], status[:, 5])  # [N] in {0,1,2,3}

    # Explicit non-attribution audit: how often is terminal v=5 VERIFIED_OK while Pass-0 exit v=2 is NOT VERIFIED_OK?
    term_ok = status[:, 5] == STATUS_VERIFIED_OK
    p0_ok = status[:, 2] == STATUS_VERIFIED_OK
    unobserved_p0_shortcut_rate = float(np.mean(term_ok & (~p0_ok)))
    # Premature convergence: early confident wrong at Pass-0 exit (v=2) that stays wrong/unknown at v=5
    premature_conv = (status[:, 2] == STATUS_VERIFIED_WRONG) & (~term_ok)
    any_regression = np.any(step_trans[:, 1:] == TRANS_REGRESSION, axis=1)

    # Optional explicit intermediate query verification audit (O1, O2 prompts run live!)
    explicit_audit: dict[str, Any] | None = None
    if explicit_o1_margins is not None and explicit_o2_margins is not None:
        m1 = np.asarray(explicit_o1_margins, dtype=np.float64)
        m2 = np.asarray(explicit_o2_margins, dtype=np.float64)
        o1_ok = (np.abs(m1) >= tau_margin) & ((m1 > 0.0).astype(np.int64) == y1)
        o2_ok = (np.abs(m2) >= tau_margin) & ((m2 > 0.0).astype(np.int64) == y2)
        explicit_audit = {
            "explicit_o1_verified_acc": round(float(np.mean(o1_ok)), 4),
            "explicit_o2_verified_acc": round(float(np.mean(o2_ok)), 4),
            "explicit_o1_raw_acc": round(float(np.mean((m1 > 0.0).astype(np.int64) == y1)), 4),
            "explicit_o2_raw_acc": round(float(np.mean((m2 > 0.0).astype(np.int64) == y2)), 4),
            "terminal_ok_but_o1_or_o2_failed_rate": round(float(np.mean(term_ok & (~(o1_ok & o2_ok)))), 4),
        }

    # Transition class histograms
    per_visit_hist = {}
    for v in range(V):
        counts = {TRANSITION_NAMES[c]: int(np.sum(step_trans[:, v] == c)) for c in range(4)}
        per_visit_hist[f"v{v}"] = {
            "counts": counts,
            "verified_ok_rate": round(float(np.mean(status[:, v] == STATUS_VERIFIED_OK)), 4),
            "verified_wrong_rate": round(float(np.mean(status[:, v] == STATUS_VERIFIED_WRONG)), 4),
            "uncertain_rate": round(float(np.mean(status[:, v] == STATUS_UNCERTAIN)), 4),
            "raw_sign_acc": round(float(np.mean((m[:, v] > 0.0).astype(np.int64) == y3)), 4),
            "mean_abs_margin": round(float(np.mean(np.abs(m[:, v]))), 4),
        }

    pass_hist = {TRANSITION_NAMES[c]: int(np.sum(pass_trans == c)) for c in range(4)}

    return {
        "tau_margin": float(tau_margin),
        "visit_status": status,             # [N, 6] in {-1, 0, +1}
        "step_transitions": step_trans,     # [N, 6] in {0, 1, 2, 3}
        "pass_transitions": pass_trans,     # [N]    in {0, 1, 2, 3} (v=2 -> v=5)
        "terminal_ok": term_ok.astype(np.int64),
        "any_regression": any_regression.astype(np.int64),
        "premature_convergence": premature_conv.astype(np.int64),
        "o1_gt": y1,
        "o2_gt": y2,
        "o3_gt": y3,
        "summary": {
            "n_plays": int(N),
            "tau_margin": float(tau_margin),
            "per_visit": per_visit_hist,
            "pass0_to_pass1_transition_counts": pass_hist,
            "terminal_ok_rate": round(float(np.mean(term_ok)), 4),
            "pass0_unverified_when_terminal_ok_rate": round(unobserved_p0_shortcut_rate, 4),
            "premature_convergence_rate": round(float(np.mean(premature_conv)), 4),
            "any_regression_rate": round(float(np.mean(any_regression)), 4),
            "explicit_intermediate_query_audit": explicit_audit,
        },
    }
