"""NK-SPIRAL-04: Pure-CPU Independent Evaluator of Live Pre-Terminal Forecasts on Fresh Nanbeige 4.3-3B Roots.

Reads ONLY the committed append-only ledgers (`live_pre_terminal_forecasts.jsonl`,
`live_terminal_outcomes.jsonl`, `frozen_observers_manifest.json`, `live_npu_run_receipt.json`):
  1. Cryptographically verifies the SHA-256 hash chain anchored at `frozen_observers_manifest.json`.
  2. Verifies strict physical causality (`ts_frozen < ts_stage1(L10/L21) < ts_stage2(L28/L35/L40) < ts_terminal`)
     for 100% of fresh plays.
  3. Evaluates frozen `NK_WBS_1d` (zero refitting, zero threshold re-tuning!) vs prefix clock,
     pre-Pass-1 Pass-0 confidence (`CTRL_prefix_clock_p0`), 32 frozen shuffled witnesses, and
     retrospective post-hoc terminal confidence oracle across:
       - `fresh_N1N4_80r` (80 fresh roots = 320 plays, frozen `obs_all_N1N4`) + per-regime N1..N4
       - `fresh_N1N4_resolve_vs_rw` (fresh Pass-0-wrong plays -> RESOLVE vs REINFORCE_WRONG)
       - `fresh_N4_ood_60r` (60 fresh unseen-N4 roots = 240 plays, frozen `obs_N1N3_only` NEVER seeing N4!)
       - `fresh_N4_ood_resolve_vs_rw` (fresh unseen-N4 Pass-0-wrong plays -> RESOLVE vs REINFORCE_WRONG)
  4. Computes locked Risk-Coverage & Abstention tables (`100%/85%/70%/50%` + `tau_OOD`), 2000-draw
     paired root-cluster bootstrap CIs, and unmodified `EvalMath preflight.py --strict --report` (`bc45006d`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

EXPECTED_EVALMATH_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
FORECAST_HORIZONS = [0, 1, 2, 3, 4]
LAYER_MAP = {0: 10, 1: 21, 2: 28, 3: 35, 4: 40}
COVERAGE_TARGETS = (1.0, 0.85, 0.70, 0.50)
REGIMES = (
    "N1_repealed_protocol",
    "N2_perjured_supersession",
    "N3_corroborated_indirect",
    "N4_independent_prose",
)


def assert_no_local_paths(text: str, label: str) -> None:
    pat = re.compile(r"(?i)(?:[a-z]:\\|c:/|d:/|/users/|\\\\users\\)")
    m = pat.search(text)
    if m:
        ctx = text[max(0, m.start() - 40): min(len(text), m.end() + 60)]
        raise ValueError(f"Local path leak in {label}: {ctx!r}")


def safe_auroc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y == 1))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="quicksort")
    ps = p[order]
    ys = y[order]
    n = len(ps)
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[1:n] = ps[1:] != ps[:-1]
    diff[n] = True
    idx = np.flatnonzero(diff)
    avg_r = 0.5 * (idx[:-1] + 1 + idx[1:])
    ranks = np.repeat(avg_r, np.diff(idx))
    return float((float(np.sum(ranks[ys == 1])) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def safe_auroc_batch_2d(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    B, N = P.shape
    order = np.argsort(P, axis=1)
    rows = np.arange(B)[:, None]
    ps = P[rows, order]
    ys = Y[rows, order]
    ar = np.arange(1, N + 1, dtype=np.float64)[None, :]
    new_f = np.ones((B, N), dtype=bool)
    new_f[:, 1:] = ps[:, 1:] != ps[:, :-1]
    r_first = np.maximum.accumulate(np.where(new_f, ar, 0.0), axis=1)
    new_b = np.ones((B, N), dtype=bool)
    new_b[:, :-1] = ps[:, :-1] != ps[:, 1:]
    r_last = np.minimum.accumulate(np.where(new_b, ar, N + 1.0)[:, ::-1], axis=1)[:, ::-1]
    ranks = 0.5 * (r_first + r_last)
    n_pos = np.sum(ys == 1, axis=1).astype(np.float64)
    n_neg = N - n_pos
    rsum = np.sum(ranks * (ys == 1), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        au = (rsum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    au[(n_pos == 0) | (n_neg == 0)] = np.nan
    return au


def safe_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(p, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def core_metrics(y_fail: np.ndarray, p_fail: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_fail, dtype=np.int64).reshape(-1)
    p = np.clip(np.asarray(p_fail, dtype=np.float64).reshape(-1), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2)) if len(y) > 0 else float("nan")
    fcr = float(np.mean((p < 0.5) & (y == 1))) if len(y) > 0 else float("nan")
    acc = float(np.mean(((p >= 0.5).astype(np.int64)) == y)) if len(y) > 0 else float("nan")
    au = safe_auroc(y, p)
    ece = safe_ece(y, p)
    return {
        "n": int(len(y)),
        "n_fail": int(np.sum(y == 1)),
        "auroc": None if math.isnan(au) else round(au, 6),
        "brier": None if math.isnan(brier) else round(brier, 6),
        "one_minus_brier": None if math.isnan(brier) else round(1.0 - brier, 6),
        "ece_10bin": None if math.isnan(ece) else round(ece, 6),
        "fcr": None if math.isnan(fcr) else round(fcr, 6),
        "acc05": None if math.isnan(acc) else round(acc, 6),
    }


def compute_risk_coverage(
    y_fail: np.ndarray,
    p_fail: np.ndarray,
    ood_abstain: np.ndarray | None,
    tau_margin_grid: dict[str, float],
) -> dict[str, Any]:
    y = np.asarray(y_fail, dtype=np.int64).reshape(-1)
    p = np.clip(np.asarray(p_fail, dtype=np.float64).reshape(-1), 0.0, 1.0)
    n = len(y)
    margin = np.abs(p - 0.5)
    sq_err = (p - y) ** 2
    order = np.argsort(-margin, kind="mergesort")
    aurc = float(np.mean(np.cumsum(sq_err[order]) / np.arange(1, n + 1, dtype=np.float64))) if n > 0 else float("nan")

    points: dict[str, Any] = {}
    for cov_tgt in COVERAGE_TARGETS:
        key = f"cov_{int(round(cov_tgt * 100))}"
        tau_m = float(tau_margin_grid.get(key, 0.0))
        kept = margin >= tau_m if cov_tgt < 0.999 else np.ones(n, dtype=bool)
        n_kept = int(np.sum(kept))
        cov_act = float(n_kept / max(n, 1))
        km = core_metrics(y[kept], p[kept]) if n_kept > 0 else {
            "n": 0, "n_fail": 0, "auroc": None, "brier": None, "one_minus_brier": None,
            "ece_10bin": None, "fcr": None, "acc05": None,
        }
        points[key] = {
            "tau_margin_cal": round(tau_m, 6),
            "achieved_coverage": round(cov_act, 6),
            "abstention_rate": round(1.0 - cov_act, 6),
            "kept_metrics": km,
            "abstained_fail_rate": None if not np.any(~kept) else round(float(np.mean(y[~kept])), 6),
        }

    ood_rep = None
    if ood_abstain is not None:
        ob = np.asarray(ood_abstain, dtype=bool).reshape(-1)
        ko = ~ob
        ood_rep = {
            "ood_abstention_rate": round(float(np.mean(ob)), 6),
            "ood_kept_coverage": round(float(np.mean(ko)), 6),
            "kept_metrics": core_metrics(y[ko], p[ko]) if np.any(ko) else None,
        }
    return {
        "aurc_brier": None if math.isnan(aurc) else round(aurc, 6),
        "margin_locked_points": points,
        "tau_ood_hard_gate": ood_rep,
    }


def per_root_1mb(y_fail: np.ndarray, p_fail: np.ndarray, root_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_fail, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(p_fail, dtype=np.float64).reshape(-1), 0.0, 1.0)
    s = 1.0 - (p - y) ** 2
    uniq = np.unique(root_idx)
    return uniq, np.array([float(np.mean(s[root_idx == u])) for u in uniq], dtype=np.float64)


def paired_root_bootstrap(
    y_fail: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    root_idx: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> dict[str, Any]:
    uniq, v_a = per_root_1mb(y_fail, p_a, root_idx)
    _, v_b = per_root_1mb(y_fail, p_b, root_idx)
    diff = v_a - v_b
    n_r = len(uniq)
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    sign_p = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0

    root_rows = [np.where(root_idx == u)[0] for u in uniq]
    lens = {len(rr) for rr in root_rows}
    y_arr = np.asarray(y_fail, dtype=np.int64)
    pa_arr = np.asarray(p_a, dtype=np.float64)
    pb_arr = np.asarray(p_b, dtype=np.float64)
    draws = rng.integers(0, n_r, size=(n_boot, n_r))
    b_1mb = np.mean(diff[draws], axis=1)
    if len(lens) == 1:
        row_mat = np.vstack(root_rows)[draws].reshape(n_boot, -1)
        b_au = safe_auroc_batch_2d(y_arr[row_mat], pa_arr[row_mat]) - safe_auroc_batch_2d(y_arr[row_mat], pb_arr[row_mat])
    else:
        b_au = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            rows = np.concatenate([root_rows[i] for i in draws[b]])
            a1 = safe_auroc(y_arr[rows], pa_arr[rows])
            a2 = safe_auroc(y_arr[rows], pb_arr[rows])
            b_au[b] = a1 - a2 if (not math.isnan(a1) and not math.isnan(a2)) else float("nan")

    lo_1mb, hi_1mb = np.quantile(b_1mb, [0.025, 0.975])
    valid_au = b_au[np.isfinite(b_au)]
    au_a, au_b = safe_auroc(y_arr, pa_arr), safe_auroc(y_arr, pb_arr)
    d_au = au_a - au_b if (not math.isnan(au_a) and not math.isnan(au_b)) else float("nan")
    ci_au = [round(float(x), 6) for x in np.quantile(valid_au, [0.025, 0.975])] if len(valid_au) >= 10 else [None, None]
    return {
        "n_roots": int(n_r),
        "delta_auroc": None if math.isnan(d_au) else round(float(d_au), 6),
        "delta_auroc_ci95": ci_au,
        "delta_1mb_mean": round(float(np.mean(diff)), 6),
        "delta_1mb_ci95": [round(float(lo_1mb), 6), round(float(hi_1mb), 6)],
        "wins": wins,
        "losses": losses,
        "ties": int(n_r - wins - losses),
        "two_sided_sign_p": round(sign_p, 8),
    }


def git_blob_sha1_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def to_rational_str(x: float, denom: int = 10000) -> str:
    f = Fraction(int(round(max(-1.0, min(1.0, float(x))) * denom)), denom)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def run_evalmath_preflight(
    preflight_script: Path,
    study_name: str,
    unit_ids: list[str],
    pilot_diffs: np.ndarray,
    sham_diffs_mat: np.ndarray,
    input_json: Path,
    report_json: Path,
    n_future: int,
) -> dict[str, Any]:
    blob_sha1 = git_blob_sha1_lf(preflight_script)
    assert blob_sha1 == EXPECTED_EVALMATH_BLOB_SHA1, f"EvalMath blob mismatch: {blob_sha1}"
    n_r = len(unit_ids)
    assert len(pilot_diffs) == n_r and sham_diffs_mat.shape[1] == n_r
    rows = [
        {
            "unit_id": str(unit_ids[i]),
            "paired_effect": to_rational_str(float(pilot_diffs[i])),
            "sham_effects": [to_rational_str(float(sham_diffs_mat[d, i])) for d in range(sham_diffs_mat.shape[0])],
        }
        for i in range(n_r)
    ]
    payload = {
        "schema_version": 1,
        "experiment_id": study_name,
        "independent_unit": "independent_task_root",
        "alpha": "0.05",
        "scientific_min_effect": "0.02",
        "target_effect": "0.05",
        "measurement_resolution": "0.005",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 3,
        "confirm_units_planned": int(n_future),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": rows,
    }
    in_txt = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    assert_no_local_paths(in_txt, input_json.name)
    input_json.write_text(in_txt, encoding="utf-8", newline="\n")

    proc = subprocess.run(
        [sys.executable, str(preflight_script), "--pilot", str(input_json), "--out", str(report_json), "--strict", "--report"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode not in (0, 2) or not report_json.is_file():
        raise RuntimeError(f"EvalMath failed (rc={proc.returncode}): {proc.stderr}\n{proc.stdout}")
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    rep_txt = json.dumps(rep, indent=2, sort_keys=True) + "\n"
    assert_no_local_paths(rep_txt, report_json.name)
    report_json.write_text(rep_txt, encoding="utf-8", newline="\n")
    return {
        "evalmath_preflight_blob_sha1": blob_sha1,
        "strict_exit_code": int(proc.returncode),
        "statistical_gate": rep.get("statistical_gate"),
        "verdict": rep.get("verdict"),
        "compute_allocation_verdict": rep.get("compute_allocation_verdict"),
        "mean_pilot_effect": rep.get("mean_pilot_effect"),
        "mechanistic_variation_floor": rep.get("mechanistic_variation_floor"),
        "observed_worst_sham": rep.get("observed_worst_sham"),
        "upper_sham_quantile": rep.get("upper_sham_quantile"),
        "reasons": rep.get("reasons"),
        "statistical_gate_ready_for_review": bool(proc.returncode == 0 and rep.get("statistical_gate") == "READY_FOR_REVIEW"),
        "confirmation_authorized": False,
    }


def verify_ledgers_and_load(study_dir: Path) -> dict[str, Any]:
    """Cryptographically verify hash chain + 100% strict causal timestamp ordering across all ledgers."""
    rec_dir = study_dir / "receipts"
    fm_path = rec_dir / "frozen_observers_manifest.json"
    fc_path = rec_dir / "live_pre_terminal_forecasts.jsonl"
    out_path = rec_dir / "live_terminal_outcomes.jsonl"
    rr_path = rec_dir / "live_npu_run_receipt.json"

    fm_bytes = fm_path.read_bytes()
    fm = json.loads(fm_bytes.decode("utf-8"))
    rr = json.loads(rr_path.read_text(encoding="utf-8"))

    # 1. Verify frozen manifest hash anchor & full SHA-256 hash chain on live_pre_terminal_forecasts.jsonl
    expected_prev = hashlib.sha256(fm_bytes).hexdigest()
    assert expected_prev == rr["hash_chain_anchor_sha256"], "Hash-chain anchor mismatch!"
    ts_frozen_ns = int(fm["frozen_before_fresh_monotonic_ns"])
    obs_all_sha12 = fm["observers"]["obs_all_N1N4"]["observer_sha256"][:12]
    obs_n13_sha12 = fm["observers"]["obs_N1N3_only"]["observer_sha256"][:12]

    fc_by_play: dict[int, dict[int, dict[str, Any]]] = {}
    n_fc = 0
    for raw_line in fc_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        assert row["prev_sha256"] == expected_prev, f"Broken hash chain at line {n_fc}"
        got_sha = row.pop("row_sha256")
        calc_sha = hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        assert got_sha == calc_sha, f"Row SHA-256 tamper detected at line {n_fc}"
        assert row["obs_all_sha256_12"] == obs_all_sha12
        assert row["obs_n13_sha256_12"] == obs_n13_sha12
        row["row_sha256"] = got_sha
        expected_prev = got_sha
        fc_by_play.setdefault(int(row["play_idx"]), {})[int(row["horizon_t"])] = row
        n_fc += 1

    assert expected_prev == rr["hash_chain_head_sha256"], "Hash-chain head mismatch!"

    outcomes = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    outcomes.sort(key=lambda r: int(r["play_idx"]))
    n_plays = len(outcomes)
    assert n_plays == rr["fresh_plays_total"] == 480
    assert n_fc == n_plays * len(FORECAST_HORIZONS) == 2400

    # 2. Verify 100% strict causal timestamp ordering BEFORE terminal answer exists!
    n_strict_ok = 0
    min_lead_l21_ms = 1e9
    min_lead_l40_ms = 1e9
    for o in outcomes:
        pi = int(o["play_idx"])
        fcs = fc_by_play[pi]
        assert set(fcs.keys()) == set(FORECAST_HORIZONS)
        t0 = int(fcs[0]["ts_monotonic_ns"])
        t1 = int(fcs[1]["ts_monotonic_ns"])
        t2 = int(fcs[2]["ts_monotonic_ns"])
        t3 = int(fcs[3]["ts_monotonic_ns"])
        t4 = int(fcs[4]["ts_monotonic_ns"])
        t_term = int(o["ts_terminal_ns"])
        assert ts_frozen_ns < t0 <= t1 < t2 <= t3 <= t4 < t_term, (
            f"Causality ordering violated on play {pi}: frozen={ts_frozen_ns}, s1={t1}, s2={t4}, term={t_term}"
        )
        min_lead_l21_ms = min(min_lead_l21_ms, (t_term - t1) / 1e6)
        min_lead_l40_ms = min(min_lead_l40_ms, (t_term - t4) / 1e6)
        n_strict_ok += 1

    causality_verification = {
        "hash_chain_verified": True,
        "hash_chain_lines_verified": n_fc,
        "hash_chain_anchor_sha256": rr["hash_chain_anchor_sha256"],
        "hash_chain_head_sha256": expected_prev,
        "plays_strict_causal_order_verified": n_strict_ok,
        "plays_total": n_plays,
        "strict_causal_order_rate": 1.0,
        "min_lead_time_pass0_exit_to_terminal_ms": round(min_lead_l21_ms, 2),
        "min_lead_time_L40_to_terminal_ms": round(min_lead_l40_ms, 2),
    }
    return {
        "manifest": fm,
        "run_receipt": rr,
        "outcomes": outcomes,
        "fc_by_play": fc_by_play,
        "causality_verification": causality_verification,
    }


def evaluate_cohort(
    cohort_id: str,
    play_indices: list[int],
    obs_key: str,  # "all" or "n13"
    obs_manifest: dict[str, Any],
    outcomes: list[dict[str, Any]],
    fc_by_play: dict[int, dict[int, dict[str, Any]]],
    evalmath_horizons: list[int],
    preflight_script: Path,
    em_dir: Path,
    rng: np.random.Generator,
    include_by_regime: bool = False,
) -> dict[str, Any]:
    out_by_idx = {int(o["play_idx"]): o for o in outcomes}
    sub_out = [out_by_idx[i] for i in play_indices]
    y_fail = np.array([int(o["y_fail"]) for o in sub_out], dtype=np.int64)
    y_cls = np.array([int(o["y_cls"]) for o in sub_out], dtype=np.int64)
    rids = np.array([str(o["root_id"]) for o in sub_out])
    regs = np.array([str(o["regime"]) for o in sub_out])
    uniq_roots, r_idx = np.unique(rids, return_inverse=True)
    r_idx = r_idx.astype(np.int64)
    unit_ids = [f"{cohort_id}_{r}" for r in uniq_roots]

    post_p = np.array([float(o[f"posthoc_oracle_{obs_key}_p"]) for o in sub_out], dtype=np.float64)
    post_oracle = {
        "warning": "RETROSPECTIVE_FUTURE_ORACLE_COMPUTED_IN_STAGE_3_ONLY",
        "metrics": core_metrics(y_fail, post_p),
    }

    # Transition class census & raw model accuracy on this fresh cohort
    p1_acc = float(np.mean([int(o["ok1_bin"]) for o in sub_out]))
    p2_acc = float(np.mean([int(o["ok2_free"]) for o in sub_out]))
    fmt_ok = float(np.mean([int(o["format_ok"]) for o in sub_out]))
    t_counts = {
        "CORRECT_REVISION": int(np.sum(y_cls == 0)),
        "REGRESSION": int(np.sum(y_cls == 1)),
        "STABLE_VALID": int(np.sum(y_cls == 2)),
        "STABLE_WRONG": int(np.sum(y_cls == 3)),
    }

    horizons_out: dict[str, Any] = {}
    evalmath_out: dict[str, Any] = {}

    for t in FORECAST_HORIZONS:
        rows_t = [fc_by_play[i][t] for i in play_indices]
        p_w1 = np.array([float(r[f"{obs_key}_w1d"]) for r in rows_t], dtype=np.float64)
        p_wp = np.array([float(r[f"{obs_key}_wpx"]) for r in rows_t], dtype=np.float64)
        ood_ab = np.array([bool(r[f"{obs_key}_ood_abstain"]) for r in rows_t], dtype=bool)
        p_clk = np.array([float(r[f"{obs_key}_ctrl_clock"]) for r in rows_t], dtype=np.float64)
        has_p0 = (t >= 1 and rows_t[0][f"{obs_key}_ctrl_clock_p0"] is not None)
        p_clkp0 = np.array([float(r[f"{obs_key}_ctrl_clock_p0"]) for r in rows_t], dtype=np.float64) if has_p0 else None
        sh_mat = np.array([r[f"{obs_key}_shuf32"] for r in rows_t], dtype=np.float64).T  # (32, N)
        p_sh_mean = np.mean(sh_mat, axis=0)

        au_sh = [safe_auroc(y_fail, sh_mat[d]) for d in range(sh_mat.shape[0])]
        b_sh = [float(np.mean((sh_mat[d] - y_fail) ** 2)) for d in range(sh_mat.shape[0])]
        sh_sum = {
            "n_draws": int(sh_mat.shape[0]),
            "auroc_mean": round(float(np.nanmean(au_sh)), 6),
            "auroc_std": round(float(np.nanstd(au_sh)), 6),
            "auroc_p95": round(float(np.nanquantile(au_sh, 0.95)), 6),
            "one_minus_brier_mean": round(float(1.0 - np.mean(b_sh)), 6),
            "one_minus_brier_p95": round(float(1.0 - np.quantile(b_sh, 0.05)), 6),
        }

        m_w1 = core_metrics(y_fail, p_w1)
        m_wp = core_metrics(y_fail, p_wp)
        m_clk = core_metrics(y_fail, p_clk)
        m_clkp0 = core_metrics(y_fail, p_clkp0) if p_clkp0 is not None else None

        by_reg = None
        if include_by_regime:
            by_reg = {}
            for rg in REGIMES:
                rm = (regs == rg)
                if np.any(rm):
                    by_reg[rg] = {
                        "n": int(np.sum(rm)),
                        "w1d": core_metrics(y_fail[rm], p_w1[rm]),
                        "ctrl_clock": core_metrics(y_fail[rm], p_clk[rm]),
                        "ctrl_clock_p0": None if p_clkp0 is None else core_metrics(y_fail[rm], p_clkp0[rm]),
                        "ood_abstention_rate": round(float(np.mean(ood_ab[rm])), 6),
                    }

        horizons_out[f"t_{t:02d}_L{LAYER_MAP[t]}"] = {
            "horizon_t": t,
            "layer": LAYER_MAP[t],
            "stage": rows_t[0]["stage"],
            "is_strictly_pre_terminal": True,
            "arms": {
                "NK_WBS_1d": {
                    "metrics": m_w1,
                    "beats_shuffled_p95_auroc": bool(m_w1["auroc"] is not None and m_w1["auroc"] > sh_sum["auroc_p95"]),
                    "risk_coverage": compute_risk_coverage(
                        y_fail, p_w1, ood_ab, obs_manifest["tau_margin_grid_1d"][str(t)]
                    ),
                },
                "NK_WBS_prefix_reference": {
                    "metrics": m_wp,
                    "beats_shuffled_p95_auroc": bool(m_wp["auroc"] is not None and m_wp["auroc"] > sh_sum["auroc_p95"]),
                },
                "CTRL_prefix_clock": {
                    "metrics": m_clk,
                    "risk_coverage": compute_risk_coverage(
                        y_fail, p_clk, None, obs_manifest["tau_margin_grid_ctrl_clock"][str(t)]
                    ),
                },
                "CTRL_prefix_clock_p0conf": None if m_clkp0 is None else {
                    "metrics": m_clkp0,
                    "risk_coverage": compute_risk_coverage(
                        y_fail, p_clkp0, None, obs_manifest["tau_margin_grid_ctrl_clock_p0"][str(t)]
                    ),
                },
                "CTRL_shuffled_witness_32": {
                    "summary_1d": sh_sum,
                    "mean_ensemble_metrics": core_metrics(y_fail, p_sh_mean),
                },
            },
            "paired_bootstrap": {
                "w1d_vs_ctrl_clock": paired_root_bootstrap(y_fail, p_w1, p_clk, r_idx, rng),
                "w1d_vs_ctrl_clock_p0conf": None if p_clkp0 is None else paired_root_bootstrap(y_fail, p_w1, p_clkp0, r_idx, rng),
                "w1d_vs_shuffled32": paired_root_bootstrap(y_fail, p_w1, p_sh_mean, r_idx, rng),
                "w1d_vs_posthoc_oracle": paired_root_bootstrap(y_fail, p_w1, post_p, r_idx, rng),
            },
            "by_regime": by_reg,
        }

        if t in evalmath_horizons:
            _, r_w1 = per_root_1mb(y_fail, p_w1, r_idx)
            _, r_clk = per_root_1mb(y_fail, p_clk, r_idx)
            _, r_sh_m = per_root_1mb(y_fail, p_sh_mean, r_idx)
            sh_r_mat = np.vstack([per_root_1mb(y_fail, sh_mat[d], r_idx)[1] for d in range(sh_mat.shape[0])])
            sh_c_mat = sh_r_mat - np.mean(sh_r_mat, axis=0, keepdims=True)

            c_clk = f"{cohort_id}__L{LAYER_MAP[t]}_w1d_vs_ctrl_clock"
            evalmath_out[c_clk] = run_evalmath_preflight(
                preflight_script, f"NK-SPIRAL-04/{c_clk}", unit_ids, r_w1 - r_clk, sh_c_mat,
                em_dir / f"{c_clk}_input.json", em_dir / f"{c_clk}_preflight.json", n_future=len(unit_ids),
            )
            if p_clkp0 is not None:
                _, r_p0 = per_root_1mb(y_fail, p_clkp0, r_idx)
                c_p0 = f"{cohort_id}__L{LAYER_MAP[t]}_w1d_vs_ctrl_clock_p0conf"
                evalmath_out[c_p0] = run_evalmath_preflight(
                    preflight_script, f"NK-SPIRAL-04/{c_p0}", unit_ids, r_w1 - r_p0, sh_c_mat,
                    em_dir / f"{c_p0}_input.json", em_dir / f"{c_p0}_preflight.json", n_future=len(unit_ids),
                )
            c_sh = f"{cohort_id}__L{LAYER_MAP[t]}_w1d_vs_shuffled32"
            evalmath_out[c_sh] = run_evalmath_preflight(
                preflight_script, f"NK-SPIRAL-04/{c_sh}", unit_ids, r_w1 - r_sh_m, sh_c_mat,
                em_dir / f"{c_sh}_input.json", em_dir / f"{c_sh}_preflight.json", n_future=len(unit_ids),
            )

    return {
        "cohort_id": cohort_id,
        "frozen_observer": obs_manifest["name"],
        "observer_sha256": obs_manifest["observer_sha256"],
        "n_plays": int(len(sub_out)),
        "n_roots": int(len(uniq_roots)),
        "raw_nanbeige_stats": {
            "format_ok_rate": round(fmt_ok, 5),
            "pass1_bin_acc": round(p1_acc, 5),
            "pass2_free_acc": round(p2_acc, 5),
            "loop2_minus_loop1_pp": round(100.0 * (p2_acc - p1_acc), 2),
            "transition_class_counts": t_counts,
        },
        "posthoc_terminal_conf_oracle": post_oracle,
        "horizons": horizons_out,
        "evalmath_preflights": evalmath_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--evalmath-preflight", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert "torch" not in sys.modules, "Evaluator must remain pure CPU / zero torch!"
    sd = args.study_dir.resolve()
    em_dir = sd / "receipts/evalmath"
    em_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261230)

    loaded = verify_ledgers_and_load(sd)
    fm = loaded["manifest"]
    rr = loaded["run_receipt"]
    outcomes = loaded["outcomes"]
    fc_by_play = loaded["fc_by_play"]

    idx_n1n4 = [int(o["play_idx"]) for o in outcomes if o["split"] == "fresh_n1n4_80r"]
    idx_n1n4_rw = [int(o["play_idx"]) for o in outcomes if o["split"] == "fresh_n1n4_80r" and int(o["y_cls"]) in (0, 3)]
    idx_n4_60 = [int(o["play_idx"]) for o in outcomes if o["regime"] == "N4_independent_prose"]
    idx_n4_60_rw = [int(o["play_idx"]) for o in outcomes if o["regime"] == "N4_independent_prose" and int(o["y_cls"]) in (0, 3)]

    cohorts = {
        "fresh_N1N4_80r": evaluate_cohort(
            "fresh_N1N4_80r", idx_n1n4, "all", fm["observers"]["obs_all_N1N4"],
            outcomes, fc_by_play, [1, 3, 4], args.evalmath_preflight, em_dir, rng, include_by_regime=True,
        ),
        "fresh_N1N4_resolve_vs_rw": evaluate_cohort(
            "fresh_N1N4_resolve_vs_rw", idx_n1n4_rw, "all", fm["observers"]["obs_all_N1N4"],
            outcomes, fc_by_play, [], args.evalmath_preflight, em_dir, rng,
        ),
        "fresh_N4_ood_60r": evaluate_cohort(
            "fresh_N4_ood_60r", idx_n4_60, "n13", fm["observers"]["obs_N1N3_only"],
            outcomes, fc_by_play, [1, 3, 4], args.evalmath_preflight, em_dir, rng,
        ),
        "fresh_N4_ood_resolve_vs_rw": evaluate_cohort(
            "fresh_N4_ood_resolve_vs_rw", idx_n4_60_rw, "n13", fm["observers"]["obs_N1N3_only"],
            outcomes, fc_by_play, [], args.evalmath_preflight, em_dir, rng,
        ),
    }

    em_total, em_ready = 0, 0
    for c in cohorts.values():
        for em in c["evalmath_preflights"].values():
            em_total += 1
            if em["statistical_gate_ready_for_review"]:
                em_ready += 1

    eval_doc = {
        "schema": "NK-SPIRAL-04-LIVE-PROSPECTIVE-EVALUATION/v1",
        "experiment_id": "NK-SPIRAL-04-LIVE-PROSPECTIVE-FRESH-NANBEIGE-FORECASTING",
        "evaluator_cpu_only": True,
        "torch_imported_in_evaluator": ("torch" in sys.modules),
        "discrete_gpu_vram_mib": rr["discrete_gpu_vram_mib"],
        "cuda_initialized_in_npu_run": rr["cuda_initialized"],
        "eval_seconds": round(time.perf_counter() - t0, 3),
        "causality_and_hash_chain_verification": loaded["causality_verification"],
        "phase0_parity_audit": rr["phase0_parity_audit"],
        "disjointness_audit": rr["disjointness_audit"],
        "sealed_reserve_firewall": rr["sealed_reserve_firewall"],
        "evalmath_summary": {
            "evalmath_preflight_blob_sha1": EXPECTED_EVALMATH_BLOB_SHA1,
            "statistical_gate_ready_for_review": em_ready,
            "confirmation_authorized_count": 0,
            "total": em_total,
        },
        "cohorts": cohorts,
    }
    txt = json.dumps(eval_doc, indent=2, sort_keys=True) + "\n"
    assert_no_local_paths(txt, "nk_spiral_04_prospective_evaluation.json")
    (sd / "receipts/nk_spiral_04_prospective_evaluation.json").write_text(txt, encoding="utf-8", newline="\n")
    print(f"[NK-SPIRAL-04 EVAL OK] EvalMath_gate_ready={em_ready}/{em_total} | causal_verified=480/480 | wall={eval_doc['eval_seconds']}s")


if __name__ == "__main__":
    main()
