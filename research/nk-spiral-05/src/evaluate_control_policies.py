"""NK-SPIRAL-05: Pure-CPU Control Policy Evaluator (Zero torch, reads ONLY committed live ledgers).

Cryptographically verifies the 1,296-line SHA-256 hash chain and 432/432 strict 4-stage monotonic
timestamps (`ts_frozen < ts_stage1(L21) < ts_stage2(L35/L40) < ts_stage3(base2) < ts_stage4(extra_ebr)`),
then evaluates verified solve gain per extra forward across:
  - Frozen pre-terminal witness routers: `NK_WBS_1d(L40)` (primary), `NK_WBS_1d(L35)`, `NK_WBS_1d(L21)`
  - Matched fixed-budget random policy (exact analytical + 2,000-draw paired root bootstrap)
  - Confidence-based routers: `Router_Terminal_Conf` (full Stage-3 LM-head conf) & `Router_P0_Conf`
  - 32 frozen shuffled-witness routers (`Shuffled32_L40`) & `Router_Oracle`
  - Fresh-root unguided native 3rd-loop (`loop3`) negative control (64 fresh plays)
  - Unmodified `EvalMath preflight.py --strict --report` (`bc45006d`) on per-root control solve gains.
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
CONTROL_HORIZONS = [1, 3, 4]
BUDGET_FRACS = [0.10, 0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 1.00]
EBR_FULL_FWD_COST = 0.50       # +22 layers / 44 layers = +0.50 standard 2-pass forwards
EBR_ABORT_L40_COST = 19.0 / 44.0  # aborting L41..L43 at L40 + 22-layer EBR replay = +19/44 = 0.4318 forwards


def assert_no_local_paths(text: str, label: str) -> None:
    pat = re.compile(r"(?i)(?:[a-z]:\\|c:/|d:/|/users/|\\\\users\\)")
    m = pat.search(text)
    if m:
        ctx = text[max(0, m.start() - 40): min(len(text), m.end() + 60)]
        raise ValueError(f"Local path leak in {label}: {ctx!r}")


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
    assert blob_sha1 == EXPECTED_EVALMATH_BLOB_SHA1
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


def verify_control_ledgers(study_dir: Path) -> dict[str, Any]:
    rec_dir = study_dir / "receipts"
    fm_bytes = (rec_dir / "frozen_control_manifest.json").read_bytes()
    fm = json.loads(fm_bytes.decode("utf-8"))
    rr = json.loads((rec_dir / "live_control_npu_receipt.json").read_text(encoding="utf-8"))

    prev = hashlib.sha256(fm_bytes).hexdigest()
    assert prev == rr["hash_chain_anchor_sha256"]
    ts_frozen = int(fm["frozen_before_fresh_monotonic_ns"])

    dec_by_play: dict[int, dict[int, dict[str, Any]]] = {}
    n_dec = 0
    for line in (rec_dir / "live_pre_terminal_control_decisions.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        assert row["prev_sha256"] == prev, f"Broken hash chain at decision line {n_dec}"
        got = row.pop("row_sha256")
        calc = hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        assert got == calc, f"Row SHA tamper at line {n_dec}"
        row["row_sha256"] = got
        prev = got
        dec_by_play.setdefault(int(row["play_idx"]), {})[int(row["horizon_t"])] = row
        n_dec += 1
    assert prev == rr["hash_chain_head_sha256"]

    outcomes = [json.loads(l) for l in (rec_dir / "live_control_outcomes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    outcomes.sort(key=lambda r: int(r["play_idx"]))
    assert len(outcomes) == rr["fresh_plays_total"] == 432
    assert n_dec == len(outcomes) * len(CONTROL_HORIZONS) == 1296

    min_lead_l40_base_ms = 1e9
    min_lead_l40_ebr_ms = 1e9
    for o in outcomes:
        pi = int(o["play_idx"])
        dm = dec_by_play[pi]
        assert set(dm.keys()) == set(CONTROL_HORIZONS)
        t1 = int(dm[1]["ts_monotonic_ns"])
        t3 = int(dm[3]["ts_monotonic_ns"])
        t4 = int(dm[4]["ts_monotonic_ns"])
        t_b = int(o["ts_stage3_ns"])
        t_e = int(o["ts_stage4_ns"])
        assert ts_frozen < t1 < t3 <= t4 < t_b < t_e, f"Causal violation play {pi}"
        min_lead_l40_base_ms = min(min_lead_l40_base_ms, (t_b - t4) / 1e6)
        min_lead_l40_ebr_ms = min(min_lead_l40_ebr_ms, (t_e - t4) / 1e6)

    return {
        "manifest": fm,
        "run_receipt": rr,
        "outcomes": outcomes,
        "dec_by_play": dec_by_play,
        "causality_verification": {
            "hash_chain_verified": True,
            "decision_lines_verified": n_dec,
            "plays_strict_4stage_order_verified": len(outcomes),
            "strict_causal_order_rate": 1.0,
            "min_lead_L40_to_base_terminal_ms": round(min_lead_l40_base_ms, 2),
            "min_lead_L40_to_extra_ebr_ms": round(min_lead_l40_ebr_ms, 2),
            "hash_chain_anchor_sha256": rr["hash_chain_anchor_sha256"],
            "hash_chain_head_sha256": prev,
        },
    }


def _select_top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Deterministic top-k boolean mask (tie-broken stably by index)."""
    n = len(scores)
    k = max(0, min(n, int(k)))
    mask = np.zeros(n, dtype=bool)
    if k == 0:
        return mask
    order = np.argsort(-scores, kind="mergesort")
    mask[order[:k]] = True
    return mask


def _policy_metrics_from_mask(base_ok: np.ndarray, ebr_ok: np.ndarray, route_mask: np.ndarray) -> dict[str, Any]:
    n = len(base_ok)
    k = int(np.sum(route_mask))
    final_ok = np.where(route_mask, ebr_ok, base_ok)
    fixed = int(np.sum(route_mask & (base_ok == 0) & (ebr_ok == 1)))
    regressed = int(np.sum(route_mask & (base_ok == 1) & (ebr_ok == 0)))
    net_gain = fixed - regressed
    wasted_on_valid = int(np.sum(route_mask & (base_ok == 1)))
    n_base_valid = int(np.sum(base_ok == 1))
    valid_untouched = int(np.sum((~route_mask) & (base_ok == 1)))
    extra_full_fwds = EBR_FULL_FWD_COST * k
    extra_abort_fwds = EBR_ABORT_L40_COST * k
    return {
        "n_plays": n,
        "k_routed": k,
        "budget_frac": round(k / max(n, 1), 6),
        "extra_ebr_passes_per_play": round(k / max(n, 1), 6),
        "extra_full_forwards_per_play": round(extra_full_fwds / max(n, 1), 6),
        "base2_solve_rate": round(float(np.mean(base_ok)), 6),
        "final_solve_rate": round(float(np.mean(final_ok)), 6),
        "solve_rate_gain_pp": round(100.0 * (float(np.mean(final_ok)) - float(np.mean(base_ok))), 3),
        "fixed_count": fixed,
        "regressed_count": regressed,
        "net_solved_gain": net_gain,
        "wasted_on_already_valid": wasted_on_valid,
        "valid_untouched_rate": round(valid_untouched / max(n_base_valid, 1), 6),
        "solve_gain_per_extra_ebr_pass": None if k == 0 else round(net_gain / float(k), 6),
        "solve_gain_per_extra_full_forward": None if k == 0 else round(net_gain / float(extra_full_fwds), 6),
        "solve_gain_per_extra_L40_abort_forward": None if k == 0 else round(net_gain / float(extra_abort_fwds), 6),
    }


def _policy_metrics_expected_random(base_ok: np.ndarray, ebr_ok: np.ndarray, k: int) -> dict[str, Any]:
    """Exact analytical expectation of uniform random routing of k of N plays."""
    n = len(base_ok)
    f = float(k) / max(n, 1)
    pot_fix = float(np.sum((base_ok == 0) & (ebr_ok == 1)))
    pot_reg = float(np.sum((base_ok == 1) & (ebr_ok == 0)))
    exp_fix = f * pot_fix
    exp_reg = f * pot_reg
    exp_net = exp_fix - exp_reg
    base_rate = float(np.mean(base_ok))
    final_rate = base_rate + exp_net / max(n, 1)
    extra_full = EBR_FULL_FWD_COST * k
    extra_abort = EBR_ABORT_L40_COST * k
    return {
        "n_plays": n,
        "k_routed": int(k),
        "budget_frac": round(f, 6),
        "extra_ebr_passes_per_play": round(f, 6),
        "extra_full_forwards_per_play": round(extra_full / max(n, 1), 6),
        "base2_solve_rate": round(base_rate, 6),
        "final_solve_rate": round(final_rate, 6),
        "solve_rate_gain_pp": round(100.0 * (final_rate - base_rate), 3),
        "fixed_count": round(exp_fix, 2),
        "regressed_count": round(exp_reg, 2),
        "net_solved_gain": round(exp_net, 2),
        "wasted_on_already_valid": round(f * float(np.sum(base_ok == 1)), 2),
        "valid_untouched_rate": round(1.0 - f, 6),
        "solve_gain_per_extra_ebr_pass": None if k == 0 else round(exp_net / float(k), 6),
        "solve_gain_per_extra_full_forward": None if k == 0 else round(exp_net / float(extra_full), 6),
        "solve_gain_per_extra_L40_abort_forward": None if k == 0 else round(exp_net / float(extra_abort), 6),
    }


def _per_root_vec(vals: np.ndarray, root_idx: np.ndarray) -> np.ndarray:
    uniq = np.unique(root_idx)
    return np.array([float(np.mean(vals[root_idx == u])) for u in uniq], dtype=np.float64)


def paired_root_control_test(
    gain_a_play: np.ndarray,
    gain_b_play: np.ndarray,
    root_idx: np.ndarray,
    k_routed: int,
    n_plays: int,
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Paired root-cluster bootstrap on solve-rate gain AND solve gain per extra full forward."""
    ra = _per_root_vec(gain_a_play, root_idx)
    rb = _per_root_vec(gain_b_play, root_idx)
    diff = ra - rb
    n_r = len(ra)
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    sign_p = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0
    draws = rng.integers(0, n_r, size=(n_boot, n_r))
    b_diff = np.mean(diff[draws], axis=1)
    lo, hi = np.quantile(b_diff, [0.025, 0.975])
    # Scale per-play solve-rate delta to solve-gain-per-extra-full-forward delta: delta_rate / (0.5 * k / N)
    fwd_per_play = max(EBR_FULL_FWD_COST * (float(k_routed) / max(n_plays, 1)), 1e-9)
    return {
        "n_roots": n_r,
        "delta_solve_rate_pp": round(100.0 * float(np.mean(diff)), 3),
        "delta_solve_rate_pp_ci95": [round(100.0 * float(lo), 3), round(100.0 * float(hi), 3)],
        "delta_gain_per_extra_full_forward": round(float(np.mean(diff)) / fwd_per_play, 4),
        "delta_gain_per_extra_full_forward_ci95": [round(float(lo) / fwd_per_play, 4), round(float(hi) / fwd_per_play, 4)],
        "wins": wins,
        "losses": losses,
        "ties": int(n_r - wins - losses),
        "two_sided_sign_p": round(sign_p, 8),
    }


def evaluate_control_cohort(
    cohort_id: str,
    play_indices: list[int],
    obs_key: str,          # "all" or "n13"
    ebr_field: str,        # "ebr_all_ok" or "ebr_ood_ok"
    outcomes: list[dict[str, Any]],
    dec_by_play: dict[int, dict[int, dict[str, Any]]],
    preflight_script: Path,
    em_dir: Path,
    rng: np.random.Generator,
) -> dict[str, Any]:
    out_map = {int(o["play_idx"]): o for o in outcomes}
    sub_o = [out_map[i] for i in play_indices]
    n = len(sub_o)
    base_ok = np.array([int(o["base2_ok"]) for o in sub_o], dtype=np.int64)
    ebr_ok = np.array([int(o[ebr_field]) for o in sub_o], dtype=np.int64)
    delta_pot = (ebr_ok - base_ok).astype(np.float64)  # +1 fixed, 0 unchanged, -1 regressed
    rids = np.array([str(o["root_id"]) for o in sub_o])
    regs = np.array([str(o["regime"]) for o in sub_o])
    uniq_roots, r_idx = np.unique(rids, return_inverse=True)
    r_idx = r_idx.astype(np.int64)
    unit_ids = [f"{cohort_id}_{r}" for r in uniq_roots]

    # Router continuous failure-risk scores (higher = route to extra EBR pass!)
    s_l40 = np.array([float(dec_by_play[i][4][f"{obs_key}_w1d"]) for i in play_indices], dtype=np.float64)
    s_l35 = np.array([float(dec_by_play[i][3][f"{obs_key}_w1d"]) for i in play_indices], dtype=np.float64)
    s_l21 = np.array([float(dec_by_play[i][1][f"{obs_key}_w1d"]) for i in play_indices], dtype=np.float64)
    s_p0 = np.array([float(dec_by_play[i][1][f"{obs_key}_p0_conf_router"]) for i in play_indices], dtype=np.float64)
    s_term = np.array([float(o[f"term_conf_router_{obs_key}"]) for o in sub_o], dtype=np.float64)
    shuf_l40 = np.array([dec_by_play[i][4][f"{obs_key}_shuf32"] for i in play_indices], dtype=np.float64).T  # (32, N)
    # Oracle score: true net improvement (+1 > 0 > -1)
    s_oracle = delta_pot.copy()

    # Exact pre-frozen binary trigger masks committed in Stage 2 (ZERO test-set threshold tuning!)
    m_frozen_l40_cal50 = np.array([bool(dec_by_play[i][4][f"{obs_key}_route_cal50"]) for i in play_indices], dtype=bool)
    m_frozen_l40_cov70 = np.array([bool(dec_by_play[i][4][f"{obs_key}_route_cov70_fail_or_abst"]) for i in play_indices], dtype=bool)
    m_frozen_l21_cal50 = np.array([bool(dec_by_play[i][1][f"{obs_key}_route_cal50"]) for i in play_indices], dtype=bool)
    ood_l40 = np.array([bool(dec_by_play[i][4][f"{obs_key}_ood_abstain"]) for i in play_indices], dtype=bool)

    routers = {
        "Router_NK_WBS_1d_L40": s_l40,
        "Router_NK_WBS_1d_L35": s_l35,
        "Router_NK_WBS_1d_L21": s_l21,
        "Router_Terminal_Conf": s_term,
        "Router_P0_Conf": s_p0,
        "Router_Oracle": s_oracle,
    }

    # 1. Always-on EBR ceiling summary & per-regime action summary
    always_on = _policy_metrics_from_mask(base_ok, ebr_ok, np.ones(n, dtype=bool))
    by_reg_action = {}
    for rg in sorted(set(regs)):
        rm = (regs == rg)
        by_reg_action[rg] = {
            "n_plays": int(np.sum(rm)),
            "base2_acc": round(float(np.mean(base_ok[rm])), 4),
            "ebr_acc": round(float(np.mean(ebr_ok[rm])), 4),
            "fixed": int(np.sum((base_ok[rm] == 0) & (ebr_ok[rm] == 1))),
            "regressed": int(np.sum((base_ok[rm] == 1) & (ebr_ok[rm] == 0))),
            "ood_l40_abst": round(float(np.mean(ood_l40[rm])), 4),
        }

    # 2. Pre-frozen operating points (`cal50` and `cov70`) vs EXACT matched-budget controls!
    def _eval_at_k(k_val: int, exact_w1d_mask: np.ndarray | None = None, run_em: bool = False, tag: str = "") -> dict[str, Any]:
        m_w40 = exact_w1d_mask if exact_w1d_mask is not None else _select_top_k(s_l40, k_val)
        k_use = int(np.sum(m_w40))
        res_pol = {}
        masks_pol = {}
        for rname, rsc in routers.items():
            mk = m_w40 if rname == "Router_NK_WBS_1d_L40" else _select_top_k(rsc, k_use)
            masks_pol[rname] = mk
            res_pol[rname] = _policy_metrics_from_mask(base_ok, ebr_ok, mk)
        res_pol["Router_FixedBudget_Random"] = _policy_metrics_expected_random(base_ok, ebr_ok, k_use)

        # 32 frozen shuffled-witness routers at exact matched budget k_use
        sh_gains_root = np.zeros((shuf_l40.shape[0], len(uniq_roots)), dtype=np.float64)
        sh_rates, sh_gpf = [], []
        for d in range(shuf_l40.shape[0]):
            ms = _select_top_k(shuf_l40[d], k_use)
            ms_m = _policy_metrics_from_mask(base_ok, ebr_ok, ms)
            sh_rates.append(ms_m["final_solve_rate"])
            sh_gpf.append(ms_m["solve_gain_per_extra_full_forward"] or 0.0)
            sh_gains_root[d] = _per_root_vec(np.where(ms, delta_pot, 0.0), r_idx)
        res_pol["Router_Shuffled32_L40"] = {
            "k_routed": k_use,
            "final_solve_rate_mean": round(float(np.mean(sh_rates)), 6),
            "final_solve_rate_p95": round(float(np.quantile(sh_rates, 0.95)), 6),
            "solve_gain_per_extra_full_forward_mean": round(float(np.mean(sh_gpf)), 6),
            "solve_gain_per_extra_full_forward_p95": round(float(np.quantile(sh_gpf, 0.95)), 6),
        }

        # Paired root bootstrap tests: W1d_L40 vs FixedBudget_Random, vs Terminal_Conf, vs P0_Conf, vs L21
        g_w40 = np.where(masks_pol["Router_NK_WBS_1d_L40"], delta_pot, 0.0)
        g_rnd = (float(k_use) / max(n, 1)) * delta_pot  # exact per-play expectation of uniform random routing!
        g_trm = np.where(masks_pol["Router_Terminal_Conf"], delta_pot, 0.0)
        g_p0 = np.where(masks_pol["Router_P0_Conf"], delta_pot, 0.0)
        g_l21 = np.where(masks_pol["Router_NK_WBS_1d_L21"], delta_pot, 0.0)

        tests = {
            "w1d_L40_vs_fixed_random": paired_root_control_test(g_w40, g_rnd, r_idx, k_use, n, rng),
            "w1d_L40_vs_terminal_conf": paired_root_control_test(g_w40, g_trm, r_idx, k_use, n, rng),
            "w1d_L40_vs_p0_conf": paired_root_control_test(g_w40, g_p0, r_idx, k_use, n, rng),
            "w1d_L40_vs_w1d_L21": paired_root_control_test(g_w40, g_l21, r_idx, k_use, n, rng),
        }

        em_out = {}
        if run_em and k_use > 0:
            r_w40 = _per_root_vec(g_w40, r_idx)
            r_rnd = _per_root_vec(g_rnd, r_idx)
            r_trm = _per_root_vec(g_trm, r_idx)
            r_shm = np.mean(sh_gains_root, axis=0)
            sh_centered = sh_gains_root - r_shm[None, :]
            for cname, r_base in [("vs_fixed_random", r_rnd), ("vs_terminal_conf", r_trm), ("vs_shuffled32", r_shm)]:
                cid_em = f"{cohort_id}__{tag}_{cname}"
                em_out[cid_em] = run_evalmath_preflight(
                    preflight_script, f"NK-SPIRAL-05/{cid_em}", unit_ids, r_w40 - r_base, sh_centered,
                    em_dir / f"{cid_em}_input.json", em_dir / f"{cid_em}_preflight.json", n_future=len(unit_ids),
                )
        return {"k_routed": k_use, "budget_frac": round(k_use / max(n, 1), 6), "policies": res_pol, "paired_tests": tests, "evalmath": em_out}

    frozen_ops = {
        "frozen_L40_cal50": _eval_at_k(int(np.sum(m_frozen_l40_cal50)), exact_w1d_mask=m_frozen_l40_cal50, run_em=True, tag="frozen_L40_cal50"),
        "frozen_L40_cov70_fail_or_abst": _eval_at_k(int(np.sum(m_frozen_l40_cov70)), exact_w1d_mask=m_frozen_l40_cov70, run_em=False, tag="frozen_L40_cov70"),
        "frozen_L21_cal50_reference": _policy_metrics_from_mask(base_ok, ebr_ok, m_frozen_l21_cal50),
    }

    # 3. Matched budget sweep b in [10%..100%]
    sweep = {}
    for bf in BUDGET_FRACS:
        k_b = int(round(bf * n))
        key = f"b_{int(round(bf * 100)):03d}"
        sweep[key] = _eval_at_k(k_b, exact_w1d_mask=None, run_em=(abs(bf - 0.35) < 1e-6), tag=f"budget_{int(round(bf * 100))}")

    return {
        "cohort_id": cohort_id,
        "witness_key": obs_key,
        "ebr_field": ebr_field,
        "n_plays": n,
        "n_roots": int(len(uniq_roots)),
        "always_on_ebr": always_on,
        "by_regime_action": by_reg_action,
        "frozen_operating_points": frozen_ops,
        "matched_budget_sweep": sweep,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--evalmath-preflight", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert "torch" not in sys.modules, "Control evaluator must remain pure CPU / zero torch!"
    sd = args.study_dir.resolve()
    em_dir = sd / "receipts/evalmath"
    em_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261231)

    loaded = verify_control_ledgers(sd)
    outcomes = loaded["outcomes"]
    dec_by_play = loaded["dec_by_play"]
    rr = loaded["run_receipt"]

    # 1. Native unguided loop3 fresh-root negative control (first 64 fresh plays = 16 roots across N1..N4)
    l3_rows = [o for o in outcomes if o["loop3_ok"] is not None]
    l3_b2 = np.array([int(o["base2_ok"]) for o in l3_rows], dtype=np.int64)
    l3_ok = np.array([int(o["loop3_ok"]) for o in l3_rows], dtype=np.int64)
    l3_fmt = np.array([int(bool(o["loop3_format_ok"])) for o in l3_rows], dtype=np.int64)
    l3_fix = int(np.sum((l3_b2 == 0) & (l3_ok == 1)))
    l3_reg = int(np.sum((l3_b2 == 1) & (l3_ok == 0)))
    loop3_neg_ctrl = {
        "n_plays": len(l3_rows),
        "n_roots": len({o["root_id"] for o in l3_rows}),
        "base2_solve_rate": round(float(np.mean(l3_b2)), 6),
        "loop3_solve_rate": round(float(np.mean(l3_ok)), 6),
        "loop3_format_ok_rate": round(float(np.mean(l3_fmt)), 6),
        "fixed_count": l3_fix,
        "regressed_count": l3_reg,
        "net_solved_gain": l3_fix - l3_reg,
        "solve_gain_per_extra_full_forward": round((l3_fix - l3_reg) / max(0.5 * len(l3_rows), 1.0), 6),
    }

    # 2. Evaluate primary in-distribution (64r) and unseen-regime OOD (60r) fresh control cohorts
    idx_n1n4 = [int(o["play_idx"]) for o in outcomes if o["split"] == "fresh_ctrl_n1n4_64r"]
    idx_n4_60 = [int(o["play_idx"]) for o in outcomes if o["regime"] == "N4_independent_prose"]

    cohorts = {
        "fresh_ctrl_N1N4_64r": evaluate_control_cohort(
            "fresh_ctrl_N1N4_64r", idx_n1n4, "all", "ebr_all_ok", outcomes, dec_by_play, args.evalmath_preflight, em_dir, rng
        ),
        "fresh_ctrl_N4_ood_60r": evaluate_control_cohort(
            "fresh_ctrl_N4_ood_60r", idx_n4_60, "n13", "ebr_ood_ok", outcomes, dec_by_play, args.evalmath_preflight, em_dir, rng
        ),
    }

    em_total, em_ready = 0, 0
    for c in cohorts.values():
        for em in c["frozen_operating_points"]["frozen_L40_cal50"]["evalmath"].values():
            em_total += 1; em_ready += int(em["statistical_gate_ready_for_review"])
        for em in c["matched_budget_sweep"]["b_035"]["evalmath"].values():
            em_total += 1; em_ready += int(em["statistical_gate_ready_for_review"])

    doc = {
        "schema": "NK-SPIRAL-05-CONTROL-EVALUATION/v1",
        "experiment_id": "NK-SPIRAL-05-SELECTIVE-EBR-LOOP-CONTROL-FRESH-NANBEIGE",
        "evaluator_cpu_only": True,
        "torch_imported_in_evaluator": ("torch" in sys.modules),
        "discrete_gpu_vram_mib": rr["discrete_gpu_vram_mib"],
        "cuda_initialized_in_npu_run": rr["cuda_initialized"],
        "eval_seconds": round(time.perf_counter() - t0, 3),
        "causality_verification": loaded["causality_verification"],
        "disjointness_audit": rr["disjointness_audit"],
        "sealed_reserve_firewall": rr["sealed_reserve_firewall"],
        "live_selective_batch_benchmark": rr["live_selective_batch_benchmark"],
        "native_loop3_negative_control": loop3_neg_ctrl,
        "evalmath_summary": {
            "evalmath_preflight_blob_sha1": EXPECTED_EVALMATH_BLOB_SHA1,
            "statistical_gate_ready_for_review": em_ready,
            "confirmation_authorized_count": 0,
            "total": em_total,
        },
        "cohorts": cohorts,
    }
    txt = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    assert_no_local_paths(txt, "nk_spiral_05_control_evaluation.json")
    (sd / "receipts/nk_spiral_05_control_evaluation.json").write_text(txt, encoding="utf-8", newline="\n")
    print(f"[NK-SPIRAL-05 CONTROL EVAL OK] EvalMath_ready={em_ready}/{em_total} | causal=432/432 | wall={doc['eval_seconds']}s")


if __name__ == "__main__":
    main()
