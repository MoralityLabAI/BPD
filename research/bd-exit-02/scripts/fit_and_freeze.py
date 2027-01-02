#!/usr/bin/env python3
"""BD-EXIT-02 Phase B: Fit Policies on `train`, Calibrate on `cal`, Freeze BEFORE `test` (0 MiB GPU!).

For each `(arm, schedule)` cell (`30m_q2_ord`, `30m_q1_ord` x `typed`, `native_prefix`):
  1. Fit linear tuned-lens readout heads strictly on `train` (grouped by schema arity 2/5/9).
  2. Fit `tuned_margin` (5 features) and `jvp_flux_6` (6 features) L2-logistic models strictly on `train`
     predicting exact match to full-depth 44v AND correctness (`correct_match`).
  3. Calibrate strictly on `cal` for 3 target operating points:
       - `save_12v` (target 32v = 12v saved, #487's headline point)
       - `save_11v` (target 33v = 11v saved, #488's ~33v point)
       - `ni_2pp`   (maximum cal savings with cal_acc >= full - 0.02 & worst_fam >= -0.05)
     Across ALL 3 adaptive controllers:
       - `tuned_margin`
       - `jvp_flux_6`
       - `margin_sel_jvp` (cheap margin gate; recomputes 4-block cache + runs JVP ONLY in uncertain band `(tau_lo, tau_hi)`!)
  4. Write SHA-256-locked frozen policy JSONs to `frozen_policies/frozen_{arm}_{schedule}.json`!
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_02.controllers import (  # noqa: E402
    JVP6_FEAT_NAMES,
    MARGIN_FEAT_NAMES,
    build_margin_features_sequence,
    eval_logistic_score,
    fit_standardized_logistic_cv,
    fit_tuned_lens_heads_per_step,
    json_sha256,
)
from bd_exit_02.flops import (  # noqa: E402
    macs_cand_lm_head,
    macs_full_order,
    macs_tuned_lens_probe,
    stage_macs_cache_capture_overhead,
    stage_macs_full_seq,
    stage_macs_jvp_fd6,
)
from bd_exit_02.schedules import get_ladder, get_physical_order  # noqa: E402


def _load_split(cache_dir: Path, arm: str, st: str, sp: str) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    d = dict(np.load(cache_dir / f"{arm}_{st}_{sp}.npz"))
    meta = json.loads((cache_dir / f"{arm}_{sp}_meta.json").read_text(encoding="utf-8"))["plays"]
    return d, meta


def _sim_cal_controller(
    meta: list[dict[str, Any]],
    data: dict[str, np.ndarray],
    ladder: list[dict[str, Any]],
    order: tuple[int, ...],
    m_scores: np.ndarray,
    j_scores: np.ndarray,
    mode: str,
    params: dict[str, float],
) -> dict[str, Any]:
    """Exact online-cost simulation on `cal` (charges cache recompute + JVP when triggered!)."""
    n_p = len(meta)
    n_dec = len(ladder) - 1
    accs = []
    visits = []
    macs = []
    full_macs = []
    jvp_fires = 0
    checks = 0
    early_exits = 0

    for i, mp in enumerate(meta):
        S = int(mp["seq_len"])
        nc = int(mp["n_cands"])
        fm = macs_full_order(order, S, nc)
        full_macs.append(fm)

        k_exit = n_dec
        extra_v = 0.0
        extra_m = 0
        for s in range(n_dec):
            checks += 1
            d = ladder[s]
            sk = int(d["stage_k"])
            st_phys = order[4 + 4 * sk : 8 + 4 * sk]
            if mode == "tuned_margin":
                extra_m += macs_tuned_lens_probe(nc)
                if m_scores[i, s] >= params["tau_m"]:
                    k_exit = s
                    break
            elif mode == "jvp_flux_6":
                # Always caches prefix + runs 6-dir FD / 3-dir fwAD JVP at every checked decision step!
                extra_m += stage_macs_cache_capture_overhead(st_phys, S) + stage_macs_jvp_fd6(st_phys, S) + macs_cand_lm_head(nc)
                extra_v += 6.0 * (4.0 / max(1, S))
                jvp_fires += 1
                if j_scores[i, s] >= params["tau_j"]:
                    k_exit = s
                    break
            elif mode == "margin_sel_jvp":
                extra_m += macs_tuned_lens_probe(nc)
                ms = float(m_scores[i, s])
                if ms >= params["tau_hi"]:
                    k_exit = s
                    break
                if ms <= params["tau_lo"]:
                    continue
                # Uncertain band: recompute 4-block stage with cache + run 3-dir JVP!
                extra_m += stage_macs_full_seq(st_phys, S) + stage_macs_cache_capture_overhead(st_phys, S) + stage_macs_jvp_fd6(st_phys, S) + macs_cand_lm_head(nc)
                extra_v += 4.0 + 6.0 * (4.0 / max(1, S))
                jvp_fires += 1
                if j_scores[i, s] >= params["tau_j"]:
                    k_exit = s
                    break
            else:
                raise ValueError(mode)

        if k_exit < n_dec:
            early_exits += 1
        d_ex = ladder[k_exit]
        run_order = order[: d_ex["visit"] + 1] + tuple(d_ex["tail"])
        tot_v = len(run_order) + extra_v
        tot_m = macs_full_order(run_order, S, nc) + extra_m
        accs.append(int(data["correct_exit"][i, k_exit]))
        visits.append(tot_v)
        macs.append(tot_m)

    full_acc = float(np.mean(data["correct_exit"][:, -1]))
    fams = sorted({mp["family"] for mp in meta})
    worst_d = 0.0
    for f in fams:
        idx = [i for i, mp in enumerate(meta) if mp["family"] == f]
        worst_d = min(worst_d, float(np.mean([accs[i] for i in idx]) - np.mean([int(data["correct_exit"][i, -1]) for i in idx])))

    mean_m = float(np.mean(macs))
    mean_fm = float(np.mean(full_macs))
    return {
        "acc": float(np.mean(accs)),
        "full_acc": full_acc,
        "delta_acc": float(np.mean(accs) - full_acc),
        "worst_fam_delta": worst_d,
        "mean_eff_visits": float(np.mean(visits)),
        "flop_savings_frac": (mean_fm - mean_m) / mean_fm,
        "jvp_trigger_rate": jvp_fires / max(1, checks),
        "early_exit_rate": early_exits / max(1, n_p),
    }


def _fit_and_freeze_cell(cache_dir: Path, arm: str, st: str, out_dir: Path) -> dict[str, Any]:
    ladder = get_ladder(arm, st)
    order = get_physical_order(arm)
    n_steps = len(ladder)
    n_dec = n_steps - 1

    tr, tr_meta = _load_split(cache_dir, arm, st, "train")
    ca, ca_meta = _load_split(cache_dir, arm, st, "cal")

    # Sanity check zero root overlap
    assert {m["root_id"] for m in tr_meta}.isdisjoint({m["root_id"] for m in ca_meta})

    # 1. Fit train-only tuned-lens heads per step (grouped by schema arity: 2 vs 5 vs 9)
    heads = fit_tuned_lens_heads_per_step(tr["h_last_dec"], tr["gt_idx"], tr["n_cands"], reg_multiclass=100.0)

    # 2. Build margin & JVP6 feature tensors strictly causally
    tr_m = np.stack([build_margin_features_sequence(heads, tr["h_last_dec"][i], int(tr["n_cands"][i])) for i in range(len(tr_meta))])
    ca_m = np.stack([build_margin_features_sequence(heads, ca["h_last_dec"][i], int(ca["n_cands"][i])) for i in range(len(ca_meta))])
    tr_j = tr["jvp6"].astype(np.float64)
    ca_j = ca["jvp6"].astype(np.float64)

    # Target: exact task preservation AND correctness (`pred_exit(s) == pred_exit(full) & correct`)
    y_full_tr = tr["pred_exit"][:, -1:]
    y_target_tr = ((tr["pred_exit"][:, :n_dec] == y_full_tr) & (tr["correct_exit"][:, :n_dec] == 1)).astype(np.int64)
    root_ids_flat = [tr_meta[i]["root_id"] for i in range(len(tr_meta)) for _ in range(n_dec)]

    m_model = fit_standardized_logistic_cv(tr_m[:, :n_dec, :].reshape(-1, 5), y_target_tr.ravel(), root_ids_flat, MARGIN_FEAT_NAMES)
    j_model = fit_standardized_logistic_cv(tr_j[:, :n_dec, :].reshape(-1, 6), y_target_tr.ravel(), root_ids_flat, JVP6_FEAT_NAMES)

    ca_ms = eval_logistic_score(m_model, ca_m[:, :n_dec, :].reshape(-1, 5)).reshape(len(ca_meta), n_dec)
    ca_js = eval_logistic_score(j_model, ca_j[:, :n_dec, :].reshape(-1, 6)).reshape(len(ca_meta), n_dec)

    # 3. Calibrate operating points strictly on `cal`: `save_12v` (32v), `save_11v` (33v), `ni_2pp`
    op_points: dict[str, Any] = {}
    m_grid = sorted(set(np.quantile(ca_ms.ravel(), np.linspace(0.0, 1.0, 51)).tolist() + [-0.01, 1.01]))
    j_grid = sorted(set(np.quantile(ca_js.ravel(), np.linspace(0.0, 1.0, 51)).tolist() + [-0.01, 1.01]))

    for mode, grid, pkey in (("tuned_margin", m_grid, "tau_m"), ("jvp_flux_6", j_grid, "tau_j")):
        op_points[mode] = {}
        evals = [(t, _sim_cal_controller(ca_meta, ca, ladder, order, ca_ms, ca_js, mode, {pkey: float(t)})) for t in grid]
        for op_name, tgt_v in (("save_12v", 32.0), ("save_11v", 33.0)):
            best_t, best_r = min(evals, key=lambda pr: (abs(pr[1]["mean_eff_visits"] - tgt_v), -pr[1]["acc"]))
            op_points[mode][op_name] = {"params": {pkey: round(float(best_t), 6)}, "cal_metrics": {k: round(v, 5) for k, v in best_r.items()}}
        # ni_2pp: max flop savings with cal delta_acc >= -0.02 and worst_fam_delta >= -0.05 and non-trivial
        feas = [pr for pr in evals if pr[1]["delta_acc"] >= -0.02 and pr[1]["worst_fam_delta"] >= -0.05 and pr[1]["early_exit_rate"] >= 0.05]
        if feas:
            bt, br = max(feas, key=lambda pr: (pr[1]["flop_savings_frac"], pr[1]["acc"]))
        else:
            bt, br = max(evals, key=lambda pr: (pr[1]["delta_acc"], pr[1]["flop_savings_frac"]))
        op_points[mode]["ni_2pp"] = {"params": {pkey: round(float(bt), 6)}, "cal_metrics": {k: round(v, 5) for k, v in br.items()}}

    # Selective JVP uncertain-band gate: search compact grid of (tau_lo, tau_hi, tau_j) strictly on `cal`!
    # Include conservative upper bounds (0.95, 1.01) so the selector is allowed to abstain from early exits
    # on schedules where early exits collapse accuracy (e.g., native_prefix).
    lo_qs = np.quantile(ca_ms.ravel(), [0.15, 0.40, 0.65, 0.85])
    hi_qs = np.concatenate([np.quantile(ca_ms.ravel(), [0.55, 0.80, 0.95]), np.array([1.01])])
    tj_qs = np.concatenate([np.quantile(ca_js.ravel(), [0.35, 0.60, 0.85]), np.array([1.01])])
    sel_evals = []
    for tl in sorted(set(float(x) for x in lo_qs)):
        for th in sorted(set(float(x) for x in hi_qs)):
            if th <= tl + 1e-4:
                continue
            for tj in sorted(set(float(x) for x in tj_qs)):
                pr = {"tau_lo": round(tl, 6), "tau_hi": round(th, 6), "tau_j": round(tj, 6)}
                rm = _sim_cal_controller(ca_meta, ca, ladder, order, ca_ms, ca_js, "margin_sel_jvp", pr)
                sel_evals.append((pr, rm))

    op_points["margin_sel_jvp"] = {}
    for op_name, tgt_v in (("save_12v", 32.0), ("save_11v", 33.0)):
        bp, br = min(sel_evals, key=lambda pr: (abs(pr[1]["mean_eff_visits"] - tgt_v), -pr[1]["acc"]))
        op_points["margin_sel_jvp"][op_name] = {"params": bp, "cal_metrics": {k: round(v, 5) for k, v in br.items()}}
    feas_s = [pr for pr in sel_evals if pr[1]["delta_acc"] >= -0.02 and pr[1]["worst_fam_delta"] >= -0.05 and pr[1]["early_exit_rate"] >= 0.05]
    if feas_s:
        bp, br = max(feas_s, key=lambda pr: (pr[1]["flop_savings_frac"], pr[1]["acc"]))
    else:
        bp, br = max(sel_evals, key=lambda pr: (pr[1]["delta_acc"], pr[1]["flop_savings_frac"]))
    op_points["margin_sel_jvp"]["ni_2pp"] = {"params": bp, "cal_metrics": {k: round(v, 5) for k, v in br.items()}}

    bundle = {
        "schema": "bd-exit-02-frozen-policy-v1",
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "arm_name": arm,
        "schedule_type": st,
        "n_train_plays": len(tr_meta),
        "n_cal_plays": len(ca_meta),
        "train_full_acc": round(float(np.mean(tr["correct_exit"][:, -1])), 5),
        "cal_full_acc": round(float(np.mean(ca["correct_exit"][:, -1])), 5),
        "tuned_lens_heads": heads,
        "margin_model": m_model,
        "jvp6_model": j_model,
        "operating_points": op_points,
    }
    bundle["bundle_sha256"] = json_sha256(bundle)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"frozen_{arm}_{st}.json"
    out_p.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[Freeze] {out_p.name} sha={bundle['bundle_sha256'][:16]} | "
        f"cal_full={bundle['cal_full_acc']*100:.1f}% | "
        f"ni2pp_margin={op_points['tuned_margin']['ni_2pp']['cal_metrics']['flop_savings_frac']*100:.1f}% "
        f"ni2pp_jvp6={op_points['jvp_flux_6']['ni_2pp']['cal_metrics']['flop_savings_frac']*100:.1f}% "
        f"ni2pp_sel={op_points['margin_sel_jvp']['ni_2pp']['cal_metrics']['flop_savings_frac']*100:.1f}%",
        flush=True,
    )
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "frozen_policies")
    args = ap.parse_args()

    for arm in ("30m_q2_ord", "30m_q1_ord"):
        for st in ("typed", "native_prefix"):
            _fit_and_freeze_cell(args.cache_dir, arm, st, args.out_dir)


if __name__ == "__main__":
    main()
