#!/usr/bin/env python3
"""BD-EXIT-01 Full Pipeline: Extract Trajectories -> Fit Train-Only Policies -> Freeze -> Single-Shot Test Evaluation.

Strict custody phases (all receipts & frozen policy digests written to disk):
  1. `extract`: extract exact BF16-weight / FP32-compute per-exit trajectories + exact causal `forward_ad` JVP
     for `train`, `cal`, and `test` across `30m_q2_ord` (and `30m_q1_ord`) using ONLY competent preregistered families.
  2. `fit_and_freeze`: fit ALL scalers, L2-logistic exit models, reg_lambda group-CV, and stationary quantiles
     STRICTLY on `train`; calibrate matched-budget thresholds STRICTLY on `cal`. Write frozen policy JSONs + SHA-256
     digests BEFORE reading `test`.
  3. `eval_test`: single-shot evaluation on untouched disjoint-root `test` across ALL equal-compute comparators:
       - Fixed depths `k=0..7` + exact adjacent fixed-depth mixture
       - Random exits (100 seeds, matched expected visits)
       - Ordinary recurrent convergence (`disp_rel <= tau`)
       - Margin-only (`lens_cand_margin >= tau` AND full 7-feature `margin_only` logistic)
       - Single-signal & Leave-One-Out ablations (`jvp_only`, `displacement_only`, `energy_only`, `geom_no_margin`,
         `full_no_jvp`, `full_no_disp`, `full_no_energy`, `full_no_depth`, `full_all`, `full_all_selfsup`)
     Computes AURC, exact task preservation Δ vs `t_max` (McNemar + 2,000-rep root-cluster bootstrap 95% CIs),
     worst-family regression, saved visits (raw + MAC-adjusted sparse JVP + naive full-seq JVP),
     anti-triviality gate check, and Astra 04-07 false-convergence audit!
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_native.cohorts import build_native_cohorts  # noqa: E402
from bd_exit_native.policy import (  # noqa: E402
    FEATURE_SETS,
    MAX_VISITS,
    NUM_EXITS,
    TOTAL_VISITS_BY_K,
    audit_false_convergence,
    build_feature_matrix,
    calibrate_threshold_for_budget,
    compute_aurc_from_curve,
    evaluate_fixed_depth_mixture,
    evaluate_random_exit_baseline,
    fit_l2_logistic,
    paired_root_bootstrap_and_mcnemar,
    policy_digest,
    predict_l2_logistic,
    select_reg_lambda_group_cv,
    simulate_threshold_policy,
)
from bd_exit_native.runner import TrainedGimmeRunner  # noqa: E402


def _save_gz_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"), sort_keys=True)


def _load_gz_json(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _score_matrix_from_model(plays: list[dict[str, Any]], model: dict[str, Any]) -> np.ndarray:
    fnames = model["feature_names"]
    X, _, _ = build_feature_matrix(plays, fnames, exit_indices=range(NUM_EXITS - 1), target_mode="match_full")
    p = predict_l2_logistic(model, X)
    return p.reshape(len(plays), NUM_EXITS - 1)


def _scalar_feature_matrix(plays: list[dict[str, Any]], fname: str) -> np.ndarray:
    return np.array(
        [[float(p["exits"][k]["features"][fname]) for k in range(NUM_EXITS - 1)] for p in plays],
        dtype=np.float64,
    )


def extract_arm_trajectories(
    arm_name: str,
    model_dir: Path,
    tok: Any,
    digit_id: dict[str, int],
    cohorts: dict[str, Any],
    out_dir: Path,
    device: str,
) -> Path:
    out_p = out_dir / f"trajectories_{arm_name}.json.gz"
    if out_p.is_file():
        print(f"[Extract] Reusing existing {out_p}", flush=True)
        return out_p

    t0 = time.perf_counter()
    runner = TrainedGimmeRunner(arm_name, model_dir, device=device, weight_dtype="bf16")
    print(f"[Extract] Loaded {arm_name} (sha={runner.weights_sha256_before[:16]}) on {runner.device}", flush=True)

    payload: dict[str, Any] = {
        "schema": "bd-exit-01-native-trajectories-v1",
        "arm_name": arm_name,
        "weights_sha256_before": runner.weights_sha256_before,
        "cohort_manifest": cohorts["manifest"],
        "splits": {},
    }
    for sp in ("train", "cal", "test"):
        sp_plays = cohorts["splits"][sp]["plays"]
        recs = []
        ts = time.perf_counter()
        for i, p in enumerate(sp_plays):
            cands = [digit_id[s] for s in p["cand_ids_str"]]
            gold_idx = p["cand_ids_str"].index(p["gold_cand_str"])
            ids = tok(p["decision_prefix"], return_tensors="pt", add_special_tokens=False)["input_ids"]
            tr = runner.extract_play_trajectory(ids, cands)
            for ex in tr["exits"]:
                ex["pred_c8_correct"] = int(ex["pred_c8_idx"] == gold_idx)
                ex["lens_correct"] = int(ex["lens_pred_idx"] == gold_idx)
            recs.append({
                "play_id": p["play_id"],
                "root_id": p["root_id"],
                "split": sp,
                "task_family": p["task_family"],
                "variant": p["variant"],
                "answer_class": p["answer_class"],
                "is_preserve_edit": bool(p["is_preserve_edit"]),
                "is_false_conv_stress": bool(p["is_false_conv_stress"]),
                "gold_cand_idx": int(gold_idx),
                "seq_len": int(tr["seq_len"]),
                "exits": tr["exits"],
            })
            if (i + 1) % 64 == 0 or (i + 1) == len(sp_plays):
                print(f"  [{arm_name}/{sp}] {i+1}/{len(sp_plays)} ({time.perf_counter()-ts:.1f}s)", flush=True)
        payload["splits"][sp] = recs

    payload["weights_sha256_after"] = runner.verify_weights_unchanged()
    payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
    runner.close()
    _save_gz_json(out_p, payload)
    print(f"[Extract] Saved {out_p} ({out_p.stat().st_size/1e6:.2f} MB) in {payload['elapsed_s']}s", flush=True)
    return out_p


def fit_freeze_and_eval_arm(
    arm_name: str,
    traj_path: Path,
    policies_dir: Path,
    receipts_dir: Path,
    budget_targets: list[float],
    jvp_sparse_cost_override: float | None = None,
) -> dict[str, Any]:
    data = _load_gz_json(traj_path)
    train_plays = data["splits"]["train"]
    cal_plays = data["splits"]["cal"]
    test_plays = data["splits"]["test"]

    # Verify zero root overlap across train / cal / test
    r_tr = {p["root_id"] for p in train_plays}
    r_ca = {p["root_id"] for p in cal_plays}
    r_te = {p["root_id"] for p in test_plays}
    assert r_tr.isdisjoint(r_ca) and r_tr.isdisjoint(r_te) and r_ca.isdisjoint(r_te), "Root leakage detected!"

    mean_seq_len = float(np.mean([p["seq_len"] for p in train_plays]))
    # Empirical MAC-based probe overheads (computed strictly from train sequence lengths!)
    sparse_jvp_cost = float(jvp_sparse_cost_override) if jvp_sparse_cost_override is not None else round(4.0 * (2.0 / mean_seq_len), 5)
    naive_jvp_cost = 4.0
    block_macs_per_tok = 4 * 1024 * 1024 + 3 * 1024 * 3584 + 12 * 1024 * 1024
    vocab_lens_cost = round((1024 * 248320) / (block_macs_per_tok * mean_seq_len), 5)

    print(
        f"[Policy/{arm_name}] train={len(train_plays)} cal={len(cal_plays)} test={len(test_plays)} "
        f"mean_seq_len={mean_seq_len:.1f} sparse_jvp_cost={sparse_jvp_cost:.4f}v vocab_lens_cost={vocab_lens_cost:.4f}v",
        flush=True,
    )

    # --- STEP 1: FIT ALL MODELS STRICTLY ON `train`, CALIBRATE ON `cal`, FREEZE BEFORE `test` ---
    frozen_bundle: dict[str, Any] = {
        "schema": "bd-exit-01-frozen-policies-v1",
        "arm_name": arm_name,
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "weights_sha256": data["weights_sha256_before"],
        "cohort_manifest_train_sha256": data["cohort_manifest"]["splits"]["train"]["sha256"],
        "cohort_manifest_cal_sha256": data["cohort_manifest"]["splits"]["cal"]["sha256"],
        "probe_cost_accounting": {
            "mean_train_seq_len": round(mean_seq_len, 2),
            "sparse_jvp_visits_per_stage": sparse_jvp_cost,
            "naive_full_jvp_visits_per_stage": naive_jvp_cost,
            "vocab_lens_visits_per_exit": vocab_lens_cost,
        },
        "models": {},
        "calibrated_thresholds": {},
    }

    # Learned logistic policies (primary target: correct_match; secondary self-supervised: match_full)
    model_specs: list[tuple[str, tuple[str, ...], str]] = [
        (name, feats, "correct_match") for name, feats in FEATURE_SETS.items()
    ] + [
        ("full_all_selfsup", FEATURE_SETS["full_all"], "match_full"),
        ("full_no_jvp_selfsup", FEATURE_SETS["full_no_jvp"], "match_full"),
    ]

    cal_scores_map: dict[str, np.ndarray] = {}
    for mname, fnames, tmode in model_specs:
        lam = select_reg_lambda_group_cv(train_plays, fnames, target_mode=tmode)
        X_tr, y_tr, _ = build_feature_matrix(train_plays, fnames, exit_indices=range(NUM_EXITS - 1), target_mode=tmode)
        mdl = fit_l2_logistic(X_tr, y_tr, fnames, reg_lambda=lam)
        mdl["target_mode"] = tmode
        frozen_bundle["models"][mname] = mdl
        cal_scores_map[mname] = _score_matrix_from_model(cal_plays, mdl)

    # Scalar baselines (zero training!)
    scalar_specs = [
        ("margin_scalar", "lens_cand_margin", "ge", 0.0, vocab_lens_cost),
        ("ord_conv_disp", "disp_rel", "le", 0.0, 0.0),
        ("jvp_resid_scalar", "jvp_transport_resid", "le", sparse_jvp_cost, 0.0),
        ("energy_kin_scalar", "energy_kinetic", "le", 0.0, 0.0),
    ]
    for sname, fname, direc, sp_c, ln_c in scalar_specs:
        cal_scores_map[sname] = _scalar_feature_matrix(cal_plays, fname)

    # Calibrate thresholds strictly on `cal` for each budget target
    def _costs_for(name: str) -> tuple[float, float, float, str, int]:
        if name == "margin_scalar":
            return (0.0, 0.0, vocab_lens_cost, "ge", 0)
        if name == "ord_conv_disp":
            return (0.0, 0.0, 0.0, "le", 0)
        if name == "jvp_resid_scalar":
            return (sparse_jvp_cost, naive_jvp_cost, 0.0, "le", 1)
        if name == "energy_kin_scalar":
            return (0.0, 0.0, 0.0, "le", 0)
        fnames = frozen_bundle["models"][name]["feature_names"]
        uses_jvp = any(fn.startswith("jvp_") for fn in fnames)
        uses_lens = any(fn.startswith("lens_") for fn in fnames)
        return (
            sparse_jvp_cost if uses_jvp else 0.0,
            naive_jvp_cost if uses_jvp else 0.0,
            vocab_lens_cost if uses_lens else 0.0,
            "ge",
            0,
        )

    all_policy_names = [s[0] for s in scalar_specs] + [m[0] for m in model_specs]
    for pname in all_policy_names:
        sp_c, _nv_c, ln_c, direc, min_k = _costs_for(pname)
        frozen_bundle["calibrated_thresholds"][pname] = {}
        for b in budget_targets:
            thr = calibrate_threshold_for_budget(
                cal_plays,
                cal_scores_map[pname],
                target_mean_visits=b,
                direction=direc,
                min_exit_k=min_k,
                probe_cost_per_exit_sparse=sp_c,
                lens_cost_per_exit_vocab=ln_c,
            )
            frozen_bundle["calibrated_thresholds"][pname][f"{b:.1f}"] = round(thr, 6)

    bundle_sha = policy_digest(frozen_bundle)
    frozen_bundle["bundle_sha256"] = bundle_sha
    policies_dir.mkdir(parents=True, exist_ok=True)
    frozen_p = policies_dir / f"frozen_policy_{arm_name}.json"
    frozen_p.write_text(json.dumps(frozen_bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[Freeze/{arm_name}] Frozen policy -> {frozen_p.name} (sha={bundle_sha[:16]})", flush=True)

    # --- STEP 2: SINGLE-SHOT EVALUATION ON UNTOUCHED DISJOINT-ROOT `test` ---
    test_scores_map: dict[str, np.ndarray] = {}
    for mname, _, _ in model_specs:
        test_scores_map[mname] = _score_matrix_from_model(test_plays, frozen_bundle["models"][mname])
    for sname, fname, _, _, _ in scalar_specs:
        test_scores_map[sname] = _scalar_feature_matrix(test_plays, fname)

    # Fixed-depth ladder on `test`
    fixed_depths = []
    full_per_play = []
    for i, p in enumerate(test_plays):
        exf = p["exits"][NUM_EXITS - 1]
        full_per_play.append({
            "play_id": p["play_id"],
            "root_id": p["root_id"],
            "task_family": p["task_family"],
            "correct": int(exf["pred_c8_correct"]),
        })
    for k in range(NUM_EXITS):
        accs_k = [int(p["exits"][k]["pred_c8_correct"]) for p in test_plays]
        fams = sorted({p["task_family"] for p in test_plays})
        by_f = {
            f: round(float(np.mean([int(p["exits"][k]["pred_c8_correct"]) for p in test_plays if p["task_family"] == f])), 5)
            for f in fams
        }
        fixed_depths.append({
            "k": k,
            "visits": TOTAL_VISITS_BY_K[k],
            "saved_frac": round((MAX_VISITS - TOTAL_VISITS_BY_K[k]) / float(MAX_VISITS), 5),
            "acc": round(float(np.mean(accs_k)), 5),
            "by_family": by_f,
        })

    # Full Risk-Coverage / AURC sweep for EVERY policy (on `test` — pure threshold sweep over frozen model!)
    aurc_table: dict[str, Any] = {}
    curves_compact: dict[str, list[dict[str, Any]]] = {}
    for pname in all_policy_names:
        sp_c, nv_c, ln_c, direc, min_k = _costs_for(pname)
        sc = test_scores_map[pname]
        qs = np.linspace(0.0, 1.0, 41)
        thrs = np.unique(np.quantile(sc[:, min_k:].ravel(), qs))
        lo, hi = float(sc[:, min_k:].min()) - 1e-4, float(sc[:, min_k:].max()) + 1e-4
        grid = np.concatenate([[lo], thrs, [hi]])
        pts = []
        for thr in grid:
            r = simulate_threshold_policy(
                test_plays,
                sc,
                float(thr),
                direction=direc,
                min_exit_k=min_k,
                probe_cost_per_exit_sparse=sp_c,
                probe_cost_per_exit_naive=nv_c,
                lens_cost_per_exit_vocab=ln_c,
            )
            pts.append({
                "threshold": round(float(thr), 6),
                "mean_eff_visits_sparse": r["mean_eff_visits_sparse"],
                "mean_eff_visits_naive": r["mean_eff_visits_naive"],
                "acc": r["acc"],
                "risk": round(1.0 - r["acc"], 5),
                "match_full_rate": r["match_full_rate"],
                "worst_family_regression": r["worst_family_regression"],
                "is_nontrivial": r["nontriviality"]["is_nontrivial"],
            })
        aurc_table[pname] = round(compute_aurc_from_curve(pts), 5)
        curves_compact[pname] = pts

    # Calibrated budget-ladder evaluations on `test` (strictly using `cal`-frozen thresholds!)
    budget_results: dict[str, Any] = {}
    for b in budget_targets:
        bkey = f"{b:.1f}"
        row: dict[str, Any] = {"target_visits_cal": b, "policies": {}}
        raw_pp: dict[str, list[dict[str, Any]]] = {}
        for pname in all_policy_names:
            sp_c, nv_c, ln_c, direc, min_k = _costs_for(pname)
            thr = float(frozen_bundle["calibrated_thresholds"][pname][bkey])
            r = simulate_threshold_policy(
                test_plays,
                test_scores_map[pname],
                thr,
                direction=direc,
                min_exit_k=min_k,
                probe_cost_per_exit_sparse=sp_c,
                probe_cost_per_exit_naive=nv_c,
                lens_cost_per_exit_vocab=ln_c,
            )
            pp = r.pop("per_play")
            raw_pp[pname] = pp
            r["vs_full_depth"] = paired_root_bootstrap_and_mcnemar(pp, full_per_play, n_boot=2000)
            row["policies"][pname] = r

        # Exact equal-compute comparisons anchored to `full_all`'s REALIZED sparse effective visits on `test`!
        v_anchor = row["policies"]["full_all"]["mean_eff_visits_sparse"]
        row["equal_compute_anchor_visits"] = v_anchor
        row["fixed_depth_mixture_at_anchor"] = evaluate_fixed_depth_mixture(test_plays, v_anchor)
        row["random_exit_at_anchor"] = evaluate_random_exit_baseline(test_plays, v_anchor, n_seeds=100)
        row["full_all_vs_ord_conv_disp"] = paired_root_bootstrap_and_mcnemar(
            raw_pp["full_all"], raw_pp["ord_conv_disp"], n_boot=2000
        )
        row["full_all_vs_margin_scalar"] = paired_root_bootstrap_and_mcnemar(
            raw_pp["full_all"], raw_pp["margin_scalar"], n_boot=2000
        )
        row["full_all_vs_full_no_jvp"] = paired_root_bootstrap_and_mcnemar(
            raw_pp["full_all"], raw_pp["full_no_jvp"], n_boot=2000
        )
        row["full_all_vs_margin_only"] = paired_root_bootstrap_and_mcnemar(
            raw_pp["full_all"], raw_pp["margin_only"], n_boot=2000
        )
        # Re-calibrate scalar baselines directly on `cal` matching `full_all` anchor? NO — keep `cal`-frozen!
        # Also include an oracle-free post-hoc *curve-matched* fixed-depth mixture & random exit at EACH comparator's budget:
        for cmp_name in ("margin_scalar", "ord_conv_disp", "margin_only", "full_no_jvp", "full_all", "full_all_selfsup"):
            vc = row["policies"][cmp_name]["mean_eff_visits_sparse"]
            row["policies"][cmp_name]["fixed_mix_at_own_budget"] = evaluate_fixed_depth_mixture(test_plays, vc)
            row["policies"][cmp_name]["random_exit_at_own_budget"] = evaluate_random_exit_baseline(test_plays, vc, n_seeds=100)
        budget_results[bkey] = row

    # Equal-compute exact-matched test summary: interpolate each policy's risk-coverage curve at exact B ∈ {24, 28, 32, 36}
    matched_curve_table: dict[str, dict[str, float]] = {}
    for pname in all_policy_names:
        pts = sorted(curves_compact[pname], key=lambda x: x["mean_eff_visits_sparse"])
        xs = np.array([x["mean_eff_visits_sparse"] for x in pts])
        ys = np.array([x["acc"] for x in pts])
        matched_curve_table[pname] = {}
        for bt in (24.0, 28.0, 32.0, 36.0, 40.0):
            if xs[0] <= bt <= xs[-1]:
                matched_curve_table[pname][f"{bt:.0f}"] = round(float(np.interp(bt, xs, ys)), 5)
            else:
                matched_curve_table[pname][f"{bt:.0f}"] = round(float(ys[0] if bt < xs[0] else ys[-1]), 5)

    # Astra 04-07 False-Convergence Failure Audit on untouched `test`
    fc_audit = audit_false_convergence(train_plays, test_plays, test_scores_map["full_all"])

    # Also compute per-exit accuracy by family on `test`
    test_fam_depth = {}
    for fam in sorted({p["task_family"] for p in test_plays}):
        fp = [p for p in test_plays if p["task_family"] == fam]
        by_root: dict[str, dict[str, int]] = {}
        for p in fp:
            by_root.setdefault(p["root_id"], {})[p["variant"]] = int(p["exits"][-1]["pred_c8_correct"])
        both_cf = sum(1 for v in by_root.values() if v.get("orig_A") == 1 and v.get("flip_B") == 1)
        ew_fr = [
            sum(1 for p in fp if p["exits"][k]["pred_c8_correct"] == 0 and p["exits"][-1]["pred_c8_correct"] == 1)
            for k in range(NUM_EXITS - 1)
        ]
        er_fw = [
            sum(1 for p in fp if p["exits"][k]["pred_c8_correct"] == 1 and p["exits"][-1]["pred_c8_correct"] == 0)
            for k in range(NUM_EXITS - 1)
        ]
        test_fam_depth[fam] = {
            "n_plays": len(fp),
            "n_roots": len(by_root),
            "both_cf_full_rate": round(both_cf / len(by_root), 5),
            "c8_acc_by_exit": [round(float(np.mean([p["exits"][k]["pred_c8_correct"] for p in fp])), 5) for k in range(NUM_EXITS)],
            "lens_acc_by_exit": [round(float(np.mean([p["exits"][k]["lens_correct"] for p in fp])), 5) for k in range(NUM_EXITS)],
            "early_wrong_full_right": ew_fr,
            "early_right_full_wrong": er_fw,
        }

    eval_out = {
        "schema": "bd-exit-01-native-eval-receipt-v1",
        "arm_name": arm_name,
        "frozen_policy_sha256": bundle_sha,
        "weights_sha256": data["weights_sha256_before"],
        "weights_unchanged": data["weights_sha256_before"] == data["weights_sha256_after"],
        "probe_cost_accounting": frozen_bundle["probe_cost_accounting"],
        "fixed_depths_test": fixed_depths,
        "test_family_depth_curves": test_fam_depth,
        "aurc_test": aurc_table,
        "matched_budget_curve_acc_test": matched_curve_table,
        "cal_frozen_budget_evaluations": budget_results,
        "false_convergence_audit_test": fc_audit,
        "risk_coverage_curves_test": curves_compact,
    }
    receipts_dir.mkdir(parents=True, exist_ok=True)
    rec_p = receipts_dir / f"eval_receipt_{arm_name}.json"
    rec_p.write_text(json.dumps(eval_out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[Eval/{arm_name}] Saved {rec_p.name} | AURC(full_all)={aurc_table['full_all']:.4f} "
          f"AURC(margin_scalar)={aurc_table['margin_scalar']:.4f} AURC(ord_conv)={aurc_table['ord_conv_disp']:.4f} "
          f"AURC(full_no_jvp)={aurc_table['full_no_jvp']:.4f}", flush=True)
    return eval_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q1-dir", type=Path, required=True)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--families", type=str, required=True, help="Comma-separated preregistered competent families")
    ap.add_argument("--train-roots", type=int, default=32)
    ap.add_argument("--cal-roots", type=int, default=16)
    ap.add_argument("--test-roots", type=int, default=32)
    ap.add_argument("--arms", type=str, default="30m_q2_ord,30m_q1_ord")
    ap.add_argument("--budgets", type=str, default="24,28,32,36")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs_data")
    ap.add_argument("--policies-dir", type=Path, default=ROOT / "frozen_policies")
    ap.add_argument("--receipts-dir", type=Path, default=ROOT / "receipts")
    args = ap.parse_args()

    fams = tuple(x.strip() for x in args.families.split(",") if x.strip())
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    budgets = [float(x.strip()) for x in args.budgets.split(",") if x.strip()]

    tok = AutoTokenizer.from_pretrained(str(args.tok_dir), local_files_only=True)
    digit_id = {str(d): int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    cohorts = build_native_cohorts(
        tok,
        families=fams,
        roots_per_family_split={"train": args.train_roots, "cal": args.cal_roots, "test": args.test_roots},
    )
    args.receipts_dir.mkdir(parents=True, exist_ok=True)
    (args.receipts_dir / "cohort_manifest.json").write_text(
        json.dumps(cohorts["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    dir_map = {"30m_q1_ord": args.q1_dir, "30m_q2_ord": args.q2_dir}
    for arm in arms:
        tp = extract_arm_trajectories(arm, dir_map[arm], tok, digit_id, cohorts, args.out_dir, args.device)
        fit_freeze_and_eval_arm(arm, tp, args.policies_dir, args.receipts_dir, budgets)


if __name__ == "__main__":
    main()
