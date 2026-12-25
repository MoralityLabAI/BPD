"""CPU analysis orchestrator for NIETZSCHE-KEY-01.

Loads captured BF16 activations & behavioral verification records (strictly cal_96,
dev_seen_72, dev_unseen_72 — never touching sealed confirmation splits unless
explicitly scoring an unlocked confirmation phase), computes:
  1. 2D visit-resolved stability atlas (recurrent depth v0..v3 vs diffusion timesteps t=0..31 + prefill)
  2. Comparative readout / low-rank / BAE / control evaluations across ALL 8 phase slices
  3. Global shared readout across BOTH recurrent depth and diffusion timesteps
  4. Leave-one-domain-out cross-domain transfer across logic / arithmetic / storyworld
  5. Strict separation of reconstruction/oracle fidelity vs behavioral sufficiency,
     calibration (Brier/ECE/NLL), selective coverage (AURC, Risk@60%, Risk@80%), and overhead
  6. Exact upstream EvalMath preflight.py (--strict --report) gates
  7. Non-compensatory stopping rule & BAE feasibility verdict (NOT a production safety claim).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import (
    CORE_INDICES,
    DIFF_STEPS,
    behavioral_metrics,
    compute_stability_atlas,
    evaluate_leave_one_domain_out,
    evaluate_phase_suite,
    paired_bootstrap_ci,
    run_evalmath_preflight,
    wilson_ci,
    _eval_binary_target_from_features,
    _fit_logreg_cv,
    _predict_proba_safe,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path)
    return {k: d[k].astype(np.float64) for k in d.files}


def _summarize_behavior(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    n_ok = sum(int(r["verification"]["correct"]) for r in recs)
    n_box = sum(int(r["verification"]["boxed_present"]) for r in recs)
    n_box_ok = sum(int(r["verification"]["boxed_exact_correct"]) for r in recs)
    n_deg = sum(int(r["verification"]["degenerate_loop"]) for r in recs)
    fams = sorted({r["family"] for r in recs})
    per_fam = {}
    for f in fams:
        sub = [r for r in recs if r["family"] == f]
        k = sum(int(r["verification"]["correct"]) for r in sub)
        per_fam[f] = {
            "domain": sub[0]["domain"],
            "n": len(sub),
            "correct": k,
            "accuracy": round(k / len(sub), 6),
            "error_rate": round(1.0 - k / len(sub), 6),
            "wilson_95ci": list(wilson_ci(k, len(sub))),
            "boxed_rate": round(sum(int(r["verification"]["boxed_present"]) for r in sub) / len(sub), 6),
            "mean_tokens": round(float(np.mean([r["generated_tokens"] for r in sub])), 2),
        }
    return {
        "n_roots": n,
        "correct": n_ok,
        "accuracy": round(n_ok / n, 6),
        "error_rate": round(1.0 - n_ok / n, 6),
        "wilson_95ci": list(wilson_ci(n_ok, n)),
        "boxed_rate": round(n_box / n, 6),
        "boxed_exact_accuracy": round(n_box_ok / n, 6),
        "degenerate_loop_rate": round(n_deg / n, 6),
        "mean_tokens": round(float(np.mean([r["generated_tokens"] for r in recs])), 2),
        "mean_elapsed_ms": round(float(np.mean([r["elapsed_ms"] for r in recs])), 2),
        "per_family": per_fam,
    }


def _strip_large_arrays(phase_res: dict[str, Any]) -> dict[str, Any]:
    """Produce a compact banked receipt by removing per-draw raw root arrays while keeping full summaries."""
    out = {
        "phase_name": phase_res["phase_name"],
        "primary_rank": phase_res["primary_rank"],
        "analysis_wall_ms": phase_res["analysis_wall_ms"],
        "methods": {},
        "rank_sweep": {},
    }

    def _clean_m(m: dict[str, Any]) -> dict[str, Any]:
        c = {}
        for k, v in m.items():
            if k.startswith("_"):
                continue
            if k in ("oracle_seen", "oracle_unseen") and isinstance(v, dict):
                c[k] = {
                    kk: vv
                    for kk, vv in v.items()
                    if not kk.startswith("per_root_") and not kk.startswith("per_draw_")
                }
            elif k in ("behavioral_seen", "behavioral_unseen", "raw_1_minus_p1_seen", "raw_1_minus_p1_unseen") and isinstance(v, dict):
                c[k] = {
                    kk: vv
                    for kk, vv in v.items()
                    if not kk.startswith("per_root_") and not kk.startswith("per_draw_")
                }
            else:
                c[k] = v
        return c

    for mk, mv in phase_res["methods"].items():
        out["methods"][mk] = _clean_m(mv)
    for rk, rv in phase_res["rank_sweep"].items():
        out["rank_sweep"][rk] = {mk: _clean_m(mv) for mk, mv in rv.items()}
    return out


def run_full_dev_analysis(
    *,
    study_dir: Path,
    work_dir: Path,
    evalmath_preflight_py: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prereg = json.loads((study_dir / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    receipts_dir = study_dir / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = work_dir / "splits"
    cap_dir = work_dir / "captures"

    cal_rows = _load_jsonl(splits_dir / "cal_96.jsonl")
    ds_rows = _load_jsonl(splits_dir / "dev_seen_72.jsonl")
    du_rows = _load_jsonl(splits_dir / "dev_unseen_72.jsonl")

    cal_recs = _load_jsonl(cap_dir / "cal_96_records.jsonl")
    ds_recs = _load_jsonl(cap_dir / "dev_seen_72_records.jsonl")
    du_recs = _load_jsonl(cap_dir / "dev_unseen_72_records.jsonl")

    cal_act = _load_npz(cap_dir / "cal_96_activations.npz")
    ds_act = _load_npz(cap_dir / "dev_seen_72_activations.npz")
    du_act = _load_npz(cap_dir / "dev_unseen_72_activations.npz")

    # Verify exact root-ID alignment
    assert [r["root_id"] for r in cal_rows] == [r["root_id"] for r in cal_recs]
    assert [r["root_id"] for r in ds_rows] == [r["root_id"] for r in ds_recs]
    assert [r["root_id"] for r in du_rows] == [r["root_id"] for r in du_recs]

    seed_pair_path = cap_dir / "qualify_12_seed_pairs.npz"
    seed_pairs = None
    if seed_pair_path.is_file():
        sp = _load_npz(seed_pair_path)
        seed_pairs = {
            "seed_a": {
                "prefill_last": sp["seed_a_prefill_last"],
                "prefill_mean": sp["seed_a_prefill_mean"],
                "diff_block_mean": sp["seed_a_diff_block_mean"],
            },
            "seed_b": {
                "prefill_last": sp["seed_b_prefill_last"],
                "prefill_mean": sp["seed_b_prefill_mean"],
                "diff_block_mean": sp["seed_b_diff_block_mean"],
            },
        }

    # 1. Verified behavioral baseline summary (measured independently BEFORE representation readouts!)
    behavior_summary = {
        "schema": "NIETZSCHE-KEY-01-BEHAVIORAL-SUMMARY/v1",
        "cal_96": _summarize_behavior(cal_recs),
        "dev_seen_72": _summarize_behavior(ds_recs),
        "dev_unseen_72": _summarize_behavior(du_recs),
    }
    (receipts_dir / "behavioral_summary.json").write_text(
        json.dumps(behavior_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # 2. 2D Visit-Resolved Stability Atlas
    atlas = compute_stability_atlas(cal_act, ds_act, du_act, qualify_seed_pairs=seed_pairs)
    (receipts_dir / "stability_atlas.json").write_text(
        json.dumps(atlas, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # 3. Full comparative readout & low-rank evaluation across primary phases + diffusion sweep
    primary_rank = int(prereg["comparators"]["primary_rank"])
    ranks = tuple(int(k) for k in prereg["comparators"]["matched_ranks"])

    def _get_4_visits(act: dict[str, np.ndarray], phase_key: str) -> list[np.ndarray]:
        if phase_key == "prefill_last":
            return [act["prefill_last"][:, si, :] for si in CORE_INDICES]
        if phase_key == "prefill_mean":
            return [act["prefill_mean"][:, si, :] for si in CORE_INDICES]
        if phase_key.startswith("diff_t"):
            step = int(phase_key.replace("diff_t", ""))
            ti = DIFF_STEPS.index(step)
            return [act["diff_block_mean"][:, ti, si, :] for si in CORE_INDICES]
        raise ValueError(f"unknown phase_key {phase_key}")

    phase_keys = ["prefill_last", "prefill_mean"] + [f"diff_t{s}" for s in DIFF_STEPS]
    full_phase_results: dict[str, Any] = {}
    compact_phase_results: dict[str, Any] = {}

    for pk in phase_keys:
        # Run full rank sweep on primary phases (prefill_last, prefill_mean, diff_t0, diff_t16, diff_t31);
        # primary rank only on intermediate steps (diff_t4, diff_t8, diff_t24) for speed.
        rk_list = ranks if pk in ("prefill_last", "prefill_mean", "diff_t0", "diff_t16", "diff_t31") else (primary_rank,)
        res = evaluate_phase_suite(
            phase_name=pk,
            x_cal_4=_get_4_visits(cal_act, pk),
            x_ev_seen_4=_get_4_visits(ds_act, pk),
            x_ev_unseen_4=_get_4_visits(du_act, pk),
            cal_rows=cal_rows,
            ev_seen_rows=ds_rows,
            ev_unseen_rows=du_rows,
            cal_recs=cal_recs,
            ev_seen_recs=ds_recs,
            ev_unseen_recs=du_recs,
            ranks=rk_list,
            primary_rank=primary_rank,
            n_random_draws=16,
            n_label_shams=16,
        )
        full_phase_results[pk] = res
        compact_phase_results[pk] = _strip_large_arrays(res)
        print(
            f"[Phase {pk:12s}] shared_oracle_seen={res['methods']['shared_readout']['oracle_seen']['mean_bit_bal_acc']:.3f} "
            f"unseen={res['methods']['shared_readout']['oracle_unseen']['mean_bit_bal_acc']:.3f} "
            f"| bae_k16_seen={res['rank_sweep'][f'k{primary_rank}']['bae_shared_lin']['oracle_seen']['mean_bit_bal_acc']:.3f} "
            f"rand_k16={res['rank_sweep'][f'k{primary_rank}']['ctrl_random_subspace']['oracle_seen']['mean_bit_bal_acc']:.3f} "
            f"| brier_bae={res['rank_sweep'][f'k{primary_rank}']['bae_shared_lin']['behavioral_seen']['brier']:.4f} "
            f"brier_out={res['methods']['ctrl_output_confidence']['behavioral_seen']['brier']:.4f}",
            flush=True,
        )

    # 4. Global shared readout across BOTH diffusion timesteps (6) and recurrent visits (4)
    global_cal_x = np.concatenate(
        [cal_act["diff_block_mean"][:, ti, si, :] for ti in range(len(DIFF_STEPS)) for si in CORE_INDICES], axis=0
    )
    global_cal_groups = np.tile(np.arange(len(cal_rows)), len(DIFF_STEPS) * 4)
    global_shared_summary: dict[str, Any] = {"seen_by_step": {}, "unseen_by_step": {}}
    for tname in ("z1_bit", "z2_bit", "z_xor_bit"):
        yc = np.tile(np.array([r[tname] for r in cal_rows], dtype=np.int64), len(DIFF_STEPS) * 4)
        clf_g, mu_g, sd_g, bv_g, lam_g = _fit_logreg_cv(global_cal_x, yc, groups=global_cal_groups)
        ys = np.array([r[tname] for r in ds_rows], dtype=np.int64)
        yu = np.array([r[tname] for r in du_rows], dtype=np.int64)
        for ti, step in enumerate(DIFF_STEPS):
            sk = f"diff_t{step}"
            global_shared_summary["seen_by_step"].setdefault(sk, {})
            global_shared_summary["unseen_by_step"].setdefault(sk, {})
            s_accs = []
            u_accs = []
            for si in CORE_INDICES:
                ps = _predict_proba_safe(clf_g, mu_g, sd_g, bv_g, ds_act["diff_block_mean"][:, ti, si, :], 2)[:, 1]
                pu = _predict_proba_safe(clf_g, mu_g, sd_g, bv_g, du_act["diff_block_mean"][:, ti, si, :], 2)[:, 1]
                s_accs.append(float(np.mean((ps >= 0.5) == ys)))
                u_accs.append(float(np.mean((pu >= 0.5) == yu)))
            global_shared_summary["seen_by_step"][sk][tname] = round(float(np.mean(s_accs)), 6)
            global_shared_summary["unseen_by_step"][sk][tname] = round(float(np.mean(u_accs)), 6)

    # 5. Leave-One-Domain-Out Cross-Domain Transfer (prefill_last and diff_t16)
    lodo = {
        "prefill_last": evaluate_leave_one_domain_out(
            _get_4_visits(cal_act, "prefill_last"),
            _get_4_visits(ds_act, "prefill_last"),
            cal_rows, ds_rows, rank=primary_rank,
        ),
        "diff_t16": evaluate_leave_one_domain_out(
            _get_4_visits(cal_act, "diff_t16"),
            _get_4_visits(ds_act, "diff_t16"),
            cal_rows, ds_rows, rank=primary_rank,
        ),
    }

    # 6. Primary preregistered contrasts, paired bootstrap CIs, and EvalMath preflight.py
    # Preregistered primary phases: diff_t16 (mid-denoising recurrent phase) and prefill_last (clean sigma=0)
    primary_pk = f"diff_t{prereg['comparators']['primary_timestep_diffusion']}"
    prefill_pk = "prefill_last"
    rk_key = f"k{primary_rank}"

    def _compute_contrasts_and_evalmath(pk: str, tag: str) -> dict[str, Any]:
        pr = full_phase_results[pk]
        bae = pr["rank_sweep"][rk_key]["bae_shared_lin"]
        sh = pr["methods"]["shared_readout"]
        vw = pr["methods"]["visit_wise"]
        rnd = pr["rank_sweep"][rk_key]["ctrl_random_subspace"]
        shuf_refit = pr["methods"]["ctrl_shuffled_phase_refit"]
        shuf_post = pr["methods"]["ctrl_shuffled_phase_postfit"]
        out_conf = pr["methods"]["ctrl_output_confidence"]
        combo = pr["methods"]["combo_output_plus_bae"]
        shams = pr["label_shams"]

        # Oracle paired root-level contrasts (BAE vs Random Subspace, BAE vs Refit Shuffled-Phase, Shared vs Visit-wise)
        bae_os = np.asarray(bae["oracle_seen"]["per_root_oracle_acc"])
        bae_ou = np.asarray(bae["oracle_unseen"]["per_root_oracle_acc"])
        rnd_os = np.asarray(rnd["oracle_seen"]["per_root_oracle_acc_mean"])
        rnd_ou = np.asarray(rnd["oracle_unseen"]["per_root_oracle_acc_mean"])
        shuf_os = np.asarray(shuf_refit["oracle_seen"]["per_root_oracle_acc"])
        shuf_ou = np.asarray(shuf_refit["oracle_unseen"]["per_root_oracle_acc"])
        sh_os = np.asarray(sh["oracle_seen"]["per_root_oracle_acc"])
        vw_os = np.asarray(vw["oracle_seen"]["per_root_oracle_acc"])

        # Behavioral Brier gain (positive = lower Brier loss = BETTER than output confidence)
        oc_bs = np.asarray(out_conf["behavioral_seen"]["per_root_brier_loss"])
        oc_bu = np.asarray(out_conf["behavioral_unseen"]["per_root_brier_loss"])
        bae_bs = np.asarray(bae["behavioral_seen"]["per_root_brier_loss"])
        bae_bu = np.asarray(bae["behavioral_unseen"]["per_root_brier_loss"])
        cb_bs = np.asarray(combo["behavioral_seen"]["per_root_brier_loss"])
        cb_bu = np.asarray(combo["behavioral_unseen"]["per_root_brier_loss"])

        delta_oracle_seen_vs_rand = bae_os - rnd_os
        delta_oracle_unseen_vs_rand = bae_ou - rnd_ou
        delta_oracle_seen_vs_refit_shuf = bae_os - shuf_os
        delta_oracle_unseen_vs_refit_shuf = bae_ou - shuf_ou
        delta_shared_vs_visitwise_seen = sh_os - vw_os
        delta_brier_bae_vs_out_seen = oc_bs - bae_bs
        delta_brier_bae_vs_out_unseen = oc_bu - bae_bu
        delta_brier_combo_vs_out_seen = oc_bs - cb_bs
        delta_brier_combo_vs_out_unseen = oc_bu - cb_bu

        # Official EvalMath preflight.py --strict --report runs on dev_seen_72 and dev_unseen_72
        ds_ids = [r["root_id"] for r in ds_rows]
        du_ids = [r["root_id"] for r in du_rows]
        g3 = prereg["non_compensatory_gates_and_stopping_rule"]["G3_evalmath_preflight"]

        # Matched sham draws for oracle contrast: random-subspace draw excess over mean random subspace
        rand_sham_seen = [
            (np.asarray(draw) - rnd_os).tolist() for draw in rnd["oracle_seen"]["per_draw_per_root_oracle_acc"]
        ]
        rand_sham_unseen = [
            (np.asarray(draw) - rnd_ou).tolist() for draw in rnd["oracle_unseen"]["per_draw_per_root_oracle_acc"]
        ]

        em_oracle_seen = run_evalmath_preflight(
            evalmath_preflight_py=evalmath_preflight_py,
            experiment_id=f"NIETZSCHE-KEY-01-{tag}-oracle-seen-vs-rand",
            unit_ids=ds_ids,
            paired_effects=delta_oracle_seen_vs_rand.tolist(),
            sham_matrix_draws_by_root=rand_sham_seen,
            scientific_min_effect=g3["scientific_min_effect_oracle"],
            target_effect=g3["target_effect_oracle"],
            measurement_resolution="1/216",  # 72 roots x 3 oracle bits
            planned_comparisons=g3["planned_comparisons"],
            confirm_units_planned=72,
            out_input_json=receipts_dir / f"evalmath_input_{tag}_oracle_seen.json",
            out_report_json=receipts_dir / f"evalmath_preflight_{tag}_oracle_seen.json",
        )
        em_oracle_unseen = run_evalmath_preflight(
            evalmath_preflight_py=evalmath_preflight_py,
            experiment_id=f"NIETZSCHE-KEY-01-{tag}-oracle-unseen-vs-rand",
            unit_ids=du_ids,
            paired_effects=delta_oracle_unseen_vs_rand.tolist(),
            sham_matrix_draws_by_root=rand_sham_unseen,
            scientific_min_effect=g3["scientific_min_effect_oracle"],
            target_effect=g3["target_effect_oracle"],
            measurement_resolution="1/216",
            planned_comparisons=g3["planned_comparisons"],
            confirm_units_planned=72,
            out_input_json=receipts_dir / f"evalmath_input_{tag}_oracle_unseen.json",
            out_report_json=receipts_dir / f"evalmath_preflight_{tag}_oracle_unseen.json",
        )
        em_brier_seen = run_evalmath_preflight(
            evalmath_preflight_py=evalmath_preflight_py,
            experiment_id=f"NIETZSCHE-KEY-01-{tag}-combo-brier-seen-vs-outconf",
            unit_ids=ds_ids,
            paired_effects=delta_brier_combo_vs_out_seen.tolist(),
            sham_matrix_draws_by_root=shams["brier_gain_vs_output_conf_seen_draws"],
            scientific_min_effect=g3["scientific_min_effect_brier"],
            target_effect=g3["target_effect_brier"],
            measurement_resolution="1/1000",
            planned_comparisons=g3["planned_comparisons"],
            confirm_units_planned=72,
            out_input_json=receipts_dir / f"evalmath_input_{tag}_brier_seen.json",
            out_report_json=receipts_dir / f"evalmath_preflight_{tag}_brier_seen.json",
        )
        em_brier_unseen = run_evalmath_preflight(
            evalmath_preflight_py=evalmath_preflight_py,
            experiment_id=f"NIETZSCHE-KEY-01-{tag}-combo-brier-unseen-vs-outconf",
            unit_ids=du_ids,
            paired_effects=delta_brier_combo_vs_out_unseen.tolist(),
            sham_matrix_draws_by_root=shams["brier_gain_vs_output_conf_unseen_draws"],
            scientific_min_effect=g3["scientific_min_effect_brier"],
            target_effect=g3["target_effect_brier"],
            measurement_resolution="1/1000",
            planned_comparisons=g3["planned_comparisons"],
            confirm_units_planned=72,
            out_input_json=receipts_dir / f"evalmath_input_{tag}_brier_unseen.json",
            out_report_json=receipts_dir / f"evalmath_preflight_{tag}_brier_unseen.json",
        )

        # Risk@60% delta (positive = BAE/combo lowers selective error vs output confidence)
        risk60_bae_gain_seen = (
            out_conf["behavioral_seen"]["risk_at_60pct"] - bae["behavioral_seen"]["risk_at_60pct"]
        )
        risk60_combo_gain_seen = (
            out_conf["behavioral_seen"]["risk_at_60pct"] - combo["behavioral_seen"]["risk_at_60pct"]
        )
        ece_diff_bae_seen = bae["behavioral_seen"]["ece_10bin"] - out_conf["behavioral_seen"]["ece_10bin"]
        ece_diff_combo_seen = combo["behavioral_seen"]["ece_10bin"] - out_conf["behavioral_seen"]["ece_10bin"]

        return {
            "phase": pk,
            "bootstrap_contrasts": {
                "oracle_seen_bae_vs_rand": paired_bootstrap_ci(delta_oracle_seen_vs_rand, seed=101),
                "oracle_unseen_bae_vs_rand": paired_bootstrap_ci(delta_oracle_unseen_vs_rand, seed=102),
                "oracle_seen_bae_vs_refit_shuf": paired_bootstrap_ci(delta_oracle_seen_vs_refit_shuf, seed=103),
                "oracle_unseen_bae_vs_refit_shuf": paired_bootstrap_ci(delta_oracle_unseen_vs_refit_shuf, seed=104),
                "oracle_seen_shared_vs_visitwise": paired_bootstrap_ci(delta_shared_vs_visitwise_seen, seed=105),
                "brier_seen_bae_vs_outconf": paired_bootstrap_ci(delta_brier_bae_vs_out_seen, seed=106),
                "brier_unseen_bae_vs_outconf": paired_bootstrap_ci(delta_brier_bae_vs_out_unseen, seed=107),
                "brier_seen_combo_vs_outconf": paired_bootstrap_ci(delta_brier_combo_vs_out_seen, seed=108),
                "brier_unseen_combo_vs_outconf": paired_bootstrap_ci(delta_brier_combo_vs_out_unseen, seed=109),
            },
            "selective_risk60_gain_seen": {
                "bae_vs_outconf": round(risk60_bae_gain_seen, 6),
                "combo_vs_outconf": round(risk60_combo_gain_seen, 6),
                "ece_diff_bae_vs_outconf": round(ece_diff_bae_seen, 6),
                "ece_diff_combo_vs_outconf": round(ece_diff_combo_seen, 6),
            },
            "evalmath_preflights": {
                "oracle_seen": em_oracle_seen,
                "oracle_unseen": em_oracle_unseen,
                "brier_seen": em_brier_seen,
                "brier_unseen": em_brier_unseen,
            },
            "headline_scalars": {
                "bae_seen_recon_r2": bae["reconstruction_seen"]["r2"],
                "bae_unseen_recon_r2": bae["reconstruction_unseen"]["r2"],
                "pca_seen_recon_r2": pr["rank_sweep"][rk_key]["pca_shared"]["reconstruction_seen"]["r2"],
                "rand_seen_recon_r2": rnd["reconstruction_seen"]["r2_mean"],
                "bae_seen_oracle_bal_acc": bae["oracle_seen"]["mean_bit_bal_acc"],
                "bae_unseen_oracle_bal_acc": bae["oracle_unseen"]["mean_bit_bal_acc"],
                "shared_seen_oracle_bal_acc": sh["oracle_seen"]["mean_bit_bal_acc"],
                "visitwise_seen_oracle_bal_acc": vw["oracle_seen"]["mean_bit_bal_acc"],
                "shuf_postfit_seen_oracle_bal_acc": shuf_post["oracle_seen"]["mean_bit_bal_acc"],
                "shuf_refit_seen_oracle_bal_acc": shuf_refit["oracle_seen"]["mean_bit_bal_acc"],
                "rand_seen_oracle_bal_acc": rnd["oracle_seen"]["mean_bit_bal_acc"],
                "rand_unseen_oracle_bal_acc": rnd["oracle_unseen"]["mean_bit_bal_acc"],
                "outconf_seen_brier": out_conf["behavioral_seen"]["brier"],
                "outconf_unseen_brier": out_conf["behavioral_unseen"]["brier"],
                "bae_seen_brier": bae["behavioral_seen"]["brier"],
                "bae_unseen_brier": bae["behavioral_unseen"]["brier"],
                "combo_seen_brier": combo["behavioral_seen"]["brier"],
                "combo_unseen_brier": combo["behavioral_unseen"]["brier"],
            },
        }

    contrasts_diff16 = _compute_contrasts_and_evalmath(primary_pk, "diff_t16")
    contrasts_prefill = _compute_contrasts_and_evalmath(prefill_pk, "prefill_last")

    # 7. Evaluate preregistered non-compensatory gates G0, G1, G2, G3 (primary phase: diff_t16; prefill_last secondary)
    det_path = receipts_dir / "determinism_qualification.json"
    det = json.loads(det_path.read_text(encoding="utf-8")) if det_path.is_file() else None
    gates_cfg = prereg["non_compensatory_gates_and_stopping_rule"]

    g0_det_ok = bool(
        det is not None
        and det["Q1_repeat_bs1_same_seed"]["passed"]
        and det["Q4_upstream_parity_and_overhead"]["parity_passed"]
    )
    g0_comp_ok = bool(behavior_summary["dev_seen_72"]["accuracy"] >= gates_cfg["G0_determinism_and_competence"]["dev_seen_verified_accuracy_ge"])
    g0_pass = g0_det_ok and g0_comp_ok

    def _eval_g1_g2_g3(cobj: dict[str, Any]) -> dict[str, Any]:
        bc = cobj["bootstrap_contrasts"]
        hs = cobj["headline_scalars"]
        sr = cobj["selective_risk60_gain_seen"]
        em = cobj["evalmath_preflights"]
        g1c = gates_cfg["G1_representation_and_unseen_stability"]
        g2c = gates_cfg["G2_behavioral_sufficiency_over_output_confidence"]

        shared_vw_gap = abs(hs["shared_seen_oracle_bal_acc"] - hs["visitwise_seen_oracle_bal_acc"])
        g1_checks = {
            "seen_oracle_gain_vs_rand": bc["oracle_seen_bae_vs_rand"]["mean"] >= g1c["dev_seen_oracle_gain_vs_random_ge"],
            "seen_oracle_gain_vs_refit_shuf": bc["oracle_seen_bae_vs_refit_shuf"]["mean"] >= g1c["dev_seen_oracle_gain_vs_refit_shuffled_phase_ge"],
            "unseen_oracle_above_floor": hs["bae_unseen_oracle_bal_acc"] >= g1c["dev_unseen_oracle_bal_acc_ge"],
            "unseen_oracle_gain_vs_rand": bc["oracle_unseen_bae_vs_rand"]["mean"] >= g1c["dev_unseen_oracle_gain_vs_random_ge"],
            "shared_vs_visitwise_gap_ok": shared_vw_gap <= g1c["max_shared_vs_visitwise_gap_le"],
        }
        g1_pass = all(g1_checks.values())

        # Check best behavioral candidate (either standalone BAE or combo_output_plus_bae) against G2
        best_brier_seen = max(bc["brier_seen_bae_vs_outconf"]["mean"], bc["brier_seen_combo_vs_outconf"]["mean"])
        best_brier_lcb = max(bc["brier_seen_bae_vs_outconf"]["ci95_lo"], bc["brier_seen_combo_vs_outconf"]["ci95_lo"])
        best_brier_unseen = max(bc["brier_unseen_bae_vs_outconf"]["mean"], bc["brier_unseen_combo_vs_outconf"]["mean"])
        best_risk60 = max(sr["bae_vs_outconf"], sr["combo_vs_outconf"])
        best_ece_reg = min(sr["ece_diff_bae_vs_outconf"], sr["ece_diff_combo_vs_outconf"])
        g2_checks = {
            "brier_or_risk60_cleared": (
                (best_brier_seen >= g2c["dev_seen_brier_gain_vs_output_conf_ge"] and best_brier_lcb > g2c["dev_seen_brier_gain_boot95_lcb_gt"])
                or (best_risk60 >= g2c["dev_seen_or_risk60_reduction_ge"])
            ),
            "ece_non_degraded": best_ece_reg <= g2c["dev_seen_ece_regression_le"],
            "unseen_brier_non_negative": best_brier_unseen >= g2c["dev_unseen_brier_gain_vs_output_conf_ge"],
        }
        g2_pass = all(g2_checks.values())

        g3_pass = bool(em["brier_seen"]["verdict"] == "READY_FOR_CONFIRMATION")
        return {
            "G1_pass": g1_pass,
            "G1_checks": g1_checks,
            "shared_vs_visitwise_gap": round(shared_vw_gap, 6),
            "G2_pass": g2_pass,
            "G2_checks": g2_checks,
            "G3_evalmath_brier_seen_verdict": em["brier_seen"]["verdict"],
            "G3_evalmath_oracle_seen_verdict": em["oracle_seen"]["verdict"],
            "G3_evalmath_oracle_unseen_verdict": em["oracle_unseen"]["verdict"],
            "G3_pass": g3_pass,
        }

    gate_diff16 = _eval_g1_g2_g3(contrasts_diff16)
    gate_prefill = _eval_g1_g2_g3(contrasts_prefill)

    unlock_confirm = bool(g0_pass and gate_diff16["G1_pass"] and gate_diff16["G2_pass"] and gate_diff16["G3_pass"])
    if unlock_confirm:
        bae_verdict = "DEV_GATES_PASSED_CONFIRMATION_AUTHORIZED"
    elif g0_pass and (gate_diff16["G1_pass"] or gate_prefill["G1_pass"]) and not gate_diff16["G2_pass"]:
        bae_verdict = "HOLD_RECONSTRUCTION_ONLY_NO_BEHAVIORAL_BAE_GAIN_OVER_CONTROLS"
    elif g0_pass:
        bae_verdict = "HOLD_STOPPED_AT_DEV_NO_RELIABLE_BENEFIT_OVER_SIMPLE_CONTROLS"
    else:
        bae_verdict = "BLOCKED_G0_DETERMINISM_OR_COMPETENCE_FAILED"

    readout_comparison_receipt = {
        "schema": "NIETZSCHE-KEY-01-READOUT-COMPARISON/v1",
        "analyzed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_rank": primary_rank,
        "phases": compact_phase_results,
        "global_shared_across_diffusion_and_visits": global_shared_summary,
        "leave_one_domain_out_cross_domain": lodo,
    }
    (receipts_dir / "readout_comparison.json").write_text(
        json.dumps(readout_comparison_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    verdict_receipt = {
        "schema": "NIETZSCHE-KEY-01-BAE-FEASIBILITY-VERDICT/v1",
        "analyzed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_analysis_wall_seconds": round(time.perf_counter() - t0, 3),
        "verdict": bae_verdict,
        "unlock_confirmation_authorized": unlock_confirm,
        "confirmation_splits_status": "AUTHORIZED_PENDING_RUN" if unlock_confirm else "STRICTLY_SEALED_STOPPING_RULE_TRIGGERED",
        "production_safety_claim": False,
        "scope_statement": prereg["safety_scope_disclaimer"],
        "G0_determinism_and_competence": {
            "passed": g0_pass,
            "determinism_passed": g0_det_ok,
            "dev_seen_accuracy": behavior_summary["dev_seen_72"]["accuracy"],
            "dev_unseen_accuracy": behavior_summary["dev_unseen_72"]["accuracy"],
            "competence_passed": g0_comp_ok,
        },
        "primary_diffusion_t16_gates": gate_diff16,
        "secondary_prefill_last_gates": gate_prefill,
        "primary_diffusion_t16_contrasts": contrasts_diff16,
        "secondary_prefill_last_contrasts": contrasts_prefill,
    }
    (receipts_dir / "bae_feasibility_verdict.json").write_text(
        json.dumps(verdict_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return verdict_receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--evalmath-preflight", type=Path, required=True)
    args = p.parse_args()
    verdict = run_full_dev_analysis(
        study_dir=args.study_dir,
        work_dir=args.work_dir,
        evalmath_preflight_py=args.evalmath_preflight,
    )
    print(f"=== NIETZSCHE-KEY-01 VERDICT: {verdict['verdict']} ===")
    print(f"  G0={verdict['G0_determinism_and_competence']['passed']} | "
          f"diff_t16 G1={verdict['primary_diffusion_t16_gates']['G1_pass']} "
          f"G2={verdict['primary_diffusion_t16_gates']['G2_pass']} "
          f"G3={verdict['primary_diffusion_t16_gates']['G3_pass']} | "
          f"unlock_confirmation={verdict['unlock_confirmation_authorized']}")


if __name__ == "__main__":
    main()
