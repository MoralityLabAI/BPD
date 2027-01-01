"""Master concurrent CPU-producer / GPU-consumer runner for BPD-THETA-03 (Phases A–E + EvalMath).

Architecture:
  - Bounded CPU Producer Queue (`max_workers=2`, `threads_per_worker=2`, `max_ready_roots=2`,
    OS-level `CUDA_VISIBLE_DEVICES="-1"` so CPU workers never initialize CUDA).
  - Single VRAMorama-leased RTX 3050 GPU consumer (`--vram 3072M`, active cap `<= 3.2 GiB`).
  - ResourceSupervisor enforcing 76 C soft / <=71 C resume / 84.5 C hard stop,
    <= 6.0 GB incremental process-tree RAM, and >= 2.0 GiB free host RAM.
  - Atomic SHA-256 staging & incremental crash-safe per-root receipts.
  - Strict outer-fit comparator locking BEFORE any development root is scored.
  - Full ITT + admissible-only sensitivity analysis, Holm-Bonferroni multiplicity adjustment,
    and pinned EvalMath strict preflight (`814bc8f4bdac895f13c2811a204ba711503b8516`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from research.bpd_foundations.theta02_functional.gyms import assert_disjoint_roots
from .data_splits import ROOT_NAMESPACE_03, derive_theta03_root
from .gpu_tournament import (
    evaluate_root_tournament_gpu,
    reconstruct_model_from_payload,
    run_localization_ablation_single_root,
)
from .local_decoder import (
    TARGET_KEY_PRIMARY,
    fit_single_base_decoder,
    verify_local_decoder_engineering,
)
from .resource_supervisor import (
    DEFAULT_EVALMATH_PREFLIGHT,
    DEFAULT_VRAMORAMA,
    BoundedCPUProducerQueue,
    ResourceSupervisor,
    atomic_write_json,
    configure_gpu_consumer_determinism,
    enforce_vram_budget,
    verify_and_load_torch,
    verify_vramorama_lease,
)


OUTER_COMPETITOR_POOL = (
    "local_pca",
    "local_tinylora",
    "learned_linear_delta",
    "nonlinear_uniform",
    "nonlinear_gradient",
)


def _exact_sign_test_p(diffs: np.ndarray) -> tuple[int, int, int, float]:
    pos = int(np.sum(diffs > 0))
    neg = int(np.sum(diffs < 0))
    tie = int(np.sum(diffs == 0))
    nz = pos + neg
    if nz == 0:
        return pos, neg, tie, 1.0
    tail = min(pos, neg)
    p = min(1.0, 2.0 * sum(math.comb(nz, j) for j in range(tail + 1)) * (0.5**nz))
    return pos, neg, tie, float(p)


def _paired_contrast_stats(
    rows: list[dict[str, Any]], arm_a: str, arm_b: str, seed: int = 2026121103
) -> dict[str, Any]:
    diffs = np.array(
        [r["arms"][arm_a]["repair_exact_acc"] - r["arms"][arm_b]["repair_exact_acc"] for r in rows],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    boots = np.mean(rng.choice(diffs, size=(4000, len(diffs)), replace=True), axis=1)
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    pos, neg, tie, p_val = _exact_sign_test_p(diffs)
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_roots": len(rows),
        "mean_effect_acc": round(float(np.mean(diffs)), 6),
        "mean_effect_pp": round(100.0 * float(np.mean(diffs)), 4),
        "std_effect_pp": round(100.0 * float(np.std(diffs, ddof=1)), 4) if len(diffs) > 1 else 0.0,
        "root_bootstrap_95ci_pp": [round(100.0 * float(ci_lo), 4), round(100.0 * float(ci_hi), 4)],
        "positive_roots": pos,
        "negative_roots": neg,
        "tied_roots": tie,
        "exact_sign_test_p_two_sided": round(p_val, 6),
        "per_root_effects_acc": [round(float(x), 6) for x in diffs],
    }


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 6) for x in adj]


def _aggregate_arms(rows: list[dict[str, Any]]) -> dict[str, Any]:
    arm_names = list(rows[0]["arms"].keys())
    out: dict[str, Any] = {}
    for aname in arm_names:
        rep_accs = [r["arms"][aname]["repair_exact_acc"] for r in rows]
        rep_deltas = [r["arms"][aname]["repair_delta_pp"] for r in rows]
        rep_ces = [r["arms"][aname]["repair_ce"] for r in rows]
        cln_accs = [r["arms"][aname]["clean_exact_acc"] for r in rows]
        gross_corrs = [r["arms"][aname]["clean_gross_corruption_pp"] for r in rows]
        cond_corrs = [r["arms"][aname]["clean_cond_corruption_pp"] for r in rows]
        doses = [r["arms"][aname]["actual_fp32_rel_dose"] for r in rows]
        adapt_s = [r["arms"][aname]["adapt_elapsed_seconds"] for r in rows]
        charged_s = [r["arms"][aname]["total_charged_seconds"] for r in rows]
        n_fail = sum(1 for r in rows if r["arms"][aname].get("delivery_failed"))
        out[aname] = {
            "trainable_coords": rows[0]["arms"][aname]["trainable_coords"],
            "decoder_storage_fp32_bytes": rows[0]["arms"][aname]["decoder_storage_fp32_bytes"],
            "mean_repair_exact_acc": round(float(np.mean(rep_accs)), 6),
            "std_repair_exact_acc": round(float(np.std(rep_accs, ddof=1)), 6) if len(rep_accs) > 1 else 0.0,
            "mean_repair_delta_pp": round(float(np.mean(rep_deltas)), 4),
            "mean_repair_ce": round(float(np.mean(rep_ces)), 6),
            "mean_clean_exact_acc": round(float(np.mean(cln_accs)), 6),
            "mean_clean_gross_corruption_pp": round(float(np.mean(gross_corrs)), 4),
            "max_clean_gross_corruption_pp": round(float(np.max(gross_corrs)), 4),
            "mean_clean_cond_corruption_pp": round(float(np.mean(cond_corrs)), 4),
            "mean_actual_fp32_rel_dose": round(float(np.mean(doses)), 8),
            "mean_adapt_seconds": round(float(np.mean(adapt_s)), 5),
            "mean_total_charged_seconds": round(float(np.mean(charged_s)), 4),
            "delivery_failures": n_fail,
        }
    return out


def _aggregate_localization(loc_rows: list[dict[str, Any]]) -> dict[str, Any]:
    loc_names = list(loc_rows[0]["locations"].keys())
    out: dict[str, Any] = {}
    for lname in loc_names:
        valid = [r["locations"][lname] for r in loc_rows if r["locations"][lname].get("status") == "OK"]
        if not valid:
            out[lname] = {"n_valid": 0}
            continue
        out[lname] = {
            "n_valid": len(valid),
            "n_params": valid[0]["n_params_in_location"],
            "mean_location_w0_norm": round(float(np.mean([v["location_w0_norm"] for v in valid])), 6),
            "mean_actual_abs_dose": round(float(np.mean([v["actual_fp32_abs_dose"] for v in valid])), 6),
            "mean_effective_rel_dose": round(float(np.mean([v["effective_rel_dose_to_location"] for v in valid])), 6),
            "mean_repair_exact_acc": round(float(np.mean([v["repair_exact_acc"] for v in valid])), 6),
            "mean_repair_delta_pp": round(float(np.mean([v["repair_delta_pp"] for v in valid])), 4),
            "mean_clean_gross_corruption_pp": round(float(np.mean([v["clean_gross_corruption_pp"] for v in valid])), 4),
            "mean_clean_cond_corruption_pp": round(float(np.mean([v["clean_cond_corruption_pp"] for v in valid])), 4),
            "mean_future_logit_shift": round(float(np.mean([v["future_logit_rel_shift"] for v in valid])), 6),
            "mean_final_loop_disp": round(float(np.mean([v["per_loop_state_disp"][-1] for v in valid])), 6),
        }
    return out


def run_evalmath_preflight(
    dev_rows: list[dict[str, Any]],
    strongest_ctrl: str,
    out_dir: Path,
    external_sham_floor: float | None = None,
    external_sham_source: str | None = None,
) -> dict[str, Any]:
    if not DEFAULT_EVALMATH_PREFLIGHT.is_file():
        return {"error": f"EvalMath preflight not found at {DEFAULT_EVALMATH_PREFLIGHT}"}

    pilot_units = []
    for r in dev_rows:
        eff = r["arms"]["nonlinear_bpd"]["repair_exact_acc"] - r["arms"][strongest_ctrl]["repair_exact_acc"]
        # Matched sham difference between two equivalent null/sham local controls on the same root
        sh1 = r["arms"]["nonlinear_shuffled_bpd"]["repair_exact_acc"] - r["arms"]["nonlinear_uniform"]["repair_exact_acc"]
        pilot_units.append(
            {
                "unit_id": r["root_id"],
                "paired_effect": f"{eff:.6f}",
                "sham_effects": [f"{sh1:.6f}"],
            }
        )

    spec: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": "BPD-THETA-03-circuit-local-12dev",
        "independent_unit": "independently trained recurrent model/world root cluster",
        "alpha": "0.05",
        "scientific_min_effect": "0.10",
        "target_effect": "0.10",
        "measurement_resolution": f"{1.0 / 128.0:.6f}",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 4,
        "confirm_units_planned": 64,
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_units,
    }
    if external_sham_floor is not None:
        spec["external_sham_floor"] = f"{external_sham_floor:.6f}"
        spec["external_sham_source"] = external_sham_source or "59 independent matched-sham calibration roots"

    p_in = out_dir / "evalmath_pilot_12dev.json"
    p_out = out_dir / "evalmath_preflight_12dev.json"
    atomic_write_json(p_in, spec)
    proc = subprocess.run(
        [sys.executable, str(DEFAULT_EVALMATH_PREFLIGHT), "--pilot", str(p_in), "--out", str(p_out), "--report", "--strict"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return {
        "exit_code": proc.returncode,
        "report": json.loads(p_out.read_text(encoding="utf-8")) if p_out.is_file() else None,
        "stderr": proc.stderr.strip(),
        "pilot_input": str(p_in),
        "preflight_output": str(p_out),
    }


def run_pipeline(
    out_dir: Path,
    staging_dir: Path,
    device_str: str = "cuda",
    n_fit: int = 12,
    n_dev: int = 12,
    n_loc_roots: int = 4,
    max_workers: int = 2,
    threads_per_worker: int = 2,
    max_ready_roots: int = 2,
    k: int = 16,
    m: int = 8,
    epochs: int = 115,
    n_base_train: int = 1536,
    n_donor_episodes: int = 32,
    n_opt_steps: int = 10,
    target_rel_dose: float = 0.01,
) -> dict[str, Any]:
    t_pipeline0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    configure_gpu_consumer_determinism(cpu_threads=2)

    # 0. Replay Stage 0 CPU fixture first
    fixture_py = Path(__file__).resolve().with_name("fixture.py")
    fx_proc = subprocess.run([sys.executable, str(fixture_py)], capture_output=True, text=True, check=True, timeout=60)
    fixture_replay = json.loads(fx_proc.stdout.strip())
    if fixture_replay.get("status") != "PASS":
        raise RuntimeError(f"Stage 0 fixture replay failed: {fixture_replay}")

    supervisor = ResourceSupervisor(
        log_path=out_dir / "theta03_telemetry.jsonl",
        soft_temp_c=76.0,
        resume_temp_c=71.0,
        hard_temp_c=84.5,
        max_vram_mib=3379.0,
    )
    supervisor.check_gpu("pipeline_start", allow_cooldown=False)

    lease_info = None
    vram_budget = None
    if device_str == "cuda":
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
        vram_budget = enforce_vram_budget(max_vram_gib=3.2)
    device = torch.device(device_str)

    # 1. Freeze disjoint root ledger BEFORE any training or scoring!
    fit_roots = [derive_theta03_root("phase_de_sudoku4", "fit", i) for i in range(n_fit)]
    dev_roots = [derive_theta03_root("phase_de_sudoku4", "dev", i) for i in range(n_dev)]
    assert_disjoint_roots([r[0] for r in fit_roots], [r[0] for r in dev_roots])

    root_ledger = {
        "schema": "BPD-THETA-03/root-ledger/v1",
        "namespace": ROOT_NAMESPACE_03,
        "parent_commit": "d5e4f666eda5a9f0ed7466fda692009ba0cf6f50",
        "target_tensor": TARGET_KEY_PRIMARY,
        "k": k,
        "m": m,
        "n_opt_steps": n_opt_steps,
        "relative_dose_to_target_tensor": target_rel_dose,
        "frozen_recipe": {
            "base_train_device": "cpu_fp32_all_roots",
            "d_model": 48,
            "steps": 4,
            "epochs": epochs,
            "n_base_train": n_base_train,
            "n_donor_episodes": n_donor_episodes,
            "clean_blanks": 5,
            "repair_blanks": 8,
            "decoder_fit_steps": 80,
            "decoder_fit_lr": 0.03,
            "decoder_func_weight": 0.25,
            "adapt_lr": 0.04,
            "admissibility_criteria_fit_only": {
                "support_clean_exact_min": 0.50,
                "support_repair_exact_min": 0.05,
                "support_repair_exact_max": 0.85,
                "support_grad_norm_min": 1e-4,
                "max_clean_gross_corruption_pp": 5.0,
            },
        },
        "confirmation_authorized": False,
        "sealed_cohorts_touched": False,
        "fit_roots": [{"root_id": r, "seed": s} for r, s in fit_roots],
        "dev_roots": [{"root_id": r, "seed": s} for r, s in dev_roots],
    }
    ledger_sha = atomic_write_json(out_dir / "root_ledger.json", root_ledger)

    def _make_jobs(root_list: list[tuple[str, int]]) -> list[dict[str, Any]]:
        return [
            {
                "root_id": rid,
                "seed": seed,
                "k": k,
                "m": m,
                "epochs": epochs,
                "n_base_train": n_base_train,
                "n_donor_episodes": n_donor_episodes,
                "target_rel_dose": target_rel_dose,
                "lr": 5.5e-3,
                "donor_lr": 0.015,
                "steps": 4,
                "build_wrong_task": True,
            }
            for rid, seed in root_list
        ]

    # -----------------------------------------------------------------------
    # STAGE 1: OUTER FIT (12 ROOTS) — CONCURRENT CPU PRODUCER + GPU CONSUMER
    # Includes Phase C Native Engineering Verification (fit root 0) & Phase B Localization Ablation (fit roots 0..3)
    # -----------------------------------------------------------------------
    fit_partial_path = out_dir / "fit_roots_partial.json"
    fit_rows: list[dict[str, Any]] = (
        json.loads(fit_partial_path.read_text(encoding="utf-8")) if fit_partial_path.is_file() else []
    )
    fit_done_ids = {r["root_id"] for r in fit_rows}
    loc_partial_path = out_dir / "localization_ablation_partial.json"
    loc_rows: list[dict[str, Any]] = (
        json.loads(loc_partial_path.read_text(encoding="utf-8")) if loc_partial_path.is_file() else []
    )
    loc_done_ids = {r["root_id"] for r in loc_rows}
    eng_path = out_dir / "phase_c_engineering_receipt.json"
    eng_receipt: dict[str, Any] | None = (
        json.loads(eng_path.read_text(encoding="utf-8")) if eng_path.is_file() else None
    )

    t_fit_stage0 = time.monotonic()
    fit_gpu_sum_s = 0.0
    fit_jobs_needed = [
        j for j in _make_jobs(fit_roots)
        if (j["root_id"] not in fit_done_ids)
        or (j["root_id"] in {r[0] for r in fit_roots[:n_loc_roots]} and j["root_id"] not in loc_done_ids)
        or (j["root_id"] == fit_roots[0][0] and eng_receipt is None)
    ]

    fit_queue = BoundedCPUProducerQueue(
        fit_jobs_needed,
        staging_dir / "fit_stage",
        supervisor=supervisor,
        max_workers=max_workers,
        threads_per_worker=threads_per_worker,
        max_ready_roots=max_ready_roots,
    )
    try:
        while fit_queue.has_more():
            manifest = fit_queue.pop_ready_blocking(poll_s=0.35)
            # Verify SHA-256 before GPU load!
            payload = verify_and_load_torch(Path(manifest["payload_path"]), manifest["payload_sha256"])
            rid = payload["root_id"]

            # Phase C Native Engineering Gate on Fit Root 0
            if rid == fit_roots[0][0] and eng_receipt is None:
                m_tmp = reconstruct_model_from_payload(payload, device)
                dec_tmp, _ = fit_single_base_decoder(
                    m_tmp, TARGET_KEY_PRIMARY, payload["B_pca"].to(device), payload["U_res"].to(device),
                    payload["donor_matrix"], np.asarray(payload["donor_bpd_weights"], dtype=np.float64),
                    payload["donor_episodes"], payload["donor_episode_ids"], device,
                    mode="nonlinear", n_fit_steps=40, lr=0.03, func_weight=0.25, steps=4, seed=int(payload["seed"]) + 101,
                )
                eng_receipt = verify_local_decoder_engineering(
                    m_tmp, dec_tmp, TARGET_KEY_PRIMARY, payload["x_adapt_rep"], payload["y_adapt_rep"],
                    steps=4, target_rel_dose=target_rel_dose,
                )
                eng_receipt["fixture_replay"] = fixture_replay
                eng_receipt["root_id"] = rid
                atomic_write_json(eng_path, eng_receipt)
                if not eng_receipt["passed"]:
                    raise RuntimeError(f"Phase C engineering verification FAILED: {json.dumps(eng_receipt, indent=2)}")
                del m_tmp, dec_tmp
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Phase B Localization Ablation on Fit Roots 0..n_loc_roots-1
            if rid in {r[0] for r in fit_roots[:n_loc_roots]} and rid not in loc_done_ids:
                t_loc = time.monotonic()
                loc_res = run_localization_ablation_single_root(
                    payload, device, core_rel_dose=0.01, n_opt_steps=n_opt_steps, steps=4,
                    supervisor=supervisor, worker_pids=fit_queue.active_pids(),
                )
                fit_gpu_sum_s += time.monotonic() - t_loc
                loc_rows.append(loc_res)
                loc_done_ids.add(rid)
                atomic_write_json(loc_partial_path, loc_rows)

            # Outer Fit Tournament
            if rid not in fit_done_ids:
                res = evaluate_root_tournament_gpu(
                    payload, device, k=k, m=m, n_opt_steps=n_opt_steps, target_rel_dose=target_rel_dose,
                    supervisor=supervisor, worker_pids=fit_queue.active_pids(), run_time_matched=True,
                )
                fit_gpu_sum_s += float(res["timing"]["gpu_total_seconds"])
                fit_rows.append(res)
                fit_done_ids.add(rid)
                atomic_write_json(fit_partial_path, fit_rows)

            del payload
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        fit_queue.shutdown()

    fit_stage_wall_s = time.monotonic() - t_fit_stage0
    fit_rows.sort(key=lambda r: r["root_id"])
    fit_summary_arms = _aggregate_arms(fit_rows)
    loc_summary = _aggregate_localization(loc_rows)

    # Freeze strongest outer-fit local competitor BEFORE touching ANY dev root!
    strongest_outer_competitor = max(
        OUTER_COMPETITOR_POOL, key=lambda c: fit_summary_arms[c]["mean_repair_exact_acc"]
    )
    fit_admissible_count = sum(1 for r in fit_rows if r["support_admissibility"]["admissible_fit_only"])
    fit_median_clean = float(np.median([r["support_admissibility"]["support_clean_exact"] for r in fit_rows]))
    fit_median_repair = float(np.median([r["support_admissibility"]["support_repair_exact"] for r in fit_rows]))
    fit_lock = {
        "schema": "BPD-THETA-03/fit-selection-lock/v1",
        "root_ledger_sha256": ledger_sha,
        "n_fit_roots": len(fit_rows),
        "fit_admissible_roots": fit_admissible_count,
        "fit_median_support_clean_exact": round(fit_median_clean, 6),
        "fit_median_support_repair_exact": round(fit_median_repair, 6),
        "outer_competitor_pool": list(OUTER_COMPETITOR_POOL),
        "outer_fit_competitor_scores": {
            c: {
                "mean_repair_exact_acc": fit_summary_arms[c]["mean_repair_exact_acc"],
                "mean_repair_delta_pp": fit_summary_arms[c]["mean_repair_delta_pp"],
                "mean_clean_gross_corruption_pp": fit_summary_arms[c]["mean_clean_gross_corruption_pp"],
            }
            for c in ("nonlinear_bpd", *OUTER_COMPETITOR_POOL, "nonlinear_shuffled_bpd", "dense_local_adamw")
        },
        "locked_strongest_local_competitor": strongest_outer_competitor,
        "primary_contrast_locked": f"nonlinear_bpd vs {strongest_outer_competitor}",
        "fit_queue_stats": fit_queue.stats(),
        "fit_stage_critical_path_wall_seconds": round(fit_stage_wall_s, 3),
        "fit_stage_summed_gpu_seconds": round(fit_gpu_sum_s, 3),
    }
    fit_lock_path = out_dir / "fit_selection_lock.json"
    if fit_lock_path.is_file():
        fit_lock = json.loads(fit_lock_path.read_text(encoding="utf-8"))
        strongest_outer_competitor = str(fit_lock["locked_strongest_local_competitor"])
        fit_lock_sha = hashlib.sha256(fit_lock_path.read_bytes()).hexdigest()
    else:
        fit_lock_sha = atomic_write_json(fit_lock_path, fit_lock)

    # -----------------------------------------------------------------------
    # STAGE 2: INDEPENDENT DEVELOPMENT EVALUATION (12 FRESH DEV ROOTS)
    # -----------------------------------------------------------------------
    dev_partial_path = out_dir / "dev_roots_partial.json"
    dev_rows: list[dict[str, Any]] = (
        json.loads(dev_partial_path.read_text(encoding="utf-8")) if dev_partial_path.is_file() else []
    )
    dev_done_ids = {r["root_id"] for r in dev_rows}
    t_dev_stage0 = time.monotonic()
    dev_gpu_sum_s = 0.0
    dev_jobs_needed = [j for j in _make_jobs(dev_roots) if j["root_id"] not in dev_done_ids]

    dev_queue = BoundedCPUProducerQueue(
        dev_jobs_needed,
        staging_dir / "dev_stage",
        supervisor=supervisor,
        max_workers=max_workers,
        threads_per_worker=threads_per_worker,
        max_ready_roots=max_ready_roots,
    )
    try:
        while dev_queue.has_more():
            manifest = dev_queue.pop_ready_blocking(poll_s=0.35)
            payload = verify_and_load_torch(Path(manifest["payload_path"]), manifest["payload_sha256"])
            rid = payload["root_id"]
            if rid not in dev_done_ids:
                res = evaluate_root_tournament_gpu(
                    payload, device, k=k, m=m, n_opt_steps=n_opt_steps, target_rel_dose=target_rel_dose,
                    supervisor=supervisor, worker_pids=dev_queue.active_pids(), run_time_matched=True,
                )
                dev_gpu_sum_s += float(res["timing"]["gpu_total_seconds"])
                dev_rows.append(res)
                dev_done_ids.add(rid)
                atomic_write_json(dev_partial_path, dev_rows)
            del payload
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        dev_queue.shutdown()

    dev_stage_wall_s = time.monotonic() - t_dev_stage0
    dev_rows.sort(key=lambda r: r["root_id"])
    dev_summary_arms = _aggregate_arms(dev_rows)

    # Statistical family (ITT across all 12 dev roots) + Holm-Bonferroni multiplicity correction
    c_primary = _paired_contrast_stats(dev_rows, "nonlinear_bpd", strongest_outer_competitor, seed=303101)
    c_vs_shuf = _paired_contrast_stats(dev_rows, "nonlinear_bpd", "nonlinear_shuffled_bpd", seed=303102)
    c_vs_unif = _paired_contrast_stats(dev_rows, "nonlinear_bpd", "nonlinear_uniform", seed=303103)
    c_vs_pca = _paired_contrast_stats(dev_rows, "nonlinear_bpd", "local_pca", seed=303104)
    c_vs_llin = _paired_contrast_stats(dev_rows, "nonlinear_bpd", "learned_linear_delta", seed=303105)
    c_vs_wt = _paired_contrast_stats(dev_rows, "nonlinear_bpd", "wrong_task_donor", seed=303106)
    c_vs_tl = _paired_contrast_stats(dev_rows, "nonlinear_bpd", "local_tinylora", seed=303107)

    family_list = [c_primary, c_vs_shuf, c_vs_unif, c_vs_pca]
    holm_p = _holm_bonferroni([c["exact_sign_test_p_two_sided"] for c in family_list])
    for c_obj, hp in zip(family_list, holm_p):
        c_obj["holm_adjusted_p"] = hp

    primary_gross_corr = dev_summary_arms["nonlinear_bpd"]["mean_clean_gross_corruption_pp"]
    primary_passes_gain = bool(c_primary["mean_effect_pp"] >= 10.0)
    primary_passes_corr = bool(primary_gross_corr <= 5.0)

    # Admissible-only sensitivity analysis (strictly secondary to ITT!)
    adm_dev_rows = [r for r in dev_rows if r["support_admissibility"]["admissible_fit_only"]]
    sensitivity_admissible = None
    if len(adm_dev_rows) >= 2 and len(adm_dev_rows) < len(dev_rows):
        sensitivity_admissible = {
            "n_admissible_dev_roots": len(adm_dev_rows),
            "primary_contrast_admissible_only": _paired_contrast_stats(
                adm_dev_rows, "nonlinear_bpd", strongest_outer_competitor, seed=303199
            ),
        }

    # Pinned EvalMath Strict Preflight
    evalmath_res = run_evalmath_preflight(dev_rows, strongest_outer_competitor, out_dir)

    # Concurrency & critical-path summary
    total_wall_s = time.monotonic() - t_pipeline0
    summed_cpu_wall = fit_queue.stats()["summed_cpu_worker_wall_seconds"] + dev_queue.stats()["summed_cpu_worker_wall_seconds"]
    summed_gpu_wall = fit_gpu_sum_s + dev_gpu_sum_s

    receipt = {
        "schema": "BPD-THETA-03/phases-ae-receipt/v1",
        "device": device_str,
        "vramorama_lease_id": lease_info["lease_id"] if lease_info else None,
        "vram_budget": vram_budget,
        "root_ledger_sha256": ledger_sha,
        "fit_selection_lock_sha256": fit_lock_sha,
        "fixture_replay": fixture_replay,
        "phase_c_engineering": eng_receipt,
        "phase_b_localization_summary": loc_summary,
        "phase_b_localization_per_root": loc_rows,
        "outer_fit_lock": fit_lock,
        "outer_fit_summary_by_arm": fit_summary_arms,
        "dev_summary_by_arm_itt": dev_summary_arms,
        "primary_contrast_itt": {
            **c_primary,
            "locked_strongest_local_competitor": strongest_outer_competitor,
            "primary_clean_gross_corruption_pp": primary_gross_corr,
            "primary_clean_cond_corruption_pp": dev_summary_arms["nonlinear_bpd"]["mean_clean_cond_corruption_pp"],
            "registered_minimum_gain_pp": 10.0,
            "registered_max_corruption_pp": 5.0,
            "passes_minimum_gain_10pp": primary_passes_gain,
            "passes_corruption_5pp": primary_passes_corr,
            "pilot_gate_passed": bool(primary_passes_gain and primary_passes_corr),
        },
        "secondary_contrasts_itt": {
            "bpd_vs_shuffled_bpd": c_vs_shuf,
            "bpd_vs_uniform_nonlinear": c_vs_unif,
            "bpd_vs_same_tangent_pca": c_vs_pca,
            "bpd_vs_learned_linear_delta": c_vs_llin,
            "bpd_vs_wrong_task_donor": c_vs_wt,
            "bpd_vs_local_tinylora": c_vs_tl,
        },
        "admissible_only_sensitivity": sensitivity_admissible,
        "evalmath_preflight": evalmath_res,
        "concurrency_and_compute_economics": {
            "total_critical_path_wall_seconds": round(total_wall_s, 3),
            "fit_stage_wall_seconds": round(fit_stage_wall_s, 3),
            "dev_stage_wall_seconds": round(dev_stage_wall_s, 3),
            "summed_cpu_worker_wall_seconds": round(summed_cpu_wall, 3),
            "summed_cpu_thread_seconds_approx": round(summed_cpu_wall * threads_per_worker, 3),
            "summed_gpu_seconds": round(summed_gpu_wall, 3),
            "summed_total_resource_seconds": round(summed_cpu_wall + summed_gpu_wall, 3),
            "overlap_speedup_vs_serial": round((summed_cpu_wall + summed_gpu_wall) / max(total_wall_s, 1e-3), 3),
            "fit_queue": fit_queue.stats(),
            "dev_queue": dev_queue.stats(),
        },
        "telemetry_summary": supervisor.summary(),
        "outer_fit_roots": fit_rows,
        "dev_roots": dev_rows,
    }
    receipt_path = out_dir / "theta03_phases_ae_receipt.json"
    atomic_write_json(receipt_path, receipt)

    print(
        json.dumps(
            {
                "status": "OK",
                "receipt": str(receipt_path),
                "engineering_passed": eng_receipt["passed"],
                "locked_competitor": strongest_outer_competitor,
                "primary_contrast_itt": {
                    "mean_effect_pp": c_primary["mean_effect_pp"],
                    "ci95_pp": c_primary["root_bootstrap_95ci_pp"],
                    "holm_p": c_primary["holm_adjusted_p"],
                    "gross_corr_pp": primary_gross_corr,
                    "pilot_gate_passed": bool(primary_passes_gain and primary_passes_corr),
                },
                "evalmath_verdict": evalmath_res.get("report", {}).get("verdict") if evalmath_res.get("report") else None,
                "evalmath_exit": evalmath_res.get("exit_code"),
                "telemetry": supervisor.summary(),
            },
            indent=2,
        )
    )
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--staging-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--n-fit", type=int, default=12)
    p.add_argument("--n-dev", type=int, default=12)
    p.add_argument("--n-loc-roots", type=int, default=4)
    p.add_argument("--max-workers", type=int, default=2)
    p.add_argument("--threads-per-worker", type=int, default=2)
    p.add_argument("--max-ready-roots", type=int, default=2)
    p.add_argument("--epochs", type=int, default=115)
    p.add_argument("--n-base-train", type=int, default=1536)
    p.add_argument("--n-donor-episodes", type=int, default=32)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--m", type=int, default=8)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--dose", type=float, default=0.01)
    args = p.parse_args()
    run_pipeline(
        out_dir=args.out_dir,
        staging_dir=args.staging_dir,
        device_str=args.device,
        n_fit=args.n_fit,
        n_dev=args.n_dev,
        n_loc_roots=args.n_loc_roots,
        max_workers=args.max_workers,
        threads_per_worker=args.threads_per_worker,
        max_ready_roots=args.max_ready_roots,
        k=args.k,
        m=args.m,
        epochs=args.epochs,
        n_base_train=args.n_base_train,
        n_donor_episodes=args.n_donor_episodes,
        n_opt_steps=args.steps,
        target_rel_dose=args.dose,
    )


if __name__ == "__main__":
    main()
