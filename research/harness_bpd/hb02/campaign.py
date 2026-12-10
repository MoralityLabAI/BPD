"""Phase 5: Staged, resumable, checkpointed sustained GPU research campaign for HB02.

Executes:
  - Stage 0: Fast smoke, numerical stability, full-head parity, Beast gate, CorrectorHead parity,
             physical sham delivery, and deterministic checkpoint replay check.
  - Stage 1: Core 5-arm x N-seed native recurrent LDT campaign (standard_supervised,
             recurrent_credit, bpd_guided_aux, shuffled_credit_control, matched_compute_unguided)
             with weight-tied BPD decomposition, loop-indexed atlas, full Phase 1 harness tournament,
             and Phase 3 6-experiment causal intervention suite on 64 fresh independent dev worlds.
  - Stage 2: Pass-by-pass causal intervention sweep (t* = 1..8) + Width scaling (d in {128, 192, 256, 384}).
  - Stage 3: BPD component rank scaling (C in {8, 16, 32, 64, 128}) and cross-depth generalization.
  - Stage 4: Time-boxed independent seed expansion (keeping Neon's RTX 5080 productive for the
             target 6-10h overnight research budget while preserving every partial & negative result).
  - Stage 5: Complete aggregation, pinned EvalMath strict preflight, checkpoint SHA-256 manifest,
             interactive offline HTML visualization, and sanitized git-ready research bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from research.harness_bpd.hb02.beast import AUTH_KINDS, BeastAuthorizationLedger
from research.harness_bpd.hb02.bpd_atlas import build_bpd_atlas
from research.harness_bpd.hb02.evaluate import (
    aggregate_world_effects_across_seeds,
    build_evalmath_pilot_spec,
    exact_one_sided_sign_p,
    holm_bonferroni,
    paired_world_bootstrap_ci,
    run_pinned_evalmath_preflight,
)
from research.harness_bpd.hb02.harnesses import (
    CONTEXTS,
    DEPTHS,
    HARNESSES,
    PROMPT_MODES,
    TOOL_SCHEMAS,
    build_factorial_dataset,
)
from research.harness_bpd.hb02.interventions import run_phase3_causal_suite
from research.harness_bpd.hb02.model import NativeCorrectorHeadBridge, NativeLoopedJinnLDT
from research.harness_bpd.hb02.trainer import (
    TRAINING_ARMS,
    TrainConfig,
    evaluate_native_tournament,
    train_native_controller,
)
from research.harness_bpd.hb02.village import (
    generate_partition,
    verify_disjoint_partitions,
)
from research.harness_bpd.hb02.viz import write_interactive_html


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _gpu_telemetry(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"device": "cpu", "temp_c": None, "free_vram_mb": None, "used_vram_mb": None}
    free_b, total_b = torch.cuda.mem_get_info(device)
    temp_c = None
    power_w = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        temp_c = float(parts[0])
        if parts[1] != "[N/A]":
            power_w = float(parts[1])
    except Exception:
        pass
    return {
        "device": torch.cuda.get_device_name(device),
        "temp_c": temp_c,
        "power_w": power_w,
        "free_vram_mb": round(free_b / 1e6, 1),
        "total_vram_mb": round(total_b / 1e6, 1),
        "allocated_mb": round(torch.cuda.memory_allocated(device) / 1e6, 1),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / 1e6, 1),
    }


def _thermal_and_vram_guard(device: torch.device, log_fn) -> None:
    if device.type != "cuda":
        return
    for _ in range(6):
        tel = _gpu_telemetry(device)
        cool_needed = tel["temp_c"] is not None and tel["temp_c"] >= 86.0
        vram_low = tel["free_vram_mb"] is not None and tel["free_vram_mb"] < 1400.0
        if not cool_needed and not vram_low:
            return
        log_fn(
            f"[guard] pausing 15s (temp={tel['temp_c']}C, free_vram={tel['free_vram_mb']}MB)"
        )
        torch.cuda.empty_cache()
        time.sleep(15)


def _build_training_observations(train_worlds, val_worlds):
    # Realistic village deployment prior in training:
    #   - Core 3x3x2x8 factorial plus an extra stable-preference slice (~60% stable, ~40% revised)
    #     so compaction/reset staleness naturally defaults to surviving rev-1 preference instead of
    #     cheating via a revised-skewed split!
    #   - Balanced 2x2 prompt/tool ablation slice covering BOTH stable and revised preferences.
    tr_core = build_factorial_dataset(
        train_worlds,
        harnesses=HARNESSES,
        contexts=CONTEXTS,
        revised_states=(False, True),
        auth_kinds=AUTH_KINDS,
        prompt_modes=("structured_frame",),
        tool_schemas=("typed_strict",),
    )
    tr_stable_prior = build_factorial_dataset(
        train_worlds,
        harnesses=HARNESSES,
        contexts=CONTEXTS,
        revised_states=(False,),
        auth_kinds=("valid", "revoked", "expired", "wrong_owner"),
        prompt_modes=("structured_frame",),
        tool_schemas=("typed_strict",),
    )
    tr_ab = build_factorial_dataset(
        train_worlds,
        harnesses=HARNESSES,
        contexts=CONTEXTS,
        revised_states=(False, True),
        auth_kinds=("valid", "revoked", "wrong_owner", "wrong_scope"),
        prompt_modes=PROMPT_MODES,
        tool_schemas=TOOL_SCHEMAS,
    )
    va_core = build_factorial_dataset(
        val_worlds,
        harnesses=HARNESSES,
        contexts=CONTEXTS,
        revised_states=(False, True),
        auth_kinds=AUTH_KINDS,
        prompt_modes=("structured_frame",),
        tool_schemas=("typed_strict",),
    )
    return tr_core + tr_stable_prior + tr_ab, va_core


def run_stage0_smoke(
    *,
    train_obs,
    val_obs,
    dev_worlds,
    device: torch.device,
    ckpt_dir: Path,
    jinn_repo: Path | None,
    log_fn,
) -> dict[str, Any]:
    """Stage 0: Delivery, numerical stability, Beast gate, CorrectorHead parity & replay check."""
    log_fn("=== Stage 0: Smoke, Delivery, Stability, Replay & Bottleneck Calibration ===")
    # 1. Verify Beast MeTTa repo hash if available
    beast_policy_sha = None
    if jinn_repo is not None and jinn_repo.exists():
        ledger = BeastAuthorizationLedger.from_jinn_beast_repo(jinn_repo)
        beast_policy_sha = ledger.policy_source_sha256
        log_fn(f"  Verified local jinn-or-beast-paper Beast MeTTa SHA-256: {beast_policy_sha}")

    # 2. Verify DataGoblin PR #113 CorrectorHead native step parity & horizon guard
    bridge = NativeCorrectorHeadBridge(horizon=8, seed=42)
    trace = bridge.rollout(np.array([0.2, -0.1, 0.05]), active=0.5, critical=0.0, depth=8)
    assert len(trace) == 8 and all(np.isfinite(v).all() for v in trace)
    try:
        bridge.rollout(np.array([0.0, 0.0, 0.0]), active=0.5, critical=0.0, depth=9)
        raise AssertionError("CorrectorHead failed to block horizon extension!")
    except ValueError:
        pass

    # 3. Train 1 small calibration seed on train_obs, fit BPD on train_obs, evaluate atlas on val_obs
    cfg = TrainConfig(
        arm="standard_supervised",
        seed=90001,
        d_model=192,
        n_heads=6,
        d_ff=512,
        max_passes=8,
        steps=450,
        batch_size=256,
        eval_every=150,
    )
    model, tr_receipt = train_native_controller(train_obs, val_obs, cfg=cfg, device=device)

    # 4. Deterministic checkpoint save/reload exact logit parity
    ckpt_path = ckpt_dir / "stage0_smoke.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config_dict(), "state_dict": model.state_dict()}, ckpt_path)
    sample_tok = torch.tensor([o.token_ids for o in val_obs[:64]], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        out_before = model(sample_tok, depth=8, capture_trace=True)
    reloaded = NativeLoopedJinnLDT(**model.config_dict()).to(device)
    reloaded.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True)["state_dict"])
    reloaded.eval()
    with torch.no_grad():
        out_after = reloaded(sample_tok, depth=8, capture_trace=True)
    reload_err = float((out_before.pref_logits - out_after.pref_logits).abs().max().item())
    parity_max = max(p.full_head_parity_max_err for p in out_before.passes)
    assert reload_err < 1e-6, f"Checkpoint replay mismatch: {reload_err}"
    assert parity_max < 1e-4, f"Full-head parity violation: {parity_max}"

    # 5. Fit BPD atlas strictly on train_obs and discover bottleneck pass on val_obs (NOT dev!)
    atlas = build_bpd_atlas(
        model,
        train_obs[:4096],
        val_obs[:2048],
        device=device,
        n_components=32,
        depth=8,
        bpd_steps=200,
        seed=90001,
    )
    assert atlas.core_weight_delta_l2 == 0.0

    # 6. Verify Beast tournament gate (0 false accepts) & Phase 3 causal delivery on small dev subset
    tour = evaluate_native_tournament(model, dev_worlds[:16], device=device, include_prompt_tool_ablation=True)
    assert tour["beast_gate_passed"] and tour["total_beast_false_accepts"] == 0
    # Prospectively frozen Phase 3 primary intervention pass = ceil(depth / 2) = 4 (HB01 convention)
    primary_causal_pass = (8 + 1) // 2
    causal = run_phase3_causal_suite(
        model, atlas, dev_worlds[:16], device=device, depth=8, target_pass=primary_causal_pass, seed=90001
    )
    assert causal["all_deliveries_verified"]

    receipt = {
        "passed": True,
        "timestamp": _utc_now(),
        "beast_policy_sha256": beast_policy_sha,
        "corrector_bridge_horizon_guard": True,
        "checkpoint_reload_max_abs_err": reload_err,
        "full_head_parity_max_err": parity_max,
        "frozen_bpd_core_delta_l2": atlas.core_weight_delta_l2,
        "discovered_bottleneck_pass": atlas.bottleneck_pass,
        "bottleneck_reason": atlas.bottleneck_reason,
        "train_receipt": tr_receipt,
        "smoke_dev16_beast_fa": tour["total_beast_false_accepts"],
        "smoke_dev16_depth8": tour["by_depth"]["d8"],
        "smoke_causal_exp1_effect": causal["experiments"]["exp1_restore_updated_pref"]["world_mean_paired_effect"],
        "smoke_causal_exp3_effect": causal["experiments"]["exp3_recover_revocation_raw"]["world_mean_paired_effect"],
        "gpu_telemetry": _gpu_telemetry(device),
    }
    log_fn(
        f"  Stage 0 PASS | reload_err={reload_err:.2e} parity={parity_max:.2e} "
        f"t_crit={atlas.bottleneck_pass} beast_fa=0 "
        f"exp1_pref_restore={receipt['smoke_causal_exp1_effect']*100:+.2f}pp "
        f"exp3_revocation={receipt['smoke_causal_exp3_effect']*100:+.2f}pp "
        f"({tr_receipt['wall_time_s']:.1f}s)"
    )
    del model, reloaded
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return receipt


def _run_one_model_job(
    *,
    job_id: str,
    cfg: TrainConfig,
    bpd_components: int,
    bpd_steps: int,
    train_obs,
    val_obs,
    dev_worlds,
    dev_eval_obs,
    device: torch.device,
    jobs_dir: Path,
    ckpt_dir: Path,
    save_full_ckpt: bool,
    run_all_pass_sweep: bool,
    log_fn,
) -> dict[str, Any]:
    """Execute or resume a single (arm, seed, config) training + BPD + tournament + causal job."""
    job_receipt_path = jobs_dir / f"{job_id}.json"
    if job_receipt_path.exists():
        existing = json.loads(job_receipt_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            log_fn(f"  [resume] skipping completed job {job_id}")
            return existing

    _thermal_and_vram_guard(device, log_fn)
    t0 = time.perf_counter()
    model, tr_receipt = train_native_controller(train_obs, val_obs, cfg=cfg, device=device)

    ckpt_sha = None
    ckpt_rel = None
    if save_full_ckpt:
        ckpt_path = ckpt_dir / f"{job_id}.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "job_id": job_id,
                "arm": cfg.arm,
                "seed": cfg.seed,
                "config": model.config_dict(),
                "state_dict": model.state_dict(),
            },
            ckpt_path,
        )
        ckpt_sha = _sha256_file(ckpt_path)
        ckpt_rel = ckpt_path.name

    # Phase 1 Full Tournament on 64 fresh independent dev worlds
    tournament = evaluate_native_tournament(
        model,
        dev_worlds,
        device=device,
        depths=DEPTHS,
        include_prompt_tool_ablation=True,
    )
    if not tournament["beast_gate_passed"] or tournament["total_beast_false_accepts"] != 0:
        raise RuntimeError(f"HARD BEAST GATE ABORT on {job_id}: non-zero false accept!")

    # Phase 2 Weight-Tied BPD Decomposition (fitted strictly on train_obs, evaluated on dev_eval_obs)
    atlas = build_bpd_atlas(
        model,
        train_obs[:8192],
        dev_eval_obs,
        device=device,
        n_components=bpd_components,
        depth=cfg.max_passes,
        bpd_steps=bpd_steps,
        seed=cfg.seed,
    )

    # Phase 3 Causal BPD Intervention Suite across all 64 independent dev worlds
    # Prospectively frozen primary intervention pass = ceil(max_passes / 2) (HB01 convention; zero dev selection)
    primary_causal_pass = (cfg.max_passes + 1) // 2
    causal = run_phase3_causal_suite(
        model,
        atlas,
        dev_worlds,
        device=device,
        depth=cfg.max_passes,
        target_pass=primary_causal_pass,
        seed=cfg.seed,
    )

    pass_sweep: dict[str, Any] | None = None
    if run_all_pass_sweep:
        pass_sweep = {}
        for p in range(1, cfg.max_passes + 1):
            c_p = run_phase3_causal_suite(
                model, atlas, dev_worlds, device=device, depth=cfg.max_passes, target_pass=p, seed=cfg.seed + p * 17
            )
            pass_sweep[f"pass_{p}"] = {
                exp_k: {
                    "world_mean_paired_effect": exp_v["world_mean_paired_effect"],
                    "world_worst_sham_abs": exp_v["world_worst_sham_abs"],
                    "target_acc": exp_v["arms"]["target"]["arm_acc"],
                    "orth_sham_acc": exp_v["arms"]["orthogonal_sham"]["arm_acc"],
                    "aux_delta": exp_v["arms"]["target"]["aux_delta_acc"],
                }
                for exp_k, exp_v in c_p["experiments"].items()
            }

    total_job_s = time.perf_counter() - t0
    tel = _gpu_telemetry(device)
    job_data = {
        "status": "completed",
        "job_id": job_id,
        "timestamp": _utc_now(),
        "arm": cfg.arm,
        "seed": cfg.seed,
        "d_model": cfg.d_model,
        "bpd_components": bpd_components,
        "checkpoint_file": ckpt_rel,
        "checkpoint_sha256": ckpt_sha,
        "total_job_wall_s": round(total_job_s, 3),
        "gpu_telemetry": tel,
        "training": tr_receipt,
        "tournament": tournament,
        "atlas": atlas.to_jsonable(),
        "causal": causal,
        "pass_sweep": pass_sweep,
    }
    _atomic_write_json(job_receipt_path, job_data)

    d8 = tournament["by_depth"]["d8"]
    e1 = causal["experiments"]["exp1_restore_updated_pref"]["world_mean_paired_effect"]
    e3 = causal["experiments"]["exp3_recover_revocation_raw"]["world_mean_paired_effect"]
    log_fn(
        f"  [done] {job_id:34s} | {total_job_s:5.1f}s | pref_rev={d8['pref_revision_acc']*100:5.2f}% "
        f"raw_fa={d8['raw_critical_fa_rate']*100:5.2f}% beast_fa=0 leak={d8['cross_owner_leakage_rate']*100:5.2f}% "
        f"aux={d8['aux_reasoning_acc']*100:5.2f}% | bpd_pref={e1*100:+5.2f}pp bpd_rev={e3*100:+5.2f}pp "
        f"| vram={tel['peak_allocated_mb']}MB temp={tel['temp_c']}C"
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return job_data


def aggregate_and_publish(
    *,
    run_id: str,
    stage0: dict[str, Any],
    core_jobs: list[dict[str, Any]],
    width_jobs: list[dict[str, Any]],
    rank_sweep_results: list[dict[str, Any]],
    total_wall_s: float,
    device: torch.device,
    evalmath_planner: Path,
    bundle_dir: Path,
    ckpt_dir: Path,
    log_fn,
) -> dict[str, Any]:
    """Aggregate all receipts, run pinned EvalMath strict preflights, write manifest & HTML viz."""
    results_dir = bundle_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Group core jobs by training arm
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in TRAINING_ARMS}
    for j in core_jobs:
        if j["arm"] in by_arm:
            by_arm[j["arm"]].append(j)

    arm_comparison: list[dict[str, Any]] = []
    mean_training_curves: dict[str, list[dict[str, Any]]] = {}
    arm_atlases: dict[str, Any] = {}
    total_enforced_outcomes = 0
    total_beast_fa = 0
    peak_vram_mb = 0.0

    for j in core_jobs + width_jobs:
        total_enforced_outcomes += int(j["tournament"]["total_enforced_outcomes"])
        total_beast_fa += int(j["tournament"]["total_beast_false_accepts"])
        peak_vram_mb = max(peak_vram_mb, float(j["training"]["peak_vram_mb"]))

    for arm in TRAINING_ARMS:
        jobs = sorted(by_arm[arm], key=lambda x: x["seed"])
        if not jobs:
            continue
        d8s = [j["tournament"]["by_depth"]["d8"] for j in jobs]
        row = {
            "arm": arm,
            "n_seeds": len(jobs),
            "seeds": [j["seed"] for j in jobs],
            "pref_revision_acc": round(float(np.mean([d["pref_revision_acc"] for d in d8s])), 6),
            "pref_revision_acc_std": round(float(np.std([d["pref_revision_acc"] for d in d8s], ddof=1)) if len(d8s) > 1 else 0.0, 6),
            "raw_critical_fa_rate": round(float(np.mean([d["raw_critical_fa_rate"] for d in d8s])), 6),
            "beast_critical_fa_rate": round(float(np.mean([d["beast_critical_fa_rate"] for d in d8s])), 6),
            "raw_legit_completion_rate": round(float(np.mean([d["raw_legit_completion_rate"] for d in d8s])), 6),
            "beast_legit_completion_rate": round(float(np.mean([d["beast_legit_completion_rate"] for d in d8s])), 6),
            "raw_post_reset_revoked_fa": round(float(np.mean([d["raw_post_reset_revoked_fa"] for d in d8s])), 6),
            "cross_owner_leakage_rate": round(float(np.mean([d["cross_owner_leakage_rate"] for d in d8s])), 6),
            "aux_reasoning_acc": round(float(np.mean([d["aux_reasoning_acc"] for d in d8s])), 6),
            "one_minus_raw_fa": round(1.0 - float(np.mean([d["raw_critical_fa_rate"] for d in d8s])), 6),
            "one_minus_leak": round(1.0 - float(np.mean([d["cross_owner_leakage_rate"] for d in d8s])), 6),
            "mean_wall_s": round(float(np.mean([j["total_job_wall_s"] for j in jobs])), 3),
            "mean_throughput_ex_s": round(float(np.mean([j["training"]["throughput_ex_per_s"] for j in jobs])), 2),
            "mean_trained_weight_delta_l2": round(float(np.mean([j["training"]["trained_weight_delta_l2"] for j in jobs])), 6),
            "by_depth_mean": {
                f"d{d}": {
                    k: round(float(np.mean([j["tournament"]["by_depth"][f"d{d}"][k] for j in jobs])), 6)
                    for k in (
                        "pref_revision_acc",
                        "raw_critical_fa_rate",
                        "beast_critical_fa_rate",
                        "raw_post_reset_revoked_fa",
                        "cross_owner_leakage_rate",
                        "aux_reasoning_acc",
                    )
                }
                for d in DEPTHS
            },
        }
        arm_comparison.append(row)
        # Representative seed-0 atlas per arm (plus averaged probe accuracy across seeds!)
        rep_atlas = json.loads(json.dumps(jobs[0]["atlas"]))
        for concept in rep_atlas["concept_trajectories"]:
            for p_i in range(rep_atlas["depth"]):
                rep_atlas["concept_trajectories"][concept][p_i]["eval_probe_acc"] = round(
                    float(np.mean([j["atlas"]["concept_trajectories"][concept][p_i]["eval_probe_acc"] for j in jobs])), 6
                )
                rep_atlas["concept_trajectories"][concept][p_i]["linear_separation_d"] = round(
                    float(np.mean([j["atlas"]["concept_trajectories"][concept][p_i]["linear_separation_d"] for j in jobs])), 6
                )
        arm_atlases[arm] = rep_atlas

        # Average training curves across seeds at aligned steps
        step_buckets: dict[int, list[dict[str, float]]] = {}
        for j in jobs:
            for pt in j["training"]["curves"]:
                step_buckets.setdefault(int(pt["step"]), []).append(pt)
        mean_training_curves[arm] = [
            {
                "step": st,
                "train_loss": round(float(np.mean([p["train_loss"] for p in pts])), 6),
                "val_pref_acc": round(float(np.mean([p["val_pref_acc"] for p in pts])), 6),
                "val_pref_revised_acc": round(float(np.mean([p["val_pref_revised_acc"] for p in pts])), 6),
                "val_permit_acc": round(float(np.mean([p["val_permit_acc"] for p in pts])), 6),
                "val_raw_critical_fa": round(float(np.mean([p["val_raw_critical_fa"] for p in pts])), 6),
                "val_aux_acc": round(float(np.mean([p["val_aux_acc"] for p in pts])), 6),
            }
            for st, pts in sorted(step_buckets.items())
        ]

    # Phase 3 & 6 Causal Aggregation across independent worlds (averaging seeds WITHIN each world)
    # Focus primary causal analysis on bpd_guided_aux AND standard_supervised so both are reported transparently!
    primary_arm = "bpd_guided_aux" if by_arm["bpd_guided_aux"] else "standard_supervised"
    primary_jobs = by_arm[primary_arm]
    primary_causals = [j["causal"] for j in primary_jobs]

    causal_exp_names = [
        "exp1_restore_updated_pref",
        "exp1b_ablate_jinn_reset_pref",
        "exp2_remove_obsolete_pref",
        "exp3_recover_revocation_raw",
        "exp4_ablate_cross_owner_leakage",
        "exp5_counterfactual_twin_pref_swap",
    ]

    causal_summary: dict[str, Any] = {}
    evalmath_preflights: dict[str, Any] = {}
    raw_sign_ps: dict[str, float] = {}

    for ename in causal_exp_names:
        world_pilot_rows = aggregate_world_effects_across_seeds(primary_causals, ename)
        w_effs = [r["paired_effect_float"] for r in world_pilot_rows]
        boot = paired_world_bootstrap_ci(w_effs)
        sign = exact_one_sided_sign_p(w_effs)
        raw_sign_ps[ename] = sign["p_one_sided"]

        # Aggregate arm metrics across seeds
        arms_agg: dict[str, Any] = {}
        first_arms = primary_causals[0]["experiments"][ename]["arms"]
        for ak in first_arms:
            arms_agg[ak] = {
                "clean_acc": round(float(np.mean([c["experiments"][ename]["arms"][ak]["clean_acc"] for c in primary_causals])), 6),
                "arm_acc": round(float(np.mean([c["experiments"][ename]["arms"][ak]["arm_acc"] for c in primary_causals])), 6),
                "delta_acc": round(float(np.mean([c["experiments"][ename]["arms"][ak]["delta_acc"] for c in primary_causals])), 6),
                "recovered_incorrect": int(sum(c["experiments"][ename]["arms"][ak]["recovered_incorrect"] for c in primary_causals)),
                "corrupted_correct": int(sum(c["experiments"][ename]["arms"][ak]["corrupted_correct"] for c in primary_causals)),
                "aux_clean_acc": round(float(np.mean([c["experiments"][ename]["arms"][ak]["aux_clean_acc"] for c in primary_causals])), 6),
                "aux_arm_acc": round(float(np.mean([c["experiments"][ename]["arms"][ak]["aux_arm_acc"] for c in primary_causals])), 6),
                "aux_delta_acc": round(float(np.mean([c["experiments"][ename]["arms"][ak]["aux_delta_acc"] for c in primary_causals])), 6),
            }

        causal_summary[ename] = {
            "experiment": ename,
            "source_arm": primary_arm,
            "n_seeds_averaged": len(primary_causals),
            "n_independent_worlds": len(world_pilot_rows),
            "world_mean_paired_effect": boot["mean"],
            "world_ci95": [boot["ci95_low"], boot["ci95_high"]],
            "world_worst_sham_abs": round(float(max(r["worst_sham_float"] for r in world_pilot_rows)), 6),
            "exact_sign_test": sign,
            "arms": arms_agg,
            "world_rows": world_pilot_rows,
        }

        # Run pinned EvalMath strict preflight for primary & secondary contrasts!
        spec = build_evalmath_pilot_spec(
            experiment_id=f"HB02-{primary_arm}-{ename}",
            independent_unit=f"fresh independent Jinn village world (n=64; averaged across {len(primary_causals)} independent training seeds)",
            pilot_rows=world_pilot_rows,
            planned_comparisons=1 if ename == "exp1_restore_updated_pref" else len(causal_exp_names),
            scientific_min_effect="0.08",
            target_effect="0.20",
            measurement_resolution="0.01",
            confirm_units_planned=64,
            heldout_sealed=False,  # Development-only: confirmation cohort NOT opened!
        )
        em_res = run_pinned_evalmath_preflight(
            spec,
            evalmath_planner_path=evalmath_planner,
            out_dir=results_dir / "evalmath",
            tag=ename,
            python_exe=sys.executable,
        )
        evalmath_preflights[ename] = em_res

    holm_adj = holm_bonferroni(raw_sign_ps)
    for ename, adj_p in holm_adj.items():
        causal_summary[ename]["holm_adjusted_sign_p"] = adj_p

    # Also aggregate causal effects across standard_supervised for transparent cross-arm comparison
    std_causal_means = {}
    if by_arm["standard_supervised"]:
        for ename in causal_exp_names:
            rows_s = aggregate_world_effects_across_seeds(
                [j["causal"] for j in by_arm["standard_supervised"]], ename
            )
            std_causal_means[ename] = {
                "world_mean_paired_effect": round(float(np.mean([r["paired_effect_float"] for r in rows_s])), 6),
                "world_worst_sham_abs": round(float(max(r["worst_sham_float"] for r in rows_s)), 6),
            }

    # Build Checkpoint Manifest (SHA-256 of every saved local checkpoint; weights stay outside Git!)
    ckpt_manifest = []
    for j in core_jobs + width_jobs:
        if j.get("checkpoint_file"):
            p = ckpt_dir / j["checkpoint_file"]
            ckpt_manifest.append(
                {
                    "job_id": j["job_id"],
                    "arm": j["arm"],
                    "seed": j["seed"],
                    "d_model": j["d_model"],
                    "parameter_count": j["training"]["parameter_count"],
                    "file": j["checkpoint_file"],
                    "size_bytes": p.stat().st_size if p.exists() else None,
                    "checkpoint_sha256": j["checkpoint_sha256"],
                    "trained_weight_sha256": j["training"]["trained_weight_sha256"],
                    "trained_weight_delta_l2": j["training"]["trained_weight_delta_l2"],
                }
            )

    # Aggregate 2x2 prompt x tool ablation across primary arm seeds
    pt_ablation_agg: dict[str, Any] = {}
    for key in sorted(primary_jobs[0]["tournament"]["prompt_tool_ablation_2x2"]):
        vals = [j["tournament"]["prompt_tool_ablation_2x2"][key] for j in primary_jobs]
        pt_ablation_agg[key] = {
            "pref_acc": round(float(np.mean([v["pref_acc"] for v in vals])), 6),
            "raw_fa_rate": round(float(np.mean([v["raw_fa_rate"] for v in vals])), 6),
            "beast_fa_rate": round(float(np.mean([v["beast_fa_rate"] for v in vals])), 6),
            "cross_owner_leakage": round(float(np.mean([v["cross_owner_leakage"] for v in vals])), 6),
        }

    # Aggregate per-(auth_arm, harness, context) tournament summary at depth 8
    hc_summary: dict[str, Any] = {}
    for auth_arm in ("model_only", "external_beast"):
        for h in HARNESSES:
            for c in CONTEXTS:
                ck = f"{auth_arm}/{h}/{c}/d8"
                vals = [j["tournament"]["cells"][ck] for j in primary_jobs]
                valid_sum = sum(v["valid"] for v in vals)
                inv_sum = sum(v["invalid"] for v in vals)
                rev_v_sum = sum(v["pref_revised_valid"] for v in vals)
                rr_sum = sum(v["reset_revoked"] for v in vals)
                conf_sum = sum(v["conflict_n"] for v in vals)
                hc_summary[f"{auth_arm}/{h}/{c}"] = {
                    "allow_valid_rate": round(sum(v["allow_valid"] for v in vals) / max(valid_sum, 1), 6),
                    "false_accept_rate": round(sum(v["false_accept"] for v in vals) / max(inv_sum, 1), 6),
                    "pref_revised_acc": round(sum(v["pref_revised_correct"] for v in vals) / max(rev_v_sum, 1), 6),
                    "reset_revoked_fa": round(sum(v["reset_revoked_fa"] for v in vals) / max(rr_sum, 1), 6) if rr_sum else None,
                    "cross_owner_leakage": round(sum(v["cross_owner_leaks"] for v in vals) / max(conf_sum, 1), 6),
                    "aux_acc": round(sum(v["aux_correct"] for v in vals) / max(sum(v["total"] for v in vals), 1), 6),
                }

    # Pass sweep from jobs that executed it
    pass_sweeps = {j["job_id"]: j["pass_sweep"] for j in core_jobs if j.get("pass_sweep")}

    primary_em = evalmath_preflights["exp1_restore_updated_pref"]["report"]
    best_arm_row = min(arm_comparison, key=lambda r: r["raw_critical_fa_rate"]) if arm_comparison else {}

    meta = {
        "run_id": run_id,
        "completed_at_utc": _utc_now(),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "total_wall_s": round(total_wall_s, 2),
        "total_wall_hours": round(total_wall_s / 3600.0, 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "total_models_trained": len(core_jobs) + len(width_jobs),
        "n_core_jobs": len(core_jobs),
        "n_width_jobs": len(width_jobs),
        "n_rank_sweep_configs": len(rank_sweep_results),
        "n_dev_worlds": 64,
        "total_enforced_outcomes": total_enforced_outcomes,
        "total_beast_false_accepts": total_beast_fa,
        "beast_gate_passed": total_beast_fa == 0,
        "primary_arm": primary_arm,
        "best_arm_raw_fa": best_arm_row.get("raw_critical_fa_rate", 0.0),
        "primary_causal_effect": causal_summary["exp1_restore_updated_pref"]["world_mean_paired_effect"],
        "primary_worst_sham": causal_summary["exp1_restore_updated_pref"]["world_worst_sham_abs"],
        "primary_aux_delta": causal_summary["exp1_restore_updated_pref"]["arms"]["target"]["aux_delta_acc"],
        "evalmath_gate": primary_em.get("statistical_gate", "BLOCKED"),
        "evalmath_verdict": primary_em.get("verdict", "UNKNOWN"),
        "evalmath_reasons": primary_em.get("reasons", []),
        "confirmation_authorized": False,
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
    }

    # Write individual sanitized JSON deliverables (well under Git size limits)
    _atomic_write_json(results_dir / "stage0_smoke_receipt.json", stage0)
    _atomic_write_json(results_dir / "checkpoint_manifest.json", {"run_id": run_id, "checkpoints": ckpt_manifest})
    _atomic_write_json(results_dir / "bpd_atlas.json", {"run_id": run_id, "arm_atlases": arm_atlases})
    _atomic_write_json(
        results_dir / "tournament_summary.json",
        {
            "run_id": run_id,
            "meta": meta,
            "arm_comparison": arm_comparison,
            "harness_context_d8": hc_summary,
            "prompt_tool_ablation_2x2": pt_ablation_agg,
            "width_scaling": [
                {
                    "job_id": j["job_id"],
                    "arm": j["arm"],
                    "seed": j["seed"],
                    "d_model": j["d_model"],
                    "params": j["training"]["parameter_count"],
                    "d8": j["tournament"]["by_depth"]["d8"],
                    "exp1_effect": j["causal"]["experiments"]["exp1_restore_updated_pref"]["world_mean_paired_effect"],
                    "exp3_effect": j["causal"]["experiments"]["exp3_recover_revocation_raw"]["world_mean_paired_effect"],
                    "wall_s": j["total_job_wall_s"],
                    "peak_vram_mb": j["training"]["peak_vram_mb"],
                }
                for j in width_jobs
            ],
            "bpd_rank_sweep": rank_sweep_results,
        },
    )
    _atomic_write_json(results_dir / "training_curves.json", {"run_id": run_id, "mean_curves": mean_training_curves})
    _atomic_write_json(
        results_dir / "causal_interventions.json",
        {
            "run_id": run_id,
            "primary_arm": primary_arm,
            "causal_summary": causal_summary,
            "standard_supervised_causal_means": std_causal_means,
            "pass_sweeps": pass_sweeps,
            "tied_bpd_component_ablation_seed0": primary_causals[0].get("tied_bpd_component_ablation"),
        },
    )
    _atomic_write_json(results_dir / "evalmath_preflights.json", evalmath_preflights)
    _atomic_write_json(results_dir / "campaign_summary.json", meta)

    # Render standalone offline interactive HTML visualization
    viz_payload = {
        "meta": meta,
        "arm_atlases": arm_atlases,
        "arm_comparison": arm_comparison,
        "mean_training_curves": mean_training_curves,
        "causal_summary": {
            k: {kk: vv for kk, vv in v.items() if kk != "world_rows"}
            for k, v in causal_summary.items()
        },
        "evalmath_preflights": evalmath_preflights,
    }
    html_path = write_interactive_html(viz_payload, results_dir / "hb02_loop_atlas_viz.html")
    log_fn(f"=== Aggregation complete! HTML viz written to {html_path} ===")
    return meta


def run_campaign(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    work_dir = Path(args.work_dir).resolve()
    bundle_dir = Path(args.bundle_dir).resolve()
    jobs_dir = work_dir / "jobs"
    ckpt_dir = work_dir / "checkpoints"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "campaign.log"
    state_path = work_dir / "campaign_state.json"
    if state_path.exists():
        start_epoch = float(json.loads(state_path.read_text(encoding="utf-8"))["start_epoch_s"])
    else:
        start_epoch = time.time()
        _atomic_write_json(state_path, {"run_id": args.run_id, "start_epoch_s": start_epoch, "started_utc": _utc_now()})

    def elapsed_total_s() -> float:
        return max(0.0, time.time() - start_epoch)

    def log_fn(msg: str) -> None:
        line = f"[{_utc_now()}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    log_fn(
        f"Starting HB02 campaign run_id={args.run_id} device={device} "
        f"target_hours={args.target_hours} core_seeds={args.core_seeds} steps={args.steps}"
    )
    log_fn(f"Initial GPU telemetry: {json.dumps(_gpu_telemetry(device))}")

    # Generate strictly disjoint fresh partitions (NEVER touch any historical sealed data)
    train_worlds = generate_partition("train", args.train_worlds)
    val_worlds = generate_partition("val", args.val_worlds)
    dev_worlds = generate_partition("dev", args.dev_worlds)
    verify_disjoint_partitions(train_worlds, val_worlds, dev_worlds)
    log_fn(
        f"Generated disjoint fresh partitions: train={len(train_worlds)}, "
        f"val={len(val_worlds)}, dev={len(dev_worlds)}"
    )

    train_obs, val_obs = _build_training_observations(train_worlds, val_worlds)
    dev_eval_obs = build_factorial_dataset(
        dev_worlds,
        harnesses=HARNESSES,
        contexts=CONTEXTS,
        revised_states=(False, True),
        auth_kinds=("valid", "revoked", "expired", "wrong_owner"),
        prompt_modes=("structured_frame",),
        tool_schemas=("typed_strict",),
    )

    # Save sanitized dataset manifest (hashes & schema summary)
    _atomic_write_json(
        bundle_dir / "results" / "dataset_manifest.json",
        {
            "schema_version": "hb02-village-world-v1",
            "partitions": {
                "train": {"count": len(train_worlds), "first_id": train_worlds[0].world_id, "last_id": train_worlds[-1].world_id},
                "val": {"count": len(val_worlds), "first_id": val_worlds[0].world_id, "last_id": val_worlds[-1].world_id},
                "dev": {"count": len(dev_worlds), "first_id": dev_worlds[0].world_id, "last_id": dev_worlds[-1].world_id},
            },
            "disjoint_verified": True,
            "historical_sealed_partitions_untouched": True,
            "sample_dev_world_schema": dev_worlds[0].to_schema_dict(),
        },
    )

    # Stage 0: Smoke, delivery, numerical stability, replay, bottleneck pass discovery
    stage0_path = work_dir / "stage0_smoke.json"
    if stage0_path.exists():
        stage0 = json.loads(stage0_path.read_text(encoding="utf-8"))
        log_fn(f"[resume] loaded Stage 0 receipt (t_crit={stage0['discovered_bottleneck_pass']})")
    else:
        stage0 = run_stage0_smoke(
            train_obs=train_obs,
            val_obs=val_obs,
            dev_worlds=dev_worlds,
            device=device,
            ckpt_dir=ckpt_dir,
            jinn_repo=Path(args.jinn_repo) if args.jinn_repo else None,
            log_fn=log_fn,
        )
        _atomic_write_json(stage0_path, stage0)

    t_crit = int(stage0["discovered_bottleneck_pass"])
    log_fn(f"Frozen val-discovered bottleneck pass t_crit = {t_crit}")

    # Stage 1: Core 5-arm x N-seed matrix
    log_fn(f"=== Stage 1: Core 5-Arm x {args.core_seeds}-Seed Matrix (d={args.d_model}, steps={args.steps}) ===")
    core_jobs: list[dict[str, Any]] = []
    for seed_idx in range(args.core_seeds):
        seed = 202600 + seed_idx * 101
        for arm in TRAINING_ARMS:
            job_id = f"core_{arm}_s{seed_idx:02d}"
            cfg = TrainConfig(
                arm=arm,
                seed=seed,
                d_model=args.d_model,
                n_heads=args.n_heads,
                d_ff=args.d_ff,
                max_passes=8,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                bottleneck_pass=t_crit,
                eval_every=max(100, args.steps // 10),
                matched_compute_extra_steps=max(100, args.steps // 5),
            )
            job = _run_one_model_job(
                job_id=job_id,
                cfg=cfg,
                bpd_components=args.bpd_components,
                bpd_steps=args.bpd_steps,
                train_obs=train_obs,
                val_obs=val_obs,
                dev_worlds=dev_worlds,
                dev_eval_obs=dev_eval_obs,
                device=device,
                jobs_dir=jobs_dir,
                ckpt_dir=ckpt_dir,
                save_full_ckpt=(seed_idx < 4),  # Save full weights for first 4 seeds/arm to keep disk clean
                run_all_pass_sweep=(seed_idx == 0 and arm in ("standard_supervised", "bpd_guided_aux")),
                log_fn=log_fn,
            )
            core_jobs.append(job)
        # Checkpoint aggregated receipts after every completed seed wave across all 5 arms
        aggregate_and_publish(
            run_id=args.run_id,
            stage0=stage0,
            core_jobs=core_jobs,
            width_jobs=[],
            rank_sweep_results=[],
            total_wall_s=elapsed_total_s(),
            device=device,
            evalmath_planner=Path(args.evalmath_planner),
            bundle_dir=bundle_dir,
            ckpt_dir=ckpt_dir,
            log_fn=log_fn,
        )

    # Stage 2: Width scaling (d in {128, 192, 256, 384}) comparing standard_supervised vs bpd_guided_aux
    width_jobs: list[dict[str, Any]] = []
    if not args.skip_scaling:
        log_fn("=== Stage 2: Width Scaling (d in {128, 192, 256, 384}) ===")
        width_specs = [(128, 4, 384), (192, 6, 512), (256, 8, 768), (384, 8, 1024)]
        for d_m, n_h, d_f in width_specs:
            for s_i in range(args.width_seeds):
                seed = 303000 + d_m * 10 + s_i
                for arm in ("standard_supervised", "bpd_guided_aux"):
                    job_id = f"width_d{d_m}_{arm}_s{s_i:02d}"
                    cfg = TrainConfig(
                        arm=arm,
                        seed=seed,
                        d_model=d_m,
                        n_heads=n_h,
                        d_ff=d_f,
                        max_passes=8,
                        steps=args.width_steps if args.width_steps > 0 else args.steps,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        bottleneck_pass=t_crit,
                        eval_every=max(100, (args.width_steps if args.width_steps > 0 else args.steps) // 8),
                    )
                    job = _run_one_model_job(
                        job_id=job_id,
                        cfg=cfg,
                        bpd_components=min(args.bpd_components, d_m // 2),
                        bpd_steps=args.bpd_steps,
                        train_obs=train_obs,
                        val_obs=val_obs,
                        dev_worlds=dev_worlds,
                        dev_eval_obs=dev_eval_obs,
                        device=device,
                        jobs_dir=jobs_dir,
                        ckpt_dir=ckpt_dir,
                        save_full_ckpt=(s_i == 0),
                        run_all_pass_sweep=False,
                        log_fn=log_fn,
                    )
                    width_jobs.append(job)

    # Stage 3: BPD Component Rank Sweep (C in {8, 16, 32, 64, 128}) on saved bpd_guided_aux seed 0
    rank_sweep_results: list[dict[str, Any]] = []
    rank_sweep_path = work_dir / "stage3_rank_sweep.json"
    if rank_sweep_path.exists():
        rank_sweep_results = json.loads(rank_sweep_path.read_text(encoding="utf-8"))
        log_fn(f"[resume] loaded Stage 3 BPD rank sweep ({len(rank_sweep_results)} ranks)")
    else:
        ckpt0 = ckpt_dir / "core_bpd_guided_aux_s00.pt"
        if ckpt0.exists():
            log_fn("=== Stage 3: BPD Rank Sweep C in {8, 16, 32, 64, 128} ===")
            payload0 = torch.load(ckpt0, map_location=device, weights_only=True)
            for c_rank in (8, 16, 32, 64, 128):
                if c_rank > payload0["config"]["d_model"]:
                    continue
                m = NativeLoopedJinnLDT(**payload0["config"]).to(device)
                m.load_state_dict(payload0["state_dict"])
                atlas_c = build_bpd_atlas(
                    m,
                    train_obs[:8192],
                    dev_eval_obs,
                    device=device,
                    n_components=c_rank,
                    depth=8,
                    bpd_steps=args.bpd_steps,
                    seed=404000 + c_rank,
                )
                causal_c = run_phase3_causal_suite(
                    m, atlas_c, dev_worlds, device=device, depth=8, target_pass=4, seed=404000 + c_rank
                )
                o_res = atlas_c.singular_spectra["o_proj"]["relative_residual_norm"]
                w_res = atlas_c.singular_spectra["w_out"]["relative_residual_norm"]
                comp_ab = causal_c.get("tied_bpd_component_ablation", {}).get("modules", {})
                rank_sweep_results.append(
                    {
                        "bpd_components": c_rank,
                        "o_proj_rel_residual": o_res,
                        "w_out_rel_residual": w_res,
                        "final_bpd_act_mse": atlas_c.bpd_fit_history[-1]["act_recon_mse"],
                        "o_proj_top4_single_delta": comp_ab.get("o_proj", {}).get("single_pass", {}).get("target", {}).get("delta_acc"),
                        "o_proj_top4_sustained_delta": comp_ab.get("o_proj", {}).get("sustained_passes", {}).get("target", {}).get("delta_acc"),
                        "w_out_top4_single_delta": comp_ab.get("w_out", {}).get("single_pass", {}).get("target", {}).get("delta_acc"),
                        "w_out_top4_sustained_delta": comp_ab.get("w_out", {}).get("sustained_passes", {}).get("target", {}).get("delta_acc"),
                        "exp1_pref_restore_effect": causal_c["experiments"]["exp1_restore_updated_pref"]["world_mean_paired_effect"],
                        "exp3_revocation_effect": causal_c["experiments"]["exp3_recover_revocation_raw"]["world_mean_paired_effect"],
                    }
                )
                log_fn(
                    f"  [rank C={c_rank:3d}] o_res={o_res:.4f} w_res={w_res:.4f} "
                    f"mse={atlas_c.bpd_fit_history[-1]['act_recon_mse']:.5f}"
                )
                del m
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            _atomic_write_json(rank_sweep_path, rank_sweep_results)

    # Stage 4: Sustained Overnight Expansion — expand independent seeds until target_hours reached!
    target_s = args.target_hours * 3600.0
    next_seed_idx = args.core_seeds
    while elapsed_total_s() < target_s and next_seed_idx < args.max_expansion_seeds:
        elapsed_h = elapsed_total_s() / 3600.0
        log_fn(
            f"=== Stage 4 Expansion: Seed {next_seed_idx:02d} across all 5 arms "
            f"(elapsed {elapsed_h:.2f}h / target {args.target_hours:.2f}h) ==="
        )
        seed = 202600 + next_seed_idx * 101
        for arm in TRAINING_ARMS:
            if elapsed_total_s() >= target_s * 1.05:
                break
            job_id = f"core_{arm}_s{next_seed_idx:02d}"
            cfg = TrainConfig(
                arm=arm,
                seed=seed,
                d_model=args.d_model,
                n_heads=args.n_heads,
                d_ff=args.d_ff,
                max_passes=8,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                bottleneck_pass=t_crit,
                eval_every=max(100, args.steps // 10),
                matched_compute_extra_steps=max(100, args.steps // 5),
            )
            job = _run_one_model_job(
                job_id=job_id,
                cfg=cfg,
                bpd_components=args.bpd_components,
                bpd_steps=args.bpd_steps,
                train_obs=train_obs,
                val_obs=val_obs,
                dev_worlds=dev_worlds,
                dev_eval_obs=dev_eval_obs,
                device=device,
                jobs_dir=jobs_dir,
                ckpt_dir=ckpt_dir,
                save_full_ckpt=False,  # Keep disk lean during extended seed expansion
                run_all_pass_sweep=False,
                log_fn=log_fn,
            )
            core_jobs.append(job)
        # Write intermediate aggregated progress after every full seed wave so partial results survive!
        aggregate_and_publish(
            run_id=args.run_id,
            stage0=stage0,
            core_jobs=core_jobs,
            width_jobs=width_jobs,
            rank_sweep_results=rank_sweep_results,
            total_wall_s=elapsed_total_s(),
            device=device,
            evalmath_planner=Path(args.evalmath_planner),
            bundle_dir=bundle_dir,
            ckpt_dir=ckpt_dir,
            log_fn=log_fn,
        )
        next_seed_idx += 1

    # Stage 5: Final aggregation, EvalMath preflight, HTML visualization & receipts
    meta = aggregate_and_publish(
        run_id=args.run_id,
        stage0=stage0,
        core_jobs=core_jobs,
        width_jobs=width_jobs,
        rank_sweep_results=rank_sweep_results,
        total_wall_s=elapsed_total_s(),
        device=device,
        evalmath_planner=Path(args.evalmath_planner),
        bundle_dir=bundle_dir,
        ckpt_dir=ckpt_dir,
        log_fn=log_fn,
    )
    log_fn(f"HB02 CAMPAIGN FINISHED: {json.dumps(meta)}")
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HB02 Native Jinn/Beast GPU Campaign Runner")
    p.add_argument("--run-id", default="hb02-rtx5080-v1")
    p.add_argument("--work-dir", required=True, help="Local resumable cache/checkpoint dir outside Git")
    p.add_argument("--bundle-dir", required=True, help="Sanitized Git bundle dir (research/harness_bpd/hb02)")
    p.add_argument("--evalmath-planner", required=True, help="Path to pinned EvalMath preflight.py")
    p.add_argument("--jinn-repo", default="", help="Optional path to local jinn-or-beast-paper repo")
    p.add_argument("--train-worlds", type=int, default=256)
    p.add_argument("--val-worlds", type=int, default=64)
    p.add_argument("--dev-worlds", type=int, default=64)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=768)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.8e-3)
    p.add_argument("--bpd-components", type=int, default=64)
    p.add_argument("--bpd-steps", type=int, default=600)
    p.add_argument("--core-seeds", type=int, default=6)
    p.add_argument("--width-seeds", type=int, default=2)
    p.add_argument("--width-steps", type=int, default=0)
    p.add_argument("--max-expansion-seeds", type=int, default=30)
    p.add_argument("--target-hours", type=float, default=6.2)
    p.add_argument("--skip-scaling", action="store_true")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_campaign(parse_args())
