"""Track 3: Held-Out Continual-Learning Retention, Zero-Shot Transfer, Guardrail & Triadic Gate Ablation Evaluator.

Evaluates any saved sequential continual-learning checkpoint (`stage1_story`, `stage2_fsm`, `stage3_bool`,
`frozen_base`, or `dose_matched_random_sham`) on native `Rhine-AI/basil-1b` BF16 via live `PyTorchBlockEngine`
(`gated_of`, `R=4`) with automatic `>55 W` thermal pacing and exact domain verifiers.

Supports exact same-checkpoint causal gate ablation (`--gate-mode live|stale|fixed|wrong_state|off`).
Writes ONLY sanitized pass/fail counts, pass_bits, accuracy, and hardware telemetry to Git (ZERO raw prose!).
Full per-task logs stay strictly outside Git in `triad-cl01-runs/eval_logs/`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..basil_theta01.basil_theta_bridge import (
    BASIL_1B_LOCAL,
    BASIL_1B_REV,
    DEFAULT_VRAMORAMA,
    BasilRuntimeConfig,
    BasilThetaBridge,
    SafeThermalGuard,
    configure_determinism,
    enforce_vram_budget,
    load_basil_native,
    verify_vramorama_lease,
)
from ..basil_theta01.eval_basil import evaluate_task_list
from ..basil_theta01.eval_datasets import build_basil_theta_datasets
from .basil_triadic_cl import TRIAD_RUNS_DIR, attach_triadic_controller


def _apply_checkpoint(inf, ckpt_path: Path, *, gate_mode: str, guard: SafeThermalGuard) -> dict[str, Any]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    target_keys = list(ck["target_keys"])
    is_theta = bool(ck["is_theta"])
    named_params = dict(inf.model.named_parameters())

    if is_theta:
        bridge = BasilThetaBridge(
            inf, target_keys, lape_mode="auto", lape_seed=17, use_shell=False,
            theta_device="cuda", verify_theta_hashes=False, guard=guard, window_pace_s=0.30,
        )
        z_params = bridge.make_trainable_latents()
        with torch.no_grad():
            for zp, zs in zip(z_params, ck["z_windows"]):
                zp.copy_(zs.float())
        disp = bridge.apply_latents_to_basil(z_params)
        realized_rf = float(disp["rel_frob"])
        del bridge
        torch.cuda.empty_cache()
    else:
        num_sq = 0.0
        den_sq = 0.0
        with torch.no_grad():
            for k in target_keys:
                w0 = named_params[k].detach().cpu().float()
                d_k = ck["deltas"][k].float()
                named_params[k].data.copy_((w0 + d_k).to(device=named_params[k].device, dtype=named_params[k].dtype))
                num_sq += float(d_k.pow(2).sum().item())
                den_sq += float(w0.pow(2).sum().item())
        realized_rf = math.sqrt(num_sq / max(den_sq, 1e-12))

    triadic_info = None
    if "triadic_state" in ck:
        tcfg = ck["triadic_cfg"]
        triadic = attach_triadic_controller(
            inf, n_experts=tcfg["n_experts"], rank=tcfg["rank"], scale=tcfg["scale"]
        )
        triadic.load_controller_state_dict(ck["triadic_state"])
        triadic.set_gate_mode(gate_mode)
        triadic_info = {
            "attached": True,
            "gate_mode": gate_mode,
            "n_params": triadic.num_controller_params(),
        }

    return {
        "arm": ck.get("arm"),
        "stage_name": ck.get("stage_name"),
        "is_theta": is_theta,
        "realized_rel_frob_pct": round(100.0 * realized_rf, 3),
        "triadic": triadic_info,
    }


def _apply_random_sham(inf, target_rel_frob: float, *, seed: int, guard: SafeThermalGuard) -> dict[str, Any]:
    target_keys = ["backbone.layers.6.attn_out.weight", "backbone.layers.13.attn_out.weight"]
    bridge = BasilThetaBridge(
        inf, target_keys, lape_mode="auto", lape_seed=17, use_shell=False,
        theta_device="cuda", verify_theta_hashes=False, guard=guard, window_pace_s=0.30,
    )
    z_params = bridge.make_trainable_latents()
    g = torch.Generator().manual_seed(seed)
    dirs = [torch.randn(z.shape, generator=g, dtype=torch.float32) for z in z_params]
    # Calibrate latent radius via bounded bisection to match exact realized rel_frob!
    lo, hi = 0.0, 0.12
    realized = 0.0
    for _ in range(4):
        with torch.no_grad():
            for zp, z0, d in zip(z_params, bridge.z0_windows, dirs):
                zp.copy_(z0.float() + hi * d)
        if float(bridge.apply_latents_to_basil(z_params)["rel_frob"]) >= target_rel_frob:
            break
        hi *= 2.0
    for _ in range(6):
        mid = 0.5 * (lo + hi)
        with torch.no_grad():
            for zp, z0, d in zip(z_params, bridge.z0_windows, dirs):
                zp.copy_(z0.float() + mid * d)
        if float(bridge.apply_latents_to_basil(z_params)["rel_frob"]) < target_rel_frob:
            lo = mid
        else:
            hi = mid
    scale = 0.5 * (lo + hi)
    with torch.no_grad():
        for zp, z0, d in zip(z_params, bridge.z0_windows, dirs):
            zp.copy_(z0.float() + scale * d)
    realized = float(bridge.apply_latents_to_basil(z_params)["rel_frob"])
    del bridge
    torch.cuda.empty_cache()
    return {
        "arm": "dose_matched_random_theta_sham",
        "stage_name": "sham",
        "is_theta": True,
        "realized_rel_frob_pct": round(100.0 * realized, 3),
        "triadic": None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", type=str, required=True)
    p.add_argument("--ckpt", type=Path, default=None, help="Path to saved stage ckpt (.pt); omit for frozen_base")
    p.add_argument("--random-sham-rel-frob", type=float, default=None, help="If set, apply dose-matched random Theta sham")
    p.add_argument(
        "--gate-mode",
        type=str,
        default="live",
        choices=("live", "stale", "fixed", "wrong_state", "off"),
    )
    p.add_argument(
        "--suite",
        type=str,
        default="full",
        choices=("full", "cl_only", "gate_ablation"),
        help="full = S1+S2+S3+3 guardrails; cl_only = S1+S2+S3; gate_ablation = S1(16)+S2(16)+S3(16)",
    )
    p.add_argument("--n-test", type=int, default=16)
    p.add_argument("--n-guard", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skip-lease-check", action="store_true")
    args = p.parse_args()

    configure_determinism(cpu_threads=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_dir = TRIAD_RUNS_DIR / "eval_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    guard = SafeThermalGuard(
        soft_temp_c=75.0,
        cool_target_c=72.0,
        hard_temp_c=82.0,
        max_vram_mib=3450.0,
        min_free_ram_gib=2.0,
        log_path=log_dir / f"{args.label}.telemetry.jsonl",
    )
    guard.check("eval_start")

    lease_info = None
    if not args.skip_lease_check:
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
    enforce_vram_budget(max_vram_gib=3.25)

    # 1. Load native Basil-1B BF16
    cfg = BasilRuntimeConfig(
        ckpt_or_repo=str(BASIL_1B_LOCAL),
        revision=BASIL_1B_REV,
        device="cuda",
        dtype="bf16",
        max_seq=1024,
        dynamic_cache=True,
    )
    inf, load_s, _ = load_basil_native(cfg)
    guard.check("after_basil_load")

    # 2. Apply checkpoint or random sham (or keep untouched frozen base)
    if args.random_sham_rel_frob is not None:
        ckpt_meta = _apply_random_sham(inf, args.random_sham_rel_frob, seed=args.seed, guard=guard)
    elif args.ckpt is not None:
        ckpt_meta = _apply_checkpoint(inf, args.ckpt, gate_mode=args.gate_mode, guard=guard)
    else:
        ckpt_meta = {"arm": "frozen_base", "stage_name": "base", "is_theta": False, "realized_rel_frob_pct": 0.0, "triadic": None}

    # 3. Build strictly disjoint held-out evaluation tasks (confirmatory_reserved remains 100% SEALED!)
    ds = build_basil_theta_datasets(n_train_per_eval=96, n_val_per_eval=16, n_test_per_eval=32, include_generalized_bool=True)
    test_tasks = ds["test_tasks"]
    gdev = ds["gauntlet_dev"]

    eval_specs: list[tuple[str, bool, list[Any]]] = [
        ("s1_test_storyworld_think", True, test_tasks["storyworld_hidden_state"][: args.n_test]),
        ("s2_test_fsm_nothink", False, test_tasks["algorithmic_fsm_nothink"][: args.n_test]),
        ("s3_gdev_bool_repair_think", True, gdev["boolean_world_repair"][: args.n_test]),
    ]
    if args.suite == "full":
        eval_specs.extend(
            [
                ("guard_fsm_think", True, gdev["algorithmic_fsm"][: args.n_guard]),
                ("guard_ptr_think", True, gdev["pointer_chasing"][: args.n_guard]),
                ("guard_gsm8k_think", True, gdev["arithmetic_gsm8k"][: args.n_guard]),
            ]
        )

    t0 = time.perf_counter()
    sanitized_evals: dict[str, Any] = {}
    full_evals: dict[str, Any] = {}

    for ev_name, think, tasks in eval_specs:
        res = evaluate_task_list(
            inf, tasks, eval_name=ev_name, think=think, mode="gated_of",
            seed=args.seed, guard=guard, pace_s=0.30,
        )
        full_evals[ev_name] = res
        # Sanitize for Git: drop raw generated strings/details, preserve exact pass_bits, counts, statuses!
        sanitized_evals[ev_name] = {
            "eval_name": ev_name,
            "think": think,
            "n_tasks": res["n_tasks"],
            "n_pass": res["n_pass"],
            "accuracy_pct": res["accuracy_pct"],
            "status_counts": res["status_counts"],
            "mean_generated_tokens": res["mean_generated_tokens"],
            "mean_forward_passes": res["mean_forward_passes"],
            "elapsed_s": res["elapsed_s"],
            "pass_bits": res["pass_bits"],
        }
        print(
            f"[{args.label} | {ev_name:26s}] {res['n_pass']:2d}/{res['n_tasks']:2d} "
            f"({res['accuracy_pct']:5.1f}%) | max_temp={guard.max_temp_c:.1f}C",
            flush=True,
        )

    cl_keys = ("s1_test_storyworld_think", "s2_test_fsm_nothink", "s3_gdev_bool_repair_think")
    guard_keys = ("guard_fsm_think", "guard_ptr_think", "guard_gsm8k_think")
    cl_mean = round(float(np.mean([sanitized_evals[k]["accuracy_pct"] for k in cl_keys])), 2)
    guard_mean = (
        round(float(np.mean([sanitized_evals[k]["accuracy_pct"] for k in guard_keys])), 2)
        if all(k in sanitized_evals for k in guard_keys)
        else None
    )

    receipt = {
        "schema": "BPD-TRIAD-CL-01/native-eval-receipt/v1",
        "label": args.label,
        "suite": args.suite,
        "gate_mode": args.gate_mode,
        "checkpoint_meta": ckpt_meta,
        "cl_mean_pct": cl_mean,
        "guardrail_mean_pct": guard_mean,
        "evals": sanitized_evals,
        "wall_elapsed_s": round(time.perf_counter() - t0, 2),
        "hardware_telemetry": guard.summary(),
        "vramorama_lease_verified": lease_info is not None,
        "confirmatory_reserved_touched": False,
        "raw_generations_omitted_from_git": True,
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (log_dir / f"{args.label}_full.json").write_text(json.dumps(full_evals, indent=2), encoding="utf-8")
    print(f"\n=== EVAL COMPLETE: {args.label} | CL_MEAN={cl_mean:.2f}% | GUARD={guard_mean} ===")


if __name__ == "__main__":
    main()
