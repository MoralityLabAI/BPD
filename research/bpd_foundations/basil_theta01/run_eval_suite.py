"""Resumable exact-verifier evaluation runner for any Basil-1B weight state (base, Theta, direct AdamW, shams)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from .basil_theta_bridge import (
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
from .eval_basil import evaluate_task_list
from .eval_datasets import build_basil_theta_datasets


def build_eval_specs(ds: dict[str, Any], suite: str) -> list[tuple[str, bool, list[Any]]]:
    """Return list of (eval_key, think, tasks) for the requested suite."""
    val = ds["val_tasks"]
    test = ds["test_tasks"]
    gdev = ds["gauntlet_dev"]

    if suite == "val":
        return [
            ("val_lean_think", True, val["lean_proof_step"]),
            ("val_storyworld_think", True, val["storyworld_hidden_state"]),
            ("val_fsm_nothink", False, val["algorithmic_fsm_nothink"]),
        ]
    if suite == "test_and_dev":
        return [
            # Fresh held-out test splits (n=32 each, zero overlap with train/val/gauntlet_dev/conf)
            ("test_lean_think", True, test["lean_proof_step"]),
            ("test_storyworld_think", True, test["storyworld_hidden_state"]),
            ("test_fsm_nothink", False, test["algorithmic_fsm_nothink"]),
            # Official BASIL-GAUNTLET-01 gauntlet_dev splits (n=16 each, unseen during training!)
            ("gdev_lean_think", True, gdev["lean_proof_step"]),
            ("gdev_storyworld_think", True, gdev["storyworld_hidden_state"]),
            ("gdev_fsm_nothink", False, gdev["algorithmic_fsm"]),
            ("gdev_bool_repair_think", True, gdev["boolean_world_repair"]),
            # Untouched collateral retention guardrails (NEVER trained on!)
            ("guard_fsm_think", True, gdev["algorithmic_fsm"]),
            ("guard_ptr_think", True, gdev["pointer_chasing"]),
            ("guard_gsm8k_think", True, gdev["arithmetic_gsm8k"]),
        ]
    if suite == "all":
        return build_eval_specs(ds, "val") + build_eval_specs(ds, "test_and_dev")
    raise ValueError(f"Unknown suite: {suite}")


def load_weight_state_into_basil(inf, ckpt_path: Path | None, guard: SafeThermalGuard) -> dict[str, Any]:
    """Load either frozen base (None), a Theta-200M latent checkpoint, or a direct-weight delta checkpoint."""
    if ckpt_path is None:
        return {"arm_type": "frozen_base", "checkpoint": None, "rel_frob": {}}

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arm_type = payload["arm_type"]
    named_params = dict(inf.model.named_parameters())

    if arm_type in ("theta_latent", "theta_wrong_lape_sham", "theta_random_latent_sham"):
        # Re-decode strictly through real frozen Theta-200M from saved latent z_windows!
        bridge = BasilThetaBridge(
            inf,
            payload["target_keys"],
            lape_mode=payload.get("lape_mode", "auto"),
            lape_seed=int(payload.get("lape_seed", 0)),
            use_shell=bool(payload.get("use_shell", False)),
            theta_device="cuda",
            verify_theta_hashes=False,
            guard=guard,
            window_pace_s=0.8,
        )
        z_windows = [z.float() for z in payload["z_windows"]]
        rel_frob = bridge.apply_decoded_weights(z_windows)
        info = {
            "arm_type": arm_type,
            "checkpoint": str(ckpt_path),
            "target_keys": payload["target_keys"],
            "lape_mode": payload.get("lape_mode", "auto"),
            "use_shell": bool(payload.get("use_shell", False)),
            "step": payload.get("step"),
            "rel_frob": {k: round(v, 6) for k, v in rel_frob.items()},
            "decoded_from_theta_latents": True,
        }
        del bridge
        torch.cuda.empty_cache()
        return info

    if arm_type == "direct_weight_adamw":
        rel_frob: dict[str, float] = {}
        for k, delta in payload["deltas"].items():
            p = named_params[k]
            w0 = p.detach().cpu().float()
            d = delta.float()
            p.data.copy_((w0 + d).to(device=p.device, dtype=p.dtype))
            rel_frob[k] = round(float(d.norm().item() / w0.norm().clamp_min(1e-12).item()), 6)
        return {
            "arm_type": arm_type,
            "checkpoint": str(ckpt_path),
            "target_keys": list(payload["deltas"].keys()),
            "step": payload.get("step"),
            "rel_frob": rel_frob,
            "decoded_from_theta_latents": False,
        }

    raise ValueError(f"Unsupported checkpoint arm_type: {arm_type}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm-name", type=str, required=True)
    p.add_argument("--suite", type=str, default="all", choices=("val", "test_and_dev", "all"))
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skip-lease-check", action="store_true")
    args = p.parse_args()

    configure_determinism(cpu_threads=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    guard = SafeThermalGuard(
        soft_temp_c=76.0,
        cool_target_c=72.0,
        hard_temp_c=82.0,
        max_vram_mib=3450.0,
        min_free_ram_gib=2.0,
        log_path=args.out.with_suffix(".telemetry.jsonl"),
    )
    guard.check("eval_start")

    lease_info = None
    if not args.skip_lease_check:
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
    enforce_vram_budget(max_vram_gib=3.25)

    ds = build_basil_theta_datasets()
    specs = build_eval_specs(ds, args.suite)

    # Resumable load if partial output exists
    existing: dict[str, Any] = {}
    if args.out.is_file():
        try:
            existing = json.loads(args.out.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    eval_results: dict[str, Any] = dict(existing.get("evals", {}))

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

    arm_meta = load_weight_state_into_basil(inf, args.ckpt, guard)
    print(f"[{args.arm_name}] loaded arm: {json.dumps(arm_meta)}", flush=True)

    for eval_key, think, tasks in specs:
        if eval_key in eval_results and eval_results[eval_key].get("n_tasks") == len(tasks):
            r = eval_results[eval_key]
            print(f"  [SKIP] {eval_key:26s}: {r['n_pass']}/{r['n_tasks']} ({r['accuracy_pct']}%)", flush=True)
            continue
        res = evaluate_task_list(
            inf,
            tasks,
            eval_name=eval_key,
            think=think,
            mode="gated_of",
            seed=20261212,
            guard=guard,
            pace_s=0.35,
        )
        eval_results[eval_key] = res
        print(
            f"  [DONE] {eval_key:26s}: {res['n_pass']:2d}/{res['n_tasks']:2d} ({res['accuracy_pct']:5.1f}%) "
            f"| statuses={res['status_counts']} | {res['elapsed_s']:.1f}s",
            flush=True,
        )
        # Atomic incremental save after each eval!
        payload = {
            "schema": "BASIL-THETA-01/eval-suite-receipt/v1",
            "arm_name": args.arm_name,
            "suite": args.suite,
            "basil_revision": BASIL_1B_REV,
            "arm_meta": arm_meta,
            "dataset_manifest": ds["manifest"],
            "vramorama_lease": lease_info,
            "evals": eval_results,
            "telemetry": guard.summary(),
        }
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(args.out)

    print(f"\nCompleted {args.arm_name} -> {args.out} | telemetry={json.dumps(guard.summary())}", flush=True)


if __name__ == "__main__":
    main()
