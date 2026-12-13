"""Track 3: Native Basil-1B 3-Stage Sequential Continual Learning (`Stage 1 -> Stage 2 -> Stage 3`, ZERO replay).

Sequential continual learning stream on `Rhine-AI/basil-1b` (`P2 · C5^4 · D7`, BF16, 4 GiB RTX 3050):
  - Stage 1: `storyworld_hidden_state` (think=True)  -> lock Stage-1 KCCL sensitivity basis `Q_1`
  - Stage 2: `algorithmic_fsm_nothink` (think=False) -> NO Stage-1 replay! Apply KCCL projection against `Q_1`, lock `Q_2`
  - Stage 3: `boolean_world_repair` (disjoint rules) -> NO Stage-1/2 replay! Apply KCCL projection against `[Q_1, Q_2]`

Supported matched arms (identical stage schedule, batch sizes, LR, seeds, thermal guard):
  1. `seq_direct_adamw`              : Sequential direct weight-space AdamW on `layers.6 + layers.13 attn_out`
  2. `seq_theta_naive`               : Sequential frozen `Theta-200M` (`core_coda_16win`), no KCCL, no Triadic controller
  3. `seq_kccl_theta_triadic_teacher`: PRIMARY — frozen `Theta-200M` + Pulled-Back Latent KCCL + Online Triadic Controller
                                       + Live Verifier-Gated `Inkling-2-Mini` Teacher Dialogue!
  4. `seq_kccl_theta_triadic_ungated`: ABLATION — identical architecture trained on matched Unverified/Noisy Teacher Control!
  5. `seq_kccl_theta_triadic_static` : ABLATION — identical architecture trained on static templates (no live teacher dialogue)!
"""
from __future__ import annotations

import argparse
import gc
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
    compute_basil_diffusion_loss,
    configure_determinism,
    enforce_vram_budget,
    load_basil_native,
    sample_corrupted_batch,
    verify_vramorama_lease,
)
from ..basil_theta01.eval_datasets import build_basil_theta_datasets
from ..basil_theta01.train_basil_theta import TARGET_PRESETS, pretokenize_train_buckets
from .basil_triadic_cl import (
    TRIAD_RUNS_DIR,
    KCCLLatentProjector,
    attach_triadic_controller,
    load_teacher_dialogue_buckets,
)

STAGE_SPECS = [
    ("stage1_story", "storyworld_hidden_state", 8),
    ("stage2_fsm", "algorithmic_fsm_nothink", 10),
    ("stage3_bool", "boolean_world_repair", 8),
]


def _flatten_controller_grads(triadic) -> torch.Tensor:
    return torch.cat([p.grad.detach().cpu().float().reshape(-1) for p in triadic.controller_parameters()], dim=0)


def _unflatten_controller_grads(triadic, flat: torch.Tensor) -> None:
    offset = 0
    for p in triadic.controller_parameters():
        n = p.numel()
        p.grad.copy_(flat[offset : offset + n].reshape(p.shape).to(device=p.device, dtype=p.dtype))
        offset += n


def _extract_stage_kccl_subspace(
    inf,
    stage_name: str,
    stage_examples: list[dict[str, Any]],
    *,
    bridge: BasilThetaBridge | None,
    z_params: list[torch.nn.Parameter],
    triadic,
    kccl: KCCLLatentProjector,
    n_probe: int,
    seed: int,
    guard: SafeThermalGuard,
) -> dict[str, Any]:
    """Compute per-example pulled-back Theta latent gradients + Triadic controller gradients on a completed stage."""
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(seed)
    probe_exs = stage_examples[: min(n_probe, len(stage_examples))]
    per_group: dict[str, list[torch.Tensor]] = {}
    if bridge is not None:
        for w_i in range(len(z_params)):
            per_group[f"theta_w{w_i}"] = []
    if triadic is not None:
        per_group["triadic_ctrl"] = []

    named_params = dict(inf.model.named_parameters())
    target_keys = bridge.target_keys if bridge is not None else []

    for idx, ex in enumerate(probe_exs):
        x0, labels, t_blocks, xt = sample_corrupted_batch(
            ex, inf.vocab_size, inf.block_size, inf.noise, rng, device, t_center=0.45, t_jitter=0.05
        )
        for p in inf.model.parameters():
            p.requires_grad_(False)
        for k in target_keys:
            named_params[k].requires_grad_(True)
            named_params[k].grad = None
        if triadic is not None:
            for p_c in triadic.controller_parameters():
                p_c.requires_grad_(True)
                p_c.grad = None

        loss, _ = compute_basil_diffusion_loss(
            inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=4, use_checkpoint=True, noise_seed=seed + idx * 19
        )
        loss.backward()

        if bridge is not None:
            g_w_dict = {k: named_params[k].grad.detach().cpu().float().clone() for k in target_keys}
            for k in target_keys:
                named_params[k].grad = None
                named_params[k].requires_grad_(False)
            z_grads, _ = bridge.backward_theta_vjp(z_params, g_w_dict)
            for w_i, gz in enumerate(z_grads):
                per_group[f"theta_w{w_i}"].append(gz.detach().cpu().float())

        if triadic is not None:
            per_group["triadic_ctrl"].append(_flatten_controller_grads(triadic))
            for p_c in triadic.controller_parameters():
                p_c.grad = None

        del loss
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        time.sleep(0.45)
        guard.check(f"kccl_extract_{stage_name}_{idx}")

    return kccl.add_stage_samples(stage_name, per_group)


def _save_stage_ckpt(
    path: Path,
    *,
    arm: str,
    stage_name: str,
    target_keys: list[str],
    is_theta: bool,
    z_params: list[torch.nn.Parameter],
    delta_params: dict[str, torch.nn.Parameter],
    triadic,
    rel_frob: float,
    meta: dict[str, Any],
) -> None:
    payload: dict[str, Any] = {
        "arm": arm,
        "stage_name": stage_name,
        "target_keys": target_keys,
        "is_theta": is_theta,
        "rel_frob": rel_frob,
        "meta": meta,
    }
    if is_theta:
        payload["z_windows"] = [z.detach().cpu().float().clone() for z in z_params]
    else:
        payload["deltas"] = {k: v.detach().cpu().float().clone() for k, v in delta_params.items()}
    if triadic is not None:
        payload["triadic_state"] = triadic.controller_state_dict()
        payload["triadic_cfg"] = {
            "n_experts": triadic.n_experts,
            "rank": triadic.rank,
            "scale": triadic.scale,
        }
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arm",
        type=str,
        required=True,
        choices=(
            "seq_direct_adamw",
            "seq_theta_naive",
            "seq_kccl_theta_triadic_teacher",
            "seq_kccl_theta_triadic_ungated",
            "seq_kccl_theta_triadic_static",
        ),
    )
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--theta-lr", type=float, default=0.0028)
    p.add_argument("--direct-lr", type=float, default=0.00045)
    p.add_argument("--triadic-lr", type=float, default=0.0025)
    p.add_argument("--kccl-lam", type=float, default=0.06)
    p.add_argument("--kccl-rank", type=int, default=6)
    p.add_argument("--kccl-probes", type=int, default=8)
    p.add_argument("--window-pace-s", type=float, default=0.45)
    p.add_argument("--micro-pace-s", type=float, default=0.75)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skip-lease-check", action="store_true")
    args = p.parse_args()

    configure_determinism(cpu_threads=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    arm_dir = TRIAD_RUNS_DIR / args.arm
    arm_dir.mkdir(parents=True, exist_ok=True)

    guard = SafeThermalGuard(
        soft_temp_c=75.0,
        cool_target_c=72.0,
        hard_temp_c=82.0,
        max_vram_mib=3450.0,
        min_free_ram_gib=2.0,
        log_path=arm_dir / "train.telemetry.jsonl",
    )
    guard.check("train_start")

    lease_info = None
    if not args.skip_lease_check:
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
    enforce_vram_budget(max_vram_gib=3.25)

    # Configure arm flags
    is_theta = args.arm != "seq_direct_adamw"
    use_kccl = args.arm.startswith("seq_kccl_")
    use_triadic = "triadic" in args.arm
    if args.arm == "seq_kccl_theta_triadic_ungated":
        data_source = "ungated_teacher_jsonl"
    elif args.arm == "seq_kccl_theta_triadic_static":
        data_source = "static_templates"
    else:
        data_source = "verified_teacher_jsonl"

    target_keys = TARGET_PRESETS["core_coda_16win"]

    # 1. Load native Basil-1B BF16 on RTX 3050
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

    # 2. Load strictly disjoint sequential training buckets
    if data_source == "verified_teacher_jsonl":
        jsonl_p = TRIAD_RUNS_DIR / "teacher_dialogues_verified.jsonl"
        buckets = load_teacher_dialogue_buckets(inf, jsonl_p, verified_only=True, max_total_len=256)
    elif data_source == "ungated_teacher_jsonl":
        jsonl_p = TRIAD_RUNS_DIR / "teacher_dialogues_ungated_control.jsonl"
        buckets = load_teacher_dialogue_buckets(inf, jsonl_p, verified_only=False, max_total_len=256)
    else:
        ds = build_basil_theta_datasets(n_train_per_eval=48, n_val_per_eval=16, n_test_per_eval=32, include_generalized_bool=True)
        buckets = pretokenize_train_buckets(inf, ds["train_items"], max_total_len=256)

    bucket_counts = {k: len(v) for k, v in buckets.items()}
    print(f"[{args.arm}] data_source={data_source} | buckets={bucket_counts}", flush=True)

    # 3. Initialize frozen Theta-200M bridge (or Direct-Weight AdamW) + optional Triadic Controller + KCCL projector
    named_params = dict(inf.model.named_parameters())
    bridge: BasilThetaBridge | None = None
    z_params: list[torch.nn.Parameter] = []
    w0_direct: dict[str, torch.Tensor] = {}
    delta_params: dict[str, torch.nn.Parameter] = {}

    if is_theta:
        bridge = BasilThetaBridge(
            inf, target_keys, lape_mode="auto", lape_seed=17, use_shell=False,
            theta_device="cuda", verify_theta_hashes=(args.arm == "seq_kccl_theta_triadic_teacher"),
            guard=guard, window_pace_s=args.window_pace_s,
        )
        z_params = bridge.make_trainable_latents()
        opt_main = torch.optim.Adam(z_params, lr=args.theta_lr, betas=(0.9, 0.99))
    else:
        for p_mod in inf.model.parameters():
            p_mod.requires_grad_(False)
        for k in target_keys:
            w0_direct[k] = named_params[k].detach().cpu().float().clone()
            delta_params[k] = torch.nn.Parameter(torch.zeros_like(w0_direct[k]))
        opt_main = torch.optim.Adam(list(delta_params.values()), lr=args.direct_lr, betas=(0.9, 0.99))

    triadic = None
    opt_triadic = None
    if use_triadic:
        triadic = attach_triadic_controller(inf, n_experts=4, rank=8, scale=0.25, seed=args.seed)
        triadic.set_gate_mode("live")
        opt_triadic = torch.optim.Adam(triadic.controller_parameters(), lr=args.triadic_lr, betas=(0.9, 0.99))

    kccl = KCCLLatentProjector(lam=args.kccl_lam, rank_per_stage=args.kccl_rank)

    # 4. Run 3 Sequential Continual-Learning Stages with ZERO Replay!
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(args.seed)
    t0_all = time.perf_counter()
    stage_summaries: list[dict[str, Any]] = []
    global_step = 0

    for st_idx, (stage_name, eval_key, n_steps) in enumerate(STAGE_SPECS):
        exs = buckets.get(eval_key, [])
        if not exs:
            raise RuntimeError(f"No training examples found for {eval_key} in {data_source}")
        # Reset Adam momentum at each new continual stage so prior stage momentum never leaks!
        opt_main = (
            torch.optim.Adam(z_params, lr=args.theta_lr, betas=(0.9, 0.99))
            if is_theta
            else torch.optim.Adam(list(delta_params.values()), lr=args.direct_lr, betas=(0.9, 0.99))
        )
        if use_triadic and triadic is not None:
            opt_triadic = torch.optim.Adam(triadic.controller_parameters(), lr=args.triadic_lr, betas=(0.9, 0.99))

        st_losses: list[float] = []
        st_kccl_rem: list[float] = []
        st_t0 = time.perf_counter()

        for step_i in range(n_steps):
            global_step += 1
            # Warmup + cosine decay within stage
            prog = float(step_i) / max(1, n_steps - 1)
            lr_mult = 0.5 + 0.5 * math.cos(math.pi * prog)
            cur_main_lr = (args.theta_lr if is_theta else args.direct_lr) * (0.25 + 0.75 * lr_mult)
            for pg in opt_main.param_groups:
                pg["lr"] = cur_main_lr
            if opt_triadic is not None:
                for pg in opt_triadic.param_groups:
                    pg["lr"] = args.triadic_lr * (0.25 + 0.75 * lr_mult)

            # Stage A: Apply current weights into Basil-1B
            if is_theta and bridge is not None:
                disp = bridge.apply_latents_to_basil(z_params)
                cur_rf = float(disp["rel_frob"])
            else:
                num_sq = 0.0
                den_sq = 0.0
                with torch.no_grad():
                    for k in target_keys:
                        w_new = w0_direct[k] + delta_params[k].detach()
                        named_params[k].data.copy_(w_new.to(device=named_params[k].device, dtype=named_params[k].dtype))
                        num_sq += float(delta_params[k].detach().pow(2).sum().item())
                        den_sq += float(w0_direct[k].pow(2).sum().item())
                cur_rf = math.sqrt(num_sq / max(den_sq, 1e-12))

            # Stage B: Accumulate gradients over macro-batch (strictly current stage ONLY!)
            for p_mod in inf.model.parameters():
                p_mod.requires_grad_(False)
            for k in target_keys:
                named_params[k].requires_grad_(True)
                named_params[k].grad = None
            if triadic is not None:
                for p_c in triadic.controller_parameters():
                    p_c.requires_grad_(True)
                    p_c.grad = None

            acc_gw = {k: torch.zeros_like(named_params[k], dtype=torch.float32, device="cpu") for k in target_keys}
            batch_losses: list[float] = []
            # Stratified diffusion times across the 4 micro-examples
            t_centers = (0.20, 0.42, 0.65, 0.85)
            for b_i in range(args.batch_size):
                ex = exs[(step_i * args.batch_size + b_i) % len(exs)]
                x0, labels, t_blocks, xt = sample_corrupted_batch(
                    ex, inf.vocab_size, inf.block_size, inf.noise, rng, device,
                    t_center=t_centers[b_i % len(t_centers)], t_jitter=0.07,
                )
                loss, info = compute_basil_diffusion_loss(
                    inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=4,
                    use_checkpoint=True, noise_seed=args.seed + global_step * 37 + b_i,
                    corrupted_weight=1.5, pad_weight=0.05, answer_weight=2.5,
                )
                (loss / float(args.batch_size)).backward()
                batch_losses.append(float(info["loss"]))
                for k in target_keys:
                    if named_params[k].grad is not None:
                        acc_gw[k] += named_params[k].grad.detach().cpu().float()
                        named_params[k].grad = None
                del loss
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                if args.micro_pace_s > 0:
                    time.sleep(args.micro_pace_s)
                guard.check(f"{stage_name}_s{step_i}_b{b_i}")

            for k in target_keys:
                named_params[k].requires_grad_(False)

            # Stage C: Two-Stage Theta VJP (or Direct Weight) + Pulled-Back KCCL Null-Space Projection!
            step_rem_fracs: list[float] = []
            opt_main.zero_grad(set_to_none=True)
            if is_theta and bridge is not None:
                z_grads, _ = bridge.backward_theta_vjp(z_params, acc_gw)
                for w_i, (zp, gz) in enumerate(zip(z_params, z_grads)):
                    g_use = gz.detach().cpu().float()
                    if use_kccl and st_idx > 0:
                        g_use, r_f = kccl.project(f"theta_w{w_i}", g_use, preserve_norm=True)
                        step_rem_fracs.append(r_f)
                    # Mild anchor decay towards z0 (keeps rel_frob in the 2.5-4.8% sweet spot!)
                    g_use = g_use + 0.015 * (zp.detach().cpu().float() - bridge.z0_windows[w_i].cpu().float())
                    zp.grad = g_use.to(device=zp.device, dtype=zp.dtype)
                torch.nn.utils.clip_grad_norm_(z_params, max_norm=1.0)
                opt_main.step()
            else:
                for k in target_keys:
                    g_use = acc_gw[k] + 0.01 * delta_params[k].detach().cpu().float()
                    delta_params[k].grad = g_use.to(device=delta_params[k].device, dtype=delta_params[k].dtype)
                torch.nn.utils.clip_grad_norm_(list(delta_params.values()), max_norm=1.0)
                opt_main.step()

            if use_triadic and triadic is not None and opt_triadic is not None:
                if use_kccl and st_idx > 0:
                    flat_g = _flatten_controller_grads(triadic)
                    flat_proj, r_t = kccl.project("triadic_ctrl", flat_g, preserve_norm=True)
                    _unflatten_controller_grads(triadic, flat_proj)
                    step_rem_fracs.append(r_t)
                torch.nn.utils.clip_grad_norm_(triadic.controller_parameters(), max_norm=1.0)
                opt_triadic.step()
                opt_triadic.zero_grad(set_to_none=True)

            mean_l = float(np.mean(batch_losses))
            mean_rem = float(np.mean(step_rem_fracs)) if step_rem_fracs else 0.0
            st_losses.append(mean_l)
            st_kccl_rem.append(mean_rem)
            print(
                f"[{args.arm} | {stage_name} {step_i+1:2d}/{n_steps}] "
                f"loss={mean_l:.4f} | rel_frob={100*cur_rf:.2f}% | kccl_proj_rem={100*mean_rem:.1f}% "
                f"| temp={guard.max_temp_c:.1f}C",
                flush=True,
            )

        # Apply final stage weights & save stage checkpoint OUTSIDE Git
        if is_theta and bridge is not None:
            final_rf = float(bridge.apply_latents_to_basil(z_params)["rel_frob"])
        else:
            num_sq = sum(float(delta_params[k].detach().pow(2).sum().item()) for k in target_keys)
            den_sq = sum(float(w0_direct[k].pow(2).sum().item()) for k in target_keys)
            final_rf = math.sqrt(num_sq / max(den_sq, 1e-12))

        ckpt_path = arm_dir / f"{stage_name}_ckpt.pt"
        _save_stage_ckpt(
            ckpt_path,
            arm=args.arm,
            stage_name=stage_name,
            target_keys=target_keys,
            is_theta=is_theta,
            z_params=z_params,
            delta_params=delta_params,
            triadic=triadic,
            rel_frob=final_rf,
            meta={"stage_idx": st_idx, "data_source": data_source, "use_kccl": use_kccl, "use_triadic": use_triadic},
        )

        # Extract Stage-s KCCL pulled-back sensitivity subspace for subsequent stages!
        kccl_info = None
        if use_kccl and st_idx < len(STAGE_SPECS) - 1:
            kccl_info = _extract_stage_kccl_subspace(
                inf,
                stage_name,
                exs,
                bridge=bridge,
                z_params=z_params,
                triadic=triadic,
                kccl=kccl,
                n_probe=args.kccl_probes,
                seed=args.seed + st_idx * 997,
                guard=guard,
            )
            print(f"[{args.arm}] Locked KCCL sensitivity basis after {stage_name}", flush=True)

        stage_summaries.append(
            {
                "stage_name": stage_name,
                "eval_key": eval_key,
                "n_steps": n_steps,
                "n_stage_examples": len(exs),
                "start_loss": round(st_losses[0], 4),
                "end_loss": round(st_losses[-1], 4),
                "mean_kccl_removed_grad_energy_pct": round(100.0 * float(np.mean(st_kccl_rem)), 2),
                "end_rel_frob_pct": round(100.0 * final_rf, 3),
                "triadic_last_delta_rel": triadic._last_delta_rel if triadic is not None else 0.0,
                "triadic_last_gate_mean": triadic._last_gate_mean if triadic is not None else [],
                "elapsed_s": round(time.perf_counter() - st_t0, 2),
                "kccl_basis_summary": (
                    {
                        "n_groups": len(kccl_info["groups"]),
                        "mean_captured_energy_frac": round(
                            float(np.mean([g["captured_energy_frac"] for g in kccl_info["groups"].values()])), 4
                        ),
                    }
                    if kccl_info
                    else None
                ),
            }
        )

    receipt = {
        "schema": "BPD-TRIAD-CL-01/native-sequential-train-receipt/v1",
        "arm": args.arm,
        "data_source": data_source,
        "is_theta": is_theta,
        "use_kccl": use_kccl,
        "use_triadic": use_triadic,
        "replay_examples_used": 0,
        "target_keys": target_keys,
        "bucket_counts": bucket_counts,
        "triadic_params": triadic.num_controller_params() if triadic is not None else 0,
        "hyperparams": {
            "batch_size": args.batch_size,
            "theta_lr": args.theta_lr,
            "direct_lr": args.direct_lr,
            "triadic_lr": args.triadic_lr,
            "kccl_lam": args.kccl_lam,
            "kccl_rank": args.kccl_rank,
            "seed": args.seed,
        },
        "stages": stage_summaries,
        "total_elapsed_s": round(time.perf_counter() - t0_all, 2),
        "hardware_telemetry": guard.summary(),
        "vramorama_lease_verified": lease_info is not None,
        "confirmatory_reserved_touched": False,
        "checkpoints_stored_outside_git": True,
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== COMPLETED SEQUENTIAL CL ARM: {args.arm} ===")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
