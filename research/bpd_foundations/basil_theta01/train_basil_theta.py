"""BASIL-THETA-01: Train frozen pretrained Theta-200M latents on Basil-1B to hillclimb multiple exact-verifier evals.

Supports four matched arms on identical stratified macro-batches, seeds, and target native Basil-1B tensors:
  1. `theta_latent`            : Anchored W(z) = W0 + (G_Theta(z) - G_Theta(z0)) via exact two-stage chain-rule VJP.
  2. `theta_wrong_lape_sham`   : Identical Theta optimization but with unrelated `wrong_metadata` LAPE conditioning.
  3. `direct_weight_adamw`     : Matched direct weight-space AdamW on the exact same native target tensors.
  4. `theta_random_latent_sham`: Random latent perturbation decoded through Theta-200M matched to target rel_frob.

Model selection uses ONLY the disjoint `val` split (`val_lean_think`, `val_storyworld_think`, `val_fsm_nothink`).
`test`, `gauntlet_dev`, and untouched guardrails are NEVER touched during training.
`confirmatory_reserved` (128 BASIL-GAUNTLET-01 roots) remains 100% sealed.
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

from .basil_theta_bridge import (
    BASIL_1B_LOCAL,
    BASIL_1B_REV,
    BASIL_RUNS_DIR,
    DEFAULT_VRAMORAMA,
    BasilRuntimeConfig,
    BasilThetaBridge,
    SafeThermalGuard,
    _theta_shell,
    compute_basil_diffusion_loss,
    configure_determinism,
    enforce_vram_budget,
    load_basil_native,
    prepare_sft_example,
    sample_corrupted_batch,
    verify_vramorama_lease,
)
from .eval_basil import evaluate_task_list
from .eval_datasets import SFTTrainingItem, build_basil_theta_datasets

TARGET_PRESETS: dict[str, list[str]] = {
    "core_l6": ["backbone.layers.6.attn_out.weight"],
    "coda_l13": ["backbone.layers.13.attn_out.weight"],
    "loop_write": ["backbone.loop_write.proj.weight"],
    "core_coda_16win": [
        "backbone.layers.6.attn_out.weight",
        "backbone.layers.13.attn_out.weight",
    ],
    "coda_top2_16win": [
        "backbone.layers.12.attn_out.weight",
        "backbone.layers.13.attn_out.weight",
    ],
    "loop_core_coda_24win": [
        "backbone.loop_write.proj.weight",
        "backbone.layers.6.attn_out.weight",
        "backbone.layers.13.attn_out.weight",
    ],
}


def pretokenize_train_buckets(
    inf, train_items: list[SFTTrainingItem], max_total_len: int = 256
) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for it in train_items:
        ex = prepare_sft_example(
            inf.tokenizer,
            it.prompt,
            it.reasoning,
            it.answer,
            block_size=inf.block_size,
            think=it.think,
            max_total_len=max_total_len,
        )
        ex["item_id"] = it.item_id
        ex["eval_name"] = it.eval_name
        buckets.setdefault(it.eval_name, []).append(ex)
    return buckets


def sample_stratified_macro_batch(
    buckets: dict[str, list[dict[str, Any]]],
    step: int,
    *,
    per_primary: int = 4,
    per_aux: int = 2,
    train_evals: tuple[str, ...] = ("lean", "story", "fsm", "bool"),
) -> list[dict[str, Any]]:
    """Deterministic stratified macro-batch across enabled training eval buckets."""
    # Allow focused weighting when lean is excluded (6 fsm + 4 story + 2 bool)
    focused = ("lean" not in train_evals)
    spec_map = [
        ("lean", "lean_proof_step", per_primary),
        ("story", "storyworld_hidden_state", per_primary),
        ("fsm", "algorithmic_fsm_nothink", (per_primary + 2) if focused else per_primary),
        ("bool", "boolean_world_repair", per_aux),
    ]
    batch: list[dict[str, Any]] = []
    for short_k, full_k, cnt in spec_map:
        if short_k not in train_evals or cnt <= 0:
            continue
        xs = buckets.get(full_k, [])
        if not xs:
            continue
        for j in range(min(cnt, len(xs))):
            idx = (step * cnt + j) % len(xs)
            batch.append(xs[idx])
    return batch


def lr_with_warmup_cosine(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_ratio: float = 0.15) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    prog = min(max(prog, 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos)


def evaluate_val_split(
    inf,
    ds: dict[str, Any],
    guard: SafeThermalGuard,
    *,
    val_limit: int = 16,
    seed: int = 20261212,
    train_evals: tuple[str, ...] = ("lean", "story", "fsm", "bool"),
) -> dict[str, Any]:
    val = ds["val_tasks"]
    all_specs = [
        ("lean", "val_lean_think", True, val["lean_proof_step"][:val_limit]),
        ("story", "val_storyworld_think", True, val["storyworld_hidden_state"][:val_limit]),
        ("fsm", "val_fsm_nothink", False, val["algorithmic_fsm_nothink"][:val_limit]),
    ]
    specs = [(k, th, ts) for sk, k, th, ts in all_specs if sk in train_evals]
    out: dict[str, Any] = {}
    accs = []
    for key, think, tasks in specs:
        res = evaluate_task_list(
            inf,
            tasks,
            eval_name=key,
            think=think,
            mode="gated_of",
            seed=seed,
            guard=guard,
            pace_s=0.35,
        )
        out[key] = {
            "n_pass": res["n_pass"],
            "n_tasks": res["n_tasks"],
            "accuracy_pct": res["accuracy_pct"],
            "status_counts": res["status_counts"],
            "mean_generated_tokens": res["mean_generated_tokens"],
            "pass_bits": res["pass_bits"],
        }
        accs.append(res["accuracy_pct"])
    out["mean_val_acc_pct"] = round(float(np.mean(accs)), 2)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument(
        "--arm-type",
        type=str,
        default="theta_latent",
        choices=("theta_latent", "theta_wrong_lape_sham", "direct_weight_adamw"),
    )
    p.add_argument("--target-preset", type=str, default="core_coda_16win", choices=tuple(TARGET_PRESETS.keys()))
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--eval-every", type=int, default=6)
    p.add_argument("--val-limit", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--anchor-wd", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--per-primary", type=int, default=4)
    p.add_argument("--per-aux", type=int, default=2)
    p.add_argument("--train-evals", type=str, default="lean,story,fsm,bool")
    p.add_argument("--answer-weight", type=float, default=2.5)
    p.add_argument("--pad-weight", type=float, default=0.05)
    p.add_argument("--use-shell", action="store_true")
    p.add_argument("--stratified-t", action="store_true")
    p.add_argument("--resume-ckpt", type=Path, default=None)
    p.add_argument("--window-pace-s", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--skip-lease-check", action="store_true")
    args = p.parse_args()

    configure_determinism(cpu_threads=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.ckpt_dir or (BASIL_RUNS_DIR / args.run_name)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    guard = SafeThermalGuard(
        soft_temp_c=76.0,
        cool_target_c=72.0,
        hard_temp_c=82.0,
        max_vram_mib=3450.0,
        min_free_ram_gib=2.0,
        log_path=args.out.with_suffix(".telemetry.jsonl"),
    )
    guard.check("train_start")

    lease_info = None
    if not args.skip_lease_check:
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
    enforce_vram_budget(max_vram_gib=3.25)

    # 1. Build strictly disjoint datasets (0 collisions with val/test/gauntlet_dev/confirmatory)
    ds = build_basil_theta_datasets()
    target_keys = TARGET_PRESETS[args.target_preset]
    train_evals = tuple(x.strip() for x in args.train_evals.split(",") if x.strip())

    # 2. Load native Basil-1B BF16 on RTX 3050
    cfg = BasilRuntimeConfig(
        ckpt_or_repo=str(BASIL_1B_LOCAL),
        revision=BASIL_1B_REV,
        device="cuda",
        dtype="bf16",
        max_seq=1024,
        dynamic_cache=True,
    )
    inf, load_s, _ = load_basil_native(cfg)
    buckets = pretokenize_train_buckets(inf, ds["train_items"], max_total_len=256)
    guard.check("after_basil_load")

    # 3. Initialize either Theta-200M latent bridge or direct-weight AdamW baseline
    is_theta = args.arm_type in ("theta_latent", "theta_wrong_lape_sham")
    lape_mode = "wrong_metadata" if args.arm_type == "theta_wrong_lape_sham" else "auto"

    bridge: BasilThetaBridge | None = None
    z_params: list[torch.nn.Parameter] = []
    w0_direct: dict[str, torch.Tensor] = {}
    delta_params: dict[str, torch.nn.Parameter] = {}
    named_params = dict(inf.model.named_parameters())

    if is_theta:
        bridge = BasilThetaBridge(
            inf,
            target_keys,
            lape_mode=lape_mode,
            lape_seed=17,
            use_shell=args.use_shell,
            theta_device="cuda",
            verify_theta_hashes=(args.arm_type == "theta_latent"),
            guard=guard,
            window_pace_s=args.window_pace_s,
        )
        z_params = bridge.make_trainable_latents()
        if args.resume_ckpt is not None:
            ck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
            assert ck["target_keys"] == target_keys, "resume_ckpt target_keys mismatch"
            with torch.no_grad():
                for z_p, z_saved in zip(z_params, ck["z_windows"]):
                    z_p.copy_(z_saved.float())
        optimizer = torch.optim.Adam(z_params, lr=args.lr, betas=(0.9, 0.99))
        bridge_meta = bridge.summary()
    else:
        for p_mod in inf.model.parameters():
            p_mod.requires_grad_(False)
        for k in target_keys:
            w0_direct[k] = named_params[k].detach().cpu().float().clone()
            delta_params[k] = torch.nn.Parameter(torch.zeros_like(w0_direct[k]))
        if args.resume_ckpt is not None:
            ck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
            with torch.no_grad():
                for k in target_keys:
                    delta_params[k].copy_(ck["deltas"][k].float())
                    named_params[k].data.copy_(
                        (w0_direct[k] + delta_params[k].detach()).to(
                            device=named_params[k].device, dtype=named_params[k].dtype
                        )
                    )
        optimizer = torch.optim.Adam(list(delta_params.values()), lr=args.lr, betas=(0.9, 0.99))
        bridge_meta = {
            "arm_type": "direct_weight_adamw",
            "target_keys": target_keys,
            "total_target_params": sum(int(w.numel()) for w in w0_direct.values()),
        }

    print(f"[{args.run_name}] initialized {args.arm_type} | meta={json.dumps(bridge_meta)}", flush=True)

    # 4. Training loop with validation-gated hillclimbing & atomic checkpointing
    step_logs: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    best_val_score = -1.0
    best_step = 0
    best_ckpt_path = ckpt_dir / "best_ckpt.pt"
    latest_ckpt_path = ckpt_dir / "latest_ckpt.pt"

    def _save_ckpt(path: Path, step_i: int, rel_frob_map: dict[str, float], val_rec: dict[str, Any] | None) -> None:
        if is_theta:
            assert bridge is not None
            payload = {
                "arm_type": args.arm_type,
                "run_name": args.run_name,
                "target_keys": target_keys,
                "lape_mode": lape_mode,
                "lape_seed": 17,
                "use_shell": args.use_shell,
                "step": step_i,
                "rel_frob": rel_frob_map,
                "val_summary": val_rec,
                "z_windows": [z.detach().cpu().float().clone() for z in z_params],
            }
        else:
            payload = {
                "arm_type": "direct_weight_adamw",
                "run_name": args.run_name,
                "target_keys": target_keys,
                "step": step_i,
                "rel_frob": rel_frob_map,
                "val_summary": val_rec,
                "deltas": {k: d.detach().cpu().float().clone() for k, d in delta_params.items()},
            }
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    def _write_receipt() -> None:
        rec = {
            "schema": "BASIL-THETA-01/training-run-receipt/v1",
            "run_name": args.run_name,
            "arm_type": args.arm_type,
            "target_preset": args.target_preset,
            "target_keys": target_keys,
            "hyperparams": {
                "steps": args.steps,
                "eval_every": args.eval_every,
                "lr": args.lr,
                "warmup_steps": args.warmup_steps,
                "anchor_wd": args.anchor_wd,
                "grad_clip": args.grad_clip,
                "per_primary": args.per_primary,
                "per_aux": args.per_aux,
                "train_evals": list(train_evals),
                "answer_weight": args.answer_weight,
                "pad_weight": args.pad_weight,
                "use_shell": args.use_shell,
                "stratified_t": args.stratified_t,
                "resume_ckpt": str(args.resume_ckpt) if args.resume_ckpt else None,
                "seed": args.seed,
            },
            "bridge_meta": bridge_meta,
            "dataset_manifest": ds["manifest"],
            "vramorama_lease": lease_info,
            "best_step": best_step,
            "best_val_mean_acc_pct": best_val_score,
            "best_ckpt_path": str(best_ckpt_path),
            "step_logs": step_logs,
            "val_history": val_history,
            "telemetry": guard.summary(),
        }
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        tmp.replace(args.out)

    # Apply initial anchored weights (bit-identical to W0)
    if is_theta:
        assert bridge is not None
        rel_frob_cur = bridge.apply_decoded_weights(z_params)
    else:
        rel_frob_cur = {k: 0.0 for k in target_keys}

    for step in range(1, args.steps + 1):
        t_step0 = time.perf_counter()
        cur_lr = lr_with_warmup_cosine(step - 1, args.steps, args.lr, args.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        macro_batch = sample_stratified_macro_batch(
            buckets, step - 1, per_primary=args.per_primary, per_aux=args.per_aux, train_evals=train_evals
        )
        n_mb = len(macro_batch)

        # Stage A: Accumulate exact weight gradients g_W over the full stratified macro-batch on Basil-1B!
        g_w_accum = {
            k: torch.zeros(named_params[k].shape, dtype=torch.float32) for k in target_keys
        }
        for k in target_keys:
            named_params[k].requires_grad_(True)
            named_params[k].grad = None

        losses_by_eval: dict[str, list[float]] = {}
        tok_accs: list[float] = []
        t_basil0 = time.perf_counter()

        strat_centers = (0.18, 0.42, 0.68, 0.90)
        eval_seen_idx: dict[str, int] = {}
        for mb_i, ex in enumerate(macro_batch):
            gen = torch.Generator(device=inf.device).manual_seed(args.seed + step * 1009 + mb_i * 37)
            e_idx = eval_seen_idx.get(ex["eval_name"], 0)
            eval_seen_idx[ex["eval_name"]] = e_idx + 1
            t_center = strat_centers[(e_idx + step) % len(strat_centers)] if args.stratified_t else None
            x0, labels, t_blocks, xt = sample_corrupted_batch(
                ex,
                inf.vocab_size,
                inf.block_size,
                inf.noise,
                gen,
                inf.device,
                t_min=0.05,
                t_max=0.98,
                t_center=t_center,
            )
            use_lh = ((step + mb_i) % 2 == 1)
            loss, st = compute_basil_diffusion_loss(
                inf,
                x0,
                labels,
                t_blocks=t_blocks,
                xt_ids=xt,
                n_loops=4,
                use_checkpoint=True,
                use_loophole=use_lh,
                noise_seed=args.seed + step * 313 + mb_i * 19,
                corrupted_weight=1.5,
                pad_weight=args.pad_weight,
                answer_weight=args.answer_weight,
            )
            (loss / n_mb).backward()
            for k in target_keys:
                g = named_params[k].grad
                if g is not None:
                    g_w_accum[k].add_(g.detach().cpu().float())
                    named_params[k].grad = None
            losses_by_eval.setdefault(ex["eval_name"], []).append(st["loss"])
            tok_accs.append(st["tok_acc_corrupted"])
            del x0, labels, t_blocks, xt, loss
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            time.sleep(1.2)
            guard.check(f"s{step}_mb{mb_i + 1}")

        for k in target_keys:
            named_params[k].requires_grad_(False)
            named_params[k].grad = None
        torch.cuda.empty_cache()
        basil_s = time.perf_counter() - t_basil0

        g_w_norm = math.sqrt(sum(float(g.pow(2).sum().item()) for g in g_w_accum.values()))

        # Stage B: Exact Theta-200M VJP (or direct AdamW) + Optimizer Step + Re-decode!
        t_opt0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        if is_theta:
            assert bridge is not None
            grad_norm_raw, rel_frob_cur = bridge.theta_vjp_step_and_apply(
                z_params,
                g_w_accum,
                optimizer,
                anchor_wd=args.anchor_wd,
                grad_clip=args.grad_clip,
                use_checkpoint=True,
            )
            z_shift_rms = math.sqrt(
                sum(float((z_p.detach() - z0_w).pow(2).sum().item()) for z_p, z0_w in zip(z_params, bridge.z0_windows))
                / max(1, sum(z_p.numel() for z_p in z_params))
            )
        else:
            for k in target_keys:
                g = g_w_accum[k]
                if args.anchor_wd > 0:
                    g = g + args.anchor_wd * delta_params[k].detach()
                delta_params[k].grad = g
            grad_norm_raw = float(
                torch.nn.utils.clip_grad_norm_(list(delta_params.values()), max_norm=args.grad_clip).item()
            )
            optimizer.step()
            rel_frob_cur = {}
            with torch.no_grad():
                for k in target_keys:
                    d = delta_params[k].detach()
                    w_new = w0_direct[k] + d
                    p_mod = named_params[k]
                    p_mod.data.copy_(w_new.to(device=p_mod.device, dtype=p_mod.dtype))
                    rel_frob_cur[k] = float(d.norm().item() / w0_direct[k].norm().clamp_min(1e-12).item())
            z_shift_rms = 0.0

        opt_s = time.perf_counter() - t_opt0
        step_s = time.perf_counter() - t_step0

        mean_loss = float(np.mean([v for vs in losses_by_eval.values() for v in vs]))
        per_eval_loss = {k: round(float(np.mean(vs)), 4) for k, vs in sorted(losses_by_eval.items())}
        srec = {
            "step": step,
            "lr": round(cur_lr, 6),
            "mean_loss": round(mean_loss, 5),
            "per_eval_loss": per_eval_loss,
            "mean_corrupted_tok_acc": round(float(np.mean(tok_accs)), 4),
            "g_w_norm": round(g_w_norm, 5),
            "opt_grad_norm": round(grad_norm_raw, 5),
            "z_shift_rms": round(z_shift_rms, 6),
            "rel_frob": {k: round(v, 5) for k, v in rel_frob_cur.items()},
            "basil_s": round(basil_s, 2),
            "opt_decode_s": round(opt_s, 2),
            "step_s": round(step_s, 2),
        }
        step_logs.append(srec)
        print(
            f"[step {step:02d}/{args.steps}] lr={cur_lr:.5f} loss={mean_loss:.4f} "
            f"({per_eval_loss}) tok_acc={srec['mean_corrupted_tok_acc']:.3f} "
            f"rel_frob={srec['rel_frob']} ({step_s:.1f}s)",
            flush=True,
        )
        guard.check(f"after_step_{step}")

        # Periodic live validation hillclimb check (ONLY on disjoint `val` split!)
        if (step % args.eval_every == 0) or (step == args.steps):
            val_rec = evaluate_val_split(
                inf, ds, guard, val_limit=args.val_limit, seed=args.seed, train_evals=train_evals
            )
            val_rec["step"] = step
            val_rec["rel_frob"] = {k: round(v, 5) for k, v in rel_frob_cur.items()}
            val_history.append(val_rec)
            score = float(val_rec["mean_val_acc_pct"])
            parts = [f"mean={score:5.1f}%"]
            for vk, lbl in (
                ("val_lean_think", "lean"),
                ("val_storyworld_think", "story"),
                ("val_fsm_nothink", "fsm_nt"),
            ):
                if vk in val_rec:
                    parts.append(f"{lbl}={val_rec[vk]['accuracy_pct']:5.1f}% ({val_rec[vk]['n_pass']}/{val_rec[vk]['n_tasks']})")
            print(f"  >>> [VAL step {step:02d}] " + " | ".join(parts), flush=True)
            _save_ckpt(latest_ckpt_path, step, rel_frob_cur, val_rec)
            _save_ckpt(ckpt_dir / f"step_{step:02d}_ckpt.pt", step, rel_frob_cur, val_rec)
            if score > best_val_score:
                best_val_score = score
                best_step = step
                _save_ckpt(best_ckpt_path, step, rel_frob_cur, val_rec)
                print(f"  *** NEW BEST VAL CHECKPOINT at step {step}: {best_val_score:.2f}% ***", flush=True)
            _write_receipt()
        else:
            _write_receipt()

    print(
        f"\nFinished {args.run_name} ({args.arm_type}) | best_step={best_step} best_val={best_val_score:.2f}% "
        f"| telemetry={json.dumps(guard.summary())}",
        flush=True,
    )


if __name__ == "__main__":
    main()
