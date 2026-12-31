"""Phase 1b diagnostic: Compare latent optimizers (Adam sign vs Steepest-Descent SGD vs Sparse SGD) through Theta-200M.

Measures delivered weight-space cosine alignment `cos(-g_W, Delta W)`, realized `rel_frob`, and exact
Basil-1B single-step diffusion loss drop at matched latent L2 step norm across `core_coda_16win`.
"""
from __future__ import annotations

import argparse
import json
import math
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
    compute_basil_diffusion_loss,
    configure_determinism,
    enforce_vram_budget,
    load_basil_native,
    sample_corrupted_batch,
    verify_vramorama_lease,
)
from .eval_datasets import build_basil_theta_datasets
from .train_basil_theta import pretokenize_train_buckets, sample_stratified_macro_batch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--latent-l2", type=float, default=30.0)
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
    guard.check("opt_bench_start")

    lease_info = None
    if not args.skip_lease_check:
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
    enforce_vram_budget(max_vram_gib=3.25)

    ds = build_basil_theta_datasets()
    cfg = BasilRuntimeConfig(
        ckpt_or_repo=str(BASIL_1B_LOCAL),
        revision=BASIL_1B_REV,
        device="cuda",
        dtype="bf16",
        max_seq=1024,
        dynamic_cache=True,
    )
    inf, _, _ = load_basil_native(cfg)
    buckets = pretokenize_train_buckets(inf, ds["train_items"], max_total_len=256)
    target_keys = ["backbone.layers.6.attn_out.weight", "backbone.layers.13.attn_out.weight"]
    bridge = BasilThetaBridge(
        inf,
        target_keys,
        lape_mode="auto",
        lape_seed=17,
        verify_theta_hashes=False,
        guard=guard,
        window_pace_s=0.45,
    )
    macro_batch = sample_stratified_macro_batch(
        buckets, 0, per_primary=4, per_aux=0, train_evals=("lean", "story", "fsm")
    )

    def eval_batch(accumulate_grad: bool = False) -> tuple[float, dict[str, torch.Tensor]]:
        named = dict(inf.model.named_parameters())
        g_w = {k: torch.zeros(named[k].shape, dtype=torch.float32) for k in target_keys}
        if accumulate_grad:
            for k in target_keys:
                named[k].requires_grad_(True)
                named[k].grad = None
        losses = []
        strat = (0.18, 0.42, 0.68, 0.90)
        seen: dict[str, int] = {}
        for mb_i, ex in enumerate(macro_batch):
            gen = torch.Generator(device=inf.device).manual_seed(20261212 + 1009 + mb_i * 37)
            ei = seen.get(ex["eval_name"], 0)
            seen[ex["eval_name"]] = ei + 1
            x0, labels, t_blocks, xt = sample_corrupted_batch(
                ex,
                inf.vocab_size,
                inf.block_size,
                inf.noise,
                gen,
                inf.device,
                t_min=0.05,
                t_max=0.98,
                t_center=strat[ei % 4],
            )
            if accumulate_grad:
                loss, st = compute_basil_diffusion_loss(
                    inf,
                    x0,
                    labels,
                    t_blocks=t_blocks,
                    xt_ids=xt,
                    n_loops=4,
                    use_checkpoint=True,
                    use_loophole=False,
                    noise_seed=20261212 + 313 + mb_i * 19,
                    corrupted_weight=1.5,
                    pad_weight=0.05,
                    answer_weight=1.8,
                )
                (loss / len(macro_batch)).backward()
                for k in target_keys:
                    g_w[k].add_(named[k].grad.detach().cpu().float())
                    named[k].grad = None
            else:
                with torch.no_grad():
                    _, st = compute_basil_diffusion_loss(
                        inf,
                        x0,
                        labels,
                        t_blocks=t_blocks,
                        xt_ids=xt,
                        n_loops=4,
                        use_checkpoint=False,
                        use_loophole=False,
                        noise_seed=20261212 + 313 + mb_i * 19,
                        corrupted_weight=1.5,
                        pad_weight=0.05,
                        answer_weight=1.8,
                    )
            losses.append(st["loss"])
        if accumulate_grad:
            for k in target_keys:
                named[k].requires_grad_(False)
                named[k].grad = None
        return float(sum(losses) / len(losses)), g_w

    loss0, g_w = eval_batch(accumulate_grad=True)
    z_grads = bridge.theta_vjp_from_weight_grads(bridge.z0_windows, g_w, use_checkpoint=True)

    sparse_dz = []
    for g in z_grads:
        thresh = torch.quantile(g.abs().reshape(-1), 0.90)
        sparse_dz.append(torch.where(g.abs() >= thresh, -g, torch.zeros_like(g)))

    candidates = [
        ("steepest_descent_sgd", [-g for g in z_grads]),
        ("adam_sign_step1", [-torch.sign(g) for g in z_grads]),
        ("sparse_top10_sgd", sparse_dz),
    ]

    results: dict[str, Any] = {}
    for name, dz_list in candidates:
        dz_scaled = []
        for gi in (0, 8):
            grp = dz_list[gi : gi + 8]
            nrm = math.sqrt(sum(float(x.pow(2).sum().item()) for x in grp))
            s = args.latent_l2 / max(nrm, 1e-12)
            dz_scaled.extend([x * s for x in grp])
        z_new = [z0 + dz for z0, dz in zip(bridge.z0_windows, dz_scaled)]
        deltas = bridge.decode_deltas_cpu(z_new)
        rel_frob = {}
        cos_map = {}
        for k in target_keys:
            d = deltas[k]
            w0 = bridge.w0_cpu[k]
            rel_frob[k] = round(float(d.norm().item() / w0.norm().item()), 6)
            cos_map[k] = round(
                float((-g_w[k] * d).sum().item() / (g_w[k].norm().item() * d.norm().item() + 1e-12)), 6
            )
            p_mod = bridge.named_params[k]
            p_mod.data.copy_((w0 + d).to(device=p_mod.device, dtype=p_mod.dtype))
        loss1, _ = eval_batch(accumulate_grad=False)
        bridge.restore_base_weights()
        results[name] = {
            "loss0": round(loss0, 6),
            "loss1": round(loss1, 6),
            "loss_delta": round(loss1 - loss0, 6),
            "rel_frob": rel_frob,
            "cos_neg_gW_dW": cos_map,
        }
        print(f"{name:22s} | {json.dumps(results[name])}", flush=True)

    receipt = {
        "schema": "BASIL-THETA-01/optimizer-alignment-benchmark/v1",
        "basil_revision": BASIL_1B_REV,
        "target_keys": target_keys,
        "matched_latent_l2_per_tensor": args.latent_l2,
        "vramorama_lease": lease_info,
        "results": results,
        "telemetry": guard.summary(),
        "status": "PASS",
    }
    args.out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
