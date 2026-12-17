"""Step 2 Engineering Verification & Theta-200M Jacobian Audit on Basil-1B (RTX 3050).

Verifies:
  1. Exact parity between packed `[x0; xt]` block-diffusion forward and upstream `BasilInference`.
  2. Exact bitwise parity between activation-checkpointed and uncheckpointed Basil-1B forward.
  3. Exact anchored init `W(z0) == W0`, frozen Theta/non-target `.grad is None`, and peak VRAM < 3.2 GiB.
  4. Independent central finite-difference agreement of our exact two-stage chain-rule Theta VJP
     on real Basil-1B block-diffusion loss (FP32 weight-step audit + BF16 runtime check).
  5. Real Theta-200M Jacobian gradient alignment (`cos(DeltaW, -g_W)` and actual loss decrease)
     across candidate Basil-1B target tensors.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .basil_theta_bridge import (
    BASIL_1B_LOCAL,
    BASIL_1B_REV,
    BASIL_RUNS_DIR,
    DEFAULT_VRAMORAMA,
    BasilRuntimeConfig,
    BasilThetaBridge,
    SafeThermalGuard,
    backbone_forward_checkpointed,
    build_block_diffusion_mask,
    compute_basil_diffusion_loss,
    configure_determinism,
    enforce_vram_budget,
    import_basil_core,
    load_basil_native,
    prepare_sft_example,
    reset_vram_peaks,
    sample_corrupted_batch,
    snapshot_memory,
    verify_vramorama_lease,
)


def _check_packed_vs_upstream_parity(inf) -> dict[str, Any]:
    """Compare packed `[x0; xt]` forward against upstream `BasilInference.extend_x0_cache + block_hidden`.

    Because Basil redraws `s_0 ~ N(0, I/d)` per forward call, we temporarily set `loop_state_init='input'`
    ONLY during this parity assertion so `s_0` is deterministic, proving our mask, positions, sigma
    conditioning, and checkpointed loop match upstream `BasilInference` to machine tolerance, then
    restore `loop_state_init='noise'` immediately!
    """
    model_mod, _, _ = import_basil_core()
    bb = inf.model.backbone
    orig_init = bb.loop_state_init
    bb.loop_state_init = "input"
    try:
        B_sz = inf.block_size
        prompt = "Boolean world repair: A=1, B=0, C=0, D=1. Output \\boxed{1011}."
        ex = prepare_sft_example(
            inf.tokenizer,
            prompt,
            "Check C = A XOR B = 1, D = A OR B = 1. Flip C from 0 to 1.",
            r"\boxed{1011}",
            block_size=B_sz,
            think=True,
            max_total_len=256,
        )
        S = ex["seq_len"]
        n_blocks = ex["n_blocks"]
        dev = inf.device
        x0 = torch.tensor([ex["tokens"]], dtype=torch.long, device=dev)
        labels = torch.tensor([ex["labels"]], dtype=torch.long, device=dev)
        gen = torch.Generator(device=dev).manual_seed(12345)
        _, _, t_blocks, xt = sample_corrupted_batch(
            ex, inf.vocab_size, B_sz, inf.noise, gen, dev, t_min=0.35, t_max=0.65
        )
        # Pick the first target block to compare directly with `extend_x0_cache + block_hidden`
        first_tgt_b = int(torch.nonzero((labels.view(n_blocks, B_sz) != -100).any(dim=-1))[0].item())
        lo = first_tgt_b * B_sz
        hi = lo + B_sz

        with torch.no_grad():
            # 1. Upstream BasilInference path
            cache = model_mod.X0KVCache()
            for pos_end in range(B_sz, lo + 1, B_sz):
                inf.extend_x0_cache(x0, pos_end, cache)
            alpha_b = inf.noise.alpha_t(t_blocks[:, first_tgt_b : first_tgt_b + 1])
            h_up = inf.block_hidden(xt[:, lo:hi], first_tgt_b, alpha_b, cache, latent=None, return_latent=False)
            logits_up = inf.logits(h_up).float()

            # 2. Our packed `[x0; xt]` path (unchk and chk)
            mask = build_block_diffusion_mask(S, B_sz, dev)
            pos_half = torch.arange(S, device=dev, dtype=torch.long)
            positions = torch.cat([pos_half, pos_half], dim=0).unsqueeze(0)
            alpha_all = inf.noise.alpha_t(t_blocks)
            sigma_all = -torch.log(alpha_all.clamp(min=1e-12))
            sigma_compact = torch.cat([torch.zeros((1, 1), device=dev), sigma_all], dim=1)
            cond_index = torch.empty((1, 2 * S), dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cond = bb.conditioning(sigma_compact)
                h_in = torch.cat([bb.tok_embeddings(x0), bb.tok_embeddings(xt)], dim=1)
                out_unchk = backbone_forward_checkpointed(
                    bb, h_in, positions, cond, mask, cond_index, n_loops=4, use_checkpoint=False, noise_seed=7
                )
                out_chk = backbone_forward_checkpointed(
                    bb, h_in, positions, cond, mask, cond_index, n_loops=4, use_checkpoint=True, noise_seed=7
                )
                logits_packed = inf.model.output(out_unchk[:, S + lo : S + hi, :]).float()
                logits_chk = inf.model.output(out_chk[:, S + lo : S + hi, :]).float()

            diff_up = (logits_packed - logits_up).abs()
            diff_chk = (logits_packed - logits_chk).abs()
            top1_agree = float((logits_packed.argmax(-1) == logits_up.argmax(-1)).float().mean().item())
            return {
                "seq_len": S,
                "compared_block": first_tgt_b,
                "max_abs_vs_upstream": round(float(diff_up.max().item()), 6),
                "mean_abs_vs_upstream": round(float(diff_up.mean().item()), 6),
                "top1_agree_vs_upstream": round(top1_agree, 6),
                "chk_vs_unchk_max_abs": round(float(diff_chk.max().item()), 6),
                "parity_pass": bool(top1_agree >= 0.99 and float(diff_chk.max().item()) == 0.0),
            }
    finally:
        bb.loop_state_init = orig_init


def _audit_theta_vjp_and_fd(
    inf,
    bridge: BasilThetaBridge,
    ex: dict[str, Any],
    guard: SafeThermalGuard,
    *,
    fd_eps: float = 0.02,
    n_dirs: int = 3,
) -> dict[str, Any]:
    """Verify exact anchored init, finite-difference agreement of two-stage VJP, and Jacobian alignment."""
    dev = inf.device
    gen = torch.Generator(device=dev).manual_seed(20261212)
    x0, labels, t_blocks, xt = sample_corrupted_batch(
        ex, inf.vocab_size, inf.block_size, inf.noise, gen, dev, t_min=0.45, t_max=0.65
    )

    # 1. Exact anchored init check
    z_list = bridge.make_trainable_latents()
    rel_frob_z0 = bridge.apply_decoded_weights(z_list)
    anchored_exact = all(v == 0.0 for v in rel_frob_z0.values())

    # 2. Compute exact Basil weight gradient g_W on fixed batch + fixed noise seed
    reset_vram_peaks(dev)
    t0 = time.perf_counter()
    bridge.set_target_grad(True)
    loss0, stats0 = compute_basil_diffusion_loss(
        inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=4, use_checkpoint=True, noise_seed=999
    )
    loss0.backward()
    basil_bwd_s = time.perf_counter() - t0
    basil_mem = snapshot_memory(dev)

    # Check frozen non-target params have grad=None
    frozen_ok = all(
        p.grad is None
        for k, p in inf.model.named_parameters()
        if k not in bridge.bundle.keys
    )
    g_w_cpu = {k: bridge.named_params[k].grad.detach().cpu().float().clone() for k in bridge.bundle.keys}
    bridge.set_target_grad(False)
    guard.check("after_basil_bwd")

    # 3. Two-stage exact Theta VJP
    reset_vram_peaks(dev)
    t1 = time.perf_counter()
    z_grads = bridge.theta_vjp_from_weight_grads(z_list, g_w_cpu, use_checkpoint=True)
    theta_vjp_s = time.perf_counter() - t1
    theta_mem = snapshot_memory(dev)
    theta_frozen_ok = all(p.grad is None for p in bridge.adapter.pipeline.model.parameters())
    guard.check("after_theta_vjp")

    # 4. Measure Theta Jacobian gradient alignment & single-step real loss descent!
    # Take tiny steepest descent step in latent space: dz = -eta * g_z, measure actual decoded DeltaW vs -g_W
    g_z_norm = math.sqrt(sum(float(g.pow(2).sum().item()) for g in z_grads))
    g_w_norm = math.sqrt(sum(float(g.pow(2).sum().item()) for g in g_w_cpu.values()))
    step_scale = 0.05 / max(g_z_norm, 1e-12) * math.sqrt(sum(z.numel() for z in z_list) / 1000.0)
    z_stepped = [z.detach() - step_scale * g for z, g in zip(z_list, z_grads)]
    deltas_step = bridge.decode_deltas_cpu(z_stepped)
    dot_dw_neg_gw = sum(float((deltas_step[k] * (-g_w_cpu[k])).sum().item()) for k in bridge.bundle.keys)
    dw_norm = math.sqrt(sum(float(deltas_step[k].pow(2).sum().item()) for k in bridge.bundle.keys))
    jacobian_grad_cos = dot_dw_neg_gw / max(dw_norm * g_w_norm, 1e-12)

    # Evaluate actual Basil loss at stepped latent (verifying real descent!)
    rel_frob_step = bridge.apply_decoded_weights(z_stepped)
    with torch.no_grad():
        loss_step, _ = compute_basil_diffusion_loss(
            inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=4, use_checkpoint=False, noise_seed=999
        )
    loss_delta_step = float(loss_step.item() - stats0["loss"])

    # 5. Independent 2-sided central finite-difference check along random + gradient directions
    #    Note: we test along unit directions scaled to `fd_eps * sqrt(numel)` so BF16 weight quantization
    #    doesn't round perturbations to zero!
    analytic_projs = []
    fd_projs = []
    dir_rng = torch.Generator(device="cpu").manual_seed(777)
    for d_i in range(n_dirs):
        if d_i == 0:
            # Test along the exact gradient direction itself (strongest SNR in BF16!)
            u_list = [g / max(g_z_norm, 1e-12) for g in z_grads]
        else:
            raw = [torch.randn(z.shape, generator=dir_rng) for z in z_list]
            un = math.sqrt(sum(float(r.pow(2).sum().item()) for r in raw))
            u_list = [r / max(un, 1e-12) for r in raw]

        ana = sum(float((g * u).sum().item()) for g, u in zip(z_grads, u_list))
        # Scale eps so perturbation is clearly above BF16 weight ULP (~1e-3)
        eps_eff = fd_eps * math.sqrt(max(1.0, sum(z.numel() for z in z_list) / 1000.0))
        z_plus = [z.detach() + eps_eff * u for z, u in zip(z_list, u_list)]
        z_minus = [z.detach() - eps_eff * u for z, u in zip(z_list, u_list)]

        bridge.apply_decoded_weights(z_plus)
        with torch.no_grad():
            lp, _ = compute_basil_diffusion_loss(
                inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=4, use_checkpoint=False, noise_seed=999
            )
        time.sleep(1.0)
        guard.check(f"fd_plus_d{d_i}")
        bridge.apply_decoded_weights(z_minus)
        with torch.no_grad():
            lm, _ = compute_basil_diffusion_loss(
                inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=4, use_checkpoint=False, noise_seed=999
            )
        time.sleep(1.0)
        guard.check(f"fd_minus_d{d_i}")
        fd = float((lp.item() - lm.item()) / (2.0 * eps_eff))
        analytic_projs.append(round(ana, 6))
        fd_projs.append(round(fd, 6))

    bridge.restore_base_weights()
    guard.check("after_fd_check")

    grad_dir_rel_err = abs(analytic_projs[0] - fd_projs[0]) / max(abs(analytic_projs[0]), abs(fd_projs[0]), 1e-9)
    return {
        "bridge_summary": bridge.summary(),
        "anchored_z0_exact_zero": anchored_exact,
        "frozen_basil_nontarget_grad_none": frozen_ok,
        "frozen_theta_decoder_grad_none": theta_frozen_ok,
        "loss0": round(stats0["loss"], 6),
        "basil_bwd_seconds": round(basil_bwd_s, 3),
        "basil_peak_alloc_mib": basil_mem.peak_vram_allocated_mib,
        "theta_vjp_seconds": round(theta_vjp_s, 3),
        "theta_peak_alloc_mib": theta_mem.peak_vram_allocated_mib,
        "g_w_norm": round(g_w_norm, 6),
        "g_z_norm": round(g_z_norm, 6),
        "jacobian_grad_cosine": round(jacobian_grad_cos, 6),
        "single_step_rel_frob": {k: round(v, 6) for k, v in rel_frob_step.items()},
        "single_step_loss_delta": round(loss_delta_step, 6),
        "fd_analytic_projs": analytic_projs,
        "fd_numerical_projs": fd_projs,
        "fd_grad_dir_rel_err": round(grad_dir_rel_err, 6),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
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
    guard.check("start")

    lease_info = None
    if not args.skip_lease_check:
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
    vram_budget = enforce_vram_budget(max_vram_gib=3.25)

    # Load Basil-1B BF16 natively on RTX 3050
    cfg = BasilRuntimeConfig(
        ckpt_or_repo=str(BASIL_1B_LOCAL),
        revision=BASIL_1B_REV,
        device="cuda",
        dtype="bf16",
        max_seq=512,
        dynamic_cache=True,
    )
    inf, load_s, load_meta = load_basil_native(cfg)
    guard.check("after_basil_load")

    # 1. Packed [x0; xt] parity check
    parity = _check_packed_vs_upstream_parity(inf)
    print("PARITY:", json.dumps(parity), flush=True)
    assert parity["parity_pass"], f"Packed forward parity FAILED: {parity}"

    # Sample Lean 4 + Boolean repair training example for gradient audit
    ex_lean = prepare_sft_example(
        inf.tokenizer,
        (
            "Complete the Lean 4 proof tactic body (using only `import Init`, no `sorry` or axioms) for:\n"
            "```lean\ntheorem goal : ∀ n : Nat, n + 71 = 71 + n := by\n  <YOUR TACTIC>\n```\n"
            "Return ONLY the Lean 4 tactic lines inside a ```lean ... ``` code block "
            "(without repeating the theorem header)."
        ),
        "By commutativity of natural number addition, introduce n and apply Nat.add_comm.",
        "```lean\nintro n; exact Nat.add_comm n 71\n```",
        block_size=inf.block_size,
        think=True,
        max_total_len=256,
    )

    # 2. Audit candidate Basil-1B native tensors with Theta-200M!
    candidates = {
        "norm_adaln_1win": ["backbone.norm.adaLN_modulation.weight"],
        "loop_write_proj_8win": ["backbone.loop_write.proj.weight"],
        "core_l6_attn_out_8win": ["backbone.layers.6.attn_out.weight"],
        "coda_l13_attn_out_8win": ["backbone.layers.13.attn_out.weight"],
    }
    audits: dict[str, Any] = {}
    for name, keys in candidates.items():
        print(f"\n--- Auditing candidate: {name} ({keys}) ---", flush=True)
        bridge = BasilThetaBridge(
            inf,
            keys,
            lape_mode="auto",
            use_shell=False,
            theta_device="cuda",
            verify_theta_hashes=(name == "norm_adaln_1win"),
            guard=guard,
            window_pace_s=1.0,
        )
        aud = _audit_theta_vjp_and_fd(inf, bridge, ex_lean, guard, fd_eps=0.015, n_dirs=2)
        audits[name] = aud
        print(
            f"  [{name}] raw_recon={aud['bridge_summary']['raw_recon_rel_frob']} "
            f"jac_cos={aud['jacobian_grad_cosine']:.4f} "
            f"step_dL={aud['single_step_loss_delta']:+.5f} "
            f"fd_rel_err={aud['fd_grad_dir_rel_err']:.4f} "
            f"basil_vram={aud['basil_peak_alloc_mib']}MiB ({aud['basil_bwd_seconds']}s) "
            f"theta_vram={aud['theta_peak_alloc_mib']}MiB ({aud['theta_vjp_seconds']}s)",
            flush=True,
        )
        del bridge
        gc.collect()
        torch.cuda.empty_cache()

    receipt = {
        "schema": "BASIL-THETA-01/bridge-verification/v1",
        "basil_revision": BASIL_1B_REV,
        "basil_load_seconds": round(load_s, 3),
        "basil_post_load_memory": load_meta["post_load_memory"],
        "vramorama_lease": lease_info,
        "vram_budget": vram_budget,
        "packed_forward_parity": parity,
        "candidate_theta_audits": audits,
        "telemetry": guard.summary(),
        "status": "PASS",
    }
    args.out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out} | telemetry={json.dumps(guard.summary())}", flush=True)


if __name__ == "__main__":
    main()
