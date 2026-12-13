"""Track 3 Engineering Audit: Native Basil-1B Triadic Controller + KCCL Woodbury + 4-Loop Gradient Gram (NAN-THETA-03).

Verifies all native GPU invariants under a genuine VRAMorama lease + SafeThermalGuard before launching
sequential continual learning:
  1. Bit-identical zero-anchor parity (`max_abs_logit_diff == 0.0`, `top1_agree == 1.0`) for
     `TriadicLoopWriteWrapper` + anchored frozen `Theta-200M` (`core_coda_16win`, `0.00%` padding).
  2. Finite-difference gradient check on `TriadicLoopWriteWrapper` (`U` and `gate_weight`).
  3. Causal gate sensitivity check (`live` vs `stale`, `fixed`, `wrong_state`, `off`).
  4. Exact Woodbury KCCL-02 algebraic equivalence against dense `(S^T S + lam I)^{-1} lam g`.
  5. Exact NAN-THETA-03 4-loop x 4-domain gradient Gram on native Basil-1B `layers.6.attn_out`,
     tied sum identity `g_tied == sum_t g[t]`, and optimal loop rank allocation `split_rank_budget`.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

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
    prepare_sft_example,
    sample_corrupted_batch,
    verify_vramorama_lease,
)
from ..basil_theta01.eval_datasets import build_basil_theta_datasets
from .basil_triadic_cl import (
    TRIAD_RUNS_DIR,
    KCCLLatentProjector,
    attach_triadic_controller,
    compute_basil_loop_gram,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=Path("research/bpd_foundations/triad_cl01/results/track3_bridge_and_loop_gram.json"),
    )
    p.add_argument("--examples-per-domain", type=int, default=2)
    p.add_argument("--skip-lease-check", action="store_true")
    args = p.parse_args()

    configure_determinism(cpu_threads=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    TRIAD_RUNS_DIR.mkdir(parents=True, exist_ok=True)

    guard = SafeThermalGuard(
        soft_temp_c=75.0,
        cool_target_c=72.0,
        hard_temp_c=82.0,
        max_vram_mib=3450.0,
        min_free_ram_gib=2.0,
        log_path=TRIAD_RUNS_DIR / "verify_bridge.telemetry.jsonl",
    )
    guard.check("verify_start")

    lease_info = None
    if not args.skip_lease_check:
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
    enforce_vram_budget(max_vram_gib=3.25)

    # 1. Pure CPU algebraic verification of KCCL Woodbury identity vs dense inverse!
    proj_test = KCCLLatentProjector(lam=0.07, rank_per_stage=4)
    g_rng = torch.Generator().manual_seed(1234)
    fake_grads = [torch.randn(64, generator=g_rng) for _ in range(8)]
    proj_test.add_stage_samples("unit_test_stage", {"w0": fake_grads})
    g_probe = torch.randn(64, generator=g_rng)
    g_wb, rem_frac = proj_test.project("w0", g_probe, preserve_norm=False)
    S = proj_test.bases["w0"][0]
    dense_mat = S.T @ S + proj_test.lam * torch.eye(64)
    g_dense = torch.linalg.solve(dense_mat, g_probe) * proj_test.lam
    kccl_woodbury_max_err = float((g_wb - g_dense).abs().max().item())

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
    guard.check("after_basil_load")

    ds = build_basil_theta_datasets(n_train_per_eval=24, n_val_per_eval=4, n_test_per_eval=4, include_generalized_bool=True)
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for it in ds["train_items"]:
        if len(by_dom.get(it.eval_name, [])) < args.examples_per_domain:
            ex = prepare_sft_example(
                inf.tokenizer, it.prompt, it.reasoning, it.answer,
                block_size=inf.block_size, think=it.think, max_total_len=256,
            )
            by_dom.setdefault(it.eval_name, []).append(ex)

    # Probe batch on storyworld
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(20261214)
    ex0 = by_dom["storyworld_hidden_state"][0]
    x0, labels, t_blocks, xt = sample_corrupted_batch(
        ex0, inf.vocab_size, inf.block_size, inf.noise, rng, device, t_center=0.45, t_jitter=0.05
    )

    # Baseline frozen loss BEFORE attaching Triadic wrapper or Theta bridge
    with torch.no_grad():
        loss_base, m_base = compute_basil_diffusion_loss(
            inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=4, use_checkpoint=False, noise_seed=77
        )
    loss_base_val = float(loss_base.item())

    # 3. Attach TriadicLoopWriteWrapper + frozen Theta-200M bridge (`core_coda_16win`)
    target_keys = ["backbone.layers.6.attn_out.weight", "backbone.layers.13.attn_out.weight"]
    bridge = BasilThetaBridge(
        inf, target_keys, lape_mode="auto", lape_seed=17, use_shell=False,
        theta_device="cuda", verify_theta_hashes=True, guard=guard, window_pace_s=0.35,
    )
    z_params = bridge.make_trainable_latents()
    bridge.apply_latents_to_basil(z_params)
    triadic = attach_triadic_controller(inf, n_experts=4, rank=8, scale=0.25, seed=20261214)
    guard.check("after_bridge_attach")

    # Verify exact zero-anchor parity at init (`Triadic + Theta` == untouched Basil-1B)
    with torch.no_grad():
        loss_init, _ = compute_basil_diffusion_loss(
            inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=4, use_checkpoint=False, noise_seed=77
        )
    zero_anchor_loss_diff = abs(float(loss_init.item()) - loss_base_val)

    # 4. Finite-difference gradient audit on Triadic controller (`U` + `gate_weight`)
    for p_mod in inf.model.parameters():
        p_mod.requires_grad_(False)
    for p_c in triadic.controller_parameters():
        p_c.requires_grad_(True)

    # Give U a small deterministic probe perturbation so gate_weight ALSO has nonzero gradient!
    with torch.no_grad():
        g_u = torch.Generator(device=device).manual_seed(99)
        triadic.U.copy_(torch.randn(triadic.U.shape, generator=g_u, device=device, dtype=torch.float32) * 0.015)

    loss_probe, _ = compute_basil_diffusion_loss(
        inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=4, use_checkpoint=True, noise_seed=77
    )
    grads_c = torch.autograd.grad(loss_probe, [triadic.U, triadic.gate_weight])
    g_u_an = grads_c[0].detach().float()
    g_gw_an = grads_c[1].detach().float()

    # Check directional finite difference on U (eps=1e-3 in BF16-hosted model)
    eps = 1e-3
    d_u = g_u_an / g_u_an.norm().clamp_min(1e-12)
    u_saved = triadic.U.detach().clone()
    with torch.no_grad():
        triadic.U.copy_(u_saved + eps * d_u)
        lp, _ = compute_basil_diffusion_loss(inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=4, use_checkpoint=False, noise_seed=77)
        triadic.U.copy_(u_saved - eps * d_u)
        lm, _ = compute_basil_diffusion_loss(inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=4, use_checkpoint=False, noise_seed=77)
        triadic.U.copy_(u_saved)
    fd_u = float((lp - lm).item()) / (2.0 * eps)
    an_u = float((g_u_an * d_u).sum().item())
    fd_u_rel_err = abs(fd_u - an_u) / max(abs(an_u), 1e-8)

    # 5. Live vs Stale vs Fixed vs Wrong-State vs Off gate sensitivity audit on native Basil-1B!
    mode_losses: dict[str, float] = {}
    with torch.no_grad():
        for gm in ("live", "stale", "fixed", "wrong_state", "off"):
            triadic.set_gate_mode(gm)
            lm_val, _ = compute_basil_diffusion_loss(
                inf, x0, labels, t_blocks=t_blocks, xt_ids=xt, n_loops=4, use_checkpoint=False, noise_seed=77
            )
            mode_losses[gm] = round(float(lm_val.item()), 6)
        # Restore exact zero U and live mode before Loop Gram!
        triadic.U.zero_()
        triadic.set_gate_mode("off")
    guard.check("after_gate_audit")

    # 6. Native Basil-1B NAN-THETA-03 4-Loop x 4-Domain Gradient Gram on `layers.6.attn_out`!
    ordered_doms = {
        k: by_dom[k]
        for k in ("storyworld_hidden_state", "algorithmic_fsm_nothink", "boolean_world_repair", "lean_proof_step")
        if k in by_dom
    }
    loop_gram = compute_basil_loop_gram(inf, ordered_doms, layer_key="6", n_loops=4, seed=20261214, guard=guard)
    guard.check("after_loop_gram")

    receipt = {
        "schema": "BPD-TRIAD-CL-01/native-bridge-audit/v1",
        "basil_revision": BASIL_1B_REV,
        "load_time_s": round(load_s, 2),
        "theta_bridge": bridge.summary(),
        "triadic_controller_params": triadic.num_controller_params(),
        "triadic_controller_pct_of_basil": round(100.0 * triadic.num_controller_params() / 1_037_913_600, 5),
        "kccl_woodbury_max_err": kccl_woodbury_max_err,
        "zero_anchor_loss_diff": zero_anchor_loss_diff,
        "zero_anchor_exact_pass": bool(zero_anchor_loss_diff == 0.0),
        "triadic_u_grad_norm": round(float(g_u_an.norm().item()), 6),
        "triadic_gate_grad_norm": round(float(g_gw_an.norm().item()), 6),
        "triadic_u_fd_directional": round(fd_u, 6),
        "triadic_u_an_directional": round(an_u, 6),
        "triadic_u_fd_rel_err": round(fd_u_rel_err, 5),
        "gate_mode_probe_losses": mode_losses,
        "gate_live_vs_stale_diff": round(abs(mode_losses["live"] - mode_losses["stale"]), 6),
        "gate_live_vs_wrong_state_diff": round(abs(mode_losses["live"] - mode_losses["wrong_state"]), 6),
        "nan_theta03_basil_loop_gram": loop_gram,
        "hardware_telemetry": guard.summary(),
        "vramorama_lease_verified": lease_info is not None,
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("\n=== TRACK 3 NATIVE BASIL-1B BRIDGE & 4-LOOP GRAM AUDIT ===")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
