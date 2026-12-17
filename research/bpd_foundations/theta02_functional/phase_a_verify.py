"""Phase A: Native Theta-200M engineering verification, parity audits, and RTX 3050 benchmarks."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from .hardware import (
    DEFAULT_LAPE_BRIDGE,
    DEFAULT_QWEN_CHECKPOINT,
    DEFAULT_RUNTIME_OVERLAY,
    DEFAULT_THETA_CHECKPOINT,
    DEFAULT_THETA_MANIFEST,
    DEFAULT_THETA_UPSTREAM,
    DEFAULT_TRM_GAOXIN,
    DEFAULT_TRM_YAGIZ,
    DEFAULT_VRAMORAMA,
    ThermalGuard,
    configure_determinism,
    enforce_vram_budget,
    sha256_file,
    verify_vramorama_lease,
)
from .lape_provider import OfflineLAPEProvider
from .models import RecurrentCircuitNet, forward_with_override, load_sudoku_trm, trm_component_keys
from .theta_adapter import DifferentiableThetaAdapter


def run_phase_a(out_dir: Path, cache_dir: Path, device: str = "cuda") -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_determinism(cpu_threads=2)

    telemetry_path = out_dir / "phase_a_telemetry.jsonl"
    guard = ThermalGuard(
        soft_temp_c=76.0, cool_target_c=71.0, hard_temp_c=84.5, max_vram_mib=3379.0, log_path=telemetry_path
    )
    guard.check("phase_a_start")

    lease_info = None
    vram_budget = None
    if device == "cuda":
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
        vram_budget = enforce_vram_budget(max_vram_gib=3.2)

    # 1. Replay existing smoke.py
    repo_root = Path(__file__).resolve().parents[3]
    smoke_path = Path(__file__).resolve().with_name("smoke.py")
    smoke_proc = subprocess.run(
        [sys.executable, str(smoke_path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    smoke_out = json.loads(smoke_proc.stdout.strip())
    assert smoke_out["status"] == "PASS"

    # 2. Load native Theta-200M with SHA-256 verification and encoder CPU offload
    adapter = DifferentiableThetaAdapter(
        checkpoint_dir=DEFAULT_THETA_CHECKPOINT,
        manifest_path=DEFAULT_THETA_MANIFEST,
        runtime_overlay=DEFAULT_RUNTIME_OVERLAY,
        theta_upstream=DEFAULT_THETA_UPSTREAM,
        device=device,
        offload_encoder_to_cpu=True,
        verify_hashes=True,
    )
    guard.check("after_theta_load_offload")

    # 3. Build small recurrent test model y = D(C^r(P(x)))
    torch.manual_seed(20261211)
    model = RecurrentCircuitNet(vocab_size=16, seq_len=8, out_classes=8, d_model=64, n_heads=4, mlp_mult=2).float().eval()
    x_test = torch.randint(0, 16, (4, 8), generator=torch.Generator().manual_seed(42))
    core_sd = model.component_state_dict("core")

    lape_provider = OfflineLAPEProvider(
        theta_dir=DEFAULT_THETA_CHECKPOINT,
        qwen_dir=DEFAULT_QWEN_CHECKPOINT,
        bridge_path=DEFAULT_LAPE_BRIDGE,
        cache_dir=cache_dir / "lape_cache",
    )
    lape_auto, lape_audit_auto = lape_provider.resolve_state_dict(core_sd, mode="auto")
    lape_wrong, lape_audit_wrong = lape_provider.resolve_state_dict(core_sd, mode="wrong_metadata", seed=11)
    lape_shuf, lape_audit_shuf = lape_provider.resolve_state_dict(core_sd, mode="shuffled_key", seed=11)
    lape_provider.unload_qwen()

    # 4. Deterministic encoding & decoding + upstream to_state_dict bitwise parity
    t0 = time.monotonic()
    b1 = adapter.encode_state_dict(core_sd, lape_auto, lape_audit=lape_audit_auto, pad_windows=False, encode_on_gpu=False)
    encode_cpu_s = time.monotonic() - t0
    b2 = adapter.encode_state_dict(core_sd, lape_auto, lape_audit=lape_audit_auto, pad_windows=False, encode_on_gpu=False)
    det_encode_exact = all(torch.equal(a, b) for a, b in zip(b1.z0_windows, b2.z0_windows))

    with torch.no_grad():
        dec1 = adapter.decode_to_state_dict(b1, anchored=False)
        dec2 = adapter.decode_to_state_dict(b1, anchored=False)
    det_decode_exact = all(torch.equal(dec1[k], dec2[k]) for k in b1.keys)

    # Check our differentiable detokenizer matches upstream theta.windowing.to_state_dict exactly!
    from theta.windowing import Window, to_state_dict

    with torch.no_grad():
        conds = adapter._ensure_cached_decoder_conditions(b1)
        raw_toks = [
            adapter.ae.decoder(z[None].to(adapter.device), pos[None].to(adapter.device), c)[0].cpu()
            for z, pos, c in zip(b1.z0_windows, b1.window_pos, conds)
        ]
        upstream_sd = to_state_dict(
            [Window(t, m, p) for t, m, p in zip(raw_toks, b1.window_masks, b1.window_pos)],
            b1.w0_state,
            adapter.tokenizer,
        )
    detok_max_abs = max(float((dec1[k].cpu() - upstream_sd[k].cpu()).abs().max().item()) for k in b1.keys)

    # 5. Exact anchored initialization & full-head forward parity across r=1..4
    with torch.no_grad():
        anc_sd = adapter.decode_to_state_dict(b1, anchored=True)
    anc_bit_identical = all(
        torch.equal(anc_sd[k].cpu().contiguous().view(torch.int32), b1.w0_state[k].contiguous().view(torch.int32))
        for k in b1.keys
    )
    with torch.no_grad():
        ref_logits, ref_states, ref_lseq = model(x_test, steps=4, return_trajectory=True)
        anc_cpu = {k: v.cpu() for k, v in anc_sd.items()}
        ov_logits, ov_states, ov_lseq = forward_with_override(model, anc_cpu, x_test, steps=4, return_trajectory=True)
    full_head_parity_max_abs = max(
        float((a - b).abs().max().item()) for a, b in zip(ref_lseq, ov_lseq)
    )
    state_parity_max_abs = max(
        float((a - b).abs().max().item()) for a, b in zip(ref_states, ov_states)
    )

    # 6. LAPE sensitivity check (auto vs wrong_metadata vs shuffled_key)
    b_wrong = adapter.encode_state_dict(core_sd, lape_wrong, lape_audit=lape_audit_wrong, pad_windows=False)
    b_shuf = adapter.encode_state_dict(core_sd, lape_shuf, lape_audit=lape_audit_shuf, pad_windows=False)
    with torch.no_grad():
        d_auto = adapter.decode_flat(b1, b1.z0_flat(), anchored=False).cpu()
        d_wrong = adapter.decode_flat(b_wrong, b_wrong.z0_flat(), anchored=False).cpu()
        d_shuf = adapter.decode_flat(b_shuf, b_shuf.z0_flat(), anchored=False).cpu()
    w0_norm = float(b1.w0_flat.norm().item())
    recon_auto_rel = float((d_auto - b1.w0_flat).norm().item() / w0_norm)
    recon_wrong_rel = float((d_wrong - b1.w0_flat).norm().item() / w0_norm)
    recon_shuf_rel = float((d_shuf - b1.w0_flat).norm().item() / w0_norm)
    lape_diff_wrong = float((d_auto - d_wrong).norm().item() / d_auto.norm().clamp_min(1e-12).item())
    lape_diff_shuf = float((d_auto - d_shuf).norm().item() / d_auto.norm().clamp_min(1e-12).item())

    # Also compare padded-2048 vs unpadded window reconstruction!
    b_pad = adapter.encode_state_dict(core_sd, lape_auto, lape_audit=lape_audit_auto, pad_windows=True, encode_on_gpu=(device == "cuda"))
    with torch.no_grad():
        d_pad = adapter.decode_flat(b_pad, b_pad.z0_flat(), anchored=False).cpu()
    recon_pad_rel = float((d_pad - b1.w0_flat).norm().item() / w0_norm)
    adapter.clear_cache(b_pad)
    if device == "cuda":
        torch.cuda.empty_cache()
    guard.check("after_lape_and_pad_check")

    # 7. Independent 2-step central finite-difference gradient & VJP audit through frozen decoder + recurrent model!
    dev_t = torch.device(device)
    model_dev = model.to(dev_t)
    x_dev = x_test.to(dev_t)
    target_dev = torch.tensor([1, 3, 5, 7], dtype=torch.long, device=dev_t)

    def task_loss_from_z(z_flat_arg: torch.Tensor) -> torch.Tensor:
        w_dict = adapter.decode_to_state_dict(b1, b1.unflatten_z(z_flat_arg), anchored=True)
        logits = forward_with_override(model_dev, w_dict, x_dev, steps=4, return_trajectory=False)
        return torch.nn.functional.cross_entropy(logits, target_dev)

    z0_f = b1.z0_flat().to(dev_t)
    z_req = z0_f.detach().clone().requires_grad_(True)
    loss0 = task_loss_from_z(z_req)
    (grad_z,) = torch.autograd.grad(loss0, z_req)
    frozen_decoder_ok = all(p.grad is None and (not p.requires_grad) for p in adapter.pipeline.model.parameters())
    frozen_base_ok = all(p.grad is None for p in model_dev.parameters())

    # 4 orthonormal random probe directions in latent space for 2-step central FD
    gen = torch.Generator().manual_seed(2026121101)
    raw_dirs = torch.randn((z0_f.numel(), 4), generator=gen, dtype=torch.float32)
    dirs = torch.linalg.qr(raw_dirs, mode="reduced").Q.T.to(dev_t)  # (4, D)
    analytic_proj = (dirs @ grad_z.detach()).cpu()
    eps_coarse, eps_fine = 2e-2, 1e-2
    fd_coarse, fd_fine = [], []
    with torch.no_grad():
        for u in dirs:
            c1 = float((task_loss_from_z(z0_f + eps_coarse * u) - task_loss_from_z(z0_f - eps_coarse * u)) / (2.0 * eps_coarse))
            c2 = float((task_loss_from_z(z0_f + eps_fine * u) - task_loss_from_z(z0_f - eps_fine * u)) / (2.0 * eps_fine))
            fd_coarse.append(c1)
            fd_fine.append(c2)
    fd_coarse_t = torch.tensor(fd_coarse, dtype=torch.float32)
    fd_fine_t = torch.tensor(fd_fine, dtype=torch.float32)
    denom = float(analytic_proj.norm().clamp_min(1e-8).item())
    fd_vjp_rel_err_fine = float((analytic_proj - fd_fine_t).norm().item() / denom)
    fd_half_step_rel_err = float((fd_coarse_t - fd_fine_t).norm().item() / fd_fine_t.norm().clamp_min(1e-8).item())
    guard.check("after_fd_vjp_audit")

    # 8. Matched realized weight-space displacement delivery (strict bisection)
    z_d0, dose_rec0 = adapter.matched_latent_dose(b1, dirs[0].cpu(), target_rel_frob=0.01, tol=1e-4)
    z_d1, dose_rec1 = adapter.matched_latent_dose(b1, dirs[1].cpu(), target_rel_frob=0.01, tol=1e-4)
    dose_match_diff = abs(dose_rec0["realized_rel_frob"] - dose_rec1["realized_rel_frob"])

    # 9. CPU vs CUDA FP32 parity AND BF16/FP16 parity
    parity_results: dict[str, Any] = {}
    if device == "cuda":
        with torch.no_grad():
            gpu_dec = adapter.decode_flat(b1, z0_f, anchored=False).cpu()
            gpu_dec_bf16 = adapter.decode_flat(b1, z0_f, anchored=False, amp_dtype=torch.bfloat16).cpu()
            gpu_dec_fp16 = adapter.decode_flat(b1, z0_f, anchored=False, amp_dtype=torch.float16).cpu()
        # Run CPU reference
        adapter.set_device("cpu")
        adapter.clear_cache(b1)
        with torch.no_grad():
            cpu_dec = adapter.decode_flat(b1, b1.z0_flat(), anchored=False).cpu()
        # Restore CUDA with encoder CPU offload
        adapter.set_device("cuda", offload_encoder_to_cpu=True)
        adapter.clear_cache(b1)
        parity_results = {
            "cpu_cuda_fp32_max_abs": float((cpu_dec - gpu_dec).abs().max().item()),
            "cpu_cuda_fp32_rel_l2": float((cpu_dec - gpu_dec).norm().item() / cpu_dec.norm().clamp_min(1e-12).item()),
            "cpu_cuda_fp32_passed": bool(torch.allclose(cpu_dec, gpu_dec, atol=2e-4, rtol=2e-4)),
            "cuda_bf16_vs_fp32_max_abs": float((gpu_dec_bf16 - gpu_dec).abs().max().item()),
            "cuda_bf16_vs_fp32_rel_l2": float((gpu_dec_bf16 - gpu_dec).norm().item() / gpu_dec.norm().clamp_min(1e-12).item()),
            "cuda_fp16_vs_fp32_max_abs": float((gpu_dec_fp16 - gpu_dec).abs().max().item()),
            "cuda_fp16_vs_fp32_rel_l2": float((gpu_dec_fp16 - gpu_dec).norm().item() / gpu_dec.norm().clamp_min(1e-12).item()),
            "bf16_finite": bool(torch.isfinite(gpu_dec_bf16).all().item()),
            "fp16_finite": bool(torch.isfinite(gpu_dec_fp16).all().item()),
        }
    guard.check("after_precision_parity")

    # 10. Benchmark: latency & peak VRAM for (a) encoder CPU offload vs full GPU, and (b) token counts 64, 256, 512, 2048
    benchmarks: dict[str, Any] = {}
    if device == "cuda":
        # (a) Offload vs Full GPU VRAM & decode/backward timing on core_sd
        for mode_name, offload_flag in (("encoder_cpu_offload", True), ("full_model_gpu", False)):
            guard.pace(f"pre_bench_{mode_name}", extra_sleep=1.5)
            adapter.set_device("cuda", offload_encoder_to_cpu=offload_flag)
            adapter.clear_cache(b1)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t_enc0 = time.monotonic()
            b_tmp = adapter.encode_state_dict(core_sd, lape_auto, pad_windows=False, encode_on_gpu=(not offload_flag))
            torch.cuda.synchronize()
            t_enc = time.monotonic() - t_enc0
            guard.pace(f"bench_{mode_name}_after_enc", extra_sleep=0.8)

            z_var = b_tmp.z0_flat().to(dev_t).requires_grad_(True)
            _ = adapter.decode_flat(b_tmp, z_var.detach(), anchored=True)
            torch.cuda.synchronize()
            guard.pace(f"bench_{mode_name}_after_warmup", extra_sleep=0.5)
            t_dec_list = []
            with torch.no_grad():
                for _ in range(3):
                    t_dec0 = time.monotonic()
                    _ = adapter.decode_flat(b_tmp, z_var.detach(), anchored=True)
                    torch.cuda.synchronize()
                    t_dec_list.append(time.monotonic() - t_dec0)
                    guard.pace(f"bench_{mode_name}_dec_iter", extra_sleep=0.4)
            t_dec = sum(t_dec_list) / len(t_dec_list)

            t_bwd_list = []
            for _ in range(2):
                t_bwd0 = time.monotonic()
                zv = b_tmp.z0_flat().to(dev_t).requires_grad_(True)
                out_w = adapter.decode_flat(b_tmp, zv, anchored=True)
                out_w.square().mean().backward()
                torch.cuda.synchronize()
                t_bwd_list.append(time.monotonic() - t_bwd0)
                guard.pace(f"bench_{mode_name}_bwd_iter", extra_sleep=0.6)
            t_bwd = sum(t_bwd_list) / len(t_bwd_list)

            benchmarks[mode_name] = {
                "n_tokens": b_tmp.total_valid_tokens,
                "encode_seconds": round(t_enc, 4),
                "decode_forward_seconds": round(t_dec, 4),
                "decode_forward_backward_seconds": round(t_bwd, 4),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
            }
            adapter.clear_cache(b_tmp)
            guard.pace(f"bench_{mode_name}", extra_sleep=1.0)

        # Restore CPU offload mode
        adapter.set_device("cuda", offload_encoder_to_cpu=True)
        torch.cuda.empty_cache()

        # (b) Latency scaling by sequence length (n_tokens = 64, 256, 512, 1024)
        scaling = []
        for n_tok in (64, 256, 512, 1024):
            guard.pace(f"pre_scale_{n_tok}", extra_sleep=1.0)
            w_syn = {"layer.weight": torch.randn(n_tok, 256) * 0.05}
            lape_syn = {"layer.weight": lape_auto[b1.keys[0]]}
            b_syn = adapter.encode_state_dict(w_syn, lape_syn, pad_windows=False, encode_on_gpu=False)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            _ = adapter.decode_flat(b_syn, b_syn.z0_flat().to(dev_t), anchored=True)
            torch.cuda.synchronize()
            guard.pace(f"scale_{n_tok}_warmup", extra_sleep=0.4)
            t_f_list = []
            with torch.no_grad():
                for _ in range(2):
                    t0_f = time.monotonic()
                    _ = adapter.decode_flat(b_syn, b_syn.z0_flat().to(dev_t), anchored=True)
                    torch.cuda.synchronize()
                    t_f_list.append(time.monotonic() - t0_f)
                    guard.pace(f"scale_{n_tok}_fwd", extra_sleep=0.3)
            t_f = sum(t_f_list) / len(t_f_list)
            t0_b = time.monotonic()
            zv = b_syn.z0_flat().to(dev_t).requires_grad_(True)
            adapter.decode_flat(b_syn, zv, anchored=True).square().mean().backward()
            torch.cuda.synchronize()
            t_b = time.monotonic() - t0_b
            scaling.append(
                {
                    "n_tokens": n_tok,
                    "params": n_tok * 256,
                    "forward_ms": round(t_f * 1000.0, 2),
                    "fwd_bwd_ms": round(t_b * 1000.0, 2),
                    "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
                }
            )
            adapter.clear_cache(b_syn)
            del b_syn
            torch.cuda.empty_cache()
            guard.pace(f"scale_{n_tok}", extra_sleep=0.8)
        benchmarks["token_scaling_offload_fp32"] = scaling

    # 11. Native 7M Sudoku TRM compatibility & component token audit (fast 1-window encode/decode check!)
    trm_audit: dict[str, Any] = {}
    if DEFAULT_TRM_GAOXIN.is_file():
        trm_model, _ = load_sudoku_trm(DEFAULT_TRM_GAOXIN, repo_root, device="cpu", dtype=torch.float32)
        comp_keys = trm_component_keys(trm_model)
        comp_stats = {}
        for cname in ("prelude", "core", "coda"):
            sub_sd = {k: trm_model.state_dict()[k] for k in comp_keys[cname]}
            toks, masks, _ = adapter.tokenizer.tokenize(sub_sd)
            n_params = sum(int(v.numel()) for v in sub_sd.values())
            n_toks = int(toks.shape[0])
            comp_stats[cname] = {
                "n_tensors": len(sub_sd),
                "n_params": n_params,
                "n_theta_tokens": n_toks,
                "n_windows_2048": math.ceil(n_toks / 2048),
                "padding_fraction": round(1.0 - n_params / float(n_toks * 256), 6),
                "latent_floats": n_toks * 128,
                "raw_latent_compression_ratio": round(n_params / float(n_toks * 128), 4),
            }
        trm_audit = {
            "gaoxin_sha256": sha256_file(DEFAULT_TRM_GAOXIN),
            "yagiz_present": DEFAULT_TRM_YAGIZ.is_file(),
            "yagiz_sha256": sha256_file(DEFAULT_TRM_YAGIZ) if DEFAULT_TRM_YAGIZ.is_file() else None,
            "components": comp_stats,
        }
        del trm_model

    engineering_pass = bool(
        smoke_out["status"] == "PASS"
        and det_encode_exact
        and det_decode_exact
        and detok_max_abs == 0.0
        and anc_bit_identical
        and full_head_parity_max_abs == 0.0
        and state_parity_max_abs == 0.0
        and frozen_decoder_ok
        and frozen_base_ok
        and fd_vjp_rel_err_fine <= 0.05
        and fd_half_step_rel_err <= 0.05
        and dose_match_diff < 1e-4
        and (device != "cuda" or parity_results.get("cpu_cuda_fp32_passed", False))
    )

    receipt = {
        "schema": "BPD-THETA-02/phase-a-engineering/v1",
        "device": device,
        "torch_version": torch.__version__,
        "smoke_replay": smoke_out,
        "theta_import": adapter.import_info,
        "theta_checkpoint": adapter.checkpoint_audit,
        "theta_parameters": {
            "total": adapter.total_parameters,
            "encoder_with_sampler": adapter.encoder_parameters,
            "decoder_with_cond": adapter.decoder_parameters,
            "load_seconds": round(adapter.load_seconds, 3),
        },
        "vramorama_lease_id": lease_info["lease_id"] if lease_info else None,
        "vram_budget": vram_budget,
        "synthetic_core_audit": {
            "n_tensors": len(b1.keys),
            "total_params": b1.total_params,
            "n_theta_tokens": b1.total_valid_tokens,
            "latent_numel": b1.latent_numel,
            "padding_fraction": round(1.0 - b1.total_params / float(b1.total_valid_tokens * 256), 6),
            "encode_cpu_seconds": round(encode_cpu_s, 4),
            "deterministic_encode_exact": det_encode_exact,
            "deterministic_decode_exact": det_decode_exact,
            "detokenizer_vs_upstream_max_abs": detok_max_abs,
            "exact_anchored_init_bit_identical": anc_bit_identical,
            "full_head_parity_max_abs": full_head_parity_max_abs,
            "state_trajectory_parity_max_abs": state_parity_max_abs,
            "frozen_decoder_grad_none": frozen_decoder_ok,
            "frozen_base_grad_none": frozen_base_ok,
        },
        "lape_audit": {
            "auto": lape_audit_auto,
            "raw_recon_rel_frob_auto_unpadded": round(recon_auto_rel, 6),
            "raw_recon_rel_frob_auto_padded2048": round(recon_pad_rel, 6),
            "raw_recon_rel_frob_wrong_metadata": round(recon_wrong_rel, 6),
            "raw_recon_rel_frob_shuffled_key": round(recon_shuf_rel, 6),
            "decode_rel_diff_auto_vs_wrong": round(lape_diff_wrong, 6),
            "decode_rel_diff_auto_vs_shuffled": round(lape_diff_shuf, 6),
        },
        "gradient_audit": {
            "eps_coarse": eps_coarse,
            "eps_fine": eps_fine,
            "analytic_projections": [round(float(x), 8) for x in analytic_proj],
            "fd_coarse_projections": [round(float(x), 8) for x in fd_coarse_t],
            "fd_fine_projections": [round(float(x), 8) for x in fd_fine_t],
            "fd_vs_vjp_relative_error": round(fd_vjp_rel_err_fine, 6),
            "half_step_relative_error": round(fd_half_step_rel_err, 6),
            "gate_threshold": 0.05,
        },
        "matched_dose_audit": {
            "direction_0": dose_rec0,
            "direction_1": dose_rec1,
            "realized_rel_frob_gap": dose_match_diff,
        },
        "precision_parity": parity_results,
        "benchmarks": benchmarks,
        "trm_7m_compatibility": trm_audit,
        "telemetry_summary": guard.summary(),
        "engineering_pass": engineering_pass,
    }

    receipt_path = out_dir / "phase_a_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"engineering_pass": engineering_pass, "receipt": str(receipt_path)}, indent=2))
    if not engineering_pass:
        raise SystemExit(2)
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    run_phase_a(args.out_dir, args.cache_dir, device=args.device)


if __name__ == "__main__":
    main()
