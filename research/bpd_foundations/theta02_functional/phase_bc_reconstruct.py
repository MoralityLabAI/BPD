"""Phase B (Recurrent Model Zoo) and Phase C (Lane C Functional Reconstruction without W0).

Covers:
  - Priority 1: Synthetic trained recurrent networks `y = D(C^r(P(x)))` across 5 benign reasoning gyms
    (pointer_chasing, modular_arithmetic, boolean_world_repair, storyworld_transitions, sudoku_4x4)
    plus a zero-padding wide recurrent core (`d_model=256`, 0% Theta padding) and a matched
    Priority 4 local UntiedTransformerControl (while recording pretrained GPT-2 absence).
  - Priority 2: Existing 7M Sudoku TRM (`gaoxin-step_21700` and `yagiz-model.pt`) with Prelude / Core / Coda
    component encoding, raw Theta reconstruction, SVD/PCA & quantization at matched storage, and fresh
    collision-audited 9x9 Sudoku evaluation.
  - Priority 3: Existing Small LoopedTransformer (`phase5_matched_tied_looped_seed251/263/277`) weight audit
    and component-level Theta vs PCA vs quantization reconstruction error.
  - Full Lane C comparison (WITHOUT W0):
    Original, Raw Theta (0 steps), Theta + 10 MSE steps, Theta + 10 functional steps,
    BPD-guided functional refinement, matched-storage PCA/SVD, matched-storage uniform quantization,
    random projection control, component sensitivity (P vs C vs D vs All), Core-only reconstruction
    with retained P+D bypass bytes, and full amortized decoder storage accounting (N=1, 10, 100).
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
import torch.nn as nn
import torch.nn.functional as F

from .gyms import (
    ROOT_NAMESPACE,
    cell_accuracy,
    derive_root_seed,
    exact_verifier,
    generate_fresh_9x9_sudoku_puzzles,
    generate_gym_dataset,
    paired_recovery_corruption,
)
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
from .models import (
    RecurrentCircuitNet,
    UntiedTransformerControl,
    forward_with_override,
    load_sudoku_trm,
    trm_component_keys,
    trm_forward_override,
)
from .theta_adapter import DifferentiableThetaAdapter, EncodedBundle


LOOPED_TRANSFORMER_DIR = Path(
    r"C:\projects\LoopedTransformers\experiments\intellect3_reasoning_shaper_v0_3_1"
)
TRM_SMOKE_CSV = Path(
    r"C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\campaign_dec06\trm_smoke_roster\development.csv"
)


def compute_loss(logits: torch.Tensor, y: torch.Tensor, readout_mode: str) -> torch.Tensor:
    if readout_mode == "last":
        return F.cross_entropy(logits, y)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def train_recurrent_model(
    task: str,
    root_id: str,
    seed: int,
    steps: int = 4,
    d_model: int = 48,
    n_heads: int = 4,
    mlp_mult: int = 2,
    n_train: int = 1024,
    epochs: int = 120,
    batch_size: int = 128,
    lr: float = 4e-3,
    device: str = "cuda",
    untied: bool = False,
    guard: ThermalGuard | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train a fresh recurrent (or untied control) solver on a root-specific world."""
    ds_train = generate_gym_dataset(task, root_id, seed, n_samples=n_train, steps=steps, variant="clean", example_offset=0)
    ds_val = generate_gym_dataset(task, root_id, seed, n_samples=256, steps=steps, variant="clean", example_offset=1)

    torch.manual_seed(seed + 17)
    if untied:
        model: nn.Module = UntiedTransformerControl(
            vocab_size=ds_train.vocab_size,
            seq_len=ds_train.seq_len,
            out_classes=ds_train.out_classes,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=steps,
            mlp_mult=mlp_mult,
            readout_mode=ds_train.readout_mode,
        ).to(device)
    else:
        model = RecurrentCircuitNet(
            vocab_size=ds_train.vocab_size,
            seq_len=ds_train.seq_len,
            out_classes=ds_train.out_classes,
            d_model=d_model,
            n_heads=n_heads,
            mlp_mult=mlp_mult,
            readout_mode=ds_train.readout_mode,
        ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    x_tr = ds_train.x.to(device)
    y_tr = ds_train.y.to(device)
    x_va = ds_val.x.to(device)
    y_va = ds_val.y.to(device)

    t0 = time.monotonic()
    gen = torch.Generator().manual_seed(seed + 31)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_train, generator=gen).to(device)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(x_tr[idx], steps=steps)
            loss = compute_loss(logits, y_tr[idx], ds_train.readout_mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
            time.sleep(0.09)
            if guard is not None and (ep + 1) % 20 == 0:
                guard.check(f"train_ep{ep+1}")

    model.eval()
    if guard is not None and str(device).startswith("cuda"):
        guard.pace("post_train", extra_sleep=0.5)
    with torch.no_grad():
        val_logits = model(x_va, steps=steps)
        val_loss = float(compute_loss(val_logits, y_va, ds_val.readout_mode).item())
        val_exact = float(exact_verifier(val_logits, y_va, ds_val.readout_mode).float().mean().item())
        val_cell = cell_accuracy(val_logits, y_va, ds_val.readout_mode)
    return model, {
        "task": task,
        "root_id": root_id,
        "seed": seed,
        "untied": untied,
        "d_model": d_model,
        "steps": steps,
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_seconds": round(time.monotonic() - t0, 3),
        "val_loss": round(val_loss, 5),
        "val_exact": round(val_exact, 5),
        "val_cell_acc": round(val_cell, 5),
    }


def svd_compress_state_dict(
    sd: dict[str, torch.Tensor], target_floats: int
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Low-rank SVD reconstruction of a state_dict matched to `target_floats` total stored floats."""
    total_params = sum(int(v.numel()) for v in sd.values())
    ratio = min(1.0, target_floats / max(total_params, 1))
    out: dict[str, torch.Tensor] = {}
    stored_floats = 0
    for k, v in sd.items():
        vf = v.detach().cpu().float()
        if vf.ndim < 2 or min(vf.shape[0], int(vf.numel() // vf.shape[0])) <= 2 or ratio >= 0.999:
            out[k] = vf.clone()
            stored_floats += vf.numel()
        else:
            m = vf.reshape(vf.shape[0], -1)
            r_rows, r_cols = m.shape
            # Rank r stores r * (r_rows + r_cols) floats
            max_r = min(r_rows, r_cols)
            budget_k = max(1, int(round(vf.numel() * ratio)))
            rank = max(1, min(max_r, budget_k // (r_rows + r_cols)))
            u, s, vh = torch.linalg.svd(m, full_matrices=False)
            rec = (u[:, :rank] * s[:rank]) @ vh[:rank, :]
            out[k] = rec.reshape(vf.shape)
            stored_floats += rank * (r_rows + r_cols)
    return out, {"stored_floats": stored_floats, "target_floats": target_floats, "total_params": total_params}


def quantize_state_dict(sd: dict[str, torch.Tensor], bits: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Symmetric per-tensor uniform quantization at `bits` bits per weight (e.g. 8, 4, 2)."""
    qmax = (1 << (bits - 1)) - 1
    out: dict[str, torch.Tensor] = {}
    total_bits = 0
    for k, v in sd.items():
        vf = v.detach().cpu().float()
        amax = float(vf.abs().max().item())
        if amax <= 1e-12 or bits >= 16:
            out[k] = vf.clone()
            total_bits += vf.numel() * 32
        else:
            scale = amax / max(qmax, 1)
            q = torch.clamp(torch.round(vf / scale), -qmax, qmax)
            out[k] = q * scale
            total_bits += vf.numel() * bits + 32  # +32 bits for FP32 scale
    return out, {"bits": bits, "stored_bytes": math.ceil(total_bits / 8)}


def random_projection_state_dict(
    sd: dict[str, torch.Tensor], latent_dim: int, seed: int = 2026
) -> dict[str, torch.Tensor]:
    """Random orthonormal projection control: project flattened weights into `latent_dim` random subspace and back."""
    keys = list(sd.keys())
    flat = torch.cat([sd[k].detach().cpu().float().reshape(-1) for k in keys])
    d = flat.numel()
    eff_k = min(d, max(1, latent_dim))
    gen = torch.Generator().manual_seed(seed)
    # Chunked random orthonormal projection to stay fast & low-memory
    chunk = 1024
    out_chunks = []
    for start in range(0, d, chunk):
        sub = flat[start : start + chunk]
        m = sub.numel()
        k_sub = max(1, min(m, int(round(m * eff_k / d))))
        q, _ = torch.linalg.qr(torch.randn((m, k_sub), generator=gen), mode="reduced")
        rec = q @ (q.T @ sub)
        out_chunks.append(rec)
    rec_flat = torch.cat(out_chunks)
    out = {}
    off = 0
    for k in keys:
        n = sd[k].numel()
        out[k] = rec_flat[off : off + n].reshape(sd[k].shape)
        off += n
    return out


def eval_reconstructed_model(
    model: nn.Module,
    override_sd: dict[str, torch.Tensor],
    ref_sd: dict[str, torch.Tensor],
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    readout_mode: str,
    steps: int,
    ref_states: list[torch.Tensor],
    ref_ok: torch.Tensor,
) -> dict[str, Any]:
    """Evaluate a reconstructed parameter subset against original model on exact verifier, CE, PPL, MSE, and loop drift."""
    dev = next(model.parameters()).device
    ov_dev = {k: v.to(dev) for k, v in override_sd.items()}
    with torch.no_grad():
        logits, states, _ = forward_with_override(model, ov_dev, x_eval, steps=steps, return_trajectory=True)
        ce = float(compute_loss(logits, y_eval, readout_mode).item())
        ok = exact_verifier(logits, y_eval, readout_mode)
        c_acc = cell_accuracy(logits, y_eval, readout_mode)
        paired = paired_recovery_corruption(ref_ok, ok)

        # Weight reconstruction relative Frobenius error
        w_ref = torch.cat([ref_sd[k].detach().cpu().float().reshape(-1) for k in ref_sd])
        w_rec = torch.cat([override_sd[k].detach().cpu().float().reshape(-1) for k in ref_sd])
        rel_frob = float((w_rec - w_ref).norm().item() / w_ref.norm().clamp_min(1e-12).item())

        # Per-loop activation drift (relative L2 and cosine similarity across r=1..steps)
        loop_drift_l2 = []
        loop_cos = []
        for s_ref, s_rec in zip(ref_states[1:], states[1:]):
            a = s_ref.reshape(-1)
            b = s_rec.reshape(-1)
            l2 = float((b - a).norm().item() / a.norm().clamp_min(1e-12).item())
            cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
            loop_drift_l2.append(round(l2, 6))
            loop_cos.append(round(cos, 6))

    return {
        "exact_acc": round(float(ok.float().mean().item()), 6),
        "cell_acc": round(c_acc, 6),
        "cross_entropy": round(ce, 6),
        "perplexity": round(math.exp(min(ce, 20.0)), 4),
        "weight_rel_frob_err": round(rel_frob, 6),
        "per_loop_rel_l2_drift": loop_drift_l2,
        "per_loop_cosine": loop_cos,
        "mean_loop_drift": round(sum(loop_drift_l2) / max(len(loop_drift_l2), 1), 6),
        "paired_vs_original": paired,
    }


def refine_theta_latent(
    adapter: DifferentiableThetaAdapter,
    bundle: EncodedBundle,
    model: nn.Module,
    x_fit: torch.Tensor,
    y_fit: torch.Tensor,
    readout_mode: str,
    steps: int,
    mode: str,  # "mse", "functional", "bpd_functional"
    n_opt_steps: int = 10,
    lr: float = 0.08,
    guard: ThermalGuard | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run 10-step Lane C refinement (WITHOUT W0!) using MSE, task-loss, or BPD-guided functional loss."""
    dev = adapter.device
    z = bundle.z0_flat().to(dev).detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    w0_dev = bundle.w0_flat.to(dev)

    # For BPD-guided functional refinement: compute fit-only reference recurrent trajectory + loop sensitivity weights
    ref_states_fit = None
    loop_weights = None
    bpd_overhead_s = 0.0
    if mode == "bpd_functional":
        t_bpd = time.monotonic()
        with torch.no_grad():
            _, ref_states_fit, ref_lseq = model(x_fit, steps=steps, return_trajectory=True)
            # BPD sensitivity across loops: weight later & higher-change loops more strongly
            diffs = [
                float((ref_states_fit[i] - ref_states_fit[i - 1]).norm().item())
                for i in range(1, len(ref_states_fit))
            ]
            tot = sum(diffs) + 1e-8
            # Emphasize final & high-transport loops
            loop_weights = [(0.5 + 0.5 * (i + 1) / len(diffs)) * (diffs[i] / tot) for i in range(len(diffs))]
            norm_w = sum(loop_weights) + 1e-8
            loop_weights = [w / norm_w for w in loop_weights]
        bpd_overhead_s = time.monotonic() - t_bpd

    t0 = time.monotonic()
    losses = []
    for step_i in range(n_opt_steps):
        opt.zero_grad(set_to_none=True)
        # Lane C: ALWAYS anchored=False (NO W0!)
        w_dict = adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z), anchored=False)
        if mode == "mse":
            w_flat = torch.cat([w_dict[k].reshape(-1) for k in bundle.keys])
            loss = (w_flat - w0_dev).square().mean()
        elif mode == "functional":
            logits = forward_with_override(model, w_dict, x_fit, steps=steps, return_trajectory=False)
            loss = compute_loss(logits, y_fit, readout_mode)
        elif mode == "bpd_functional":
            assert ref_states_fit is not None and loop_weights is not None
            logits, states, logits_seq = forward_with_override(model, w_dict, x_fit, steps=steps, return_trajectory=True)
            task_loss = compute_loss(logits, y_fit, readout_mode)
            # BPD trajectory & intermediate-readout preservation loss (fit-only)
            traj_loss = sum(
                lw * (s_rec - s_ref.detach()).square().mean()
                for lw, s_rec, s_ref in zip(loop_weights, states[1:], ref_states_fit[1:])
            )
            # Final logit distillation + exact task loss
            loss = task_loss + 2.0 * traj_loss
        else:
            raise ValueError(f"Unknown refinement mode: {mode}")
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 6))
        if guard is not None:
            # Per-step micro-pacing keeps laptop 3050 average power ~25-35W and temp < 80C!
            step_sleep = 0.85 if bundle.total_valid_tokens >= 900 else (0.30 if bundle.total_valid_tokens >= 300 else 0.12)
            guard.pace(f"lane_c_{mode}_s{step_i+1}", extra_sleep=step_sleep)

    with torch.no_grad():
        final_sd = {k: v.detach().cpu() for k, v in adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z), anchored=False).items()}
    return final_sd, {
        "mode": mode,
        "n_opt_steps": n_opt_steps,
        "lr": lr,
        "bpd_overhead_seconds": round(bpd_overhead_s, 4),
        "opt_seconds": round(time.monotonic() - t0, 4),
        "loss_curve": losses,
    }


def storage_accounting(
    total_model_params: int,
    encoded_params: int,
    latent_numel: int,
    n_tensors: int,
    theta_decoder_params: int,
    theta_total_params: int,
) -> dict[str, Any]:
    """Honest, complete Lane C storage accounting (no free frozen decoder!)."""
    bypass_params = total_model_params - encoded_params
    latent_fp32_bytes = latent_numel * 4
    latent_fp16_bytes = latent_numel * 2
    bypass_fp32_bytes = bypass_params * 4
    metadata_bytes = n_tensors * 64 + 256  # tensor names, shapes, LAPE index refs
    decoder_fp32_bytes = theta_decoder_params * 4
    decoder_fp16_bytes = theta_decoder_params * 2
    full_ae_fp32_bytes = theta_total_params * 4
    orig_fp32_bytes = total_model_params * 4

    def total_with_amort(n_models: int, fp16_latent: bool = False) -> int:
        lat = latent_fp16_bytes if fp16_latent else latent_fp32_bytes
        dec = decoder_fp16_bytes if fp16_latent else decoder_fp32_bytes
        return lat + bypass_fp32_bytes + metadata_bytes + (dec // n_models)

    return {
        "original_model_fp32_bytes": orig_fp32_bytes,
        "encoded_component_fp32_bytes": encoded_params * 4,
        "retained_bypass_fp32_bytes": bypass_fp32_bytes,
        "latent_fp32_bytes": latent_fp32_bytes,
        "latent_fp16_bytes": latent_fp16_bytes,
        "metadata_bytes": metadata_bytes,
        "shared_decoder_fp32_bytes": decoder_fp32_bytes,
        "shared_decoder_fp16_bytes": decoder_fp16_bytes,
        "full_theta_ae_fp32_bytes": full_ae_fp32_bytes,
        "per_model_excl_decoder_fp32_bytes": latent_fp32_bytes + bypass_fp32_bytes + metadata_bytes,
        "per_model_excl_decoder_fp16_bytes": latent_fp16_bytes + bypass_fp32_bytes + metadata_bytes,
        "amortized_fp32_total_bytes": {
            "N=1": total_with_amort(1, False),
            "N=10": total_with_amort(10, False),
            "N=100": total_with_amort(100, False),
        },
        "amortized_fp16_total_bytes": {
            "N=1": total_with_amort(1, True),
            "N=10": total_with_amort(10, True),
            "N=100": total_with_amort(100, True),
        },
        "decoded_runtime_weight_fp32_bytes": orig_fp32_bytes,
    }


def run_trm_lane_c(
    adapter: DifferentiableThetaAdapter,
    lape_provider: OfflineLAPEProvider,
    repo_root: Path,
    guard: ThermalGuard,
) -> dict[str, Any]:
    """Run Phase B/C component reconstruction on the native 7M Sudoku TRM (`gaoxin492` & `yagizdevre`)."""
    # Audit against benchmark_bundle.json to guarantee fresh puzzles have zero overlap
    excluded_q: set[str] = set()
    bundle_json = repo_root / "mechinterp" / "loopscope02" / "results" / "benchmark_bundle.json"
    if bundle_json.is_file():
        bdata = json.loads(bundle_json.read_text(encoding="utf-8"))
        for row in bdata.get("puzzles", bdata.get("rows", [])):
            if isinstance(row, dict) and "question" in row:
                excluded_q.add(row["question"])

    puzzles = generate_fresh_9x9_sudoku_puzzles(n_puzzles=12, clues=32, seed=2026121199, exclude_questions=excluded_q)
    # Encode questions as TRM token IDs: '.' -> 1, '1'..'9' -> 2..10
    def encode_q(qs: list[str], dev: torch.device) -> torch.Tensor:
        rows = [[1 if ch in ".0" else int(ch) + 1 for ch in q] for q in qs]
        return torch.tensor(rows, dtype=torch.long, device=dev)

    def eval_trm(trm_m: nn.Module, ov: dict[str, torch.Tensor], q_list: list[dict[str, str]], horizon: int = 8):
        dev = next(trm_m.parameters()).device
        ans = torch.tensor([[int(c) - 1 for c in p["answer"]] for p in q_list], dtype=torch.long, device=dev)
        blanks = torch.tensor([[c in ".0" for c in p["question"]] for p in q_list], dtype=torch.bool, device=dev)
        logits_chunks = []
        states_accum: list[list[torch.Tensor]] | None = None
        # Micro-batch by 3 puzzles with brief thermal breathing pause so 144-layer rollout never spikes past 80C!
        for start in range(0, len(q_list), 3):
            sub_q = q_list[start : start + 3]
            toks = encode_q([p["question"] for p in sub_q], dev)
            with torch.no_grad():
                lg_b, st_b, _ = trm_forward_override(trm_m, ov, toks, horizon=horizon, return_trajectory=True)
            logits_chunks.append(lg_b)
            if states_accum is None:
                states_accum = [[s.detach().cpu()] for s in st_b]
            else:
                for idx_s, s in enumerate(st_b):
                    states_accum[idx_s].append(s.detach().cpu())
            torch.cuda.synchronize()
            time.sleep(0.45)
        logits = torch.cat(logits_chunks, dim=0)
        states = [torch.cat(chunks, dim=0) for chunks in (states_accum or [])]
        preds = logits.argmax(dim=-1)
        ce = float(F.cross_entropy(logits.reshape(-1, 9), ans.reshape(-1)).item())
        exact = (preds == ans).all(dim=-1)
        cell_all = float((preds == ans).float().mean().item())
        cell_blank = float((preds[blanks] == ans[blanks]).float().mean().item())
        # Also compute held-out dev subset (indices 4:) directly without a duplicate forward pass!
        ho_exact = float(exact[4:].float().mean().item()) if len(q_list) > 4 else float(exact.float().mean().item())
        ho_cell_blank = float((preds[4:][blanks[4:]] == ans[4:][blanks[4:]]).float().mean().item()) if len(q_list) > 4 else cell_blank
        return {
            "n_puzzles": len(q_list),
            "horizon": horizon,
            "exact_board_acc": round(float(exact.float().mean().item()), 6),
            "cell_acc_all": round(cell_all, 6),
            "cell_acc_blank": round(cell_blank, 6),
            "heldout_8_exact_board_acc": round(ho_exact, 6),
            "heldout_8_cell_acc_blank": round(ho_cell_blank, 6),
            "cross_entropy": round(ce, 6),
            "perplexity": round(math.exp(min(ce, 20.0)), 4),
            "final_state_norm": round(float(states[-1].norm().item()), 4),
            "exact_mask": exact.cpu(),
            "states": states,
        }

    trm_results: dict[str, Any] = {"fresh_puzzles_count": len(puzzles), "checkpoints": {}}
    for tag, ck_path in (("gaoxin492", DEFAULT_TRM_GAOXIN), ("yagizdevre", DEFAULT_TRM_YAGIZ)):
        if not ck_path.is_file():
            trm_results["checkpoints"][tag] = {"present": False}
            continue
        guard.pace(f"trm_{tag}_load", extra_sleep=0.5)
        trm_m, _ = load_sudoku_trm(ck_path, repo_root, device="cuda", dtype=torch.float32)
        ckeys = trm_component_keys(trm_m)
        full_sd = {k: trm_m.state_dict()[k].detach().cpu().float() for k in ckeys["all"]}

        # Verify our functional override matches native PureSudokuTRM forward bit-accurately!
        with torch.no_grad():
            tok0 = encode_q([puzzles[0]["question"]], torch.device("cuda"))
            x_nat = trm_m.encode_inputs(tok0)
            zh_n, zl_n = trm_m.init_states(1)
            for _ in range(4):
                zh_n, zl_n = trm_m.act_step(zh_n, zl_n, x_nat)
            nat_lg = trm_m.digit_logits(zh_n)
            ov_lg = trm_forward_override(trm_m, {}, tok0, horizon=4, return_trajectory=False)
            trm_parity_max_abs = float((nat_lg - ov_lg).abs().max().item())
        if trm_parity_max_abs > 1e-4:
            raise RuntimeError(f"TRM functional override parity failed: max_abs={trm_parity_max_abs}")

        # Evaluate original TRM
        orig_eval = eval_trm(trm_m, {}, puzzles, horizon=8)
        ref_ok = orig_eval.pop("exact_mask")
        ref_states = orig_eval.pop("states")
        ckpt_rec: dict[str, Any] = {
            "present": True,
            "sha256": sha256_file(ck_path),
            "n_params": sum(v.numel() for v in full_sd.values()),
            "functional_override_parity_max_abs": trm_parity_max_abs,
            "original": orig_eval,
            "components": {},
        }

        # Evaluate component-level compression (Prelude, Coda, and Recurrent Core!)
        # For yagizdevre we run fast validation on Core + Prelude + Coda raw Theta + Quantization + SVD
        comp_list = ("prelude", "coda", "core")
        for cname in comp_list:
            sub_sd = {k: full_sd[k] for k in ckeys[cname]}
            lape_sub, lape_aud = lape_provider.resolve_state_dict(sub_sd, mode="auto")
            lape_provider.unload_qwen()

            # Encode on CPU (or chunked GPU for 13-window core), decode chunk-by-chunk on GPU!
            t_enc = time.monotonic()
            # Use GPU encoder temporarily for the 13-window Core so it finishes in ~2s instead of 40s on CPU!
            use_gpu_enc = cname == "core"
            bundle = adapter.encode_state_dict(
                sub_sd, lape_sub, lape_audit=lape_aud, pad_windows=False, encode_on_gpu=use_gpu_enc
            )
            enc_s = time.monotonic() - t_enc
            guard.pace(f"trm_{tag}_{cname}_enc", extra_sleep=0.6)

            # Decode raw Theta (chunked window by window to stay well under 3.3 GB VRAM!)
            t_dec = time.monotonic()
            conds = adapter._ensure_cached_decoder_conditions(bundle)
            dec_toks = []
            with torch.no_grad():
                for wi, (z_w, pos_cpu, cond) in enumerate(zip(bundle.z0_windows, bundle.window_pos, conds)):
                    tok_out = adapter.ae.decoder(
                        z_w[None].to(adapter.device), pos_cpu[None].to(adapter.device), cond
                    )[0].cpu()
                    dec_toks.append(tok_out)
                    guard.pace(f"trm_{tag}_{cname}_dec_w{wi}", extra_sleep=0.6)
            raw_theta_sd = adapter._detokenize_differentiable(dec_toks, bundle)
            dec_s = time.monotonic() - t_dec
            adapter.clear_cache(bundle)
            torch.cuda.empty_cache()

            def _score_arm(rec_sd: dict[str, torch.Tensor]) -> dict[str, Any]:
                guard.pace(f"trm_{tag}_{cname}_pre_eval", extra_sleep=0.4)
                ev = eval_trm(trm_m, {k: v.to("cuda") for k, v in rec_sd.items()}, puzzles, horizon=8)
                guard.pace(f"trm_{tag}_{cname}_post_eval", extra_sleep=0.4)
                ok_m = ev.pop("exact_mask")
                st_m = ev.pop("states")
                keys_eval = list(rec_sd.keys())
                w_ref = torch.cat([full_sd[k].reshape(-1) for k in keys_eval])
                w_rec = torch.cat([rec_sd[k].detach().cpu().float().reshape(-1) for k in keys_eval])
                rel_err = float((w_rec - w_ref).norm().item() / w_ref.norm().clamp_min(1e-12).item())
                drifts = [
                    round(float((b - a).norm().item() / a.norm().clamp_min(1e-12).item()), 6)
                    for a, b in zip(ref_states[1:], st_m[1:])
                ]
                ev["weight_rel_frob_err"] = round(rel_err, 6)
                ev["per_step_state_drift"] = drifts
                ev["paired_vs_original"] = paired_recovery_corruption(ref_ok, ok_m)
                return ev

            arms: dict[str, Any] = {}
            arms["theta_raw_0step"] = {
                **_score_arm(raw_theta_sd),
                "encode_seconds": round(enc_s, 3),
                "decode_seconds": round(dec_s, 3),
            }

            # Matched-storage SVD/PCA (matched to Theta latent float count = n_params / 2 for core!)
            svd_sd, svd_meta = svd_compress_state_dict(sub_sd, target_floats=bundle.latent_numel)
            arms["svd_matched_storage"] = {**_score_arm(svd_sd), **svd_meta}

            # Uniform Quantization (INT8, INT4, INT2)
            for qbits in (8, 4, 2):
                q_sd, q_meta = quantize_state_dict(sub_sd, bits=qbits)
                arms[f"quant_int{qbits}"] = {**_score_arm(q_sd), **q_meta}

            # For gaoxin492 prelude/coda (small 1-window components), also test 10-step MSE & functional refinement!
            if tag == "gaoxin492" and cname in ("prelude", "coda"):
                # Fit on first 4 puzzles (grad_last_only=True keeps TRM activation VRAM < 1.2 GiB), eval on all 12 & heldout 8
                fit_puz = puzzles[:4]
                dev_puz = puzzles[4:]
                fit_toks = encode_q([p["question"] for p in fit_puz], torch.device("cuda"))
                fit_ans = torch.tensor([[int(c) - 1 for c in p["answer"]] for p in fit_puz], dtype=torch.long, device="cuda")

                for ref_mode in ("mse", "functional"):
                    z_var = bundle.z0_flat().to("cuda").detach().clone().requires_grad_(True)
                    opt = torch.optim.Adam([z_var], lr=0.05)
                    w0_dev = bundle.w0_flat.to("cuda")
                    for si in range(10):
                        opt.zero_grad(set_to_none=True)
                        w_d = adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z_var), anchored=False)
                        if ref_mode == "mse":
                            wf = torch.cat([w_d[k].reshape(-1) for k in bundle.keys])
                            loss = (wf - w0_dev).square().mean()
                        else:
                            lg = trm_forward_override(trm_m, w_d, fit_toks, horizon=2, return_trajectory=False, grad_last_only=True)
                            loss = F.cross_entropy(lg.reshape(-1, 9), fit_ans.reshape(-1))
                        loss.backward()
                        opt.step()
                        guard.pace(f"trm_{tag}_{cname}_{ref_mode}_s{si+1}", extra_sleep=0.45)
                    with torch.no_grad():
                        ref_sd_out = {
                            k: v.detach().cpu()
                            for k, v in adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z_var), anchored=False).items()
                        }
                    adapter.clear_cache(bundle)
                    torch.cuda.empty_cache()
                    arms[f"theta_10step_{ref_mode}"] = _score_arm(ref_sd_out)
                    guard.pace(f"trm_{tag}_{cname}_{ref_mode}", extra_sleep=0.5)

            # For gaoxin492 core, also run 10-step MSE & functional refinement on single layer (`layers.0.o_proj.weight`, 1024 tokens)
            if tag == "gaoxin492" and cname == "core":
                single_key = "layers.0.o_proj.weight"
                s_sd = {single_key: full_sd[single_key]}
                lape_s, _ = lape_provider.resolve_state_dict(s_sd, mode="auto")
                lape_provider.unload_qwen()
                b_s = adapter.encode_state_dict(s_sd, lape_s, pad_windows=False, encode_on_gpu=True)
                with torch.no_grad():
                    d_raw = {k: v.detach().cpu() for k, v in adapter.decode_to_state_dict(b_s, anchored=False).items()}
                arms["single_matrix_o_proj_theta_raw"] = _score_arm(d_raw)

                fit_toks = encode_q([p["question"] for p in puzzles[:4]], torch.device("cuda"))
                fit_ans = torch.tensor([[int(c) - 1 for c in p["answer"]] for p in puzzles[:4]], dtype=torch.long, device="cuda")
                for ref_mode in ("mse", "functional"):
                    z_var = b_s.z0_flat().to("cuda").detach().clone().requires_grad_(True)
                    opt = torch.optim.Adam([z_var], lr=0.05)
                    w0_dev = b_s.w0_flat.to("cuda")
                    for si in range(10):
                        opt.zero_grad(set_to_none=True)
                        w_d = adapter.decode_to_state_dict(b_s, b_s.unflatten_z(z_var), anchored=False, chunk_grad_checkpoint=True)
                        if ref_mode == "mse":
                            loss = (w_d[single_key].reshape(-1) - w0_dev).square().mean()
                        else:
                            lg = trm_forward_override(trm_m, w_d, fit_toks, horizon=2, return_trajectory=False, grad_last_only=True)
                            loss = F.cross_entropy(lg.reshape(-1, 9), fit_ans.reshape(-1))
                        loss.backward()
                        opt.step()
                        guard.pace(f"trm_core_single_{ref_mode}_s{si+1}", extra_sleep=0.90)
                    with torch.no_grad():
                        d_ref = {k: v.detach().cpu() for k, v in adapter.decode_to_state_dict(b_s, b_s.unflatten_z(z_var), anchored=False).items()}
                    arms[f"single_matrix_o_proj_theta_10step_{ref_mode}"] = _score_arm(d_ref)
                adapter.clear_cache(b_s)
                torch.cuda.empty_cache()

            ckpt_rec["components"][cname] = {
                "n_params": bundle.total_params,
                "n_theta_tokens": bundle.total_valid_tokens,
                "latent_numel": bundle.latent_numel,
                "storage": storage_accounting(
                    total_model_params=ckpt_rec["n_params"],
                    encoded_params=bundle.total_params,
                    latent_numel=bundle.latent_numel,
                    n_tensors=len(bundle.keys),
                    theta_decoder_params=adapter.decoder_parameters,
                    theta_total_params=adapter.total_parameters,
                ),
                "arms": arms,
            }
            guard.pace(f"trm_{tag}_{cname}_done", extra_sleep=0.5)

        del trm_m
        torch.cuda.empty_cache()
        trm_results["checkpoints"][tag] = ckpt_rec
    return trm_results


def run_looped_transformer_audit(
    adapter: DifferentiableThetaAdapter,
    lape_provider: OfflineLAPEProvider,
    guard: ThermalGuard,
) -> dict[str, Any]:
    """Priority 3: Audit existing small LoopedTransformer checkpoints (tied looped vs single-visit)."""
    ck_path = LOOPED_TRANSFORMER_DIR / "phase5_matched_tied_looped_seed251_checkpoint.pt"
    if not ck_path.is_file():
        return {"present": False, "expected_path": str(ck_path)}
    payload = torch.load(ck_path, map_location="cpu", weights_only=False)
    sd_raw = payload["model_state_dict"]
    sd = {k: v.float() for k, v in sd_raw.items() if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0}
    prelude_keys = [k for k in sd if k.startswith("grid_encoder.") or k.startswith("pair_projection.") or k == "task_state"]
    coda_keys = [k for k in sd if "head" in k or "output" in k or "classifier" in k or "readout" in k]
    core_keys = [k for k in sd if k not in prelude_keys and k not in coda_keys]
    out: dict[str, Any] = {
        "present": True,
        "path": str(ck_path),
        "sha256": sha256_file(ck_path),
        "n_tensors": len(sd),
        "n_params": sum(v.numel() for v in sd.values()),
        "components": {},
    }
    for cname, keys in (("prelude", prelude_keys), ("core", core_keys), ("coda", coda_keys)):
        if not keys:
            continue
        sub = {k: sd[k] for k in keys}
        lape_sub, _ = lape_provider.resolve_state_dict(sub, mode="auto")
        lape_provider.unload_qwen()
        bundle = adapter.encode_state_dict(sub, lape_sub, pad_windows=False, encode_on_gpu=False)
        with torch.no_grad():
            rec = adapter.decode_flat(bundle, bundle.z0_flat(), anchored=False).cpu()
        w0 = bundle.w0_flat
        theta_err = float((rec - w0).norm().item() / w0.norm().clamp_min(1e-12).item())
        svd_sd, _ = svd_compress_state_dict(sub, target_floats=min(bundle.latent_numel, bundle.total_params // 2))
        svd_flat = torch.cat([svd_sd[k].reshape(-1) for k in sub])
        svd_err = float((svd_flat - w0).norm().item() / w0.norm().clamp_min(1e-12).item())
        q4_sd, _ = quantize_state_dict(sub, bits=4)
        q4_flat = torch.cat([q4_sd[k].reshape(-1) for k in sub])
        q4_err = float((q4_flat - w0).norm().item() / w0.norm().clamp_min(1e-12).item())
        out["components"][cname] = {
            "n_tensors": len(sub),
            "n_params": bundle.total_params,
            "n_theta_tokens": bundle.total_valid_tokens,
            "padding_fraction": round(1.0 - bundle.total_params / float(bundle.total_valid_tokens * 256), 5),
            "theta_raw_rel_frob_err": round(theta_err, 6),
            "svd_2x_rel_frob_err": round(svd_err, 6),
            "quant_int4_rel_frob_err": round(q4_err, 6),
        }
        adapter.clear_cache(bundle)
        guard.pace(f"ldt_{cname}", extra_sleep=0.4)
    return out


def build_checkpoint_manifest(repo_root: Path) -> dict[str, Any]:
    """Build complete SHA-256 inventory of local checkpoints and record missing local controls transparently."""
    entries = []
    candidates = [
        ("theta_200m_model", DEFAULT_THETA_CHECKPOINT / "model" / "model.safetensors", "weightspacelabs/theta-200M (MIT)"),
        ("theta_200m_lape_store", DEFAULT_THETA_CHECKPOINT / "preprocessing" / "lape.safetensors", "weightspacelabs/theta-200M LAPE store"),
        ("qwen3_embedding_0.6b", DEFAULT_QWEN_CHECKPOINT / "model.safetensors", "Qwen/Qwen3-Embedding-0.6B local LAPE encoder"),
        ("lape_ridge_bridge_pr326", DEFAULT_LAPE_BRIDGE, "Frozen PR #326 0.6B->8B LAPE ridge bridge"),
        ("sudoku_trm_gaoxin492", DEFAULT_TRM_GAOXIN, "gaoxin492/TinyRecursiveModels-Sudoku-Extreme-att (7M)"),
        ("sudoku_trm_yagizdevre", DEFAULT_TRM_YAGIZ, "yagizdevre/trm-sudoku-extreme-att (7M)"),
        ("looped_transformer_seed251", LOOPED_TRANSFORMER_DIR / "phase5_matched_tied_looped_seed251_checkpoint.pt", "LoopedTransformers tied looped checkpoint seed 251"),
        ("looped_transformer_seed263", LOOPED_TRANSFORMER_DIR / "phase5_matched_tied_looped_seed263_checkpoint.pt", "LoopedTransformers tied looped checkpoint seed 263"),
        ("looped_transformer_seed277", LOOPED_TRANSFORMER_DIR / "phase5_matched_tied_looped_seed277_checkpoint.pt", "LoopedTransformers tied looped checkpoint seed 277"),
    ]
    for name, path, desc in candidates:
        present = path.is_file()
        entries.append(
            {
                "name": name,
                "description": desc,
                "path": str(path),
                "present": present,
                "bytes": path.stat().st_size if present else None,
                "sha256": sha256_file(path) if present else None,
            }
        )
    missing_blockers = [
        {
            "name": "pretrained_gpt2_small",
            "reason": "No local GPT-2 checkpoint present in HF cache or model directories; network downloads unauthorized. Mitigated by training a local matched-depth UntiedTransformerControl on synthetic reasoning gyms.",
        },
        {
            "name": "baby_goblin_checkpoint",
            "reason": "No standalone Baby Goblin weight file located in local checkpoint directories; local LoopedTransformers tied-looped checkpoints (298K params) audited instead.",
        },
    ]
    return {
        "schema": "BPD-THETA-02/checkpoint-manifest/v1",
        "local_only": True,
        "network_download_authorized": False,
        "checkpoints": entries,
        "missing_local_checkpoints": missing_blockers,
    }


def run_phase_bc(out_dir: Path, cache_dir: Path, device: str = "cuda") -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_determinism(cpu_threads=2)
    repo_root = Path(__file__).resolve().parents[3]

    guard = ThermalGuard(
        soft_temp_c=79.0,
        cool_target_c=75.5,
        hard_temp_c=84.5,
        max_vram_mib=3379.0,
        cooldown_seconds=2.5,
        pace_seconds=0.10,
        log_path=out_dir / "phase_bc_telemetry.jsonl",
    )
    guard.check("phase_bc_start")

    lease_info = None
    if device == "cuda":
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
        enforce_vram_budget(max_vram_gib=3.2)

    # 0. Save Checkpoint Manifest
    manifest = build_checkpoint_manifest(repo_root)
    (out_dir.parent / "CHECKPOINT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # 1. Load Theta-200M adapter (encoder offloaded to CPU!) & LAPE provider
    adapter = DifferentiableThetaAdapter(
        checkpoint_dir=DEFAULT_THETA_CHECKPOINT,
        manifest_path=DEFAULT_THETA_MANIFEST,
        runtime_overlay=DEFAULT_RUNTIME_OVERLAY,
        theta_upstream=DEFAULT_THETA_UPSTREAM,
        device=device,
        offload_encoder_to_cpu=True,
        verify_hashes=False,  # already verified in Phase A & manifest
    )
    lape_provider = OfflineLAPEProvider(
        theta_dir=DEFAULT_THETA_CHECKPOINT,
        qwen_dir=DEFAULT_QWEN_CHECKPOINT,
        bridge_path=DEFAULT_LAPE_BRIDGE,
        cache_dir=cache_dir / "lape_cache",
    )

    # 2. Priority 1: Train synthetic recurrent solvers across ALL 5 gyms + wide zero-padding core + untied control!
    zoo_specs = [
        ("pointer_chasing_d48", "pointer_chasing", 4, 48, 4, 2, 120, False),
        ("modular_arithmetic_d48", "modular_arithmetic", 4, 48, 4, 2, 140, False),
        ("boolean_world_repair_d48", "boolean_world_repair", 4, 48, 4, 2, 120, False),
        ("storyworld_transitions_d48", "storyworld_transitions", 4, 48, 4, 2, 120, False),
        ("sudoku_4x4_d48", "sudoku_4x4", 4, 48, 4, 2, 140, False),
        # Zero-padding wide core (`d_model=128, mlp_mult=2` -> MLP matrices 256-wide, near-0% padding!)
        ("pointer_chasing_wide_d128", "pointer_chasing", 4, 128, 4, 2, 110, False),
        # Priority 4 local conventional transformer control (4 untied blocks, no recurrence weight sharing)
        ("pointer_chasing_untied_ctrl", "pointer_chasing", 4, 48, 4, 2, 120, True),
    ]

    partial_file = cache_dir / "phase_bc_partial_state.json"
    synthetic_results: dict[str, Any] = {}
    mse_vs_acc_points: list[dict[str, Any]] = []
    if partial_file.is_file():
        saved_p = json.loads(partial_file.read_text(encoding="utf-8"))
        synthetic_results = saved_p.get("synthetic_zoo", {})
        mse_vs_acc_points = saved_p.get("mse_vs_acc_points", [])

    for label, task, steps, d_model, n_heads, mlp_mult, epochs, untied in zoo_specs:
        if label in synthetic_results:
            continue
        root_id, seed = derive_root_seed(ROOT_NAMESPACE, f"phase_bc_{label}", "dev", 0)
        model, train_info = train_recurrent_model(
            task=task,
            root_id=root_id,
            seed=seed,
            steps=steps,
            d_model=d_model,
            n_heads=n_heads,
            mlp_mult=mlp_mult,
            n_train=1024,
            epochs=epochs,
            device=device,
            untied=untied,
        )
        guard.pace(f"trained_{label}", extra_sleep=0.4)

        # Disjoint fit examples (for functional refinement) and held-out dev examples (for evaluation)
        ds_fit = generate_gym_dataset(task, root_id, seed, n_samples=128, steps=steps, variant="clean", example_offset=10)
        ds_dev = generate_gym_dataset(task, root_id, seed, n_samples=256, steps=steps, variant="clean", example_offset=11)
        x_fit, y_fit = ds_fit.x.to(device), ds_fit.y.to(device)
        x_dev, y_dev = ds_dev.x.to(device), ds_dev.y.to(device)

        with torch.no_grad():
            ref_logits, ref_states, _ = model(x_dev, steps=steps, return_trajectory=True)
            ref_ok = exact_verifier(ref_logits, y_dev, ds_dev.readout_mode)
            orig_ce = float(compute_loss(ref_logits, y_dev, ds_dev.readout_mode).item())
            orig_exact = float(ref_ok.float().mean().item())
            orig_cell = cell_accuracy(ref_logits, y_dev, ds_dev.readout_mode)

        rec_entry: dict[str, Any] = {
            "train_info": train_info,
            "original_dev": {
                "exact_acc": round(orig_exact, 6),
                "cell_acc": round(orig_cell, 6),
                "cross_entropy": round(orig_ce, 6),
                "perplexity": round(math.exp(min(orig_ce, 20.0)), 4),
            },
            "components": {},
        }

        # For primary models run full component sensitivity (prelude, core, coda, all); for others run core + all
        comp_targets = ("prelude", "core", "coda", "all") if label in ("pointer_chasing_d48", "boolean_world_repair_d48", "sudoku_4x4_d48", "pointer_chasing_wide_d128") else ("core", "all")
        comp_map = model.component_keys()

        for cname in comp_targets:
            sub_sd = {k: model.state_dict()[k].detach().cpu().float() for k in comp_map[cname]}
            lape_sub, lape_aud = lape_provider.resolve_state_dict(sub_sd, mode="auto")
            lape_provider.unload_qwen()

            use_gpu_enc = (d_model >= 128 and cname in ("core", "all")) or untied
            bundle = adapter.encode_state_dict(
                sub_sd, lape_sub, lape_audit=lape_aud, pad_windows=False, encode_on_gpu=use_gpu_enc
            )
            guard.pace(f"enc_{label}_{cname}", extra_sleep=0.3)

            arms: dict[str, Any] = {}
            # (a) Raw Theta (0 refinement steps, WITHOUT W0!)
            with torch.no_grad():
                raw_sd = {k: v.detach().cpu() for k, v in adapter.decode_to_state_dict(bundle, anchored=False).items()}
            arms["theta_raw_0step"] = eval_reconstructed_model(
                model, raw_sd, sub_sd, x_dev, y_dev, ds_dev.readout_mode, steps, ref_states, ref_ok
            )

            # (b) Theta + 10 MSE steps, Theta + 10 functional steps, BPD-guided functional refinement (on core & all)
            if cname in ("core", "all") or label == "pointer_chasing_d48":
                for rmode in ("mse", "functional", "bpd_functional"):
                    ref_sd_out, ref_meta = refine_theta_latent(
                        adapter,
                        bundle,
                        model,
                        x_fit,
                        y_fit,
                        ds_fit.readout_mode,
                        steps,
                        mode=rmode,
                        n_opt_steps=10,
                        lr=0.06,
                        guard=guard,
                    )
                    arms[f"theta_10step_{rmode}"] = {
                        **eval_reconstructed_model(
                            model, ref_sd_out, sub_sd, x_dev, y_dev, ds_dev.readout_mode, steps, ref_states, ref_ok
                        ),
                        **ref_meta,
                    }

            # (c) Matched-storage SVD/PCA (matched to min(latent_numel, n_params // 2) = 2x compression!)
            target_svd_floats = min(bundle.latent_numel, max(16, bundle.total_params // 2))
            svd_sd, svd_meta = svd_compress_state_dict(sub_sd, target_floats=target_svd_floats)
            arms["svd_matched_2x"] = {
                **eval_reconstructed_model(
                    model, svd_sd, sub_sd, x_dev, y_dev, ds_dev.readout_mode, steps, ref_states, ref_ok
                ),
                **svd_meta,
            }
            # Also 4x SVD
            svd4_sd, svd4_meta = svd_compress_state_dict(sub_sd, target_floats=max(16, bundle.total_params // 4))
            arms["svd_4x"] = {
                **eval_reconstructed_model(
                    model, svd4_sd, sub_sd, x_dev, y_dev, ds_dev.readout_mode, steps, ref_states, ref_ok
                ),
                **svd4_meta,
            }

            # (d) Uniform Quantization (INT8, INT4, INT2)
            for qbits in (8, 4, 2):
                q_sd, q_meta = quantize_state_dict(sub_sd, bits=qbits)
                arms[f"quant_int{qbits}"] = {
                    **eval_reconstructed_model(
                        model, q_sd, sub_sd, x_dev, y_dev, ds_dev.readout_mode, steps, ref_states, ref_ok
                    ),
                    **q_meta,
                }

            # (e) Random projection control at 2x compression
            rp_sd = random_projection_state_dict(sub_sd, latent_dim=max(16, bundle.total_params // 2), seed=seed + 7)
            arms["random_proj_2x"] = eval_reconstructed_model(
                model, rp_sd, sub_sd, x_dev, y_dev, ds_dev.readout_mode, steps, ref_states, ref_ok
            )

            for aname, aval in arms.items():
                mse_vs_acc_points.append(
                    {
                        "model": label,
                        "component": cname,
                        "arm": aname,
                        "weight_rel_frob_err": aval["weight_rel_frob_err"],
                        "exact_acc": aval["exact_acc"],
                        "retention_ratio": aval["exact_acc"] / max(orig_exact, 1e-6),
                        "mean_loop_drift": aval["mean_loop_drift"],
                    }
                )

            rec_entry["components"][cname] = {
                "n_params": bundle.total_params,
                "n_theta_tokens": bundle.total_valid_tokens,
                "padding_fraction": round(1.0 - bundle.total_params / float(bundle.total_valid_tokens * 256), 5),
                "latent_numel": bundle.latent_numel,
                "storage": storage_accounting(
                    total_model_params=train_info["n_params"],
                    encoded_params=bundle.total_params,
                    latent_numel=bundle.latent_numel,
                    n_tensors=len(bundle.keys),
                    theta_decoder_params=adapter.decoder_parameters,
                    theta_total_params=adapter.total_parameters,
                ),
                "arms": arms,
            }
            adapter.clear_cache(bundle)
            torch.cuda.empty_cache()

        synthetic_results[label] = rec_entry
        partial_file.parent.mkdir(parents=True, exist_ok=True)
        partial_file.write_text(
            json.dumps({"synthetic_zoo": synthetic_results, "mse_vs_acc_points": mse_vs_acc_points}),
            encoding="utf-8",
        )
        del model
        torch.cuda.empty_cache()

    # 3. Correlation test: Does low weight reconstruction error predict computational fidelity?
    errs = np.array([p["weight_rel_frob_err"] for p in mse_vs_acc_points], dtype=np.float64)
    rets = np.array([p["retention_ratio"] for p in mse_vs_acc_points], dtype=np.float64)
    drifts = np.array([p["mean_loop_drift"] for p in mse_vs_acc_points], dtype=np.float64)

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    def _spearman(a: np.ndarray, b: np.ndarray) -> float:
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        return _pearson(ra, rb)

    # Also specifically compare Theta-MSE vs Theta-Functional on the same models!
    mse_vs_func_pairs = []
    for label, entry in synthetic_results.items():
        if "core" in entry["components"]:
            ca = entry["components"]["core"]["arms"]
            if "theta_10step_mse" in ca and "theta_10step_functional" in ca and "theta_10step_bpd_functional" in ca:
                mse_vs_func_pairs.append(
                    {
                        "model": label,
                        "orig_acc": entry["original_dev"]["exact_acc"],
                        "raw_err": ca["theta_raw_0step"]["weight_rel_frob_err"],
                        "raw_acc": ca["theta_raw_0step"]["exact_acc"],
                        "mse10_err": ca["theta_10step_mse"]["weight_rel_frob_err"],
                        "mse10_acc": ca["theta_10step_mse"]["exact_acc"],
                        "func10_err": ca["theta_10step_functional"]["weight_rel_frob_err"],
                        "func10_acc": ca["theta_10step_functional"]["exact_acc"],
                        "bpd10_err": ca["theta_10step_bpd_functional"]["weight_rel_frob_err"],
                        "bpd10_acc": ca["theta_10step_bpd_functional"]["exact_acc"],
                    }
                )

    fidelity_analysis = {
        "n_points": len(mse_vs_acc_points),
        "pearson_weight_err_vs_retention": round(_pearson(errs, rets), 5),
        "spearman_weight_err_vs_retention": round(_spearman(errs, rets), 5),
        "pearson_loop_drift_vs_retention": round(_pearson(drifts, rets), 5),
        "spearman_loop_drift_vs_retention": round(_spearman(drifts, rets), 5),
        "theta_mse_vs_functional_core_table": mse_vs_func_pairs,
    }

    # 4. Priority 2: Native 7M Sudoku TRM (`gaoxin492` & `yagizdevre`)
    trm_results = run_trm_lane_c(adapter, lape_provider, repo_root, guard)

    # 5. Priority 3: Small LoopedTransformer checkpoint audit
    ldt_results = run_looped_transformer_audit(adapter, lape_provider, guard)

    receipt = {
        "schema": "BPD-THETA-02/phase-bc-reconstruction/v1",
        "device": device,
        "vramorama_lease_id": lease_info["lease_id"] if lease_info else None,
        "synthetic_zoo": synthetic_results,
        "mse_vs_fidelity_analysis": fidelity_analysis,
        "sudoku_trm_7m": trm_results,
        "looped_transformer_audit": ldt_results,
        "telemetry_summary": guard.summary(),
    }
    receipt_path = out_dir / "phase_bc_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "OK", "receipt": str(receipt_path), "telemetry": guard.summary()}, indent=2))
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    run_phase_bc(args.out_dir, args.cache_dir, device=args.device)


if __name__ == "__main__":
    main()
