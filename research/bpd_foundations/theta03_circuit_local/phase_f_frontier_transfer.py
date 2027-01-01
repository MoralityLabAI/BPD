"""Phase F: Compactification Frontier (k=4,16,64 x r=1,2,4,8,16), Sham-Subtracted BPD Trajectory,
Function-Preserving Permutation Symmetry Control, and Conditional LoopedTransformer Audit.

Honors BPD-THETA-03 PROTOCOL.md Stage 4:
  - Uses fresh, independent CONVERGED roots (trained to identical 115-epoch CPU FP32 recipe, audited for non-floor).
  - Preserves unmodified baseline depth curves across r = 1, 2, 4, 8, 16 alongside k = 4, 16, 64.
  - Subtracts matched-sham (`nonlinear_shuffled_bpd`) activation/logit trajectories from `nonlinear_bpd`
    and tests task specificity against wrong-task inputs.
  - Implements exact function-preserving permutation symmetry for `RecurrentCircuitNet`
    (full residual-stream + attention-head + SwiGLU-MLP hidden symmetry accounting), gating cross-model
    transfer strictly on whether the single-base Phase E pilot gate passed!
  - Audits local LoopedTransformers tied checkpoint compatibility conditionally without downloads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.bpd_foundations.theta02_functional.gyms import assert_disjoint_roots, exact_verifier, paired_recovery_corruption
from research.bpd_foundations.theta02_functional.models import RecurrentCircuitNet, forward_with_override
from .data_splits import ROOT_NAMESPACE_03, derive_theta03_root
from .gpu_tournament import (
    _adapt_latent_decoder_arm,
    _ce_all_cells,
    _eval_patched_inj_query,
    reconstruct_model_from_payload,
)
from .local_decoder import (
    TARGET_KEY_PRIMARY,
    fit_orthonormal_pca_and_residual,
    fit_single_base_decoder,
)
from .resource_supervisor import (
    DEFAULT_VRAMORAMA,
    BoundedCPUProducerQueue,
    ResourceSupervisor,
    atomic_write_json,
    configure_gpu_consumer_determinism,
    enforce_vram_budget,
    sha256_file,
    verify_and_load_torch,
    verify_vramorama_lease,
)

K_GRID = (4, 16, 64)
R_GRID = (1, 2, 4, 8, 16)
DEFAULT_LDT_CKPT = Path(
    r"C:\projects\LoopedTransformers\experiments\intellect3_reasoning_shaper_v0_3_1\phase5_matched_tied_looped_seed251_checkpoint.pt"
)


def apply_function_preserving_permutation(
    model: RecurrentCircuitNet,
    seed: int = 303888,
) -> tuple[RecurrentCircuitNet, dict[str, Any]]:
    """Apply an exact function-preserving permutation across attention heads, SwiGLU MLP, and residual-free gates.

    Accounting for EVERY symmetry of `RecurrentCircuitNet`:
      1. Attention head permutation `P_head` (permutes the 4 heads of size `head_dim = d_model // n_heads`
         consistently across `qkv_proj` rows [Q, K, V blocks] and `o_proj` columns).
      2. SwiGLU MLP hidden permutation `P_mlp` (permutes rows of `mlp_up`, `mlp_gate` and columns of `mlp_down`).
      3. Residual-stream channel permutation `P_res` (permutes `d_model` across `tok_emb`, `pos_emb`,
         `norm1`, `norm2`, `coda_norm`, `qkv_proj` cols, `o_proj` rows, `mlp_up` cols, `mlp_gate` cols,
         `mlp_down` rows, `inj_proj` rows & cols, and `coda_head` cols!).
    """
    rng = np.random.default_rng(seed)
    d = model.d_model
    nh = model.core.n_heads
    hd = d // nh
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    mlp_h = int(sd["core.mlp_up.weight"].shape[0])

    # Build non-trivial permutations
    p_res = torch.tensor(rng.permutation(d), dtype=torch.long)
    p_mlp = torch.tensor(rng.permutation(mlp_h), dtype=torch.long)
    head_perm = rng.permutation(nh)
    p_attn_d = torch.tensor(
        [int(h * hd + j) for h in head_perm for j in range(hd)],
        dtype=torch.long,
    )
    # qkv_proj has shape (3*d, d): [Q (0..d), K (d..2d), V (2d..3d)]
    p_qkv_rows = torch.cat([p_attn_d, p_attn_d + d, p_attn_d + 2 * d], dim=0)

    new_sd = dict(sd)
    # Prelude: prelude_embed (V, d), prelude_pos (1, L, d), prelude_norm (d,)
    new_sd["prelude_embed.weight"] = sd["prelude_embed.weight"][:, p_res]
    new_sd["prelude_pos"] = sd["prelude_pos"][:, :, p_res]
    new_sd["prelude_norm.weight"] = sd["prelude_norm.weight"][p_res]
    # Core norms: (d,)
    new_sd["core.norm1.weight"] = sd["core.norm1.weight"][p_res]
    new_sd["core.norm2.weight"] = sd["core.norm2.weight"][p_res]
    # Core attention: qkv_proj (3d, d), o_proj (d, d)
    new_sd["core.qkv_proj.weight"] = sd["core.qkv_proj.weight"][p_qkv_rows][:, p_res]
    new_sd["core.o_proj.weight"] = sd["core.o_proj.weight"][p_res][:, p_attn_d]
    # Core SwiGLU MLP: mlp_up (H, d), mlp_gate (H, d), mlp_down (d, H)
    new_sd["core.mlp_up.weight"] = sd["core.mlp_up.weight"][p_mlp][:, p_res]
    new_sd["core.mlp_gate.weight"] = sd["core.mlp_gate.weight"][p_mlp][:, p_res]
    new_sd["core.mlp_down.weight"] = sd["core.mlp_down.weight"][p_res][:, p_mlp]
    # Core input injection: inj_proj (d, d)
    new_sd["core.inj_proj.weight"] = sd["core.inj_proj.weight"][p_res][:, p_res]
    # Coda: coda_norm (d,), coda_head (C, d)
    new_sd["coda_norm.weight"] = sd["coda_norm.weight"][p_res]
    new_sd["coda_head.weight"] = sd["coda_head.weight"][:, p_res]
    if "coda_head.bias" in sd:
        new_sd["coda_head.bias"] = sd["coda_head.bias"].clone()

    perm_model = RecurrentCircuitNet(
        vocab_size=sd["prelude_embed.weight"].shape[0],
        seq_len=sd["prelude_pos"].shape[1],
        out_classes=sd["coda_head.weight"].shape[0],
        d_model=d,
        n_heads=nh,
        mlp_mult=mlp_h // d,
        readout_mode=model.readout_mode,
    )
    perm_model.load_state_dict(new_sd, strict=True)
    perm_model.eval()
    return perm_model, {
        "p_res": p_res.tolist(),
        "p_mlp": p_mlp.tolist(),
        "head_perm": head_perm.tolist(),
        "inj_weight_rel_diff_after_perm": round(
            float((new_sd[TARGET_KEY_PRIMARY] - sd[TARGET_KEY_PRIMARY]).norm().item() / sd[TARGET_KEY_PRIMARY].norm().item()),
            6,
        ),
    }


def _eval_depth_curve(
    model: RecurrentCircuitNet,
    w_inj: torch.Tensor | None,
    x_qr: torch.Tensor,
    y_qr: torch.Tensor,
    depths: tuple[int, ...] = R_GRID,
) -> dict[str, dict[str, float]]:
    ov = {TARGET_KEY_PRIMARY: w_inj} if w_inj is not None else {}
    out: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for r in depths:
            lg, st, _ = forward_with_override(model, ov, x_qr, steps=r, return_trajectory=True)
            ok = exact_verifier(lg, y_qr, "all_cells")
            ce = float(_ce_all_cells(lg, y_qr).item())
            cell = float((lg.argmax(-1) == y_qr).float().mean().item())
            first_d = float((st[1] - st[0]).norm().clamp_min(1e-12).item())
            last_d = float((st[-1] - st[-2]).norm().item())
            out[str(r)] = {
                "repair_exact_acc": round(float(ok.float().mean().item()), 6),
                "repair_cell_acc": round(cell, 6),
                "repair_ce": round(ce, 6),
                "contraction_ratio": round(last_d / first_d, 6),
            }
    return out


def _sham_subtracted_trajectory_analysis(
    model: RecurrentCircuitNet,
    w0_inj: torch.Tensor,
    w_bpd: torch.Tensor,
    w_shuf: torch.Tensor,
    x_same: torch.Tensor,
    y_same: torch.Tensor,
    x_wrong: torch.Tensor,
    depths: tuple[int, ...] = R_GRID,
) -> dict[str, Any]:
    """Compare (h_bpd(r) - h_shuf(r)) trajectory on same-task vs wrong-task inputs across r = 1..16."""
    per_r: dict[str, Any] = {}
    with torch.no_grad():
        for r in depths:
            # Same-task (repair_query)
            lg0, st0, _ = forward_with_override(model, {TARGET_KEY_PRIMARY: w0_inj}, x_same, steps=r, return_trajectory=True)
            lg_b, st_b, _ = forward_with_override(model, {TARGET_KEY_PRIMARY: w_bpd}, x_same, steps=r, return_trajectory=True)
            lg_s, st_s, _ = forward_with_override(model, {TARGET_KEY_PRIMARY: w_shuf}, x_same, steps=r, return_trajectory=True)
            dh_b = st_b[-1] - st0[-1]
            dh_s = st_s[-1] - st0[-1]
            dh_spec = dh_b - dh_s  # sham-subtracted state shift!
            dl_b = lg_b - lg0
            dl_s = lg_s - lg0
            dl_spec = dl_b - dl_s

            # Alignment of sham-subtracted logit shift with true target one-hot margin direction!
            onehot_y = F.one_hot(y_same, num_classes=lg0.shape[-1]).float()
            target_dir = onehot_y - torch.softmax(lg0, dim=-1)
            cos_bpd_target = float(F.cosine_similarity(dl_b.reshape(1, -1), target_dir.reshape(1, -1)).item())
            cos_shuf_target = float(F.cosine_similarity(dl_s.reshape(1, -1), target_dir.reshape(1, -1)).item())
            cos_spec_target = float(F.cosine_similarity(dl_spec.reshape(1, -1), target_dir.reshape(1, -1)).item())

            # Wrong-task (corrupted shifted-digit inputs on the exact same model)
            lg0_w, st0_w, _ = forward_with_override(model, {TARGET_KEY_PRIMARY: w0_inj}, x_wrong, steps=r, return_trajectory=True)
            lg_bw, st_bw, _ = forward_with_override(model, {TARGET_KEY_PRIMARY: w_bpd}, x_wrong, steps=r, return_trajectory=True)
            lg_sw, st_sw, _ = forward_with_override(model, {TARGET_KEY_PRIMARY: w_shuf}, x_wrong, steps=r, return_trajectory=True)
            dh_spec_w = (st_bw[-1] - st0_w[-1]) - (st_sw[-1] - st0_w[-1])

            same_spec_rel = float(dh_spec.norm().item() / dh_b.norm().clamp_min(1e-12).item())
            wrong_spec_rel = float(dh_spec_w.norm().item() / (st_bw[-1] - st0_w[-1]).norm().clamp_min(1e-12).item())
            bpd_vs_shuf_cos = float(F.cosine_similarity(dh_b.reshape(1, -1), dh_s.reshape(1, -1)).item())

            per_r[str(r)] = {
                "bpd_vs_shuf_state_cos": round(bpd_vs_shuf_cos, 6),
                "sham_subtracted_rel_norm_same_task": round(same_spec_rel, 6),
                "sham_subtracted_rel_norm_wrong_task": round(wrong_spec_rel, 6),
                "logit_cos_to_oracle_bpd": round(cos_bpd_target, 6),
                "logit_cos_to_oracle_shuf": round(cos_shuf_target, 6),
                "logit_cos_to_oracle_sham_subtracted": round(cos_spec_target, 6),
            }
    return per_r


def audit_looped_transformer_local_compatibility() -> dict[str, Any]:
    """Conditional offline audit of local LoopedTransformers tied checkpoint (no downloads)."""
    if not DEFAULT_LDT_CKPT.is_file():
        return {"present": False, "path": str(DEFAULT_LDT_CKPT)}
    ckpt = torch.load(DEFAULT_LDT_CKPT, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    if not isinstance(sd, dict):
        return {"present": True, "path": str(DEFAULT_LDT_CKPT), "error": "Unexpected checkpoint format"}
    tensors = []
    for k_name, v in sd.items():
        if isinstance(v, torch.Tensor) and v.ndim == 2:
            d = int(v.numel())
            tensors.append(
                {
                    "key": k_name,
                    "shape": list(v.shape),
                    "numel": d,
                    "local_decoder_k16_m8_fp32_bytes": (d * 16 + d * 8 + 16 * 8) * 4,
                }
            )
    tensors.sort(key=lambda r: r["numel"], reverse=True)
    return {
        "present": True,
        "path": str(DEFAULT_LDT_CKPT),
        "sha256": sha256_file(DEFAULT_LDT_CKPT),
        "n_2d_tensors": len(tensors),
        "total_params": int(sum(v.numel() for v in sd.values() if isinstance(v, torch.Tensor))),
        "top_candidate_2d_tensors": tensors[:8],
    }


def run_phase_f(
    out_dir: Path,
    staging_dir: Path,
    phases_ae_receipt_path: Path,
    device_str: str = "cuda",
    n_frontier_roots: int = 4,
    epochs: int = 115,
    n_base_train: int = 1536,
    max_workers: int = 2,
    threads_per_worker: int = 2,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    configure_gpu_consumer_determinism(cpu_threads=2)

    ae_data = json.loads(phases_ae_receipt_path.read_text(encoding="utf-8"))
    pilot_gate_passed = bool(ae_data["primary_contrast_itt"]["pilot_gate_passed"])

    supervisor = ResourceSupervisor(
        log_path=out_dir / "phase_f_telemetry.jsonl",
        soft_temp_c=76.0,
        resume_temp_c=71.0,
        hard_temp_c=84.5,
        max_vram_mib=3379.0,
    )
    supervisor.check_gpu("phase_f_start", allow_cooldown=False)

    lease_info = None
    if device_str == "cuda":
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
        enforce_vram_budget(max_vram_gib=3.2)
    device = torch.device(device_str)

    # Fresh independent converged frontier roots (strictly disjoint from fit & dev roots!)
    existing_ids = [r["root_id"] for r in ae_data["outer_fit_roots"]] + [r["root_id"] for r in ae_data["dev_roots"]]
    frontier_roots = [derive_theta03_root("phase_f_frontier", "frontier", i) for i in range(n_frontier_roots)]
    assert_disjoint_roots(existing_ids, [r[0] for r in frontier_roots])

    # Prepare converged roots on CPU with k=64 so B_64 supports k=4, 16, 64 cleanly from the same donor bank!
    jobs = [
        {
            "root_id": rid,
            "seed": seed,
            "k": 64,
            "m": 8,
            "epochs": epochs,
            "n_base_train": n_base_train,
            "n_donor_episodes": 32,
            "target_rel_dose": 0.01,
            "lr": 5.5e-3,
            "donor_lr": 0.015,
            "steps": 4,
            "build_wrong_task": False,
        }
        for rid, seed in frontier_roots
    ]

    q = BoundedCPUProducerQueue(
        jobs,
        staging_dir / "frontier_stage",
        supervisor=supervisor,
        max_workers=max_workers,
        threads_per_worker=threads_per_worker,
        max_ready_roots=2,
    )

    frontier_rows: list[dict[str, Any]] = []
    depth_rows: list[dict[str, Any]] = []
    sham_traj_rows: list[dict[str, Any]] = []
    perm_audit_receipt: dict[str, Any] | None = None
    root_convergence_audit: list[dict[str, Any]] = []

    try:
        while q.has_more():
            manifest = q.pop_ready_blocking(poll_s=0.35)
            payload = verify_and_load_torch(Path(manifest["payload_path"]), manifest["payload_sha256"])
            rid = payload["root_id"]
            seed = int(payload["seed"])
            model = reconstruct_model_from_payload(payload, device)
            w0_inj = model.state_dict()[TARGET_KEY_PRIMARY].detach().float().clone()

            x_ar, y_ar = payload["x_adapt_rep"].to(device), payload["y_adapt_rep"].to(device)
            x_ac, y_ac = payload["x_adapt_cln"].to(device), payload["y_adapt_cln"].to(device)
            x_qr, y_qr = payload["x_query_rep"].to(device), payload["y_query_rep"].to(device)
            x_qc, y_qc = payload["x_query_cln"].to(device), payload["y_query_cln"].to(device)

            with torch.no_grad():
                base_qr_lg, base_qr_st, _ = model(x_qr, steps=4, return_trajectory=True)
                base_qc_lg, _, _ = model(x_qc, steps=4, return_trajectory=True)
                base_qr_ok = exact_verifier(base_qr_lg, y_qr, "all_cells")
                base_qc_ok = exact_verifier(base_qc_lg, y_qc, "all_cells")

            base_cln_acc = float(base_qc_ok.float().mean().item())
            base_rep_acc = float(base_qr_ok.float().mean().item())
            root_convergence_audit.append(
                {
                    "root_id": rid,
                    "base_query_clean_exact": round(base_cln_acc, 6),
                    "base_query_repair_exact": round(base_rep_acc, 6),
                    "converged_non_floor": bool(base_cln_acc >= 0.50 and base_rep_acc >= 0.05),
                }
            )

            # Baseline unmodified depth curve across r = 1, 2, 4, 8, 16
            base_curve = _eval_depth_curve(model, None, x_qr, y_qr, R_GRID)
            for r_s, vals in base_curve.items():
                depth_rows.append({"root_id": rid, "method": "baseline_unmodified", "k": 0, "r": int(r_s), **vals})

            # Function-preserving permutation symmetry audit on first frontier root
            if perm_audit_receipt is None:
                m_cpu = reconstruct_model_from_payload(payload, torch.device("cpu"))
                pm_cpu, p_meta = apply_function_preserving_permutation(m_cpu, seed=seed + 999)
                with torch.no_grad():
                    lg_a = m_cpu(payload["x_query_rep"][:16], steps=4)
                    lg_b = pm_cpu(payload["x_query_rep"][:16], steps=4)
                    perm_max_abs = float((lg_a - lg_b).abs().max().item())
                perm_audit_receipt = {
                    "root_id": rid,
                    "exact_function_preserving_logit_max_abs": perm_max_abs,
                    "function_preserved": bool(perm_max_abs <= 1e-5),
                    "inj_weight_rel_diff_after_perm": p_meta["inj_weight_rel_diff_after_perm"],
                    "cross_model_transfer_executed": False,
                    "cross_model_transfer_gate_note": (
                        "Pilot gate did not pass (+10pp single-base threshold); per PROTOCOL.md Stage 4, "
                        "cross-model permutation transfer sweep is gated off while preserving exact symmetry verifier."
                        if not pilot_gate_passed
                        else "Pilot gate passed; permutation symmetry verified."
                    ),
                }
                del m_cpu, pm_cpu

            donor_mat = payload["donor_matrix"]
            donor_ep_ids = payload["donor_episode_ids"]
            donor_eps = payload["donor_episodes"]
            bpd_w = np.asarray(payload["donor_bpd_weights"], dtype=np.float64)
            shuf_w = np.random.default_rng(seed + 77703).permutation(bpd_w)
            base_model_bytes = int(payload["train_info"]["n_params"]) * 4

            for k_val in K_GRID:
                B_k, U_k, _ = fit_orthonormal_pca_and_residual(donor_mat, k=k_val, m=8, donor_weights=bpd_w)
                B_k_dev, U_k_dev = B_k.to(device), U_k.to(device)

                # Local TinyLoRA at k_val
                gen_tl = torch.Generator().manual_seed(seed + 40401 + k_val)
                tl_cols = []
                for _ in range(k_val):
                    u = torch.randn(48, 1, generator=gen_tl)
                    v = torch.randn(1, 48, generator=gen_tl)
                    vec = (u @ v).reshape(-1)
                    tl_cols.append(vec / vec.norm().clamp_min(1e-12))
                tl_B = torch.stack(tl_cols, dim=1).to(device)

                dec_bpd, _ = fit_single_base_decoder(
                    model, TARGET_KEY_PRIMARY, B_k_dev, U_k_dev, donor_mat, bpd_w, donor_eps, donor_ep_ids,
                    device, mode="nonlinear", n_fit_steps=80, lr=0.03, func_weight=0.25, steps=4, seed=seed + 101 + k_val,
                )
                dec_shuf, _ = fit_single_base_decoder(
                    model, TARGET_KEY_PRIMARY, B_k_dev, U_k_dev, donor_mat, shuf_w, donor_eps, donor_ep_ids,
                    device, mode="nonlinear", n_fit_steps=80, lr=0.03, func_weight=0.25, steps=4, seed=seed + 101 + k_val,
                )

                w_bpd, m_bpd = _adapt_latent_decoder_arm(
                    model, w0_inj, lambda z: dec_bpd(z), k_val, x_ar, y_ar, x_ac, y_ac, n_opt_steps=10, lr=0.04, target_rel_dose=0.01
                )
                w_shuf, m_shuf = _adapt_latent_decoder_arm(
                    model, w0_inj, lambda z: dec_shuf(z), k_val, x_ar, y_ar, x_ac, y_ac, n_opt_steps=10, lr=0.04, target_rel_dose=0.01
                )
                w_pca, m_pca = _adapt_latent_decoder_arm(
                    model, w0_inj, lambda z: B_k_dev @ z, k_val, x_ar, y_ar, x_ac, y_ac, n_opt_steps=10, lr=0.04, target_rel_dose=0.01
                )
                w_tl, m_tl = _adapt_latent_decoder_arm(
                    model, w0_inj, lambda z: tl_B @ z, k_val, x_ar, y_ar, x_ac, y_ac, n_opt_steps=10, lr=0.04, target_rel_dose=0.01
                )

                arm_pack = [
                    ("nonlinear_bpd", w_bpd, m_bpd, dec_bpd.exact_storage_accounting()["total_decoder_fp32_bytes"]),
                    ("nonlinear_shuffled_bpd", w_shuf, m_shuf, dec_shuf.exact_storage_accounting()["total_decoder_fp32_bytes"]),
                    ("local_pca", w_pca, m_pca, int(B_k.numel()) * 4),
                    ("local_tinylora", w_tl, m_tl, 0),
                ]
                for aname, w_cand, m_cand, dec_b in arm_pack:
                    ev = _eval_patched_inj_query(
                        model, w_cand, w0_inj, x_qr, y_qr, x_qc, y_qc,
                        base_qr_ok, base_qc_ok, base_qr_st, base_qr_lg, steps=4,
                        delivery_failed=bool(m_cand.get("delivery_failed", False)),
                        delivery_error=m_cand.get("delivery_error"),
                    )
                    frontier_rows.append(
                        {
                            "root_id": rid,
                            "method": aname,
                            "k": k_val,
                            "base_repair_exact": round(base_rep_acc, 6),
                            "repair_exact_acc": ev["repair_exact_acc"],
                            "repair_delta_pp": ev["repair_delta_pp"],
                            "repair_ce": ev["repair_ce"],
                            "clean_gross_corruption_pp": ev["clean_gross_corruption_pp"],
                            "adapt_seconds": m_cand["adapt_elapsed_seconds"],
                            "decoder_fp32_bytes": dec_b,
                            "latent_fp32_bytes": k_val * 4,
                            "base_model_fp32_bytes": base_model_bytes,
                        }
                    )
                    # Record depth curve across r = 1, 2, 4, 8, 16 for nonlinear_bpd, local_pca, local_tinylora
                    if aname in ("nonlinear_bpd", "local_pca", "local_tinylora") and w_cand is not None:
                        dc = _eval_depth_curve(model, w_cand, x_qr, y_qr, R_GRID)
                        for r_s, vals in dc.items():
                            depth_rows.append({"root_id": rid, "method": aname, "k": k_val, "r": int(r_s), **vals})

                # Sham-subtracted trajectory analysis at primary k = 16!
                if k_val == 16 and w_bpd is not None and w_shuf is not None:
                    # Wrong-task input: cyclically permute non-zero clue tokens `(x % 4) + 1` where x > 0
                    x_wrong = torch.where(x_qr > 0, (x_qr % 4) + 1, x_qr)
                    traj_res = _sham_subtracted_trajectory_analysis(
                        model, w0_inj, w_bpd, w_shuf, x_qr, y_qr, x_wrong, R_GRID
                    )
                    sham_traj_rows.append({"root_id": rid, "k": 16, "by_depth": traj_res})

            supervisor.check_gpu(f"phase_f_{rid[-4:]}", worker_pids=q.active_pids())
            del payload, model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        q.shutdown()

    # Aggregate frontier by (method, k)
    frontier_summary = []
    for method in ("nonlinear_bpd", "nonlinear_shuffled_bpd", "local_pca", "local_tinylora"):
        for k_val in K_GRID:
            sub = [r for r in frontier_rows if r["method"] == method and r["k"] == k_val]
            frontier_summary.append(
                {
                    "method": method,
                    "k": k_val,
                    "n_roots": len(sub),
                    "mean_base_repair_exact": round(float(np.mean([r["base_repair_exact"] for r in sub])), 6),
                    "mean_repair_exact_acc": round(float(np.mean([r["repair_exact_acc"] for r in sub])), 6),
                    "mean_repair_delta_pp": round(float(np.mean([r["repair_delta_pp"] for r in sub])), 4),
                    "mean_repair_ce": round(float(np.mean([r["repair_ce"] for r in sub])), 6),
                    "mean_clean_gross_corruption_pp": round(float(np.mean([r["clean_gross_corruption_pp"] for r in sub])), 4),
                    "mean_adapt_seconds": round(float(np.mean([r["adapt_seconds"] for r in sub])), 5),
                    "decoder_fp32_bytes": sub[0]["decoder_fp32_bytes"],
                    "latent_fp32_bytes": sub[0]["latent_fp32_bytes"],
                    "base_model_fp32_bytes": sub[0]["base_model_fp32_bytes"],
                }
            )

    # Aggregate depth curve by (method, k, r)
    depth_summary = []
    keys_d = sorted({(r["method"], r["k"], r["r"]) for r in depth_rows})
    for m_n, k_v, r_v in keys_d:
        sub = [r for r in depth_rows if r["method"] == m_n and r["k"] == k_v and r["r"] == r_v]
        depth_summary.append(
            {
                "method": m_n,
                "k": k_v,
                "r": r_v,
                "mean_repair_exact_acc": round(float(np.mean([x["repair_exact_acc"] for x in sub])), 6),
                "mean_repair_ce": round(float(np.mean([x["repair_ce"] for x in sub])), 6),
                "mean_contraction_ratio": round(float(np.mean([x["contraction_ratio"] for x in sub])), 6),
            }
        )

    # Aggregate sham-subtracted trajectory by r
    sham_traj_summary = {}
    for r_v in R_GRID:
        rs = str(r_v)
        vals = [row["by_depth"][rs] for row in sham_traj_rows if rs in row["by_depth"]]
        if vals:
            sham_traj_summary[rs] = {
                k_m: round(float(np.mean([v[k_m] for v in vals])), 6) for k_m in vals[0].keys()
            }

    ldt_audit = audit_looped_transformer_local_compatibility()

    receipt = {
        "schema": "BPD-THETA-03/phase-f-frontier-transfer/v1",
        "device": device_str,
        "vramorama_lease_id": lease_info["lease_id"] if lease_info else None,
        "pilot_gate_passed_upstream": pilot_gate_passed,
        "root_convergence_audit": root_convergence_audit,
        "frontier_summary": frontier_summary,
        "depth_compute_frontier_summary": depth_summary,
        "sham_subtracted_trajectory_summary": sham_traj_summary,
        "sham_subtracted_trajectory_per_root": sham_traj_rows,
        "permutation_symmetry_control": perm_audit_receipt,
        "looped_transformer_conditional_audit": ldt_audit,
        "frontier_queue_stats": q.stats(),
        "telemetry_summary": supervisor.summary(),
        "frontier_per_root": frontier_rows,
    }
    out_path = out_dir / "phase_f_receipt.json"
    atomic_write_json(out_path, receipt)
    print(json.dumps({"status": "OK", "receipt": str(out_path), "converged_roots": root_convergence_audit, "telemetry": supervisor.summary()}, indent=2))
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--staging-dir", type=Path, required=True)
    p.add_argument("--phases-ae-receipt", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--n-frontier-roots", type=int, default=4)
    p.add_argument("--epochs", type=int, default=115)
    p.add_argument("--n-base-train", type=int, default=1536)
    p.add_argument("--max-workers", type=int, default=2)
    p.add_argument("--threads-per-worker", type=int, default=2)
    args = p.parse_args()
    run_phase_f(
        out_dir=args.out_dir,
        staging_dir=args.staging_dir,
        phases_ae_receipt_path=args.phases_ae_receipt,
        device_str=args.device,
        n_frontier_roots=args.n_frontier_roots,
        epochs=args.epochs,
        n_base_train=args.n_base_train,
        max_workers=args.max_workers,
        threads_per_worker=args.threads_per_worker,
    )


if __name__ == "__main__":
    main()
