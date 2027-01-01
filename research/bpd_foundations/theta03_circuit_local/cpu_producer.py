"""CPU-only producer worker for BPD-THETA-03 (Windows spawn-safe, never initializes CUDA).

Independently performs per model root on CPU (2 Torch/BLAS threads per worker):
  1. Generates strictly 5-way solution-board-disjoint 4x4 Sudoku partitions + SHA-256 content hashes.
  2. Trains the d_model=48 RecurrentCircuitNet base model on `base_train` (frozen CPU FP32 recipe).
  3. Collects the 32-episode single-base donor delta bank around W0_inj (2 snapshots + gradient + sign-paired
     perturbation = 128 donors) AND the matched wrong-task donor bank on `donor_fit` ONLY.
  4. Scores every donor vector on its `donor_fit` episode for exact BPD paired recovery & clean corruption.
  5. Fits uncentered zero-anchored SVD basis B (k=16) + orthogonal residual U (m=8), wrong-task (B_wt, U_wt),
     and analytical control dictionaries (TinyLoRA, Random Orthonormal, Direct Gradient, BPD Sparse).
  6. Atomically writes the prepared root payload (.pt) and manifest (.json) with SHA-256 verification.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Any

# NOTE: When invoked inside a spawned worker process, `configure_cpu_worker_env` MUST run before torch import!
if os.environ.get("THETA03_CPU_WORKER") == "1":
    t_str = os.environ.get("THETA03_CPU_THREADS", "2")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = t_str
    os.environ["MKL_NUM_THREADS"] = t_str
    os.environ["OPENBLAS_NUM_THREADS"] = t_str
    os.environ["NUMEXPR_NUM_THREADS"] = t_str

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.bpd_foundations.theta02_functional.gyms import exact_verifier, paired_recovery_corruption
from research.bpd_foundations.theta02_functional.models import RecurrentCircuitNet, forward_with_override
from .data_splits import RootSudokuPartitions, build_root_sudoku_partitions
from .local_decoder import (
    TARGET_KEY_PRIMARY,
    compute_bpd_donor_weights,
    compute_gradient_donor_weights,
    fit_orthonormal_pca_and_residual,
)
from .resource_supervisor import (
    atomic_save_torch,
    atomic_write_json,
    configure_cpu_worker_torch,
    query_pid_memory,
)


def _ce_all_cells(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def train_base_model_cpu(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    seed: int,
    steps: int = 4,
    d_model: int = 48,
    n_heads: int = 4,
    mlp_mult: int = 2,
    epochs: int = 110,
    batch_size: int = 256,
    lr: float = 5.5e-3,
    weight_decay: float = 1e-4,
) -> tuple[RecurrentCircuitNet, dict[str, Any]]:
    """Deterministic CPU FP32 training of d_model=48 RecurrentCircuitNet on 4x4 Sudoku."""
    t0 = time.monotonic()
    torch.manual_seed(seed + 17)
    model = RecurrentCircuitNet(
        vocab_size=5,
        seq_len=16,
        out_classes=4,
        d_model=d_model,
        n_heads=n_heads,
        mlp_mult=mlp_mult,
        readout_mode="all_cells",
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_train = int(x_train.shape[0])
    gen = torch.Generator().manual_seed(seed + 31)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_train, generator=gen)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(x_train[idx], steps=steps)
            loss = _ce_all_cells(logits, y_train[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        tr_logits = model(x_train[:256], steps=steps)
        tr_exact = float(exact_verifier(tr_logits, y_train[:256], "all_cells").float().mean().item())
        tr_cell = float((tr_logits.argmax(-1) == y_train[:256]).float().mean().item())
        tr_ce = float(_ce_all_cells(tr_logits, y_train[:256]).item())

    # Hash checkpoint parameters deterministically
    h = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        h.update(k.encode("utf-8"))
        h.update(model.state_dict()[k].detach().cpu().float().numpy().tobytes())

    return model, {
        "train_device": "cpu",
        "d_model": d_model,
        "steps": steps,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "n_train": n_train,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "train_seconds": round(time.monotonic() - t0, 3),
        "train_subset_exact": round(tr_exact, 6),
        "train_subset_cell": round(tr_cell, 6),
        "train_subset_ce": round(tr_ce, 6),
        "checkpoint_sha256": h.hexdigest(),
    }


def _scale_to_target_abs(vec: torch.Tensor, target_abs: float) -> torch.Tensor | None:
    n = float(vec.norm().item())
    if n <= 1e-12 or not np.isfinite(n):
        return None
    return vec * (target_abs / n)


def collect_local_donor_bank_cpu(
    model: RecurrentCircuitNet,
    episodes: list[dict[str, torch.Tensor]],
    target_key: str = TARGET_KEY_PRIMARY,
    steps: int = 4,
    target_rel_dose: float = 0.01,
    donor_opt_steps: int = 10,
    donor_lr: float = 0.015,
    score_bpd: bool = True,
) -> dict[str, Any]:
    """Collect 32-episode local donor bank around frozen W0[target_key] on CPU.

    Per episode collects up to 4 matched-dose donor vectors:
      - snapshot at step 5 of local AdamW
      - snapshot at step 10 of local AdamW
      - exact negative gradient direction (-g)
      - sign-paired opposite perturbation (-snap10) for causal contrast
    Evaluates each donor on its own episode for exact paired recovery, clean corruption, and grad score.
    """
    t0 = time.monotonic()
    w0 = model.state_dict()[target_key].detach().float().clone()
    w0_norm = float(w0.norm().item())
    target_abs = target_rel_dose * w0_norm

    deltas: list[torch.Tensor] = []
    ep_ids: list[int] = []
    kinds: list[str] = []
    rec_rates: list[float] = []
    cor_rates: list[float] = []
    net_accs: list[float] = []
    loss_gains: list[float] = []
    grad_scores: list[float] = []
    ep_grad_norms: list[float] = []
    duplicate_dropped = 0
    seen_hashes: set[bytes] = set()

    for ei, ep in enumerate(episodes):
        x_r, y_r = ep["x_rep"], ep["y_rep"]
        x_c, y_c = ep["x_cln"], ep["y_cln"]

        with torch.no_grad():
            base_lg_r = model(x_r, steps=steps)
            base_lg_c = model(x_c, steps=steps)
            base_ok_r = exact_verifier(base_lg_r, y_r, "all_cells")
            base_ok_c = exact_verifier(base_lg_c, y_c, "all_cells")
            base_ce_r = float(_ce_all_cells(base_lg_r, y_r).item())

        # Exact initial local gradient at W0
        w_req = w0.clone().requires_grad_(True)
        lg_r0 = forward_with_override(model, {target_key: w_req}, x_r, steps=steps)
        lg_c0 = forward_with_override(model, {target_key: w_req}, x_c, steps=steps)
        loss0 = _ce_all_cells(lg_r0, y_r) + _ce_all_cells(lg_c0, y_c)
        (g0,) = torch.autograd.grad(loss0, w_req)
        g0_flat = g0.detach().reshape(-1)
        g0_norm = float(g0_flat.norm().item())
        ep_grad_norms.append(g0_norm)

        # 10-step local AdamW trajectory capturing step-5 and step-10 snapshots
        dw = torch.zeros_like(w0, requires_grad=True)
        opt = torch.optim.AdamW([dw], lr=donor_lr, weight_decay=0.0)
        snap5 = None
        snap10 = None
        for st in range(1, donor_opt_steps + 1):
            opt.zero_grad(set_to_none=True)
            ov = {target_key: w0 + dw}
            loss = _ce_all_cells(forward_with_override(model, ov, x_r, steps=steps), y_r) + _ce_all_cells(
                forward_with_override(model, ov, x_c, steps=steps), y_c
            )
            loss.backward()
            opt.step()
            if st == 5:
                snap5 = dw.detach().reshape(-1).clone()
            elif st == donor_opt_steps:
                snap10 = dw.detach().reshape(-1).clone()

        candidates = [
            ("snap5", snap5),
            ("snap10", snap10),
            ("neg_grad", -g0_flat),
            ("sign_pair_neg_snap10", -snap10 if snap10 is not None else None),
        ]

        for kind, raw_v in candidates:
            if raw_v is None:
                continue
            v_scaled = _scale_to_target_abs(raw_v, target_abs)
            if v_scaled is None:
                continue
            # Deduplicate bit-identical deltas (rounded to 1e-6)
            h_key = np.round(v_scaled.numpy(), 6).tobytes()
            if h_key in seen_hashes:
                duplicate_dropped += 1
                continue
            seen_hashes.add(h_key)

            # Directional gradient alignment score (-g0 . v_unit)
            g_align = max(0.0, float(torch.dot(-g0_flat, v_scaled / target_abs).item()))

            if score_bpd:
                with torch.no_grad():
                    ov = {target_key: w0 + v_scaled.reshape_as(w0)}
                    lg_r = forward_with_override(model, ov, x_r, steps=steps)
                    lg_c = forward_with_override(model, ov, x_c, steps=steps)
                    ok_r = exact_verifier(lg_r, y_r, "all_cells")
                    ok_c = exact_verifier(lg_c, y_c, "all_cells")
                    pr = paired_recovery_corruption(base_ok_r, ok_r)
                    pc = paired_recovery_corruption(base_ok_c, ok_c)
                    ce_r = float(_ce_all_cells(lg_r, y_r).item())
                rec_rate = pr["recovered_count"] / max(int(base_ok_r.numel()), 1)
                cor_rate = pc["corruption_rate"]
                net_acc = pr["delta_acc"]
                lgain = base_ce_r - ce_r
            else:
                rec_rate, cor_rate, net_acc, lgain = 0.0, 0.0, 0.0, 0.0

            deltas.append(v_scaled)
            ep_ids.append(ei)
            kinds.append(kind)
            rec_rates.append(rec_rate)
            cor_rates.append(cor_rate)
            net_accs.append(net_acc)
            loss_gains.append(lgain)
            grad_scores.append(g_align)

    donor_mat = torch.stack(deltas, dim=0).float()  # (N_donors, d_param)
    rec_arr = np.array(rec_rates, dtype=np.float64)
    cor_arr = np.array(cor_rates, dtype=np.float64)
    grad_arr = np.array(grad_scores, dtype=np.float64)
    bpd_w, bpd_meta = compute_bpd_donor_weights(rec_arr, cor_arr)
    grad_w = compute_gradient_donor_weights(grad_arr)

    return {
        "donor_matrix": donor_mat,
        "episode_ids": ep_ids,
        "kinds": kinds,
        "recovery_rates": rec_arr,
        "corruption_rates": cor_arr,
        "net_delta_accs": np.array(net_accs, dtype=np.float64),
        "loss_gains": np.array(loss_gains, dtype=np.float64),
        "grad_scores": grad_arr,
        "bpd_weights": bpd_w,
        "grad_weights": grad_w,
        "bpd_weight_meta": bpd_meta,
        "meta": {
            "n_episodes": len(episodes),
            "n_donors_collected": int(donor_mat.shape[0]),
            "duplicates_dropped": duplicate_dropped,
            "mean_ep_grad_norm": round(float(np.mean(ep_grad_norms)), 6),
            "min_ep_grad_norm": round(float(np.min(ep_grad_norms)), 6),
            "mean_donor_recovery_rate": round(float(np.mean(rec_arr)), 6),
            "max_donor_recovery_rate": round(float(np.max(rec_arr)), 6),
            "mean_donor_corruption_rate": round(float(np.mean(cor_arr)), 6),
            "mean_donor_loss_gain": round(float(np.mean(loss_gains)), 6),
            "collect_seconds": round(time.monotonic() - t0, 3),
        },
    }


def build_local_control_dictionaries(
    shape: tuple[int, ...],
    k: int,
    seed: int,
    donor_matrix: torch.Tensor,
    bpd_weights: np.ndarray,
) -> dict[str, torch.Tensor]:
    """Build deterministic local analytical control dictionaries on CPU."""
    d_param = int(np.prod(shape))
    # 1. Local TinyLoRA: k fixed PRNG-seed unit-norm rank-1 matrices on (48, 48)
    gen_tl = torch.Generator().manual_seed(seed + 40401)
    tl_cols = []
    for _ in range(k):
        u = torch.randn(shape[0], 1, generator=gen_tl, dtype=torch.float32)
        v = torch.randn(1, shape[1], generator=gen_tl, dtype=torch.float32)
        vec = (u @ v).reshape(-1)
        vec = vec / vec.norm().clamp_min(1e-12)
        tl_cols.append(vec)
    tinylora_B = torch.stack(tl_cols, dim=1).contiguous()  # (d_param, k)

    # 2. Local Random Orthonormal basis (d_param, k)
    gen_ro = torch.Generator().manual_seed(seed + 40402)
    q_ro, _ = torch.linalg.qr(torch.randn(d_param, k, generator=gen_ro, dtype=torch.float32), mode="reduced")
    rand_ortho_B = q_ro.contiguous()

    # 3. BPD-selected sparse coordinate indices (top-k entries by BPD-weighted squared donor magnitude!)
    w_t = torch.tensor(bpd_weights, dtype=torch.float32)
    bpd_coord_score = (w_t[:, None] * donor_matrix.pow(2)).sum(dim=0)
    bpd_sparse_idx = torch.topk(bpd_coord_score, k=k).indices.long()

    return {
        "tinylora_B": tinylora_B,
        "rand_ortho_B": rand_ortho_B,
        "bpd_sparse_idx": bpd_sparse_idx,
    }


def produce_root_job(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level spawn-safe CPU worker entrypoint: prepares ONE complete root and writes atomically to disk."""
    configure_cpu_worker_torch(threads_per_worker=int(job.get("threads_per_worker", 2)))
    t_job0 = time.monotonic()

    root_id = str(job["root_id"])
    seed = int(job["seed"])
    staging_dir = Path(job["staging_dir"])
    k = int(job.get("k", 16))
    m = int(job.get("m", 8))
    epochs = int(job.get("epochs", 110))
    n_base_train = int(job.get("n_base_train", 1536))
    n_donor_episodes = int(job.get("n_donor_episodes", 32))
    target_rel_dose = float(job.get("target_rel_dose", 0.01))
    lr = float(job.get("lr", 5.5e-3))
    donor_lr = float(job.get("donor_lr", 0.015))
    steps = int(job.get("steps", 4))
    build_wrong_task = bool(job.get("build_wrong_task", True))

    # 1. Build 5-way board-disjoint partitions
    t_data0 = time.monotonic()
    parts: RootSudokuPartitions = build_root_sudoku_partitions(
        root_id=root_id,
        seed=seed,
        n_base_train=n_base_train,
        n_donor_episodes=n_donor_episodes,
    )
    data_seconds = time.monotonic() - t_data0

    # 2. Train base model on CPU FP32 (only base_train!)
    model, train_info = train_base_model_cpu(
        parts.x_base_train,
        parts.y_base_train,
        seed=seed,
        steps=steps,
        epochs=epochs,
        lr=lr,
    )

    # 3. Audit fit-only base fidelity & support gradient on adapt_support (NEVER touches query!)
    w0_inj = model.state_dict()[TARGET_KEY_PRIMARY].detach().float().clone()
    with torch.no_grad():
        sup_cln_lg = model(parts.x_adapt_cln, steps=steps)
        sup_rep_lg = model(parts.x_adapt_rep, steps=steps)
        sup_cln_exact = float(exact_verifier(sup_cln_lg, parts.y_adapt_cln, "all_cells").float().mean().item())
        sup_rep_exact = float(exact_verifier(sup_rep_lg, parts.y_adapt_rep, "all_cells").float().mean().item())
        sup_cln_cell = float((sup_cln_lg.argmax(-1) == parts.y_adapt_cln).float().mean().item())
        sup_rep_cell = float((sup_rep_lg.argmax(-1) == parts.y_adapt_rep).float().mean().item())

    w_req = w0_inj.clone().requires_grad_(True)
    loss_sup = _ce_all_cells(forward_with_override(model, {TARGET_KEY_PRIMARY: w_req}, parts.x_adapt_rep, steps=steps), parts.y_adapt_rep)
    (g_sup,) = torch.autograd.grad(loss_sup, w_req)
    support_grad_norm = float(g_sup.detach().norm().item())

    # 4. Collect primary donor bank on donor_fit ONLY
    donor_pack = collect_local_donor_bank_cpu(
        model,
        parts.donor_episodes,
        target_key=TARGET_KEY_PRIMARY,
        steps=steps,
        target_rel_dose=target_rel_dose,
        donor_lr=donor_lr,
        score_bpd=True,
    )

    # 5. Fit PCA (B) and orthogonal residual (U) on donor_fit ONLY
    t_pca0 = time.monotonic()
    B_pca, U_res, pca_meta = fit_orthonormal_pca_and_residual(
        donor_pack["donor_matrix"], k=k, m=m, donor_weights=donor_pack["bpd_weights"]
    )
    pca_seconds = time.monotonic() - t_pca0

    # 6. Collect wrong-task donor bank & its (B_wt, U_wt) on wrong_task_episodes ONLY
    wt_pack = None
    B_wt, U_wt, pca_wt_meta = None, None, None
    if build_wrong_task:
        wt_pack = collect_local_donor_bank_cpu(
            model,
            parts.wrong_task_episodes,
            target_key=TARGET_KEY_PRIMARY,
            steps=steps,
            target_rel_dose=target_rel_dose,
            donor_lr=donor_lr,
            score_bpd=False,
        )
        B_wt, U_wt, pca_wt_meta = fit_orthonormal_pca_and_residual(
            wt_pack["donor_matrix"], k=k, m=m, donor_weights=None
        )

    # 7. Analytical control dictionaries
    ctrl_dicts = build_local_control_dictionaries(
        tuple(w0_inj.shape), k, seed, donor_pack["donor_matrix"], donor_pack["bpd_weights"]
    )

    # Also compute dense local AdamW headroom on donor_fit/adapt_support? No: keep adapt_support purely for adaptation!
    rss_now, peak_rss, priv_now = query_pid_memory(os.getpid())
    total_cpu_wall = time.monotonic() - t_job0

    payload = {
        "root_id": root_id,
        "seed": seed,
        "model_state_dict": {k_n: v.detach().cpu().float() for k_n, v in model.state_dict().items()},
        "train_info": train_info,
        "board_partition": parts.board_partition,
        "content_hashes": parts.content_hashes,
        "collision_audit": parts.collision_audit,
        "donor_episodes": parts.donor_episodes,
        "wrong_task_episodes": parts.wrong_task_episodes if build_wrong_task else None,
        "x_adapt_rep": parts.x_adapt_rep,
        "y_adapt_rep": parts.y_adapt_rep,
        "x_adapt_cln": parts.x_adapt_cln,
        "y_adapt_cln": parts.y_adapt_cln,
        "x_query_cln": parts.x_query_cln,
        "y_query_cln": parts.y_query_cln,
        "x_query_rep": parts.x_query_rep,
        "y_query_rep": parts.y_query_rep,
        "donor_matrix": donor_pack["donor_matrix"],
        "donor_episode_ids": donor_pack["episode_ids"],
        "donor_kinds": donor_pack["kinds"],
        "donor_bpd_weights": donor_pack["bpd_weights"],
        "donor_grad_weights": donor_pack["grad_weights"],
        "donor_bpd_meta": donor_pack["bpd_weight_meta"],
        "donor_meta": donor_pack["meta"],
        "B_pca": B_pca,
        "U_res": U_res,
        "pca_meta": pca_meta,
        "wt_donor_matrix": wt_pack["donor_matrix"] if wt_pack is not None else None,
        "wt_episode_ids": wt_pack["episode_ids"] if wt_pack is not None else None,
        "B_wt": B_wt,
        "U_wt": U_wt,
        "pca_wt_meta": pca_wt_meta,
        "ctrl_dicts": ctrl_dicts,
        "support_admissibility": {
            "support_clean_exact": round(sup_cln_exact, 6),
            "support_repair_exact": round(sup_rep_exact, 6),
            "support_clean_cell": round(sup_cln_cell, 6),
            "support_repair_cell": round(sup_rep_cell, 6),
            "support_grad_norm": round(support_grad_norm, 6),
        },
        "cpu_timing": {
            "worker_pid": os.getpid(),
            "threads_per_worker": int(job.get("threads_per_worker", 2)),
            "data_seconds": round(data_seconds, 3),
            "train_seconds": train_info["train_seconds"],
            "donor_collect_seconds": donor_pack["meta"]["collect_seconds"],
            "wt_donor_collect_seconds": wt_pack["meta"]["collect_seconds"] if wt_pack is not None else 0.0,
            "pca_seconds": round(pca_seconds, 4),
            "total_cpu_wall_seconds": round(total_cpu_wall, 3),
            "worker_rss_bytes": rss_now,
            "worker_peak_rss_bytes": peak_rss,
            "worker_private_bytes": priv_now,
        },
    }

    safe_name = root_id.replace(":", "__")
    pt_path = staging_dir / f"{safe_name}.pt"
    manifest_path = staging_dir / f"{safe_name}.manifest.json"
    pt_sha = atomic_save_torch(pt_path, payload)
    manifest = {
        "root_id": root_id,
        "seed": seed,
        "payload_path": str(pt_path),
        "payload_sha256": pt_sha,
        "payload_bytes": pt_path.stat().st_size,
        "content_hashes": parts.content_hashes,
        "collision_audit": parts.collision_audit,
        "support_admissibility": payload["support_admissibility"],
        "pca_meta": pca_meta,
        "donor_bpd_meta": donor_pack["bpd_weight_meta"],
        "donor_meta": donor_pack["meta"],
        "cpu_timing": payload["cpu_timing"],
    }
    atomic_write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    import argparse
    import json

    p = argparse.ArgumentParser(description="BPD-THETA-03 isolated CPU producer worker")
    p.add_argument("--job-json", type=Path, required=True)
    p.add_argument("--result-json", type=Path, required=True)
    args = p.parse_args()
    job = json.loads(args.job_json.read_text(encoding="utf-8"))
    manifest = produce_root_job(job)
    atomic_write_json(args.result_json, manifest)
    print(json.dumps({"status": "OK", "root_id": manifest["root_id"], "sha256": manifest["payload_sha256"]}))


if __name__ == "__main__":
    main()
