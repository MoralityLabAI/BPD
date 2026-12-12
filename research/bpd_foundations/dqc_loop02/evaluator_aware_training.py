"""DQC-LOOP-02 Section 7 (Exploratory Training Lane): Evaluator-Aware Recurrent Training.

Compares three matched-budget training recipes on fresh independent roots (`DQC-LOOP-02-eval-train`,
disjoint from DQC-LOOP-01 and Section 4 fresh cohort):
  1. `ordinary_supervision`: standard cross-entropy at T=8.
  2. `isotropic_jacobian_reg`: CE + Hutchinson isotropic state-Jacobian penalty across all 768 carry dims.
  3. `hidden_fiber_coda_null_reg`: CE + evaluator-relevant hidden-fiber leakage penalty strictly on
     Coda-null carry perturbations (encouraging gaoxin492-style hidden-fiber self-damping without
     directly penalizing Coda-visible task computation!).

Measures clean 5-blank & shifted 8-blank exact reasoning accuracy across T in {1,2,4,8,16,32},
sampled matrix-free JVP expansion spectra sigma_max(K_T) & effective rank, exact nonlinear Coda-null
leakage amplification (t=2 -> t=8), disturbed robustness, and local64 safe-action-cover N_cover / b_min.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from research.bpd_foundations.dqc_loop01.dqc_atlas_and_confinement import (
    build_dqc_root_splits,
    build_model_intrinsic_k_basis,
    fit_observation_interfaces,
    generate_benign_disturbance,
)
from research.bpd_foundations.dqc_loop01.gym import null_direction
from research.bpd_foundations.dqc_loop01.native_adapters import (
    DQCResourceGuard,
    RecurrentCircuitNetAdapter,
    configure_cpu_first_determinism,
)
from research.bpd_foundations.theta02_functional.gyms import derive_root_seed, exact_verifier
from research.bpd_foundations.theta02_functional.models import RecurrentCircuitNet
from .action_cover_math import solve_action_cover
from .audit_discrete import menus, score

TRAIN_NAMESPACE = "DQC-LOOP-02-eval-train"
DEPTHS = (1, 2, 4, 8, 16, 32)


def train_variant(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    seed: int,
    variant: str,
    epochs: int = 95,
    batch_size: int = 256,
    lr: float = 5.5e-3,
    reg_weight: float = 0.02,
    reg_every: int = 2,
) -> tuple[RecurrentCircuitNet, dict[str, Any]]:
    """Train RecurrentCircuitNet under one of the 3 matched-budget recipes on CPU FP32."""
    t0 = time.monotonic()
    torch.manual_seed(seed + 17)
    model = RecurrentCircuitNet(
        vocab_size=5, seq_len=16, out_classes=4, d_model=48, n_heads=4, mlp_mult=2, readout_mode="all_cells"
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator().manual_seed(seed + 31)
    n_tr = x_train.shape[0]
    reg_calls = 0

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_tr, generator=gen)
        for bi, i in enumerate(range(0, n_tr, batch_size)):
            idx = perm[i : i + batch_size]
            xb, yb = x_train[idx], y_train[idx]
            opt.zero_grad(set_to_none=True)

            # Explicit Prelude -> 8-pass Core -> Coda so intermediate h_2 is available for regularization!
            h0 = model.prelude_norm(model.prelude_embed(xb) + model.prelude_pos[:, : xb.shape[1], :])
            h = h0
            h2 = None
            for step_i in range(8):
                h = model.core(h, h0)
                if step_i == 1:
                    h2 = h
            lg8 = model._readout(h)
            loss = F.cross_entropy(lg8.reshape(-1, 4), yb.reshape(-1))

            # Apply matched-cost regularization after warmup (ep >= 15) on a 32-sample sub-batch every `reg_every` steps!
            if variant != "ordinary_supervision" and ep >= 15 and (bi % reg_every == 0) and h2 is not None:
                reg_calls += 1
                sub = 32
                h2_s = h2[:sub]
                h0_s = h0[:sub]
                lg_ref = lg8[:sub]
                v_raw = torch.randn(h2_s.shape, generator=gen, dtype=h2_s.dtype)

                if variant == "isotropic_jacobian_reg":
                    v = v_raw / v_raw.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-8).view(sub, 1, 1)
                elif variant == "hidden_fiber_coda_null_reg":
                    # Project strictly into the exact linear nullspace of coda_head.weight (ZERO label info!)
                    with torch.no_grad():
                        W_c = model.coda_head.weight.detach().float()  # (4, 48)
                        _, _, vh_c = torch.linalg.svd(W_c, full_matrices=False)
                        P_null = torch.eye(48) - vh_c.T @ vh_c
                    v_null = torch.einsum("ij,blj->bli", P_null, v_raw)
                    v = v_null / v_null.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-8).view(sub, 1, 1)
                else:
                    raise ValueError(f"Unknown variant: {variant}")

                eps_fd = 0.05 * h2_s.detach().flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-6).view(sub, 1, 1)
                hp = h2_s + eps_fd * v
                for _ in range(6):
                    hp = model.core(hp, h0_s)
                lg_p = model._readout(hp)
                # Normalized finite-difference directional sensitivity: ||(y_8(h_2 + eps v) - y_8(h_2)) / eps||^2
                diff = (lg_p - lg_ref).flatten(1) / eps_fd.reshape(sub, 1).clamp_min(1e-6)
                reg_pen = diff.square().mean()
                loss = loss + reg_weight * reg_pen

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    h_sha = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        h_sha.update(k.encode())
        h_sha.update(model.state_dict()[k].detach().cpu().float().numpy().tobytes())
    return model, {
        "variant": variant,
        "epochs": epochs,
        "reg_weight": 0.0 if variant == "ordinary_supervision" else reg_weight,
        "reg_calls": reg_calls,
        "train_seconds": round(time.monotonic() - t0, 2),
        "checkpoint_sha256": h_sha.hexdigest(),
    }


def evaluate_trained_variant(
    model: RecurrentCircuitNet,
    splits: dict[str, Any],
    seed: int,
    guard: DQCResourceGuard,
    tag: str,
) -> dict[str, Any]:
    ad = RecurrentCircuitNetAdapter(model)
    x_if, y_if = splits["x_ifit"], splits["y_ifit"]
    x_qu, y_qu = splits["x_query"], splits["y_query"]
    x_qu5, y_qu5 = splits["x_query_clean5"], splits["y_query_clean5"]

    with torch.no_grad():
        h0_5, xe_5 = ad.prelude(x_qu5)
        st_5, lg_5 = ad.rollout_from(h0_5, xe_5, max(DEPTHS))
        clean5_by_T = {str(T): round(float(exact_verifier(lg_5[T], y_qu5, "all_cells").double().mean().item()), 6) for T in DEPTHS}

        h0_8, xe_8 = ad.prelude(x_qu)
        st_8, lg_8 = ad.rollout_from(h0_8, xe_8, max(DEPTHS))
        shift8_by_T = {str(T): round(float(exact_verifier(lg_8[T], y_qu, "all_cells").double().mean().item()), 6) for T in DEPTHS}

        h0_if, xe_if = ad.prelude(x_if)
        st_if, _ = ad.rollout_from(h0_if, xe_if, 2)

    # 1. Sampled matrix-free JVP expansion spectrum across T in {1, 2, 4, 8, 16, 32} (12 orthonormal carry dirs)
    gen_j = torch.Generator().manual_seed(seed + 7171)
    q_dirs, _ = torch.linalg.qr(torch.randn(ad.carry_flat_dim, 12, generator=gen_j), mode="reduced")
    q_dirs = q_dirs.T.reshape(12, 1, 16, 48)
    h0_one, xe_one = st_8[0][:1].detach(), xe_8[:1].detach()
    resp_T: dict[int, list[torch.Tensor]] = {T: [] for T in DEPTHS}
    for j in range(12):
        with torch.no_grad():
            _, dy_all = ad.state_jvp(h0_one, xe_one, q_dirs[j], n_steps=max(DEPTHS))
        for T in DEPTHS:
            resp_T[T].append(dy_all[T].detach().reshape(-1))
    jvp_spec = {}
    for T in DEPTHS:
        sv = torch.linalg.svdvals(torch.stack(resp_T[T], dim=1).double()).numpy()
        p_s = (sv**2) / max(float((sv**2).sum()), 1e-24)
        eff_r = float(math.exp(-np.sum(p_s * np.log(np.maximum(p_s, 1e-30)))))
        jvp_spec[str(T)] = {"sigma_max": round(float(sv[0]), 6), "effective_rank": round(eff_r, 4)}

    # 2. Exact linear Coda-null perturbation -> nonlinear leakage amplification (t=2 -> t=8)
    h2_one = st_8[2][:1].detach()
    J_coda = torch.autograd.functional.jacobian(lambda h: ad.coda(h).reshape(-1), h2_one).reshape(64, -1)
    cand = torch.randn(h2_one.shape, generator=gen_j, dtype=torch.float32)
    q_null = null_direction(J_coda.double(), cand.double(), 0.05 * float(h2_one.norm().item())).float()
    with torch.no_grad():
        y2_b, y2_p = ad.coda(h2_one), ad.coda(h2_one + q_null)
        _, lb = ad.rollout_from(h2_one, xe_one, 6)
        _, lp = ad.rollout_from(h2_one + q_null, xe_one, 6)
        g2 = float((y2_p - y2_b).norm().item() / y2_b.norm().clamp_min(1e-12).item())
        g3 = float((lp[1] - lb[1]).norm().item() / lb[1].norm().clamp_min(1e-12).item())
        g8 = float((lp[-1] - lb[-1]).norm().item() / lb[-1].norm().clamp_min(1e-12).item())

    # 3. Control requirements: disturbed 8-blank accuracy + local64 attainable U & exact cover N_cover / b_min
    dist_basis, null_frac = build_model_intrinsic_k_basis(ad, x_if, seed=seed, rank=8, boundary_pass=2, horizon=8)
    h2_if_d, _, _ = generate_benign_disturbance(st_if[2], ad, xe_if, y_if, subspace_seed=seed, sample_seed=seed + 1001, disturbance_rel_norm=0.04, basis_override=dist_basis)
    h2_qu_d, _, _ = generate_benign_disturbance(st_8[2], ad, xe_8, y_qu, subspace_seed=seed, sample_seed=seed + 2002, disturbance_rel_norm=0.04, basis_override=dist_basis)
    bases = fit_observation_interfaces(ad, x_if, y_if, st_if[2], h2_if_d, st_if[1], xe_if, seed=seed)
    with torch.no_grad():
        _, ld_q = ad.rollout_from(h2_qu_d, xe_8, 6)
        bq = exact_verifier(ld_q[-1], y_qu, "all_cells").reshape(-1)
    ms = menus(bases["action_library"], seed)
    qb_loc, _, _ = score(ad, h2_qu_d, xe_8, y_qu, ms["local64"], guard, f"{tag}_local64")
    cov_loc = solve_action_cover(qb_loc.int().numpy(), delta_rel=0.0)

    return {
        "clean5_acc_by_T": clean5_by_T,
        "shift8_acc_by_T": shift8_by_T,
        "disturbed_8blank_acc": round(float(bq.double().mean().item()), 6),
        "dist_basis_coda_null_frac": round(null_frac, 6),
        "jvp_spectrum_by_T": jvp_spec,
        "nonlinear_coda_null_leakage": {
            "rel_gap_t2": round(g2, 6),
            "rel_gap_t3": round(g3, 6),
            "rel_gap_t8": round(g8, 6),
            "amp_t8_over_t2": round(g8 / max(g2, 1e-8), 4),
        },
        "local64_control_requirements": {
            "attainable_U": round(float(qb_loc.any(dim=1).double().mean().item()), 6),
            "gain_vs_noop_pp": round(100.0 * float((qb_loc.any(dim=1).double() - bq.double()).mean().item()), 4),
            "n_cover_exact": cov_loc["n_cover"],
            "b_min_exact_bits": cov_loc["b_min_bits"],
            "certified_exact": cov_loc["certified_exact"],
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-roots", type=int, default=4)
    p.add_argument("--epochs", type=int, default=95)
    p.add_argument("--reg-weight", type=float, default=0.02)
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    configure_cpu_first_determinism(cpu_threads=2)
    guard = DQCResourceGuard(log_path=args.out.with_suffix(".telemetry.jsonl"))
    guard.check("eval_train_start", check_gpu=False)

    variants = ("ordinary_supervision", "isotropic_jacobian_reg", "hidden_fiber_coda_null_reg")
    per_root = []
    for idx in range(args.n_roots):
        rid, seed = derive_root_seed(TRAIN_NAMESPACE, "eval_aware_sudoku4_t8", "exploratory", idx)
        splits = build_dqc_root_splits(rid, seed)
        row: dict[str, Any] = {"root_id": rid, "seed": seed, "variants": {}}
        for v in variants:
            m, tinfo = train_variant(splits["x_train"], splits["y_train"], seed, v, epochs=args.epochs, reg_weight=args.reg_weight)
            ev = evaluate_trained_variant(m, splits, seed, guard, f"r{idx}_{v[:4]}")
            row["variants"][v] = {"train_info": tinfo, **ev}
            print(
                f"[r{idx+1}/{args.n_roots} {v:26s}] cln5@T8={ev['clean5_acc_by_T']['8']:.3f} sh8@T8={ev['shift8_acc_by_T']['8']:.3f} "
                f"jvp_T8={ev['jvp_spectrum_by_T']['8']['sigma_max']:.2f} jvp_T32={ev['jvp_spectrum_by_T']['32']['sigma_max']:.2f} "
                f"leak_t8={ev['nonlinear_coda_null_leakage']['rel_gap_t8']:.4f} N_cov={ev['local64_control_requirements']['n_cover_exact']}",
                flush=True,
            )
            guard.check(f"r{idx}_{v}", check_gpu=False)
        per_root.append(row)

    summary: dict[str, Any] = {}
    for v in variants:
        vs = [r["variants"][v] for r in per_root]
        summary[v] = {
            "n_roots": len(vs),
            "mean_train_seconds": round(float(np.mean([x["train_info"]["train_seconds"] for x in vs])), 2),
            "mean_clean5_T8": round(float(np.mean([x["clean5_acc_by_T"]["8"] for x in vs])), 6),
            "mean_clean5_T32": round(float(np.mean([x["clean5_acc_by_T"]["32"] for x in vs])), 6),
            "mean_shift8_T8": round(float(np.mean([x["shift8_acc_by_T"]["8"] for x in vs])), 6),
            "mean_disturbed_acc": round(float(np.mean([x["disturbed_8blank_acc"] for x in vs])), 6),
            "mean_jvp_sigma_max_by_T": {str(T): round(float(np.mean([x["jvp_spectrum_by_T"][str(T)]["sigma_max"] for x in vs])), 6) for T in DEPTHS},
            "mean_jvp_eff_rank_by_T": {str(T): round(float(np.mean([x["jvp_spectrum_by_T"][str(T)]["effective_rank"] for x in vs])), 4) for T in DEPTHS},
            "mean_null_leakage_t2": round(float(np.mean([x["nonlinear_coda_null_leakage"]["rel_gap_t2"] for x in vs])), 6),
            "mean_null_leakage_t8": round(float(np.mean([x["nonlinear_coda_null_leakage"]["rel_gap_t8"] for x in vs])), 6),
            "mean_null_amp_t8_over_t2": round(float(np.mean([x["nonlinear_coda_null_leakage"]["amp_t8_over_t2"] for x in vs])), 4),
            "mean_local64_U": round(float(np.mean([x["local64_control_requirements"]["attainable_U"] for x in vs])), 6),
            "mean_local64_n_cover": round(float(np.mean([x["local64_control_requirements"]["n_cover_exact"] for x in vs])), 3),
            "mean_local64_b_min": round(float(np.mean([x["local64_control_requirements"]["b_min_exact_bits"] for x in vs])), 3),
        }

    receipt = {
        "schema": "DQC-LOOP-02/evaluator-aware-training/v1",
        "evidence_tier": "exploratory_training_lane",
        "namespace": TRAIN_NAMESPACE,
        "confirmation_authorized": False,
        "heldout_sealed": False,
        "summary_by_variant": summary,
        "per_root": per_root,
        "telemetry": guard.summary(),
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "out": str(args.out), "summary": summary, "telemetry": guard.summary()}, indent=2))


if __name__ == "__main__":
    main()
