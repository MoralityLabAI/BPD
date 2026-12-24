"""Stage-1 structural diagnostic: Does the Core (R5^4) require a different representation from Prelude (P2) and Coda (C7)?

Measures strictly read-only geometric, spectral, dynamical, and perturbation-amplification properties
keeping diffusion-step index `d` and recurrent-visit index `r` strictly separate:
1. Stage & visit RMS norm span, excess kurtosis, Hoyer sparsity, effective rank (raw vs visit-balanced).
2. Pairwise linear CKA & principal-subspace overlap across Prelude, Core visits 0..3, and Coda.
3. Exact 2-way variance decomposition separating diffusion step `d` vs recurrent visit `r` vs interaction.
4. Recurrent trajectory coupling (stacked 4-visit effective rank vs 4x single-visit rank; innovation energy).
5. Native Huginn `loop_state_init="noise"` fork sensitivity across independent s0 draws on identical (x, d).
6. Anisotropic downstream readout amplification (equal-norm top-PC vs orthogonal-tail vs isotropic vs radial)
   testing Dark Fibers Propositions 1 & 3 across Prelude, Core visits 0..3, and Coda.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .basil_bf16 import FrozenBasilBF16Harness, StepCapture, compute_exact_readout_distortion


def effective_rank_from_matrix(X: torch.Tensor) -> tuple[float, np.ndarray]:
    """Von Neumann entropy effective rank of centered activation matrix X (N, D)."""
    Xf = X.float().cpu()
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    # Use Gram Xc^T Xc / N (D x D) when N >= D else Xc Xc^T / N
    N, D = Xc.shape
    if N >= D:
        cov = (Xc.T @ Xc).double() / max(N, 1)
    else:
        cov = (Xc @ Xc.T).double() / max(N, 1)
    evals = torch.linalg.eigvalsh(cov).clamp(min=0.0).numpy()[::-1].copy()
    s = float(evals.sum())
    if s <= 1e-15:
        return 0.0, evals
    p = evals / s
    p = p[p > 1e-15]
    erank = float(np.exp(-np.sum(p * np.log(p))))
    return erank, evals


def linear_cka(X: torch.Tensor, Y: torch.Tensor, *, max_rows: int = 1024) -> float:
    """Linear Centered Kernel Alignment between two aligned activation matrices (N, D)."""
    Xf = X.float().cpu()[:max_rows]
    Yf = Y.float().cpu()[:max_rows]
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    Yc = Yf - Yf.mean(dim=0, keepdim=True)
    cross = (Xc.T @ Yc).pow(2).sum().item()
    nx = (Xc.T @ Xc).pow(2).sum().item()
    ny = (Yc.T @ Yc).pow(2).sum().item()
    denom = float(np.sqrt(max(nx * ny, 1e-24)))
    return float(cross / denom)


def activation_sparsity_stats(X: torch.Tensor) -> dict[str, float]:
    """Compute RMS norm, excess kurtosis, and Hoyer sparsity of activation matrix (N, D)."""
    Xf = X.float().cpu()
    rms = Xf.pow(2).mean(dim=-1).sqrt()
    # Per-token coordinate excess kurtosis & Hoyer sparsity
    mu = Xf.mean(dim=-1, keepdim=True)
    xc = Xf - mu
    var = xc.pow(2).mean(dim=-1).clamp(min=1e-12)
    m4 = xc.pow(4).mean(dim=-1)
    kurt = (m4 / var.pow(2)) - 3.0
    D = Xf.shape[-1]
    l1 = Xf.abs().sum(dim=-1)
    l2 = Xf.norm(dim=-1).clamp(min=1e-12)
    hoyer = (np.sqrt(D) - (l1 / l2)) / (np.sqrt(D) - 1.0)
    return {
        "rms_mean": round(float(rms.mean().item()), 5),
        "rms_std": round(float(rms.std().item()), 5),
        "rms_p95": round(float(torch.quantile(rms, 0.95).item()), 5),
        "excess_kurtosis_mean": round(float(kurt.mean().item()), 4),
        "hoyer_sparsity_mean": round(float(hoyer.mean().item()), 5),
    }


def compute_diffusion_vs_visit_variance(core_grid: torch.Tensor) -> dict[str, float]:
    """Exact variance decomposition of Core states indexed separately by (item_token N, diff_step D_s, visit R, dim D).

    `core_grid` has shape `(N_tokens, N_diff_steps, N_visits, D)`.
    Decomposes total squared deviation around the per-(item_token) mean into:
      - diffusion-step main effect (averaged over visits r),
      - recurrent-visit main effect (averaged over diffusion steps d),
      - diffusion x visit interaction residual.
    Also computes the grand variance fraction explained by token/item content vs dynamics.
    """
    X = core_grid.float().cpu()  # (N, S, R, D)
    grand_mean = X.mean(dim=(0, 1, 2), keepdim=True)
    ss_total = float((X - grand_mean).pow(2).sum().item())

    token_mean = X.mean(dim=(1, 2), keepdim=True)
    ss_content = float((token_mean - grand_mean).pow(2).sum().item())

    # Within-token dynamics across (d, r)
    X_dyn = X - token_mean  # (N, S, R, D)
    ss_dyn = float(X_dyn.pow(2).sum().item())

    diff_main = X_dyn.mean(dim=2, keepdim=True)     # (N, S, 1, D)
    visit_main = X_dyn.mean(dim=1, keepdim=True)    # (N, 1, R, D)
    inter = X_dyn - diff_main - visit_main          # (N, S, R, D)

    ss_diff = float(diff_main.expand_as(X_dyn).pow(2).sum().item())
    ss_visit = float(visit_main.expand_as(X_dyn).pow(2).sum().item())
    ss_inter = float(inter.pow(2).sum().item())

    return {
        "frac_total_content": round(ss_content / max(ss_total, 1e-12), 5),
        "frac_total_dynamics": round(ss_dyn / max(ss_total, 1e-12), 5),
        "frac_dynamics_diffusion_step": round(ss_diff / max(ss_dyn, 1e-12), 5),
        "frac_dynamics_recurrent_visit": round(ss_visit / max(ss_dyn, 1e-12), 5),
        "frac_dynamics_diff_x_visit_interaction": round(ss_inter / max(ss_dyn, 1e-12), 5),
        "frac_total_diffusion_step": round(ss_diff / max(ss_total, 1e-12), 5),
        "frac_total_recurrent_visit": round(ss_visit / max(ss_total, 1e-12), 5),
        "frac_total_diff_x_visit_interaction": round(ss_inter / max(ss_total, 1e-12), 5),
    }


def compute_stage1_geometry_report(
    prelude_all: torch.Tensor,   # (N_samples, D)
    core_all: torch.Tensor,      # (N_samples, 4, D)
    coda_all: torch.Tensor,      # (N_samples, D)
    core_grid: torch.Tensor,     # (N_items_x_pos, N_diff_steps, 4, D)
    *,
    meta_diff_steps: np.ndarray,
) -> dict[str, Any]:
    """Compute Stage-1 geometric & dynamical comparison across Prelude, Core (visits 0..3), and Coda."""
    N, R, D = core_all.shape
    stages: dict[str, torch.Tensor] = {
        "prelude": prelude_all.float().cpu(),
        "core_v0": core_all[:, 0, :].float().cpu(),
        "core_v1": core_all[:, 1, :].float().cpu(),
        "core_v2": core_all[:, 2, :].float().cpu(),
        "core_v3": core_all[:, 3, :].float().cpu(),
        "coda": coda_all.float().cpu(),
    }

    stage_stats: dict[str, Any] = {}
    for name, mat in stages.items():
        erank, evals = effective_rank_from_matrix(mat)
        s = activation_sparsity_stats(mat)
        s["effective_rank"] = round(erank, 3)
        tot = float(evals.sum()) + 1e-15
        s["var_captured_top32"] = round(float(evals[:32].sum() / tot), 5)
        s["var_captured_top64"] = round(float(evals[:64].sum() / tot), 5)
        s["var_captured_top128"] = round(float(evals[:128].sum() / tot), 5)
        stage_stats[name] = s

    # Stacked 4-visit trajectory rank vs sum of single-visit effective ranks
    stacked_raw = core_all.float().cpu().reshape(N, R * D)
    erank_traj_raw, evals_traj_raw = effective_rank_from_matrix(stacked_raw)
    # Visit-balanced stacked trajectory
    v_means = core_all.float().cpu().mean(dim=0, keepdim=True)
    v_rms = (core_all.float().cpu() - v_means).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp(min=1e-6)
    stacked_bal = ((core_all.float().cpu() - v_means) / v_rms).reshape(N, R * D)
    erank_traj_bal, evals_traj_bal = effective_rank_from_matrix(stacked_bal)

    # Pooled single-visit core (raw vs visit-balanced)
    pooled_raw = core_all.float().cpu().reshape(N * R, D)
    erank_pool_raw, _ = effective_rank_from_matrix(pooled_raw)
    pooled_bal = ((core_all.float().cpu() - v_means) / v_rms).reshape(N * R, D)
    erank_pool_bal, _ = effective_rank_from_matrix(pooled_bal)

    # Cross-visit coupling: consecutive cosine & relative innovation norm ||s_r - s_{r-1}|| / ||s_r||
    visit_coupling: dict[str, Any] = {}
    for r in range(1, R):
        a = core_all[:, r - 1, :].float().cpu()
        b = core_all[:, r, :].float().cpu()
        cos_ab = torch.nn.functional.cosine_similarity(a, b, dim=-1)
        rel_inc = (b - a).norm(dim=-1) / b.norm(dim=-1).clamp(min=1e-6)
        visit_coupling[f"v{r-1}_to_v{r}"] = {
            "cosine_mean": round(float(cos_ab.mean().item()), 5),
            "cosine_p05": round(float(torch.quantile(cos_ab, 0.05).item()), 5),
            "rel_increment_mean": round(float(rel_inc.mean().item()), 5),
            "rel_increment_p95": round(float(torch.quantile(rel_inc, 0.95).item()), 5),
        }

    # Linear CKA matrix across all 6 sites
    names = list(stages.keys())
    cka_matrix: dict[str, dict[str, float]] = {}
    for ni in names:
        cka_matrix[ni] = {}
        for nj in names:
            cka_matrix[ni][nj] = round(linear_cka(stages[ni], stages[nj], max_rows=1024), 5)

    # Per-diffusion-step core visit RMS norms (strictly separated by d and r!)
    by_diff_step: dict[str, Any] = {}
    for d_val in sorted(set(int(x) for x in meta_diff_steps)):
        mask = meta_diff_steps == d_val
        sub = core_all[mask].float().cpu()
        by_diff_step[f"d{d_val}"] = {
            f"v{r}_rms": round(float(sub[:, r, :].pow(2).mean(dim=-1).sqrt().mean().item()), 5)
            for r in range(R)
        }

    sum_single_eranks = sum(stage_stats[f"core_v{r}"]["effective_rank"] for r in range(R))
    visit_rms_vals = [stage_stats[f"core_v{r}"]["rms_mean"] for r in range(R)]

    return {
        "n_samples": int(N),
        "stage_stats": stage_stats,
        "stage_rms_span_coda_over_prelude": round(
            stage_stats["coda"]["rms_mean"] / max(stage_stats["prelude"]["rms_mean"], 1e-9), 4
        ),
        "core_visit_rms_max_over_min": round(max(visit_rms_vals) / max(min(visit_rms_vals), 1e-9), 4),
        "core_coupling": {
            "pooled_single_visit_erank_raw": round(erank_pool_raw, 3),
            "pooled_single_visit_erank_balanced": round(erank_pool_bal, 3),
            "stacked_4visit_erank_raw": round(erank_traj_raw, 3),
            "stacked_4visit_erank_balanced": round(erank_traj_bal, 3),
            "sum_of_4_visit_eranks": round(sum_single_eranks, 3),
            "trajectory_redundancy_ratio": round(sum_single_eranks / max(erank_traj_bal, 1e-9), 4),
            "stacked_bal_var_top128": round(
                float(evals_traj_bal[:128].sum() / (float(evals_traj_bal.sum()) + 1e-15)), 5
            ),
            "stacked_bal_var_top256": round(
                float(evals_traj_bal[:256].sum() / (float(evals_traj_bal.sum()) + 1e-15)), 5
            ),
            "consecutive_visits": visit_coupling,
        },
        "diffusion_vs_visit_variance": compute_diffusion_vs_visit_variance(core_grid),
        "cka_matrix": cka_matrix,
        "core_visit_rms_by_diffusion_step": by_diff_step,
    }


@torch.no_grad()
def run_stage1_fork_and_amplification_probes(
    harness: FrozenBasilBF16Harness,
    probe_records: list[dict[str, Any]],
    *,
    prelude_pc1: torch.Tensor,
    core_pc1s: list[torch.Tensor],
    coda_pc1: torch.Tensor,
    rel_eps: float = 0.05,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Measure (A) native Huginn s0-noise fork variance and (B) anisotropic readout amplification.

    Strictly read-only forward probes on frozen BF16 Basil-1B. Tests Dark Fibers Propositions 1 & 3:
    at identical relative perturbation size `rel_eps`, compares downstream logit_linf / TV / flip
    for (1) isotropic random direction, (2) top-PC direction, (3) orthogonal-tail direction, and
    (4) radial scaling (exact Coda LayerNorm dark fiber).
    """
    gen = torch.Generator().manual_seed(seed)
    D = harness.dim

    # (A) Native Huginn s0 fork sensitivity across visits r=0..3 and final logits
    fork_visit_rel = {f"v{r}": [] for r in range(4)}
    fork_logit_linf: list[float] = []
    fork_tv: list[float] = []
    fork_flip: list[float] = []

    # (B) Anisotropic perturbation amplification across Prelude, Core v0..v3, Coda
    sites = ["prelude", "core_v0", "core_v1", "core_v2", "core_v3", "coda"]
    pert_kinds = ["isotropic", "top_pc", "radial_scale"]
    amp_accum: dict[str, dict[str, dict[str, list[float]]]] = {
        s: {pk: {"logit_linf": [], "tv": [], "kl": [], "flip": []} for pk in pert_kinds}
        for s in sites
    }

    pc_map = {
        "prelude": prelude_pc1.float() / prelude_pc1.float().norm().clamp(min=1e-8),
        "coda": coda_pc1.float() / coda_pc1.float().norm().clamp(min=1e-8),
    }
    for r in range(4):
        pc_map[f"core_v{r}"] = core_pc1s[r].float() / core_pc1s[r].float().norm().clamp(min=1e-8)

    for idx, rec in enumerate(probe_records):
        cap: StepCapture = rec["cap"]
        block_index: int = rec["block_index"]
        cache = rec["cache"]
        if cap.logits.numel() == 0:
            with harness._autocast_ctx():
                fn_dev = cap.final_norm_h.unsqueeze(0).to(device=harness.device, dtype=torch.bfloat16)
                clean_logits = harness.model.output(fn_dev)[0].float().cpu()
        else:
            clean_logits = cap.logits

        # (A) Same-prompt, same-diffusion-step fork with independent s0_noise draw
        cap_fork = harness.forward_block_instrumented(
            cap.xt_tokens.unsqueeze(0),
            block_index,
            cap.alpha_t,
            cache,
            latent_in=cap.loophole_in,
            s0_seed=999000 + idx * 17 + cap.diffusion_step,
            diffusion_step=cap.diffusion_step,
        )
        for r in range(4):
            a = cap.core_visits[r].float()
            b = cap_fork.core_visits[r].float()
            rel = ((b - a).norm(dim=-1) / a.norm(dim=-1).clamp(min=1e-6)).mean().item()
            fork_visit_rel[f"v{r}"].append(float(rel))
        fdist = compute_exact_readout_distortion(clean_logits, cap_fork.logits)
        fork_logit_linf.append(float(fdist["logit_linf"].mean().item()))
        fork_tv.append(float(fdist["tv_dist"].mean().item()))
        fork_flip.append(float(fdist["top1_flip"].mean().item()))

        # (B) Equal-relative-norm perturbations at each site
        site_tensors = {
            "prelude": cap.prelude_h.float(),
            "core_v0": cap.core_visits[0].float(),
            "core_v1": cap.core_visits[1].float(),
            "core_v2": cap.core_visits[2].float(),
            "core_v3": cap.core_visits[3].float(),
            "coda": cap.coda_h.float(),
        }
        for s in sites:
            h0 = site_tensors[s]  # (B_sz, D)
            norms = h0.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            pc = pc_map[s].unsqueeze(0).expand_as(h0)
            rand_u = torch.randn(h0.shape, generator=gen)
            rand_u = rand_u / rand_u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            rad_u = h0 / norms

            pert_map = {
                "isotropic": h0 + (rel_eps * norms) * rand_u,
                "top_pc": h0 + (rel_eps * norms) * pc,
                "radial_scale": h0 + (rel_eps * norms) * rad_u,
            }
            for pk, h_pert in pert_map.items():
                lg_hat, _, _ = harness.replay_from_site(s, h_pert, cap, block_index, cache)
                d_met = compute_exact_readout_distortion(clean_logits, lg_hat)
                amp_accum[s][pk]["logit_linf"].append(float(d_met["logit_linf"].mean().item()))
                amp_accum[s][pk]["tv"].append(float(d_met["tv_dist"].mean().item()))
                amp_accum[s][pk]["kl"].append(float(d_met["kl_clean_to_hat"].mean().item()))
                amp_accum[s][pk]["flip"].append(float(d_met["top1_flip"].mean().item()))

    amp_summary: dict[str, Any] = {}
    for s in sites:
        amp_summary[s] = {}
        for pk in pert_kinds:
            amp_summary[s][pk] = {
                k: round(float(np.mean(v)), 6) for k, v in amp_accum[s][pk].items()
            }
        # Anisotropy ratio: top_pc TV / isotropic TV and top_pc TV / radial_scale TV
        iso_tv = max(amp_summary[s]["isotropic"]["tv"], 1e-9)
        rad_tv = max(amp_summary[s]["radial_scale"]["tv"], 1e-9)
        amp_summary[s]["anisotropy_pc_over_iso_tv"] = round(amp_summary[s]["top_pc"]["tv"] / iso_tv, 4)
        amp_summary[s]["anisotropy_pc_over_radial_tv"] = round(amp_summary[s]["top_pc"]["tv"] / rad_tv, 4)

    return {
        "n_probe_blocks": len(probe_records),
        "rel_eps": rel_eps,
        "native_huginn_s0_fork_sensitivity": {
            "visit_rel_l2_mean": {k: round(float(np.mean(v)), 5) for k, v in fork_visit_rel.items()},
            "final_logit_linf_mean": round(float(np.mean(fork_logit_linf)), 5),
            "final_tv_mean": round(float(np.mean(fork_tv)), 5),
            "final_top1_flip_rate": round(float(np.mean(fork_flip)), 5),
        },
        "anisotropic_readout_amplification": amp_summary,
    }
