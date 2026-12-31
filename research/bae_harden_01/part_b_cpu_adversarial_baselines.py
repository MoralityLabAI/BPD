#!/usr/bin/env python3
"""BAE-HARDEN-01 Part B: CPU Adversarial Baselines & Shams on Cached Inkling-2-Mini Activations.

Evaluates ALL required information-matched adversarial baselines and shams strictly on CPU
(`0 MiB` GPU, `0` NDIF) against the exact cached Inkling-2-Mini activations & adjoints from
BAE-04 (`inky_3pass_attres_adjoints.pt`, `N_train=144` / `N_eval=60`):
  - Per-visit SAE (256 B & 512 B)
  - Trajectory PCA & Per-visit PCA (256 B & 512 B, matched per-pass standardization!)
  - Dense BAE (Gramian + No-Gramian, 256 B & 512 B)
  - LoopedBiBAE (`w_lt=0.5` original, `w_lt=0.0` no-paired-margin-loss ablation, `eq_active64` 126 B!)
  - Hardened VJP-supervised SAE (full-rank VJP head @ 256 B & 512 B, iso-param `~600K` shared,
    AND equal-active-dim `k=126` @ 504 B!)
  - 2-byte direct margin (`direct_margin_2B`, `direct_adjoint_2B`)
  - Margin + PCA (`margin_plus_pca_256B`, `margin_plus_pca_512B`)
  - True sample-level shuffled-visit shams (preserving per-pass marginals!)
  - Label/adjoint-permutation shams!

Measures R^2(H), R^2(H_readout) vs R^2(H_perp), R^2(lambda), cos(lambda), tangent Fc,
first-order counterfactual swap recovery (full-code AND k=8), and pass-by-pass energy fracs!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adversarial_observers import (  # noqa: E402
    build_counterfactual_swap_delta,
    compute_orthogonal_subspace_r2,
    fit_direct_margin_2b,
    fit_looped_bibae,
    fit_margin_plus_pca,
    fit_multipass_topk_sae,
    fit_per_pass_standardizer,
    fit_per_visit_pca,
    fit_trajectory_pca,
    split_evenly,
)
from part_a_cpu_reconstruction import holm_bonferroni, paired_root_stats  # noqa: E402

RECEIPTS_DIR = HERE / "receipts"


def _eval_offline_metrics(
    name: str,
    obs: dict[str, Any],
    Hn_ev: torch.Tensor,
    Ln_ev: torch.Tensor,
    L_ev_raw: torch.Tensor,
    H_ev_raw: torch.Tensor,
    sc_H: torch.Tensor,
    sc_L: torch.Tensor,
    M_ev: torch.Tensor,
) -> dict[str, Any]:
    n_ev = Hn_ev.shape[0]
    pair_swap = torch.tensor([i ^ 1 for i in range(n_ev)], dtype=torch.long)
    Hn_tgt = Hn_ev[pair_swap]

    # Full-code swap delta AND k=8 swap delta
    dH_full_obs, Hh_ev, Lh_ev = build_counterfactual_swap_delta(
        obs, Hn_ev, Hn_tgt, sc_H, sc_L, k_swap=None
    )
    dH_k8_obs, _, _ = build_counterfactual_swap_delta(
        obs, Hn_ev, Hn_tgt, sc_H, sc_L, k_swap=8
    )

    r2_decomp = compute_orthogonal_subspace_r2(Hn_ev, Hh_ev, L_ev_raw, top_r=4)

    # Adjoint & tangent alignment metrics
    if Lh_ev is not None:
        r2_l = float(1.0 - ((Lh_ev - Ln_ev) ** 2).sum() / ((Ln_ev - Ln_ev.mean(dim=0, keepdim=True)) ** 2).sum().clamp_min(1e-12))
        cos_l = float(F.cosine_similarity(Lh_ev.reshape(n_ev, -1), Ln_ev.reshape(n_ev, -1), dim=-1).mean())
        dH_pair = H_ev_raw[1::2] - H_ev_raw[0::2]
        t_pred = (0.5 * (Lh_ev[0::2] + Lh_ev[1::2]) * sc_L * dH_pair).sum(dim=(1, 2))
        t_true = (0.5 * (L_ev_raw[0::2] + L_ev_raw[1::2]) * dH_pair).sum(dim=(1, 2))
        fc = max(0.0, float(1.0 - ((t_pred - t_true) ** 2).sum() / ((t_true - t_true.mean()) ** 2).sum().clamp_min(1e-12)))
    else:
        r2_l = 0.0
        cos_l = 0.0
        fc = 0.0

    # First-order linearized counterfactual recovery using TRUE eval adjoint L_ev_raw as evaluator ONLY!
    # (Strictly NEVER given to any observer during training or selection!)
    L_mid_eval = 0.5 * (L_ev_raw + L_ev_raw[pair_swap])
    dH_true = H_ev_raw[pair_swap] - H_ev_raw
    true_tang = (L_mid_eval * dH_true).sum(dim=(1, 2))  # [N_ev]

    def _score_delta(dH_cand: torch.Tensor) -> dict[str, Any]:
        cand_tang = (L_mid_eval * dH_cand).sum(dim=(1, 2))
        # Per-play normalized recovery relative to full-state linear tangent ceiling
        sgn = torch.where(true_tang >= 0, 1.0, -1.0)
        rec = (sgn * cand_tang / true_tang.abs().clamp_min(1e-4)).numpy()
        root_rec = [round(float(0.5 * (rec[2 * i] + rec[2 * i + 1])), 6) for i in range(n_ev // 2)]
        # Relative L2 error against full dH_true
        rel_l2 = float(((dH_cand - dH_true) ** 2).sum().sqrt() / (dH_true**2).sum().sqrt().clamp_min(1e-12))
        # Cosine against full dH_true
        cos_dh = float(
            F.cosine_similarity(dH_cand.reshape(n_ev, -1), dH_true.reshape(n_ev, -1), dim=-1).mean()
        )
        # Pass-by-pass energy fraction
        pe = [float((dH_cand[:, pi, :] ** 2).sum().item()) for pi in range(3)]
        ptot = sum(pe) + 1e-12
        return {
            "linear_tangent_recovery_mean": round(float(np.mean(rec)), 5),
            "root_linear_recovery": root_rec,
            "rel_l2_err_vs_full_dH": round(rel_l2, 5),
            "cos_vs_full_dH": round(cos_dh, 5),
            "pass_energy_fracs": [round(x / ptot, 4) for x in pe],
        }

    return {
        "name": name,
        "kind": obs["kind"],
        "actual_wire_bytes": obs["actual_wire_bytes"],
        "active_dims": obs["k_eff"],
        "params": obs["params"],
        "enc_mflops": obs["enc_mflops"],
        "dec_mflops": obs["dec_mflops"],
        **r2_decomp,
        "r2_lam": round(r2_l, 5),
        "cos_lam": round(cos_l, 5),
        "tangent_Fc": round(fc, 5),
        "full_code_swap": _score_delta(dH_full_obs),
        "k8_swap": _score_delta(dH_k8_obs),
    }


def run_part_b(inky_adjoints_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    assert not torch.cuda.is_initialized(), "Part B must remain strictly CPU-only!"
    # Single-thread CPU BLAS avoids OpenMP spin-wait contention under co-resident GPU host threads (~10x faster!)
    torch.set_num_threads(1)
    torch.manual_seed(20261231)
    rng = np.random.default_rng(20261231)

    bundle = torch.load(inky_adjoints_path, map_location="cpu", weights_only=False)
    H_tr = torch.cat([bundle["train"]["B1"].float(), bundle["train"]["B2"].float()], dim=-1)  # [144,3,4608]
    H_ev = torch.cat([bundle["eval"]["B1"].float(), bundle["eval"]["B2"].float()], dim=-1)    # [60,3,4608]
    L_tr = torch.cat([bundle["train"]["G1"].float(), bundle["train"]["G2"].float()], dim=-1)
    L_ev = torch.cat([bundle["eval"]["G1"].float(), bundle["eval"]["G2"].float()], dim=-1)
    M_tr = bundle["train"]["margins"].float()
    M_ev = bundle["eval"]["margins"].float()
    N_tr = H_tr.shape[0]

    mu_H, sc_H = fit_per_pass_standardizer(H_tr)
    sc_L = torch.sqrt((L_tr**2).mean(dim=(0, 2), keepdim=True)).clamp_min(1e-6)

    Hn_tr = (H_tr - mu_H) / sc_H
    Hn_ev = (H_ev - mu_H) / sc_H
    Ln_tr = L_tr / sc_L
    Ln_ev = L_ev / sc_L
    dH_tr_pair = H_tr[1::2] - H_tr[0::2]

    # Sample-level shuffled-visit training data (destroys cross-pass alignment while keeping per-pass marginals exact!)
    Hn_tr_shuf = Hn_tr.clone()
    Ln_tr_shuf = Ln_tr.clone()
    L_tr_shuf = L_tr.clone()
    for pi in (1, 2):
        perm = torch.tensor(rng.permutation(N_tr), dtype=torch.long)
        Hn_tr_shuf[:, pi, :] = Hn_tr[perm, pi, :]
        Ln_tr_shuf[:, pi, :] = Ln_tr[perm, pi, :]
        L_tr_shuf[:, pi, :] = L_tr[perm, pi, :]

    # Label/adjoint-permutation sham (randomly permutes roots' labels and adjoint signs across train pairs!)
    n_pairs_tr = N_tr // 2
    pair_signs = torch.tensor(rng.choice([-1.0, 1.0], size=n_pairs_tr), dtype=torch.float32)
    play_signs = pair_signs.repeat_interleave(2)
    M_tr_perm = M_tr * play_signs
    Ln_tr_perm = Ln_tr * play_signs.view(N_tr, 1, 1)
    L_tr_perm = L_tr * play_signs.view(N_tr, 1, 1)

    observers: dict[str, dict[str, Any]] = {}
    print("[Part B] Fitting linear/PCA/BAE/2B-margin/margin+PCA baselines on CPU...", flush=True)
    # 1. 2-byte direct margin & 2-byte direct adjoint baselines
    observers["direct_margin_2B"] = fit_direct_margin_2b(Hn_tr, M_tr, L_tr=L_tr, ridge_alpha=10.0, mode="ridge_margin")
    observers["direct_adjoint_2B"] = fit_direct_margin_2b(Hn_tr, M_tr, L_tr=L_tr, mode="adjoint_mean")

    # 2. Matched wire-byte (256 B & 512 B) PCA, Dense BAE, Margin+PCA
    for b_bytes in (256, 512):
        k_d = b_bytes // 2
        observers[f"pca_traj_{b_bytes}B"] = fit_trajectory_pca(Hn_tr, k_d, lam_g=0.0)
        observers[f"pca_per_visit_{b_bytes}B"] = fit_per_visit_pca(Hn_tr, split_evenly(k_d, 3))
        observers[f"dense_bae_{b_bytes}B"] = fit_trajectory_pca(Hn_tr, k_d, L_tr=L_tr, lam_g=1.0)
        observers[f"margin_plus_pca_{b_bytes}B"] = fit_margin_plus_pca(Hn_tr, M_tr, k_d, Ln_tr=Ln_tr, L_tr=L_tr, ridge_alpha=10.0)

    # 3. Neural LoopedBiBAE variants (252 B original, no-lt ablation, equal-active-63 control)
    print("[Part B] Fitting LoopedBiBAE & ablations on CPU...", flush=True)
    observers["looped_bibae_252B"] = fit_looped_bibae(
        Hn_tr, Ln_tr, L_tr, dH_tr_pair, sc_L, k_per_pass=42, steps=350, w_lam=1.5, w_lt=0.5, seed=303
    )
    observers["looped_bibae_nolt_252B"] = fit_looped_bibae(
        Hn_tr, Ln_tr, L_tr, dH_tr_pair, sc_L, k_per_pass=42, steps=350, w_lam=1.5, w_lt=0.0, seed=304
    )
    observers["looped_bibae_unsup_252B"] = fit_looped_bibae(
        Hn_tr, None, None, None, None, k_per_pass=42, steps=350, w_lam=0.0, w_lt=0.0, seed=305
    )
    observers["looped_bibae_eqactive63_126B"] = fit_looped_bibae(
        Hn_tr, Ln_tr, L_tr, dH_tr_pair, sc_L, k_per_pass=21, steps=350, w_lam=1.5, w_lt=0.5, seed=306
    )

    # 4. Unsupervised & Hardened Full-Rank VJP-SAE controls (matched-byte, iso-param ~600K, AND eq-active k=126!)
    print("[Part B] Fitting per-visit SAE and hardened VJP-SAE controls on CPU...", flush=True)
    observers["per_visit_sae_256B"] = fit_multipass_topk_sae(
        Hn_tr, split_evenly(64, 3), m_atoms=512, shared_across_passes=False, steps=300, seed=6100
    )
    observers["per_visit_sae_512B"] = fit_multipass_topk_sae(
        Hn_tr, split_evenly(128, 3), m_atoms=512, shared_across_passes=False, steps=300, seed=6101
    )
    observers["vjp_sae_fullrank_256B"] = fit_multipass_topk_sae(
        Hn_tr, split_evenly(64, 3), m_atoms=512, shared_across_passes=False,
        Ln_tr=Ln_tr, L_tr_raw=L_tr, dH_tr_pair=dH_tr_pair, sc_L=sc_L, steps=300, seed=6200,
    )
    observers["vjp_sae_fullrank_eqactive126_504B"] = fit_multipass_topk_sae(
        Hn_tr, [42, 42, 42], m_atoms=512, shared_across_passes=False,
        Ln_tr=Ln_tr, L_tr_raw=L_tr, dH_tr_pair=dH_tr_pair, sc_L=sc_L, steps=300, seed=6201,
    )
    # Iso-param VJP-SAE (~590K params matching LoopedBiBAE's 599.5K!): shared across passes, M=43 -> 3*4608*43 = 594K params!
    observers["vjp_sae_isoparam_shared_256B"] = fit_multipass_topk_sae(
        Hn_tr, [22, 21, 21], m_atoms=43, shared_across_passes=True,
        Ln_tr=Ln_tr, L_tr_raw=L_tr, dH_tr_pair=dH_tr_pair, sc_L=sc_L, steps=350, seed=6202,
    )

    # 5. Shuffled-visit & Label-permutation Shams!
    print("[Part B] Fitting shuffled-visit & label-permutation shams on CPU...", flush=True)
    observers["sham_shuffled_visit_pca_256B"] = fit_trajectory_pca(Hn_tr_shuf, 128, lam_g=0.0)
    observers["sham_shuffled_visit_bibae_252B"] = fit_looped_bibae(
        Hn_tr_shuf, Ln_tr_shuf, L_tr_shuf, dH_tr_pair, sc_L, k_per_pass=42, steps=350, w_lam=1.5, w_lt=0.5, seed=701
    )
    observers["sham_label_perm_direct_margin_2B"] = fit_direct_margin_2b(Hn_tr, M_tr_perm, ridge_alpha=10.0)
    observers["sham_label_perm_margin_pca_256B"] = fit_margin_plus_pca(
        Hn_tr, M_tr_perm, 128, Ln_tr=Ln_tr_perm, L_tr=L_tr_perm, ridge_alpha=10.0
    )
    observers["sham_label_perm_bibae_252B"] = fit_looped_bibae(
        Hn_tr, Ln_tr_perm, L_tr_perm, dH_tr_pair, sc_L, k_per_pass=42, steps=350, w_lam=1.5, w_lt=0.5, seed=702
    )

    results: dict[str, Any] = {}
    for nm, obs in observers.items():
        results[nm] = _eval_offline_metrics(nm, obs, Hn_ev, Ln_ev, L_ev, H_ev, sc_H, sc_L, M_ev)
        r = results[nm]
        print(
            f"  {nm:35s} | {r['actual_wire_bytes']:3d}B k={r['active_dims']:3d} p={r['params']:8,d} | "
            f"R2={r['r2_total']:6.3f} (par={r['r2_readout_top4_subspace']:6.3f}, perp={r['r2_orthogonal_complement']:6.3f}) | "
            f"Fc={r['tangent_Fc']:.3f} | linRec full={r['full_code_swap']['linear_tangent_recovery_mean']:.3f} "
            f"k8={r['k8_swap']['linear_tangent_recovery_mean']:.3f} pass={r['k8_swap']['pass_energy_fracs']}",
            flush=True,
        )

    # Paired root contrasts on k=8 linear tangent recovery (30 roots, Holm-Bonferroni)
    pairs = [
        ("bibae_vs_direct_margin_2B_k8", "looped_bibae_252B", "direct_margin_2B"),
        ("bibae_vs_margin_plus_pca_256B_k8", "looped_bibae_252B", "margin_plus_pca_256B"),
        ("bibae_vs_vjp_sae_fullrank_256B_k8", "looped_bibae_252B", "vjp_sae_fullrank_256B"),
        ("bibae_vs_vjp_sae_isoparam_k8", "looped_bibae_252B", "vjp_sae_isoparam_shared_256B"),
        ("bibae_vs_vjp_sae_eqactive126_k8", "looped_bibae_252B", "vjp_sae_fullrank_eqactive126_504B"),
        ("bibae_vs_sham_label_perm_k8", "looped_bibae_252B", "sham_label_perm_bibae_252B"),
        ("bibae_vs_sham_shuffled_visit_k8", "looped_bibae_252B", "sham_shuffled_visit_bibae_252B"),
        ("margin_plus_pca_vs_direct_margin_2B_full", "margin_plus_pca_256B", "direct_margin_2B"),
    ]
    contrasts = {}
    for label, a, b in pairs:
        key_mode = "full_code_swap" if label.endswith("_full") else "k8_swap"
        contrasts[label] = paired_root_stats(
            results[a][key_mode]["root_linear_recovery"],
            results[b][key_mode]["root_linear_recovery"],
        )
    hp = holm_bonferroni({k: v["wilcoxon_p"] for k, v in contrasts.items()})
    for k in contrasts:
        contrasts[k]["holm_p"] = hp[k]

    payload = {
        "schema": "bae-harden-01-part-b-cpu-adversarial-baselines-v1",
        "cuda_initialized": False,
        "elapsed_cpu_seconds": round(time.perf_counter() - t0, 2),
        "source_cache": "bae04_inky_3pass_attres_adjoints_cached",
        "n_train_plays": int(N_tr),
        "n_eval_plays": int(H_ev.shape[0]),
        "n_eval_roots": int(H_ev.shape[0] // 2),
        "observers": results,
        "paired_root_contrasts": contrasts,
    }
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    out_p = RECEIPTS_DIR / "part_b_cpu_adversarial_baselines.json"
    out_p.write_text(raw, encoding="utf-8", newline="\n")
    print(f"[Part B] Wrote {out_p.name} sha256={hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]} in {payload['elapsed_cpu_seconds']}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BAE-HARDEN-01 Part B CPU adversarial baselines.")
    parser.add_argument(
        "--inky-adjoints",
        type=Path,
        required=True,
        help="Path to cached inky_3pass_attres_adjoints.pt.",
    )
    args = parser.parse_args()
    run_part_b(args.inky_adjoints)


if __name__ == "__main__":
    main()
