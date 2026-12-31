#!/usr/bin/env python3
"""Unit tests for BAE-HARDEN-01 adversarial observers, fresh cohorts, and verifier."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adversarial_observers import (  # noqa: E402
    apply_observer,
    build_counterfactual_swap_delta,
    compute_orthogonal_subspace_r2,
    fit_direct_margin_2b,
    fit_looped_bibae,
    fit_margin_plus_pca,
    fit_multipass_topk_sae,
    fit_per_pass_standardizer,
    fit_per_visit_pca,
    fit_trajectory_pca,
)
from fresh_stagecraft_primeenv import generate_fresh_harden_cohorts  # noqa: E402
from part_d_architectural_bifurcation import frozen_astra_ordinal_predict, frozen_bae05_predict_observer_regime  # noqa: E402


def test_fresh_cohort_disjointness_and_seed_band() -> None:
    data = generate_fresh_harden_cohorts()
    m = data["manifest"]
    assert m["seed_band"][0] == 998001
    assert m["seed_band"][1] > 998001
    assert m["disjoint_from_all_prior_and_sealed_reserves"] is True
    assert m["splits"]["train_seen"]["n_roots"] == 72
    assert m["splits"]["train_seen"]["n_plays"] == 144
    assert m["splits"]["cal_split"]["n_roots"] == 16
    assert m["splits"]["eval_seen"]["n_roots"] == 16
    assert m["splits"]["eval_unseen"]["n_roots"] == 16
    assert m["splits"]["eval_decoys"]["n_roots"] == 16
    # Verify seen vs unseen vs decoy prompt SHA-256 disjointness
    seen_h = {p["prompt_sha256"] for r in data["splits"]["eval_seen"] for p in r["plays"].values()}
    unseen_h = {p["prompt_sha256"] for r in data["splits"]["eval_unseen"] for p in r["plays"].values()}
    train_h = {p["prompt_sha256"] for r in data["splits"]["train_seen"] for p in r["plays"].values()}
    assert not (seen_h & train_h)
    assert not (unseen_h & train_h)
    assert not (seen_h & unseen_h)


def test_adversarial_observers_shapes_and_wire_budgets() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(42)
    N, P, D = 24, 3, 32
    H_tr = torch.randn(N, P, D)
    L_tr = torch.randn(N, P, D)
    M_tr = torch.randn(N)
    mu_H, sc_H = fit_per_pass_standardizer(H_tr)
    sc_L = torch.sqrt((L_tr**2).mean(dim=(0, 2), keepdim=True)).clamp_min(1e-6)
    Hn = (H_tr - mu_H) / sc_H
    Ln = L_tr / sc_L
    dH_p = H_tr[1::2] - H_tr[0::2]

    m2b = fit_direct_margin_2b(Hn, M_tr, L_tr=L_tr)
    assert m2b["actual_wire_bytes"] == 2
    assert m2b["k_eff"] == 1

    mpca = fit_margin_plus_pca(Hn, M_tr, 12, L_tr=L_tr)
    assert mpca["actual_wire_bytes"] == 24
    dH_mp, Hh_mp, Lh_mp = build_counterfactual_swap_delta(mpca, Hn[:4], Hn[4:8], sc_H, sc_L, k_swap=4)
    assert dH_mp.shape == (4, P, D) and Hh_mp.shape == (4, P, D) and Lh_mp is not None

    pca_t = fit_trajectory_pca(Hn, 12, lam_g=0.0)
    bae_d = fit_trajectory_pca(Hn, 12, L_tr=L_tr, lam_g=1.0)
    pca_v = fit_per_visit_pca(Hn, [4, 4, 4])
    assert pca_t["actual_wire_bytes"] == 24 and bae_d["actual_wire_bytes"] == 24 and pca_v["actual_wire_bytes"] == 24

    bibae = fit_looped_bibae(Hn, Ln, L_tr, dH_p, sc_L, k_per_pass=4, steps=5)
    assert bibae["actual_wire_bytes"] == 24
    _, Hh_b, Lh_b = apply_observer(bibae, Hn[:4])
    assert Hh_b.shape == (4, P, D) and Lh_b is not None

    sae_iso = fit_multipass_topk_sae(
        Hn, [2, 2, 2], m_atoms=8, shared_across_passes=True,
        Ln_tr=Ln, L_tr_raw=L_tr, dH_tr_pair=dH_p, sc_L=sc_L, steps=5,
    )
    assert sae_iso["actual_wire_bytes"] == 24
    dH_s, _, _ = build_counterfactual_swap_delta(sae_iso, Hn[:4], Hn[4:8], sc_H, sc_L, k_swap=3)
    assert dH_s.shape == (4, P, D)

    decomp = compute_orthogonal_subspace_r2(Hn[:8], Hh_mp[:4].repeat(2, 1, 1), L_tr)
    assert "r2_readout_top4_subspace" in decomp and "r2_orthogonal_complement" in decomp


def test_frozen_geometry_selectors_match_verbatim_rules() -> None:
    # Verify exact BAE-05 1.8 knife-edge boundary (NOT 2.2!)
    s_below = frozen_bae05_predict_observer_regime(kurt_ctrD=7.78, trajectory_redundancy=1.7658, conformal_log_std=1.29, rot_mean_angle_deg=83.8)
    s_above = frozen_bae05_predict_observer_regime(kurt_ctrD=7.78, trajectory_redundancy=2.0319, conformal_log_std=1.29, rot_mean_angle_deg=83.8)
    assert s_below["predicted_causal_counterfactual_winner"] == "SUPERVISED_SAE_VJP_HEAD"
    assert s_above["predicted_causal_counterfactual_winner"] == "WEIGHT_TIED_LOOPED_BIBAE"

    # Verify Astra abstention on rank loss > 0 vs defect ablation
    g = {"kurt_K": 7.78, "concentration_C": 0.112, "reuse_U": 0.931, "radius_cv_V": 0.10, "n": 36}
    assert frozen_astra_ordinal_predict(g, 256, defect=0.695, loss=0.625, stable=False) == ["UNKNOWN"]
    assert frozen_astra_ordinal_predict(g, 256, defect=0.21, loss=0.0, stable=True)[0] == "Dense"
