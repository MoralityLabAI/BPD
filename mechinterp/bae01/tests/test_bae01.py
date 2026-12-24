"""Unit and mathematical-invariant test suite for BAE-01 (runs offline on CPU)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mechinterp.bae01.src.basil_bf16 import compute_exact_readout_distortion
from mechinterp.bae01.src.representations import (
    CoreBAE,
    TopKSAE,
    assert_matched_code_bytes,
    calibrate_split_conformal,
    clopper_pearson_upper,
    evaluate_conformal_envelope,
    fit_core_bae,
    fit_pca,
    fit_topk_sae,
    make_haar_random_control,
    make_random_sparse_control,
)
from mechinterp.bae01.src.stage1_geometry import compute_diffusion_vs_visit_variance, effective_rank_from_matrix
from mechinterp.bae01.src.stats_eval import holm_bonferroni, paired_difference_stats
from mechinterp.bae01.src.tasks import (
    eval_arith_oracle,
    eval_logic_oracle,
    eval_storyworld_oracle,
    generate_all_splits,
    grade_item,
    verify_split_disjointness,
)


def test_task_splits_disjoint_and_oracles_sound():
    splits = generate_all_splits(
        {"qual": 6, "train": 12, "cal": 8, "dev": 8, "sealed_confirm": 12}
    )
    manifest = verify_split_disjointness(splits)
    assert manifest["sealed_confirm"]["n_items"] == 36

    # Check exact oracle grading on ground-truth & deliberately wrong outputs, plus Storyworld distractor invariance
    for items in splits.values():
        for it in items:
            res_ok = grade_item(it, it.expected)
            assert res_ok["correct"] is True and res_ok["parseable"] is True
            wrong = "999999999" if it.domain == "arith" else (
                "FALSE" if it.expected == "TRUE" else (
                    "TRUE" if it.expected == "FALSE" else (
                        it.spec["act_neg"] if it.expected == it.spec["act_pos"] else it.spec["act_pos"]
                    )
                )
            )
            res_bad = grade_item(it, wrong)
            assert res_bad["correct"] is False
            if it.domain == "storyworld":
                # Flipping ceremonial distractor must NEVER alter the independent Storyworld oracle
                alt_spec = dict(it.spec)
                alt_spec["distractor_val"] = "completely_different_ceremonial_value"
                assert eval_storyworld_oracle(alt_spec) == it.expected


def test_theorem1_exact_bounds_and_proposition1_counterexample():
    """Verify Tier-I Theorem 1 inequalities (TV, KL, JSD, zero-flip) and Dark Fibers Prop. 1 counterexample."""
    torch.manual_seed(0)
    B, D, V = 64, 32, 128
    W = torch.randn(V, D) * 0.5
    u = torch.randn(B, D)
    delta_u = torch.randn(B, D) * 0.05
    u_hat = u + delta_u

    clean_logits = u @ W.T
    hat_logits = u_hat @ W.T
    m = compute_exact_readout_distortion(clean_logits, hat_logits)

    # Exact Tier-I inequalities must hold for EVERY single row (deterministic identity!)
    assert torch.all(m["tv_dist"] <= m["tier1_tv_bound"] + 1e-5)
    assert torch.all(m["kl_clean_to_hat"] <= m["tier1_kl_bound"] + 1e-4)
    assert torch.all(m["jsd_dist"] <= 0.125 * m["logit_linf"].pow(2) + 1e-5)
    w_2inf = W.norm(dim=-1).max()
    assert torch.all(m["logit_linf"] <= w_2inf * delta_u.norm(dim=-1) + 1e-4)

    # Zero-flip guarantee: whenever osc(delta_l) < clean_margin, top1_flip MUST be 0!
    certified = m["tier1_zero_flip_cert"] > 0.5
    assert bool(certified.any())
    assert torch.all(m["top1_flip"][certified] == 0.0)

    # Proposition 1 counterexample: larger Euclidean error in exact radial LayerNorm dark fiber
    # produces ZERO readout distortion, while smaller Euclidean error along top readout direction flips argmax!
    h = torch.randn(1, D)
    h = h - h.mean(dim=-1, keepdim=True)
    # Construct two-class readout with small margin
    v1 = torch.randn(D)
    v1 = v1 / v1.norm()
    W2 = torch.stack([v1, -v1], dim=0)
    u0 = F.layer_norm(h, (D,))
    # Ensure positive small margin
    if (u0 @ W2.T)[0, 0] < (u0 @ W2.T)[0, 1]:
        W2 = -W2
    clean_2 = F.layer_norm(h, (D,)) @ W2.T
    # Large error tau2 = 2.0 along exact radial dark fiber h -> zero logit change!
    h_dark = h * (1.0 + 2.0 / h.norm())
    assert abs((h_dark - h).norm().item() - 2.0) < 1e-4
    logits_dark = F.layer_norm(h_dark, (D,)) @ W2.T
    assert float((logits_dark - clean_2).abs().max().item()) < 1e-5

    # Smaller error tau1 = 1.0 along -v1 (readout-visible direction) flips the prediction!
    h_vis = h - 1.0 * (h.norm() / np.sqrt(D)) * v1.unsqueeze(0)
    # Ensure tau1 < tau2
    if (h_vis - h).norm().item() < 2.0:
        logits_vis = F.layer_norm(h_vis, (D,)) @ W2.T
        assert float((logits_vis - clean_2).abs().max().item()) > 0.1


def test_exact_matched_storage_accounting_and_roundtrip():
    """Verify exact byte-for-byte code parity across Core BAE, Per-Visit SAE, PCA, and Random Controls."""
    torch.manual_seed(42)
    N, R, D = 256, 4, 64
    X = torch.randn(N, R, D)
    k_per_visit = 4
    expected_bytes = R * 4 * k_per_visit  # 64 B/traj -> code_dim = 32 bf16 scalars
    code_dim = expected_bytes // 2

    sae, _ = fit_topk_sae(X, dict_size=128, k=k_per_visit, steps=30, batch_size=64, seed=1)
    bae, _ = fit_core_bae(X, code_dim=code_dim, steps=30, batch_size=64, seed=1)
    pca_pv, _ = fit_pca(X, code_dim_total=code_dim, arm_name="core_pca_per_visit", mode="per_visit")
    pca_tr, _ = fit_pca(X, code_dim_total=code_dim, arm_name="core_pca_traj", mode="trajectory")
    rnd_d = make_haar_random_control(X, code_dim_total=code_dim, arm_name="core_rnd_haar", mode="trajectory", seed=2)
    rnd_s, rnd_s_acc = make_random_sparse_control(X, dict_size=128, k=k_per_visit, arm_name="core_rnd_sparse", n_visits=R, seed=3)

    accounts = [
        sae.storage_accounting("core_sae_per_visit", n_visits=R),
        bae.storage_accounting("core_bae"),
        pca_pv.storage_accounting(),
        pca_tr.storage_accounting(),
        rnd_d.storage_accounting(),
        rnd_s_acc,
    ]
    assert_matched_code_bytes(accounts, expected_bytes)

    # Verify invertibility of CoreBAE's anchor+increment transform
    x_std = bae.standardize(X[:8])
    psi = bae._to_anchor_increments(x_std)
    x_back = bae._from_anchor_increments(psi)
    assert float((x_back - x_std).abs().max().item()) < 1e-5

    # Verify reconstructions have exact input shape
    assert sae.reconstruct(X[:8]).shape == (8, R, D)
    assert bae.reconstruct(X[:8]).shape == (8, R, D)
    assert pca_pv.reconstruct(X[:8]).shape == (8, R, D)
    assert pca_tr.reconstruct(X[:8]).shape == (8, R, D)
    assert rnd_d.reconstruct(X[:8]).shape == (8, R, D)
    assert rnd_s.reconstruct(X[:8]).shape == (8, R, D)


def test_theorem3_split_conformal_empirical_coverage():
    """Monte Carlo verification of Tier-II split-conformal coverage guarantee on exchangeable data."""
    rng = np.random.default_rng(1234)
    alpha = 0.10
    valid_rates = []
    for trial in range(40):
        # Exchangeable synthetic (cert_score, true_distortion) with heteroscedastic noise
        n_tr, n_cal, n_te = 100, 120, 200
        c_all = rng.uniform(0.05, 0.5, size=n_tr + n_cal + n_te)
        e_all = 0.4 * c_all + rng.gamma(shape=2.0, scale=0.03, size=len(c_all))
        env = calibrate_split_conformal(
            c_all[:n_tr], e_all[:n_tr],
            c_all[n_tr : n_tr + n_cal], e_all[n_tr : n_tr + n_cal],
            alpha=alpha,
        )
        res = evaluate_conformal_envelope(
            env, c_all[n_tr + n_cal :], e_all[n_tr + n_cal :], eps_bounds=(0.25, 0.35)
        )
        valid_rates.append(res["envelope_empirical_validity"])
    mean_valid = float(np.mean(valid_rates))
    # Theorem 3 guarantees E[validity] in [1 - alpha, 1 - alpha + 1/(n_cal+1)] = [0.90, 0.908]
    assert 0.885 <= mean_valid <= 0.935, f"Unexpected conformal mean validity: {mean_valid}"
    assert 0.0 < clopper_pearson_upper(0, 50, beta=0.05) < 0.08


def test_diffusion_vs_visit_variance_and_holm_bonferroni():
    # Pure diffusion-step variation should give frac_dynamics_diffusion_step == 1.0
    N, S, R, D = 10, 4, 4, 16
    base = torch.randn(N, 1, 1, D)
    diff_sig = torch.randn(N, S, 1, D)
    grid_diff_only = base + diff_sig.expand(N, S, R, D)
    vd = compute_diffusion_vs_visit_variance(grid_diff_only)
    assert abs(vd["frac_dynamics_diffusion_step"] - 1.0) < 1e-4
    assert abs(vd["frac_dynamics_recurrent_visit"]) < 1e-4

    # Pure recurrent-visit variation should give frac_dynamics_recurrent_visit == 1.0
    vis_sig = torch.randn(N, 1, R, D)
    grid_vis_only = base + vis_sig.expand(N, S, R, D)
    vv = compute_diffusion_vs_visit_variance(grid_vis_only)
    assert abs(vv["frac_dynamics_recurrent_visit"] - 1.0) < 1e-4
    assert abs(vv["frac_dynamics_diffusion_step"]) < 1e-4

    # Holm-Bonferroni monotonicity
    adj = holm_bonferroni({"h1": 0.01, "h2": 0.03, "h3": 0.20})
    assert adj["h1"] == 0.03 and adj["h2"] == 0.06 and adj["h3"] == 0.20

    st = paired_difference_stats(np.array([0.1, 0.2, 0.15, 0.12]), np.array([0.3, 0.4, 0.35, 0.32]))
    assert st["mean_diff_a_minus_b"] < 0.0 and st["frac_a_lt_b"] == 1.0
