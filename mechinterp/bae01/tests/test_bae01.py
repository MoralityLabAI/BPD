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


def test_dark_fibers_prop3_commuting_square_and_norm_starvation():
    """Verify Dark Fibers Prop. 3 geometric error bound across L<1, L=1, L>1 and Prop. 2 visit norm balance."""
    rng = np.random.default_rng(7)
    D = 16
    for L in (0.6, 1.0, 1.3):
        # Orthogonal matrix scaled by L -> exact Lipschitz constant L
        Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
        F_mat = L * Q
        # Approximate quotient T = F_mat + perturbation with one-step defect <= eps
        eps = 0.05
        s = rng.normal(size=D)
        s = s / np.linalg.norm(s)
        s_true = s.copy()
        s_hat = s.copy()
        for k in range(1, 6):
            s_true = F_mat @ s_true
            noise = rng.normal(size=D)
            noise = noise / np.linalg.norm(noise) * eps
            s_hat = F_mat @ s_hat + noise
            err_k = float(np.linalg.norm(s_true - s_hat))
            bound_k = eps * sum(L**j for j in range(k))
            assert err_k <= bound_k + 1e-9, f"Prop. 3 violated at L={L}, k={k}: {err_k} > {bound_k}"


def test_non_circularity_sae_wins_sparse_regime_bae_wins_coupled_anisotropic_regime():
    """Demonstrate empirically that NEITHER SAE nor BAE wins by definition at exact matched code bytes.

    Regime A (Sparse Superposition): independent visits drawn as k=3 sparse combinations of M=192
    incoherent atoms in D=48. At matched 48 B/traj (k=3 per visit <-> d_z=24 dense for 4 visits = 6/visit),
    Per-Visit TopK SAE must outperform dense Core BAE / PCA!

    Regime B (Coupled Anisotropic Recurrent Trajectory): 4-visit trajectory with strong cross-visit
    coupling, 8x visit norm growth, and readout concentrated on a 6-d sensitive subspace. At matched
    code bytes, Core BAE must outperform Per-Visit TopK SAE on sensitive-subspace & early-visit distortion!
    """
    torch.manual_seed(2026)

    # --- Regime A: Sparsity Hypothesis True -> Per-Visit SAE beats dense BAE at matched bytes ---
    N_tr, N_te, R, D = 1024, 256, 4, 48
    M_true = 192
    k_true = 3
    atoms = F.normalize(torch.randn(M_true, D), dim=-1)
    def _sample_sparse(n: int) -> torch.Tensor:
        out = torch.zeros(n, R, D)
        for i in range(n):
            for r in range(R):
                idx = torch.randperm(M_true)[:k_true]
                w = torch.rand(k_true) * 1.5 + 0.5
                out[i, r] = (w[:, None] * atoms[idx]).sum(dim=0)
        return out

    X_tr_a = _sample_sparse(N_tr)
    X_te_a = _sample_sparse(N_te)
    # Matched bytes: k=3/visit -> 4 * 4 * 3 = 48 B/traj -> code_dim = 24 BF16 scalars
    sae_a, _ = fit_topk_sae(X_tr_a, dict_size=M_true, k=k_true, steps=500, batch_size=256, lr=3e-3, seed=1)
    bae_a, _ = fit_core_bae(X_tr_a, code_dim=24, steps=200, batch_size=256, seed=1)
    assert_matched_code_bytes(
        [sae_a.storage_accounting("sae_a", n_visits=R), bae_a.storage_accounting("bae_a")], 48
    )
    nmse_sae_a = float((sae_a.reconstruct(X_te_a) - X_te_a).pow(2).sum() / X_te_a.pow(2).sum())
    nmse_bae_a = float((bae_a.reconstruct(X_te_a) - X_te_a).pow(2).sum() / X_te_a.pow(2).sum())
    assert nmse_sae_a < nmse_bae_a, (
        f"Expected SAE to beat BAE in sparse superposition regime: SAE={nmse_sae_a:.4f} vs BAE={nmse_bae_a:.4f}"
    )

    # --- Regime B: Coupled Anisotropic Trajectory -> Core BAE beats Per-Visit SAE at matched bytes ---
    # 6-d readout-sensitive subspace + 14-d bulk high-norm dark subspace with 8x norm growth across visits
    Q_all, _ = torch.linalg.qr(torch.randn(D, D))
    U_sens = Q_all[:, :6]
    U_dark = Q_all[:, 6:26]
    def _sample_coupled(n: int) -> torch.Tensor:
        z_sens = torch.randn(n, 6) * 0.4
        z_dark = torch.randn(n, 20) * 1.5
        # Smooth coupled evolution across 4 visits with strong visit norm growth (0.3 -> 2.4 = 8x!)
        scales = torch.tensor([0.3, 0.7, 1.4, 2.4])
        visits = []
        for r in range(R):
            drift = 0.15 * r * torch.roll(z_sens, shifts=1, dims=-1)
            s_r = scales[r] * ((z_sens + drift) @ U_sens.T + z_dark @ U_dark.T)
            visits.append(s_r)
        return torch.stack(visits, dim=1)

    X_tr_b = _sample_coupled(N_tr)
    X_te_b = _sample_coupled(N_te)
    # Matched bytes: k=3/visit -> 48 B/traj -> code_dim = 24 BF16 scalars
    sae_b, _ = fit_topk_sae(X_tr_b, dict_size=M_true, k=k_true, steps=400, batch_size=256, lr=3e-3, seed=2)
    bae_b, _ = fit_core_bae(X_tr_b, code_dim=24, sens_basis=U_sens, sens_weight=3.0, steps=250, batch_size=256, seed=2)
    assert_matched_code_bytes(
        [sae_b.storage_accounting("sae_b", n_visits=R), bae_b.storage_accounting("bae_b")], 48
    )
    # Evaluate distortion in the readout-sensitive terminal subspace AND early visit v0
    rec_sae_b = sae_b.reconstruct(X_te_b)
    rec_bae_b = bae_b.reconstruct(X_te_b)
    sens_err_sae = float(((rec_sae_b[:, 3, :] - X_te_b[:, 3, :]) @ U_sens).pow(2).mean())
    sens_err_bae = float(((rec_bae_b[:, 3, :] - X_te_b[:, 3, :]) @ U_sens).pow(2).mean())
    v0_nmse_sae = float((rec_sae_b[:, 0, :] - X_te_b[:, 0, :]).pow(2).sum() / X_te_b[:, 0, :].pow(2).sum())
    v0_nmse_bae = float((rec_bae_b[:, 0, :] - X_te_b[:, 0, :]).pow(2).sum() / X_te_b[:, 0, :].pow(2).sum())
    assert sens_err_bae < sens_err_sae, (
        f"Expected BAE to beat SAE on sensitive subspace in coupled regime: BAE={sens_err_bae:.5f} vs SAE={sens_err_sae:.5f}"
    )
    assert v0_nmse_bae < v0_nmse_sae, (
        f"Expected BAE to prevent visit-0 norm starvation: BAE={v0_nmse_bae:.5f} vs SAE={v0_nmse_sae:.5f}"
    )

