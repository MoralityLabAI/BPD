#!/usr/bin/env python3
"""Unit tests for BD-EXIT-01 (native Gimme schemas): cohorts, policy anti-triviality, leakage guards & metrics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_native.cohorts import (  # noqa: E402
    FORBIDDEN_SEED_RANGES,
    NATIVE_FAMILIES,
    SealedReserveFirewall,
    build_native_cohorts,
)
from bd_exit_native.policy import (  # noqa: E402
    MAX_VISITS,
    NUM_EXITS,
    audit_false_convergence,
    auroc_exact,
    check_nontrivial_policy,
    evaluate_fixed_depth_mixture,
    evaluate_random_exit_baseline,
    fit_l2_logistic,
    paired_root_bootstrap_and_mcnemar,
    predict_l2_logistic,
    simulate_threshold_policy,
)


def test_firewall_blocks_every_forbidden_band():
    fw = SealedReserveFirewall()
    for lo, hi, tag in FORBIDDEN_SEED_RANGES:
        with pytest.raises(ValueError, match=tag):
            fw.check_seed(lo)
        with pytest.raises(ValueError, match=tag):
            fw.check_seed(hi)
    assert fw.sealed_reads == 2 * len(FORBIDDEN_SEED_RANGES)


def test_cohorts_disjoint_balanced_and_counterfactual_valid():
    out = build_native_cohorts(roots_per_family_split={"train": 6, "cal": 4, "test": 6})
    assert out["manifest"]["firewall"]["sealed_reads"] == 0
    seen_roots = set()
    seen_hashes = set()
    for sp in ("train", "cal", "test"):
        plays = out["splits"][sp]["plays"]
        roots = out["splits"][sp]["roots"]
        assert len(plays) == len(roots) * 4
        for r in roots:
            assert r["root_id"] not in seen_roots
            seen_roots.add(r["root_id"])
            assert r["cand_A_str"] != r["cand_B_str"]
        by_id = {p["play_id"]: p for p in plays}
        for p in plays:
            assert p["prompt_sha256"] not in seen_hashes
            seen_hashes.add(p["prompt_sha256"])
            assert p["task_family"] in NATIVE_FAMILIES
            ft = by_id[p["flip_twin_id"]]
            pt = by_id[p["preserve_twin_id"]]
            assert ft["gold_cand_str"] != p["gold_cand_str"]
            assert pt["gold_cand_str"] == p["gold_cand_str"]
            # Zero label leakage in decision prefix: orig_A and flip_B share identical prefix template!
            if p["task_family"] in ("kv_recall", "kv_early_prior", "logic_dependency"):
                prefix_tail = p["decision_prefix"].split("assistant")[-1]
                ft_tail = ft["decision_prefix"].split("assistant")[-1]
                assert prefix_tail == ft_tail


def test_nontriviality_gate_rejects_all_exit_and_all_continue():
    assert not check_nontrivial_policy([0] * 100)["is_nontrivial"]
    assert not check_nontrivial_policy([0] * 98 + [3] * 2)["is_nontrivial"]
    assert not check_nontrivial_policy([7] * 100)["is_nontrivial"]
    assert not check_nontrivial_policy([7] * 98 + [4] * 2)["is_nontrivial"]
    ok = check_nontrivial_policy([1] * 20 + [3] * 40 + [7] * 40)
    assert ok["is_nontrivial"]
    assert 0.1 < ok["saved_visits_frac"] < 0.6


def test_auroc_exact_and_logistic_fit():
    y = np.array([0, 0, 1, 1])
    assert auroc_exact(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert auroc_exact(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    assert auroc_exact(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)

    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 3))
    y_bin = (X[:, 0] - 0.5 * X[:, 1] > 0.0).astype(np.int64)
    mdl = fit_l2_logistic(X, y_bin, ["f0", "f1", "f2"], reg_lambda=1.0)
    probs = predict_l2_logistic(mdl, X)
    assert auroc_exact(y_bin, probs) > 0.98


def _make_synth_plays(n_roots: int = 20, seed: int = 11):
    rng = np.random.default_rng(seed)
    plays = []
    for r in range(n_roots):
        for v in ("orig_A", "flip_B"):
            is_hard = (r % 2 == 1)
            exits = []
            for k in range(NUM_EXITS):
                if is_hard:
                    corr = 1 if k >= 5 else 0
                    pred = 1 if corr else 0
                    disp = 0.05 if k >= 1 else 0.30  # false-convergence trap: low disp even when wrong!
                    jvp_r = 0.90 if k < 5 else 0.10
                else:
                    corr = 1
                    pred = 1
                    disp = 0.05
                    jvp_r = 0.10
                exits.append({
                    "pred_c8_idx": pred,
                    "pred_c8_correct": corr,
                    "features": {
                        "disp_rel": float(disp + rng.normal(0, 0.005)),
                        "energy_kinetic": float(disp**2),
                        "energy_efficiency": 0.2 if is_hard and k < 5 else 0.9,
                        "energy_flux_curl": 0.8 if is_hard and k < 5 else 0.1,
                        "jvp_transport_resid": float(jvp_r + rng.normal(0, 0.01)),
                        "jvp_gain": 1.5 if is_hard and k < 5 else 0.5,
                        "jvp_readout_gain": 0.9 if is_hard and k < 5 else 0.05,
                        "lens_cand_margin": 1.0 if is_hard and k < 5 else 4.0,
                    },
                })
            plays.append({
                "play_id": f"R{r:02d}__{v}",
                "root_id": f"R{r:02d}",
                "task_family": "kv_early_prior" if is_hard else "kv_recall",
                "variant": v,
                "is_false_conv_stress": is_hard,
                "exits": exits,
            })
    return plays


def test_false_convergence_audit_and_comparisons():
    tr = _make_synth_plays(16, seed=1)
    te = _make_synth_plays(16, seed=2)
    # Policy confidence perfectly high on easy, low on hard until k>=5
    scores = np.array([[0.1 if (p["is_false_conv_stress"] and k < 5) else 0.9 for k in range(NUM_EXITS - 1)] for p in te])
    res_good = simulate_threshold_policy(te, scores, 0.5, probe_cost_per_exit_sparse=0.02, lens_cost_per_exit_vocab=0.01)
    assert res_good["acc"] == 1.0
    assert res_good["worst_family_regression"] == 0.0
    assert res_good["nontriviality"]["is_nontrivial"]
    assert res_good["mean_eff_visits_sparse"] < MAX_VISITS

    # Compare against fixed-depth mixture and random exits
    mix = evaluate_fixed_depth_mixture(te, res_good["mean_eff_visits_sparse"])
    rnd = evaluate_random_exit_baseline(te, res_good["mean_eff_visits_sparse"], n_seeds=20)
    assert res_good["acc"] > mix["acc"]
    assert res_good["acc"] > rnd["acc_mean"]

    # McNemar + bootstrap
    bad_scores = np.ones_like(scores)
    res_bad = simulate_threshold_policy(te, bad_scores, 0.5)
    cmp_res = paired_root_bootstrap_and_mcnemar(res_good["per_play"], res_bad["per_play"], n_boot=400)
    assert cmp_res["delta_acc_a_minus_b"] == pytest.approx(0.5)
    assert cmp_res["mcnemar_exact_p"] < 1e-4

    fc = audit_false_convergence(tr, te, scores)
    assert fc["low_disp_stationary"]["wrong_rate"] > 0.0
    assert fc["false_conv_detection_auroc_within_low_disp"]["jvp_transport_resid"] > 0.95
