#!/usr/bin/env python3
"""Offline CPU Unit Tests for BAE-05-NANBEIGE WP1 Lock, Conformal Geometry & Harness."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from checkpoint_and_lsa_lock import (
    CANONICAL_CHECKPOINT_FILES,
    LOCKED_INTERVENTION_SITES,
    NANBEIGE_ARCH,
    build_nanbeige_visit_mapping,
    default_astra_prediction_slot,
    validate_astra_prediction_gate,
    verify_checkpoint_directory,
)
from codecs_and_observers import (
    ConformalBAEExperimental,
    DenseTrajBAE,
    FlatPositron,
    LoopedBiBAE,
    LoopedForwardBAE,
    TopKSAE,
    TopKSAEVJPHead,
    budget_layout_nanbeige,
    count_params,
    observer_flops_and_params,
    output_confidence_controls_np,
    pack_dense_fp16,
    pack_sparse_u16_fp16,
    unpack_dense_fp16,
    unpack_sparse_u16_fp16,
)
from geometry_and_conformal import (
    astra_defect_ablation_predict,
    astra_describe_trajectory,
    astra_ordinal_predict,
    astra_polar_metric,
    empirical_transition_jacobian_conformal,
    jacobian_conformal_metrics,
    predict_observer_regime,
    rmsnorm_jacobian_conformal,
)
from nanbeige_bf16_harness import run_cpu_dry_run_harness
from stagecraft_roots import generate_bae05_stagecraft_cohort


def test_visit_mapping_and_lsa_structure() -> None:
    visits = build_nanbeige_visit_mapping()
    assert len(visits) == 44
    assert NANBEIGE_ARCH["num_hidden_layers_physical"] == 22
    assert NANBEIGE_ARCH["num_loops"] == 2
    assert NANBEIGE_ARCH["skip_loop_final_norm"] is False
    # Loop 0 ends at v=21 (phys 21, post-RMSNorm); Loop 1 ends at v=43 (phys 21, post-RMSNorm)
    assert visits[10]["loop_idx"] == 0 and visits[10]["phys_layer"] == 10 and visits[10]["is_half_stack_mid"]
    assert visits[21]["loop_idx"] == 0 and visits[21]["phys_layer"] == 21 and visits[21]["post_layer_inter_loop_rmsnorm"]
    assert visits[32]["loop_idx"] == 1 and visits[32]["phys_layer"] == 10 and visits[32]["is_half_stack_mid"]
    assert visits[43]["loop_idx"] == 1 and visits[43]["phys_layer"] == 21 and visits[43]["post_layer_inter_loop_rmsnorm"]
    slots = LOCKED_INTERVENTION_SITES["primary_2pass_aligned_trajectory"]["slots"]
    assert [s["visit_idx"] for s in slots] == [10, 21, 32, 43]


def test_astra_gate_fail_closed_and_c_bae_gating(tmp_path: Path) -> None:
    slot_p = tmp_path / "ASTRA_SLOT.json"
    # Default slot MUST block prospective Nanbeige runs
    slot_p.write_text(json.dumps(default_astra_prediction_slot()), encoding="utf-8")
    passed, info = validate_astra_prediction_gate(slot_p)
    assert passed is False
    assert info["c_bae_enabled"] is False

    # C-BAE MUST refuse activation when astra_qualified=False
    with pytest.raises(RuntimeError):
        ConformalBAEExperimental(n_visits=4, d_unit=64, budget_bytes=256, astra_qualified=False)

    # Once properly frozen with valid 64-char SHA-256 and predictions, gate passes
    frozen = default_astra_prediction_slot()
    frozen["status"] = "FROZEN_AND_VERIFIED"
    frozen["prospective_nanbeige_authorized"] = True
    frozen["locked_before_nanbeige_prospective_run"] = True
    frozen["source_commit_or_uri"] = "commit:deadbeef"
    frozen["prediction_sha256"] = "a" * 64
    pred = frozen["astra_conformal_distortion_prediction"]
    pred["predicted_nanbeige_conformal_regime"] = "MODERATE_ANISOTROPY"
    pred["predicted_fixed_byte_recon_winner"] = "DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA"
    pred["predicted_counterfactual_swap_winner"] = "WEIGHT_TIED_LOOPED_BIBAE"
    pred["quantitative_falsification_criterion"] = "conformal_log_std in [0.25, 0.90]"
    slot_p.write_text(json.dumps(frozen), encoding="utf-8")
    passed2, info2 = validate_astra_prediction_gate(slot_p)
    assert passed2 is True
    # C-BAE still disabled unless derivation_qualified == True!
    assert info2["c_bae_enabled"] is False

    frozen["c_bae_experimental_arm_qualification"].update(
        {"derivation_provided": True, "derivation_qualified": True, "c_bae_arm_enabled": True}
    )
    slot_p.write_text(json.dumps(frozen), encoding="utf-8")
    passed3, info3 = validate_astra_prediction_gate(slot_p)
    assert passed3 is True and info3["c_bae_enabled"] is True

    # Test Astra exact C-BAE and SCT-BAE bit-exact 256B / 512B codecs & Woodbury closed-form fit!
    rng = np.random.default_rng(11)
    H_syn = rng.normal(size=(40, 4, 64))
    G_syn = rng.normal(size=(40, 4, 64))
    for b_sz in (256, 512):
        cbae = ConformalBAEExperimental(n_visits=4, d_unit=64, budget_bytes=b_sz, astra_qualified=True, sct_mode=False)
        fit_info = cbae.fit_closed_form(H_syn, G_syn)
        assert fit_info["wire_bytes_exact"] == b_sz
        pkts, x_hat = cbae.encode_decode_packets(H_syn[:6])
        assert all(len(p) == b_sz for p in pkts)
        assert x_hat.shape == (6, 4, 64) and np.all(np.isfinite(x_hat))
        sct = ConformalBAEExperimental(n_visits=4, d_unit=64, budget_bytes=b_sz, sct_mode=True)
        sct.fit_closed_form(H_syn, G_syn)
        pkts_s, x_hat_s = sct.encode_decode_packets(H_syn[:6])
        assert all(len(p) == b_sz for p in pkts_s) and x_hat_s.shape == (6, 4, 64)


def test_checkpoint_verifier_fail_closed(tmp_path: Path) -> None:
    # Empty directory fails closed
    res = verify_checkpoint_directory(tmp_path, verify_weight_shards=False)
    assert res["all_files_verified"] is False
    assert len(res["mismatches"]) == len([k for k in CANONICAL_CHECKPOINT_FILES if not k.endswith(".safetensors")])


def test_stagecraft_4way_disjointness_rewrites_and_readout_blind() -> None:
    cohort = generate_bae05_stagecraft_cohort()
    m = cohort["manifest"]
    assert m["seed_band"] == [990001, 990160]
    assert m["total_independent_roots"] == 160
    assert m["splits"]["confirmation"]["sealed"] is True
    assert m["splits"]["confirmation"]["evaluated"] is False
    # Check strictly disjoint from BAE-04 [980001..980102] and earlier seed bands
    assert m["seed_band"][0] > 980102

    # Readout-blind calibration contains ZERO gold labels
    for item in cohort["calibration_readout_blind"]:
        assert set(item.keys()) == {"root_id", "seed", "split", "regime", "prompts", "prompt_sha256s"}
        assert set(item["prompts"].keys()) == {"orig_true", "orig_false", "rew_true", "rew_false"}

    # Every root has distinct original vs rewrite prompts with identical truth values + decoy specificity probe
    for sp, roots in cohort["splits"].items():
        for r in roots:
            pl = r["plays"]
            assert pl["orig_true"]["gt_label"] == 1 and pl["rew_true"]["gt_label"] == 1
            assert pl["orig_false"]["gt_label"] == 0 and pl["rew_false"]["gt_label"] == 0
            assert pl["orig_true"]["prompt"] != pl["rew_true"]["prompt"]
            assert pl["orig_true"]["prompt"].endswith("Answer:\n")
            assert pl["rew_true"]["prompt"].endswith("Answer:\n")
            assert pl["decoy_probe"]["is_specificity_decoy"] is True and pl["decoy_probe"]["gt_label"] == 1


def test_wire_byte_codecs_and_exact_param_parity() -> None:
    rng = np.random.default_rng(7)
    for b in (256, 512):
        lay = budget_layout_nanbeige(b)
        assert lay["exact_dense_bytes"] == b
        assert lay["exact_sparse_bytes"] == b
        z = rng.normal(size=lay["k_dense_traj"]).astype(np.float32)
        raw_d = pack_dense_fp16(z, b)
        assert len(raw_d) == b
        z_rt = unpack_dense_fp16(raw_d, lay["k_dense_traj"])
        assert np.allclose(z_rt, z.astype(np.float16).astype(np.float32))

        idx = rng.integers(0, 8192, size=lay["k_sparse_total"])
        slots = np.repeat(np.arange(4), lay["k_sparse_per_visit"])
        vals = rng.uniform(0.1, 3.0, size=lay["k_sparse_total"]).astype(np.float32)
        raw_s = pack_sparse_u16_fp16(idx, vals, b, slot_ids=slots)
        assert len(raw_s) == b
        s_rt, i_rt, v_rt = unpack_sparse_u16_fp16(raw_s)
        assert np.array_equal(s_rt, slots) and np.array_equal(i_rt, idx)
        assert np.allclose(v_rt, vals.astype(np.float16).astype(np.float32))

    # Verify analytic parameter formulas match actual PyTorch nn.Module count_params()!
    d_unit = 64
    d_pass = 128
    d_traj = 256
    assert count_params(LoopedBiBAE(d_pass, 16)) == observer_flops_and_params(
        "looped_bibae", d_unit=d_unit, k_dense=32
    )["params"]
    assert count_params(LoopedForwardBAE(d_pass, 16)) == observer_flops_and_params(
        "bae_looped_fwd_only", d_unit=d_unit, k_dense=32
    )["params"]
    assert count_params(FlatPositron(d_traj, 32)) == observer_flops_and_params(
        "positron_flat_lin", d_unit=d_unit, k_dense=32
    )["params"]
    assert count_params(DenseTrajBAE(d_traj, 32)) == observer_flops_and_params(
        "bae_dense", d_unit=d_unit, k_dense=32
    )["params"]
    assert count_params(TopKSAE(d_unit, 128, 8)) == observer_flops_and_params(
        "sae_shared_visit", d_unit=d_unit, m_atoms=128, k_sparse=32
    )["params"]
    assert count_params(TopKSAEVJPHead(d_unit, 128, 8, r_vjp=12)) == observer_flops_and_params(
        "sae_topk_vjp_head", d_unit=d_unit, m_atoms=128, k_sparse=32, r_vjp=12
    )["params"]


def test_rotation_strictly_distinct_from_anisotropy_conformal_distortion() -> None:
    rng = np.random.default_rng(123)
    r = 16
    # Build pure 60-degree block-diagonal rotation Q in SO(16)
    theta = math.radians(60.0)
    Q_rot = np.zeros((r, r), dtype=np.float64)
    for i in range(0, r, 2):
        Q_rot[i : i + 2, i : i + 2] = [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]

    # 1. Pure rotation Q: large rotation angle (~60 deg), ZERO conformal distortion!
    m_rot = jacobian_conformal_metrics(Q_rot)
    assert abs(m_rot["rot_mean_angle_deg"] - 60.0) < 1e-3
    assert m_rot["conformal_log_std"] < 1e-6
    assert abs(m_rot["conformal_cond_full"] - 1.0) < 1e-6
    assert abs(m_rot["conformal_ag_ratio"] - 1.0) < 1e-6
    assert abs(m_rot["isotropic_scale"] - 1.0) < 1e-6

    # 2. Pure conformal map c * Q (c = 2.5): large rotation, scale=2.5, STILL ZERO conformal distortion!
    m_conf = jacobian_conformal_metrics(2.5 * Q_rot)
    assert abs(m_conf["rot_mean_angle_deg"] - 60.0) < 1e-3
    assert abs(m_conf["isotropic_scale"] - 2.5) < 1e-5
    assert m_conf["conformal_log_std"] < 1e-6
    assert abs(m_conf["conformal_cond_full"] - 1.0) < 1e-6

    # 3. Pure anisotropic stretch S = diag(sigmas): ZERO rotation, HIGH conformal distortion!
    sigmas = np.geomspace(4.0, 0.25, r)
    S_aniso = np.diag(sigmas)
    m_aniso = jacobian_conformal_metrics(S_aniso)
    assert m_aniso["rot_mean_angle_deg"] < 1e-6
    assert m_aniso["rot_procrustes_dist"] < 1e-6
    assert abs(m_aniso["conformal_cond_full"] - 16.0) < 1e-3
    assert m_aniso["conformal_log_std"] > 0.7

    # 4. Exact invariance of conformal distortion under arbitrary scale c and rotations U, V!
    U_rnd, _ = np.linalg.qr(rng.normal(size=(r, r)))
    V_rnd, _ = np.linalg.qr(rng.normal(size=(r, r)))
    m_mix = jacobian_conformal_metrics(3.7 * (U_rnd @ S_aniso @ V_rnd.T))
    assert abs(m_mix["conformal_log_std"] - m_aniso["conformal_log_std"]) < 1e-5
    assert abs(m_mix["conformal_cond_full"] - m_aniso["conformal_cond_full"]) < 1e-3
    assert abs(m_mix["conformal_ag_ratio"] - m_aniso["conformal_ag_ratio"]) < 1e-5

    # 5. Inter-loop RMSNorm analytic Jacobian detects rank-1 projective contraction & weight anisotropy
    h = rng.normal(size=32)
    w = np.linspace(0.5, 2.0, 32)
    rn = rmsnorm_jacobian_conformal(h, w)
    assert abs(rn["rmsnorm_weight_max_over_min"] - 4.0) < 1e-3
    assert rn["conformal_cond_full"] > 1e5  # rank-1 radial nullspace!

    # 6. Astra exact whitened polar metric + rank-loss separation + ordinal rule
    ap_rot = astra_polar_metric(2.5 * Q_rot)
    assert ap_rot["rank"] == r and ap_rot["rank_loss"] == 0
    assert abs(ap_rot["astra_scale_s"] - 2.5) < 1e-5
    assert ap_rot["astra_conformal_defect_delta"] < 1e-6
    assert abs(ap_rot["whitened_rot_mean_angle_deg"] - 60.0) < 1e-3
    # Rank-deficient matrix MUST report rank_loss > 0 and force UNKNOWN in Astra's ordinal policy
    J_rank_loss = S_aniso.copy()
    J_rank_loss[-1, -1] = 0.0
    ap_loss = astra_polar_metric(J_rank_loss)
    assert ap_loss["rank"] == r - 1 and ap_loss["rank_loss"] == 1
    H_t = rng.normal(size=(48, 4, 32))
    g_a = astra_describe_trajectory(H_t, 256)
    assert 0.0 <= g_a["reuse_U"] <= 1.0
    assert astra_ordinal_predict(g_a, 256, defect=0.1, loss=0.0625) == ["UNKNOWN"]
    assert astra_defect_ablation_predict(g_a, 256)[0] in ("SAE", "SCT", "Dense", "PCA", "C", "Bi")


def test_selector_backtest_and_cpu_dry_run_harness(tmp_path: Path) -> None:
    # Back-test selector separates Basil (sparse) from Qwen/Inky (dense coupled)
    assert predict_observer_regime(kurt_ctrD=750.0, trajectory_redundancy=3.56)["predicted_fixed_byte_recon_winner"] == "SPARSE_PER_VISIT_SAE"
    assert predict_observer_regime(kurt_ctrD=1.2, trajectory_redundancy=4.1)["predicted_fixed_byte_recon_winner"] == "DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA"

    # Separate GAUGE-05 output confidence controls compute cleanly
    logits = np.array([[4.0, 1.0, -2.0], [0.5, 0.2, -1.0], [-2.0, 3.0, -1.0]])
    cc = output_confidence_controls_np(logits, gt_correct=np.array([1, 0, 1]))
    assert "conf_margin_top12_mean" in cc and "auroc_conf_margin_top12" in cc

    # Full end-to-end CPU dry-run qualification
    rec = run_cpu_dry_run_harness(tmp_path / "dry_run.json")
    assert rec["prospective_nanbeige_opened"] is False
    assert rec["base_weight_updates"] == 0
    assert rec["weights_bit_identical"] is True
    assert rec["identity_splice_max_logit_diff"] == 0.0
    assert rec["vjp_fd_parity_passed"] is True
    assert rec["test_time_backward_used_in_wp4"] is False
    assert rec["gpu_vram_mib"] == 0
    # LoopedBiBAE beats shuffled null on synthetic counterfactual swap recovery
    bibae_rec = rec["synthetic_wp4_live_verification"]["arms"]["looped_bibae"]["swap_k4_margin_recovery_mean"]
    shuf_rec = rec["synthetic_wp4_live_verification"]["arms"]["ctrl_shuffled_pass"]["swap_k4_margin_recovery_mean"]
    assert bibae_rec > shuf_rec + 0.3
