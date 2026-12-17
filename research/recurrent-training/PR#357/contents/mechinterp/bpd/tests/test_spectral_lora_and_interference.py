"""Offline deterministic unit tests for spectral_lora and student_interference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mechinterp.bpd.spectral_lora import (
    SafetensorsReader,
    build_spectral_atlas,
    compare_effective_updates,
    compare_update_directions_three_way,
    factors_to_stacked_2d,
    gram_svd_factors,
    per_expert_frobenius_norms,
    synthesize_intervened_adapter,
    write_safetensors,
)
from mechinterp.bpd.student_interference import (
    compute_student_flops,
    generate_dual_capability_dataset,
    run_bpd_interference_and_density_study,
)


def _make_synthetic_peft(dir_path: Path, seed: int, *, r: int = 8, alpha: int = 32) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    tensors: dict[str, np.ndarray] = {}
    for layer in range(3):
        # 2D attention projection
        tensors[f"language_model.layers.{layer}.attn.wq_du.lora_A.weight"] = (rng.standard_normal((r, 32)) * 0.05).astype(np.float32)
        tensors[f"language_model.layers.{layer}.attn.wq_du.lora_B.weight"] = (rng.standard_normal((48, r)) * 0.02).astype(np.float32)
        # 3D fused SwiGLU (w1, w3) with bit-identical shared lora_A across E=4 experts!
        a13 = (rng.standard_normal((1, r, 32)) * 0.05).astype(np.float32)
        tensors[f"language_model.layers.{layer}.mlp.experts.w1.lora_A.weight"] = a13.copy()
        tensors[f"language_model.layers.{layer}.mlp.experts.w1.lora_B.weight"] = (rng.standard_normal((4, 24, r)) * 0.02).astype(np.float32)
        tensors[f"language_model.layers.{layer}.mlp.experts.w3.lora_A.weight"] = a13.copy()
        tensors[f"language_model.layers.{layer}.mlp.experts.w3.lora_B.weight"] = (rng.standard_normal((4, 24, r)) * 0.02).astype(np.float32)
        # 3D MoE w2 with per-expert lora_A and shared lora_B
        tensors[f"language_model.layers.{layer}.mlp.experts.w2.lora_A.weight"] = (rng.standard_normal((4, r, 24)) * 0.05).astype(np.float32)
        tensors[f"language_model.layers.{layer}.mlp.experts.w2.lora_B.weight"] = (rng.standard_normal((1, 32, r)) * 0.02).astype(np.float32)
    dir_path.mkdir(parents=True, exist_ok=True)
    st_p = dir_path / "adapter_model.safetensors"
    cfg_p = dir_path / "adapter_config.json"
    write_safetensors(st_p, tensors)
    cfg_p.write_text(json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": alpha, "use_rslora": False}), encoding="utf-8")
    return st_p, cfg_p


def test_spectral_lora_gauge_invariance_and_exact_svd() -> None:
    rng = np.random.default_rng(7)
    a1 = (rng.standard_normal((4, 8, 24)) * 0.1).astype(np.float32)
    b1 = (rng.standard_normal((1, 32, 8)) * 0.1).astype(np.float32)
    # Apply arbitrary invertible GL(8) gauge transform G: A' = G A, B' = B G^{-1}
    g = rng.standard_normal((8, 8)) + 3.0 * np.eye(8)
    g_inv = np.linalg.inv(g)
    a1_g = np.einsum("ij,ejd->eid", g, a1.astype(np.float64)).astype(np.float32)
    b1_g = np.einsum("edj,ji->edi", b1.astype(np.float64), g_inv).astype(np.float32)

    comp = compare_effective_updates(a1, b1, 4.0, a1_g, b1_g, 4.0)
    assert abs(comp["weight_cosine"] - 1.0) < 1e-5
    assert comp["delta_frobenius"] < 1e-4
    assert comp["left_principal_angles"]["mean_deg"] < 0.05
    assert comp["right_principal_angles"]["mean_deg"] < 0.05

    # Verify per-expert Frobenius norms match explicit dense reconstruction
    enorms = per_expert_frobenius_norms(a1, b1, 4.0)
    assert enorms is not None and enorms.shape == (4,)
    for e in range(4):
        dense = 4.0 * (b1[0].astype(np.float64) @ a1[e].astype(np.float64))
        assert abs(enorms[e] - np.linalg.norm(dense)) < 1e-5

    # Verify Gram SVD singular values match dense stacked SVD
    b2d, a2d, _ = factors_to_stacked_2d(a1, b1)
    _, sv_g, _ = gram_svd_factors(b2d, a2d, 4.0)
    sv_dense = np.linalg.svd(4.0 * (b2d @ a2d), compute_uv=False)[: len(sv_g)]
    assert np.allclose(sv_g, sv_dense, atol=1e-5)


def test_spectral_atlas_and_fused_w13_monomial_surgery(tmp_path: Path) -> None:
    s0 = _make_synthetic_peft(tmp_path / "a0", 11)
    s1 = _make_synthetic_peft(tmp_path / "a1", 22)
    s2 = _make_synthetic_peft(tmp_path / "a2", 33)

    atlas = build_spectral_atlas(
        {"a0": s0, "a1": s1, "a2": s2},
        pairs=[("a0", "a1"), ("a1", "a2")],
        triples=[("a0", "a1", "a2")],
    )
    assert atlas["matched_modules"] == 12
    assert "a0__to__a1__to__a2" in atlas["three_way_interference"]

    # Check three-way helper directly
    rd0, rd1, rd2 = SafetensorsReader(s0[0]), SafetensorsReader(s1[0]), SafetensorsReader(s2[0])
    p = "language_model.layers.0.attn.wq_du"
    tw = compare_update_directions_three_way(
        rd0.read_tensor(p + ".lora_A.weight"),
        rd0.read_tensor(p + ".lora_B.weight"),
        4.0,
        rd1.read_tensor(p + ".lora_A.weight"),
        rd1.read_tensor(p + ".lora_B.weight"),
        4.0,
        rd2.read_tensor(p + ".lora_A.weight"),
        rd2.read_tensor(p + ".lora_B.weight"),
        4.0,
    )
    assert -1.0 <= tw["step_cosine_cap_vs_rec"] <= 1.0

    # Verify every surgery mode preserves bit-exact w1.lora_A == w3.lora_A!
    for idx, interv in enumerate(
        (
            {"kind": "factor_interp", "lam": 0.5},
            {"kind": "layer_band_restore", "layers": [0]},
            {"kind": "component_restore", "group": "attn"},
            {"kind": "slot_drop_top_k", "drop_top_k": 1},
            {"kind": "slot_orth_protect"},
            {"kind": "slot_random_orth_ctrl", "layers": [2], "seed": 99},
            {"kind": "slot_rank_prune", "keep_rank": 2},
            {"kind": "global_interp", "lam": 0.5},
        )
    ):
        out_d = tmp_path / f"surg_{idx}"
        cert = synthesize_intervened_adapter(
            v4_safetensors=s1[0],
            v4_config=s1[1],
            v42_safetensors=s2[0],
            v42_config=s2[1],
            out_dir=out_d,
            intervention=interv,
            out_rank=8,
            out_alpha=32,
        )
        assert cert["matched_modules"] == 12
        rd_o = SafetensorsReader(out_d / "adapter_model.safetensors")
        for ly in range(3):
            aw1 = rd_o.read_tensor(f"language_model.layers.{ly}.mlp.experts.w1.lora_A.weight")
            aw3 = rd_o.read_tensor(f"language_model.layers.{ly}.mlp.experts.w3.lora_A.weight")
            assert np.array_equal(aw1, aw3), f"w1/w3 lora_A diverged for {interv['kind']} layer {ly}"


def test_student_dataset_and_flops_offline() -> None:
    ds = generate_dual_capability_dataset(n_reason_train=64, n_recov_train=64, n_eval_per_task=32, seed=7)
    assert ds["reason_train"]["x"].shape == (64, 24)
    assert ds["recov_eval"]["x"].shape == (32, 24)
    fl = compute_student_flops(d_model=64, d_ff=128, n_loops=6, lora_rank=8)
    assert fl["total_forward_flops"] > 0


def test_bpd_student_interference_and_density_smoke() -> None:
    pytest.importorskip("torch")
    res = run_bpd_interference_and_density_study(device="cpu", smoke=True)
    assert res["schema"] == "bpd-student-interference-density-v1"
    assert len(res["phase4_interference_strategies"]) == 5
    assert len(res["phase4_visit_trajectory_profile"]) == 6
    assert len(res["phase4_six_arm_causal_patching"]) == 6
    for rec in res["phase4_six_arm_causal_patching"]:
        assert rec["bpd_mechanism_verified"] is False
        assert set(rec["arms"]) == {
            "untouched",
            "sham",
            "donor_causal_patch",
            "orthogonal_random_control",
            "off_manifold_control",
            "matched_irrelevant_state_patch",
        }
    assert len(res["phase5_rank_sweep_T6"]) == 2
    assert len(res["phase5_depth_sweep_r8"]) == 2
