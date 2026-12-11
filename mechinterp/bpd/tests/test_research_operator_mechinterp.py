"""Deterministic offline unit tests for Phase 5 BPD research-operator mechinterp module."""

from __future__ import annotations

from pathlib import Path

import torch

from mechinterp.bpd.research_operator_mechinterp import (
    SEQ_LEN,
    LoopedResearchOperatorStudent,
    _run_phase5b_seed_patching,
    _train_single_strategy,
    estimate_student_flops,
    generate_research_operator_dataset,
    run_visit_geometry_and_multivisit_patching,
)


def test_research_operator_dataset_and_student_forward_shapes() -> None:
    ds = generate_research_operator_dataset(seed=7, n_per_task=32)
    assert ds.x_reason.shape == (32, SEQ_LEN)
    assert ds.y_revise.shape == (32,)
    model = LoopedResearchOperatorStudent(d_model=32, n_heads=4, rank=4, n_loops=4)
    logits, visits = model.forward_with_visits(ds.x_reason[:8])
    assert logits.shape == (8, 8)
    assert len(visits) == 4
    assert visits[0].shape == (8, 32)
    assert estimate_student_flops(64, 8, 6) > estimate_student_flops(64, 8, 2)


def test_trajectory_protection_and_six_arm_patching_contract(tmp_path: Path) -> None:
    train_ds = generate_research_operator_dataset(seed=11, n_per_task=64)
    eval_ds = generate_research_operator_dataset(seed=19, n_per_task=48)
    dev = torch.device("cpu")
    rec = _train_single_strategy(
        strategy="recurrent_trajectory_protection",
        seed=101,
        d_model=32,
        rank=4,
        n_loops=4,
        train_ds=train_ds,
        eval_ds=eval_ds,
        device=dev,
        stage1_steps=20,
        stage2_steps=20,
    )
    assert 0.0 <= rec["joint_mean_acc"] <= 1.0
    assert len(rec["visit_state_stability_cosine"]) == 4
    patch = run_visit_geometry_and_multivisit_patching(rec["model"], eval_ds, dev)
    assert len(patch["visit_geometry"]) == 4
    assert set(patch["multi_visit_trajectory_patching"]["arms"]) == {
        "clean_unpatched",
        "donor_causal_patch",
        "matched_irrelevant_state",
        "orthogonal_random_control",
        "off_manifold_random_control",
        "within_manifold_wrong_direction",
    }


def test_phase5b_dose_and_subspace_sweep_contract() -> None:
    res = _run_phase5b_seed_patching((101, 32, 4, 4, 11, 19))
    assert res["seed"] == 101
    assert set(res["sweep"]) == {"raw_donor", "task_a_orthogonal_projected"}
    for variant in ("raw_donor", "task_a_orthogonal_projected"):
        for key in ("scale_0.15", "scale_0.25", "scale_0.35"):
            entry = res["sweep"][variant][key]
            assert "strict_gate_verified" in entry
            assert "donor_causal_patch" in entry["arms"]
            assert "orthogonal_random_control" in entry["arms"]
            assert "matched_irrelevant_state" in entry["arms"]
