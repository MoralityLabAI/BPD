"""Tests for PocketTl0n PTL-06 BPD causal action-control adapter and fixture."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from mechinterp.bpd.adapters.pockettl0n_action_control import (
    action_head_boundary_geometry,
    dose_response_steering_vs_sham,
    load_ptl06_action_control_fixture,
)


def test_action_head_boundary_geometry_and_dose_response() -> None:
    torch.manual_seed(2026)
    head = nn.Linear(16, 6)
    actions = ("exact_id", "reformulate", "traverse_dep", "revision", "broaden", "stop")
    h = torch.randn(4, 16)
    geom = action_head_boundary_geometry(head, h[:1], actions)
    assert geom["top1_action"] in actions
    assert geom["top1_minus_top2_margin"] >= 0.0
    assert geom["min_dist_to_any_boundary_l2"] >= 0.0
    assert set(geom["per_action_jacobian_l2"].keys()) == set(actions)

    direction = head.weight[0] - head.weight[5]
    dr = dose_response_steering_vs_sham(head, h, direction, multipliers=(0.5, 2.0, 6.0))
    assert "6.0x" in dr
    assert dr["6.0x"]["steer_flip_rate"] >= dr["0.5x"]["steer_flip_rate"]


def test_ptl06_action_control_fixture_if_present() -> None:
    fx_path = Path(__file__).resolve().parents[1] / "results" / "ptl06_bpd_action_control_fixture.json"
    if not fx_path.is_file():
        return
    fx = load_ptl06_action_control_fixture(fx_path)
    assert fx["boundary_and_head_geometry"]["n_eval_tasks"] >= 8
    assert "1.0x" in fx["factor_a_representation_interventions"]["dose_response_curves"]
