"""Tests for PocketTl0n PTL-05 Dual-Loop BPD adapter and mechanistic fixture."""

from __future__ import annotations

from pathlib import Path

import torch

from mechinterp.bpd.adapters.pockettl0n_dual_loop import (
    D_DISC_OBS,
    DualLoopOuterGRU,
    PocketTl0nDualLoopBPDAdapter,
    load_ptl05_dual_loop_fixture,
    make_dose_matched_orthogonal_sham,
)


def test_dual_loop_adapter_rollout_projector_jacobian_and_sham() -> None:
    torch.manual_seed(11)
    model = DualLoopOuterGRU(d_in=D_DISC_OBS, d_hid=32)
    adapter = PocketTl0nDualLoopBPDAdapter(model)

    obs = torch.randn(2, 3, D_DISC_OBS)
    out = adapter.rollout_outer(obs)
    assert len(out["logits"]) == 3
    assert len(out["boundary_states"]) == 3
    assert len(out["visible_states"]) == 3
    assert out["logits"][0].shape == (2, 6)

    # Idempotent visible projector check
    h0 = out["boundary_states"][0]
    v0 = adapter.project_visible_state(h0)
    v0_again = adapter.project_visible_state(v0)
    assert torch.allclose(v0, v0_again, atol=1e-5)

    # Exact Jacobian spectrum
    jac = adapter.outer_jacobian_spectrum(obs[:1, 0, :], model.init_state(1))
    assert jac["sigma_max"] >= jac["sigma_min"] >= 0.0
    assert jac["effective_rank"] >= 1.0

    # Dose-matched orthogonal sham
    delta = out["boundary_states"][1][:1] - out["boundary_states"][0][:1]
    sham = make_dose_matched_orthogonal_sham(delta, seed=99)
    assert abs(float(sham.norm().item()) - float(delta.norm().item())) < 1e-4
    assert abs(float((sham.flatten() @ delta.flatten()).item())) < 1e-4


def test_ptl05_dual_loop_fixture_validates() -> None:
    fixture_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "ptl05_dual_loop_mechinterp_fixture.json"
    )
    if not fixture_path.is_file():
        return
    fx = load_ptl05_dual_loop_fixture(fixture_path)
    assert fx["n_eval_pairs"] >= 1
    assert "outer_discovery_gru" in fx["finite_time_jacobians"]
    assert "inner_selection_gru" in fx["finite_time_jacobians"]
    assert "hidden_state_probe_eval_acc" in fx["probe_leakage_and_shortcut_audit"]
