"""Unit tests for BPD adapter connecting PocketTl0n PTL-04B recurrent evidence selector."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from mechinterp.bpd.adapters import (
    PocketTl0nRecurrentSelector,
    PocketTl0nSelectorBPDAdapter,
    build_mini_pockettl0n_selector,
    default_pockettl0n_c_per_module,
    load_ptl04b_mechinterp_fixture,
)
from mechinterp.bpd.adapters.pockettl0n_selector import D_CAND_OBS, D_GAP_OBS, D_QUERY_OBS

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1] / "results" / "ptl04b_mechinterp_fixture.json"
)


def test_pockettl0n_selector_adapter_projector_rollout_and_jacobian() -> None:
    model = build_mini_pockettl0n_selector(d_slot=32, n_heads=4, default_loops=4, seed=7)
    adapter = PocketTl0nSelectorBPDAdapter(model)

    # Readout projector orthogonality: P_head + P_perp = I and P_head^2 = P_head
    eye = torch.eye(adapter.state_dim)
    assert torch.allclose(adapter.p_head + adapter.p_perp, eye, atol=1e-4)
    assert torch.allclose(adapter.p_head @ adapter.p_head, adapter.p_head, atol=1e-4)

    sites = default_pockettl0n_c_per_module(model, c=8)
    assert len(sites) == 6
    named = dict(model.named_modules())
    for name in sites:
        assert name in named

    q = torch.randn(2, D_QUERY_OBS)
    g = torch.randn(2, D_GAP_OBS)
    c = torch.randn(2, 5, D_CAND_OBS)
    m = torch.ones(2, 5, dtype=torch.bool)

    batch = adapter.make_batch_with_clean_cache(q, g, c, m, total_loops=4)
    assert batch.clean_states is not None
    assert len(batch.clean_states) == 4

    readouts, bstates, vstates, x_emb = adapter.rollout(batch, n_passes=4)
    assert set(readouts.keys()) == {0, 1, 2, 3}
    assert set(bstates.keys()) == {0, 1, 2, 3}
    assert set(vstates.keys()) == {0, 1, 2, 3}
    assert x_emb.shape == (2, model.d_slot)

    # Clean-window transplant reproduces exact suffix trajectory
    init_t2 = adapter.sample_clean_window_state(batch, tau0=2)
    r_sub, b_sub, _, _ = adapter.rollout(batch, n_passes=2, pass_offset=2, init_state=init_t2)
    assert torch.allclose(r_sub[3], readouts[3], atol=1e-5)
    assert torch.allclose(b_sub[3], bstates[3], atol=1e-5)

    # Intervention hook alters downstream readout causally
    def _perturb(tau: int, state: torch.Tensor) -> torch.Tensor:
        return state + 2.5 if tau == 1 else state

    r_int, _, _, _ = adapter.rollout(batch, n_passes=4, intervention_fn=_perturb)
    assert not torch.allclose(r_int[3], readouts[3])

    # Exact autograd recurrent Jacobian spectrum
    jac = adapter.measure_loop_jacobian_spectrum(batch, loop_idx=1)
    assert jac["state_dim"] == float(model.d_slot * 4)
    assert jac["spectral_radius"] >= 0.0
    assert jac["top_singular_value"] >= jac["spectral_radius"] - 1e-4


def test_default_selector_param_band() -> None:
    full = PocketTl0nRecurrentSelector()
    params = sum(p.numel() for p in full.parameters())
    assert 100_000 <= params <= 5_000_000


def test_ptl04b_mechinterp_fixture_validation(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                "schema": "pockettl0n.bpd_mechinterp_receipt.v1",
                "bpd_protocol_compliance": {
                    "probes_trained_dev_only": False,
                    "dose_matched_shams_included": True,
                    "sealed_bpd_cohorts_untouched": True,
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="probes_trained_dev_only"):
        load_ptl04b_mechinterp_fixture(bad)

    if FIXTURE_PATH.is_file():
        data = load_ptl04b_mechinterp_fixture(FIXTURE_PATH)
        assert data["bpd_protocol_compliance"]["sealed_bpd_cohorts_untouched"] is True
        assert len(data["observational_probes"]["by_concept"]) == 6
        assert len(data["native_model_causal_interventions"]["by_concept"]) == 6
