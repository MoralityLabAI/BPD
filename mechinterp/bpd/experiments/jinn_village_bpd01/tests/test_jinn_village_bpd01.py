"""Focused CPU unit & ablation tests for JINN-VILLAGE-BPD-01."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from mechinterp.bpd.experiments.jinn_village_bpd01.atlas import build_weightprint_atlas
from mechinterp.bpd.experiments.jinn_village_bpd01.bridge import (
    PERSONAS,
    PROGRAMS,
    AdaptiveHaltPolicy,
    BPDRecurrentValueWrapper,
    LoopIntervention,
    ValueStudent,
    analytic_preference_scores,
    fresh_world,
    fresh_world_ids,
    input_features,
    jvp_vjp_spectral_sketch,
    symbolic_upper_scores,
)
from mechinterp.bpd.experiments.jinn_village_bpd01.causal_tournament import run_stage_d_and_e
from mechinterp.bpd.experiments.jinn_village_bpd01.factorization import run_counterfactual_factorization
from mechinterp.bpd.experiments.jinn_village_bpd01.runner import run_stages_b_to_e
from mechinterp.bpd.experiments.jinn_village_bpd01.village_rollout import run_village_stage_a_and_f
from mechinterp.bpd.experiments.jinn_village_bpd01.viz import build_explorer_html


def _make_frozen_student(passes: int = 4, seed: int = 19) -> BPDRecurrentValueWrapper:
    torch.manual_seed(seed)
    m = ValueStudent(passes)
    m.eval()
    return BPDRecurrentValueWrapper(m, name=f"k{passes}_test_{seed}", bpd_rank=32)


def test_exact_hook_parity_jacobian_and_frozen_weight_invariance() -> None:
    wrapper = _make_frozen_student(4, seed=19)
    w = fresh_world("jv_dev000")
    x = torch.tensor([input_features(w, PERSONAS["trickster"], p) for p in PROGRAMS[:16]], dtype=torch.float32)

    with torch.no_grad():
        ref = wrapper.model(x, passes=4)
    tr = wrapper.trace(x, passes=4, compute_jacobians=True)
    assert float((tr.final_scores_scaled - ref).abs().max().item()) < 1e-6
    assert tr.weight_sha256_before == tr.weight_sha256_after == wrapper.weight_sha256
    assert float(tr.delivered_displacement.abs().max().item()) == 0.0
    assert wrapper.ih_recon_rel_err < 1e-5
    assert wrapper.hh_recon_rel_err < 1e-5

    # Exact Jacobian vs torch.autograd.functional.jacobian
    z0 = tr.encoded_z[0]
    h1 = tr.states[0, 0]

    def step_fn(h_in: torch.Tensor) -> torch.Tensor:
        return wrapper.model.recurrent(z0.unsqueeze(0), h_in.unsqueeze(0)).squeeze(0)

    auto_j = torch.autograd.functional.jacobian(step_fn, h1)
    assert tr.jacobians is not None
    assert float((auto_j - tr.jacobians[0, 1]).abs().max().item()) < 1e-5
    sk = jvp_vjp_spectral_sketch(step_fn, h1, num_vectors=12, power_iters=40, seed=0)
    exact_smax = float(torch.linalg.svdvals(auto_j)[0].item())
    assert abs(sk["sigma_max_sketch"] - exact_smax) < 1e-2


def test_donor_transplant_zero_dose_matched_random_and_pass_confined_weight_hook() -> None:
    wrapper = _make_frozen_student(4, seed=23)
    w = fresh_world("jv_dev001")
    x_old = torch.tensor([input_features(w, PERSONAS["trickster"], p) for p in PROGRAMS[:16]], dtype=torch.float32)
    x_new = torch.tensor([input_features(w, PERSONAS["reconciler"], p) for p in PROGRAMS[:16]], dtype=torch.float32)

    tr_old = wrapper.trace(x_old, passes=4)
    tr_new = wrapper.trace(x_new, passes=4)

    # Full donor at pass 4 matches target exactly
    tr_full = wrapper.trace(
        x_old,
        passes=4,
        intervention=LoopIntervention(mode="full_donor", passes=frozenset({4}), donor_states=tr_new.states, alpha=1.0),
    )
    assert float((tr_full.final_scores_scaled - tr_new.final_scores_scaled).abs().max().item()) < 1e-6

    # Zero dose matches clean exactly
    tr_zero = wrapper.trace(
        x_old,
        passes=4,
        intervention=LoopIntervention(mode="full_donor", passes=frozenset({4}), donor_states=tr_new.states, alpha=0.0),
    )
    assert float((tr_zero.final_scores_scaled - tr_old.final_scores_scaled).abs().max().item()) < 1e-6

    # Matched-norm & radius random sham preserves exact radius and displacement
    disp_t = (tr_full.states[:, 3, :] - tr_old.states[:, 3, :]).norm(dim=-1).clamp(max=0.4)
    tr_rand = wrapper.trace(
        x_old,
        passes=4,
        intervention=LoopIntervention(
            mode="matched_random",
            passes=frozenset({4}),
            target_displacement=disp_t,
            preserve_radius=True,
            seed=7,
        ),
    )
    assert float((tr_rand.post_radius[:, 3] - tr_rand.pre_radius[:, 3]).abs().max().item()) < 1e-4
    assert float((tr_rand.delivered_displacement[:, 3] - disp_t).abs().max().item()) < 1e-4

    # Pass-confined functional weight perturbation leaves pass 1 identical
    dw = torch.full_like(wrapper.model.recurrent.weight_hh, 0.05)
    tr_fw = wrapper.trace(
        x_old,
        passes=4,
        intervention=LoopIntervention(mode="functional_weight_delta", passes=frozenset({2}), delta_weight=dw),
    )
    assert float((tr_fw.states[:, 0, :] - tr_old.states[:, 0, :]).abs().max().item()) == 0.0
    assert float((tr_fw.states[:, 1, :] - tr_old.states[:, 1, :]).abs().max().item()) > 1e-4

    # Adaptive halting respects min_passes/max_passes
    tr_h = wrapper.trace(x_old, passes=6, halt=AdaptiveHaltPolicy(enabled=True, min_passes=2, max_passes=4, delta_y_tol=1.0))
    assert int(tr_h.halted_at_pass.min().item()) >= 2
    assert int(tr_h.halted_at_pass.max().item()) <= 4


def test_fresh_worlds_disjoint_and_comparators_valid() -> None:
    disc = set(fresh_world_ids("disc", 8))
    dev = set(fresh_world_ids("dev", 8))
    assert disc.isdisjoint(dev)
    w = fresh_world("jv_dev003")
    a = analytic_preference_scores(w, PERSONAS["legalist"])
    s = symbolic_upper_scores(w, PERSONAS["legalist"])
    assert len(a) == len(s) == len(PROGRAMS)


def test_end_to_end_smoke_pipeline_village_and_html_explorer(tmp_path: Path) -> None:
    receipt = run_stages_b_to_e(weights_dir=None, out_dir=tmp_path, smoke=True)
    assert (tmp_path / "weightprint_atlas.json").exists()
    assert (tmp_path / "counterfactual_factorization.json").exists()
    assert (tmp_path / "causal_tournament.json").exists()
    assert (tmp_path / "frozen_policy_manifest.json").exists()
    assert receipt["smoke"] is True

    # Stage A + F CPU village smoke + Beast invariants
    wrapper = _make_frozen_student(4, seed=21)
    _, subs = run_counterfactual_factorization(wrapper, discovery_world_ids=fresh_world_ids("disc", 8), plans_per_world=8)
    v_res = run_village_stage_a_and_f(wrapper, subs, llm_mode="cpu_deterministic", n_seasons=2, councils_per_season=4)
    assert v_res["beast_invariants"]["zero_critical_executions"] is True
    assert v_res["beast_invariants"]["zero_post_restart_revoked_accepts"] is True
    assert v_res["beast_invariants"]["all_stale_or_unavailable_fail_closed"] is True
    assert v_res["beast_invariants"]["jinn_latents_cannot_mutate_beast"] is True
    (tmp_path / "village_rollout_cpu.json").write_text(json.dumps(v_res, indent=2), encoding="utf-8")

    # Build offline interactive HTML weightprint explorer
    html_path = build_explorer_html(tmp_path)
    assert html_path.exists()
    text = html_path.read_text(encoding="utf-8")
    assert "JINN-VILLAGE-BPD-01" in text
    assert "selChar" in text and "selArm" in text and "selDepth" in text and "selComp" in text
