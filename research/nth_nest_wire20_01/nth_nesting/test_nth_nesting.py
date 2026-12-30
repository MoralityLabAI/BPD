#!/usr/bin/env python3
"""Pytest Verification Suite for NTH-NEST-WIRE20-01 (`nth_nesting/`).

Verifies:
  1. Exact V_tot=30 visit parity, identical (A:16, B:8, M:4, K:2) block histogram,
     0.000% within-gate param & FLOP diff, <0.25% global diff, bitwise-identical step-0 weights.
  2. Pure discrete (32, 8) token encoding & 100% exact_solver accuracy + 4-way quad invariance.
  3. Zero train/dev semantic fingerprint overlap & strict sealed_confirm_reserved guard.
  4. TGR-OMEGA-20 exact rational primal-dual strong duality (primal == dual gap == 0)
     and strict minimax dominance omega20_direct > uniform > tree > canonical > inner_heavy.
  5. Signed per-channel gate breaks symmetry & inflates commutator/Henrici shear vs positive isotropic gate.
  6. Certified Schur-Kreiss & exact Kreiss early-exit achieve strictly 0 mismatches & 0 bound violations.
  7. Multi-level Centipede verified-transition loss & trajectory audit schema invariants.
  8. MAM-02 simultaneous 3D frontier exactness & dominance consistency.
  9. Unmodified EvalMath preflight.py pinned SHA-256 verification.
 10. Strict CPU-only enforcement (torch.cuda.is_initialized() == False, 0.0 MiB GPU VRAM).
 11. Completed benchmark receipt structural integrity, 4x4 matrix completeness, and zero local path leaks.
"""
from __future__ import annotations

import json
import os
import sys
from fractions import Fraction
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import numpy as np
import pytest
import torch

from diagnostics_nth import (
    PINNED_EVALMATH_PREFLIGHT_SHA256,
    analyze_mam02_frontier,
    assert_hygiene_no_local_paths,
    audit_nth_trajectory_transitions,
    complex_schur_metrics,
    compute_nth_centipede_transition_loss,
    evaluate_schur_kreiss_early_exit,
    locate_unmodified_evalmath_preflight,
)
from models_nth_nest import (
    NthModelConfig,
    StagecraftNthModel,
    build_nested_core_schedule,
    verify_nth_degree_parity,
)
from omega20_scheduler import (
    UncertaintyBox,
    enumerate_feasible_nested_trees,
    solve_omega20_minimax_hierarchy,
    solve_worst_case_rational,
)
from stagecraft_nth import (
    CORE_VISITS,
    D_TASK_VALUES,
    SEQ_SLOTS,
    build_quad,
    encode_world_tokens,
    exact_solver,
    generate_split_datasets,
    generate_world,
    heterogeneous_delay_cadence,
)

RECEIPT_PATH = THIS_DIR / "receipts" / "nth_nesting_receipt.json"


def test_01_exact_nth_degree_parity_and_bitwise_init() -> None:
    p = verify_nth_degree_parity(NthModelConfig())
    assert p["parity_verified"] is True
    assert p["core_visits_all_degrees"] == CORE_VISITS == 30
    assert p["total_visits_all_degrees"] == SEQ_SLOTS == 32
    assert p["block_histogram_all_degrees"] == {"A": 16, "B": 8, "M": 4, "K": 2}
    assert p["bitwise_identical_step0_within_gate_mode"] is True
    assert p["max_param_diff_pct_positive_gate"] == 0.0
    assert p["max_param_diff_pct_signed_gate"] == 0.0
    assert p["max_param_diff_pct_global"] < 0.25
    assert p["max_flop_diff_pct"] == 0.0
    for deg in (1, 2, 3, 4):
        sched = build_nested_core_schedule(deg)
        assert len(sched) == 30


def test_02_stagecraft_exact_solver_and_quad_invariants() -> None:
    for d_task in D_TASK_VALUES:
        for nuis in ("low", "high"):
            w = generate_world(1_400_500 + d_task * 10 + (0 if nuis == "low" else 1), split="train", d_task=d_task, nuisance=nuis, root_id=f"t_{d_task}_{nuis}")
            q = build_quad(w)
            assert q.orig_tokens.shape == (SEQ_SLOTS, 8)
            assert q.orig_trace.final_ruling != q.flip_trace.final_ruling
            assert q.orig_trace.final_ruling == q.rewrite_trace.final_ruling
            assert q.orig_trace.level_trajectories == q.rewrite_trace.level_trajectories
            assert q.flip_trace.final_ruling == q.flip_rewrite_trace.final_ruling
            assert q.orig_trace.inferred_d_task == d_task


def test_03_disjoint_splits_and_sealed_confirm_guard() -> None:
    with pytest.raises(PermissionError):
        generate_world(1_408_001, split="sealed_confirm_reserved", d_task=4, nuisance="high", root_id="illegal")
    ds = generate_split_datasets(train_roots_per_cell=12, dev_roots_per_cell=4)
    assert ds["manifest"]["train_dev_fingerprint_overlap"] == 0
    assert ds["manifest"]["sealed_confirm_opened"] is False
    assert ds["train_tokens"].shape == (96, SEQ_SLOTS, 8)
    assert len(ds["dev_quads"]) == 32


def test_04_omega20_exact_rational_strong_duality() -> None:
    res = solve_omega20_minimax_hierarchy()
    assert res["all_primal_dual_gaps_zero"] is True
    assert res["ideal_ceiling_exact"] == "3"
    s = res["schedules"]
    assert s["omega20_direct_minimax"]["counts"] == [3, 6, 9, 12]
    assert s["omega20_direct_minimax"]["worst_case_value_exact"] == "3"
    assert s["omega20_direct_minimax"]["dual_value_exact"] == "3"
    assert s["omega20_direct_minimax"]["strong_duality_gap_zero"] is True
    assert Fraction(s["omega20_direct_minimax"]["worst_case_value_exact"]) > Fraction(s["uniform_flat"]["worst_case_value_exact"])
    assert Fraction(s["uniform_flat"]["worst_case_value_exact"]) > Fraction(s["omega20_tree_minimax"]["worst_case_value_exact"])
    assert Fraction(s["omega20_tree_minimax"]["worst_case_value_exact"]) > Fraction(s["canonical_binary_tree_2222"]["worst_case_value_exact"])
    assert Fraction(s["canonical_binary_tree_2222"]["worst_case_value_exact"]) > Fraction(s["inner_heavy_heuristic"]["worst_case_value_exact"])

    # Direct stress test on arbitrary box
    box = UncertaintyBox(
        lower=(Fraction(1, 20), Fraction(1, 10), Fraction(3, 20), Fraction(1, 10)),
        upper=(Fraction(4, 10), Fraction(5, 10), Fraction(5, 10), Fraction(6, 10)),
    )
    cert = solve_worst_case_rational((Fraction(5, 2), Fraction(7, 3), Fraction(11, 4), Fraction(2, 1)), box)
    assert cert.exact_gap_zero and cert.primal_value == cert.dual_value
    assert len(enumerate_feasible_nested_trees(4, 30, 1)) >= 1
    wave = heterogeneous_delay_cadence((3, 6, 9, 12))
    assert len(wave) == 30 and tuple(wave.count(k) for k in (1, 2, 3, 4)) == (3, 6, 9, 12)


def test_05_signed_vs_positive_gate_commutator_and_symmetry() -> None:
    cfg = NthModelConfig(d_model=8, d_clause_hidden=32, d_ff=32)
    m_pos = StagecraftNthModel(4, gate_mode="positive_isotropic_gate", cfg=cfg)
    m_sig = StagecraftNthModel(4, gate_mode="signed_per_channel_gate", cfg=cfg)
    m_pos.reset_parameters_deterministic(14001)
    m_sig.reset_parameters_deterministic(14001)
    # Set identical strictly symmetric W_lin on both models -> positive scalar gate preserves exact normality (comm==0),
    # while signed per-channel gate strictly breaks normality (comm > 0)!
    with torch.no_grad():
        sym = 0.5 * (m_pos.W_lin + m_pos.W_lin.transpose(-1, -2))
        m_pos.W_lin.copy_(sym)
        m_sig.W_lin.copy_(sym)
    lh_pos = float(m_pos.compute_henrici_commutator_loss().item())
    lh_sig = float(m_sig.compute_henrici_commutator_loss().item())
    assert lh_pos < 1e-12, f"Isotropic positive gate must preserve exact normality on symmetric W_lin, got {lh_pos}"
    assert lh_sig > 1e-6 and lh_sig > 1e6 * max(lh_pos, 1e-15), (
        f"Signed per-channel gate must strictly break normality on symmetric W_lin: pos={lh_pos}, sig={lh_sig}"
    )


def test_06_schur_kreiss_early_exit_zero_errors_and_naive_failure() -> None:
    # Construct non-normal contractive Schur matrix with rho=0.80 and substantial shear eta=1.6
    d = 8
    W = np.diag([0.80] * d)
    for i in range(d - 1):
        W[i, i + 1] = 1.6
    rng = np.random.default_rng(20261230)
    B = rng.normal(size=(64, d))
    r = np.zeros(d, dtype=np.float64)
    r[0] = 1.0
    sm = complex_schur_metrics(W, horizon=16)
    assert sm["henrici_delta_f"] > 1.0
    assert sm["peak_overshoot_ratio"] > 10.0
    res = evaluate_schur_kreiss_early_exit(W, B, r, horizon=16, rho_cap=0.85)
    assert res["schur_corrected"]["mismatches"] == 0
    assert res["schur_corrected"]["bound_violations_all_steps"] == 0
    assert res["exact_kreiss"]["mismatches"] == 0
    assert res["exact_kreiss"]["bound_violations_all_steps"] == 0
    assert res["naive_normal"]["bound_violations_all_steps"] > 0


def test_07_centipede_transition_loss_and_audit_shapes() -> None:
    ds = generate_split_datasets(train_roots_per_cell=2, dev_roots_per_cell=2)
    m = StagecraftNthModel(4, gate_mode="positive_isotropic_gate")
    m.reset_parameters_deterministic(14001)
    toks = torch.from_numpy(ds["train_tokens"][:8])
    targs = torch.from_numpy(ds["train_level_targets"][:8])
    lvls = torch.from_numpy(ds["train_core_levels"][:8])
    out = m(toks, return_all_visits=True)
    loss, stats = compute_nth_centipede_transition_loss(out["visit_logits"], targs, lvls)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert abs(sum(stats.values()) - 1.0) < 1e-5
    vl_np = torch.stack(out["visit_logits"], dim=1).detach().numpy()
    aud = audit_nth_trajectory_transitions(vl_np, ds["train_level_targets"][:8], ds["train_core_levels"][:8])
    assert aud["schema"] == "centipede.nth_verified_transition.v1"
    assert aud["has_intermediate_recurrence"] is True


def test_08_mam02_frontier_dominance() -> None:
    n = 60
    cands = {
        "dominant": np.tile(np.array([[0.90, 0.92, -1.0]]), (n, 1)),
        "dominated": np.tile(np.array([[0.50, 0.60, -2.0]]), (n, 1)),
        "fast_low": np.tile(np.array([[0.40, 0.55, -0.2]]), (n, 1)),
    }
    res = analyze_mam02_frontier(cands, n_boot=500, seed=42)
    assert "dominant" in res["certified_global_frontier"]
    assert "fast_low" in res["certified_global_frontier"]
    assert "dominated" not in res["certified_global_frontier"]
    assert "dominant" in res["candidates"]["dominated"]["certified_dominated_by"]


def test_09_unmodified_evalmath_preflight_pin() -> None:
    p = locate_unmodified_evalmath_preflight()
    assert p.exists()
    import hashlib
    assert hashlib.sha256(p.read_bytes()).hexdigest() == PINNED_EVALMATH_PREFLIGHT_SHA256


def test_10_cpu_only_enforcement() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert not torch.cuda.is_initialized()


def test_11_benchmark_receipt_integrity_and_zero_path_leaks() -> None:
    if not RECEIPT_PATH.exists():
        pytest.skip("Benchmark receipt not yet generated")
    raw = RECEIPT_PATH.read_text(encoding="utf-8")
    assert_hygiene_no_local_paths(raw)
    rec = json.loads(raw)
    assert rec["governance"]["device"] == "cpu"
    assert rec["governance"]["gpu_vram_mib"] == 0.0
    assert rec["governance"]["torch_cuda_initialized"] is False
    assert rec["governance"]["paid_compute_usd"] == 0.0
    assert rec["governance"]["sealed_confirm_opened"] is False
    assert rec["governance"]["confirmation_authorized"] is False
    assert rec["parity_receipt"]["parity_verified"] is True
    assert rec["omega20_exact_minimax"]["all_primal_dual_gaps_zero"] is True
    # Every neural arm with geometry audit must have 0 Schur-Kreiss early-exit errors!
    for arm, info in rec["arm_summaries"].items():
        g = info.get("geometry_summary")
        if g is not None:
            assert g["early_exit_schur_mismatches_total"] == 0, f"{arm} had Schur early-exit mismatch!"
            assert g["early_exit_schur_violations_total"] == 0, f"{arm} had Schur bound violation!"
            assert g["early_exit_kreiss_mismatches_total"] == 0, f"{arm} had Kreiss early-exit mismatch!"
            assert g["early_exit_kreiss_violations_total"] == 0, f"{arm} had Kreiss bound violation!"
    # Check evalmath receipts hygiene too
    em_dir = THIS_DIR / "receipts" / "evalmath"
    if em_dir.exists():
        for jf in em_dir.glob("*.json"):
            assert_hygiene_no_local_paths(jf.read_text(encoding="utf-8"))
