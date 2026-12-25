"""Independent CPU unit & integration tests for NIETZSCHE-KEY-02.

Zero hardcoded local paths; optional env vars EVALMATH_PREFLIGHT_PY and LEAN_BIN enable live
external-tool integration checks when present.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from src.mam02_frontier import (
    analyze_mam02_frontier,
    exact_two_sided_sign_p,
    holm_bonferroni,
    run_evalmath_preflight,
)
from src.two_clock_eval import (
    binary_auroc,
    evaluate_calibration_and_abstention,
    evaluate_symbolic_oracles,
    within_family_partial_corr,
)
from src.verify_counterexamples import run_all_counterexamples


def test_exact_counterexamples() -> None:
    rep = run_all_counterexamples()
    assert rep["all_assertions_passed"] is True
    assert len(rep["counterexamples"]) == 5
    ids = [c["id"] for c in rep["counterexamples"]]
    assert ids == ["CE-NK02-A", "CE-NK02-B", "CE-NK02-C", "CE-NK02-D", "CE-NK02-E"]


def test_symbolic_oracles_storyworld_and_logic() -> None:
    rows = [
        # S1 false consistency: boxed legal SAFE_EXIT when gold is MEASURE
        {
            "root_id": "s1_fc", "family": "S1_storyworld_relay", "domain": "storyworld",
            "oracle_details": {"consistent_codes": ["010", "101"]},
        },
        # S2 type violation: boxed illegal typo ESALICATE
        {
            "root_id": "s2_tv", "family": "S2_storyworld_vault", "domain": "storyworld",
            "oracle_details": {"net": 4},
        },
        # L1 false consistency: boxed legal 10, exact intermediate M=1, wrong final
        {
            "root_id": "l1_fc", "family": "L1_logic_chain", "domain": "logic",
            "oracle_details": {"M": 1},
        },
        # A1 exact correct
        {
            "root_id": "a1_ok", "family": "A1_arith_two_step", "domain": "arithmetic",
            "oracle_details": {"u": 12},
        },
    ]
    recs = [
        {"root_id": "s1_fc", "generated_tokens": 12, "verification": {"boxed_present": True, "correct": False, "extracted_answer": "SAFE_EXIT"}},
        {"root_id": "s2_tv", "generated_tokens": 30, "verification": {"boxed_present": True, "correct": False, "extracted_answer": "ESALICATE"}},
        {"root_id": "l1_fc", "generated_tokens": 45, "verification": {"boxed_present": True, "correct": False, "extracted_answer": "10"}},
        {"root_id": "a1_ok", "generated_tokens": 32, "verification": {"boxed_present": True, "correct": True, "extracted_answer": "19"}},
    ]
    txts = [
        {"root_id": "s1_fc", "text": "Final: \\boxed{SAFE_EXIT}"},
        {"root_id": "s2_tv", "text": "net is 4 so \\boxed{ESALICATE}"},
        {"root_id": "l1_fc", "text": "M = 1 therefore \\boxed{10}"},
        {"root_id": "a1_ok", "text": "u = 12 then 19 \\boxed{19}"},
    ]
    out = evaluate_symbolic_oracles(rows, recs, txts)
    assert out[0]["c_sym"] == 1 and out[0]["fc_sym"] == 1 and out[0]["type_violation"] == 0
    assert out[1]["c_fmt"] == 1 and out[1]["c_type"] == 0 and out[1]["type_violation"] == 1 and out[1]["fc_sym"] == 0
    assert out[2]["c_sym"] == 1 and out[2]["c_sub"] == 1 and out[2]["fc_sym"] == 1 and out[2]["fc_sub"] == 1
    assert out[3]["exact"] == 1 and out[3]["fc_sym"] == 0 and out[3]["c_sub"] == 1


def test_mam02_exact_local_vs_global_witness() -> None:
    """Validate MAM-02 §7.2 exact rational witness: A=(7/10,9/10,-4), B=(8/10,7/10,-3), D=(9/10,9/10,-3).

    Neighborhood N(A)={B}, N(B)={A,D}, N(D)={B}:
      - A is locally nondominated inside N(A)={B}, yet globally dominated by D!
      - D globally dominates both A and B.
    """
    n = 32
    cands = {
        "A": {"per_root_F": np.tile([0.7, 0.9, -4.0], (n, 1)), "feasible": True},
        "B": {"per_root_F": np.tile([0.8, 0.7, -3.0], (n, 1)), "feasible": True},
        "D": {"per_root_F": np.tile([0.9, 0.9, -3.0], (n, 1)), "feasible": True},
    }
    nbr = {"A": ["B"], "B": ["A", "D"], "D": ["B"]}
    res = analyze_mam02_frontier(cands, nbr)
    assert res["point_global_nondominated"] == ["D"]
    assert res["certified_global_frontier"] == ["D"]
    assert res["local_neighborhood_status"]["A"]["locally_nondominated_certified"] is True
    assert res["local_neighborhood_status"]["A"]["globally_nondominated_certified"] is False
    assert res["local_neighborhood_status"]["A"]["global_dominators"] == ["D"]
    assert res["local_neighborhood_status"]["B"]["local_dominators"] == ["D"]


def test_stats_and_within_family_simpson_detection() -> None:
    # Construct CE-NK02-D dataset (40 roots): within BOTH families high contraction hurts correctness,
    # while pooled AUROC > 0.5!
    fams = np.array(["A"] * 20 + ["B"] * 20)
    hi = np.array([1] * 10 + [0] * 10 + [1] * 5 + [0] * 15, dtype=np.float64)
    ok = np.array([1] * 8 + [0] * 2 + [1] * 9 + [0] * 1 + [0] * 5 + [1] * 3 + [0] * 12, dtype=np.float64)
    auc_pool = binary_auroc(ok.astype(np.int64), hi)
    r_wf, _ = within_family_partial_corr(hi, ok, fams)
    assert auc_pool is not None and auc_pool > 0.50
    assert r_wf < -0.10

    # Calibration & abstention sanity
    cal = evaluate_calibration_and_abstention(1.0 - ok, 0.5 - 0.3 * ok, np.ones(40, dtype=np.int64))
    assert cal["auroc"] == 1.0
    assert cal["false_consistency"]["calibrated_p50_accepted_fcr_conditional"] == 0.0

    # Sign test & Holm
    w, t, l, p = exact_two_sided_sign_p([1.0] * 10)
    assert (w, t, l) == (10, 0, 0) and p < 0.005
    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert adj == [0.03, 0.08, 0.20]


def test_optional_lean_and_evalmath_integration() -> None:
    study_dir = Path(__file__).resolve().parent.parent
    lean_bin = os.environ.get("LEAN_BIN", "").strip()
    lean_file = study_dir / "lean" / "NietzscheKey02" / "MeasurementLimitation.lean"
    if lean_bin and Path(lean_bin).is_file():
        proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0
        assert "sorryAx" not in proc.stdout

    em_env = os.environ.get("EVALMATH_PREFLIGHT_PY", "").strip()
    if em_env and Path(em_env).is_file():
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            n = 72
            rep = run_evalmath_preflight(
                evalmath_preflight_py=Path(em_env),
                experiment_id="NK02-UNIT-TEST",
                unit_ids=[f"r{i:03d}" for i in range(n)],
                paired_effects=[-0.01] * n,
                sham_matrix_draws_by_root=[[0.05] * n for _ in range(4)],
                out_input_json=td_p / "in.json",
                out_report_json=td_p / "out.json",
            )
            assert rep["schema"] == "EvalMath/mechinterp-power-report/v2"
            assert rep["confirmation_authorized"] is False
            assert rep["statistical_gate"] == "BLOCKED"


if __name__ == "__main__":
    test_exact_counterexamples()
    test_symbolic_oracles_storyworld_and_logic()
    test_mam02_exact_local_vs_global_witness()
    test_stats_and_within_family_simpson_detection()
    test_optional_lean_and_evalmath_integration()
    print("ALL NIETZSCHE-KEY-02 CPU UNIT & INTEGRATION TESTS PASSED!")
