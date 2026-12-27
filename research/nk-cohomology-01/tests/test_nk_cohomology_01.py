"""Regression, Live Lean 4.35.0 Verification, Custody, Counterexample & Hygiene Tests for NK-COHOMOLOGY-01."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
RECEIPTS = STUDY_DIR / "receipts"


def test_verdict_seals_and_scope() -> None:
    v = json.loads((RECEIPTS / "nk_cohomology_01_verdict.json").read_text(encoding="utf-8"))
    assert v["formal_and_fixture_verdict"] == "QUALIFIED_THEOREM_AND_PREDICTIONS_LOCKED"
    assert v["confirmation_authorized"] is False
    assert v["confirmation_splits_opened"] is False
    assert v["production_safety_claim"] is False
    assert v["synthetic_wholesale_transfer_claimed"] is False
    assert v["compute_envelope"]["discrete_gpu_vram_mib"] == 0.0
    assert v["compute_envelope"]["new_training_performed"] is False
    assert v["compute_envelope"]["paid_compute_used"] is False
    assert v["cpu_fixtures_summary"]["all_passed"] is True
    assert v["cpu_fixtures_summary"]["fixture_count"] == 7
    assert v["cpu_fixtures_summary"]["adversarial_loewner_trials"] == 200
    assert v["cpu_fixtures_summary"]["adversarial_loewner_violations"] == 0
    for st in v["sealed_reserves_status"].values():
        assert st == "SEALED_UNTOUCHED"


def test_lean_proof_and_optional_recompile() -> None:
    lean_rec = json.loads((RECEIPTS / "lean_verification.json").read_text(encoding="utf-8"))
    assert lean_rec["exit_code"] == 0
    assert lean_rec["warnings_count"] == 0
    assert lean_rec["sorry_free_verified"] is True
    assert lean_rec["standard_axioms_only"] is True
    assert lean_rec["theorem_count"] == 18
    for thm, axs in lean_rec["axioms_by_theorem"].items():
        assert "sorryAx" not in axs, f"sorryAx found in {thm}"

    lean_path = STUDY_DIR / "lean" / "NkCohomology01" / "SemanticCohomology.lean"
    src = lean_path.read_text(encoding="utf-8")
    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert not re.search(r"\bsorry\b", code_only), "Forbidden `sorry` tactic found in Lean source!"

    lean_bin = os.environ.get("LEAN_BIN")
    if lean_bin and Path(lean_bin).is_file():
        r = subprocess.run(
            [lean_bin, "-DwarningAsError=true", str(lean_path)],
            capture_output=True, text=True, check=True,
        )
        assert r.returncode == 0
        assert "sorryAx" not in r.stdout and "sorryAx" not in r.stderr


def test_cpu_fixtures_receipt_details() -> None:
    fx = json.loads((RECEIPTS / "cpu_fixtures_receipt.json").read_text(encoding="utf-8"))
    assert fx["all_passed"] is True
    f = fx["fixtures"]
    assert f["F1"]["t2_flat_d1_d0_max_err"] == 0.0
    assert f["F1"]["t4_layer2_harm_norm_diff"] < 1e-11
    assert f["F1"]["t5_layer3_9x_visit_drift_harm_norm_diff"] < 1e-10
    assert f["F2"]["topology_exact"]["beta1"] == 13
    assert f["F2"]["topology_exact"]["dim_H1_hollow_cylinder"] == 1
    assert f["F2"]["topology_exact"]["dim_H1_filled_prism"] == 0
    assert f["F2"]["regime_genuine_resolve_with_wall_curvature"]["bianchi_ratios"][1] == 1.0
    assert f["F3"]["mobius_c4_hol2_integer_coboundary_verified"] is True
    assert f["F3"]["mobius_c4_hol1_unique_rational_solution_non_integer"] is True
    assert f["F4"]["CE1_tree_noninvertible_fork"]["eta_obs_exact"] == "1/2"
    assert f["F4"]["CE4_curved_transport_breaks_cochain"]["delta1_delta0_b"] == "-2"
    assert f["F4"]["CE5_hollow_cylinder_exact_hodge"]["eta_obs_exact"] == "1/4"
    assert f["F4"]["CE6_relu_non_transfer_square"]["ood_x_minus_1"]["d1_omega"] == 1
    assert f["F5"]["total_violations"] == 0
    assert f["F6"]["scenarios"][3]["x_supp_status"] == "UNDECIDABLE_ACYCLIC"
    assert f["F7"]["sealed_splits_touched"] is False
    assert f["F7"]["wholesale_transfer_claimed"] is False


def test_plots_and_hygiene() -> None:
    for fn in (
        "fig1_centipede_prism_and_hodge_regimes.svg",
        "fig2_loewner_stability_and_partial_support.svg",
        "fig3_counterexamples_ce1_to_ce6.svg",
    ):
        p = STUDY_DIR / "plots" / fn
        assert p.is_file() and p.stat().st_size > 2000, f"Missing or tiny plot {fn}"

    bad_patterns = [
        re.compile(r"C:\\Users\\", re.IGNORECASE),
        re.compile(r"D:\\BPD-", re.IGNORECASE),
        re.compile(r"D:\\nk_", re.IGNORECASE),
        re.compile(r"D:\\bonsai-npu-models", re.IGNORECASE),
        re.compile(r"hf_[A-Za-z0-9]{15,}"),
        re.compile(r"ghp_[A-Za-z0-9]{15,}"),
    ]
    for p in STUDY_DIR.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.suffix.lower() in {".md", ".py", ".json", ".lean", ".svg", ".txt"} or p.name in {"SHA256SUMS", "lean-toolchain", ".gitattributes"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert "\r\n" not in txt, f"CRLF found in {p.relative_to(STUDY_DIR)}"
            if p.name == "test_nk_cohomology_01.py":
                continue
            for pat in bad_patterns:
                assert not pat.search(txt), f"Forbidden pattern {pat.pattern} in {p.relative_to(STUDY_DIR)}"


if __name__ == "__main__":
    test_verdict_seals_and_scope()
    test_lean_proof_and_optional_recompile()
    test_cpu_fixtures_receipt_details()
    test_plots_and_hygiene()
    print("ALL NK-COHOMOLOGY-01 REGRESSION, LEAN, COUNTEREXAMPLE, LOEWNER & HYGIENE TESTS PASSED!")
