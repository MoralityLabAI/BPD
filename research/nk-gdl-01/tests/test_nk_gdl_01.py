"""Regression, Custody, Lean Verification, Counterexample & Hygiene Tests for NK-GDL-01."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
RECEIPTS = STUDY_DIR / "receipts"


def test_receipts_and_sealed_custody() -> None:
    verdict = json.loads((RECEIPTS / "nk_gdl_01_verdict.json").read_text(encoding="utf-8"))
    assert verdict["overall_verdict"] == "HOLD_DEV_BLOCKED"
    assert verdict["confirmation_authorized"] is False
    assert verdict["confirmation_splits_opened"] is False
    assert verdict["production_safety_claim"] is False
    assert verdict["compute_envelope"]["cpu_only"] is True
    assert verdict["compute_envelope"]["gpu_vram_allocated_mib"] == 0
    assert verdict["compute_envelope"]["new_training_performed"] is False
    for status in verdict["sealed_reserves_status"].values():
        assert status == "STRICTLY_SEALED_UNTOUCHED"


def test_geometry_fixtures_standalone_and_receipt() -> None:
    geom = json.loads((RECEIPTS / "geometry_fixtures_receipt.json").read_text(encoding="utf-8"))
    assert geom["all_mathematical_fixtures_passed"] is True
    assert geom["compute_envelope"]["sealed_confirm_reserves_opened"] is False
    assert geom["basil_1b_frozen_receipt_audit"]["contraction_audit_diff_t16"]["dev_seen_72"]["by_domain"]["ALL"]["eucl_rel_ratio"] > 7.0
    assert geom["basil_1b_frozen_receipt_audit"]["contraction_audit_diff_t16"]["dev_seen_72"]["by_domain"]["ALL"]["maha_shared_rel_ratio"] < 2.0
    # Verify standalone synthetic mode executes cleanly with exit code 0
    tmp_out = STUDY_DIR / "tests" / "_tmp_geom_standalone.json"
    try:
        r = subprocess.run(
            [sys.executable, str(STUDY_DIR / "src" / "geometry_fixtures.py"), "--out", str(tmp_out)],
            capture_output=True, text=True, check=True,
        )
        assert r.returncode == 0
        d = json.loads(tmp_out.read_text(encoding="utf-8"))
        assert d["all_mathematical_fixtures_passed"] is True
    finally:
        if tmp_out.exists():
            tmp_out.unlink()


def test_semantics_commutation_receipt_and_axes() -> None:
    sem = json.loads((RECEIPTS / "semantics_commutation_receipt.json").read_text(encoding="utf-8"))
    assert sem["seal_and_custody"]["sealed_reserves_untouched"] is True
    assert sem["self_checks"]["stagecraft_benchmark_assertions_passed"] is True
    models = sem["part1_stagecraft_quad_commutation_benchmark"]["models"]
    assert models["M1_commutative_solver_aligned"]["axis1_counterfactual_direction"]["evid_checked_directed_flip_rew"] == 1.0
    assert models["M2_wrong_attractor_contractive"]["axis1_counterfactual_direction"]["evid_checked_directed_flip_rew"] == 0.0
    assert models["M3_surface_shortcut_rewrite_sensitive"]["axis2_paraphrase_rewrite_invariance"]["rewrite_invariance_rate"] == 0.0
    assert models["M4_ungrounded_extraction_corrupted"]["geometry_and_commutation"]["commutation_defect_true_T_mean"] > 10.0 * models["M4_ungrounded_extraction_corrupted"]["geometry_and_commutation"]["commutation_defect_corrupted_T_tilde_mean"]
    assert models["M5_shuffled_visit_null"]["geometry_and_commutation"]["commutation_defect_true_T_mean"] > 20.0 * models["M1_commutative_solver_aligned"]["geometry_and_commutation"]["commutation_defect_true_T_mean"]


def test_evalmath_and_mam02_receipts() -> None:
    em = json.loads((RECEIPTS / "evalmath_protocol_receipt.json").read_text(encoding="utf-8"))
    assert em["locked_before_evalmath"] is True
    assert em["numerical_counterexamples"]["all_passed"] is True
    assert len(em["evalmath_preflight_summary"]) == 8
    assert all(not v["confirmation_authorized"] for v in em["evalmath_preflight_summary"].values())
    assert em["provenance_and_custody"]["evalmath_preflight_git_blob_sha1"] == "bc45006d675378ab963aae42dd3270939e25e150"
    assert em["non_compensatory_stopping_gates"]["overall_verdict"] == "HOLD_DEV_BLOCKED"
    cert = set(em["mam02_3d_frontiers"]["dev_unseen_72"]["certified_global_frontier"])
    assert "ctrl_output_confidence" in cert
    for tr_arm in ("arm_transition_algebra", "arm_transition_plus_outconf", "arm_calibrated_commutation"):
        assert tr_arm not in cert


def test_lean_source_and_optional_recompile() -> None:
    lean_rec = json.loads((RECEIPTS / "lean_verification.json").read_text(encoding="utf-8"))
    assert lean_rec["exit_code"] == 0
    assert lean_rec["sorry_free_verified"] is True
    assert lean_rec["warnings_count"] == 0
    assert lean_rec["theorem_count"] >= 12
    lean_src = (STUDY_DIR / "lean" / "NkGdl01" / "TransitionAlgebra.lean").read_text(encoding="utf-8")
    code_only = re.sub(r"/-.*?-/", "", lean_src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert not re.search(r"\bsorry\b", code_only), "Found forbidden `sorry` in Lean code!"
    for thm, axs in lean_rec["axioms_by_theorem"].items():
        assert "sorryAx" not in axs, f"sorryAx found in {thm}!"
    lean_bin = os.environ.get("LEAN_BIN")
    if lean_bin and Path(lean_bin).is_file():
        r = subprocess.run(
            [lean_bin, "-DwarningAsError=true", str(STUDY_DIR / "lean" / "NkGdl01" / "TransitionAlgebra.lean")],
            capture_output=True, text=True, check=True,
        )
        assert r.returncode == 0
        assert "sorryAx" not in r.stdout and "sorryAx" not in r.stderr


def test_plots_and_hygiene_zero_local_paths() -> None:
    for fn in (
        "fig1_geometry_metric_and_gauge_drift.svg",
        "fig2_semantics_quad_commutation_4axes.svg",
        "fig3_evalmath_contrasts_and_mam02.svg",
    ):
        p = STUDY_DIR / "plots" / fn
        assert p.is_file() and p.stat().st_size > 2000, f"Missing or tiny plot {fn}"

    bad_patterns = [
        re.compile(r"C:\\Users\\", re.IGNORECASE),
        re.compile(r"D:\\BPD-", re.IGNORECASE),
        re.compile(r"D:\\nietzsche_key_", re.IGNORECASE),
        re.compile(r"hf_[A-Za-z0-9]{15,}"),
        re.compile(r"ghp_[A-Za-z0-9]{15,}"),
    ]
    for p in STUDY_DIR.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.suffix.lower() in {".md", ".py", ".json", ".lean", ".svg", ".txt"} or p.name in {"SHA256SUMS", "lean-toolchain"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert "\r\n" not in txt, f"CRLF found in {p.relative_to(STUDY_DIR)}"
            if p.name == "test_nk_gdl_01.py":
                continue
            for pat in bad_patterns:
                assert not pat.search(txt), f"Forbidden pattern {pat.pattern} in {p.relative_to(STUDY_DIR)}"


if __name__ == "__main__":
    test_receipts_and_sealed_custody()
    test_geometry_fixtures_standalone_and_receipt()
    test_semantics_commutation_receipt_and_axes()
    test_evalmath_and_mam02_receipts()
    test_lean_source_and_optional_recompile()
    test_plots_and_hygiene_zero_local_paths()
    print("ALL NK-GDL-01 REGRESSION, CUSTODY, LEAN & HYGIENE TESTS PASSED!")
