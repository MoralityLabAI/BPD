"""Regression, Lean 4.35.0 Verification, Custody, Counterexample & Hygiene Tests for NK-GDL-02."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
RECEIPTS = STUDY_DIR / "receipts"


def test_master_verdict_and_seals() -> None:
    v = json.loads((RECEIPTS / "nk_gdl_02_verdict.json").read_text(encoding="utf-8"))
    assert v["overall_verdict"] == "HOLD_DEV_BLOCKED"
    assert v["confirmation_authorized"] is False
    assert v["confirmation_splits_opened"] is False
    assert v["production_safety_claim"] is False
    assert v["compute_envelope"]["discrete_gpu_vram_mib"] == 0.0
    assert v["compute_envelope"]["new_training_performed"] is False
    assert v["compute_envelope"]["paid_compute_used"] is False
    assert v["formal_foundation"]["lean_compiled_before_model_runs"] is True
    assert v["evalmath_overall"]["all_blocked"] is True
    assert v["evalmath_overall"]["total"] == 20
    for st in v["sealed_reserves_status"].values():
        assert st == "SEALED_UNTOUCHED"


def test_lean_proof_and_optional_recompile() -> None:
    lean_rec = json.loads((RECEIPTS / "lean_verification.json").read_text(encoding="utf-8"))
    assert lean_rec["exit_code"] == 0
    assert lean_rec["warnings_count"] == 0
    assert lean_rec["sorry_free_verified"] is True
    assert lean_rec["standard_axioms_only"] is True
    assert lean_rec["theorem_count"] >= 10
    for thm, axs in lean_rec["axioms_by_theorem"].items():
        assert "sorryAx" not in axs, f"sorryAx found in {thm}"

    lean_path = STUDY_DIR / "lean" / "NkGdl02" / "PerspectivalAtlas.lean"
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


def test_counterexamples_and_128_case_audit() -> None:
    ce = json.loads((RECEIPTS / "lattice_counterexamples_receipt.json").read_text(encoding="utf-8"))
    assert ce["all_passed"] is True
    assert ce["classifier_128_case_exhaustive_audit"]["all_theorems_9_and_10_verified"] is True
    for key in ("CE-GDL2-1", "CE-GDL2-2", "CE-GDL2-3", "CE-GDL2-4", "CE-GDL2-5"):
        assert ce["counterexamples"][key]["passed"] is True


def test_suite1_and_suite2_receipts() -> None:
    qman = json.loads((RECEIPTS / "suite1_quad_manifest.json").read_text(encoding="utf-8"))
    assert qman["total_quad_roots"] == 44
    assert qman["blc17_sealed_reserve_overlap"] == 0

    s1_cust = json.loads((RECEIPTS / "suite1_npu_collection_custody.json").read_text(encoding="utf-8"))
    assert s1_cust["discrete_gpu_vram_mib"] == 0.0
    assert s1_cust["phase1_lean_verified_before_run"] is True
    assert s1_cust["sealed_reserves_untouched"] is True
    for mid in ("dory-1.0-4b", "huginn-0125"):
        m = s1_cust["models"][mid]
        assert m["q1_determinism"]["passed"] is True
        assert m["checkpoint_untouched_verified"] is True

    s1 = json.loads((RECEIPTS / "suite1_npu_atlas_receipt.json").read_text(encoding="utf-8"))
    assert s1["dev_cell_verdict_counts_seen_plus_unseen_8cells"]["RELIABLE_SHARED"] == 0
    assert s1["dev_cell_verdict_counts_seen_plus_unseen_8cells"]["COMMON_ERROR_MIRAGE"] == 4
    assert s1["dev_cell_verdict_counts_seen_plus_unseen_8cells"]["ABSTAIN_UNSUPPORTED"] == 4
    assert s1["mam02_3d_frontiers"]["dev_unseen_16_quads"]["certified_global_frontier"] == ["ctrl_output_confidence"]

    s2 = json.loads((RECEIPTS / "suite2_basil_atlas_receipt.json").read_text(encoding="utf-8"))
    assert s2["stopping_gates"]["suite2_verdict"] == "HOLD_DEV_BLOCKED"
    assert s2["atlas_cell_verdict_summary"]["dev_seen_72"]["total_cells"] == 88
    assert s2["atlas_cell_verdict_summary"]["dev_unseen_72"]["total_cells"] == 88
    assert s2["atlas_cell_verdict_summary"]["dev_unseen_72"]["overall"]["ABSTAIN_UNSUPPORTED"] >= 80


def test_plots_and_hygiene_zero_local_paths() -> None:
    for fn in (
        "fig1_perspectival_atlas_cell_maps.svg",
        "fig2_blc21_opposite_goodhart_and_common_errors.svg",
        "fig3_evalmath_h1_h4_and_mam02.svg",
    ):
        p = STUDY_DIR / "plots" / fn
        assert p.is_file() and p.stat().st_size > 2000, f"Missing or tiny plot {fn}"

    bad_patterns = [
        re.compile(r"C:\\Users\\", re.IGNORECASE),
        re.compile(r"D:\\BPD-", re.IGNORECASE),
        re.compile(r"D:\\nk_gdl_02_work", re.IGNORECASE),
        re.compile(r"D:\\nietzsche_key_", re.IGNORECASE),
        re.compile(r"D:\\bonsai-npu-models", re.IGNORECASE),
        re.compile(r"hf_[A-Za-z0-9]{15,}"),
        re.compile(r"ghp_[A-Za-z0-9]{15,}"),
    ]
    for p in STUDY_DIR.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.suffix.lower() in {".md", ".py", ".json", ".lean", ".svg", ".txt"} or p.name in {"SHA256SUMS", "lean-toolchain"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert "\r\n" not in txt, f"CRLF found in {p.relative_to(STUDY_DIR)}"
            if p.name == "test_nk_gdl_02.py":
                continue
            for pat in bad_patterns:
                assert not pat.search(txt), f"Forbidden pattern {pat.pattern} in {p.relative_to(STUDY_DIR)}"


if __name__ == "__main__":
    test_master_verdict_and_seals()
    test_lean_proof_and_optional_recompile()
    test_counterexamples_and_128_case_audit()
    test_suite1_and_suite2_receipts()
    test_plots_and_hygiene_zero_local_paths()
    print("ALL NK-GDL-02 REGRESSION, LEAN, CUSTODY, COUNTEREXAMPLE & HYGIENE TESTS PASSED!")
