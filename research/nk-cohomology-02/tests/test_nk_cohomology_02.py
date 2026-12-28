"""Verification suite for NK-COHOMOLOGY-02 receipts, invariants, EvalMath parity, hygiene, and SHA256SUMS."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent.parent
EXPECTED_EVALMATH_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
FORBIDDEN_PATTERNS = [
    r"C:\\Users\\",
    r"C:/Users/",
    r"D:\\bonsai-npu-models",
    r"D:\\nk_gdl_02_work",
    r"D:\\nietzsche_key_01_work",
    r"D:\\BPD-nk-cohomology-02",
    r"ghp_[A-Za-z0-9]{20,}",
    r"hf_[A-Za-z0-9]{20,}",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_required_files_exist() -> None:
    required = [
        "README.md",
        "REPORT.md",
        "VERDICT.md",
        "COVERAGE_SPEC.md",
        "PREREGISTRATION.json",
        ".gitattributes",
        "SHA256SUMS",
        "src/cohomology_eval_core.py",
        "src/run_p1_to_p5_audit.py",
        "src/make_plots_nk_cohomology_02.py",
        "receipts/nk_cohomology_02_empirical_audit.json",
        "receipts/nk_cohomology_02_verdict.json",
        "plots/fig1_p1_p2_prism_and_gauge_drift.svg",
        "plots/fig2_p3_bianchi_resolve_and_p5_xsupp.svg",
        "plots/fig3_p4_coverage_spec_and_evalmath.svg",
        "tests/test_nk_cohomology_02.py",
    ]
    for rel in required:
        p = STUDY_DIR / rel
        assert p.is_file(), f"Missing required file: {rel}"


def test_receipts_and_invariants() -> None:
    prereg = json.loads((STUDY_DIR / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    audit = json.loads((STUDY_DIR / "receipts/nk_cohomology_02_empirical_audit.json").read_text(encoding="utf-8"))
    verdict = json.loads((STUDY_DIR / "receipts/nk_cohomology_02_verdict.json").read_text(encoding="utf-8"))

    assert verdict["confirmation_authorized"] is False
    assert verdict["confirmation_splits_opened"] is False
    assert verdict["production_safety_claim"] is False
    assert verdict["synthetic_wholesale_transfer_claimed"] is False
    assert verdict["compute_envelope"]["discrete_gpu_vram_mib"] == 0.0
    assert verdict["compute_envelope"]["new_training_performed"] is False
    assert len(verdict["sealed_reserves_status"]) == 6
    assert all(v == "SEALED_UNTOUCHED" for v in verdict["sealed_reserves_status"].values())
    assert verdict["evalmath_overall"]["evalmath_preflight_blob_sha1"] == EXPECTED_EVALMATH_SHA1
    assert verdict["evalmath_overall"]["ready"] == 0
    assert verdict["evalmath_overall"]["total"] == 32
    assert verdict["evalmath_overall"]["all_blocked"] is True

    # Verify component receipt hashes match on disk
    for rel, expected_hash in verdict["component_receipt_sha256"].items():
        actual = sha256_file(STUDY_DIR / rel)
        assert actual == expected_hash, f"Component hash mismatch for {rel}: {actual} != {expected_hash}"

    # Verify all 8 cohorts & P1-P5 invariants
    cohorts = audit["cohorts"]
    assert len(cohorts) == 8
    em_count = 0
    for cid, c in cohorts.items():
        p1 = c["P1_single_chain_vs_prism"]
        p2 = c["P2_hodge_gauge_drift_separation"]
        p4 = c["P4_anchored_observability_and_dark_fiber"]
        p5 = c["P5_partial_support_Xsupp_vs_forced_total"]
        assert p1["algebraic_zero_pass"] is True, f"P1 algebraic zero failed on {cid}"
        assert p1["max_single_chain_harm_norm"] <= 1e-10
        assert p1["max_naive_cochain_harm_norm"] <= 1e-10
        assert p2["shift_invariance_pass"] is True, f"P2 shift invariance failed on {cid}"
        assert p2["max_9x_shift_harm_norm_diff"] <= 1e-10
        assert p5["partial_cyclic_x_supp_sentinel_drift"] == 0.0, f"P5 drift nonzero on {cid}"
        if "P3_bianchi_and_resolve_curvature" in c:
            p3 = c["P3_bianchi_and_resolve_curvature"]
            assert p3["bianchi_lower_bound_pass"] is True
            assert p3["max_bianchi_identity_err"] <= 1e-10
        for cname, em in p4["evalmath_preflights"].items():
            em_count += 1
            assert em["evalmath_preflight_blob_sha1"] == EXPECTED_EVALMATH_SHA1
            assert em["strict_exit_code"] == 2
            assert em["statistical_gate"] == "BLOCKED"
            assert em["confirmation_authorized"] is False
    assert em_count == 32

    # Check exact 32 preflight JSON files on disk
    em_dir = STUDY_DIR / "receipts/evalmath"
    preflight_files = sorted(em_dir.glob("*_preflight.json"))
    input_files = sorted(em_dir.glob("*_input.json"))
    assert len(preflight_files) == 32, f"Expected 32 preflight reports, got {len(preflight_files)}"
    assert len(input_files) == 32, f"Expected 32 preflight inputs, got {len(input_files)}"
    for pf in preflight_files:
        doc = json.loads(pf.read_text(encoding="utf-8"))
        assert doc["_evalmath_preflight_blob_sha1"] == EXPECTED_EVALMATH_SHA1
        assert doc["statistical_gate"] == "BLOCKED"
        assert doc["confirmation_authorized"] is False

    # Check key OOD G1 catch claims match receipts exactly
    assert cohorts["basil_p4xP2_dev_unseen"]["coverage_specification_v1"]["gate_pass_rates"]["G1_cyclic_support_beta1_ge_1"] == 0.0
    assert cohorts["dory_p4xC4_dev_unseen"]["coverage_specification_v1"]["gate_pass_rates"]["G1_cyclic_support_beta1_ge_1"] == 0.0
    assert prereg["experiment_id"] == verdict["experiment_id"]


def test_lf_hygiene_and_no_local_paths() -> None:
    self_path = Path(__file__).resolve()
    for path in sorted(STUDY_DIR.rglob("*")):
        if not path.is_file():
            continue
        assert "__pycache__" not in path.parts, f"Found pycache file: {path}"
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {path.relative_to(STUDY_DIR)}"
        if path == self_path:
            continue
        text = raw.decode("utf-8")
        for pat in FORBIDDEN_PATTERNS:
            assert not re.search(pat, text), f"Forbidden pattern {pat!r} found in {path.relative_to(STUDY_DIR)}"


def test_sha256sums_complete_and_exact() -> None:
    sums_path = STUDY_DIR / "SHA256SUMS"
    entries: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, rel = line.split("  ", 1)
        entries[rel] = h
    disk_files = sorted(
        p.relative_to(STUDY_DIR).as_posix()
        for p in STUDY_DIR.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    )
    assert sorted(entries.keys()) == disk_files, "SHA256SUMS file list does not match directory exactly"
    for rel, expected in entries.items():
        actual = sha256_file(STUDY_DIR / rel)
        assert actual == expected, f"SHA256 mismatch for {rel}: {actual} != {expected}"


def main() -> None:
    tests = [
        test_required_files_exist,
        test_receipts_and_invariants,
        test_lf_hygiene_and_no_local_paths,
        test_sha256sums_complete_and_exact,
    ]
    for fn in tests:
        fn()
    print(f"[NK-COHOMOLOGY-02 TESTS OK] {len(tests)}/{len(tests)} checks passed.")


if __name__ == "__main__":
    main()
