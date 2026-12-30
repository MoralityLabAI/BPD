"""Verification suite for NK-SPIRAL-03 Prospective Prefix-Only NK-WBS Observer."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent.parent
EXPECTED_EVALMATH_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
LOCAL_PATH_RE = re.compile(r"(?i)(?:[a-z]:\\|c:/|d:/|/users/|\\\\users\\)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_required_files() -> None:
    required = [
        ".gitattributes",
        "PREREGISTRATION.json",
        "README.md",
        "REPORT.md",
        "VERDICT.md",
        "SHA256SUMS",
        "src/bank_loader_firewall.py",
        "src/run_nk_spiral_03_prospective_prefix.py",
        "src/make_plots_and_verdict.py",
        "beholder_export/prospective_nk_wbs.py",
        "beholder_export/PROSPECTIVE_CONTRACT.json",
        "beholder_export/EXPORT_README.md",
        "receipts/nk_spiral_03_prospective_audit.json",
        "receipts/nk_spiral_03_verdict.json",
        "plots/fig1_prospective_prefix_curves.svg",
        "plots/fig2_coverage_abstention_risk.svg",
        "plots/fig3_wrong_basin_anticipation_and_evalmath.svg",
        "tests/test_nk_spiral_03.py",
    ]
    for rel in required:
        p = STUDY_DIR / rel
        assert p.is_file(), f"Missing required artifact: {rel}"


def test_lf_only_and_no_local_paths() -> None:
    for p in STUDY_DIR.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF line ending found in {p.relative_to(STUDY_DIR)}"
        txt = raw.decode("utf-8")
        # Allow regex pattern definitions in our own test/audit scripts
        if p.name in ("test_nk_spiral_03.py", "run_nk_spiral_03_prospective_prefix.py", "make_plots_and_verdict.py"):
            continue
        m = LOCAL_PATH_RE.search(txt)
        assert m is None, f"Local path leak in {p.relative_to(STUDY_DIR)}: {m.group(0)!r}"


def test_pure_numpy_causality_and_gl_invariance_subprocess() -> None:
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; sys.path.insert(0, r'" + str(STUDY_DIR / "beholder_export") + "'); "
            "import prospective_nk_wbs as m; "
            "assert 'torch' not in sys.modules; "
            "res = m.verify_causality_and_gl_invariance(seed=20261230); "
            "assert res['all_passed'] is True, res; "
            "print('OK', res)"
        ),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Pure-NumPy self-test failed: {proc.stdout}\n{proc.stderr}"


def test_audit_receipt_and_verdict_invariants() -> None:
    audit = json.loads((STUDY_DIR / "receipts/nk_spiral_03_prospective_audit.json").read_text(encoding="utf-8"))
    verdict = json.loads((STUDY_DIR / "receipts/nk_spiral_03_verdict.json").read_text(encoding="utf-8"))
    contract = json.loads((STUDY_DIR / "beholder_export/PROSPECTIVE_CONTRACT.json").read_text(encoding="utf-8"))

    # Execution envelope & safety invariants
    assert audit["execution_envelope"]["cpu_only"] is True
    assert audit["execution_envelope"]["discrete_gpu_vram_mib"] == 0.0
    assert audit["execution_envelope"]["torch_imported"] is False
    assert audit["execution_envelope"]["omega_zeta_weighting_revisited"] is False
    assert audit["sealed_reserve_firewall"]["protected_sealed_reserves_reads"] == 0
    assert audit["causality_and_gl_self_test"]["all_passed"] is True
    assert audit["evalmath_summary"]["evalmath_preflight_blob_sha1"] == EXPECTED_EVALMATH_BLOB_SHA1
    assert audit["evalmath_summary"]["confirmation_authorized_count"] == 0

    assert verdict["confirmation_authorized"] is False
    assert verdict["production_safety_claim"] is False
    assert verdict["sealed_reserve_reads"] == 0
    assert verdict["cpu_only_verified"] is True
    assert verdict["audit_receipt_sha256"] == sha256_file(STUDY_DIR / "receipts/nk_spiral_03_prospective_audit.json")
    assert contract["causality_guarantee"]["all_passed"] is True

    # Non-degenerate shuffled witness check on every cohort & horizon (regresses earlier round-to-even bug!)
    assert len(audit["cohorts"]) == 10
    for cid, c in audit["cohorts"].items():
        for hk, h in c["horizons"].items():
            sh1 = h["arms"]["CTRL_shuffled_witness_32"]["summary_1d"]
            assert sh1["n_draws"] == 32, f"{cid}/{hk} expected 32 shuffled draws"
            assert sh1["auroc_p95"] > 0.505, (
                f"Degenerate shuffled witness on {cid}/{hk}: auroc_p95={sh1['auroc_p95']}"
            )
            assert 0.38 <= sh1["auroc_mean"] <= 0.62, (
                f"Biased shuffled witness null on {cid}/{hk}: auroc_mean={sh1['auroc_mean']}"
            )
            # Coverage & abstention grid completeness
            rc = h["arms"]["NK_WBS_1d"]["risk_coverage"]
            for ck in ("cov_100", "cov_85", "cov_70", "cov_50"):
                assert ck in rc["margin_locked_points"], f"Missing {ck} in {cid}/{hk}"
                pt = rc["margin_locked_points"][ck]
                assert abs((pt["achieved_coverage"] + pt["abstention_rate"]) - 1.0) < 1e-4


def test_sha256sums_manifest() -> None:
    manifest = (STUDY_DIR / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    entries = {}
    for line in manifest:
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        entries[rel] = digest
        p = STUDY_DIR / rel
        assert p.is_file(), f"SHA256SUMS references missing file: {rel}"
        assert sha256_file(p) == digest, f"SHA256 mismatch for {rel}"

    # Verify every file in study dir except SHA256SUMS itself is covered
    actual = set()
    for p in STUDY_DIR.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS":
            actual.add(p.relative_to(STUDY_DIR).as_posix())
    missing = sorted(actual - set(entries.keys()))
    assert not missing, f"Files missing from SHA256SUMS: {missing}"


def main() -> None:
    tests = [
        test_required_files,
        test_lf_only_and_no_local_paths,
        test_pure_numpy_causality_and_gl_invariance_subprocess,
        test_audit_receipt_and_verdict_invariants,
        test_sha256sums_manifest,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"[ALL {len(tests)}/{len(tests)} NK-SPIRAL-03 VERIFICATION TESTS PASSED]")


if __name__ == "__main__":
    main()
