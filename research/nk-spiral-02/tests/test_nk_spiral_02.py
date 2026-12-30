"""Verification suite for NK-SPIRAL-02 Lean receipt, CPU empirical receipts, EvalMath parity, Beholder export, hygiene & SHA256SUMS."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent.parent
EXPECTED_EVALMATH_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
FORBIDDEN_PATTERNS = [
    r"C:\\Users\\",
    r"C:/Users/",
    r"D:\\centipede_blc_bae_01_cache",
    r"D:\\bonsai-npu-models",
    r"D:\\nietzsche_key_01_work",
    r"D:\\BPD-nk-spiral-02",
    r"ghp_[A-Za-z0-9]{20,}",
    r"hf_[A-Za-z0-9]{20,}",
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_required_files_exist() -> None:
    required = [
        "README.md",
        "REPORT.md",
        "VERDICT.md",
        "THEORY.md",
        "PROOFS.md",
        "PREREGISTRATION.json",
        ".gitattributes",
        "SHA256SUMS",
        "formal/lean-toolchain",
        "formal/lakefile.toml",
        "formal/NkSpiral02.lean",
        "formal/NkSpiral02/SemanticTransport.lean",
        "src/bank_loader_firewall.py",
        "src/run_nk_spiral_02_cpu_audit.py",
        "src/make_plots_and_verdict.py",
        "beholder_export/nk_wbs_observable.py",
        "beholder_export/OBSERVABLE_CONTRACT.json",
        "beholder_export/EXPORT_README.md",
        "receipts/lean_audit_receipt.json",
        "receipts/nk_spiral_02_cpu_audit.json",
        "receipts/nk_spiral_02_verdict.json",
        "plots/fig1_leaky_decomp_and_wrong_basin.svg",
        "plots/fig2_oof_generalization_and_cross_arch.svg",
        "plots/fig3_t2_purity_evalmath_and_ladder.svg",
        "tests/test_nk_spiral_02.py",
    ]
    for rel in required:
        assert (STUDY_DIR / rel).is_file(), f"Missing file: {rel}"


def _strip_lean_comments(src: str) -> str:
    """Strip nested Lean /- ... -/ block comments and -- line comments."""
    out: list[str] = []
    i, n, depth = 0, len(src), 0
    while i < n:
        if src[i : i + 2] == "/-":
            depth += 1
            i += 2
        elif depth > 0 and src[i : i + 2] == "-/":
            depth -= 1
            i += 2
        elif depth == 0 and src[i : i + 2] == "--":
            while i < n and src[i] != "\n":
                i += 1
        elif depth == 0:
            out.append(src[i])
            i += 1
        else:
            i += 1
    return "".join(out)


def test_lean_source_and_receipt() -> None:
    lean_src = (STUDY_DIR / "formal/NkSpiral02/SemanticTransport.lean").read_text(encoding="utf-8")
    code_only = _strip_lean_comments(lean_src)
    assert "set_option autoImplicit false" in code_only
    for line in code_only.splitlines():
        stripped = line.strip()
        assert not re.search(r"\b(sorry|admit|native_decide)\b", stripped), f"Forbidden token in Lean: {line}"
        assert not re.match(r"^axiom\b", stripped), f"Custom axiom in Lean: {line}"

    lr = json.loads((STUDY_DIR / "receipts/lean_audit_receipt.json").read_text(encoding="utf-8"))
    assert len(lr["stdout"]) >= 25
    assert lr["sorry_free_verified"] is True
    assert lr["admit_free_verified"] is True
    assert lr["custom_axioms_count"] == 0
    assert lr["lake_build_exit_code"] == 0
    assert lr["direct_lean_exit_code"] == 0


def test_cpu_receipts_and_evalmath() -> None:
    v = json.loads((STUDY_DIR / "receipts/nk_spiral_02_verdict.json").read_text(encoding="utf-8"))
    c = json.loads((STUDY_DIR / "receipts/nk_spiral_02_cpu_audit.json").read_text(encoding="utf-8"))

    assert v["confirmation_authorized"] is False
    assert v["confirmation_splits_opened"] is False
    assert v["protected_sealed_reserves_reads"] == 0
    assert v["production_safety_claim"] is False
    assert v["cryptanalytic_content"] is False
    assert v["omega_zeta_weighting_revisited"] is False
    assert v["compute_envelope"]["cpu_only"] is True
    assert v["compute_envelope"]["discrete_gpu_vram_mib"] == 0.0
    assert v["compute_envelope"]["new_gpu_runs"] == 0
    assert v["evalmath_overall"]["evalmath_preflight_blob_sha1"] == EXPECTED_EVALMATH_SHA1
    assert v["evalmath_overall"]["ready"] == 0
    assert v["evalmath_overall"]["total"] == 11
    assert v["evalmath_overall"]["all_blocked"] is True

    fw = c.get("sealed_reserve_firewall") or c.get("execution_envelope", {}).get("sealed_reserve_firewall") or {}
    assert fw.get("protected_sealed_reserves_reads") == 0
    assert EXPECTED_EVALMATH_SHA1 in (STUDY_DIR / "receipts/nk_spiral_02_cpu_audit.json").read_text(encoding="utf-8")

    for rel, exp in v["component_receipt_sha256"].items():
        assert sha256_file(STUDY_DIR / rel) == exp, f"Component hash mismatch for {rel}"

    em_dir = STUDY_DIR / "receipts/evalmath"
    pfs = sorted(em_dir.glob("*_preflight.json"))
    ins = sorted(em_dir.glob("*_input.json"))
    assert len(pfs) == 11 and len(ins) == 11
    for pf in pfs:
        doc = json.loads(pf.read_text(encoding="utf-8"))
        assert doc["schema"] == "EvalMath/mechinterp-power-report/v2"
        assert doc["statistical_gate"] == "BLOCKED"
        assert doc["confirmation_authorized"] is False


def test_beholder_export_pure_numpy_invariance() -> None:
    """Verify beholder_export/nk_wbs_observable.py runs pure NumPy and passes built-in O(d)/GL(r) invariance audit."""
    export_dir = STUDY_DIR / "beholder_export"
    code = (
        "import sys; sys.path.insert(0, r'" + str(export_dir) + "'); "
        "import nk_wbs_observable as m; "
        "assert 'torch' not in sys.modules and 'sklearn' not in sys.modules; "
        "res = m.verify_invariances(seed=20261230); "
        "assert res['all_invariances_pass'] is True, res; "
        "print('EXPORT_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "EXPORT_OK" in proc.stdout, f"Export check failed: {proc.stderr}\n{proc.stdout}"


def test_hygiene_lf_and_sha256sums() -> None:
    self_p = Path(__file__).resolve()
    for p in sorted(STUDY_DIR.rglob("*")):
        if not p.is_file():
            continue
        assert "__pycache__" not in p.parts and ".lake" not in p.parts, f"Build artifact left in repo: {p}"
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {p.relative_to(STUDY_DIR)}"
        if p == self_p:
            continue
        txt = raw.decode("utf-8")
        for pat in FORBIDDEN_PATTERNS:
            assert not re.search(pat, txt), f"Forbidden pattern {pat!r} in {p.relative_to(STUDY_DIR)}"

    entries = {}
    for ln in (STUDY_DIR / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        h, rel = ln.split("  ", 1)
        entries[rel] = h
    disk = sorted(
        p.relative_to(STUDY_DIR).as_posix()
        for p in STUDY_DIR.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    )
    assert sorted(entries.keys()) == disk, "SHA256SUMS file list mismatch"
    for rel, exp in entries.items():
        assert sha256_file(STUDY_DIR / rel) == exp, f"SHA256 mismatch: {rel}"


def main() -> None:
    tests = [
        test_required_files_exist,
        test_lean_source_and_receipt,
        test_cpu_receipts_and_evalmath,
        test_beholder_export_pure_numpy_invariance,
        test_hygiene_lf_and_sha256sums,
    ]
    for fn in tests:
        fn()
    print(f"[NK-SPIRAL-02 TESTS OK] {len(tests)}/{len(tests)} checks passed.")


if __name__ == "__main__":
    main()
