"""Verification suite for NK-SPIRAL-BEHOLDER-GPU-01 receipts, EvalMath parity, firewall, hygiene & SHA256SUMS."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent.parent
EXPECTED_EVALMATH_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
FORBIDDEN_PATTERNS = [
    r"C:\\Users\\",
    r"C:/Users/",
    r"D:\\centipede_blc_bae_01_cache",
    r"D:\\bonsai-npu-models",
    r"D:\\nk_gdl_02_work",
    r"D:\\nietzsche_key_01_work",
    r"D:\\BPD-nk-spiral-beholder-gpu-01",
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
        "PREREGISTRATION.json",
        ".gitattributes",
        "SHA256SUMS",
        "src/bank_loader_firewall.py",
        "src/run_part_a_nk_spiral_gpu.py",
        "src/run_part_b_beholder_transfer_gpu.py",
        "src/make_plots_and_verdict.py",
        "receipts/part_a_nk_spiral_real_gpu.json",
        "receipts/part_b_beholder_transfer_gpu.json",
        "receipts/nk_spiral_beholder_gpu_01_verdict.json",
        "plots/fig1_part_a_nk_spiral_real_gpu.svg",
        "plots/fig2_part_b_canonical_transfer_gpu.svg",
        "plots/fig3_t1_t2_abstention_evalmath.svg",
        "tests/test_nk_spiral_beholder_gpu_01.py",
    ]
    for rel in required:
        assert (STUDY_DIR / rel).is_file(), f"Missing file: {rel}"


def test_receipts_and_evalmath_parity() -> None:
    v = json.loads((STUDY_DIR / "receipts/nk_spiral_beholder_gpu_01_verdict.json").read_text(encoding="utf-8"))
    pa = json.loads((STUDY_DIR / "receipts/part_a_nk_spiral_real_gpu.json").read_text(encoding="utf-8"))
    pb = json.loads((STUDY_DIR / "receipts/part_b_beholder_transfer_gpu.json").read_text(encoding="utf-8"))

    assert v["confirmation_authorized"] is False
    assert v["confirmation_splits_opened"] is False
    assert v["protected_sealed_reserves_reads"] == 0
    assert v["production_safety_claim"] is False
    assert v["cryptanalytic_content"] is False
    assert v["evalmath_overall"]["evalmath_preflight_blob_sha1"] == EXPECTED_EVALMATH_SHA1
    assert v["evalmath_overall"]["ready"] == 0
    assert v["evalmath_overall"]["total"] == 17
    assert v["evalmath_overall"]["all_blocked"] is True

    # Verify firewall zero sealed reads in both Part A and Part B receipts
    assert pa["sealed_reserve_firewall"]["protected_sealed_reserves_reads"] == 0
    assert pb["execution_envelope"]["sealed_reserve_firewall"]["protected_sealed_reserves_reads"] == 0
    assert EXPECTED_EVALMATH_SHA1 in (STUDY_DIR / "receipts/part_b_beholder_transfer_gpu.json").read_text(encoding="utf-8")

    for rel, expected in v["component_receipt_sha256"].items():
        actual = sha256_file(STUDY_DIR / rel)
        assert actual == expected, f"Component hash mismatch for {rel}"

    em_dir = STUDY_DIR / "receipts/evalmath"
    pfs = sorted(em_dir.glob("*_preflight.json"))
    ins = sorted(em_dir.glob("*_input.json"))
    assert len(pfs) == 17 and len(ins) == 17
    for pf in pfs:
        doc = json.loads(pf.read_text(encoding="utf-8"))
        assert doc["schema"] == "EvalMath/mechinterp-power-report/v2"
        assert doc["statistical_gate"] == "BLOCKED"
        assert doc["confirmation_authorized"] is False


def test_hygiene_and_lf() -> None:
    self_p = Path(__file__).resolve()
    plot_script = (STUDY_DIR / "src/make_plots_and_verdict.py").resolve()
    for p in sorted(STUDY_DIR.rglob("*")):
        if not p.is_file():
            continue
        assert "__pycache__" not in p.parts
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF in {p.relative_to(STUDY_DIR)}"
        if p in (self_p, plot_script):
            continue
        txt = raw.decode("utf-8")
        for pat in FORBIDDEN_PATTERNS:
            assert not re.search(pat, txt), f"Forbidden pattern {pat!r} in {p.relative_to(STUDY_DIR)}"


def test_sha256sums() -> None:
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
    assert sorted(entries.keys()) == disk
    for rel, exp in entries.items():
        assert sha256_file(STUDY_DIR / rel) == exp, f"SHA256 mismatch: {rel}"


def main() -> None:
    for fn in (test_required_files_exist, test_receipts_and_evalmath_parity, test_hygiene_and_lf, test_sha256sums):
        fn()
    print("[NK-SPIRAL-BEHOLDER-GPU-01 TESTS OK] 4/4 checks passed.")


if __name__ == "__main__":
    main()
