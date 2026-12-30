"""Verification suite for NK-SPIRAL-04 Live Prospective Forecasting on Fresh Nanbeige 4.3-3B XDNA2 NPU Roots."""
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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_required_files() -> None:
    required = [
        ".gitattributes",
        "PREREGISTRATION.json",
        "README.md",
        "REPORT.md",
        "VERDICT.md",
        "SHA256SUMS",
        "configs/sealed_cohort_exclusions.json",
        "beholder_export/prospective_nk_wbs.py",
        "src/bank_loader_firewall.py",
        "src/fresh_stagecraft_generator.py",
        "src/freeze_observers_and_run_fresh_npu.py",
        "src/evaluate_fresh_prospective_run.py",
        "src/make_plots_and_verdict.py",
        "receipts/frozen_observers_manifest.json",
        "receipts/live_pre_terminal_forecasts.jsonl",
        "receipts/live_terminal_outcomes.jsonl",
        "receipts/live_npu_run_receipt.json",
        "receipts/nk_spiral_04_prospective_evaluation.json",
        "receipts/nk_spiral_04_verdict.json",
        "plots/fig1_fresh_live_prospective_curves.svg",
        "plots/fig2_fresh_coverage_abstention_and_ood.svg",
        "plots/fig3_fresh_resolve_vs_rw_and_evalmath.svg",
        "tests/test_nk_spiral_04.py",
    ]
    for rel in required:
        assert (STUDY_DIR / rel).is_file(), f"Missing artifact: {rel}"


def test_lf_only_and_no_local_paths() -> None:
    skip_regex = {"test_nk_spiral_04.py", "freeze_observers_and_run_fresh_npu.py", "evaluate_fresh_prospective_run.py", "make_plots_and_verdict.py"}
    for p in STUDY_DIR.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF in {p.relative_to(STUDY_DIR)}"
        if p.name in skip_regex:
            continue
        m = LOCAL_PATH_RE.search(raw.decode("utf-8"))
        assert m is None, f"Local path leak in {p.relative_to(STUDY_DIR)}: {m.group(0)!r}"


def test_pure_numpy_observer_causality_and_gl_invariance() -> None:
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; sys.path.insert(0, r'" + str(STUDY_DIR / "beholder_export") + "'); "
            "import prospective_nk_wbs as m; "
            "assert 'torch' not in sys.modules; "
            "res = m.verify_causality_and_gl_invariance(seed=20261230); "
            "assert res['all_passed'] is True, res"
        ),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Self-test failed: {proc.stdout}\n{proc.stderr}"


def test_cryptographic_hash_chain_and_physical_causality() -> None:
    rec = STUDY_DIR / "receipts"
    fm_bytes = (rec / "frozen_observers_manifest.json").read_bytes()
    fm = json.loads(fm_bytes.decode("utf-8"))
    rr = json.loads((rec / "live_npu_run_receipt.json").read_text(encoding="utf-8"))
    ev = json.loads((rec / "nk_spiral_04_prospective_evaluation.json").read_text(encoding="utf-8"))
    vd = json.loads((rec / "nk_spiral_04_verdict.json").read_text(encoding="utf-8"))

    # Safety, firewall, and NPU invariants
    assert rr["discrete_gpu_vram_mib"] == 0.0
    assert rr["cuda_initialized"] is False
    assert rr["sealed_reserve_firewall"]["protected_sealed_reserves_reads"] == 0
    assert rr["disjointness_audit"]["verdict"] == "ACCEPT_DISJOINT_AND_SEALED"
    assert rr["disjointness_audit"]["sealed_confirm_64r_evaluated"] is False
    assert rr["phase0_parity_audit"]["parity_passed"] is True
    assert ev["evaluator_cpu_only"] is True
    assert ev["torch_imported_in_evaluator"] is False
    assert ev["evalmath_summary"]["evalmath_preflight_blob_sha1"] == EXPECTED_EVALMATH_BLOB_SHA1
    assert ev["evalmath_summary"]["confirmation_authorized_count"] == 0
    assert vd["confirmation_authorized"] is False
    assert vd["production_safety_claim"] is False
    assert vd["evaluation_receipt_sha256"] == sha256_file(rec / "nk_spiral_04_prospective_evaluation.json")

    # Re-verify full 2400-line SHA-256 hash chain & 480/480 monotonic pre-terminal timestamps
    prev = hashlib.sha256(fm_bytes).hexdigest()
    assert prev == rr["hash_chain_anchor_sha256"]
    ts_frozen = int(fm["frozen_before_fresh_monotonic_ns"])
    fc_ts: dict[int, dict[int, int]] = {}
    n_lines = 0
    for line in (rec / "live_pre_terminal_forecasts.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        assert row["prev_sha256"] == prev
        got = row.pop("row_sha256")
        calc = hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        assert got == calc
        prev = got
        fc_ts.setdefault(int(row["play_idx"]), {})[int(row["horizon_t"])] = int(row["ts_monotonic_ns"])
        n_lines += 1
    assert n_lines == 2400 and prev == rr["hash_chain_head_sha256"]

    outcomes = [json.loads(l) for l in (rec / "live_terminal_outcomes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(outcomes) == 480
    for o in outcomes:
        pi = int(o["play_idx"])
        tmap = fc_ts[pi]
        assert ts_frozen < tmap[0] <= tmap[1] < tmap[2] <= tmap[3] <= tmap[4] < int(o["ts_terminal_ns"])

    # Non-degenerate shuffled witness null check
    for cid, c in ev["cohorts"].items():
        for hk, h in c["horizons"].items():
            sh = h["arms"]["CTRL_shuffled_witness_32"]["summary_1d"]
            assert sh["n_draws"] == 32
            assert sh["auroc_p95"] > 0.505, f"Degenerate sham on {cid}/{hk}"
            assert 0.35 <= sh["auroc_mean"] <= 0.65, f"Biased sham on {cid}/{hk}"


def test_sha256sums() -> None:
    lines = [l for l in (STUDY_DIR / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if l.strip()]
    seen = set()
    for line in lines:
        want, rel = line.split("  ", 1)
        p = STUDY_DIR / rel
        assert p.is_file(), f"Missing file in SHA256SUMS: {rel}"
        assert sha256_file(p) == want, f"SHA256 mismatch: {rel}"
        seen.add(rel)
    actual = {
        p.relative_to(STUDY_DIR).as_posix()
        for p in STUDY_DIR.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS"
    }
    assert actual == seen, f"SHA256SUMS coverage mismatch: diff={actual ^ seen}"


def main() -> None:
    for fn in (
        test_required_files,
        test_lf_only_and_no_local_paths,
        test_pure_numpy_observer_causality_and_gl_invariance,
        test_cryptographic_hash_chain_and_physical_causality,
        test_sha256sums,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("[ALL 5/5 NK-SPIRAL-04 VERIFICATION TESTS PASSED]")


if __name__ == "__main__":
    main()
