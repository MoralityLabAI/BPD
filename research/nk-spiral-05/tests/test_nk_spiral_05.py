"""Verification suite for NK-SPIRAL-05 Selective EBR/Loop Control on 108 Fresh Nanbeige 4.3-3B XDNA2 NPU Roots."""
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
        "src/ebr_module_cpu.py",
        "src/fresh_control_generator.py",
        "src/run_live_control_npu.py",
        "src/evaluate_control_policies.py",
        "src/make_plots_and_verdict.py",
        "receipts/frozen_control_manifest.json",
        "receipts/live_pre_terminal_control_decisions.jsonl",
        "receipts/live_control_outcomes.jsonl",
        "receipts/live_control_npu_receipt.json",
        "receipts/nk_spiral_05_control_evaluation.json",
        "receipts/nk_spiral_05_verdict.json",
        "plots/fig1_solve_rate_vs_extra_forwards.svg",
        "plots/fig2_solve_gain_per_extra_forward.svg",
        "plots/fig3_ood_control_and_evalmath.svg",
        "tests/test_nk_spiral_05.py",
    ]
    for rel in required:
        assert (STUDY_DIR / rel).is_file(), f"Missing artifact: {rel}"


def test_lf_only_and_no_local_paths() -> None:
    skip = {"test_nk_spiral_05.py", "run_live_control_npu.py", "evaluate_control_policies.py", "make_plots_and_verdict.py"}
    for p in STUDY_DIR.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF in {p.relative_to(STUDY_DIR)}"
        if p.name in skip:
            continue
        m = LOCAL_PATH_RE.search(raw.decode("utf-8"))
        assert m is None, f"Local path leak in {p.relative_to(STUDY_DIR)}: {m.group(0)!r}"


def test_pure_numpy_observer_self_test() -> None:
    cmd = [
        sys.executable, "-c",
        (
            "import sys; sys.path.insert(0, r'" + str(STUDY_DIR / "beholder_export") + "'); "
            "import prospective_nk_wbs as m; assert 'torch' not in sys.modules; "
            "res = m.verify_causality_and_gl_invariance(seed=20261230); assert res['all_passed'] is True, res"
        ),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Self-test failed: {proc.stdout}\n{proc.stderr}"


def test_cryptographic_hash_chain_and_4stage_causality() -> None:
    rec = STUDY_DIR / "receipts"
    fm_bytes = (rec / "frozen_control_manifest.json").read_bytes()
    fm = json.loads(fm_bytes.decode("utf-8"))
    rr = json.loads((rec / "live_control_npu_receipt.json").read_text(encoding="utf-8"))
    ev = json.loads((rec / "nk_spiral_05_control_evaluation.json").read_text(encoding="utf-8"))
    vd = json.loads((rec / "nk_spiral_05_verdict.json").read_text(encoding="utf-8"))

    assert rr["discrete_gpu_vram_mib"] == 0.0
    assert rr["cuda_initialized"] is False
    assert rr["sealed_reserve_firewall"]["protected_sealed_reserves_reads"] == 0
    assert rr["disjointness_audit"]["verdict"] == "ACCEPT_DISJOINT_AND_SEALED"
    assert rr["disjointness_audit"]["sealed_confirm_64r_evaluated"] is False
    assert ev["evaluator_cpu_only"] is True
    assert ev["torch_imported_in_evaluator"] is False
    assert ev["evalmath_summary"]["evalmath_preflight_blob_sha1"] == EXPECTED_EVALMATH_BLOB_SHA1
    assert ev["evalmath_summary"]["confirmation_authorized_count"] == 0
    assert vd["confirmation_authorized"] is False
    assert vd["production_safety_claim"] is False
    assert vd["evaluation_receipt_sha256"] == sha256_file(rec / "nk_spiral_05_control_evaluation.json")

    prev = hashlib.sha256(fm_bytes).hexdigest()
    assert prev == rr["hash_chain_anchor_sha256"]
    ts_frozen = int(fm["frozen_before_fresh_monotonic_ns"])
    dec_ts: dict[int, dict[int, int]] = {}
    n_dec = 0
    for line in (rec / "live_pre_terminal_control_decisions.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        assert row["prev_sha256"] == prev
        got = row.pop("row_sha256")
        calc = hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        assert got == calc
        prev = got
        dec_ts.setdefault(int(row["play_idx"]), {})[int(row["horizon_t"])] = int(row["ts_monotonic_ns"])
        n_dec += 1
    assert n_dec == 1296 and prev == rr["hash_chain_head_sha256"]

    outcomes = [json.loads(l) for l in (rec / "live_control_outcomes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(outcomes) == 432
    for o in outcomes:
        pi = int(o["play_idx"])
        tm = dec_ts[pi]
        assert ts_frozen < tm[1] < tm[3] <= tm[4] < int(o["ts_stage3_ns"]) < int(o["ts_stage4_ns"])


def test_sha256sums() -> None:
    lines = [l for l in (STUDY_DIR / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if l.strip()]
    seen = set()
    for line in lines:
        want, rel = line.split("  ", 1)
        p = STUDY_DIR / rel
        assert p.is_file() and sha256_file(p) == want, f"SHA256 mismatch: {rel}"
        seen.add(rel)
    actual = {
        p.relative_to(STUDY_DIR).as_posix()
        for p in STUDY_DIR.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS"
    }
    assert actual == seen


def main() -> None:
    for fn in (
        test_required_files,
        test_lf_only_and_no_local_paths,
        test_pure_numpy_observer_self_test,
        test_cryptographic_hash_chain_and_4stage_causality,
        test_sha256sums,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("[ALL 5/5 NK-SPIRAL-05 VERIFICATION TESTS PASSED]")


if __name__ == "__main__":
    main()
