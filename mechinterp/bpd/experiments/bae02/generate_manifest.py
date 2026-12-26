#!/usr/bin/env python3
"""Generate deterministic SHA256SUMS.txt and verify BAE-02 hygiene & blob pins."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

BAE02_DIR = Path(__file__).resolve().parent
EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"

REQUIRED_FILES = [
    ".gitattributes",
    "README.md",
    "PROTOCOL.md",
    "VERDICT.md",
    "checkpoint_gate.py",
    "cohort_bae02.py",
    "observers.py",
    "synthetic_bae02_env.py",
    "interaction_stats.py",
    "fixture_extractor.py",
    "run_bae02_cpu_qualification.py",
    "run_bae02_tournament.py",
    "recurrent_extract_3050.py",
    "run_bae02_real_tournament.py",
    "eval_stats.py",
    "evalmath_preflight.py",
    "mam02_frontier.py",
    "generate_manifest.py",
    "test_bae02.py",
    "receipts/custody/checkpoint_custody_and_pins.json",
    "receipts/splits/bae02_obs_train.json",
    "receipts/splits/bae02_obs_dev.json",
    "receipts/splits/bae02_eval_holdout_manifest.json",
    "receipts/splits/bae02_split_disjointness_witness.json",
    "receipts/cpu_qualification/bae02_cpu_qualification_receipt.json",
    "receipts/stock_pilot/stock_qwen_pilot_receipt.json",
    "receipts/real_tournament/full_extraction_summary.json",
    "receipts/real_tournament/bae02_real_tournament_receipt.json",
    "receipts/real_tournament/bae02_3seed_stability_summary.json",
]

FORBIDDEN_PATTERNS = [
    (r"C:\\" + r"Users", "local_windows_user_path"),
    (r"D:\\" + r"[A-Za-z0-9_.\-]", "local_drive_d_path"),
    (r"E:\\" + r"[A-Za-z0-9_.\-]", "local_drive_e_path"),
    (r"/Users/" + r"patri", "local_unix_user_path"),
    (r"hf_" + r"[A-Za-z0-9]{20,}", "hf_token"),
    (r"ghp_" + r"[A-Za-z0-9]{20,}", "gh_token"),
    (r"github_pat_" + r"[A-Za-z0-9]{20,}", "github_pat_token"),
    (r"edil" + r"medeiros", "restricted_external_contributor_mention"),
]

PATH_EXEMPT = {"generate_manifest.py"}
TEXT_SUFFIXES = {".py", ".md", ".json", ".txt", ".gitattributes"}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_blob_sha1(p: Path) -> str:
    raw = p.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def main() -> int:
    missing = [rel for rel in REQUIRED_FILES if not (BAE02_DIR / rel).is_file()]
    if missing:
        print("[BAE-02 Manifest] MISSING FILES:", missing)
        return 1

    em_blob = git_blob_sha1(BAE02_DIR / "evalmath_preflight.py")
    assert em_blob == EXPECTED_PREFLIGHT_BLOB_SHA1, f"blob mismatch: {em_blob}"

    files = sorted(
        p for p in BAE02_DIR.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS.txt" and not p.name.endswith(".pyc")
    )
    total_bytes = sum(p.stat().st_size for p in files)
    assert total_bytes <= 100 * 1024 * 1024, f"Directory exceeds 100 MB: {total_bytes}"

    violations: list[str] = []
    for p in files:
        if p.suffix in TEXT_SUFFIXES or p.name == ".gitattributes":
            raw = p.read_bytes()
            if p.name != "evalmath_preflight.py" and b"\r\n" in raw:
                violations.append(f"CRLF line endings: {p.relative_to(BAE02_DIR).as_posix()}")
            if p.name not in PATH_EXEMPT:
                text = raw.decode("utf-8", errors="replace")
                for pat, label in FORBIDDEN_PATTERNS:
                    if re.search(pat, text):
                        violations.append(f"{label}: {p.relative_to(BAE02_DIR).as_posix()}")

    if violations:
        print("[BAE-02 Manifest] HYGIENE VIOLATIONS:")
        for v in violations:
            print(" ", v)
        return 1

    lines = [f"{sha256_file(p)}  {p.relative_to(BAE02_DIR).as_posix()}" for p in files]
    (BAE02_DIR / "SHA256SUMS.txt").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"[BAE-02 Manifest] OK: {len(files)} files, {total_bytes:,} bytes, evalmath_preflight={em_blob[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
