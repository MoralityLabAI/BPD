#!/usr/bin/env python3
"""Generate deterministic SHA256SUMS.txt and verify hygiene/integrity for POSITRON-02.

Checks:
  1. Verifies `evalmath_preflight.py` exact git blob SHA-1 == `bc45006d675378ab963aae42dd3270939e25e150`.
  2. Verifies all required POSITRON-02 deliverables and receipts exist.
  3. Verifies zero local absolute paths (`C:\\Users`, `D:\\`, `/Users/patri`), tokens,
     or restricted external contributor mentions in committed files.
  4. Verifies LF line endings across all text files (excluding verbatim `evalmath_preflight.py`).
  5. Verifies total POSITRON-02 directory size <= 100 MB (direct Git commit policy).
  6. Writes deterministic LF-normalized `SHA256SUMS.txt`.

STRICT RESERVE CUSTODY: Never reads or touches any of the five protected sealed reserves
(`nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `blc17_72world_reserve`,
`gauge05_conf_split_sealed`, `nk03_confirm_24`).
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

POS2_DIR = Path(__file__).resolve().parent
EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"

REQUIRED_FILES = [
    ".gitattributes",
    "README.md",
    "THEORY_AND_PROTOCOL.md",
    "VERDICT.md",
    "eval_stats.py",
    "evalmath_preflight.py",
    "mam02_frontier.py",
    "stagecraft_positron02_cohort.py",
    "collect_nanbeige_trajectories.py",
    "run_positron02_observers_and_audit.py",
    "generate_manifest.py",
    "test_positron02.py",
    "receipts/PREREGISTRATION_MANIFEST.json",
    "receipts/vramorama_lease_gate.json",
    "receipts/dry_run_collector_qualification.json",
    "receipts/positron02_audit_receipt.json",
    "receipts/splits/cal_readout_blind.json",
    "receipts/splits/dev_preflight_labeled.json",
    "receipts/splits/conf_fresh_sealed_manifest.json",
    "receipts/splits/split_disjointness_witness.json",
]

FORBIDDEN_PATTERNS = [
    (r"C:\\" + r"Users", "local_windows_user_path"),
    (r"D:\\" + r"[A-Za-z0-9_.\-]", "local_drive_d_path"),
    (r"/Users/" + r"patri", "local_unix_user_path"),
    (r"hf_" + r"[A-Za-z0-9]{20,}", "hf_token"),
    (r"ghp_" + r"[A-Za-z0-9]{20,}", "gh_token"),
    (r"github_pat_" + r"[A-Za-z0-9_]{20,}", "github_pat_token"),
    (r"edil" + r"medeiros", "restricted_external_contributor_mention"),
]

PATH_EXEMPT_SCRIPTS = {"generate_manifest.py"}
TEXT_SUFFIXES = {".py", ".md", ".json", ".txt", ".gitattributes"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def git_blob_sha1(p: Path) -> str:
    raw = p.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def main() -> None:
    missing = [rel for rel in REQUIRED_FILES if not (POS2_DIR / rel).is_file()]
    if missing:
        print("[POSITRON-02 Manifest] MISSING REQUIRED FILES:", missing)
        sys.exit(1)

    em_blob = git_blob_sha1(POS2_DIR / "evalmath_preflight.py")
    assert em_blob == EXPECTED_PREFLIGHT_BLOB_SHA1, (
        f"evalmath_preflight.py blob mismatch: {em_blob} != {EXPECTED_PREFLIGHT_BLOB_SHA1}"
    )

    files = sorted(
        p for p in POS2_DIR.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.name != "SHA256SUMS.txt"
        and not p.name.endswith(".pyc")
    )
    total_bytes = sum(p.stat().st_size for p in files)
    assert total_bytes <= 100 * 1024 * 1024, f"POSITRON-02 exceeds 100 MB: {total_bytes}"

    violations: list[str] = []
    for p in files:
        if p.suffix in TEXT_SUFFIXES or p.name == ".gitattributes":
            raw = p.read_bytes()
            if p.name != "evalmath_preflight.py" and b"\r\n" in raw:
                violations.append(f"{p.relative_to(POS2_DIR).as_posix()}: crlf_line_endings")
            txt = raw.decode("utf-8", errors="ignore")
            for pat, label in FORBIDDEN_PATTERNS:
                if p.name in PATH_EXEMPT_SCRIPTS and (label.startswith("local_") or label.startswith("restricted_")):
                    continue
                if re.search(pat, txt, flags=re.IGNORECASE):
                    violations.append(f"{p.relative_to(POS2_DIR).as_posix()}: {label}")

    if violations:
        print("[POSITRON-02 Hygiene] FAILED:", violations)
        sys.exit(1)

    lines = [f"{sha256_file(p)}  {p.relative_to(POS2_DIR).as_posix()}" for p in files]
    (POS2_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[POSITRON-02 Manifest] {len(files)} files hashed "
        f"({total_bytes / 1024:.1f} KiB, 0 hygiene violations, evalmath_preflight={em_blob[:8]}) -> SHA256SUMS.txt"
    )


if __name__ == "__main__":
    main()
