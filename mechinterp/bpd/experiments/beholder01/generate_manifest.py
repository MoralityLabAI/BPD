#!/usr/bin/env python3
"""Generate deterministic SHA256SUMS.txt and enforce hygiene/integrity for BEHOLDER-01.

Checks:
  1. Verifies `evalmath_preflight.py` exact git blob SHA-1 == `bc45006d675378ab963aae42dd3270939e25e150`.
  2. Verifies all required BEHOLDER-01 code, docs, receipts, and sample shards exist.
  3. Verifies zero local absolute paths (`C:\\Users`, `D:\\`, `E:\\`), secrets, or restricted mentions.
  4. Verifies strict LF line endings on all text files except verbatim `evalmath_preflight.py`.
  5. Verifies total BEHOLDER-01 directory size <= 100 MB (direct Git commit policy).
  6. Writes deterministic LF-normalized `SHA256SUMS.txt`.

Never reads or touches any of the 13 protected sealed reserves.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

BEH_DIR = Path(__file__).resolve().parent
EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"

REQUIRED_FILES = [
    ".gitattributes",
    "README.md",
    "ROADMAP.md",
    "MILESTONE1_GRANT_BRIEF.md",
    "VERDICT.md",
    "eval_stats.py",
    "evalmath_preflight.py",
    "mam02_frontier.py",
    "hive_schema.py",
    "contributor_adapters.py",
    "bootstrap_beholder_e.py",
    "beholder_arch.py",
    "run_cpu_observer_qualification.py",
    "data_economics_and_codec_audit.py",
    "evalmath_beholder_gate.py",
    "generate_manifest.py",
    "test_beholder01.py",
    "receipts/beholder_e_bootstrap_registry.json",
    "receipts/hive_schema_adversarial_audit.json",
    "receipts/beholder_arch_sizing.json",
    "receipts/beholder_cpu_qualification.json",
    "receipts/data_economics_and_codec_audit.json",
    "receipts/evalmath_beholder_qualification.json",
]

FORBIDDEN_PATTERNS = [
    (r"C:\\" + r"Users\\", "local_windows_user_path"),
    (r"/Users/" + r"patri", "local_unix_user_path"),
    (r"D:\\" + r"bonsai-npu-models", "local_drive_model_path"),
    (r"D:\\" + r"BPD-", "local_drive_worktree_path"),
    (r"E:\\" + r"bae_corpus", "local_drive_staging_path"),
    (r"E:/" + r"bae_corpus", "local_drive_staging_posix_path"),
    (r"hf_" + r"[A-Za-z0-9]{20,}", "hf_token"),
    (r"ghp_" + r"[A-Za-z0-9]{20,}", "gh_token"),
    (r"edil" + r"medeiros", "restricted_external_contributor_mention"),
]

TEXT_EXTS = {".py", ".md", ".json", ".jsonl", ".txt", ".gitattributes"}
PATH_EXEMPT_SCRIPTS = {"generate_manifest.py"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def git_blob_sha1(p: Path) -> str:
    raw = p.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def main() -> None:
    missing = [rel for rel in REQUIRED_FILES if not (BEH_DIR / rel).is_file()]
    if missing:
        print("[BEHOLDER-01 Manifest] MISSING REQUIRED FILES:", missing)
        sys.exit(1)

    em_blob = git_blob_sha1(BEH_DIR / "evalmath_preflight.py")
    assert em_blob == EXPECTED_PREFLIGHT_BLOB_SHA1, (
        f"evalmath_preflight.py blob mismatch: {em_blob} != {EXPECTED_PREFLIGHT_BLOB_SHA1}"
    )

    files = sorted(
        p for p in BEH_DIR.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.name != "SHA256SUMS.txt"
        and not p.name.endswith(".pyc")
    )
    total_bytes = sum(p.stat().st_size for p in files)
    assert total_bytes <= 100 * 1024 * 1024, f"BEHOLDER-01 exceeds 100 MB: {total_bytes}"

    violations: list[str] = []
    crlf_files: list[str] = []
    for p in files:
        if p.suffix in TEXT_EXTS or p.name == ".gitattributes":
            raw = p.read_bytes()
            if p.name != "evalmath_preflight.py" and b"\r\n" in raw:
                crlf_files.append(p.relative_to(BEH_DIR).as_posix())
            txt = raw.decode("utf-8", errors="ignore")
            for pat, label in FORBIDDEN_PATTERNS:
                if p.name in PATH_EXEMPT_SCRIPTS and (label.startswith("local_") or label.startswith("restricted_")):
                    continue
                if re.search(pat, txt, flags=re.IGNORECASE):
                    violations.append(f"{p.relative_to(BEH_DIR).as_posix()}: {label}")

    if violations or crlf_files:
        print("[BEHOLDER-01 Hygiene] FAILED:", {"violations": violations, "crlf_files": crlf_files})
        sys.exit(1)

    lines = [f"{sha256_file(p)}  {p.relative_to(BEH_DIR).as_posix()}" for p in files]
    (BEH_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[BEHOLDER-01 Manifest] {len(files)} files hashed "
        f"({total_bytes / 1024:.1f} KiB, 0 hygiene violations, 0 CRLF, evalmath_preflight={em_blob[:8]}) -> SHA256SUMS.txt"
    )


if __name__ == "__main__":
    main()
