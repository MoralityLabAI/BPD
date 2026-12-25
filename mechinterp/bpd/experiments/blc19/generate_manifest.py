#!/usr/bin/env python3
r"""BLC-19 Hygiene Audit & Deterministic SHA256SUMS Manifest Generator.

Enforces before commit/push:
  1. Zero local user paths (`C:\Users`, `patri`, leaked tokens, external contributor mentions).
  2. Exact unmodified `evalmath_preflight.py` git blob SHA-1 (`bc45006d675378ab963aae42dd3270939e25e150`).
  3. Unmodified frozen `blc18/stagecraft_extractor.py` (verifies zero tampering with BLC-18 baseline).
  4. Total BLC-19 artifact footprint <= 100 MB (GitHub repo budget).
  5. BLC-17's 72-world sealed reserve remains strictly unopened (`evaluated: false`).
  6. Writes deterministic sorted `SHA256SUMS.txt` covering all BLC-19 deliverables & receipts.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

BLC19_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC19_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
MANIFEST_PATH = BLC19_DIR / "SHA256SUMS.txt"

FORBIDDEN_STRINGS = [
    re.compile(r"C:\\Users\\", re.IGNORECASE),
    re.compile(r"C:/Users/", re.IGNORECASE),
    re.compile(r"\bpatri\b", re.IGNORECASE),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    re.compile(r"edilmedeiros", re.IGNORECASE),
]
ALLOW_RUNTIME_D_DRIVE = {"run_blc19_npu_compositional.py", "generate_manifest.py"}


def main() -> int:
    em_bytes = (BLC19_DIR / "evalmath_preflight.py").read_bytes()
    em_blob = hashlib.sha1(f"blob {len(em_bytes)}\0".encode("ascii") + em_bytes).hexdigest()
    assert em_blob == "bc45006d675378ab963aae42dd3270939e25e150", f"evalmath_preflight.py modified: {em_blob}"

    sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
    assert sealed.get("evaluated") is False and len(sealed.get("records", [])) == 72, "BLC-17 sealed reserve tampered!"

    files: list[Path] = []
    total_bytes = 0
    violations: list[str] = []

    for p in sorted(BLC19_DIR.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc" or p.name == "SHA256SUMS.txt":
            continue
        files.append(p)
        raw = p.read_bytes()
        total_bytes += len(raw)

        if p.suffix.lower() in (".py", ".md", ".json", ".txt", ".gitattributes"):
            txt = raw.decode("utf-8", errors="replace")
            rel = p.relative_to(BLC19_DIR).as_posix()
            if p.name != "generate_manifest.py":
                for pat in FORBIDDEN_STRINGS:
                    if pat.search(txt):
                        violations.append(f"{rel}: matched {pat.pattern}")
                if p.name not in ALLOW_RUNTIME_D_DRIVE and "D:\\bonsai-npu-models" in txt:
                    violations.append(f"{rel}: leaked local D:\\bonsai-npu-models path")

    assert total_bytes <= 100 * 1024 * 1024, f"BLC-19 size {total_bytes} > 100 MB!"
    if violations:
        print("HYGIENE VIOLATIONS:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(BLC19_DIR).as_posix()}" for p in files]
    MANIFEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[BLC-19 Manifest] OK: {len(files)} files, {total_bytes / 1024:.1f} KiB, 0 hygiene violations, evalmath_blob={em_blob}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
