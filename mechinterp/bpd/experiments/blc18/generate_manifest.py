#!/usr/bin/env python3
r"""BLC-18 Hygiene Audit & Deterministic SHA256SUMS Manifest Generator.

Enforces before commit/push:
  1. Zero local user paths (`C:\Users`, `patri`, `D:\bonsai-npu-models` in committed receipts/docs),
     zero secrets/tokens, zero external contributor mentions/tags.
  2. Exact unmodified `evalmath_preflight.py` git blob SHA-1 (`bc45006d675378ab963aae42dd3270939e25e150`).
  3. Total BLC-18 artifact footprint <= 100 MB (GitHub repo budget).
  4. BLC-17's 72-world sealed reserve remains untouched (`evaluated: false`).
  5. Writes deterministic sorted `SHA256SUMS.txt` covering all BLC-18 deliverables & receipts.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

BLC18_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC18_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
MANIFEST_PATH = BLC18_DIR / "SHA256SUMS.txt"

FORBIDDEN_STRINGS = [
    re.compile(r"C:\\Users\\", re.IGNORECASE),
    re.compile(r"C:/Users/", re.IGNORECASE),
    re.compile(r"\bpatri\b", re.IGNORECASE),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    re.compile(r"edilmedeiros", re.IGNORECASE),
]

# Only runtime scripts that read env var default paths are excluded from the D:\bonsai literal check
ALLOW_RUNTIME_D_DRIVE = {"run_blc18_npu_check.py", "generate_manifest.py"}


def main() -> int:
    # 1. Verify EvalMath preflight blob SHA-1 untouched
    em_path = BLC18_DIR / "evalmath_preflight.py"
    em_bytes = em_path.read_bytes()
    em_blob = hashlib.sha1(f"blob {len(em_bytes)}\0".encode("ascii") + em_bytes).hexdigest()
    assert em_blob == "bc45006d675378ab963aae42dd3270939e25e150", f"evalmath_preflight.py modified: {em_blob}"

    # 2. Verify BLC-17 72-world sealed reserve still untouched
    sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
    assert sealed.get("evaluated") is False and len(sealed.get("records", [])) == 72, "BLC-17 sealed reserve tampered!"

    # 3. Walk all non-cache files under blc18/
    files: list[Path] = []
    total_bytes = 0
    hygiene_violations: list[str] = []

    for p in sorted(BLC18_DIR.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc" or p.name == "SHA256SUMS.txt":
            continue
        files.append(p)
        raw = p.read_bytes()
        total_bytes += len(raw)

        # Hygiene check on all text/json/md/py files
        if p.suffix.lower() in (".py", ".md", ".json", ".txt", ".gitattributes"):
            txt = raw.decode("utf-8", errors="replace")
            rel = p.relative_to(BLC18_DIR).as_posix()
            # Exclude this audit script's own regex patterns from self-triggering
            if p.name != "generate_manifest.py":
                for pat in FORBIDDEN_STRINGS:
                    if pat.search(txt):
                        hygiene_violations.append(f"{rel}: matched forbidden pattern {pat.pattern}")
                if p.name not in ALLOW_RUNTIME_D_DRIVE and "D:\\bonsai-npu-models" in txt:
                    hygiene_violations.append(f"{rel}: leaked local D:\\bonsai-npu-models path")

    assert total_bytes <= 100 * 1024 * 1024, f"BLC-18 size {total_bytes} exceeds 100 MB budget!"
    if hygiene_violations:
        print("HYGIENE VIOLATIONS DETECTED:", file=sys.stderr)
        for v in hygiene_violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    lines = []
    for p in files:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        rel = p.relative_to(BLC18_DIR).as_posix()
        lines.append(f"{digest}  {rel}")
    MANIFEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[BLC-18 Manifest] OK: {len(files)} files, {total_bytes / 1024:.1f} KiB, 0 hygiene violations, evalmath_blob={em_blob}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
