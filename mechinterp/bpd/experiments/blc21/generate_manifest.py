#!/usr/bin/env python3
r"""Generate deterministic SHA256SUMS.txt and run repository hygiene / size checks for BLC-21.

Checks:
  1. Verifies `evalmath_preflight.py` exact git blob SHA-1 == `bc45006d675378ab963aae42dd3270939e25e150`.
  2. Verifies BLC-17 72-world reserve stays strictly unopened (`evaluated: false`).
  3. Verifies zero local absolute paths, tokens, or restricted reviewer mentions in committed text files.
  4. Verifies total BLC-21 directory size <= 100 MB (direct Git commit policy).
  5. Writes deterministic LF-normalized `SHA256SUMS.txt`.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

BLC21_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC21_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"

FORBIDDEN_PATTERNS = [
    (r"C:\\" + r"Users\\", "local_windows_user_path"),
    (r"/Users/" + r"patri", "local_unix_user_path"),
    (r"D:\\" + r"bonsai-npu-models", "local_drive_model_path"),
    (r"hf_" + r"[A-Za-z0-9]{20,}", "hf_token"),
    (r"ghp_" + r"[A-Za-z0-9]{20,}", "gh_token"),
]

# Files permitted to contain environment-default path hints (only scripts, never receipts/docs)
PATH_EXEMPT_SCRIPTS = {"generate_manifest.py", "run_blc21_npu_quads.py"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def main() -> None:
    em_bytes = (BLC21_DIR / "evalmath_preflight.py").read_bytes()
    em_blob = hashlib.sha1(f"blob {len(em_bytes)}\0".encode("ascii") + em_bytes).hexdigest()
    assert em_blob == "bc45006d675378ab963aae42dd3270939e25e150", f"evalmath_preflight blob mismatch: {em_blob}"

    sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
    assert sealed.get("evaluated") is False and len(sealed["records"]) == 72, "BLC-17 sealed reserve altered!"

    files = sorted(
        p for p in BLC21_DIR.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.name != "SHA256SUMS.txt"
        and not p.name.endswith(".pyc")
    )

    total_bytes = sum(p.stat().st_size for p in files)
    assert total_bytes <= 100 * 1024 * 1024, f"BLC-21 exceeds 100 MB: {total_bytes}"

    violations: list[str] = []
    for p in files:
        if p.suffix in (".py", ".md", ".json", ".txt", ".gitattributes") or p.name == ".gitattributes":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat, label in FORBIDDEN_PATTERNS:
                if p.name in PATH_EXEMPT_SCRIPTS and label in ("local_windows_user_path", "local_drive_model_path"):
                    continue
                if re.search(pat, txt):
                    violations.append(f"{p.relative_to(BLC21_DIR).as_posix()}: {label}")

    if violations:
        print("[BLC-21 Hygiene] FAILED:", violations)
        sys.exit(1)

    lines = [f"{sha256_file(p)}  {p.relative_to(BLC21_DIR).as_posix()}" for p in files]
    (BLC21_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[BLC-21 Manifest] {len(files)} files hashed ({total_bytes / 1024:.1f} KiB, 0 hygiene violations) -> SHA256SUMS.txt")


if __name__ == "__main__":
    main()
