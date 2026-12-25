#!/usr/bin/env python3
"""Generate canonical LF SHA-256 manifest (`SHA256SUMS.txt`) and run path/secret hygiene audit for BLC-15."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = THIS_DIR / "SHA256SUMS.txt"

FORBIDDEN_PATTERNS = [
    re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    re.compile(r"/Users/patri\b", re.IGNORECASE),
    re.compile(r"C:/Users/patri", re.IGNORECASE),
    re.compile(r"\bhf_[A-Za-z0-9]{15,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"OneDrive\\Desktop\\hug\.txt", re.IGNORECASE),
]

TEXT_EXTS = {".py", ".md", ".json", ".txt", ".csv", ".gitattributes"}


def canonical_lf_bytes(path: Path) -> bytes:
    raw = path.read_bytes()
    if path.suffix.lower() in TEXT_EXTS or path.name == ".gitattributes":
        return raw.replace(b"\r\n", b"\n")
    return raw


def iter_tracked_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts:
            continue
        if p.name == "SHA256SUMS.txt":
            continue
        files.append(p)
    return files


def audit_hygiene(files: list[Path], root: Path) -> list[str]:
    issues: list[str] = []
    for p in files:
        if p.name == "generate_manifest.py":
            continue
        if p.suffix.lower() not in TEXT_EXTS and p.name != ".gitattributes":
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        rel = p.relative_to(root).as_posix()
        for pat in FORBIDDEN_PATTERNS:
            m = pat.search(text)
            if m:
                issues.append(f"{rel}: matched forbidden pattern `{pat.pattern}` ({m.group(0)!r})")
    return issues


def main() -> int:
    files = iter_tracked_files(THIS_DIR)
    issues = audit_hygiene(files, THIS_DIR)
    if issues:
        print("HYGIENE AUDIT FAILED:", file=sys.stderr)
        for line in issues:
            print("  -", line, file=sys.stderr)
        return 1

    lines: list[str] = []
    total_bytes = 0
    for p in files:
        data = canonical_lf_bytes(p)
        total_bytes += len(data)
        digest = hashlib.sha256(data).hexdigest()
        rel = p.relative_to(THIS_DIR).as_posix()
        lines.append(f"{digest}  {rel}")

    MANIFEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {MANIFEST_PATH.name}: {len(lines)} files, {total_bytes:,} bytes ({total_bytes / (1024 * 1024):.2f} MiB), 0 hygiene issues.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
