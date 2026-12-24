#!/usr/bin/env python3
"""BLC-16 Hygiene Audit & Canonical LF SHA256SUMS.txt Manifest Generator."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent

FORBIDDEN_PATTERNS = [
    re.compile(r"[A-Za-z]:\\Users\\"),
    re.compile(r"/Users/"),
    re.compile(r"/home/[a-zA-Z0-9._-]+/"),
    re.compile(r"\bpatri\b", re.IGNORECASE),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
]

TEXT_SUFFIXES = {".md", ".py", ".json", ".txt", ".csv", ".yml", ".yaml", ".gitattributes"}


def iter_tracked_files() -> list[Path]:
    files: list[Path] = []
    for p in sorted(THIS_DIR.rglob("*")):
        if p.is_dir():
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        if p.name == "SHA256SUMS.txt":
            continue
        files.append(p)
    return files


def scan_hygiene(files: list[Path]) -> list[str]:
    violations: list[str] = []
    for p in files:
        if p.name == "generate_manifest.py" or p.name == "test_blc16.py":
            continue
        if p.suffix.lower() not in TEXT_SUFFIXES and p.name != ".gitattributes":
            continue
        raw = p.read_text(encoding="utf-8", errors="replace")
        for pat in FORBIDDEN_PATTERNS:
            m = pat.search(raw)
            if m:
                rel = p.relative_to(THIS_DIR).as_posix()
                violations.append(f"{rel}: matched forbidden pattern {pat.pattern!r}")
    return violations


def normalize_lf_and_hash(p: Path) -> str:
    data = p.read_bytes()
    if p.suffix.lower() in TEXT_SUFFIXES or p.name == ".gitattributes":
        if b"\r\n" in data:
            data = data.replace(b"\r\n", b"\n")
            p.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    files = iter_tracked_files()
    violations = scan_hygiene(files)
    if violations:
        print("HYGIENE AUDIT FAILED:", file=sys.stderr)
        for v in violations:
            print("  -", v, file=sys.stderr)
        return 1

    lines: list[str] = []
    total_bytes = 0
    for p in files:
        digest = normalize_lf_and_hash(p)
        total_bytes += p.stat().st_size
        rel = p.relative_to(THIS_DIR).as_posix()
        lines.append(f"{digest}  {rel}")

    manifest_path = THIS_DIR / "SHA256SUMS.txt"
    manifest_path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"Hygiene PASS (0 violations). Wrote {len(lines)} entries ({total_bytes / 1024:.1f} KiB) -> {manifest_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
