#!/usr/bin/env python3
"""Offline WP1 Integrity, Receipt SHA-256, Custody & Zero-Leak Verifier for BAE-05-NANBEIGE."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"

SECRET_OR_PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:\\Users\\"),
    re.compile(r"[A-Za-z]:\\models\\"),
    re.compile(r"[A-Za-z]:\\bae0"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
]


def verify_all() -> None:
    prereg_path = HERE / "PREREGISTRATION.json"
    assert prereg_path.is_file(), "PREREGISTRATION.json missing!"
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))

    # 1. Verify self-hash of PREREGISTRATION.json
    saved_sha = prereg.pop("preregistration_sha256")
    recomputed = hashlib.sha256(json.dumps(prereg, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    assert saved_sha == recomputed, f"PREREGISTRATION self-hash mismatch: {saved_sha} != {recomputed}"

    # 2. Verify every locked receipt SHA-256
    for rel, expected in prereg["locked_receipt_sha256s"].items():
        p = RECEIPTS_DIR / rel
        assert p.is_file(), f"Missing receipt {rel}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"Receipt hash mismatch for {rel}: {actual} != {expected}"

    # 3. Verify prospective Nanbeige & confirmation seals strictly untouched
    assert prereg["prospective_nanbeige_opened"] is False
    assert prereg["confirmation_cohort_opened"] is False
    assert prereg["base_weight_updates"] == 0

    conf_manifest = json.loads((RECEIPTS_DIR / "splits" / "confirmation_sealed_manifest.json").read_text(encoding="utf-8"))
    assert conf_manifest["sealed"] is True and conf_manifest["evaluated"] is False

    cal_blind = json.loads((RECEIPTS_DIR / "splits" / "calibration_readout_blind.json").read_text(encoding="utf-8"))
    assert cal_blind["gold_labels_stripped"] is True
    for item in cal_blind["items"]:
        assert "gt_answer" not in item and "gt_label" not in item

    # 4. Scan ALL text/json/md/py files in experiment dir for local path or token leaks
    leaks: list[str] = []
    for f in sorted(HERE.rglob("*")):
        if not f.is_file() or "__pycache__" in str(f) or f.suffix not in (".py", ".json", ".md", ".txt"):
            continue
        txt = f.read_text(encoding="utf-8", errors="replace")
        for pat in SECRET_OR_PATH_PATTERNS:
            # Allow the regex definitions inside verify_wp1_lock.py itself
            if f.name == "verify_wp1_lock.py":
                continue
            if pat.search(txt):
                leaks.append(f"{f.relative_to(HERE)} matched {pat.pattern}")
    assert not leaks, f"Local path / secret leaks detected: {leaks}"

    print(
        f"BAE-05-NANBEIGE WP1 VERIFICATION OK: {len(prereg['locked_receipt_sha256s'])} receipts verified, "
        f"prereg_sha256={saved_sha[:16]}, prospective_opened=False, ZERO_LEAKS_FOUND."
    )


if __name__ == "__main__":
    verify_all()
