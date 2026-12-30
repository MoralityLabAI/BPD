#!/usr/bin/env python3
"""Offline integrity audit for BAE-CORPUS-01 (zero GPU, zero sealed cohort reads)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    # 1. Verify pinned EvalMath preflight git blob SHA-1.
    blob = subprocess.check_output(
        ["git", "hash-object", str(HERE / "evalmath_preflight.py")],
        text=True,
    ).strip()
    assert blob == "bc45006d675378ab963aae42dd3270939e25e150", f"Bad EvalMath blob: {blob}"

    # 2. Verify data farm manifest disjointness and zero dedup collisions.
    dfm = json.loads((HERE / "data_farm_manifest.json").read_text(encoding="utf-8"))
    assert dfm["seed_band_disjointness"]["all_disjoint"] is True
    assert dfm["within_active_prompt_collisions"] == 0
    assert dfm["sealed_prompt_overlap"] == 0

    # 3. Verify Astra manifest & immutable shard manifest structure.
    astra = json.loads((HERE / "ASTRA_MANIFEST.json").read_text(encoding="utf-8"))
    assert astra["effective_n_rule"].startswith("independent_roots_only")
    assert astra["coordinate_contract"]["intermediate_semantic_label_assumed"] is False
    assert set(astra["local_arms"].keys()) == {"stock_qwen08b", "30m_q1_ord", "30m_q2_ord", "basil_1b"}

    sm = json.loads((HERE / "shard_manifest.json").read_text(encoding="utf-8"))
    assert sm["n_files"] == len(sm["entries"]) and sm["n_files"] > 0

    # 4. Verify SHA256SUMS.txt over committed files if present.
    sums_p = HERE / "SHA256SUMS.txt"
    checked = 0
    if sums_p.is_file():
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            exp, rel = line.split("  ", 1)
            fp = HERE / rel
            assert fp.is_file(), f"Missing {rel}"
            got = sha256_file(fp)
            assert got == exp, f"SHA mismatch {rel}: {got} != {exp}"
            checked += 1

    print(json.dumps({
        "audit": "PASS",
        "evalmath_blob_sha1": blob,
        "data_farm_dedup_collisions": 0,
        "shard_manifest_files": sm["n_files"],
        "shard_manifest_gib": sm["total_gib"],
        "sha256sums_checked": checked,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
