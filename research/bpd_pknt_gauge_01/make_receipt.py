"""Generate reproducible SHA-256 receipt and SHA256SUMS for BPD-PKNT-GAUGE-01.

Scrubs all local host paths; emits portable repo-relative paths only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cmd_version(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=15)
        return out.strip().splitlines()[0] if out.strip() else "unknown"
    except Exception:
        return "unavailable"


def build_receipt(pknt_review_commit: str = "PENDING_CROSS_PIN") -> dict[str, Any]:
    tracked_files = sorted(
        p for p in HERE.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.name not in ("receipt.json", "SHA256SUMS")
    )

    file_hashes: dict[str, str] = {}
    sha_lines: list[str] = []
    for p in tracked_files:
        rel = p.relative_to(HERE).as_posix()
        h = _sha256(p)
        file_hashes[rel] = h
        sha_lines.append(f"{h}  {rel}")

    (HERE / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8", newline="\n")

    try:
        import blake3
        blake3_ver = getattr(blake3, "__version__", "installed")
    except ImportError:
        blake3_ver = "missing"
    try:
        import mpmath
        mpmath_ver = getattr(mpmath, "__version__", "installed")
    except ImportError:
        mpmath_ver = "missing"

    lean_bin = "lean"
    lean_ver = _cmd_version([lean_bin, "--version"])
    if lean_ver == "unavailable":
        elan_lean = Path.home() / ".elan" / "bin" / ("lean.exe" if sys.platform == "win32" else "lean")
        if elan_lean.exists():
            lean_ver = _cmd_version([str(elan_lean), "--version"])

    receipt: dict[str, Any] = {
        "schema": "bpd-pknt-gauge-receipt/v1",
        "program": "BPD-PKNT-GAUGE-01",
        "scope_and_evidence_tiers": {
            "lean_proofs": "exact_kernel_checked_abstract_and_finite_models",
            "synthetic_benchmark": "synthetic_64_independent_roots_cpu_qualification",
            "pknt3_audit": "pinned_public_44param_frozen_models_interval_replay",
            "proof_system_interface": "public_fixtures_only_no_production_commitments_no_private_weights",
            "gpu_expenditure": "0 (CPU only)",
        },
        "upstream_pins": {
            "BPD_base_commit": "f0b81303995b429b9d60b3f73bf88cec59145df2",
            "stego_bench_pknt3_base_commit": "a10e2082f8a6e43c561a46a777489f7f97d0f963",
            "stego_bench_pknt_gauge_review_commit": pknt_review_commit,
            "LoopedTransformers_lsa02_commit": "21296c4892fdb8daac9f43cb9f9eee53427f1217",
            "group_theoretic_paper": "arXiv:2612.37693v1 (Arunachalam, Dutt, Schatzki 2026)",
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": f"{platform.system()} {platform.machine()}",
            "lean": lean_ver,
            "blake3": blake3_ver,
            "mpmath": mpmath_ver,
        },
        "replay_commands": [
            "lean -DwarningAsError=true research/bpd_pknt_gauge_01/formal/GaugeEquivalence.lean",
            "python research/bpd_pknt_gauge_01/fixtures.py",
            "python research/bpd_pknt_gauge_01/proof_interface.py",
            "python research/bpd_pknt_gauge_01/eval_benchmark.py",
            "python -m unittest discover -s research/bpd_pknt_gauge_01 -p 'test_*.py' -v",
            "sha256sum -c research/bpd_pknt_gauge_01/SHA256SUMS",
        ],
        "file_count": len(file_hashes),
        "sha256_manifest": file_hashes,
    }
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt


if __name__ == "__main__":
    pin = sys.argv[1] if len(sys.argv) > 1 else "PENDING_CROSS_PIN"
    r = build_receipt(pin)
    print(f"Wrote receipt.json and SHA256SUMS covering {r['file_count']} files (pknt_pin={pin}).")
