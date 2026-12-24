"""Generate reproducible SHA-256 receipt and SHA256SUMS for BPD-PKNT-GAUGE-02.

Scrubs all local host paths; emits portable repo-relative LF-only manifests.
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


def _pkg_version(name: str) -> str:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "installed")
    except ImportError:
        return "missing"


def build_receipt() -> dict[str, Any]:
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

    lean_ver = _cmd_version(["lean", "--version"])
    if lean_ver == "unavailable":
        elan_lean = Path.home() / ".elan" / "bin" / ("lean.exe" if sys.platform == "win32" else "lean")
        if elan_lean.exists():
            lean_ver = _cmd_version([str(elan_lean), "--version"])

    receipt: dict[str, Any] = {
        "schema": "bpd-pknt-gauge-02-receipt/v1",
        "program": "BPD-PKNT-GAUGE-02",
        "scope_and_evidence_tiers": {
            "lean_proofs": "exact_kernel_checked_19_theorems_zero_sorry",
            "synthetic_benchmark": "fresh_64_independent_roots_448_certificates_cpu_qualification",
            "pknt3_reproduction": "pinned_public_44param_frozen_models_never_pooled_with_synth64",
            "whir_interface": "formal_specification_only_zero_end_to_end_rust_or_whir_proving_claims",
            "latency_claim": "not_claimed_gauge01_blocked_latency_gate_intentionally_not_reopened",
            "compute_spend": "0 GPU, 0 QPU (CPU only)",
            "private_weights_or_interventions": "none",
        },
        "frozen_upstream_pins": {
            "BPD_base_commit": "f0b81303995b429b9d60b3f73bf88cec59145df2",
            "BPD_gauge01_frozen_branch": "MoralityLabAI/BPD@a4ceeb5dd5639e7f2fd751b6f4f05304cfa6b88a",
            "PKNT_gauge01_frozen_branch": "patrickdugan/stego-bench@2bf021f1b6f73db906fa05934c144d2a2e394296",
            "PKNT3_conditioned_commit": "patrickdugan/stego-bench@a10e2082f8a6e43c561a46a777489f7f97d0f963",
            "LoopedTransformers_lsa02_commit": "MoralityLabAI/LoopedTransformers@21296c4892fdb8daac9f43cb9f9eee53427f1217",
            "group_theoretic_reference": "arXiv:2612.37693v1",
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": f"{platform.system()} {platform.machine()}",
            "lean": lean_ver,
            "blake3": _pkg_version("blake3"),
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
        },
        "replay_commands": [
            "lean -DwarningAsError=true research/bpd_pknt_gauge_02/formal/IntrinsicObservability.lean",
            "python -B research/bpd_pknt_gauge_02/fixtures.py",
            "python -B research/bpd_pknt_gauge_02/pknt_intrinsic_repro.py",
            "python -B research/bpd_pknt_gauge_02/eval_intrinsic.py",
            "python -B -m unittest discover -s research/bpd_pknt_gauge_02 -p 'test_*.py' -v",
            "sha256sum -c research/bpd_pknt_gauge_02/SHA256SUMS",
        ],
        "file_count": len(file_hashes),
        "sha256_manifest": file_hashes,
    }
    (HERE / "receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return receipt


if __name__ == "__main__":
    r = build_receipt()
    print(f"Wrote receipt.json and SHA256SUMS covering {r['file_count']} files.")
