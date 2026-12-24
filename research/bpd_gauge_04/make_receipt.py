"""Generate reproducible SHA-256 receipt and SHA256SUMS for BPD-GAUGE-04.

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
        "schema": "bpd-gauge-04-receipt/v1",
        "program": "BPD-GAUGE-04",
        "scope_and_evidence_tiers": {
            "lean_proofs": "exact_kernel_checked_10_theorems_zero_sorry",
            "cohort_1_nanbeige42_npu": "frozen_nanbeige_4_2_3b_npu_xdna2_96_cal_96_eval_8_pert_native_44_visits_0_gpu_vram",
            "cohort_2_nanbeige43_bf16": "frozen_nanbeige_4_3_3b_bf16_cpu_64_cal_64_eval_native_44_visits_0_gpu_vram",
            "cohort_pooling": "strictly_separated_checkpoints_and_independent_roots_never_pooled",
            "whir_03_contract": "qualified_measurement_contract_spec_only_zero_end_to_end_whir03_proving_claims",
            "compute_spend": "0 GPU, 0 QPU, 0 paid compute (XDNA2 NPU + CPU only)",
            "steering_or_weight_edits": "none",
        },
        "pinned_anchors": {
            "BPD_gauge01_frozen": "MoralityLabAI/BPD@a4ceeb5dd5639e7f2fd751b6f4f05304cfa6b88a",
            "PKNT_gauge01_frozen": "patrickdugan/stego-bench@2bf021f1b6f73db906fa05934c144d2a2e394296",
            "BPD_gauge02": "MoralityLabAI/BPD@0c948208545f6224abb8d35f57463b6675ba2a61",
            "BPD_gauge03": "MoralityLabAI/BPD@b23802b6961d734485a60e55fd5ee488cc9454c1",
            "GAUGE_WHIR_01": "MoralityLabAI/BPD@b3a2e8bacec7ade36e205012206180fdef679534",
            "GAUGE_WHIR_02": "MoralityLabAI/BPD@3be3bbc5ee1e906b72f0551e54d50981fc2249fb",
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": f"{platform.system()} {platform.machine()}",
            "lean": lean_ver,
            "blake3": _pkg_version("blake3"),
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "torch": _pkg_version("torch"),
        },
        "replay_commands": [
            "lean -DwarningAsError=true research/bpd_gauge_04/formal/MatureEnclosureTheory.lean",
            "python -B research/bpd_gauge_04/split_generator.py",
            "python -B research/bpd_gauge_04/whir_03_vectors.py",
            "python -B research/bpd_gauge_04/mature_collector_npu.py",
            "python -B research/bpd_gauge_04/mature_collector_bf16.py",
            "python -B -m unittest discover -s research/bpd_gauge_04 -p 'test_*.py' -v",
            "sha256sum -c research/bpd_gauge_04/SHA256SUMS",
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
