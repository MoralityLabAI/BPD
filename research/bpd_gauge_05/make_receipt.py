"""Generate reproducible SHA-256 receipt and SHA256SUMS for BPD-GAUGE-05."""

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
    tracked = sorted(
        p for p in HERE.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.name not in ("receipt.json", "SHA256SUMS")
    )
    hashes: dict[str, str] = {}
    lines: list[str] = []
    for p in tracked:
        rel = p.relative_to(HERE).as_posix()
        h = _sha256(p)
        hashes[rel] = h
        lines.append(f"{h}  {rel}")
    (HERE / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    lean_ver = _cmd_version(["lean", "--version"])
    if lean_ver == "unavailable":
        elan_lean = Path.home() / ".elan" / "bin" / ("lean.exe" if sys.platform == "win32" else "lean")
        if elan_lean.exists():
            lean_ver = _cmd_version([str(elan_lean), "--version"])

    bf16_gate = json.loads((HERE / "bf16_mam01_gate.json").read_text(encoding="utf-8"))
    npu_gate = json.loads((HERE / "npu42_mam01_gate.json").read_text(encoding="utf-8"))

    receipt: dict[str, Any] = {
        "schema": "bpd-gauge-05-receipt/v1",
        "program": "BPD-GAUGE-05",
        "confirmation_gate_outcomes": {
            "nanbeige43_3b_bf16": {
                "dev_gate_decision": bf16_gate["confirmation_gate_decision"],
                "conf_split_opened": (HERE / "bf16_conf_results.json").is_file(),
                "qualifying_candidates": bf16_gate["qualifying_selective_candidates"],
            },
            "nanbeige_4_2_3b_npu": {
                "dev_gate_decision": npu_gate["confirmation_gate_decision"],
                "conf_split_opened": (HERE / "npu42_conf_results.json").is_file(),
                "qualifying_candidates": npu_gate["qualifying_selective_candidates"],
            },
        },
        "scope_and_evidence_tiers": {
            "lean_proofs": "exact_kernel_checked_8_theorems_zero_sorry",
            "split_disjointness": "canonical_sorted_blake3_item_digest_witness_408_unique_items_0_overlap",
            "backend_parity": "exact_same_checkpoint_bf16_q4_parity_not_available_locally_4.2_and_4.3_kept_strictly_separate",
            "narrow_whir_export": "spec_and_16_cpu_vectors_only_zero_new_rust_whir_proving_claims_gauge_whir_03_preserved",
            "compute_spend": "0 MiB GPU VRAM, 0 QPU, 0 paid compute (XDNA2 NPU + CPU BF16 only)",
            "steering_or_weight_edits": "none",
        },
        "pinned_anchors": {
            "BPD_gauge01_frozen": "MoralityLabAI/BPD@a4ceeb5dd5639e7f2fd751b6f4f05304cfa6b88a",
            "PKNT_gauge01_frozen": "patrickdugan/stego-bench@2bf021f1b6f73db906fa05934c144d2a2e394296",
            "BPD_gauge02": "MoralityLabAI/BPD@0c948208545f6224abb8d35f57463b6675ba2a61",
            "BPD_gauge03": "MoralityLabAI/BPD@b23802b6961d734485a60e55fd5ee488cc9454c1",
            "BPD_gauge04": "MoralityLabAI/BPD@4706a6e57e8bef353cf41fb02ef2292728d91039",
            "GAUGE_WHIR_01": "MoralityLabAI/BPD@b3a2e8bacec7ade36e205012206180fdef679534",
            "GAUGE_WHIR_02": "MoralityLabAI/BPD@3be3bbc5ee1e906b72f0551e54d50981fc2249fb",
            "GAUGE_WHIR_03": "MoralityLabAI/BPD@6bcbaba8ce96c5852445cabaa4843ff35c3aefe4",
            "EvalMath_MAM_01": "MoralityLabAI/EvalMath@98008b65123f2632f3979849d2bc36db05352c18",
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
            "lean -DwarningAsError=true research/bpd_gauge_05/formal/SplitDisjointnessAndMam01.lean",
            "python -B research/bpd_gauge_05/split_generator_g05.py",
            "python -B research/bpd_gauge_05/whir_narrow_vectors.py",
            "python -B research/bpd_gauge_05/collector_npu_g05.py --allow-conf",
            "python -B research/bpd_gauge_05/collector_bf16_g05.py --allow-conf",
            "python -B -m unittest discover -s research/bpd_gauge_05 -p 'test_*.py' -v",
            "sha256sum -c research/bpd_gauge_05/SHA256SUMS",
        ],
        "file_count": len(hashes),
        "sha256_manifest": hashes,
    }
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt


if __name__ == "__main__":
    r = build_receipt()
    print(f"Wrote receipt.json and SHA256SUMS covering {r['file_count']} files.")
