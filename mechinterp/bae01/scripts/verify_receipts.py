"""Offline receipt & integrity verifier for BAE-01 (no GPU or weights required)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bae01.src.basil_bf16 import EXPECTED_BF16_SAFETENSORS_SHA256, sha256_file
from mechinterp.bae01.src.pipeline import sha256_json
from mechinterp.bae01.src.tasks import generate_all_splits, verify_split_disjointness


def _verify_self_sha(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = data.pop("receipt_sha256", None)
    assert expected is not None, f"Missing receipt_sha256 in {path.name}"
    got = sha256_json(data)
    assert got == expected, f"SHA-256 mismatch in {path.name}: {got} != {expected}"
    data["receipt_sha256"] = expected
    return data


def main() -> None:
    bae_dir = ROOT / "mechinterp" / "bae01"
    res_dir = bae_dir / "results"

    # 1. Verify fresh split determinism & disjointness
    splits = generate_all_splits()
    manifest = verify_split_disjointness(splits)

    # 2. Verify resource qualification
    rq = json.loads((res_dir / "resource_qualification.json").read_text(encoding="utf-8"))
    assert rq["qualified_for_vramorama_bf16_pilot"] is True
    assert rq["all_6_sites_exact_identity_pass"] is True
    assert rq["custody"]["safetensors_sha256"] == EXPECTED_BF16_SAFETENSORS_SHA256

    # 3. Verify Stage-1 & Pilot receipts
    s1 = _verify_self_sha(res_dir / "stage1_core_vs_prelude_coda.json")
    pilot = _verify_self_sha(res_dir / "pilot_dev_receipt.json")
    assert pilot["sealed_confirm_touched"] is False

    # 4. Verify Preregistration lock & Sealed Confirmation receipt
    reg_path = bae_dir / "REGISTRATION.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    reg_sha = sha256_file(reg_path)
    sealed = _verify_self_sha(res_dir / "sealed_confirm_receipt.json")
    assert sealed["registration_sha256"] == reg_sha, "Sealed confirm registration_sha256 mismatch!"
    assert sealed["sealed_split_manifest"]["sha256"] == manifest["sealed_confirm"]["sha256"]
    assert sealed["custody"]["safetensors_sha256"] == EXPECTED_BF16_SAFETENSORS_SHA256

    # 5. Verify exact code-byte parity and zero Tier-I mathematical bound violations across ALL arms!
    for b_name, b_data in sealed["budgets"].items():
        single_b = b_data["single_bytes"]
        traj_b = b_data["traj_bytes"]
        for arm_name, arm_d in b_data["arms"].items():
            got_b = arm_d["storage"]["code_bytes_per_unit"]
            exp_b = traj_b if arm_name.startswith("core_") else single_b
            assert got_b == exp_b, f"Storage mismatch {b_name}/{arm_name}: {got_b} != {exp_b}"
            t1 = arm_d["behavioral_distortion"]["tier1_identity_audit"]
            assert t1["tv_bound_violation_rate"] == 0.0, f"Tier-I TV violation on {b_name}/{arm_name}"
            assert t1["kl_bound_violation_rate"] == 0.0, f"Tier-I KL violation on {b_name}/{arm_name}"
            assert t1["zero_flip_cert_violation_rate"] == 0.0, f"Tier-I zero-flip violation on {b_name}/{arm_name}"

    print(json.dumps({
        "status": "ALL_BAE01_RECEIPTS_VERIFIED",
        "registration_sha256": reg_sha,
        "stage1_sha256": s1["receipt_sha256"],
        "pilot_sha256": pilot["receipt_sha256"],
        "sealed_sha256": sealed["receipt_sha256"],
        "verdicts": {b: d["verdict"]["verdict_label"] for b, d in sealed["budgets"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
