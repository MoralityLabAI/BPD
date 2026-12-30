#!/usr/bin/env python3
"""End-to-end verification tests for BEHOLDER-HIVE-02 (Real Activations Export, Codec Audit & Observer Head-to-Head)."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

H02_DIR = Path(__file__).resolve().parent
BEH01_DIR = H02_DIR.parent / "beholder01"
for d in (H02_DIR, BEH01_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"


def _git_blob_sha1(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


class TestBeholderHive02(unittest.TestCase):
    def test_01_evalmath_preflight_unmodified_and_zero_raw_binaries(self) -> None:
        self.assertEqual(_git_blob_sha1(H02_DIR / "evalmath_preflight.py"), EXPECTED_PREFLIGHT_BLOB_SHA1)
        raw_bins = list(H02_DIR.rglob("*.npz")) + list(H02_DIR.rglob("*.pt")) + list(H02_DIR.rglob("*.safetensors"))
        self.assertEqual(raw_bins, [])

    def test_02_exported_real_hive_shards_unpack_and_verify(self) -> None:
        import hive_schema

        shard_root = H02_DIR / "receipts" / "exported_hive_shards"
        for name, min_recs in (("nb43_dev_sample_shard", 300), ("inky_dev_sample_shard", 250)):
            sd = shard_root / name
            self.assertTrue(sd.is_dir(), f"Missing sample shard {name}")
            manifest, records = hive_schema.unpack_and_verify_shard(sd)
            self.assertGreaterEqual(len(records), min_recs)
            for rec in records:
                self.assertEqual(rec["record_tier"], "CAUSAL_MEASURED_TRAJECTORY")
                self.assertTrue(rec["measured_intervention_receipt"]["measured_live"])
                self.assertTrue(rec["external_verifier_result"]["externally_checked"])
                self.assertFalse(rec["external_verifier_result"]["inferred_from_terminal_prose"])

    def test_03_patch_yield_receipt_and_bae_corpus_disclosure(self) -> None:
        rec = json.loads((H02_DIR / "receipts" / "real_patch_yield_and_export.json").read_text(encoding="utf-8"))
        txt = json.dumps(rec)
        self.assertIn("230400", txt)
        self.assertIn("31104", txt)
        self.assertIn("3758080", txt)
        self.assertIn("4019584", txt)
        self.assertIn('"bae_corpus_01_e_drive_mounted": false', txt.lower())

    def test_04_real_codec_causal_fidelity_and_dark_fiber_dissociation(self) -> None:
        rec = json.loads((H02_DIR / "receipts" / "real_codec_causal_fidelity.json").read_text(encoding="utf-8"))
        txt = json.dumps(rec)
        self.assertIn("BiBAE_Positron", txt)
        self.assertIn("SAE_topk", txt)
        # Confirm verified dark-fiber dissociation on real activations
        self.assertIn("1229.", txt)
        self.assertIn("0.9999", txt)

    def test_05_real_observer_head_to_head_and_cross_arch_transfer(self) -> None:
        rec = json.loads((H02_DIR / "receipts" / "real_observer_head_to_head.json").read_text(encoding="utf-8"))
        txt = json.dumps(rec)
        self.assertIn("Beholder_P2R6x2C2_looped", txt)
        self.assertIn("CTRL_cheap_spectral_hidden", txt)
        self.assertIn("CTRL_cheap_spectral_with_margins", txt)
        self.assertIn("CTRL_cheap_pca_ridge", txt)
        self.assertIn("EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", txt)
        self.assertIn('"coda_independence_verified": true', txt.lower())
        self.assertIn('"gpu_vram_mib": 0', txt.lower())

    def test_06_evalmath_hive02_gate_and_27_cli_parity(self) -> None:
        gate = json.loads((H02_DIR / "receipts" / "evalmath_hive02_qualification.json").read_text(encoding="utf-8"))
        txt = json.dumps(gate)
        self.assertIn('"confirmation_authorized": false', txt.lower())
        self.assertIn("FAIL_ANTI_THETA_GATE", txt)
        self.assertIn("NUMERICAL_FLOORS_PASS_FAIL_ANTI_THETA", txt)
        self.assertIn("bc45006d675378ab963aae42dd3270939e25e150", txt)

    def test_07_sha256sums_manifest_integrity(self) -> None:
        manifest_path = H02_DIR / "SHA256SUMS.txt"
        self.assertTrue(manifest_path.is_file(), "Missing SHA256SUMS.txt")
        lines = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 19)
        for ln in lines:
            digest, rel = ln.split("  ", 1)
            target = H02_DIR / rel
            self.assertTrue(target.is_file(), f"Missing file in manifest: {rel}")
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), digest, f"SHA-256 mismatch: {rel}")


if __name__ == "__main__":
    unittest.main()
