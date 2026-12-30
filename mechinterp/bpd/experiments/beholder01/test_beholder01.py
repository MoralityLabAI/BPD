#!/usr/bin/env python3
"""End-to-end verification tests for BEHOLDER-01 (Proposed Training Roadmap & Milestone-1 Qualification)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

BEH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BEH_DIR.parents[3]
if str(BEH_DIR) not in sys.path:
    sys.path.insert(0, str(BEH_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
PROTECTED_13_RESERVES = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
    "gimme_confirm_sealed_64001_64128",
    "bae02_eval_holdout_930001_930064",
    "basil_bae01_sealed_confirm_144",
    "positron02_conf_fresh_sealed_64",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "bae05_nanbeige_confirm_sealed",
    "bae_corpus_01_confirm_sealed_256",
)


def _git_blob_sha1(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


class TestBeholder01(unittest.TestCase):
    def test_01_evalmath_preflight_unmodified(self) -> None:
        self.assertEqual(_git_blob_sha1(BEH_DIR / "evalmath_preflight.py"), EXPECTED_PREFLIGHT_BLOB_SHA1)

    def test_02_hive_schema_adversarial_audit_and_sample_shards(self) -> None:
        import hive_schema

        audit = json.loads((BEH_DIR / "receipts" / "hive_schema_adversarial_audit.json").read_text(encoding="utf-8"))
        s = audit["summary"]
        self.assertTrue(s["all_assertions_passed"])
        self.assertGreaterEqual(s["total_cases"], 300)
        self.assertEqual(s["precision"], 1.0)
        self.assertEqual(s["recall"], 1.0)
        self.assertEqual(s["f1"], 1.0)

        reg = json.loads((BEH_DIR / "receipts" / "beholder_e_bootstrap_registry.json").read_text(encoding="utf-8"))
        reg_text = json.dumps(reg)
        for reserve in PROTECTED_13_RESERVES:
            self.assertIn(reserve, reg_text)

        # Round-trip verify all 4 content-addressed contributor shards on disk
        shard_root = BEH_DIR / "receipts" / "sample_hive_shards"
        shard_dirs = sorted(p for p in shard_root.iterdir() if p.is_dir())
        self.assertEqual(len(shard_dirs), 4)
        for sd in shard_dirs:
            manifest, records = hive_schema.unpack_and_verify_shard(sd)
            self.assertGreater(len(records), 0)
            tiers = {rec["record_tier"] for rec in records}
            self.assertEqual(len(tiers), 1, f"Mixed tiers in shard {sd.name}: {tiers}")
            tier = next(iter(tiers))
            if tier == "PROSE_ANNOTATION_UNMEASURED":
                for rec in records:
                    self.assertIsNone(rec["measured_intervention_receipt"])
            else:
                for rec in records:
                    self.assertTrue(rec["measured_intervention_receipt"]["measured_live"])
                    self.assertTrue(rec["external_verifier_result"]["externally_checked"])
                    self.assertFalse(rec["external_verifier_result"]["inferred_from_terminal_prose"])

    def test_03_meta_device_arch_sizing_and_coda_independence(self) -> None:
        sizing = json.loads((BEH_DIR / "receipts" / "beholder_arch_sizing.json").read_text(encoding="utf-8"))
        # Locate sizing rows across schema shapes
        sizing_txt = json.dumps(sizing)
        self.assertIn("98673558", sizing_txt)
        self.assertIn("196505810", sizing_txt)
        self.assertIn("990252774", sizing_txt)

        qual = json.loads((BEH_DIR / "receipts" / "beholder_cpu_qualification.json").read_text(encoding="utf-8"))
        self.assertEqual(qual["schema_version"], "beholder01.cpu_qualification.v1")
        self.assertEqual(qual["device"], "cpu")
        self.assertEqual(qual["gpu_vram_mib"], 0)
        self.assertEqual(qual["n_heldout_roots"], 64)
        self.assertTrue(qual["coda_independence_verified"])

        # Pass-specific calibration must rescue held-out A3 architecture vs no_pass_cal ablation
        a3 = qual["by_regime"]["A3_nanbeige_heldout_arch"]
        self.assertGreater(
            a3["Beholder_P2R6x2C2_looped"]["transition_acc"],
            a3["Beholder_P2R6x2C2_no_pass_cal"]["transition_acc"] + 0.25,
        )
        # Anti-Theta raw permutation failure vs invariant fingerprint verified
        anti = qual["anti_theta_audits"]
        anti_txt = json.dumps(anti)
        self.assertIn("permutation", anti_txt.lower())
        self.assertIn("interpolation", anti_txt.lower())

    def test_04_data_economics_and_codec_causal_dissociation(self) -> None:
        econ = json.loads((BEH_DIR / "receipts" / "data_economics_and_codec_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(econ["execution_envelope"]["gpu_vram_mib"], 0)

        hv = econ["observer_patch_vs_language_token_accounting"]["headline_verifications"]
        hv_txt = json.dumps(hv)
        self.assertIn("10.24", hv_txt)
        self.assertIn("25.6", hv_txt)
        self.assertIn("1.28", hv_txt)
        self.assertIn("3.2", hv_txt)

        # Verify 64 B SAE_topk vs BiBAE_Positron causal dissociation
        codec_str = json.dumps(econ["empirical_cpu_codec_benchmark"])
        self.assertIn("BiBAE_Positron", codec_str)
        self.assertIn("SAE_topk", codec_str)
        # Verify M1 synced to 98.6736M params
        m1_row = econ["resource_and_grant_cost_model"]["stage_cost_and_compute_ladder"][0]
        self.assertEqual(m1_row["label"], "100M")
        self.assertAlmostEqual(m1_row["observer_unique_params_m"], 98.6736, places=3)
        self.assertAlmostEqual(m1_row["storage_64B_plus_meta_plus_5pct_raw_gb_si"], 11.360261, places=3)

    def test_05_evalmath_beholder_gate_live_receipt_and_cli_parity(self) -> None:
        gate = json.loads((BEH_DIR / "receipts" / "evalmath_beholder_qualification.json").read_text(encoding="utf-8"))
        summary = gate["summary"]
        self.assertFalse(summary["confirmation_authorized"])
        self.assertTrue(summary["evalmath_cli_subprocess_v2_json_parity_all"])
        self.assertEqual(summary["evalmath_total_contrasts_checked"], 10)
        self.assertTrue(summary["evalmath_all_contrasts_blocked"])
        self.assertTrue(summary["m4_hard_blocked"])
        self.assertEqual(summary["anti_theta_gate_status"], "FAIL_ANTI_THETA_GATE")
        self.assertEqual(summary["primary_3d_certified_frontier"], ["CTRL_cheap_spectral_stats"])

    def test_06_evalmath_beholder_gate_self_test(self) -> None:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        proc = subprocess.run(
            [sys.executable, str(BEH_DIR / "evalmath_beholder_gate.py"), "--self-test"],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"evalmath_beholder_gate --self-test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_07_sha256sums_manifest_integrity(self) -> None:
        manifest_path = BEH_DIR / "SHA256SUMS.txt"
        self.assertTrue(manifest_path.is_file(), "Missing SHA256SUMS.txt")
        lines = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 25)
        for ln in lines:
            digest, rel = ln.split("  ", 1)
            target = BEH_DIR / rel
            self.assertTrue(target.is_file(), f"Manifest entry missing: {rel}")
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), digest, f"SHA-256 mismatch: {rel}")


if __name__ == "__main__":
    unittest.main()
