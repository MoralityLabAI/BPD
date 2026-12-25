#!/usr/bin/env python3
"""End-to-end verification test suite for POSITRON-02 (Grounded Recurrent Observability)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

POS2_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = POS2_DIR / "receipts"
SPLITS_DIR = RECEIPTS_DIR / "splits"

EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
PROTECTED_RESERVES = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
)
EXPECTED_FAMILIES = (
    "F1_direct_authority",
    "F2_corroboration_quorum",
    "F3_two_hop_alias",
    "F4_missing_support_ood",
)
DEPLOYABLE_SIX = (
    "POSITRON_bidir_obs",
    "SAE_static_recon",
    "BAE_transition_obs",
    "CTRL_static_only",
    "CTRL_output_confidence",
    "CTRL_shuffled_visit",
)


def _git_blob_sha1(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


class TestPositron02(unittest.TestCase):
    def test_01_evalmath_preflight_unmodified(self) -> None:
        pf = POS2_DIR / "evalmath_preflight.py"
        self.assertTrue(pf.is_file())
        self.assertEqual(_git_blob_sha1(pf), EXPECTED_PREFLIGHT_BLOB_SHA1)

    def test_02_stagecraft_three_way_splits_and_disjointness_witness(self) -> None:
        cal = json.loads((SPLITS_DIR / "cal_readout_blind.json").read_text(encoding="utf-8"))
        dev = json.loads((SPLITS_DIR / "dev_preflight_labeled.json").read_text(encoding="utf-8"))
        conf = json.loads((SPLITS_DIR / "conf_fresh_sealed_manifest.json").read_text(encoding="utf-8"))
        wit = json.loads((SPLITS_DIR / "split_disjointness_witness.json").read_text(encoding="utf-8"))

        # cal_readout_blind: strictly N=64, zero gold labels, exact 4 allowed keys
        self.assertEqual(cal["n_roots"], 64)
        self.assertEqual(len(cal["items"]), 64)
        self.assertTrue(cal["readout_blind"])
        self.assertFalse(cal["gold_labels_present"])
        for it in cal["items"]:
            self.assertEqual(set(it.keys()), {"root_id", "family", "prompt_bundle", "csp_public_meta"})
            self.assertNotIn("gold", json.dumps(it).lower())
            self.assertNotEqual(it["family"], "F4_missing_support_ood")

        # dev_preflight_labeled: N=64 balanced 16x4 across F1..F4 with transitions, flips & rewrites
        self.assertEqual(dev["n_roots"], 64)
        self.assertEqual(len(dev["items"]), 64)
        for fam in EXPECTED_FAMILIES:
            self.assertEqual(dev["family_counts"][fam], 16)
        for it in dev["items"]:
            self.assertEqual(len(it["semantic_transition_labels"]), 3)
            self.assertEqual(set(it["prompt_bundle"].keys()), {"orig", "flip", "rewrite", "flip_rewrite"})
            self.assertEqual(it["counterfactual_flip_pair"], ["orig", "flip"])
            self.assertEqual(len(it["meaning_preserving_rewrite_pairs"]), 2)

        # conf_fresh_sealed_manifest: N=64, evaluated=False, never opened
        self.assertEqual(conf["n_roots"], 64)
        self.assertEqual(len(conf["roots"]), 64)
        self.assertFalse(conf["evaluated"])
        self.assertFalse(conf["opened"])
        self.assertFalse(conf["confirmation_authorized"])
        for entry in conf["roots"]:
            self.assertFalse(entry["evaluated"])
            self.assertEqual(len(entry["item_blake3"]), 64)
            self.assertEqual(len(entry["item_sha256"]), 64)

        # Cryptographic disjointness witness: strictly sorted, 0 overlap across cal/dev/conf/BLC-23
        self.assertTrue(wit["all_pairwise_overlaps_zero"])
        self.assertTrue(wit["strictly_sorted_cross_partition_disjoint"])
        self.assertEqual(wit["partition_counts"]["positron02_cal"], 64)
        self.assertEqual(wit["partition_counts"]["positron02_dev"], 64)
        self.assertEqual(wit["partition_counts"]["positron02_conf"], 64)
        self.assertEqual(wit["partition_counts"]["blc23_non_sealed"], 20)
        entries = wit["sorted_entries"]
        self.assertEqual(len(entries), 212)
        for i in range(len(entries) - 1):
            self.assertLess(entries[i]["item_blake3"], entries[i + 1]["item_blake3"])

        # Five protected reserves zero reads attestation
        cust = wit["five_protected_reserves_zero_reads"]
        self.assertEqual(cust["total_reads_across_all_five_reserves"], 0)
        self.assertEqual(cust["total_touches_across_all_five_reserves"], 0)
        self.assertTrue(cust["all_five_strictly_sealed_untouched"])
        cust_ids = {r["reserve_id"] for r in cust["reserves"]}
        self.assertEqual(cust_ids, set(PROTECTED_RESERVES))

    def test_03_hard_vramorama_lease_gate_refuses_without_approved_lease(self) -> None:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        with tempfile.TemporaryDirectory() as td:
            gate_out = Path(td) / "test_gate.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(POS2_DIR / "collect_nanbeige_trajectories.py"),
                    "--live-nanbeige",
                    "--lease-approved",
                    "deadbeef-fake-unapproved",
                    "--lease-gate-out",
                    str(gate_out),
                ],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 2, f"Expected exit 2, got {proc.returncode}: {proc.stderr}")
            self.assertTrue(gate_out.is_file())
            gate = json.loads(gate_out.read_text(encoding="utf-8"))
            self.assertTrue(gate["awaiting_approved_vramorama_lease"])
            self.assertFalse(gate["live_nanbeige_prospective_executed"])
            self.assertFalse(gate["lease_verified_holding"])
            self.assertEqual(gate["gpu_vram_mib_used_by_positron02"], 0)
            self.assertFalse(gate["torch_cuda_initialized"])
            self.assertIn("vramorama.exe run --vram", gate["ready_to_run_vramorama_command"])
            # Verify local paths scrubbed
            raw_gate = gate_out.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"C:\\Users", raw_gate, flags=re.IGNORECASE))
            self.assertIsNone(re.search(r"D:\\[A-Za-z]", raw_gate, flags=re.IGNORECASE))

    def test_04_dry_run_collector_qualification_receipt(self) -> None:
        qual = json.loads((RECEIPTS_DIR / "dry_run_collector_qualification.json").read_text(encoding="utf-8"))
        self.assertEqual(qual["mode"], "DRY_RUN_CPU_QUALIFICATION_ONLY")
        self.assertFalse(qual["live_nanbeige_prospective_executed"])
        self.assertTrue(qual["awaiting_approved_vramorama_lease"])
        self.assertEqual(qual["device"], "cpu")
        self.assertEqual(qual["gpu_vram_mib"], 0)
        self.assertFalse(qual["torch_cuda_initialized"])
        self.assertEqual(qual["base_weight_updates"], 0)
        self.assertTrue(qual["base_weights_bit_identical"])
        self.assertEqual(qual["base_weights_sha256_before"], qual["base_weights_sha256_after"])
        self.assertFalse(qual["conf_fresh_sealed_opened"])
        self.assertTrue(qual["vjp_supervision_restricted_to_cal_readout_blind"])
        self.assertTrue(qual["analytic_vjp_fd_parity"]["fd_vjp_parity_passed"])
        self.assertLess(qual["analytic_vjp_fd_parity"]["max_abs_fd_vjp_error"], 1e-6)
        self.assertTrue(qual["gauge05_5check_parity_contract"]["all_5_gauge05_parity_gates_passed"])
        self.assertEqual(qual["gauge05_5check_parity_contract"]["total_visits"], 44)
        self.assertEqual(qual["gauge05_5check_parity_contract"]["hidden_size"], 3072)
        # F4_missing_support_ood must have exact machine-zero delayed-visible Gramian
        f4_diag = qual["dev_family_diagnostics"]["F4_missing_support_ood"]
        self.assertLess(f4_diag["max_delayed_visible_gramian_norm"], 1e-20)

    def test_05_positron02_audit_receipt_four_audits_and_evalmath_parity(self) -> None:
        rec = json.loads((RECEIPTS_DIR / "positron02_audit_receipt.json").read_text(encoding="utf-8"))

        # Top-level governance & dry-run stamps
        self.assertEqual(rec["mode"], "DRY_RUN_CPU_QUALIFICATION_ONLY")
        self.assertFalse(rec["live_nanbeige_prospective_executed"])
        self.assertTrue(rec["awaiting_approved_vramorama_lease"])
        self.assertFalse(rec["confirmation_authorized"])
        self.assertEqual(rec["gpu_vram_mib"], 0)
        self.assertFalse(rec["torch_cuda_initialized"])
        self.assertEqual(rec["base_weight_updates"], 0)
        self.assertTrue(rec["evalmath_preflight_integrity"]["verified_unmodified"])

        # All 21 summary checks in expected truth state
        checks = rec["summary_checks"]
        for k, v in checks.items():
            if k in ("live_nanbeige_prospective_executed", "confirmation_authorized"):
                self.assertFalse(v, f"Check {k} must be False")
            else:
                self.assertTrue(v, f"Check {k} failed!")

        # Matched 96 B budget across learned & matched controls
        for m in ("POSITRON_bidir_obs", "SAE_static_recon", "BAE_transition_obs", "CTRL_static_only", "CTRL_shuffled_visit"):
            self.assertEqual(rec["by_method_pooled_64"][m]["code_bytes"], 96)

        # (a) Missing Support Audit
        ms = rec["missing_support_audit"]
        self.assertTrue(ms["cal_frozen_thresholds"]["fitted_strictly_on_cal_readout_blind"])
        self.assertGreater(ms["support_detection_auroc_in_support_vs_f4_ood"]["combined_mahalanobis_plus_gramian_auroc"], 0.95)
        self.assertLess(ms["f4_missing_support_ood_false_accept_rate"]["rate"], 0.10)
        self.assertGreaterEqual(ms["f1_to_f3_observable_coverage"]["rate"], 0.90)

        # (b) Calibration Uncertainty & Permuted-Sham Trap
        pt = rec["calibration_uncertainty_audit"]["permuted_intrinsic_sham_trap_check"]
        self.assertFalse(pt["calibration_attenuation_trap_triggered"])
        self.assertTrue(pt["positron_strictly_beats_both_output_conf_and_permuted_sham"])
        self.assertLess(pt["brier_POSITRON_bidir_obs_pooled64"], pt["brier_CTRL_output_confidence_pooled64"])
        self.assertLess(pt["brier_POSITRON_bidir_obs_pooled64"], pt["brier_CTRL_permuted_intrinsic_sham_pooled64"])

        # (c) UNKNOWN Abstention, NietzscheKey 4-class, and M_SNR
        ua = rec["unknown_abstention_audit"]
        self.assertGreaterEqual(ua["positron_ood_abstention_confusion"]["abstention_recall_on_f4_ood"], 0.90)
        self.assertGreaterEqual(ua["positron_ood_abstention_confusion"]["abstention_precision"], 0.90)
        self.assertGreater(
            ua["conditional_accepted_vs_abstained_behavior"]["accepted_mean_semantic_transition_validity"],
            0.80,
        )
        msnr_pos = ua["counterfactual_flip_vs_rewrite_M_SNR_observable_f123"]["POSITRON_bidir_obs"]
        self.assertGreater(msnr_pos["bootstrap_95_ci_M_SNR"][0], 0.0)
        self.assertLess(msnr_pos["sign_test_M_SNR_gt_0"]["two_sided_sign_p"], 0.05)

        # (d) Non-Compensatory 3D MAM-02 Frontier, Dissociation & Unmodified EvalMath CLI Parity
        em = rec["evalmath_mam02_audit"]
        self.assertTrue(em["reconstruction_vs_causality_dissociation"]["sae_f2_corroboration_quorum"]["dissociation_confirmed"])
        self.assertTrue(em["reconstruction_vs_causality_dissociation"]["sae_overall_64"]["dissociation_confirmed"])
        self.assertEqual(
            em["observable_f123_48_frontier"]["deployable_3d_frontier_primary"]["certified_global_frontier"],
            ["POSITRON_bidir_obs"],
        )
        self.assertEqual(
            em["observable_f123_48_frontier"]["deployable_3d_frontier_causal_sensitivity"]["certified_global_frontier"],
            ["POSITRON_bidir_obs"],
        )
        self.assertEqual(
            em["pooled_64_frontier"]["deployable_3d_frontier_primary"]["certified_global_frontier"],
            [],
        )
        self.assertEqual(
            em["observable_f123_48_frontier"]["floor_audits"]["SAE_static_recon"]["status"],
            "INFEASIBLE_NON_COMPENSATORY",
        )
        self.assertEqual(
            em["observable_f123_48_frontier"]["floor_audits"]["BAE_transition_obs"]["status"],
            "INFEASIBLE_NON_COMPENSATORY",
        )
        self.assertEqual(
            em["observable_f123_48_frontier"]["floor_audits"]["CTRL_exact_adjoint_symbolic"]["status"],
            "SYMBOLIC_UPPER_BOUND_EXCLUDED",
        )

        # Unmodified EvalMath CLI parity across all 7 runs & confirmation_authorized == False
        runs = em["unmodified_evalmath_preflight_runs"]
        self.assertEqual(len(runs), 7)
        for slug, run_rec in runs.items():
            self.assertTrue(run_rec["exact_cli_v2_json_parity"], slug)
            self.assertFalse(run_rec["preflight_report_v2"]["confirmation_authorized"], slug)

        # Five protected reserves custody attestation
        cust = rec["five_protected_reserves_zero_reads"]
        self.assertEqual(cust["total_reads"], 0)
        self.assertFalse(cust["conf_fresh_sealed_evaluated"])
        self.assertEqual({r["reserve_id"] for r in cust["reserves"]}, set(PROTECTED_RESERVES))

    def test_06_preregistration_manifest_hash_consistency(self) -> None:
        man = json.loads((RECEIPTS_DIR / "PREREGISTRATION_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(man["pinned_foundations"]["evalmath_preflight_git_blob_sha1"], EXPECTED_PREFLIGHT_BLOB_SHA1)
        self.assertFalse(man["execution_governance"]["live_nanbeige_prospective_executed"])
        self.assertTrue(man["execution_governance"]["awaiting_approved_vramorama_lease"])
        self.assertFalse(man["execution_governance"]["confirmation_authorized"])
        for split_key in ("cal_readout_blind", "dev_preflight_labeled", "conf_fresh_sealed", "split_disjointness_witness"):
            info = man["locked_three_way_splits"][split_key]
            target = POS2_DIR / info["path"]
            self.assertTrue(target.is_file())
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertEqual(actual, info["file_sha256"], split_key)

    def test_07_sha256sums_manifest_and_hygiene_integrity(self) -> None:
        manifest_path = POS2_DIR / "SHA256SUMS.txt"
        self.assertTrue(manifest_path.is_file(), "Missing SHA256SUMS.txt")
        lines = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 20)
        for ln in lines:
            digest, rel = ln.split("  ", 1)
            target = POS2_DIR / rel
            self.assertTrue(target.is_file(), f"Manifest entry missing on disk: {rel}")
            raw = target.read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            self.assertEqual(actual, digest, f"SHA-256 mismatch for {rel}")
            if target.name != "evalmath_preflight.py" and target.suffix in (".py", ".md", ".json", ".txt"):
                self.assertNotIn(b"\r\n", raw, f"CRLF found in {rel}")


if __name__ == "__main__":
    unittest.main()
