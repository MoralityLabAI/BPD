#!/usr/bin/env python3
"""End-to-end verification tests for POSITRON-01 (Learned Bidirectional Interpretability)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

POS_DIR = Path(__file__).resolve().parent
EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
PROTECTED_RESERVES = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
)
EXPECTED_LEAN_THEOREMS = (
    "exact_adjoint_conservation",
    "multi_step_adjoint_conservation",
    "k_step_adjoint_conservation",
    "conservation_does_not_imply_reversibility",
    "conservation_and_reversibility_do_not_imply_semantic_preservation",
    "approx_reversibility_does_not_imply_semantic_preservation",
    "perfect_reconstruction_coexists_with_wrong_causal_attribution",
    "lower_euclidean_mse_strictly_worse_causal_attribution",
    "commuting_bidirectional_consistency_certificate",
    "dark_fiber_kills_adjoint_witness",
    "geom_invariance_alone_does_not_certify",
    "abstention_outside_support",
)


def _find_lean_binary() -> str | None:
    found = shutil.which("lean")
    if found:
        return found
    for name in ("lean.exe", "lean"):
        candidate = Path.home() / ".elan" / "bin" / name
        if candidate.is_file():
            return str(candidate)
    return None


def _git_blob_sha1(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


class TestPositron01(unittest.TestCase):
    def test_01_evalmath_preflight_unmodified(self) -> None:
        preflight = POS_DIR / "evalmath_preflight.py"
        self.assertTrue(preflight.is_file())
        self.assertEqual(_git_blob_sha1(preflight), EXPECTED_PREFLIGHT_BLOB_SHA1)

    def test_02_lean_foundations_12_theorems_zero_sorry(self) -> None:
        import re

        lean_file = POS_DIR / "lean" / "PositronFoundations.lean"
        self.assertTrue(lean_file.is_file())
        src = lean_file.read_text(encoding="utf-8")
        # Strip Lean block comments `/- ... -/` and line comments `-- ...`
        no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
        code_lines = [line.split("--", 1)[0] for line in no_block.splitlines()]
        self.assertNotIn("sorry", "\n".join(code_lines))
        for thm in EXPECTED_LEAN_THEOREMS:
            self.assertIn(f"theorem {thm}", src, f"Missing Lean theorem {thm}")

        lean_bin = _find_lean_binary()
        if lean_bin is not None:
            proc = subprocess.run(
                [lean_bin, "-DwarningAsError=true", str(lean_file)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Lean verification failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertNotIn("sorryAx", proc.stdout + proc.stderr)

    def test_03_observer_qualification_receipt_and_negative_results(self) -> None:
        receipt_path = POS_DIR / "receipts" / "observer_qualification.json"
        self.assertTrue(receipt_path.is_file())
        oq = json.loads(receipt_path.read_text(encoding="utf-8"))

        self.assertEqual(oq["schema_version"], "positron01.observer_qualification.v1")
        self.assertEqual(oq["n_heldout_roots"], 64)
        self.assertEqual(oq["protocol"]["device"], "cpu")
        self.assertEqual(oq["protocol"]["gpu_vram_mib"], 0)
        self.assertEqual(oq["protocol"]["matched_learned_code_bytes"], 96)

        for method in (
            "SAE_static_recon",
            "BAE_transition_obs",
            "POSITRON_bidir_obs",
            "CTRL_static_only",
            "CTRL_shuffled_visit",
        ):
            self.assertEqual(oq["by_method_overall"][method]["code_bytes"], 96)

        self.assertTrue(oq["by_method_overall"]["CTRL_exact_adjoint_symbolic"]["is_symbolic_upper_bound"])

        neg = oq["negative_results_verified"]
        for key in (
            "R2_sae_high_recon_low_causal_dissociation",
            "R4_unobservable_negative_all_observers_bounded",
            "shuffled_visit_destroys_positron_validity",
            "underlying_model_weights_bit_identical_after_training",
        ):
            val = neg[key]
            passed = val["verified"] if isinstance(val, dict) and "verified" in val else bool(val)
            self.assertTrue(passed, f"Negative result check failed: {key} -> {val}")

        # R2 dissociation check (SAE high recon, collapsed causal; POSITRON strong causal)
        r2 = oq["by_regime"]["R2_dark_fiber_dissociation"]
        self.assertGreater(r2["SAE_static_recon"]["reconstruction_fidelity"], 0.85)
        self.assertLess(r2["SAE_static_recon"]["causal_perturbation_fidelity"], 0.05)
        self.assertGreater(r2["POSITRON_bidir_obs"]["causal_perturbation_fidelity"], 0.85)
        self.assertGreater(r2["POSITRON_bidir_obs"]["semantic_transition_validity"], 0.80)

        # R4 unobservable negative check (Gramian ~ 0, POSITRON 100% honest abstention)
        r4_diag = oq["environment_diagnostics"]["by_regime"]["R4_unobservable_negative"]
        self.assertLess(r4_diag["max_delayed_visible_gramian_norm"], 1e-20)
        r4 = oq["by_regime"]["R4_unobservable_negative"]
        self.assertAlmostEqual(r4["POSITRON_bidir_obs"]["abstention_rate"], 1.0, places=6)
        self.assertLess(r4["CTRL_exact_adjoint_symbolic"]["causal_perturbation_fidelity"], 0.05)

    def test_04_evalmath_frontier_non_compensatory_and_cli_parity(self) -> None:
        receipt_path = POS_DIR / "receipts" / "evalmath_positron_frontier.json"
        self.assertTrue(receipt_path.is_file())
        ef = json.loads(receipt_path.read_text(encoding="utf-8"))

        checks = ef["summary_checks"]
        self.assertTrue(checks["evalmath_preflight_blob_sha1_verified"])
        self.assertTrue(checks["dissociation_confirmed_r2_and_overall"])
        self.assertTrue(checks["sae_disqualified_infeasible_non_compensatory"])
        self.assertTrue(checks["sae_blocked_from_trading_recon_against_causality"])
        self.assertTrue(checks["symbolic_upper_bound_excluded_from_deployable_frontier"])
        self.assertTrue(checks["positron_on_certified_observable_r123_frontier"])
        self.assertTrue(checks["negative_control_sae_blocked_by_evalmath"])
        self.assertFalse(checks["confirmation_authorized"])

        # Observable R1-R3 singleton deployable frontier
        obs = ef["observable_support_r123_audit"]
        self.assertEqual(
            obs["deployable_3d_frontier_primary"]["certified_global_frontier"],
            ["POSITRON_bidir_obs"],
        )
        self.assertEqual(
            obs["deployable_3d_frontier_causal_sensitivity"]["certified_global_frontier"],
            ["POSITRON_bidir_obs"],
        )
        # Pooled N=64 honestly empty under unrelaxed 0.70 floor (due to R4 abstention)
        self.assertEqual(ef["deployable_3d_frontier_primary"]["certified_global_frontier"], [])

        # All 6 EvalMath CLI parity runs verified & confirmation_authorized == False
        runs = ef["evalmath_preflight"]["runs"]
        self.assertEqual(len(runs), 6)
        for slug, run_rec in runs.items():
            self.assertTrue(run_rec["cli_subprocess_parity"]["exact_v2_json_parity"], slug)
            self.assertFalse(run_rec["preflight_report_v2"]["confirmation_authorized"], slug)

        # Five protected reserves custody attestation
        custody = ef["sealed_reserves_custody"]
        custody_text = json.dumps(custody)
        for reserve in PROTECTED_RESERVES:
            self.assertIn(reserve, custody_text)

    def test_05_evalmath_engine_self_test(self) -> None:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, str(POS_DIR / "evalmath_positron_frontier.py"), "--self-test"],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"evalmath_positron_frontier --self-test failed:\n{proc.stdout}\n{proc.stderr}",
        )

    def test_06_sha256sums_manifest_integrity(self) -> None:
        manifest_path = POS_DIR / "SHA256SUMS.txt"
        self.assertTrue(manifest_path.is_file(), "Missing SHA256SUMS.txt")
        lines = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 16)
        for ln in lines:
            digest, rel = ln.split("  ", 1)
            target = POS_DIR / rel
            self.assertTrue(target.is_file(), f"Manifest entry missing on disk: {rel}")
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertEqual(actual, digest, f"SHA-256 mismatch for {rel}")


if __name__ == "__main__":
    unittest.main()
