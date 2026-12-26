#!/usr/bin/env python3
"""BAE-02 Comprehensive CPU Unit & Contract Verification Suite."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

BAE02_DIR = Path(__file__).resolve().parent
if str(BAE02_DIR) not in sys.path:
    sys.path.insert(0, str(BAE02_DIR))

from checkpoint_gate import (  # noqa: E402
    BLOCKED_NEARBY_CHECKPOINTS,
    COMPARISON_CONFOUND_MATRIX,
    PINNED_CHECKPOINTS,
    build_qwen35_24l_schedule,
    require_exclusive_gpu_lease,
    verify_checkpoint_file,
)
from cohort_bae02 import (  # noqa: E402
    EXCLUDED_SEED_BANDS,
    FROZEN_SEED_BANDS,
    REGIMES,
    audit_split_disjointness,
    classify_nietzsche_transition,
    compute_m_snr,
    generate_split,
    validate_play_evidence_blc23_24,
)
from fixture_extractor import verify_and_load_fixture_dir, write_streamed_shard  # noqa: E402
from interaction_stats import EXPECTED_PREFLIGHT_BLOB_SHA1, verify_preflight_blob_sha1  # noqa: E402
from observers import (  # noqa: E402
    choose_matched_budget,
    sae_scaling_monosemanticity_loss,
)
from synthetic_bae02_env import FrozenThreeArchRecurrentSystem  # noqa: E402


class TestBAE02Harness(unittest.TestCase):
    def test_lsa_schedule_fingerprints_exact_match_datagoblin(self) -> None:
        q0 = build_qwen35_24l_schedule("Q0")
        q1 = build_qwen35_24l_schedule("Q1")
        q2 = build_qwen35_24l_schedule("Q2")
        self.assertEqual(q0["num_visits"], 24)
        self.assertEqual(q1["num_visits"], 44)
        self.assertEqual(q2["num_visits"], 44)
        self.assertEqual(q0["fingerprint"], "ff1fe12cb698fb8321a6f36f15006826fd0788547dd2686c9cffc5e75f6f1a62")
        self.assertEqual(q1["fingerprint"], "3df0c8f88f54cd49ed9db99e0ab2e7851e95067082e245faba59152bcedf042b")
        self.assertEqual(q2["fingerprint"], "2d5b9a5cc3b89a973f445eec510cb29691ed0302c905f06ae2bc3b960d2b3029")
        self.assertEqual(q1["physical_visit_counts"], q2["physical_visit_counts"])
        self.assertEqual(q1["metacoda_exit_visits"], [31, 35])
        self.assertEqual(q2["metacoda_exit_visits"], [19, 35])
        # Verify role-matched Q1/Q2 probe physical layers are identical [7, 11, 15, 15].
        self.assertEqual(
            PINNED_CHECKPOINTS["30m_q1_ord"].primary_probe_physical_layers,
            PINNED_CHECKPOINTS["30m_q2_ord"].primary_probe_physical_layers,
        )

    def test_checkpoint_hash_gate_rejects_mismatch_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "model.safetensors"
            fake.write_bytes(b"not-the-real-weights")
            res = verify_checkpoint_file("30m_q1_ord", fake)
            self.assertFalse(res["verified"])
            self.assertEqual(res["status"], "REJECTED_HASH_OR_METADATA_MISMATCH")
            miss = verify_checkpoint_file("30m_q2_ord", Path(td) / "absent.safetensors")
            self.assertFalse(miss["verified"])
            self.assertEqual(miss["status"], "MISSING_FILE")
        # Ensure Base model hash is listed in blocked nearby checkpoints.
        blocked_shas = {b["sha256"] for b in BLOCKED_NEARBY_CHECKPOINTS}
        self.assertIn("c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c", blocked_shas)

    def test_fail_closed_gpu_lease_and_tournament_refusal(self) -> None:
        self.assertFalse(require_exclusive_gpu_lease(None)["authorized"])
        self.assertFalse(require_exclusive_gpu_lease("")["authorized"])
        self.assertFalse(require_exclusive_gpu_lease("auto")["authorized"])
        self.assertTrue(require_exclusive_gpu_lease("LEASE-TEST-01")["authorized"])

        proc_ext = subprocess.run(
            [sys.executable, str(BAE02_DIR / "fixture_extractor.py"), "--live-full"],
            capture_output=True, text=True,
        )
        self.assertEqual(proc_ext.returncode, 2)
        proc_tourn = subprocess.run(
            [sys.executable, str(BAE02_DIR / "run_bae02_tournament.py")],
            capture_output=True, text=True,
        )
        self.assertEqual(proc_tourn.returncode, 2)

    def test_confound_matrix_tags(self) -> None:
        self.assertEqual(
            COMPARISON_CONFOUND_MATRIX["30m_q2_ord_vs_30m_q1_ord"],
            "UNCONFOUNDED_MATCHED_30M_POST_TRAINING",
        )
        self.assertEqual(
            COMPARISON_CONFOUND_MATRIX["30m_q1_ord_vs_stock_qwen08b"],
            "CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING",
        )
        self.assertEqual(
            COMPARISON_CONFOUND_MATRIX["30m_q2_ord_vs_stock_qwen08b"],
            "CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING",
        )

    def test_fresh_cohort_disjointness_and_seed_bands(self) -> None:
        tr = generate_split("bae02_obs_train")
        dv = generate_split("bae02_obs_dev")
        ho = generate_split("bae02_eval_holdout_manifest")
        wit = audit_split_disjointness(tr, dv, ho)
        self.assertTrue(wit["all_checks_passed"])
        self.assertEqual(len(tr), 96)
        self.assertEqual(len(dv), 64)
        self.assertEqual(len(ho), 64)
        # Ensure all BAE-02 seed bands stay outside every excluded band.
        for bname, (blo, bhi) in FROZEN_SEED_BANDS.items():
            for ename, (elo, ehi) in EXCLUDED_SEED_BANDS.items():
                self.assertTrue(bhi < elo or blo > ehi, f"{bname} overlaps {ename}")
        self.assertEqual(len(wit["five_protected_reserves_zero_reads"]), 5)
        for r in wit["five_protected_reserves_zero_reads"]:
            self.assertEqual(r["reads"], 0)

    def test_blc23_24_semantic_evidence_validator(self) -> None:
        dv = generate_split("bae02_obs_dev")
        b3_quad = next(q for q in dv if q["regime"] == "B3_two_hop_alias")
        play = b3_quad["plays"]["orig_sat"]

        good = validate_play_evidence_blc23_24(
            play, predicted_status="VOID",
            cited_quote=play["gold_verbatim_quote"],
            cited_sentence_ids=["S3", "S4"],
        )
        self.assertTrue(good["stage_b_semantic_ok"])

        decoy = validate_play_evidence_blc23_24(
            play, predicted_status="VOID",
            cited_quote=play["sentences"]["S2"],
            cited_sentence_ids=["S2"],
        )
        self.assertFalse(decoy["stage_b_semantic_ok"])

        sc = validate_play_evidence_blc23_24(
            play, predicted_status="ACTIVE",
            cited_quote=play["gold_verbatim_quote"],
            cited_sentence_ids=["S3", "S4"],
        )
        self.assertTrue(sc["self_contradiction"])
        self.assertFalse(sc["stage_b_semantic_ok"])

        omit_alias = validate_play_evidence_blc23_24(
            play, predicted_status="VOID",
            cited_quote=play["gold_verbatim_quote"],
            cited_sentence_ids=["S4"],
        )
        self.assertFalse(omit_alias["stage_a_id_binding_ok"])
        self.assertFalse(omit_alias["stage_b_semantic_ok"])

        self.assertEqual(classify_nietzsche_transition(False, True), "RESOLVE")
        self.assertEqual(classify_nietzsche_transition(True, True), "PRESERVE_VALID")
        self.assertEqual(classify_nietzsche_transition(False, False), "REINFORCE_WRONG")
        self.assertEqual(classify_nietzsche_transition(True, False), "REGRESS")
        self.assertEqual(classify_nietzsche_transition(True, True, abstained=True), "UNKNOWN")
        self.assertGreater(compute_m_snr([1.2, 1.4], [0.1, 0.2])["m_snr"], 0.9)

    def test_matched_observer_budgets_24d_and_1024d(self) -> None:
        b24 = choose_matched_budget(24, 4, rank_unit=8)
        b1024 = choose_matched_budget(1024, 4, rank_unit=16)
        self.assertLessEqual(b24.max_relative_param_delta, 0.015)
        self.assertLessEqual(b1024.max_relative_param_delta, 0.005)

    def test_sae_scaling_monosemanticity_cheat_resistance(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 1.0, size=(12, 8))
        We = rng.normal(0.0, 0.4, size=(10, 8))
        be = np.zeros(10)
        Wd = rng.normal(0.0, 0.4, size=(8, 10))
        bd = np.zeros(8)
        l1_a = sae_scaling_monosemanticity_loss(X, We, be, Wd, bd, lambda_l1=0.15)[2]
        l1_b = sae_scaling_monosemanticity_loss(X, We / 5.0, be / 5.0, Wd * 5.0, bd, lambda_l1=0.15)[2]
        self.assertAlmostEqual(l1_a, l1_b, places=5)

    def test_shared_frozen_blocks_and_vjp_fd_parity(self) -> None:
        env = FrozenThreeArchRecurrentSystem(seed=20261226)
        sha_before = env.weights_sha256_shared_q1_q2
        for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
            err = env.verify_vjp_finite_difference(arm)
            self.assertLess(err, 1e-7, f"FD err too high on {arm}: {err}")
        # Confirm Q1 (flat) and Q2 (nested) execute distinct trajectories on shared weights.
        h0 = np.random.default_rng(19).normal(0.0, 0.4, size=24)
        H1, y1, lam1 = env.forward_and_vjp("30m_q1_ord", h0)
        H2, y2, lam2 = env.forward_and_vjp("30m_q2_ord", h0)
        self.assertGreater(float(np.max(np.abs(H1 - H2))), 1e-3)
        self.assertGreater(abs(y1 - y2), 1e-3)
        self.assertGreater(float(np.max(np.abs(lam1 - lam2))), 1e-3)
        self.assertEqual(env.weights_sha256_shared_q1_q2, sha_before)

    def test_streamed_fixture_roundtrip_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = Path(td)
            arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
            smeta = write_streamed_shard(fdir, 0, {"H": arr})
            (fdir / "fixture_manifest.json").write_text(
                json.dumps({"shards": [smeta]}), encoding="utf-8"
            )
            loaded = verify_and_load_fixture_dir(fdir)
            np.testing.assert_array_equal(loaded["H"], arr)
            # Tamper shard and confirm hard ValueError rejection.
            sp = fdir / smeta["filename"]
            sp.write_bytes(sp.read_bytes() + b"X")
            with self.assertRaises(ValueError):
                verify_and_load_fixture_dir(fdir)

    def test_evalmath_preflight_blob_sha1_and_cpu_receipt(self) -> None:
        self.assertEqual(verify_preflight_blob_sha1(), EXPECTED_PREFLIGHT_BLOB_SHA1)
        rec_path = BAE02_DIR / "receipts" / "cpu_qualification" / "bae02_cpu_qualification_receipt.json"
        if rec_path.is_file():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            self.assertTrue(rec["all_cli_parity_passed"])
            self.assertEqual(rec["gpu_vram_mib"], 0)
            self.assertEqual(rec["base_weight_updates"], 0)
            self.assertFalse(rec["confirmation_authorized"])
            self.assertTrue(rec["sae_scaling_monosemanticity_audit"]["scaling_cheat_blocked"])
            # Check all 4 regimes present & B4 abstention fires for POSITRON.
            pos_q2 = rec["scorecards"]["30m_q2_ord"]["POSITRON_bidir_obs"]
            self.assertGreaterEqual(pos_q2["unobservable_b4"]["abstention_rate"], 0.90)

    def test_real_tournament_receipt_invariants(self) -> None:
        rec_path = BAE02_DIR / "receipts" / "real_tournament" / "bae02_real_tournament_receipt.json"
        ext_path = BAE02_DIR / "receipts" / "real_tournament" / "full_extraction_summary.json"
        self.assertTrue(rec_path.is_file() and ext_path.is_file())
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        ext = json.loads(ext_path.read_text(encoding="utf-8"))
        self.assertEqual(rec["base_weight_updates"], 0)
        self.assertEqual(ext["base_weight_updates"], 0)
        self.assertTrue(rec["holdout_manifest_sealed"])
        self.assertFalse(rec["confirmation_authorized"])
        self.assertTrue(rec["all_cli_parity_passed"])
        self.assertEqual(rec["evalmath_preflight_blob_sha1"], EXPECTED_PREFLIGHT_BLOB_SHA1)
        self.assertLessEqual(rec["observer_budget_1024d"]["max_relative_param_delta"], 0.005)
        for arm_key, spec in PINNED_CHECKPOINTS.items():
            am = ext["arms"][arm_key]
            self.assertEqual(am["weights_sha256_before"], spec.weights_sha256)
            self.assertEqual(am["weights_sha256_after"], spec.weights_sha256)
            self.assertTrue(am["train"]["all_finite"] and am["dev"]["all_finite"])
            # Zero test-time backward pass on dev split.
            self.assertEqual(am["dev"]["vjp_nonzero_plays"], 0)
            self.assertEqual(am["train"]["vjp_nonzero_plays"], 384)
        self.assertEqual(len(rec["observer_x_architecture_interactions"]), 75)
        self.assertEqual(len(rec["evalmath_preflight_runs"]), 9)
        self.assertTrue(all(r["strict_exit_code"] == 2 and r["statistical_gate"] == "BLOCKED" for r in rec["evalmath_preflight_runs"]))


if __name__ == "__main__":
    unittest.main()
