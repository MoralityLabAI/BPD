#!/usr/bin/env python3
"""Unit & Contract Verification Suite for BAE-03 (Looped BAEs vs Non-Looped SAEs)."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bae03_observers import (  # noqa: E402
    FlatLinearAE,
    FlatPositronAE,
    LoopedBidirBAE,
    LoopedGatedBAE,
    PerVisitSAE,
    ScalingMonosemanticitySAE,
    TopKSAE,
    choose_bae03_specs,
    count_params,
)
from implicit_conflict_cohort import BANNED_CUES, generate_implicit_cohort  # noqa: E402

EXPECTED_PREFLIGHT_BLOB = "bc45006d675378ab963aae42dd3270939e25e150"


class TestBAE03(unittest.TestCase):
    def test_preflight_blob_exact(self) -> None:
        raw = (HERE / "evalmath_preflight.py").read_bytes()
        sha1 = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
        self.assertEqual(sha1, EXPECTED_PREFLIGHT_BLOB)

    def test_iso_param_budgets_within_one_percent(self) -> None:
        sp = choose_bae03_specs(1024, 4)
        small = [
            count_params(ScalingMonosemanticitySAE(1024, sp["sae_under_m"])),
            count_params(TopKSAE(1024, sp["sae_under_m"], 16)),
            count_params(PerVisitSAE(1024, 4, sp["sae_pervisit_m"])),
            count_params(FlatLinearAE(4096, sp["k_bae_flat"])),
            count_params(FlatPositronAE(4096, sp["k_pos_flat"])),
            count_params(LoopedGatedBAE(1024, sp["k_loop_small"])),
            count_params(LoopedBidirBAE(1024, sp["k_bidir_small"])),
        ]
        self.assertLessEqual((max(small) - min(small)) / max(small), 0.01)
        big = [
            count_params(ScalingMonosemanticitySAE(1024, 2048)),
            count_params(LoopedGatedBAE(1024, sp["k_loop_2x"])),
            count_params(LoopedBidirBAE(1024, sp["k_bidir_2x"])),
        ]
        self.assertLessEqual((max(big) - min(big)) / max(big), 0.01)

    def test_implicit_cohort_zero_banned_cues_and_manifest(self) -> None:
        c = generate_implicit_cohort()
        self.assertEqual(c["seed_band"], [960001, 960060])
        self.assertEqual(c["n_quads"], 60)
        self.assertEqual(c["n_plays"], 120)
        sha = hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        man = json.loads((HERE / "receipts" / "bae03_implicit_cohort_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(sha, man["cohort_sha256"])
        for q in c["quads"]:
            for pv in q["plays"].values():
                body = pv["prompt"].split("Passage:\n", 1)[1].split("\nQuestion:", 1)[0].lower()
                for cue in BANNED_CUES:
                    self.assertNotIn(cue, body)

    def test_receipts_read_only_no_sealed_cohorts(self) -> None:
        for fn in (
            "bae03_implicit_extraction_summary.json",
            "bae03_wp1_wp2_receipt.json",
            "bae03_wp3_live_interventions.json",
            "bae03_wp4_implicit_and_ood.json",
        ):
            d = json.loads((HERE / "receipts" / fn).read_text(encoding="utf-8"))
            self.assertEqual(d["base_weight_updates"], 0)
            self.assertFalse(d["sealed_cohorts_opened"])
        wp3 = json.loads((HERE / "receipts" / "bae03_wp3_live_interventions.json").read_text(encoding="utf-8"))
        for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
            ar = wp3["arms"][arm]
            self.assertEqual(ar["weights_sha256_before"], ar["weights_sha256_after"])
            self.assertEqual(ar["base_weight_updates"], 0)
        ext = json.loads((HERE / "receipts" / "bae03_implicit_extraction_summary.json").read_text(encoding="utf-8"))
        for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
            ar = ext["arms"][arm]
            self.assertEqual(ar["weights_sha256_before"], ar["weights_sha256_after"])
            self.assertTrue(ar["implicit"]["all_finite"])
            self.assertEqual(ar["implicit"]["vjp_nonzero_plays"], 0)

    def test_sct_locked_confirm_wire_bytes_and_codec(self) -> None:
        import numpy as np
        from sct_observers import pack_hybrid, unpack_hybrid

        z = np.linspace(-1.0, 1.0, 96)
        v = np.array([0, 1, 2, 3] * 4)
        a = np.arange(16) * 23
        val = np.linspace(-0.5, 0.5, 16)
        buf = pack_hybrid(z, v, a, val, 256)
        self.assertEqual(len(buf), 256)
        uz, (uv, ua, uval) = unpack_hybrid(buf, 96)
        self.assertTrue(np.allclose(uz, z, atol=1e-2))
        self.assertTrue(np.array_equal(uv, v) and np.array_equal(ua, a))
        self.assertTrue(np.allclose(uval, val, atol=1e-2))

        lock_raw = (HERE / "receipts" / "LOCKED_PREREG_BEFORE_CONFIRM.json").read_bytes()
        lsha = hashlib.sha256(lock_raw).hexdigest()
        sha_txt = (HERE / "receipts" / "LOCKED_PREREG_SHA256.txt").read_text(encoding="utf-8").split()[0]
        self.assertEqual(lsha, sha_txt)
        conf = json.loads((HERE / "receipts" / "bae03_sct_fresh_confirm_receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(conf["locked_prereg_sha256"], lsha)
        self.assertEqual(conf["base_weight_updates"], 0)
        self.assertFalse(conf["sealed_reserves_opened"])
        self.assertFalse(conf["basil_confirm_cohort_reopened"])
        for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
            ar = conf["arms"][arm]
            self.assertEqual(ar["weights_sha256_before"], ar["weights_sha256_after"])
            for bname, blim in (("tight_256B", 256), ("med_512B", 512)):
                for m, sc in ar["budgets"][bname]["scores"].items():
                    self.assertLessEqual(sc["bytes_max"], blim, f"{arm}/{bname}/{m} exceeded {blim} B")


if __name__ == "__main__":
    unittest.main()
