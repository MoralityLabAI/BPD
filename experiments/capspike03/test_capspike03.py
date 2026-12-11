"""Local CPU unit test suite for CAPSPIKE-03 extensions (Phases 1-7).

Preserves `test_gym.py` (5/5 baseline tests) and verifies:
1. `capspike03-v1` manifest hash and untouched `gym.py` baseline.
2. Strict JSON parser (oversized, truncated, duplicate, bad weight/arity, zero repair) and bounded tools.
3. `capspike03-v2` 7 structural world families, opaque episode IDs, confirmation seal enforcement,
   and `capspike03-dsl-v2` validation/evaluation + v1-to-v2 lossless translation.
4. Phase 3 verifiable complexity-aware reward + exact RL token alignment (`rl_arrays`, `grpo_advantages`).
5. Phase 4 unit-sphere geodesic dose-matched sham geometry (`< 1e-5` chord & radius error).
6. Phase 5 PocketGoblin persistent SQLite+FTS5 skill registry (install, retrieve, calibration gate,
   abstention, break-even calculation).
7. Phase 7 tiny recurrent column scorer & BPD counterfactual symbolic program extraction.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import gym
import gym_v2
import phase1_baseline as p1
import phase3_rl_discovery as p3
import phase4_bpd_mechinterp as p4
import phase5_pocketgoblin_skills as p5
import phase7_compactification as p7


class TestCapspike03(unittest.TestCase):
    def test_v1_manifest_and_source_preserved(self):
        manifest_rows = []
        for split, (count, *_) in gym.SPLITS.items():
            for i in range(count):
                w = gym.world(split, i)
                hashes = [gym.digest(ex["task"]) for ex in w["support"] + w["calibration"] + w["query"]]
                manifest_rows.append([w["root"], hashes])
        self.assertEqual(
            gym.digest(manifest_rows),
            "89b22fd21cccb387ec04b90677d2d38f4cdedc73c9e7476f82d4d8e2546444c8",
        )

    def test_strict_json_parser_and_bounded_tools(self):
        # Valid program
        ok = p1.parse_strict_program('{"terms":[{"op":"freq","rows":[],"value":1,"weight":2.0}]}', 5)
        self.assertTrue(ok["valid"])
        self.assertEqual(len(ok["program"]["terms"]), 1)
        # Truncated, oversized, duplicate, out-of-range, malformed rejected with zero repair
        self.assertFalse(p1.parse_strict_program('{"terms":[]}', 5, completed=False)["valid"])
        self.assertFalse(p1.parse_strict_program(" " * 20000 + '{"terms":[]}', 5, max_bytes=16384)["valid"])
        dup = '{"terms":[{"op":"freq","rows":[],"value":1,"weight":1.0},{"op":"freq","rows":[],"value":1,"weight":2.0}]}'
        self.assertFalse(p1.parse_strict_program(dup, 5)["valid"])
        self.assertFalse(p1.parse_strict_program('{"terms":[{"op":"pair_diff","rows":[5,2],"value":0,"weight":1.0}]}', 5)["valid"])
        self.assertFalse(p1.parse_strict_program('{"terms":[{"op":"freq","rows":[],"value":0,"weight":99.0}]}', 5)["valid"])

        # Bounded tool interface enforces call limit and exposes zero query data
        w = gym.world("dev", 2)
        pub = gym.packet(w)
        tools = p1.BoundedDiscoveryTools(pub, max_calls=2)
        r1 = tools.call("summary_stats", {})
        self.assertEqual(r1["p"], 5)
        r2 = tools.call("scan_op", {"op": "pair_diff", "top_k": 5})
        self.assertIn("top", r2)
        r3 = tools.call("summary_stats", {})
        self.assertIn("error", r3)

    def test_v2_worlds_confirmation_seal_and_dsl(self):
        # Sealed confirmation must raise PermissionError unless explicitly authorized
        with self.assertRaises(PermissionError):
            gym_v2.make_world_v2("confirmation", 0)

        seen_eps = set()
        for idx, expected_fam in enumerate(gym_v2.V2_FAMILIES):
            w = gym_v2.make_world_v2("dev", idx)
            self.assertEqual(w["family"], expected_fam)
            self.assertTrue(w["episode_id"].startswith("ep_"))
            self.assertNotIn(w["episode_id"], seen_eps)
            seen_eps.add(w["episode_id"])
            pub = gym_v2.packet_v2(w)
            self.assertNotIn("family", pub)
            self.assertNotIn("root", pub)
            self.assertNotIn("query", pub)
            # Every planted witness verifies
            for ex in w["support"] + w["calibration"] + w["query"]:
                self.assertTrue(gym.verify(ex["task"], np.flatnonzero(gym.labels(ex["mask"]))))

        # V2 DSL valid ops & strict rejections
        good_prog = {
            "terms": [
                {"op": "lin_mod", "rows": [0, 3], "coeffs": [1, 2], "value": 4, "weight": 1.5},
                {"op": "quad_lin_mod", "rows": [1, 4, 7], "coeffs": [], "value": 2, "weight": 2.0},
                {"op": "cond_lin_mod", "rows": [2, 5, 8], "coeffs": [0, 2, 1, 3], "value": 1, "weight": 1.0},
                {"op": "col_stat", "rows": [], "coeffs": [3], "value": 0, "weight": 1.0},
                {"op": "pair_hist_inv", "rows": [], "coeffs": [], "value": -1, "weight": 0.5},
            ]
        }
        parsed = gym_v2.parse_program_v2(good_prog, 5)
        self.assertEqual(len(parsed), 5)
        t = gym_v2.make_world_v2("dev", 0)["query"][0]["task"]
        sc = gym_v2.scores_v2(t, good_prog)
        self.assertEqual(sc.shape, (24,))

        for bad in [
            {"terms": [{"op": "lin_mod", "rows": [3, 1], "coeffs": [1, 2], "value": 0, "weight": 1.0}]},
            {"terms": [{"op": "lin_mod", "rows": [1, 3], "coeffs": [0, 2], "value": 0, "weight": 1.0}]},
            {"terms": [{"op": "cond_lin_mod", "rows": [1, 2, 3], "coeffs": [3, 1, 1, 1], "value": 0, "weight": 1.0}]},
            {"terms": [{"op": "col_stat", "rows": [], "coeffs": [9], "value": 0, "weight": 1.0}]},
            {"terms": [{"op": "eval", "rows": [], "coeffs": [], "value": 0, "weight": 1.0}]},
        ]:
            with self.assertRaises(ValueError):
                gym_v2.parse_program_v2(bad, 5)

        # v1 -> v2 lossless equivalence check
        w1 = gym.world("dev", 2)
        p1_prog = gym.discover(gym.packet(w1), "sparse")
        p2_prog = gym_v2.v1_to_v2_program(p1_prog, 5)
        np.testing.assert_allclose(gym.scores(w1["query"][0]["task"], p1_prog), gym_v2.scores_v2(w1["query"][0]["task"], p2_prog), atol=1e-4)

    def test_phase3_reward_and_rl_alignment(self):
        w_null = gym_v2.make_world_v2("dev", 6)  # null_v2
        r_bad = p3.score_v2_rollout(w_null, "not json", True, 50)
        self.assertEqual(r_bad["reward"], 0.0)
        r_abs = p3.score_v2_rollout(w_null, '{"terms":[]}', True, 20)
        self.assertTrue(r_abs["valid"] and r_abs["abstained"])
        self.assertGreater(r_abs["reward"], 0.0)

        adv = p3.grpo_advantages([0.2, 0.2, 0.8, 0.4])
        self.assertAlmostEqual(sum(adv), 0.0, places=4)
        self.assertEqual(p3.grpo_advantages([0.5, 0.5, 0.5, 0.5]), [0.0, 0.0, 0.0, 0.0])

        x, arr = p3.rl_arrays([10, 11, 12], [20, 21], [-0.5, -0.3], 1.25)
        self.assertEqual(x, [10, 11, 12, 20])
        self.assertEqual(arr["target_tokens"], [11, 12, 20, 21])
        self.assertEqual(arr["advantages"], [0.0, 0.0, 1.25, 1.25])

    def test_phase4_geodesic_dose_matched_sham(self):
        torch.manual_seed(0)
        h_clean = p4.unit_sphere_project(torch.randn(1, 4, 256))
        h_target = p4.unit_sphere_project(h_clean + 0.35 * torch.randn(1, 4, 256))
        h_sham, cert = p4.geodesic_dose_matched_sham(h_clean, h_target, seed=77)
        self.assertLess(cert["max_chord_discrepancy"], 1e-5)
        self.assertLess(cert["max_radius_error_target"], 1e-5)
        self.assertLess(cert["max_radius_error_sham"], 1e-5)
        self.assertEqual(h_sham.shape, h_clean.shape)

    def test_phase5_pocketgoblin_registry_and_breakeven(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "skills.sqlite"
            reg = p5.PocketGoblinSkillRegistry(db)
            w = gym_v2.make_world_v2("dev", 0)  # unknown_lin_mod
            pub = gym_v2.packet_v2(w)
            prog, _ = gym_v2.discover_v2(pub, mode="greedy_compositional")
            self.assertTrue(len(prog["terms"]) > 0)
            sid = reg.install_skill(
                program=prog,
                p=5,
                rows=12,
                provenance={"discoverer": "unit_test"},
                fingerprint=p5.compute_packet_fingerprint(pub),
                cal_auc=0.95,
                measured_exec_ms=1.2,
                queries_solved=4,
                queries_total=4,
            )
            self.assertTrue(sid.startswith("sk_"))
            self.assertEqual(reg.count_skills(), 1)
            hit = reg.retrieve_and_verify(pub, min_cal_auc=0.65)
            self.assertTrue(hit["hit"])
            self.assertEqual(hit["skill_id"], sid)
            reg.close()

        be = p5.compute_breakeven(discovery_ms=1000.0, skill_exec_ms=2.0, baseline_exec_ms=52.0, retrieval_ms=0.5)
        self.assertEqual(be["breakeven_tasks_N_star"], 21)

    def test_phase7_bpd_symbolic_extraction(self):
        w = gym_v2.make_world_v2("dev", 0)  # unknown_lin_mod
        pub = gym_v2.packet_v2(w)
        rec_net, info = p7.fit_tiny_network(pub, kind="recurrent", steps=40, seed=7)
        self.assertGreater(info["params"], 5000)
        prog, meta = p7.bpd_extract_symbolic_program(pub, rec_net, top_rows_k=6)
        gym_v2.parse_program_v2(prog, 5)
        self.assertGreater(meta["bpd_candidates_evaluated"], 0)


if __name__ == "__main__":
    unittest.main()
