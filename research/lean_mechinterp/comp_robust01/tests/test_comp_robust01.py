"""Unit tests for BPD-COMP-ROBUST-01 exact integer parity, dose matching, complement orthogonality, and fake-target hygiene."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import sys
import unittest

import numpy as np

COMP_DIR = Path(__file__).resolve().parents[1]
LVMI_DIR = COMP_DIR.parent / "lvmi02"
sys.path.insert(0, str(COMP_DIR))
sys.path.insert(0, str(LVMI_DIR))

import core
from model import resume_from_v1_to_v3_logits, resume_from_v2_to_logits, visit1_state, visit2_state
from task import DEV_OPS, DEV_RESET_OPS, DEV_REVERSIBLE_OPS, V1_CANONICAL_4, V2_RECIPIENTS, apply_op, v1_state_of, v2_donor_index_for_state, v2_state_of
from transport import add_persistent_delta, apply_upstream_bundle, l2_sq


def _load_sample_model(arch: str = "tied", seed: int = 10) -> dict:
    # Uses disjoint transport_fit checkpoint so unit tests stay clean
    p = LVMI_DIR / "results" / "transport_fit" / arch / f"seed_{seed}" / "final" / "model.json"
    if not p.exists():
        p = LVMI_DIR / "results" / "transport_fit" / arch / f"seed_{seed}" / "model.json"
    return json.loads(p.read_text(encoding="utf-8"))


class FastIntParityTests(unittest.TestCase):
    def test_fast_int_matches_lvmi02_python_exact_on_v1_v2_perturbations(self):
        rng = random.Random(42)
        for arch in ("tied", "untied"):
            mdl = _load_sample_model(arch, seed=10)
            fmdl = core.FastIntModel(mdl)
            v1_list = [visit1_state(mdl, (p[0], p[1], p[2])) for p in V2_RECIPIENTS]
            op2_embs = np.stack([fmdl.op_embs[p[3]] for p in V2_RECIPIENTS], axis=0)
            c1 = np.asarray([[rng.randrange(-30, 31) for _ in range(24)] for _ in V2_RECIPIENTS], dtype=np.int64)
            c2 = np.asarray([[rng.randrange(-30, 31) for _ in range(24)] for _ in V2_RECIPIENTS], dtype=np.int64)
            v1_arr = np.asarray(v1_list, dtype=np.int64)
            h1_p = core.persistent_to_state_batch(v1_arr, c1)
            h2_p = fmdl.step_visit_full(h1_p, op2_embs, 1)
            h2_tot = core.persistent_to_state_batch(h2_p, c2)
            lg_dev = fmdl.v2_to_dev_logits(h2_tot)  # (16, 6, 4)

            for r_idx, p2 in enumerate(V2_RECIPIENTS):
                py_h1 = add_persistent_delta(v1_list[r_idx], c1[r_idx].tolist())
                # Compare v1 -> v2 -> v3 directly via lvmi02/model.py
                py_h2 = add_persistent_delta(
                    core.LVMI02_DIR and __import__("model").resume_from_v1_to_v2(mdl, py_h1, p2[3]),
                    c2[r_idx].tolist(),
                )
                for oi, op in enumerate(DEV_OPS):
                    py_lg = resume_from_v2_to_logits(mdl, py_h2, op)
                    self.assertEqual(lg_dev[r_idx, oi].tolist(), py_lg)


class DoseMatchingTests(unittest.TestCase):
    def test_match_integer_dose_accuracy_and_infeasible_handling(self):
        rng = random.Random(123)
        for sup_name in ("narrow_2d", "qtok_8d", "mid_16d", "broad_24d"):
            sup = core.SUPPORTS_V2[sup_name]
            for _ in range(50):
                d24 = [rng.randrange(-100, 101) for _ in range(24)]
                if sum(d24[i] ** 2 for i in sup) == 0:
                    d24[sup[0]] = 5
                target_sq = rng.randrange(16, 25000)
                out, meta = core.match_integer_dose(d24, sup, target_sq)
                self.assertTrue(meta["feasible"])
                self.assertEqual(l2_sq(out), meta["actual_l2_sq"])
                # Strictly confined to support
                for i in range(24):
                    if i not in sup:
                        self.assertEqual(out[i], 0)
                # On >=8D, greedy L2^2 refinement should always meet frozen tolerance
                if len(sup) >= 8:
                    self.assertTrue(meta["within_tolerance"], f"{sup_name}: {meta}")

        # Infeasible zero direction must NOT silently succeed or drop
        out0, meta0 = core.match_integer_dose([0] * 24, core.SUPPORTS_V2["narrow_2d"], 400)
        self.assertFalse(meta0["feasible"])
        self.assertFalse(meta0["within_tolerance"])
        self.assertEqual(out0, [0] * 24)

    def test_matched_random_on_support_exact_l2_sq(self):
        rng = random.Random(999)
        for dim in (8, 16, 22, 24, 32, 46, 48):
            for t_sq in (0, 1, 7, 64, 513, 2048, 9999):
                vec = core.matched_random_on_support(dim, t_sq, rng)
                self.assertEqual(len(vec), dim)
                self.assertEqual(sum(v * v for v in vec), t_sq)


class ComplementAndFakeTargetTests(unittest.TestCase):
    def test_exhaustive_and_adversarial_complement_orthogonality_and_bounds(self):
        mdl = _load_sample_model("tied", seed=10)
        fmdl = core.FastIntModel(mdl)
        v1_canon = [visit1_state(mdl, p) for p in V1_CANONICAL_4]
        v2_all = [visit2_state(mdl, p) for p in V2_RECIPIENTS]
        # Small 4-pair slice
        pairs = [(r, (v2_state_of(V2_RECIPIENTS[r]) + 1) % 4) for r in range(4)]
        v1_base = np.asarray([visit1_state(mdl, (V2_RECIPIENTS[r][0], V2_RECIPIENTS[r][1], V2_RECIPIENTS[r][2])) for r, _ in pairs], dtype=np.int64)
        v1_alt = np.asarray([v1_canon[(v1_state_of((V2_RECIPIENTS[r][0], V2_RECIPIENTS[r][1], V2_RECIPIENTS[r][2])) + 2) % 4] for r, _ in pairs], dtype=np.int64)
        v2_base = np.asarray([v2_all[r] for r, _ in pairs], dtype=np.int64)
        v2_alt = np.asarray([v2_all[v2_donor_index_for_state((v2_state_of(V2_RECIPIENTS[r]) + 2) % 4, r)] for r, _ in pairs], dtype=np.int64)
        op2_embs = np.stack([fmdl.op_embs[V2_RECIPIENTS[r][3]] for r, _ in pairs], axis=0)
        edit_d24 = np.asarray([apply_upstream_bundle(v2_all[r], v2_all[v2_donor_index_for_state(s_star, r)], ("query_subspace",))[1] for r, s_star in pairs], dtype=np.int64)
        rev_t = core.build_target_tuples("real_target", [s for _, s in pairs])
        rst_t = np.asarray([[apply_op(s, op) for op in DEV_RESET_OPS] for _, s in pairs], dtype=np.int64)
        b_sq = np.asarray([500] * 4, dtype=np.int64)

        for scope, expected_n in (("v1_only", 27), ("v2_only", 27), ("joint_v1_v2", 729)):
            ex = core.evaluate_exhaustive_joint_complement(
                fmdl, v1_base, v1_alt, v2_base, v2_alt, op2_embs,
                edit_d24, core.SUPPORTS_V2["narrow_2d"], rev_t, rst_t, b_sq, scope,
            )
            self.assertEqual(ex["n_configs_enumerated"], expected_n)
            self.assertTrue(ex["exact_worst_case_over_fixture"])
            self.assertTrue(bool(np.all(ex["total_comp_l2"] <= math.sqrt(500) + 1e-9)))

            adv = core.evaluate_adversarial_coord_complement(
                fmdl, v1_base, v2_base, op2_embs,
                edit_d24, core.SUPPORTS_V2["narrow_2d"], rev_t, rst_t, b_sq, scope,
                budget_evals=64,
            )
            self.assertLessEqual(adv["evals_used_per_pair"], 64)
            self.assertFalse(adv["exact_worst_case_over_fixture"])
            self.assertEqual(adv["interpretation"], "lower_bound_on_worst_case_damage")

    def test_fake_targets_never_match_valid_z4_and_equal_discovery_budget(self):
        # Verify fake targets are strictly disjoint from all 4 valid Z_4 signatures
        valid_sigs = {tuple(apply_op(s, op) for op in DEV_REVERSIBLE_OPS) for s in range(4)}
        for kind in ("fake_constant", "fake_reflection"):
            sigs = core.build_target_tuples(kind, [0, 1, 2, 3]).tolist()
            for row in sigs:
                self.assertNotIn(tuple(row), valid_sigs)

        mdl = _load_sample_model("tied", seed=10)
        fmdl = core.FastIntModel(mdl)
        v2_sub = np.asarray([visit2_state(mdl, p) for p in V2_RECIPIENTS[:4]], dtype=np.int64)
        s_stars = [(v2_state_of(V2_RECIPIENTS[r]) + 1) % 4 for r in range(4)]
        rst_t = np.asarray([[apply_op(s, op) for op in DEV_RESET_OPS] for s in s_stars], dtype=np.int64)
        b_sq = np.asarray([2500] * 4, dtype=np.int64)
        for sup_name in ("narrow_2d", "broad_24d"):
            for kind in ("real_target", "fake_constant", "fake_reflection"):
                res = core.discover_write_budgeted(
                    fmdl, v2_sub, core.SUPPORTS_V2[sup_name],
                    core.build_target_tuples(kind, s_stars), rst_t, b_sq,
                    budget_evals=64, seed=20261222,
                )
                self.assertEqual(res["evals_used_per_pair"], 64)
                self.assertTrue(bool(np.all(np.sum(res["delta24"] ** 2, axis=-1) <= b_sq)))

    def test_pinned_evalmath_sha256_and_registration_present(self):
        reg = json.loads((COMP_DIR / "REGISTRATION.json").read_text(encoding="utf-8"))
        em_path = LVMI_DIR / "vendor" / "evalmath_preflight.py"
        actual_sha = hashlib.sha256(em_path.read_bytes()).hexdigest()
        self.assertEqual(actual_sha, reg["evalmath"]["preflight_sha256"])
        self.assertTrue(reg["evidence_status"]["pilot_from_development_only"])
        self.assertFalse(reg["evidence_status"]["heldout_sealed"])
        self.assertFalse(reg["evidence_status"]["confirmation_authorized"])


if __name__ == "__main__":
    unittest.main()
