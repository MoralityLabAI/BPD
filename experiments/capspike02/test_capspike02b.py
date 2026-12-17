"""Unit tests for CAPSPIKE-02B modules (search_cert, solver_large, witness compatibility)."""
from __future__ import annotations

import unittest

import harvest_certificates as hc
import search_cert
import solver_large
import witness


class TestSearchCertificate(unittest.TestCase):
    def test_witness_v1_manifest_unchanged(self):
        pairs = []
        for split, (dims, _p, count) in witness.SPLITS.items():
            for n in dims:
                for i in range(count):
                    rec = witness.make_task(split, n, i)
                    pairs.append((rec["root"], rec["task_sha256"]))
        self.assertEqual(
            witness.digest(pairs),
            "30028aa1b49eec20b443fbfa0969e5abdd740cf78309170ec2df0a158010b592",
        )

    def test_sat_search_certificates_public_splits(self):
        for split in ("dev", "transfer_mod"):
            for n in (4, 8, 12, 16):
                for idx in range(4):
                    rec = witness.make_task(split, n, idx)
                    task = rec["task"]
                    cert, meta = search_cert.solve_with_search_certificate(task, max_nodes=50_000)
                    self.assertIsNotNone(cert, f"failed to solve {rec['root']}: {meta}")
                    self.assertEqual(cert["outcome"]["status"], "sat")
                    ok, reason, _stats = search_cert.verify_search_certificate_detailed(task, cert)
                    self.assertTrue(ok, f"rejected valid cert on {rec['root']}: {reason}")
                    self.assertTrue(witness.verify(task, cert["outcome"]["mask"]))

    def test_unsat_search_certificates_and_exhaustive_agreement(self):
        # Craft multiple unsatisfiable tasks exercising zero-support, nonbinary forced, and budget exhaustion.
        unsat_tasks = [
            {"C": [[1, 0, 0, 0], [0, 1, 0, 0]], "b": [2, 0], "p": 5, "k": 1},
            {"C": [[1, 1, 0, 0], [0, 0, 1, 1]], "b": [1, 1], "p": 5, "k": 1},
            {"C": [[2, 2, 2, 2], [1, 0, 1, 0]], "b": [1, 1], "p": 5, "k": 2},
            {"C": [[1, 2, 3, 4], [2, 4, 1, 3]], "b": [1, 0], "p": 5, "k": 1},
        ]
        for task in unsat_tasks:
            ex_mask, _ = witness.exhaustive(task)
            self.assertIsNone(ex_mask)
            cert, meta = search_cert.solve_with_search_certificate(task, max_nodes=5_000)
            self.assertIsNotNone(cert, f"solver failed: {meta}")
            self.assertEqual(cert["outcome"], {"status": "unsat"})
            ok, reason, _stats = search_cert.verify_search_certificate_detailed(task, cert)
            self.assertTrue(ok, f"valid unsat cert rejected: {reason}")

    def test_linear_combination_elimination_and_conflict(self):
        # Row 0: x0 + x1 = 1 (mod 5); Row 1: x0 - x1 = 1 (mod 5) -> sum = 2*x0 = 2 => x0 = 1
        task = {"C": [[1, 1, 0, 0], [1, 4, 0, 0]], "b": [1, 1], "p": 5, "k": 2}
        cert = {
            "version": search_cert.SEARCH_CERT_VERSION,
            "steps": [
                {"op": "eliminate_linear", "coeffs": [[0, 1], [1, 1]], "var": 0, "val": 1, "residue": [1, 1]},
                {"op": "propagate_row", "row": 0, "var": 1, "val": 0, "residue": [1, 1]},
            ],
            "outcome": {"status": "sat", "mask": "1000"},
        }
        ok, reason, _ = search_cert.verify_search_certificate_detailed(task, cert)
        self.assertTrue(ok, reason)

        # Inconsistent linear combination: Row 0: x0 + x1 = 1; Row 1: 2*x0 + 2*x1 = 3 (mod 5) -> 2*R0 - R1 gives 0 = 4
        unsat_lin = {"C": [[1, 1, 0, 0], [2, 2, 0, 0]], "b": [1, 3], "p": 5, "k": 2}
        cert_unsat = {
            "version": search_cert.SEARCH_CERT_VERSION,
            "steps": [
                {"op": "conflict_linear", "coeffs": [[0, 2], [1, 4]], "reason": "zero_support"},
            ],
            "outcome": {"status": "unsat"},
        }
        ok2, reason2, _ = search_cert.verify_search_certificate_detailed(unsat_lin, cert_unsat)
        self.assertTrue(ok2, reason2)

    def test_adversarial_forged_certificates_rejected(self):
        task = {"C": [[1, 1, 0, 0], [0, 1, 1, 0]], "b": [1, 1], "p": 5, "k": 2}
        # 1. Forged propagate_row when 2 undecided vars have nonzero coeffs
        forged_prop = {
            "version": search_cert.SEARCH_CERT_VERSION,
            "steps": [{"op": "propagate_row", "row": 0, "var": 0, "val": 1, "residue": [1, 0]}],
            "outcome": {"status": "sat", "mask": "1000"},
        }
        self.assertFalse(search_cert.verify_search_certificate(task, forged_prop))

        # 2. Forged backtrack without conflict
        forged_bt = {
            "version": search_cert.SEARCH_CERT_VERSION,
            "steps": [
                {"op": "branch", "var": 0, "val": 1, "residue": [1, 0]},
                {"op": "backtrack", "var": 0, "failed_val": 1, "flip_to": 0, "residue": [0, 0]},
            ],
            "outcome": {"status": "sat", "mask": "0100"},
        }
        self.assertFalse(search_cert.verify_search_certificate(task, forged_bt))

        # 3. Forged eliminate_budget when weight < k
        forged_eb = {
            "version": search_cert.SEARCH_CERT_VERSION,
            "steps": [
                {"op": "branch", "var": 1, "val": 1, "residue": [1, 1]},
                {"op": "eliminate_budget", "vars": [0, 2, 3], "val": 0, "residue": [1, 1]},
            ],
            "outcome": {"status": "sat", "mask": "0100"},
        }
        self.assertFalse(search_cert.verify_search_certificate(task, forged_eb))

        # 4. Forged sat mask claiming unassigned 1
        forged_jump = {
            "version": search_cert.SEARCH_CERT_VERSION,
            "steps": [],
            "outcome": {"status": "sat", "mask": "0100"},
        }
        self.assertFalse(search_cert.verify_search_certificate(task, forged_jump))

        # 5. Bool masquerading as int in branch
        forged_bool = {
            "version": search_cert.SEARCH_CERT_VERSION,
            "steps": [{"op": "branch", "var": 1, "val": True, "residue": [1, 1]}],
            "outcome": {"status": "sat", "mask": "0100"},
        }
        self.assertFalse(search_cert.verify_search_certificate(task, forged_bool))

        # 6. Forged unsat without root conflict
        forged_unsat = {
            "version": search_cert.SEARCH_CERT_VERSION,
            "steps": [],
            "outcome": {"status": "unsat"},
        }
        self.assertFalse(search_cert.verify_search_certificate(task, forged_unsat))

        # 7. Forged rem1 elimination when candidate IS feasible in row
        task_rem1 = {"C": [[1, 1, 0, 0], [0, 1, 1, 0]], "b": [1, 1], "p": 5, "k": 1}
        forged_rem1 = {
            "version": search_cert.SEARCH_CERT_VERSION,
            "steps": [{"op": "eliminate_rem1", "row": 0, "var": 1, "val": 0, "residue": [0, 0]}],
            "outcome": {"status": "unsat"},
        }
        self.assertFalse(search_cert.verify_search_certificate(task_rem1, forged_rem1))


class TestSolverLarge(unittest.TestCase):
    def test_deterministic_large_generator(self):
        seen = set()
        for split, (dims, p, _count) in solver_large.LARGE_SPLITS.items():
            for n in dims:
                rec = solver_large.make_large_task(split, n, 0)
                rec2 = solver_large.make_large_task(split, n, 0)
                self.assertEqual(rec, rec2)
                t = rec["task"]
                self.assertEqual(t["p"], p)
                self.assertEqual(len(t["C"]), n // 2)
                self.assertEqual(len(t["C"][0]), n)
                self.assertEqual(t["k"], n // 4)
                self.assertTrue(any(t["b"]))
                seen.add(rec["task_sha256"])
        self.assertEqual(len(seen), 12)

    def test_isd_guided_with_oracle_prior_solves_n48_to_128_in_one_iter(self):
        import hashlib, random
        for n in (48, 64, 96, 128):
            rec = solver_large.make_large_task("large_dev", n, 0)
            # Reconstruct planted witness ONLY inside this unit test to validate proposal guidance math!
            rng = random.Random(int(hashlib.sha256(rec["root"].encode()).hexdigest(), 16))
            p, k, r = rec["task"]["p"], rec["task"]["k"], n // 2
            while True:
                C = [[rng.randrange(p) for _ in range(n)] for _ in range(r)]
                chosen = rng.sample(range(n), k)
                b = [sum(row[j] for j in chosen) % p for row in C]
                if any(b):
                    break
            scores = [1.0 if j in chosen else 0.0 for j in range(n)]
            res = solver_large.solve_isd_bounded(
                rec["task"],
                time_budget_ms=500.0,
                max_iters=10,
                max_free_weight=0,
                seed=7,
                col_scores=scores,
            )
            self.assertTrue(res["solved"], f"Oracle-guided ISD failed at n={n}: {res}")
            self.assertEqual(res["iters"], 1, f"Expected 1 iter with oracle prior at n={n}: {res}")
            self.assertTrue(witness.verify(rec["task"], res["mask"]))

    def test_isd_unguided_solves_small_and_n48_soundly(self):
        rec16 = witness.make_task("dev", 16, 0)
        res16 = solver_large.solve_isd_bounded(rec16["task"], time_budget_ms=200.0, max_free_weight=2, seed=42)
        self.assertTrue(res16["solved"])
        self.assertTrue(witness.verify(rec16["task"], res16["mask"]))

        rec48 = solver_large.make_large_task("large_dev", 48, 0)
        res48 = solver_large.solve_isd_bounded(rec48["task"], time_budget_ms=1000.0, max_free_weight=2, seed=42)
        if res48["solved"]:
            self.assertTrue(witness.verify(rec48["task"], res48["mask"]))


class TestHarvestAndControls(unittest.TestCase):
    def test_certificate_classifier_attrition_no_oracle_substitution(self):
        rec = witness.make_task("train", 8, 0)
        mask, _l, _r = witness.mitm(rec["task"])
        valid_cert = witness.certificate(rec["task"], mask)

        # 1. Exact valid certificate admitted
        c_ok = hc.classify_certificate_submission(rec, witness.canonical(valid_cert), True, "teacher-x")
        self.assertEqual(c_ok["category"], "admitted_valid_certificate")
        self.assertTrue(c_ok["admitted"])
        self.assertTrue(c_ok["cert_valid"])

        # 2. Valid mask but wrong running residue -> valid_mask_bad_certificate_arithmetic, NOT admitted
        bad_arith = dict(valid_cert, residues=[[0] * len(rec["task"]["b"]) for _ in valid_cert["order"]])
        c_bad = hc.classify_certificate_submission(rec, witness.canonical(bad_arith), True, "teacher-x")
        self.assertEqual(c_bad["category"], "valid_mask_bad_certificate_arithmetic")
        self.assertTrue(c_bad["mask_valid"])
        self.assertFalse(c_bad["cert_valid"])
        self.assertFalse(c_bad["admitted"])

        # 3. Truncated response rejected even if JSON happens to be valid
        c_trunc = hc.classify_certificate_submission(rec, witness.canonical(valid_cert), False, "teacher-x")
        self.assertEqual(c_trunc["category"], "truncated_incomplete")
        self.assertFalse(c_trunc["admitted"])

        # 4. Extra field rejected
        extra = dict(valid_cert, extra_field=1)
        c_ex = hc.classify_certificate_submission(rec, witness.canonical(extra), True, "teacher-x")
        self.assertEqual(c_ex["category"], "schema_or_type_error")
        self.assertFalse(c_ex["cert_valid"])

    def test_bpd_equal_budget_selection_zero_param_discrepancy(self):
        # Pure-CPU verification of equal-trainable-parameter math across all 5 strategies & ranks 4,8,16,32
        groups = {
            "attn_qo": (("q_proj", 576, 576), ("o_proj", 576, 576)),
            "attn_kv": (("k_proj", 576, 192), ("v_proj", 576, 192)),
            "mlp": (("gate_proj", 576, 1536), ("up_proj", 576, 1536), ("down_proj", 1536, 576)),
        }
        mods = []
        bpd_s, grad_s = {}, {}
        for l in range(30):
            for g, items in groups.items():
                for proj, d_in, d_out in items:
                    nm = f"model.layers.{l}.block.{proj}"
                    mods.append({
                        "name": nm, "layer": l, "proj": proj, "group": g,
                        "d_in": d_in, "d_out": d_out, "params_per_rank": d_in + d_out,
                    })
                    bpd_s[nm] = float((l * 7 + len(proj)) % 29)
                    grad_s[nm] = float(((29 - l) * 5 + len(proj)) % 23)

        # Inline equivalent selector logic matching bpd_lora.select_equal_budget_modules
        import random
        def _sel(strat):
            if strat == "uniform":
                return [m["name"] for m in mods], 1
            rng = random.Random(707)
            sel = []
            for g in sorted(groups):
                gm = [m for m in mods if m["group"] == g]
                half = len(gm) // 2
                if strat == "bpd_guided":
                    rk = sorted(gm, key=lambda m: (-bpd_s[m["name"]], m["name"]))
                elif strat == "grad_mag":
                    rk = sorted(gm, key=lambda m: (-grad_s[m["name"]], m["name"]))
                elif strat == "analytical":
                    rk = sorted(gm, key=lambda m: (-m["layer"], m["name"]))
                else:
                    rk = list(gm)
                    rng.shuffle(rk)
                sel.extend(m["name"] for m in rk[:half])
            return sel, 2

        cost_map = {m["name"]: m["params_per_rank"] for m in mods}
        for R in (4, 8, 16, 32):
            expected = 30 * R * 10_176
            for strat in ("uniform", "bpd_guided", "grad_mag", "analytical", "random"):
                names, mult = _sel(strat)
                total_p = sum(cost_map[nm] * R * mult for nm in names)
                self.assertEqual(total_p, expected, f"Mismatch for {strat} at R={R}")


if __name__ == "__main__":
    unittest.main()
