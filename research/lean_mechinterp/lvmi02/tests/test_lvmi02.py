"""Comprehensive unit, parity, non-leakage, sham-dose, and Lean-kernel tests for LVMI02."""
from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

LVMI02 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LVMI02))

import certify
import evaluate
import model
import preflight
import replay
import task
import transport


def _random_model(rng: random.Random, arch: str, depth: int = 3, scale: int = 64) -> dict:
    def vec(n):
        return [rng.randrange(-20, 21) for _ in range(n)]

    def mat(r, c):
        return [vec(c) for _ in range(r)]

    n_blocks = 1 if arch == "tied" else depth
    blocks = [
        {
            "attention_weight": mat(task.D_MODEL, task.D_MODEL),
            "attention_bias": vec(task.D_MODEL),
            "mlp_in_weight": mat(task.D_FF, task.D_MODEL),
            "mlp_in_bias": vec(task.D_FF),
            "mlp_out_weight": mat(task.D_MODEL, task.D_FF),
            "mlp_out_bias": vec(task.D_MODEL),
        }
        for _ in range(n_blocks)
    ]
    return {
        "schema": model.SCHEMA,
        "architecture": arch,
        "depth": depth,
        "scale": scale,
        "d_model": task.D_MODEL,
        "d_ff": task.D_FF,
        "n_tokens": task.N_TOKENS,
        "n_classes": task.N_CLASSES,
        "attention": "uniform_qk_zero",
        "activation": "relu",
        "arithmetic": "unbounded_integer_floor_division",
        "blocks": blocks,
        "head_weight": mat(task.N_CLASSES, task.D_MODEL),
        "head_bias": vec(task.N_CLASSES),
    }


def _random_transport_spec(rng: random.Random) -> dict:
    m_int = [[rng.randrange(-80, 81), rng.randrange(-80, 81)] for _ in range(transport.PERSISTENT_DIM)]
    perm = transport.generate_sham_permutations()[0]
    sham0 = transport.permute_matrix_rows(m_int, perm)
    return {"m_int": m_int, "sham0_m_int": sham0, "sham0_permutation": perm}


class TaskAndRegistrationTests(unittest.TestCase):
    def test_oracle_algebraic_identities(self):
        for s in task.STATES:
            self.assertEqual(task.apply_op(s, "ID"), s)
            self.assertEqual(task.apply_seq(s, ("INC", "DEC")), s)
            self.assertEqual(task.apply_seq(s, ("DEC", "INC")), s)
            self.assertEqual(task.apply_seq(s, ("INC", "INC")), task.apply_op(s, "ADD2"))
            self.assertEqual(task.apply_seq(s, ("REF0", "REF0")), s)
            self.assertEqual(task.apply_op(s, "RST0"), 0)
            self.assertEqual(task.apply_op(s, "RST2"), 2)

    def test_disjoint_continuations_and_seed_splits(self):
        self.assertTrue(set(task.TRANSPORT_FIT_OPS).isdisjoint(set(task.DEV_OPS)))
        reg = json.loads((LVMI02 / "REGISTRATION.json").read_text(encoding="utf-8"))
        sr = reg["seed_registry"]
        c, t, d = set(sr["calibration_seeds"]), set(sr["transport_fit_seeds"]), set(sr["development_seeds"])
        self.assertTrue(c.isdisjoint(t) and c.isdisjoint(d) and t.isdisjoint(d))
        self.assertEqual(sr["confirmation_seeds"], [])
        self.assertFalse(sr["confirmation_authorized"])


class ModelAndShamTests(unittest.TestCase):
    def test_token2_not_causally_upstream_and_upstream_bundle_exact(self):
        rng = random.Random(1234)
        for arch in ("tied", "untied"):
            mdl = _random_model(rng, arch, depth=3)
            st1 = model.visit2_state(mdl, task.V2_RECIPIENTS[0])
            st2 = copy.deepcopy(st1)
            st2[2] = [999, -888, 777, -666, 555, -444, 333, -222]
            for op in task.DEV_OPS:
                self.assertEqual(
                    model.resume_from_v2_to_logits(mdl, st1, op),
                    model.resume_from_v2_to_logits(mdl, st2, op),
                )
            donor = model.visit2_state(mdl, task.V2_RECIPIENTS[5])
            patched, _ = transport.apply_upstream_bundle(st1, donor)
            for op in task.DEV_OPS:
                self.assertEqual(
                    model.resume_from_v2_to_logits(mdl, patched, op),
                    model.resume_from_v2_to_logits(mdl, donor, op),
                )

    def test_derangement_shams_preserve_exact_integer_l2_sq(self):
        rng = random.Random(555)
        perms = transport.generate_sham_permutations()
        self.assertEqual(len(perms), 4)
        for p in perms:
            self.assertTrue(all(p[i] != i for i in range(transport.PERSISTENT_DIM)))
            self.assertNotIn(p[16], (16, 17))
            self.assertNotIn(p[17], (16, 17))
        m_int = [[rng.randrange(-100, 101), rng.randrange(-100, 101)] for _ in range(transport.PERSISTENT_DIM)]
        for _ in range(100):
            d2 = [rng.randrange(-200, 201), rng.randrange(-200, 201)]
            base_d24 = transport.transport_int_delta24(d2, m_int)
            base_norm = transport.l2_sq(base_d24)
            for p in perms:
                sm = transport.permute_matrix_rows(m_int, p)
                sd24 = transport.transport_int_delta24(d2, sm)
                self.assertEqual(transport.l2_sq(sd24), base_norm)

    def test_matched_random_write_exact_integer_norm(self):
        rng = random.Random(777)
        for target in [0, 1, 2, 3, 7, 15, 28, 63, 64, 127, 999, 4096, 65537] + [rng.randrange(1, 50000) for _ in range(100)]:
            vec = transport.matched_random_write_delta24(target, rng)
            self.assertEqual(len(vec), transport.PERSISTENT_DIM)
            self.assertEqual(transport.l2_sq(vec), target)

    def test_validate_model_rejects_malformed(self):
        rng = random.Random(10)
        mdl = _random_model(rng, "tied", depth=3)
        model.validate_model(mdl)
        bad = copy.deepcopy(mdl)
        bad["scale"] = True
        with self.assertRaises(ValueError):
            model.validate_model(bad)
        bad = copy.deepcopy(mdl)
        bad["head_bias"][0] = 0.0
        with self.assertRaises(ValueError):
            model.validate_model(bad)
        bad = copy.deepcopy(mdl)
        bad["architecture"] = "untied"
        with self.assertRaises(ValueError):
            model.validate_model(bad)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch unavailable")
    def test_torch_float64_ste_matches_integer_evaluator_exactly(self):
        for arch, depth in (("tied", 3), ("untied", 3), ("tied", 2)):
            with self.subTest(arch=arch, depth=depth):
                tm = model.build_torch_model(arch, seed=42, depth=depth)
                parity = model.audit_torch_parity(tm)
                self.assertTrue(parity["exact_equality"], parity)
                self.assertTrue(parity["integer_sum_bound_below_2pow53"])
        t3 = model.build_torch_model("tied", seed=77, depth=3).export()
        u3 = model.build_torch_model("untied", seed=77, depth=3).export()
        self.assertEqual(t3["blocks"][0], u3["blocks"][0])
        self.assertEqual(u3["blocks"][0], u3["blocks"][1])
        self.assertEqual(u3["blocks"][0], u3["blocks"][2])
        self.assertEqual(t3["head_weight"], u3["head_weight"])


class CertifyAndGateTests(unittest.TestCase):
    def test_axiom_audit_fails_closed(self):
        ok, _, errs = certify.audit_axioms("", ["model_well_formed"])
        self.assertFalse(ok)
        for bad in ("sorryAx", "ofReduceBool", "CustomAx"):
            log = f"'LVMI02.Checked.model_well_formed' depends on axioms: [{bad}]\n"
            ok, _, _ = certify.audit_axioms(log, ["model_well_formed"])
            self.assertFalse(ok)

    def test_manifest_detects_tamper_and_extra(self):
        with tempfile.TemporaryDirectory(prefix="lvmi02-man-") as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"hello\n")
            model.write_json(root / replay.MANIFEST, replay.make_manifest(root))
            self.assertEqual(replay.verify_manifest(root)["files_checked"], 1)
            (root / "a.txt").write_bytes(b"tampered\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                replay.verify_manifest(root)

    def test_missing_and_wrong_version_lean_fail_closed(self):
        rng = random.Random(321)
        with tempfile.TemporaryDirectory(prefix="lvmi02-tc-") as tmp:
            d = Path(tmp)
            mp = d / "model.json"
            tp = d / "transport.json"
            model.write_json(mp, _random_model(rng, "tied", depth=3))
            model.write_json(tp, _random_transport_spec(rng))
            absent = certify.certify_model(mp, tp, d / "absent", str(d / "no-lean"))
            self.assertEqual(absent["status"], "LEAN_UNAVAILABLE")
            self.assertFalse(absent["kernel_checked"])
            if os.name == "nt":
                fake = d / "wrong-lean.bat"
                fake.write_text("@echo off\necho Lean (version 4.20.0, fake)\n", encoding="utf-8")
            else:
                fake = d / "wrong-lean"
                fake.write_text("#!/bin/sh\nprintf 'Lean (version 4.20.0, fake)\\n'\n", encoding="utf-8")
                fake.chmod(0o700)
            mismatch = certify.certify_model(mp, tp, d / "mismatch", str(fake))
            self.assertEqual(mismatch["status"], "TOOLCHAIN_MISMATCH")
            self.assertFalse(mismatch["kernel_checked"])

    def test_evalmath_report_strict_exit_code_and_schema(self):
        planner = LVMI02 / "vendor" / "evalmath_preflight.py"
        with tempfile.TemporaryDirectory(prefix="lvmi02-em-") as tmp:
            d = Path(tmp)
            fake_summary = {"roots": [
                {
                    "architecture": arch, "treatment": "v1_causal_iit", "depth": 3, "seed": 100 + i,
                    "evaluation": {"arms": {
                        "raw_shift": {"n_pairs": 48, "rev_sim_correct": 10, "nonzero_delivery_rate": 1.0},
                        "transported_shift_int": {"n_pairs": 48, "rev_sim_correct": 35, "nonzero_delivery_rate": 1.0},
                        "shuffled_map_shams": [{"rev_sim_correct": 1} for _ in range(4)],
                    }},
                }
                for arch in ("tied", "untied") for i in range(10)
            ]}
            sp = d / "dev_summary.json"
            model.write_json(sp, fake_summary)
            receipt = preflight.run_preflight(sp, planner, d / "pf")
            self.assertEqual(receipt["overall_strict_exit_code"], 2)
            for arch in ("tied", "untied"):
                self.assertEqual(receipt["results"][arch]["schema"], "EvalMath/mechinterp-power-report/v2")
                self.assertEqual(receipt["results"][arch]["strict_exit_code"], 2)
                self.assertFalse(receipt["results"][arch]["confirmation_authorized"])


class LeanKernelCertificateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lean = os.environ.get("LEAN") or shutil.which("lean")
        if not cls.lean:
            raise unittest.SkipTest("set LEAN to Lean 4.19.0 for kernel certification tests")

    def test_random_model_certifies_and_tampered_logit_fails_kernel(self):
        rng = random.Random(2026)
        mdl = _random_model(rng, "tied", depth=2)
        tspec = _random_transport_spec(rng)
        with tempfile.TemporaryDirectory(prefix="lvmi02-lean-") as tmp:
            d = Path(tmp)
            mp = d / "model.json"
            tp = d / "transport.json"
            model.write_json(mp, mdl)
            model.write_json(tp, tspec)
            receipt = certify.certify_model(mp, tp, d / "cert", self.lean, timeout=600, include_2visit=True)
            self.assertEqual(receipt["status"], "EXACT_FINITE_REPLAY_CERTIFIED", (d / "cert" / "lean.log").read_text())
            self.assertTrue(receipt["kernel_checked"])
            self.assertTrue(receipt["olean_exists"])
            self.assertEqual(receipt["axiom_audit_errors"], [])
            self.assertTrue(receipt["all_sham_doses_equal"])
            self.assertIn("clean_2v_logit_table", receipt["required_theorems"])

            # Tamper a single integer logit in a standalone theorem and verify Lean kernel rejects it
            tables = certify.exact_canonical_tables(mdl, tspec, include_2visit=False)
            tampered_logit = list(tables["clean_logits"][0])
            tampered_logit[0] += 1
            semantics = (LVMI02 / "formal" / "CrossVisit.lean").read_text(encoding="utf-8")
            s0, nu, op1, op2 = task.V2_CANONICAL_4[0]
            op3 = task.LEAN_DEV_OPS[0]
            bad_src = (
                semantics
                + "\nnamespace LVMI02.TamperTest\n"
                + "def b1 : Block := " + certify._block_lit(mdl["blocks"][0]) + "\n"
                + "def model : Model := { scale := 64, depth := 2, b1 := b1, b2 := b1, b3 := b1, "
                + f"headWeight := {certify.lean_lit(mdl['head_weight'])}, headBias := {certify.lean_lit(mdl['head_bias'])}, tied := true }}\n"
                + f"theorem v2_0 : visit2State model {s0} {certify.lean_lit(bool(nu))} Op.{op1} Op.{op2} = {certify.lean_lit(tables['v2_states'][0])} := rfl\n"
                + f"theorem bad_clean_0 : resumeV2Logits model (visit2State model {s0} {certify.lean_lit(bool(nu))} Op.{op1} Op.{op2}) Op.{op3} = {certify.lean_lit(tampered_logit)} := by\n"
                + "  rw [v2_0, resumeV2Logits_query_eq]\n  rfl\n"
                + "end LVMI02.TamperTest\n"
            )
            bad_path = d / "Tampered.lean"
            bad_path.write_bytes(bad_src.encode("utf-8"))
            proc = subprocess.run([self.lean, str(bad_path)], cwd=d, capture_output=True, text=True, timeout=120)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("error:", proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
