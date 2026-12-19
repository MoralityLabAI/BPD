"""Unit, non-leakage, zero-complement-bypass, sham-dose, and manifest tests for BPD-CYBORG-01."""
from __future__ import annotations

import copy
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

CYBORG_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CYBORG_DIR.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
for p in (str(CYBORG_DIR), str(LVMI02_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import analyze_and_preflight  # noqa: E402
import evaluate_cyborg  # noqa: E402
import fit_programs  # noqa: E402
import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import replay_manifest  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402


class RegistrationAndSplitTests(unittest.TestCase):
    def test_registration_splits_disjoint_and_unsealed(self):
        reg = json.loads((CYBORG_DIR / "REGISTRATION.json").read_text(encoding="utf-8"))
        fit_s = set(reg["splits"]["fit_roots"])
        dev_s = set(reg["splits"]["development_roots"])
        self.assertTrue(fit_s.isdisjoint(dev_s))
        self.assertEqual(reg["splits"]["confirmation_seeds"], [])
        self.assertFalse(reg["splits"]["heldout_sealed"])
        self.assertFalse(reg["splits"]["confirmation_authorized"])
        self.assertTrue(reg["splits"]["no_target_answers_in_fit"])
        self.assertTrue(reg["splits"]["no_future_inputs_in_fit"])
        self.assertTrue(reg["splits"]["no_oracle_labels_in_fit"])
        self.assertEqual(reg["separate_from"], "COMP-ROBUST-01")

    def test_lvmi02_base_files_unmodified_parity_bank(self):
        self.assertEqual(len(evaluate_cyborg.PRIMARY_PREFIXES_32), 32)
        self.assertEqual(evaluate_cyborg.PRIMARY_PREFIXES_32[:16], lvmi_task.V2_RECIPIENTS)
        for i in range(16):
            self.assertEqual(
                lvmi_task.v2_state_of(evaluate_cyborg.PRIMARY_PREFIXES_32[i]),
                lvmi_task.v2_state_of(evaluate_cyborg.PRIMARY_PREFIXES_32[i + 16]),
            )


class ProgramAndBypassInvariantTests(unittest.TestCase):
    def test_op_active_roundtrip_all_12_ops(self):
        for idx, op_name in enumerate(lvmi_task.OP_NAMES):
            op4 = lvmi_task.embed_op(op_name, 64)[3:7]
            self.assertEqual(programs.op_active_to_index(op4), idx)

    def test_full_bundle_24d_completely_bypasses_replaced_visit_block(self):
        """Mutating the replaced visit's native block weights MUST yield bit-identical logits under full_bundle_24d."""
        mp = LVMI02_DIR / "results" / "transport_fit" / "untied" / "seed_10" / "final" / "model.json"
        mdl_a = json.loads(mp.read_text(encoding="utf-8"))
        mdl_b = copy.deepcopy(mdl_a)
        # Destroy Visit 2 block (blocks[1]) in mdl_b completely!
        for k in ("attention_weight", "mlp_in_weight", "mlp_out_weight"):
            mdl_b["blocks"][1][k] = [[999 for _ in row] for row in mdl_b["blocks"][1][k]]
        for k in ("attention_bias", "mlp_in_bias", "mlp_out_bias"):
            mdl_b["blocks"][1][k] = [-777 for _ in mdl_b["blocks"][1][k]]

        dummy_out24 = [i * 3 - 20 for i in range(24)]
        for p2 in lvmi_task.V2_RECIPIENTS[:4]:
            h1_a = lvmi_model.visit1_state(mdl_a, p2[:3])
            h1_b = lvmi_model.visit1_state(mdl_b, p2[:3])
            self.assertEqual(h1_a, h1_b)
            h2_a, _ = programs.write_full_bundle_24d(h1_a, dummy_out24)
            h2_b, _ = programs.write_full_bundle_24d(h1_b, dummy_out24)
            for op3 in lvmi_task.DEV_OPS:
                self.assertEqual(
                    lvmi_model.resume_from_v2_to_logits(mdl_a, h2_a, op3),
                    lvmi_model.resume_from_v2_to_logits(mdl_b, h2_b, op3),
                )

    def test_narrow_2d_slice_leaves_complement_active(self):
        """Narrow 2D write leaves the 22D complement dependent on the native Visit-2 block."""
        mp = LVMI02_DIR / "results" / "transport_fit" / "untied" / "seed_10" / "final" / "model.json"
        mdl_a = json.loads(mp.read_text(encoding="utf-8"))
        mdl_b = copy.deepcopy(mdl_a)
        mdl_b["blocks"][1]["mlp_out_bias"] = [v + 200 for v in mdl_b["blocks"][1]["mlp_out_bias"]]
        p2 = lvmi_task.V2_RECIPIENTS[0]
        h1 = lvmi_model.visit1_state(mdl_a, p2[:3])
        h2_nat_a = lvmi_model.step_visit(mdl_a, h1, p2[3], 1)
        h2_nat_b = lvmi_model.step_visit(mdl_b, h1, p2[3], 1)
        s_a, _ = programs.write_narrow_2d_slice(h2_nat_a, h1, [64, 0])
        s_b, _ = programs.write_narrow_2d_slice(h2_nat_b, h1, [64, 0])
        self.assertEqual(s_a[3][:2], s_b[3][:2])
        self.assertNotEqual(lvmi_transport.flatten_persistent(s_a), lvmi_transport.flatten_persistent(s_b))

    def test_matched_dose_shams_preserve_exact_integer_l2_sq(self):
        rng = random.Random(20261219)
        perms = programs.generate_sham_permutations_24d()
        self.assertEqual(len(perms), 4)
        for _ in range(50):
            pre = [[rng.randrange(-80, 81) for _ in range(8)] for _ in range(4)]
            out24 = [rng.randrange(-120, 121) for _ in range(24)]
            _, delta24 = programs.write_full_bundle_24d(pre, out24)
            target_sq = lvmi_transport.l2_sq(delta24)
            for perm in perms:
                _, sd = programs.apply_derangement_sham_24d(pre, delta24, perm)
                self.assertEqual(lvmi_transport.l2_sq(sd), target_sq)
            _, rd = programs.apply_random_matched_sham_24d(pre, delta24, rng)
            self.assertEqual(lvmi_transport.l2_sq(rd), target_sq)

    def test_2d_sign_swap_shams_preserve_exact_l2_sq(self):
        rng = random.Random(99)
        for _ in range(50):
            pre = [[rng.randrange(-80, 81) for _ in range(8)] for _ in range(4)]
            nat = [[rng.randrange(-80, 81) for _ in range(8)] for _ in range(4)]
            out2 = [rng.randrange(-80, 81), rng.randrange(-80, 81)]
            _, base_d = programs.write_narrow_2d_slice(nat, pre, out2)
            base_sq = lvmi_transport.l2_sq(base_d)
            for _, sd in programs.apply_2d_sign_swap_shams(nat, pre, out2):
                self.assertEqual(lvmi_transport.l2_sq(sd), base_sq)

    def test_fsm_size_within_registered_limit(self):
        reg = json.loads((CYBORG_DIR / "REGISTRATION.json").read_text(encoding="utf-8"))
        limit = reg["program_and_controls"]["program_size_limit_ints"]
        art_path = CYBORG_DIR / "results" / "fitted_artifacts" / "tied_artifacts.json"
        if art_path.exists():
            art = json.loads(art_path.read_text(encoding="utf-8"))
            fsm = programs.BoundedFSMProgram(art["bounded_fsm"])
            sz24 = fsm.size_report("full_bundle_24d")
            self.assertLessEqual(sz24["total_ints"], limit)
            self.assertEqual(sz24["n_floats"], 0)
            self.assertEqual(sz24["n_matmuls"], 0)


class ManifestAndEvalMathTests(unittest.TestCase):
    def test_manifest_detects_tamper(self):
        with tempfile.TemporaryDirectory(prefix="cyborg01-man-") as tmp:
            root = Path(tmp)
            (root / "sample.txt").write_bytes(b"clean\n")
            lvmi_model.write_json(root / replay_manifest.MANIFEST, replay_manifest.make_manifest(root))
            self.assertEqual(replay_manifest.verify_manifest(root)["files_checked"], 1)
            (root / "sample.txt").write_bytes(b"corrupted\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                replay_manifest.verify_manifest(root)

    def test_evalmath_receipt_schema_and_exit_code_if_present(self):
        rec_path = CYBORG_DIR / "results" / "preflight" / "receipt.json"
        if rec_path.exists():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            self.assertEqual(rec["planner_commit"], "641088594873f15eb01d3880449c56867b6d788a")
            self.assertEqual(rec["overall_strict_exit_code"], 2)
            for v in rec["results"].values():
                self.assertEqual(v["schema"], "EvalMath/mechinterp-power-report/v2")
                self.assertFalse(v["confirmation_authorized"])

    def test_scrubbed_bundle_has_no_local_paths_or_secrets(self):
        forbidden = ("C:\\Users\\", "D:\\Research_Engine", "gho_", "hf_rr")
        for path in replay_manifest.shareable_files(CYBORG_DIR):
            if path.name == "test_cyborg01.py":
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pat in forbidden:
                self.assertNotIn(pat, text, f"forbidden pattern {pat!r} found in {path}")

    def test_live_manifest_and_seed101_replay_if_present(self):
        if (CYBORG_DIR / replay_manifest.MANIFEST).exists():
            res = replay_manifest.replay_verify(CYBORG_DIR)
            self.assertTrue(res["exact_replay_passed"])
            self.assertGreaterEqual(res["files_checked"], 20)


if __name__ == "__main__":
    unittest.main()
