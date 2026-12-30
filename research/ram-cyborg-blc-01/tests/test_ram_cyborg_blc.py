"""Comprehensive unit, non-leakage, zero-complement, sham, scrubbing, and replay tests for RAM-CYBORG-BLC-01."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
CYBORG01_DIR = REPO_ROOT / "research" / "bpd-cyborg-01"
CYBORG02_DIR = REPO_ROOT / "research" / "bpd-cyborg-02"
CYBORG03_DIR = REPO_ROOT / "research" / "bpd-cyborg-03"
for p in (str(HERE), str(LVMI02_DIR), str(CYBORG01_DIR), str(CYBORG02_DIR), str(CYBORG03_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fit_gate_thresholds as fit_gate  # noqa: E402
import interface_24d as io24  # noqa: E402
import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import run_ram_cyborg_blc as runner  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402
import verify_bundle  # noqa: E402
import verify_crossref  # noqa: E402


class RamCyborgBlc01Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
        cls.bundle = io24.load_frozen_cyborg01_tied_bundle()
        cls.frozen_fsm = programs.BoundedFSMProgram(cls.bundle["bounded_fsm"])
        mp = LVMI02_DIR / "results" / "development" / "tied" / "v1_causal_iit" / "seed_101" / "final" / "model.json"
        cls.seed101_mdl = json.loads(mp.read_text(encoding="utf-8"))

    def test_01_registration_and_frozen_shas(self) -> None:
        self.assertEqual(self.reg["evidence_status"], "exposed_development_unified_pilot")
        self.assertFalse(self.reg["heldout_sealed"])
        self.assertFalse(self.reg["confirmation_authorized"])
        self.assertEqual(self.reg["splits"]["sealed_cohorts_touched"], [])
        self.assertTrue(set(self.reg["splits"]["fit_seeds"]).isdisjoint(set(self.reg["splits"]["dev_seeds"])))
        deps = self.reg["frozen_dependencies"]
        self.assertEqual(
            hashlib.sha256((CYBORG01_DIR / "results" / "fitted_artifacts" / "tied_artifacts.json").read_bytes()).hexdigest(),
            deps["cyborg01_tied_artifacts_sha256"],
        )
        self.assertEqual(
            self.bundle["bounded_fsm"]["artifact_sha256"],
            deps["cyborg01_bounded_fsm_inner_sha256"],
        )
        self.assertEqual(
            hashlib.sha256((CYBORG03_DIR / "interface_24d.py").read_bytes()).hexdigest(),
            deps["cyborg03_interface_24d_sha256"],
        )
        self.assertEqual(
            hashlib.sha256((LVMI02_DIR / "vendor" / "evalmath_preflight.py").read_bytes()).hexdigest(),
            deps["evalmath_preflight_sha256"],
        )

    def test_02_cross_reference_audit_and_markdown_citations(self) -> None:
        audit_p = HERE / "results" / "cross_reference_audit.json"
        self.assertTrue(audit_p.exists())
        saved = json.loads(audit_p.read_text(encoding="utf-8"))
        self.assertEqual(saved["total_references"], 22)
        self.assertEqual(saved["verified_in_odb"], 22)
        self.assertTrue(saved["all_cited_in_markdown"])
        live = verify_crossref.verify_all(allow_missing_sibling_refs=True)
        self.assertTrue(live["all_cited_in_markdown"])

    def test_03_gold_free_v_exc_and_calibration_zero_head_leakage(self) -> None:
        cal_clean, man_clean = fit_gate.calibrate_unlabeled_manifold_and_io(self.seed101_mdl, self.frozen_fsm)
        corrupted = copy.deepcopy(self.seed101_mdl)
        corrupted["head_weight"] = [[999999 * ((-1) ** (i + j)) for j in range(len(row))] for i, row in enumerate(corrupted["head_weight"])]
        corrupted["head_bias"] = [-999999 for _ in corrupted["head_bias"]]
        cal_bad, man_bad = fit_gate.calibrate_unlabeled_manifold_and_io(corrupted, self.frozen_fsm)

        self.assertEqual(cal_clean.prototypes_v2_24d, cal_bad.prototypes_v2_24d)
        self.assertEqual(cal_clean.prototypes_v3_24d, cal_bad.prototypes_v3_24d)
        self.assertEqual(man_clean["prototypes_v1_24d_int"], man_bad["prototypes_v1_24d_int"])
        self.assertEqual(man_clean["sep_v1"], man_bad["sep_v1"])
        self.assertEqual(man_clean["cal_max_d1_v1"], man_bad["cal_max_d1_v1"])
        self.assertFalse(man_clean["oracle_labels_used"])
        self.assertFalse(man_clean["readout_head_queried"])

        h1 = lvmi_model.visit1_state(self.seed101_mdl, fit_gate.PRIMARY_PREFIXES_32[0][:3])
        f1 = lvmi_transport.flatten_persistent(h1)
        self.assertEqual(
            fit_gate.compute_v_exc(f1, man_clean["prototypes_v1_24d_int"], man_clean["cal_max_d1_v1"], man_clean["sep_v1"]),
            fit_gate.compute_v_exc(f1, man_bad["prototypes_v1_24d_int"], man_bad["cal_max_d1_v1"], man_bad["sep_v1"]),
        )

    def test_04_zero_complement_flow_weight_destruction(self) -> None:
        """Destroying native block weights during a replaced Visit-3 step must leave FSM outputs bit-identical."""
        cal_fsm, man = fit_gate.calibrate_unlabeled_manifold_and_io(self.seed101_mdl, self.frozen_fsm)
        h1 = lvmi_model.visit1_state(self.seed101_mdl, fit_gate.PRIMARY_PREFIXES_32[0][:3])
        h2 = lvmi_model.step_visit(self.seed101_mdl, h1, fit_gate.PRIMARY_PREFIXES_32[0][3], 1)
        h2_noisy = runner.add_vec24_to_state(h2, runner.make_noise_vec24(101, 2, 32, 0))
        f2_n = lvmi_transport.flatten_persistent(h2_noisy)

        destroyed = copy.deepcopy(self.seed101_mdl)
        for key in ("wq", "wk", "wv", "wo", "w1", "w2"):
            for blk in destroyed["blocks"]:
                if key in blk:
                    blk[key] = [[999999 * ((-1) ** (i + j)) for j in range(len(r))] for i, r in enumerate(blk[key])]

        for op3 in lvmi_task.DEV_OPS:
            op3_idx = lvmi_task.OP_INDEX[op3]
            h3_fsm = programs.unflatten_persistent(cal_fsm.predict_v3_24d(f2_n, op3_idx))
            # Downstream frozen head only (zero flow through native Visit-3 block!)
            lg_clean = lvmi_model.head_logits(self.seed101_mdl, h3_fsm)
            lg_dest = lvmi_model.head_logits(destroyed, h3_fsm)
            self.assertEqual(lg_clean, lg_dest)

    def test_05_exact_integer_l2_sq_sham_conservation(self) -> None:
        cal_fsm, man = fit_gate.calibrate_unlabeled_manifold_and_io(self.seed101_mdl, self.frozen_fsm)
        perms = programs.generate_sham_permutations_24d()
        h1 = lvmi_model.visit1_state(self.seed101_mdl, fit_gate.PRIMARY_PREFIXES_32[0][:3])
        for sigma in runner.NOISE_SIGMAS:
            h1_n = runner.add_vec24_to_state(h1, runner.make_noise_vec24(101, 1, sigma, 0))
            f1_n = lvmi_transport.flatten_persistent(h1_n)
            _, _, q1 = fit_gate.compute_v_exc(f1_n, man["prototypes_v1_24d_int"], man["cal_max_d1_v1"], man["sep_v1"])
            q2 = cal_fsm.transition_table[q1][lvmi_task.OP_INDEX["INC"]]
            _, d24 = programs.write_full_bundle_24d(h1_n, cal_fsm.prototypes_v2_24d[q2])
            target_sq = lvmi_transport.l2_sq(d24)
            for perm in perms:
                _, s_delta = programs.apply_derangement_sham_24d(h1_n, d24, perm)
                self.assertEqual(lvmi_transport.l2_sq(s_delta), target_sq)

    def test_06_wrong_rules_non_isomorphic(self) -> None:
        t_true = self.frozen_fsm.transition_table
        t_swap = io24.make_wrong_rules_swap_ops_fsm(self.frozen_fsm).transition_table
        t_shift = io24.make_wrong_rules_row_shift_fsm(self.frozen_fsm).transition_table
        self.assertFalse(io24.is_output_relabel_isomorphic(t_true, t_swap))
        self.assertFalse(io24.is_joint_state_relabel_isomorphic(t_true, t_swap))
        self.assertFalse(io24.is_output_relabel_isomorphic(t_true, t_shift))
        self.assertFalse(io24.is_joint_state_relabel_isomorphic(t_true, t_shift))

    def test_07_fit_gate_determinism_and_blc15_accounting(self) -> None:
        cal = fit_gate.fit_thresholds()
        self.assertFalse(cal["dev_roots_touched"])
        self.assertEqual(cal["tau_v2"], self.reg["gold_free_gate_calibration"]["tau_v2"])
        self.assertEqual(cal["tau_v3"], self.reg["gold_free_gate_calibration"]["tau_v3"])
        rec = runner.evaluate_one_root(("tied_v1_causal_iit", "tied", "v1_causal_iit", 101, cal["tau_v2"], cal["tau_v3"]))
        for vk in ("visit2_full_24d", "visit3_full_24d"):
            for s in runner.NOISE_SIGMAS:
                blk = rec[vk][str(s)]
                self.assertTrue(blk["all_sham_doses_exactly_matched"])
                intact_c = blk["intact_noisy"]["rev_sim_correct"]
                cal_blk = blk["cyborg_cal_24d_io"]
                self.assertEqual(
                    cal_blk["rev_sim_correct"] - intact_c,
                    cal_blk["wrong_to_right_sim_count"] - cal_blk["clean_to_wrong_sim_count"],
                )

    def test_08_evalmath_v2_schema_and_strict_exit_2(self) -> None:
        rec_p = HERE / "results" / "preflight" / "receipt.json"
        if not rec_p.exists():
            self.skipTest("Run analyze_and_preflight.py first")
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        self.assertEqual(rec["planner_sha256"], self.reg["frozen_dependencies"]["evalmath_preflight_sha256"])
        self.assertEqual(rec["overall_strict_exit_code"], 2)
        self.assertEqual(len(rec["results"]), 8)
        for cid, entry in rec["results"].items():
            self.assertEqual(entry["strict_exit_code"], 2, cid)
            self.assertFalse(entry["confirmation_authorized"], cid)
            for req_key in ("schema", "verdict", "next_action", "pilot_observation", "statistical_gate"):
                self.assertIn(req_key, entry, f"{cid} missing {req_key}")

    def test_09_scrubbed_bundle_no_local_paths_or_secrets(self) -> None:
        forbidden = [
            re.compile(r"[A-Za-z]:\\Users\\"),
            re.compile(r"[A-Za-z]:\\Research_Engine"),
            re.compile(r"ghp_[A-Za-z0-9]{20,}"),
            re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
            re.compile(r"sk-[A-Za-z0-9]{20,}"),
        ]
        for p in verify_bundle.shareable_files(HERE):
            if p.name == "test_ram_cyborg_blc.py":
                continue
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF detected in {p.relative_to(HERE)}")
            text = raw.decode("utf-8", errors="ignore")
            for pat in forbidden:
                self.assertIsNone(pat.search(text), f"Forbidden pattern {pat.pattern} found in {p.relative_to(HERE)}")

    def test_10_manifest_and_bit_exact_replay(self) -> None:
        if not (HERE / "SHA256SUMS.json").exists():
            self.skipTest("Run verify_bundle.py --write-manifest first")
        res = verify_bundle.replay_verify(HERE, full_all_roots=False)
        self.assertTrue(res["exact_replay_passed"])
        self.assertEqual(res["roots_bit_exact_replayed"], 3)


if __name__ == "__main__":
    unittest.main()
