"""Pre-readout unit & hygiene tests for BPD-CYBORG-SCALE-CONF-01 (never touches sealed [3101..3264])."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
REPO_ROOT = HERE.parents[1]
SCALE01_DIR = REPO_ROOT / "research" / "bpd-cyborg-scale-01"
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
# Strict sys.path ordering: local module directory FIRST, read-only #435 dir SECOND
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(SCALE01_DIR) not in sys.path:
    sys.path.insert(1, str(SCALE01_DIR))

import run_preflight as rp  # noqa: E402
import run_scale_conf01 as rsc  # noqa: E402
import scale_interface as si  # noqa: E402
import scale_tasks as st  # noqa: E402
import verify_bundle as vb  # noqa: E402


class ScaleConf01Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
        cls.regimes = rsc.build_confirmation_regimes(cls.reg)

    def test_01_local_module_sys_path_ordering(self) -> None:
        self.assertEqual(Path(rsc.__file__).resolve().parent, HERE)
        self.assertEqual(Path(rp.__file__).resolve().parent, HERE)
        self.assertEqual(Path(vb.__file__).resolve().parent, HERE)
        self.assertEqual(Path(st.__file__).resolve().parent, SCALE01_DIR)
        self.assertEqual(Path(si.__file__).resolve().parent, SCALE01_DIR)

    def test_02_strict_seed_disjointness_vs_every_prior_cohort(self) -> None:
        forbidden = (
            set(range(10, 18))          # LVMI-02 transport fit
            | set(range(101, 113))      # #428 exposed / CYBORG-01
            | set(range(301, 365))      # #430 CYBORG-02
            | set(range(401, 465))      # #431 CYBORG-03
            | set(range(501, 757))      # #434 CYBORG-04 sealed confirmation
            | set(range(991, 997))      # #435 discarded smoke
            | set(range(1001, 1033))    # #435 A1 dev
            | set(range(1101, 1133))    # #435 A2 dev
            | set(range(1201, 1233))    # #435 A3 dev
            | set(range(1901, 1929))    # #435 A fit roots
            | set(range(2001, 2033))    # #435 B_S3 dev
            | set(range(2901, 2909))    # #435 B_S3 fit roots
        )
        self.assertEqual(set(self.regimes.keys()), {"A2_depth3_d16", "A3_depth5_d16"})
        seen: set[int] = set()
        for rid, spec in self.regimes.items():
            conf_s = set(spec.dev_seeds)
            self.assertEqual(len(conf_s), 64, rid)
            self.assertTrue(conf_s.isdisjoint(forbidden), rid)
            self.assertTrue(conf_s.isdisjoint(set(spec.fit_seeds)), rid)
            self.assertTrue(conf_s.isdisjoint(seen), rid)
            seen |= conf_s
        self.assertEqual(min(self.regimes["A2_depth3_d16"].dev_seeds), 3101)
        self.assertEqual(max(self.regimes["A2_depth3_d16"].dev_seeds), 3164)
        self.assertEqual(min(self.regimes["A3_depth5_d16"].dev_seeds), 3201)
        self.assertEqual(max(self.regimes["A3_depth5_d16"].dev_seeds), 3264)
        self.assertTrue(self.reg["heldout_sealed"])
        self.assertTrue(self.reg["confirmation_authorized"])

    def test_03_exact_scale01_fit_artifact_sha256(self) -> None:
        verified = rsc.verify_reused_scale01_artifacts(self.reg)
        self.assertEqual(len(verified), 4)
        for rid in ("A2_depth3_d16", "A3_depth5_d16"):
            rc = self.reg["regimes"][rid]
            shared = json.loads((REPO_ROOT / rc["shared_artifact_relpath"]).read_text(encoding="utf-8"))
            self.assertFalse(shared["oracle_labels_used"])
            self.assertFalse(shared["readout_head_queried"])
            self.assertEqual(shared["n_fit_roots"], 8)

    def test_04_wrong_rules_mathematically_non_isomorphic(self) -> None:
        for rid, spec in self.regimes.items():
            t_true = spec.canonical_transition_table()
            rev_cols = [i for i, op in enumerate(spec.ops) if op.kind != "RST"]
            tables = spec.wrong_rule_tables()
            self.assertEqual(set(tables.keys()), {"swap_ops", "row_shift"}, rid)
            for wn, wt in tables.items():
                self.assertFalse(st.is_output_relabel_isomorphic(t_true, wt), f"{rid}:{wn} out all")
                self.assertFalse(st.is_joint_state_relabel_isomorphic(t_true, wt), f"{rid}:{wn} joint all")
                self.assertFalse(st.is_output_relabel_isomorphic(t_true, wt, rev_cols), f"{rid}:{wn} out rev")
                self.assertFalse(st.is_joint_state_relabel_isomorphic(t_true, wt, rev_cols), f"{rid}:{wn} joint rev")

    def test_05_zero_dev_ops_label_head_and_complement_leakage(self) -> None:
        for rid, spec in self.regimes.items():
            rc = self.reg["regimes"][rid]
            shared = json.loads((REPO_ROOT / rc["shared_artifact_relpath"]).read_text(encoding="utf-8"))
            c_v1 = shared["centroids_v1_2d_int"]
            t_true = shared["transition_table"]
            p_fb = shared["shared_prototypes_int"]
            # Use exposed #435 dev root (1101 / 1201) — NEVER touch confirmation seeds [3101..3264]!
            smoke_seed = int(rc["exposed_smoke_seed"])
            mdl_p = SCALE01_DIR / "results" / "models" / rid / f"seed_{smoke_seed}.json"
            mdl = json.loads(mdl_p.read_text(encoding="utf-8"))
            st.validate_scale_model(mdl, spec)

            corrupted = copy.deepcopy(mdl)
            corrupted["head_weight"] = [[77777 * ((-1) ** (i + j)) for j in range(len(row))] for i, row in enumerate(corrupted["head_weight"])]
            corrupted["head_bias"] = [-77777 for _ in corrupted["head_bias"]]

            for n_cal in spec.cal_n_list:
                cp = st.make_cal_prefixes(spec, n_cal)
                st.assert_disjoint_cal_prefixes(spec, cp)
                f_clean, meta = si.calibrate_bundle_io(mdl, spec, c_v1, t_true, p_fb, cp)
                f_bad, _ = si.calibrate_bundle_io(corrupted, spec, c_v1, t_true, p_fb, cp)
                self.assertEqual(f_clean.prototypes_by_visit, f_bad.prototypes_by_visit)
                self.assertFalse(meta["oracle_labels_used"])
                self.assertFalse(meta["readout_head_queried"])
                self.assertFalse(meta["empty_bucket_fallback"])

            # 0% complement leakage + Token 2 zeroed
            cal_f, _ = si.calibrate_bundle_io(mdl, spec, c_v1, t_true, p_fb, st.make_cal_prefixes(spec, spec.primary_n_cal))
            destroyed = copy.deepcopy(mdl)
            for k in ("attention_weight", "mlp_in_weight", "mlp_out_weight"):
                destroyed["blocks"][0][k] = [[0 for _ in row] for row in destroyed["blocks"][0][k]]
            for k in ("attention_bias", "mlp_in_bias", "mlp_out_bias"):
                destroyed["blocks"][0][k] = [0 for _ in destroyed["blocks"][0][k]]
            s0, nu, ops = st.make_eval_prefixes(spec)[0]
            prev = st.flatten_persistent(st.clean_rollout_states(mdl, s0, nu, ops, spec)[-1])
            for op_l in spec.dev_ops:
                h_rep = st.unflatten_persistent(cal_f.predict_visit(spec.depth, prev, spec.op_index[op_l]), spec.d_model)
                self.assertEqual(h_rep[2], [0] * spec.d_model)
                self.assertEqual(st.head_logits(mdl, h_rep, spec.scale), st.head_logits(destroyed, h_rep, spec.scale))

    def test_06_pinned_evalmath_sha256(self) -> None:
        planner = LVMI02_DIR / "vendor" / "evalmath_preflight.py"
        got = hashlib.sha256(planner.read_bytes()).hexdigest()
        self.assertEqual(got, "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602")

    def test_07_one_root_smoke_on_exposed_435_dev_roots_only(self) -> None:
        # Smoke-test evaluator on exposed #435 dev roots (1101, 1201) — zero peeking on [3101..3264]!
        for rid, spec in self.regimes.items():
            rc = self.reg["regimes"][rid]
            smoke_seed = int(rc["exposed_smoke_seed"])
            self.assertIn(smoke_seed, (1101, 1201))
            shared = json.loads((REPO_ROOT / rc["shared_artifact_relpath"]).read_text(encoding="utf-8"))
            mdl = json.loads((SCALE01_DIR / "results" / "models" / rid / f"seed_{smoke_seed}.json").read_text(encoding="utf-8"))
            rec = rsc.evaluate_one_root(
                mdl, spec, shared, spec.wrong_rule_tables(),
                st.generate_sham_permutations(spec.persistent_dim, spec.v1_slice_indices),
                seed=smoke_seed,
            )
            for v in range(2, spec.depth + 1):
                self.assertTrue(rec["visits"][f"v{v}"]["all_sham_doses_exactly_matched"], f"{rid} v{v}")
            for k, cf in rec["counterfactual_override"].items():
                self.assertTrue(cf["all_sham_doses_exactly_matched"], f"{rid} cf {k}")
            vk_d = f"v{spec.depth}"
            self.assertIn(f"{vk_d}_bundle_cal_n16", rec["diagnostics"]["input_encode_acc"])
            self.assertIn(f"{vk_d}_bundle_cal_n32", rec["diagnostics"]["input_encode_acc"])
            # Confirm bit-exact consistency with #435's published result for the same exposed dev root
            prev_eval = json.loads((SCALE01_DIR / "results" / "scale_evaluation.json").read_text(encoding="utf-8"))
            prev_rec = next(r for r in prev_eval["regimes"][rid]["roots"] if r["seed"] == smoke_seed)
            self.assertEqual(
                rec["visits"][vk_d]["fsm_cal_bundle_io_n16"]["rev_sim_correct"],
                prev_rec["visits"][vk_d]["fsm_cal_bundle_io_n16"]["rev_sim_correct"],
            )
            self.assertEqual(
                rec["all_replaced"]["fsm_cal_bundle_io_n16"]["rev_sim_correct"],
                prev_rec["all_replaced"]["fsm_cal_bundle_io_n16"]["rev_sim_correct"],
            )


if __name__ == "__main__":
    unittest.main()
