"""Comprehensive pre-readout unit tests for BPD-CYBORG-SCALE-01."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_scale01 as rs  # noqa: E402
import scale_interface as si  # noqa: E402
import scale_tasks as st  # noqa: E402


class Scale01Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
        cls.regimes = st.build_regimes(
            n_dev_a=int(cls.reg["n_dev_roots_regime_a"]),
            n_dev_s3=int(cls.reg["n_dev_roots_regime_b"]),
        )

    def test_01_strict_seed_disjointness_all_cohorts(self) -> None:
        forbidden = (
            set(range(10, 18))          # LVMI-02 transport fit
            | set(range(101, 113))      # #428 exposed
            | set(range(301, 365))      # #430 CYBORG-02
            | set(range(401, 465))      # #431 CYBORG-03
            | set(range(501, 757))      # concurrent confirmation cohort [501..756]
        )
        seen_all: set[int] = set()
        for rid, spec in self.regimes.items():
            fit_s = set(spec.fit_seeds)
            dev_s = set(spec.dev_seeds)
            self.assertEqual(len(fit_s), 8, rid)
            self.assertTrue(fit_s.isdisjoint(dev_s), rid)
            self.assertNotIn(spec.smoke_seed, fit_s | dev_s)
            self.assertTrue(fit_s.isdisjoint(forbidden), rid)
            self.assertTrue(dev_s.isdisjoint(forbidden), rid)
            self.assertNotIn(spec.smoke_seed, forbidden)
            self.assertTrue(seen_all.isdisjoint(fit_s | dev_s | {spec.smoke_seed}), rid)
            seen_all |= fit_s | dev_s | {spec.smoke_seed}

    def test_02_s3_group_axioms_and_non_abelian(self) -> None:
        # Identity, associativity, orders, conjugation srs = r^-1, non-commuting R*S != S*R
        for g in range(6):
            self.assertEqual(st.s3_mul(0, g), g)
            self.assertEqual(st.s3_mul(g, 0), g)
            self.assertEqual(st.s3_apply(g, "ID"), g)
        self.assertEqual(st.s3_mul(st.s3_mul(1, 1), 1), 0)
        self.assertEqual(st.s3_mul(3, 3), 0)
        self.assertEqual(st.s3_mul(st.s3_mul(3, 1), 3), 2)
        self.assertTrue(any(st.s3_apply(st.s3_apply(g, "R"), "S") != st.s3_apply(st.s3_apply(g, "S"), "R") for g in range(6)))
        self.assertTrue(any(st.s3_apply(st.s3_apply(g, "R2"), "S") != st.s3_apply(st.s3_apply(g, "S"), "R2") for g in range(6)))
        # Disjoint DEV_OPS and TRANSPORT_FIT_OPS
        self.assertTrue(set(st.S3_DEV_OPS).isdisjoint(set(st.S3_FIT_OPS)))
        self.assertTrue(set(st.Z4_DEV_OPS).isdisjoint(set(st.Z4_FIT_OPS)))

    def test_03_all_wrong_rule_tables_mathematically_non_isomorphic(self) -> None:
        for rid, spec in self.regimes.items():
            t_true = spec.canonical_transition_table()
            rev_cols = [i for i, op in enumerate(spec.ops) if op.kind != "RST"]
            for wn, wt in spec.wrong_rule_tables().items():
                self.assertFalse(st.is_output_relabel_isomorphic(t_true, wt), f"{rid}:{wn} out all")
                self.assertFalse(st.is_joint_state_relabel_isomorphic(t_true, wt), f"{rid}:{wn} joint all")
                self.assertFalse(st.is_output_relabel_isomorphic(t_true, wt, rev_cols), f"{rid}:{wn} out rev")
                self.assertFalse(st.is_joint_state_relabel_isomorphic(t_true, wt, rev_cols), f"{rid}:{wn} joint rev")

    def test_04_disjoint_balanced_calibration_and_zero_head_leakage(self) -> None:
        for rid, spec in self.regimes.items():
            t_true = spec.canonical_transition_table()
            c_v1 = [[spec.state_xy(q)[0], spec.state_xy(q)[1]] for q in range(spec.n_states)]
            p_fb = [[0] * spec.persistent_dim for _ in range(spec.n_states)]
            # Tiny deterministic integer model (CPU only, zero GPU needed!)
            mdl, audit = si.train_tied_roots_batched_gpu(spec, [970 + spec.depth], steps=2, device="cpu")
            self.assertEqual(audit["parity_mismatches"], 0)
            m0 = mdl[0]
            # Corrupt head weights wildly -> calibration must remain bit-identical!
            corrupted = copy.deepcopy(m0)
            corrupted["head_weight"] = [[77777 * ((-1) ** (i + j)) for j in range(len(row))] for i, row in enumerate(corrupted["head_weight"])]
            corrupted["head_bias"] = [-77777 for _ in corrupted["head_bias"]]

            for n_cal in spec.cal_n_list:
                cp = st.make_cal_prefixes(spec, n_cal)
                st.assert_disjoint_cal_prefixes(spec, cp)
                # Verify exact uniform bucket balance under canonical table & all wrong-rule tables!
                for tname, tab in [("true", t_true)] + list(spec.wrong_rule_tables().items()):
                    cnts = [{q: 0 for q in range(spec.n_states)} for _ in range(spec.depth - 1)]
                    for s0, nu, ops in cp:
                        q = spec.apply_op(s0, ops[0])
                        for v in range(1, spec.depth):
                            q = tab[q][spec.op_index[ops[v]]]
                            cnts[v - 1][q] += 1
                    exp = n_cal // spec.n_states
                    for v_i, d in enumerate(cnts):
                        self.assertEqual(list(d.values()), [exp] * spec.n_states, f"{rid} n={n_cal} {tname} v={v_i+2}")

                f_clean, meta = si.calibrate_bundle_io(m0, spec, c_v1, t_true, p_fb, cp)
                f_bad, _ = si.calibrate_bundle_io(corrupted, spec, c_v1, t_true, p_fb, cp)
                self.assertEqual(f_clean.prototypes_by_visit, f_bad.prototypes_by_visit)
                self.assertFalse(meta["oracle_labels_used"])
                self.assertFalse(meta["readout_head_queried"])

    def test_05_full_bundle_zero_complement_leakage_and_eval_smoke(self) -> None:
        for rid, spec in self.regimes.items():
            models, audit = si.train_tied_roots_batched_gpu(spec, [960 + spec.d_model + spec.depth], steps=2, device="cpu")
            self.assertEqual(audit["parity_mismatches"], 0)
            mdl = models[0]
            c_v1 = [[spec.state_xy(q)[0], spec.state_xy(q)[1]] for q in range(spec.n_states)]
            t_true = spec.canonical_transition_table()
            p_fb = [[0] * spec.persistent_dim for _ in range(spec.n_states)]
            cp = st.make_cal_prefixes(spec, spec.primary_n_cal)
            cal_f, _ = si.calibrate_bundle_io(mdl, spec, c_v1, t_true, p_fb, cp)

            # Destroy block weights -> replaced Visit D logits must be bit-identical & Token 2 zeroed!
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

            # Run full 1-root evaluator smoke check (exact L2^2 sham doses verified!)
            shared = {"centroids_v1_2d_int": c_v1, "transition_table": t_true, "shared_prototypes_int": p_fb}
            rec = rs.evaluate_one_root(
                mdl, spec, shared, spec.wrong_rule_tables(),
                st.generate_sham_permutations(spec.persistent_dim, spec.v1_slice_indices),
                seed=999,
            )
            for v in range(2, spec.depth + 1):
                self.assertTrue(rec["visits"][f"v{v}"]["all_sham_doses_exactly_matched"], f"{rid} v{v}")
            for k, cf in rec["counterfactual_override"].items():
                self.assertTrue(cf["all_sham_doses_exactly_matched"], f"{rid} cf {k}")

    def test_06_pinned_evalmath_sha256(self) -> None:
        planner = LVMI02_DIR / "vendor" / "evalmath_preflight.py"
        got = hashlib.sha256(planner.read_bytes()).hexdigest()
        self.assertEqual(got, "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602")

    def test_07_orthogonal_s3_slots_and_fixed_z4_chain(self) -> None:
        for rid, spec in self.regimes.items():
            if spec.group_name == "Z4":
                self.assertEqual(spec.op_chain_default, "fixed", rid)
                # Verify no accidental swap_ops gauge collapse (must have mixed pairs > 4 at every visit)
                cp = st.make_cal_prefixes(spec, spec.primary_n_cal)
                t_true = spec.canonical_transition_table()
                t_swap = spec.wrong_rule_tables()["swap_ops"]
                for v in range(2, spec.depth + 1):
                    pairs = set()
                    for s0, nu, ops in cp:
                        qt = spec.apply_op(s0, ops[0])
                        qw = qt
                        for k in range(1, v):
                            qt = t_true[qt][spec.op_index[ops[k]]]
                            qw = t_swap[qw][spec.op_index[ops[k]]]
                        pairs.add((qt, qw))
                    self.assertGreater(len(pairs), 4, f"{rid} v{v} swap_ops gauge collapse")
            else:
                # Verify Token 0, Token 1, Token 2, Token 3 support indices are pairwise disjoint!
                h0 = spec.embed_init(1, 1)
                t0_sup = {i for i, v in enumerate(h0[0]) if v != 0}
                t1_sup = {i for i, v in enumerate(h0[1]) if v != 0}
                t3_sup = {i for i, v in enumerate(h0[3]) if v != 0}
                op_sup = set()
                for op in spec.ops:
                    oe = spec.embed_op(op.name)
                    op_sup |= {i for i, v in enumerate(oe) if v != 0}
                self.assertTrue(t0_sup.isdisjoint(t1_sup))
                self.assertTrue(t0_sup.isdisjoint(t3_sup))
                self.assertTrue(t0_sup.isdisjoint(op_sup))
                self.assertTrue(t1_sup.isdisjoint(t3_sup))
                self.assertTrue(t1_sup.isdisjoint(op_sup))
                self.assertTrue(t3_sup.isdisjoint(op_sup))


if __name__ == "__main__":
    unittest.main()
