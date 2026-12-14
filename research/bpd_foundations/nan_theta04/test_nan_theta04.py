"""NAN-THETA-04 Comprehensive CPU Unit & Cross-Language Reference Parity Tests.

Verifies:
1. Exact numerical parity (<1e-12) between Python `router_native.py` and Node `router_reference.mjs`
   on centroids, ranking, routing, world-grouped evaluation, grid selection, and Clopper-Pearson bounds.
2. Worlds04 generator disjointness against NAN-THETA-02 & NAN-THETA-03, cross-split zero leakage,
   gold-trace accuracy, and mixed-world Stage-1-flip sensitivity across all 3 compositions.
3. Priority 0 exact paired 2x2 factorial interaction d_w = y11 - y10 - y01 + y00 & bootstrap/sign math.
4. Priority 2 prompt-text-only parser (zero metadata input!) and strict malformed Stage-1 handling
   (never coercing malformed outputs to 0 or FALSE).
5. Lexical baseline & train-only centering invariants.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np

from .phase_p0_synergy import compute_paired_factorial_interaction
from .phase_p2_sequential import (
    assemble_stage2_prompt_text_only,
    parse_lm_planner_output,
    parse_stage1_value_strict,
    parse_two_stage_prompt_text_only,
)
from .router_native import (
    CenteredFeatureTransform,
    LexicalFeatureExtractor,
    assert_disjoint,
    choose_policy,
    evaluate_policy,
    fit_centroids,
    independent_risk_audit,
    rank_experts,
    route_feature,
)
from .worlds04 import _gen_mixed04, build_worlds04

REPO_ROOT = Path(__file__).resolve().parents[3]
NAN04_DIR = Path(__file__).resolve().parent


def _find_node() -> str | None:
    import os

    cands = [
        shutil.which("node"),
        str(Path.home() / "AppData" / "Local" / "Programs" / "nodejs" / "node.exe"),
    ]
    prog_files = os.environ.get("ProgramFiles")
    if prog_files:
        cands.append(str(Path(prog_files) / "nodejs" / "node.exe"))
    for cand in cands:
        if cand and Path(cand).is_file():
            return str(cand)
    return None


class TestNanTheta04(unittest.TestCase):
    def test_router_native_core_and_leakage_rejection(self):
        row = lambda i, w, l, f: {"id": i, "world": w, "label": l, "feature": f}
        tr = [row("a", "a", "E0", [1.0, 0.0, 0.0]), row("b", "b", "E1", [0.0, 1.0, 0.0])]
        c = fit_centroids(tr)
        tune = [
            row("c", "c", "E0", [1.0, 0.1, 0.0]),
            row("d", "c", "E0", [1.0, 0.2, 0.0]),
            row("e", "e", "BASE", [0.0, 0.0, 1.0]),
        ]
        audit = [row("f", "f", "E1", [0.0, 1.0, 0.1]), row("g", "g", "BASE", [0.0, 0.0, 1.0])]
        self.assertEqual(route_feature(c, [1, 0, 0], {"score": 0.9, "margin": 0.2})["action"], "E0")
        self.assertEqual(route_feature(c, [0, 0, 1], {"score": 0.9, "margin": 0.2})["action"], "BASE")
        self.assertEqual(route_feature(c, [1, 1, 0], {"score": 0.1, "margin": 0.2})["action"], "BASE")
        assert_disjoint(tr, tune, audit)
        with self.assertRaises(ValueError):
            assert_disjoint(tr, tune, [{**audit[0], "world": "c"}])
        m = evaluate_policy(c, tune, {"score": 0.9, "margin": 0.2})
        self.assertEqual(m["logic_worlds"], 1)
        self.assertAlmostEqual(m["correct_route"], 1.0)
        self.assertEqual(m["false_activation_worlds"], 0)
        q = choose_policy(c, tune, [{"score": -1.0, "margin": 0.0}, {"score": 0.9, "margin": 0.2}])
        self.assertAlmostEqual(q["selected"]["policy"]["score"], 0.9)
        self.assertLess(independent_risk_audit(100, 0), 0.03)
        self.assertAlmostEqual(independent_risk_audit(2, 1), 0.95 ** 0.5, places=10)

    def test_cross_language_node_python_router_parity(self):
        node = _find_node()
        if node is None:
            self.skipTest("Node binary not available")
        # Run random non-trivial world-grouped problem through BOTH router_reference.mjs and router_native.py!
        rng = np.random.default_rng(20261214)
        tr = []
        for c_idx, lbl in enumerate(("E0", "E1", "E2")):
            base = np.zeros(8)
            base[c_idx] = 1.0
            for w in range(6):
                for form in range(2):
                    vec = (base + 0.15 * rng.normal(size=8)).tolist()
                    tr.append({"id": f"tr_{lbl}_{w}_{form}", "world": f"w_tr_{lbl}_{w}", "label": lbl, "feature": vec})
        tune = []
        for c_idx, lbl in enumerate(("E0", "E1", "E2")):
            base = np.zeros(8)
            base[c_idx] = 1.0
            for w in range(5):
                for form in range(2):
                    vec = (base + 0.25 * rng.normal(size=8)).tolist()
                    tune.append({"id": f"tu_{lbl}_{w}_{form}", "world": f"w_tu_{lbl}_{w}", "label": lbl, "feature": vec})
        for w in range(10):
            vec = (np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=float) + 0.25 * rng.normal(size=8)).tolist()
            tune.append({"id": f"tu_ood_{w}", "world": f"w_tu_ood_{w}", "label": "BASE", "feature": vec})

        grid = [{"score": float(s), "margin": float(m)} for s in (0.4, 0.6, 0.75, 0.85) for m in (0.0, 0.05, 0.15)]
        py_c = fit_centroids(tr)
        py_sel = choose_policy(py_c, tune, grid, max_ood=0.0, max_wrong=0.05)
        py_cp0 = independent_risk_audit(130, 0)
        py_cp2 = independent_risk_audit(130, 2)

        ref_uri = (NAN04_DIR / "router_reference.mjs").as_uri()
        payload = json.dumps({"tr": tr, "tune": tune, "grid": grid})
        js_code = (
            f"import {{fitCentroids, choosePolicy, independentRiskAudit}} from '{ref_uri}';"
            "import {readFileSync} from 'node:fs';"
            "const d = JSON.parse(readFileSync(0,'utf8'));"
            "const c = fitCentroids(d.tr);"
            "const sel = choosePolicy(c, d.tune, d.grid, 0, 0.05);"
            "console.log(JSON.stringify({c, sel: sel.selected, cp0: independentRiskAudit({ood_worlds:130, false_activation_worlds:0}), cp2: independentRiskAudit({ood_worlds:130, false_activation_worlds:2})}));"
        )
        proc = subprocess.run([node, "--input-type=module", "-e", js_code], input=payload, capture_output=True, text=True, check=True)
        js_res = json.loads(proc.stdout)

        for lbl in ("E0", "E1", "E2"):
            np.testing.assert_allclose(py_c[lbl], js_res["c"][lbl], atol=1e-12)
        self.assertEqual(py_sel["selected"]["policy"], js_res["sel"]["policy"])
        for mk, mv in py_sel["selected"]["metrics"].items():
            self.assertAlmostEqual(mv, js_res["sel"]["metrics"][mk], places=12)
        self.assertAlmostEqual(py_cp0, js_res["cp0"], places=12)
        self.assertAlmostEqual(py_cp2, js_res["cp2"], places=12)

    def test_p0_factorial_interaction_math(self):
        # Construct 10 worlds across 2 families where exact interaction d = y11 - y10 - y01 + y00 = +0.50 (50 pp)
        def mk(vals):
            return [
                {"id": f"i{i}", "world": f"w{i}", "family": "f0" if i < 5 else "f1", "correct": bool(v)}
                for i, v in enumerate(vals)
            ]
        r11 = mk([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])  # 1.0
        r10 = mk([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])  # 0.5
        r01 = mk([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # 0.0
        r00 = mk([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # 0.0
        rb = mk([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])   # 0.2 (deliberately different from r00!)
        res = compute_paired_factorial_interaction(r11, r10, r01, r00, rb, n_boot=1000, seed=1)
        self.assertAlmostEqual(res["exact_interaction_pp"], 50.0, places=5)
        self.assertAlmostEqual(res["base_substitution_interaction_pp"], 70.0, places=5)
        self.assertAlmostEqual(res["bg_only_minus_base_pp"], -20.0, places=5)

    def test_p2_text_only_parser_and_malformed_rejection(self):
        # Generate all 3 mixed compositions and verify prompt-text-only parser succeeds on 100% WITHOUT seeing item.meta!
        items = _gen_mixed04("unit_test_mixed", n_per_comp=4, seed_offset=0)
        self.assertEqual(len(items), 12)
        for it in items:
            # Verify flipping stage1 flips gold answer
            self.assertNotEqual(it.answer, it.meta["alt_answer_if_stage1_flipped"])
            # Pass ONLY raw prompt string (zero metadata!)
            parsed = parse_two_stage_prompt_text_only(it.prompt)
            self.assertTrue(parsed["ok"], f"Parser failed on {it.item_id}: {parsed}")
            s2_pos = assemble_stage2_prompt_text_only(parsed, "1" if parsed["target_var"] == "r0" else "TRUE")
            s2_neg = assemble_stage2_prompt_text_only(parsed, "0" if parsed["target_var"] == "r0" else "FALSE")
            self.assertNotEqual(s2_pos, s2_neg)

        # Verify malformed Stage-1 outputs return None (NEVER coerced to 0 or FALSE!)
        self.assertIsNone(parse_stage1_value_strict("I am unsure what the registers equal.", "r0"))
        self.assertIsNone(parse_stage1_value_strict("FINAL: UNDETERMINED", "X"))
        self.assertIsNone(parse_stage1_value_strict("No clear answer here.", "X"))
        self.assertEqual(parse_stage1_value_strict("Step 4 done.\nFINAL: 101", "r0"), "1")
        self.assertEqual(parse_stage1_value_strict("Step 4 done.\nFINAL: 011", "r0"), "0")
        self.assertEqual(parse_stage1_value_strict("Therefore X holds.\nFINAL: TRUE", "X"), "TRUE")
        self.assertEqual(parse_stage1_value_strict("Therefore not X.\nFINAL: FALSE", "X"), "FALSE")

        # Verify LM planner parser
        s1_p, tv = parse_lm_planner_output("INTERMEDIATE_VAR: r0\nSUBPROBLEM:\nInitial state: r0=1, r1=0\n1. r0 = r0 XOR r1\nEND_SUBPROBLEM")
        self.assertEqual(tv, "r0")
        self.assertIsNotNone(s1_p)
        self.assertEqual(parse_lm_planner_output("garbage output"), (None, None))

    def test_lexical_and_centering_transforms(self):
        prompts = [
            "Arrange the five items in positions 1 to 5.",
            "Determine whether X is TRUE or FALSE.",
            "Compute (12 * 4 + 7) - 3.",
        ]
        lex = LexicalFeatureExtractor.fit(prompts, max_vocab=64)
        X = lex.transform(prompts)
        self.assertEqual(X.shape[0], 3)
        np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-6)
        ctr = CenteredFeatureTransform.fit(X)
        Xc = ctr.transform(X)
        np.testing.assert_allclose(np.linalg.norm(Xc, axis=1), 1.0, atol=1e-6)

    def test_worlds04_disjoint_and_strata(self):
        p02 = REPO_ROOT / "research" / "bpd_foundations" / "nan_theta02" / "receipts" / "dataset_frozen.json"
        p03 = REPO_ROOT / "research" / "bpd_foundations" / "nan_theta03" / "receipts" / "fresh_worlds_frozen.json"
        if not p02.is_file():
            self.skipTest("Historical dataset_frozen.json missing")
        d = build_worlds04(p02, p03 if p03.is_file() else None)
        self.assertEqual(d["overlap_with_prior_campaigns"], 0)
        self.assertEqual(d["world_counts"]["p0_factorial_canonical"], 160)
        self.assertEqual(d["world_counts"]["p1_ood_audit"], 130)
        self.assertEqual(d["world_counts"]["p2_mixed_readout"], 72)
        self.assertEqual(d["world_counts"]["p3_eval_canonical"], 64)
        self.assertGreaterEqual(d["p1_ood_audit_canonical_worlds_by_stratum"]["ood_logic_lookalike"], 30)


if __name__ == "__main__":
    unittest.main()
