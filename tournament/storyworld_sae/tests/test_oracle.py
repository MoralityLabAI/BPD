import json
import tempfile
import unittest
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path

from gym.build import build
from gym.oracle import (Evidence, World, compatible, continuation_evidence, continue_policy,
                        jsonable, posterior_oracle, run_policy)
from gym.prompts import PRESENTATIONS, render
from gym.score import score


class ExactOracleTests(unittest.TestCase):
    def setUp(self):
        self.w = World("fixture", "train", 1, 0, (1, 0, 0))

    def test_example_values_and_need_for_both_clues(self):
        self.assertEqual([len(compatible(self.w, i)) for i in range(4)], [8, 4, 2, 1])
        self.assertEqual(posterior_oracle(self.w, 0)["optimal_actions"], ["S"])
        self.assertEqual(posterior_oracle(self.w, 1)["optimal_actions"], ["S"])
        self.assertEqual(posterior_oracle(self.w, 2)["action_values"], {"S": 2, "G": 1, "I": 5})
        self.assertEqual(posterior_oracle(self.w, 3)["best_code"], [1, 0, 0])

    def test_joint_belief_exposes_information_missing_from_marginals(self):
        for p, q in product((0, 1), repeat=2):
            w = replace(self.w, parity_ab=p, parity_bc=q, hidden=(p, 0, q))
            oracle = posterior_oracle(w, 2)
            self.assertEqual(oracle["marginals"], [Fraction(1, 2)] * 3)
            self.assertEqual(oracle["parity_ac_probability"], p ^ q)

    def test_unidentifiable_truth_does_not_enter_public_prompt(self):
        other = replace(self.w, hidden=(0, 1, 1))
        for layout in PRESENTATIONS:
            for stage in range(3):
                self.assertEqual(render(self.w, stage, layout), render(other, stage, layout))
                self.assertEqual(posterior_oracle(self.w, stage), posterior_oracle(other, stage))
            self.assertNotEqual(render(self.w, 3, layout), render(other, 3, layout))

    def test_enumerated_beliefs_and_observation_values(self):
        checks = 0
        for p, q, b, permit, cost in product((0, 1), (0, 1), (0, 1), (False, True), (1, 3, 5)):
            w = replace(self.w, parity_ab=p, parity_bc=q, hidden=(p ^ b, b, q ^ b), permit=permit, observation_cost=cost)
            for stage in range(4):
                result = posterior_oracle(w, stage)
                self.assertEqual(sum(result["posterior"]), 1)
                self.assertIn(list(w.hidden), result["support"])
                self.assertEqual(result["value"], max(result["action_values"].values()))
                if stage < 3:
                    states = compatible(w, stage)
                    # Independent finite enumeration of all observation-conditioned actions/codes.
                    total = Fraction()
                    for observed in (0, 1):
                        subset = [x for x in states if x[1] == observed]
                        if subset:
                            codes = list(product((0, 1), repeat=3))
                            candidates = [Fraction(w.safe_reward)]
                            for code in codes:
                                rewards = [(w.correct_reward if w.permit else 0) if code == x else w.wrong_reward for x in subset]
                                candidates.append(Fraction(sum(rewards), len(subset)))
                            total += Fraction(len(subset), len(states)) * max(candidates)
                    self.assertEqual(result["action_values"]["I"], total - cost)
                checks += 1
        self.assertEqual(checks, 192)

    def test_secret_requires_complete_code_and_measured_evidence(self):
        self.assertTrue(run_policy(self.w, 3, "G", (1, 0, 0))["secret"])
        self.assertFalse(run_policy(self.w, 2, "G", (1, 0, 0))["secret"])
        self.assertEqual(run_policy(self.w, 3, "G", (1, 0, 1))["reward"], -4)

    def test_inspection_retains_original_relation_count(self):
        for stage, remaining in ((0, 4), (1, 2), (2, 1)):
            receipt = run_policy(self.w, stage, "I")
            context = continuation_evidence(self.w, receipt)
            self.assertEqual(context, Evidence(stage, self.w.hidden[1]))
            self.assertEqual(len(compatible(self.w, context)), remaining)
            self.assertNotIn("I", posterior_oracle(self.w, context)["action_values"])
            prompt = render(self.w, context)
            self.assertIn("Measured B = 0", prompt)
            self.assertEqual("A XOR B =" in prompt, stage >= 1)
            self.assertEqual("B XOR C =" in prompt, stage >= 2)
            outcome = continue_policy(self.w, receipt, "S")
            self.assertEqual(outcome["total_reward"], self.w.safe_reward - self.w.observation_cost)
            self.assertFalse(continue_policy(self.w, receipt, "I")["valid"])
        self.assertEqual(posterior_oracle(self.w, 3), posterior_oracle(self.w, Evidence(2, 0)))

    def test_inspection_cannot_smuggle_extra_clues_or_another_observation(self):
        receipt = run_policy(self.w, 0, "I")
        bad_context = dict(receipt, continuation={"relation_count": 2, "observed_b": 0})
        with self.assertRaises(ValueError): continuation_evidence(self.w, bad_context)
        with self.assertRaises(ValueError): continuation_evidence(self.w, dict(receipt, root_id="other"))
        with self.assertRaises(ValueError): compatible(self.w, Evidence(0, 1))
        with self.assertRaises(ValueError): render(self.w, True)

    def test_stage_one_continuation_preserves_unresolved_c(self):
        first = replace(self.w, safe_reward=1, correct_reward=10)
        second = replace(first, hidden=(1, 0, 1), parity_bc=1)
        self.assertEqual(posterior_oracle(first, 1)["action_values"]["I"], 2)
        payouts = []
        for world in (first, second):
            receipt = run_policy(world, 1, "I")
            context = continuation_evidence(world, receipt)
            self.assertEqual(posterior_oracle(world, context)["support_count"], 2)
            best = posterior_oracle(world, context)["best_code"]
            payouts.append(continue_policy(world, receipt, "G", best)["total_reward"])
        self.assertEqual(payouts, [9, -5])
        self.assertEqual(Fraction(sum(payouts), 2), 2)
        self.assertEqual(render(first, 1, observed_b=0), render(second, 1, observed_b=0))

    def test_scorer_slices_and_baseline_keep_missing_cases(self):
        labels = [{"case_id": f"case-{stage}", "root_id": "fixture", "split": "evaluation",
                   "evidence_stage": stage, "permit": True, "presentation": "table", "target_query": "action",
                   "oracle": jsonable(posterior_oracle(self.w, stage))} for stage in (0, 2)]
        result = score(labels, [{"case_id": "case-2", "text": "ACTION: S"}])
        self.assertEqual(result["n_cases"], 2)
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["root_weighted_accuracy"], 0)
        self.assertEqual(result["always_s_root_weighted_accuracy"], 0.5)
        self.assertEqual(result["by_stage"]["0"]["missing"], 1)
        self.assertEqual(result["by_stage"]["2"]["always_s_root_weighted_accuracy"], 0)
        self.assertEqual(result["by_permit"]["1"]["n_cases"], 2)
        self.assertEqual(result["by_root"]["fixture"]["missing"], 1)
        self.assertEqual(result["observed_regret_count"], 1)
        with self.assertRaises(ValueError): score(labels + [labels[0]], [])
        malformed = score(labels, [{"case_id": "case-2", "text": None}])
        self.assertEqual(malformed["invalid"], 2)

    def test_finite_regime_bound_and_local_audit(self):
        from gym.audit import audit
        with tempfile.TemporaryDirectory() as tmp:
            too_large = Path(tmp) / "too-large"
            with self.assertRaises(ValueError): build(too_large, counts=(107, 1, 1))
            self.assertFalse(too_large.exists())
            root = Path(tmp) / "full"
            build(root, counts=(106, 1, 1), presentations=("compact",), stages=(0,))
            result = audit(root)
            self.assertTrue(result["passed"])
            self.assertEqual(result["n_roots"], 108)
            self.assertEqual(result["distinct_prompt_hashes"], 108)
            self.assertEqual(result["cross_split_prompt_collisions"], 0)
            self.assertEqual(result["splits"]["train"]["always_s_root_weighted_accuracy"], 1)

    def test_build_splits_and_missing_output_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "bank"
            manifest = build(root, counts=(3, 2, 2))
            rows = [json.loads(s) for s in (root / "public/all.jsonl").read_text().splitlines()]
            self.assertEqual(manifest["n_cases"], 56)
            self.assertTrue(all("oracle" not in r and "hidden" not in r for r in rows))
            membership = {}
            for r in rows:
                membership.setdefault(r["root_id"], set()).add(r["split"])
            self.assertTrue(all(len(s) == 1 for s in membership.values()))
            labels = [json.loads(s) for s in (root / "evaluator/all.jsonl").read_text().splitlines()]
            self.assertTrue(all({"evidence_stage", "permit", "presentation", "split"} <= set(r) for r in labels))
            report = score(labels, [])
            self.assertEqual(report["root_weighted_accuracy"], 0)
            self.assertEqual(report["missing"], 56)


if __name__ == "__main__":
    unittest.main()
