"""Exercise frozen tracing plans with synthetic arrays and an explicit fake head."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np

from gym.analyze import fit
from gym.capture_ndif import tokenize_rows, tokenizer_fingerprint
from gym.intervene import select_features, plan, execute, score_run, load_plan, source_hashes


class FixtureTokenizer:
    special_tokens_map = {}
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())
    def get_vocab(self):
        return {chr(i): i for i in range(256)}


class InterventionContracts(unittest.TestCase):
    def prepare(self, directory):
        directory = Path(directory)
        tokenizer = FixtureTokenizer()
        rng = np.random.default_rng(654)
        def bank(name, splits):
            questions = [{"case_id": f"{name}-{i}", "root_id": "fresh-root" if name == "eval" else f"seen-{i}",
                          "split": split, "model_input": f"Public {name} prompt {i}", "presentation": "table",
                          "evidence_stage": i+1 if name == "eval" else 0, "target_query": "action"}
                         for i, split in enumerate(splits)]
            _, rows = tokenize_rows(questions, tokenizer)
            h = rng.normal(size=(len(rows), 1, 6)).astype(np.float32)
            meta = {"schema": "swl01/activation-capture/v1", "model_id": "fixture-only", "checkpoint_sha256": None,
                    "requested_revision": "fixture-revision", "observed_config_revision": "fixture-commit",
                    "source_sha256": source_hashes()["capture_ndif.py"], "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
                    "read_policy": "prompt_only_final_token", "hook_path": "fixture.layer.input", "complete": True,
                    "expected_cases": len(rows), "rows": rows,
                    "visits": [{"visit": 1, "physical_layer": 1, "pass": 0, "hook": "layer_input"}]}
            prefix = directory/name
            np.savez_compressed(str(prefix)+".npz", activations=h)
            Path(str(prefix)+".json").write_text(json.dumps(meta))
            Path(str(prefix)+".jsonl").write_text("".join(json.dumps(q)+"\n" for q in questions))
            np.savez_compressed(str(prefix)+"-targets.npz", case_ids=np.array([r["case_id"] for r in rows]),
                                target_names=np.array(["belief"]), targets=h[:, 0, :1])
            return h
        bank("fit", ["train"]*8+["calibration"]*4)
        h = bank("eval", ["evaluation"]*2)
        fit(directory/"fit.npz", directory/"fit.json", directory/"fit-targets.npz", directory/"frozen",
            n_features=12, k=3, steps=15, rank=2)
        select_features(directory/"frozen", directory/"fit.npz", directory/"fit.json", directory/"selection.json",
                        visit=1, feature_ids=list(range(12)))
        model = SimpleNamespace(config=SimpleNamespace(_commit_hash="fixture-commit", text_config=SimpleNamespace(
            vocab_size=256, hidden_size=6, num_hidden_layers=4, loop_layer_index_start=1, loop_layer_index_end=3, loop_num_passes=2)))
        return h, model, tokenizer

    def make_plan(self, d):
        return plan(d/"frozen", d/"selection.json", d/"eval.npz", d/"eval.json", d/"eval.jsonl", d/"plan",
                    recipient_id="eval-0", donor_id="eval-1", requested_l2=.01)

    def test_plan_execute_and_score_preserve_full_distributions(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            h, model, tokenizer = self.prepare(d)
            planned = self.make_plan(d)
            self.assertTrue(planned["dose"]["eligible"])
            self.assertEqual(len(planned["arms"]), 6)
            loaded, arrays = load_plan(d/"plan/plan.json")
            for arm in loaded["arms"]:
                expected = 0. if arm == "sham" else loaded["dose"]["common_l2"]
                self.assertAlmostEqual(np.linalg.norm(arrays[f"delta_{arm}"]), expected)
            dry = execute(d/"plan/plan.json", d/"dry", model_id="fixture-only", revision="fixture-revision", dry_run=True)
            self.assertFalse(dry["native_execution"])
            head = np.random.default_rng(10).normal(size=(6, 256))
            def probabilities(x):
                logits = x @ head
                z = np.exp(logits-logits.max())
                return z/z.sum()
            def runner(model, ids, *, physical_layer, invocation, delta):
                before = h[0, 0]
                after = (before.astype(float)+delta).astype(np.float32)
                clean, edited = probabilities(before), probabilities(after)
                delivered = float(np.linalg.norm(after.astype(float)-before))
                requested = float(np.linalg.norm(delta))
                return {"clean_full_probs": clean, "sham_full_probs": clean.copy(), "edited_full_probs": edited,
                        "activation_before": before, "activation_after": after, "native_dtype": "float32",
                        "delivered_l2": delivered, "requested_l2": requested, "eligible": abs(delivered-requested) < 1e-5,
                        "sham_parity_pass": True, "dose_pass": True, "hook_count_pass": True,
                        "edit_hook_count": 1, "sham_hook_count": 1, "read_position": len(ids)-1}
            result = execute(d/"plan/plan.json", d/"run", model_id="fixture-only", revision="fixture-revision",
                             context_factory=lambda *args: (model, tokenizer), runner=runner)
            self.assertTrue(result["complete"])
            self.assertTrue(result["comparison_eligible"])
            self.assertFalse(result["native_execution"])
            scored = score_run(d/"run", d/"effects.json", d/"eval-targets.npz")
            self.assertIsNone(scored["task_action_accuracy"])
            self.assertEqual(len(scored["scores"]), 6)
            self.assertEqual(scored["scores"][-1]["full_head_l1"], 0.)
            self.assertEqual(scored["oracle_reference"]["target_names"], ["belief"])

    def test_pair_stage_and_plan_digest_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            self.prepare(d)
            with self.assertRaisesRegex(ValueError, "E1 recipient"):
                plan(d/"frozen", d/"selection.json", d/"eval.npz", d/"eval.json", d/"eval.jsonl", d/"wrong",
                     recipient_id="eval-1", donor_id="eval-0", requested_l2=.01)
            self.make_plan(d)
            path = d/"plan/plan.json"
            value = json.loads(path.read_text())
            value["noise_seed"] = 999
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load_plan(path)

    def test_semantic_feature_selection_accepts_only_fit_capture(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            self.prepare(d)
            chosen = select_features(d/"frozen", d/"fit.npz", d/"fit.json", d/"semantic-selection.json",
                                     visit=1, targets=d/"fit-targets.npz", target_name="belief", feature_count=2)
            self.assertEqual(len(chosen["feature_ids"]), 2)
            with self.assertRaisesRegex(ValueError, "train/calibration capture"):
                select_features(d/"frozen", d/"eval.npz", d/"eval.json", d/"leaky.json", visit=1, feature_ids=[1])


if __name__ == "__main__":
    unittest.main()
