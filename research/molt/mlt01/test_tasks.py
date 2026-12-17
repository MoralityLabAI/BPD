"""Independent finite-oracle and split checks for the MLT-01 task instrument."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    from . import tasks
except ImportError:
    import tasks


# Truth tables indexed by input bit. Keep the oracle separate from transition().
TABLE = {"I": (0, 1), "X": (1, 0), "Z": (0, 0), "O": (1, 1)}


def oracle(bit: int, word: str) -> int:
    for symbol in word:
        bit = TABLE[symbol][bit]
    return bit


class TaskInstrumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roster = tasks.dataset()
        cls.arrays = tasks.evaluation_arrays(cls.roster)

    def test_all_twenty_words_have_the_registered_unary_actions(self):
        expected = list("IXZO") + ["".join(x) for x in itertools.product("IXZO", repeat=2)]
        self.assertEqual(tasks.CONTINUATIONS, expected)
        action_groups = {}
        for word in expected:
            truth_table = tuple(oracle(bit, word) for bit in (0, 1))
            action_groups.setdefault(truth_table, []).append(word)
            for bit in (0, 1):
                self.assertEqual(tasks.execute(bit, word), truth_table[bit])
        self.assertEqual(set(action_groups), {(0, 1), (1, 0), (0, 0), (1, 1)})
        reversible = action_groups[(0, 1)] + action_groups[(1, 0)]
        self.assertEqual(set(reversible), {"I", "X", "II", "IX", "XI", "XX"})
        self.assertEqual(int(self.arrays["reset_mask"].sum()), 14)

    def test_exhaustive_prefix_and_continuation_truth_matches_independent_oracle(self):
        for chars in itertools.product("IXZO", repeat=5):
            word = "".join(chars)
            for bit in (0, 1):
                self.assertEqual(tasks.execute(bit, word), oracle(bit, word))
                for suffix in tasks.CONTINUATIONS:
                    self.assertEqual(tasks.execute(tasks.execute(bit, word), suffix),
                                     oracle(bit, word + suffix))

    def test_prefix_split_is_exhaustive_disjoint_and_canonical(self):
        all_words = {"".join(w) for w in itertools.product("IXZO", repeat=5)}
        train = set(self.roster["training_words"])
        dev = all_words - train
        self.assertEqual(len(train), 827)
        self.assertEqual(len(dev), 197)
        self.assertEqual(self.roster["development_word_count"], len(dev))
        for word in all_words:
            digest = hashlib.sha256(("MLT01/v1/" + word).encode("utf-8")).hexdigest()
            expected = "development" if int(digest, 16) % 5 == 0 else "training"
            self.assertEqual(tasks.split_word(word), expected)
            self.assertEqual(word in train, expected == "training")
        self.assertFalse(train & dev)
        self.assertEqual(train | dev, all_words)

    def test_roster_pairs_are_unique_balanced_and_opposite_state(self):
        pairs = self.roster["development_pairs"]
        self.assertEqual(len(pairs), 64)
        self.assertEqual(len({p["pair_id"] for p in pairs}), 64)
        all_prefixes = []
        recipient_states = []
        for pair in pairs:
            r, d = pair["recipient"], pair["donor"]
            self.assertEqual(r["state"], 1 - d["state"])
            recipient_states.append(r["state"])
            for item in (r, d):
                self.assertEqual(item["state"], oracle(item["initial"], item["word"]))
                self.assertEqual(tasks.split_word(item["word"]), "development")
                self.assertNotIn(item["word"], self.roster["training_words"])
                self.assertEqual(len(item["tokens"]), 8)
                self.assertEqual(item["tokens"][-1], tasks.READ)
                all_prefixes.append(tuple(item["tokens"]))
        self.assertEqual(len(set(all_prefixes)), 128)
        self.assertEqual(sum(recipient_states), 32)

    def test_read_positions_score_each_real_read_before_padding(self):
        a = self.arrays
        self.assertEqual(a["suffixes"].shape, (20, 3))
        self.assertEqual(a["read_positions"].tolist(), [1] * 4 + [2] * 16)
        for idx, word in enumerate(tasks.CONTINUATIONS):
            read_pos = int(a["read_positions"][idx])
            self.assertEqual(a["suffixes"][idx, read_pos], tasks.READ)
            self.assertEqual(a["suffixes"][idx, :len(word)].tolist(),
                             [tasks.OP_IDS[s] for s in word])
            self.assertTrue(np.all(a["suffixes"][idx, read_pos:] == tasks.READ))
        for pair_id, pair in enumerate(self.roster["development_pairs"]):
            for j, word in enumerate(tasks.CONTINUATIONS):
                for role in ("recipient", "donor"):
                    expected = 1 + oracle(pair[role]["state"], word)
                    self.assertEqual(int(a[f"{role}_truth"][pair_id, j]), expected)
        self.assertTrue(np.all(a["recipient_truth"][:, a["reset_mask"]] ==
                               a["donor_truth"][:, a["reset_mask"]]))
        self.assertTrue(np.all(a["recipient_truth"][:, ~a["reset_mask"]] !=
                               a["donor_truth"][:, ~a["reset_mask"]]))

    def test_training_labels_and_padding_follow_current_state(self):
        xs, ys = tasks.training_arrays(self.roster)
        self.assertEqual(xs.shape, (33080, 11))
        self.assertEqual(ys.shape, xs.shape)
        self.assertTrue(np.all(ys[:, 0] == -1))
        self.assertTrue(set(np.unique(ys)).issubset({-1, tasks.ZERO, tasks.ONE}))
        token_table = {tasks.IDENTITY: (0, 1), tasks.FLIP: (1, 0),
                       tasks.RESET0: (0, 0), tasks.RESET1: (1, 1), tasks.READ: (0, 1)}
        for row, labels in zip(xs, ys):
            state = int(row[1]) - tasks.ZERO
            self.assertIn(state, (0, 1))
            self.assertEqual(int(labels[1]), state + tasks.ZERO)
            for token, label in zip(row[2:], labels[2:]):
                state = token_table[int(token)][state]
                if label != -1:
                    self.assertEqual(int(label), tasks.ZERO + state)
            if labels[-1] == -1:
                self.assertEqual(int(row[-1]), tasks.READ)
                self.assertEqual(int(row[-2]), tasks.READ)

    def test_roster_hash_and_disk_freeze_reject_mutation(self):
        self.assertEqual(tasks.dataset(), self.roster)
        unhashed = {k: v for k, v in self.roster.items() if k != "content_sha256"}
        digest = hashlib.sha256(json.dumps(unhashed, sort_keys=True,
                                           separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(digest, self.roster["content_sha256"])
        checked_in = Path(__file__).with_name("TASK_ROSTER.json")
        self.assertEqual(json.loads(checked_in.read_text()), self.roster)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "roster.json"
            tasks.write_roster(path)
            tasks.write_roster(path)
            value = json.loads(path.read_text())
            value["development_pairs"][0]["donor"]["state"] ^= 1
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                tasks.write_roster(path)


class FullHeadScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from .experiment import score
        except ImportError:
            from experiment import score
        cls.score = staticmethod(score)
        arrays = tasks.evaluation_arrays(tasks.dataset(n_pairs=2))
        cls.recipient = arrays["recipient_truth"]
        cls.donor = arrays["donor_truth"]
        cls.reset = arrays["reset_mask"]

    def logits_for(self, predictions):
        logits = np.full((*predictions.shape, 8), -3.0, dtype=np.float32)
        np.put_along_axis(logits, predictions[..., None], 3.0, axis=-1)
        return logits

    def test_exact_donor_signature_preserves_reset_truth(self):
        result = self.score(self.logits_for(self.donor), self.recipient, self.donor,
                            self.reset, self.recipient, self.donor)
        self.assertEqual(result["donor_exact_signatures"], 2)
        self.assertEqual(result["donor_prediction_exact_signatures"], 2)
        self.assertEqual(result["recipient_exact_signatures"], 0)
        self.assertEqual(result["donor_correct_cases"], 40)
        self.assertEqual(result["recipient_correct_cases"], 28)
        self.assertEqual(result["donor_correct_reversible"], 12)
        self.assertEqual(result["donor_exact_reversible_signatures"], 2)
        self.assertEqual(result["reset_corruption"], 0)
        self.assertEqual(result["reset_recovery"], 0)
        self.assertEqual(result["recipient_correct_to_wrong"], 12)
        self.assertEqual(result["non_bit_outputs"], 0)
        self.assertEqual(result["donor_wrong_bit_outputs"], 0)
        self.assertEqual(result["recipient_wrong_bit_outputs"], 12)
        self.assertEqual(result["donor_per_word_correct"], [2] * 20)
        self.assertEqual(result["equivalent_word_disagreement_pairs"], 0)

    def test_non_bit_winner_is_scored_using_all_eight_logits(self):
        logits = self.logits_for(self.donor)
        reset_index = int(np.flatnonzero(self.reset)[0])
        # The true bit still wins within the two bit logits; the full head loses.
        logits[0, reset_index, tasks.READ] = 5.0
        result = self.score(logits, self.recipient, self.donor,
                            self.reset, self.recipient, self.donor)
        self.assertEqual(result["donor_exact_signatures"], 1)
        self.assertEqual(result["donor_correct_cases"], 39)
        self.assertEqual(result["non_bit_outputs"], 1)
        self.assertEqual(result["donor_wrong_bit_outputs"], 0)
        self.assertEqual(result["reset_corruption"], 1)
        self.assertEqual(result["equivalent_word_disagreement_pairs"], 1)

    def test_reset_recovery_counts_a_clean_error_repaired(self):
        clean_recipient = self.recipient.copy()
        reset_index = int(np.flatnonzero(self.reset)[0])
        clean_recipient[0, reset_index] = 3 - clean_recipient[0, reset_index]
        result = self.score(self.logits_for(self.recipient), self.recipient, self.donor,
                            self.reset, clean_recipient, self.donor)
        self.assertEqual(result["recipient_exact_signatures"], 2)
        self.assertEqual(result["reset_recovery"], 1)
        self.assertEqual(result["recipient_wrong_to_correct"], 1)
        self.assertEqual(result["reset_corruption"], 0)

    def test_one_reversible_error_breaks_only_its_joint_signature(self):
        predictions = self.donor.copy()
        idx = int(np.flatnonzero(~self.reset)[0])
        predictions[0, idx] = 3 - predictions[0, idx]
        result = self.score(self.logits_for(predictions), self.recipient, self.donor,
                            self.reset, self.recipient, self.donor)
        self.assertEqual(result["donor_exact_signatures"], 1)
        self.assertEqual(result["donor_correct_reversible"], 11)
        self.assertEqual(result["donor_exact_reversible_signatures"], 1)
        self.assertEqual(result["reset_correct_cases"], 28)
        self.assertEqual(result["non_bit_outputs"], 0)
        self.assertEqual(result["donor_wrong_bit_outputs"], 1)
        self.assertEqual(result["equivalent_word_disagreement_pairs"], 1)

    def test_failed_parity_returns_complete_diagnostics_for_preservation(self):
        from unittest.mock import patch
        try:
            from .adapter import make_model
            from .experiment import evaluate
        except ImportError:
            from adapter import make_model
            from experiment import evaluate
        model = make_model("residual", 101)
        original = model.forward_fixed_loop

        def corrupted_reference(*args, **kwargs):
            result = original(*args, **kwargs)
            result.logits[..., 0] += 0.01
            return result

        with patch.object(model, "forward_fixed_loop", side_effect=corrupted_reference):
            result, arrays = evaluate(model, tasks.dataset(2), 101)
        self.assertFalse(result["structural_checks_passed"])
        self.assertTrue(any("parity" in x.lower() for x in result["structural_errors"]))
        self.assertEqual(arrays["logits"].shape, (12, 2, 20, 8))
        self.assertEqual(len(result["dose"]), 10)
        self.assertTrue(np.isfinite(arrays["logits"]).all())


if __name__ == "__main__":
    unittest.main()
