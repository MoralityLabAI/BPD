"""Independent exactness, custody, and external-protocol checks for MD-02."""
import copy
import json
import unittest

import numpy as np

from algebra_gym.groups import make_group
from algebra_gym.splits import make_split, manifest_hash, validate_split
from algebra_gym.episodes import (generate_adversarial_episodes, generate_episodes,
                                  generate_unconditioned_episodes, make_episode,
                                  observation, parse_prediction, score_predictions,
                                  verify_episode)


class TestFiniteGroups(unittest.TestCase):
    def test_exact_group_axioms(self):
        for family, parameter in (("cyclic", 23), ("xor", 4), ("dihedral", 11)):
            with self.subTest(family=family):
                group = make_group(family, parameter)
                ids = np.arange(group.order)
                np.testing.assert_array_equal(group.table[0], ids)
                np.testing.assert_array_equal(group.table[:, 0], ids)
                np.testing.assert_array_equal(group.table[ids, group.inverse], 0)
                np.testing.assert_array_equal(group.table[group.inverse, ids], 0)
                left = group.table[group.table[:, :, None], ids[None, None, :]]
                right = group.table[ids[:, None, None], group.table[None, :, :]]
                np.testing.assert_array_equal(left, right)

    def test_coordinate_oracle_all_pairs(self):
        for family, parameter in (("cyclic", 23), ("cyclic", 29), ("cyclic", 31),
                                  ("xor", 4), ("dihedral", 11), ("dihedral", 13)):
            group = make_group(family, parameter)
            product = group.compose_coords(group.coords[:, None, :], group.coords[None, :, :])
            np.testing.assert_allclose(product, group.coords[group.table], atol=1e-14, rtol=0)
            np.testing.assert_array_equal(group.decode(product), group.table)

    def test_noncommutativity_and_inverse_convention(self):
        group = make_group("dihedral", 11)
        self.assertEqual(group.multiply(1, 11), 12)
        self.assertEqual(group.multiply(11, 1), 21)
        self.assertNotEqual(group.fold([1, 11, 10, 11]), group.identity)
        self.assertEqual(group.fold([], initial=12), 12)

    def test_invalid_elements_and_coordinates_fail(self):
        group = make_group("cyclic", 23)
        for invalid in (True, -1, 23, 1.0, "1"):
            with self.assertRaises(ValueError):
                group.fold([invalid])
        with self.assertRaises(ValueError):
            group.compose_coords(np.ones(3), np.ones(3))
        with self.assertRaises(ValueError):
            group.decode([np.nan, 0])
        with self.assertRaises(ValueError):
            group.table[0, 0] = 9


class TestSplits(unittest.TestCase):
    def test_split_determinism_coverage_and_orbits(self):
        for family, parameter in (("cyclic", 23), ("xor", 4), ("dihedral", 11)):
            group = make_group(family, parameter)
            first, second = make_split(group), make_split(group)
            self.assertEqual(first, second)
            report = validate_split(group, first)
            self.assertTrue(report["complete_symbol_coverage"])
            self.assertEqual(sum(report["pair_counts"].values()), group.order ** 2)
            owner = {}
            for partition in ("train", "dev", "confirm"):
                for pair in first[partition]:
                    owner[pair] = partition
            for pair, partition in owner.items():
                a, b = divmod(pair, group.order)
                self.assertEqual(owner[b * group.order + a], partition)

    def test_manifest_tampering_and_overlap_fail(self):
        group = make_group("cyclic", 23)
        manifest = make_split(group)
        corrupt = copy.deepcopy(manifest)
        corrupt["train"][0] = corrupt["dev"][0]
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            validate_split(group, corrupt)
        corrupt["sha256"] = manifest_hash(corrupt)
        with self.assertRaises(ValueError):
            validate_split(group, corrupt)

    def test_reversal_crossing_fails_even_with_valid_hash(self):
        group = make_group("cyclic", 23)
        manifest = make_split(group)
        a = next(v for v in manifest["train"] if v // 23 != v % 23)
        b = next(v for v in manifest["confirm"] if v // 23 != v % 23)
        manifest["train"].remove(a)
        manifest["confirm"].remove(b)
        manifest["train"].append(b)
        manifest["confirm"].append(a)
        manifest["sha256"] = manifest_hash(manifest)
        with self.assertRaises(ValueError):
            validate_split(group, manifest)


class TestEpisodes(unittest.TestCase):
    def setUp(self):
        self.group = make_group("dihedral", 11)
        self.manifest = make_split(self.group)

    def test_sampled_traces_and_coverage(self):
        episodes = generate_episodes(self.group, self.manifest, lengths=(2, 8, 32), per_length=8)
        self.assertEqual(len(episodes), 24)
        self.assertEqual(episodes, generate_episodes(self.group, self.manifest,
                                                     lengths=(2, 8, 32), per_length=8))
        for row in episodes:
            self.assertTrue(verify_episode(self.group, self.manifest, row)["valid"])
            self.assertGreater(row["requested_transition_count"], 0)
            self.assertEqual(len(row["trace"]), len(row["operands"]) + 1)
            self.assertEqual(sum(v["count"] for v in row["coverage"].values()), len(row["operands"]))

    def test_train_episodes_cannot_use_heldout_transitions(self):
        rows = generate_episodes(self.group, self.manifest, partition="train",
                                 lengths=(2, 16, 32), per_length=10)
        for row in rows:
            self.assertEqual(row["coverage"]["train"]["fraction"], 1.0)
            self.assertEqual(row["coverage"]["dev"]["count"], 0)
            self.assertEqual(row["coverage"]["confirm"]["count"], 0)

    def test_dev_episodes_never_expose_confirm_prefixes(self):
        for generator in (generate_episodes, generate_unconditioned_episodes):
            rows = generator(self.group, self.manifest, partition="dev",
                             lengths=(2, 16, 32), per_length=16)
            for row in rows:
                self.assertEqual(row["coverage"]["confirm"]["count"], 0)
                verify_episode(self.group, self.manifest, row)
                if generator is generate_episodes:
                    self.assertGreaterEqual(row["coverage"]["dev"]["count"], 1)
        rows = generate_adversarial_episodes(self.group, self.manifest, partition="dev")
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(row["coverage"]["confirm"]["count"], 0)
            self.assertGreaterEqual(row["coverage"]["dev"]["count"], 1)
        for row in rows[::max(1, len(rows) // 20)]:
            verify_episode(self.group, self.manifest, row)

    def test_unconditioned_sample_records_zero_coverage(self):
        rows = generate_unconditioned_episodes(self.group, self.manifest,
                                               lengths=(2,), per_length=100)
        self.assertTrue(any(row["requested_transition_count"] == 0 for row in rows))
        for row in rows[:10]:
            verify_episode(self.group, self.manifest, row)

    def test_adversarial_controls_detect_reversed_order(self):
        rows = generate_adversarial_episodes(self.group, self.manifest)
        tags = {row["family_tag"] for row in rows}
        self.assertTrue({"identity_repetition", "inverse_to_identity", "inverse_cancellation",
                         "rotation_wraparound", "reflection_cancellation", "noncommuting_order",
                         "nontrivial_commutator"}.issubset(tags))
        self.assertTrue(all(row["requested_transition_count"] >= 1 for row in rows))
        order_rows = [row for row in rows if row["family_tag"] == "noncommuting_order"]
        self.assertTrue(order_rows)
        self.assertTrue(all(self.group.fold(reversed(row["operands"]), row["initial"]) != row["target"]
                            for row in order_rows))
        for row in rows[::max(1, len(rows) // 30)]:
            verify_episode(self.group, self.manifest, row)

    def test_episode_tampering_fails(self):
        row = make_episode(self.group, self.manifest, 0, [1, 11])
        row["target"] = (row["target"] + 1) % self.group.order
        with self.assertRaises(ValueError):
            verify_episode(self.group, self.manifest, row)

    def test_public_observation_contains_no_answers(self):
        row = make_episode(self.group, self.manifest, 0, [1, 11])
        public = observation(row)
        self.assertEqual(set(public), {"id", "family", "parameter", "group", "initial", "operands"})
        self.assertEqual(public["operands"], [1, 11])

    def test_strict_response_contract_and_exact_score(self):
        rows = generate_episodes(self.group, self.manifest, lengths=(2,), per_length=8)
        lines = [json.dumps({"id": row["id"], "prediction": row["target"]}) for row in rows]
        self.assertEqual(score_predictions(rows, lines)["accuracy"], 1.0)
        for bad in ('{"id":"x","prediction":true}', '{"id":"x","prediction":1.0}',
                    '{"id":"x","prediction":"1"}', '{"id":"x","prediction":1,"extra":0}',
                    '{"id":"x","prediction":1,"prediction":2}',
                    '{"id":"x","prediction":NaN}', '[]', '1'):
            with self.assertRaises(ValueError):
                parse_prediction(bad)
        for bad_lines in (lines[:-1], lines + lines[:1],
                          lines[:-1] + ['{"id":"unknown","prediction":0}']):
            with self.assertRaises(ValueError):
                score_predictions(rows, bad_lines)
        invalid = json.loads(lines[0])
        invalid["prediction"] = self.group.order
        with self.assertRaises(ValueError):
            score_predictions(rows, [json.dumps(invalid)] + lines[1:])


if __name__ == "__main__":
    unittest.main()
