"""Independent scientific checks of fitting custody and continuous recurrence.

These tests intentionally reconstruct features and integer trajectories without
calling the corresponding learner or coordinate-oracle helpers.
"""
from __future__ import annotations

from dataclasses import replace
import copy
import unittest
from unittest.mock import patch

import numpy as np

from algebra_gym.groups import FiniteGroup, make_group
from algebra_gym.splits import make_split, manifest_hash
from algebra_gym.episodes import (
    generate_episodes, generate_adversarial_episodes,
    generate_unconditioned_episodes, make_episode,
)
from algebra_gym.operators import (
    BilinearOperator, fit_bilinear, evaluate_pairs, evaluate_episodes,
    ReverseOrderOracle,
)


FAMILIES = (("cyclic", 23), ("xor", 4), ("dihedral", 11))


def independent_product(family, parameter, a, b):
    if family == "cyclic":
        return (a + b) % parameter
    if family == "xor":
        return a ^ b
    r, s = a % parameter, a // parameter
    t, u = b % parameter, b // parameter
    return (r + (1 if s == 0 else -1) * t) % parameter + parameter * (s ^ u)


class TestIndependentFittingAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures = [
            (group, make_split(group))
            for group in (make_group(family, parameter) for family, parameter in FAMILIES)
        ]

    def test_coefficients_reconstructed_from_training_rows(self):
        for group, manifest in self.fixtures:
            with self.subTest(group=group.name):
                ids = np.array(sorted(manifest["train"]))
                a, b = ids // group.order, ids % group.order
                features = np.stack([
                    np.outer(group.coords[i], group.coords[j]).ravel()
                    for i, j in zip(a, b)
                ])
                target_ids = np.array([
                    independent_product(group.family, group.parameter, int(i), int(j))
                    for i, j in zip(a, b)
                ])
                expected, _, rank, singular = np.linalg.lstsq(
                    features, group.coords[target_ids], rcond=None)
                fitted = fit_bilinear(group, manifest)
                self.assertEqual(rank, group.dim ** 2)
                self.assertEqual(fitted.metadata["rank"], group.dim ** 2)
                self.assertGreater(singular[-1], 0)
                self.assertAlmostEqual(fitted.metadata["condition_number"],
                                       singular[0] / singular[-1], places=12)
                np.testing.assert_allclose(fitted.coefficients, expected, atol=1e-12, rtol=0)
                self.assertEqual(fitted.metadata["train_pair_ids"], ids.tolist())
                self.assertEqual(fitted.metadata["development_targets_used"], 0)
                self.assertEqual(fitted.metadata["confirmation_targets_used"], 0)

    def test_poisoned_heldout_labels_leave_coefficients_unchanged(self):
        for group, manifest in self.fixtures:
            with self.subTest(group=group.name):
                baseline = fit_bilinear(group, manifest)
                table = group.table.copy()
                for partition in ("dev", "confirm"):
                    ids = np.array(manifest[partition])
                    a, b = ids // group.order, ids % group.order
                    # Preserve label coverage, changing only held-out answers.
                    table[a, b] = np.roll(table[a, b], 1)
                self.assertGreater(np.count_nonzero(table != group.table), 0)
                poisoned = replace(group, table=table)
                fitted = fit_bilinear(poisoned, manifest)
                np.testing.assert_array_equal(fitted.coefficients, baseline.coefficients)
                self.assertEqual(fitted.metadata["train_target_sha256"],
                                 baseline.metadata["train_target_sha256"])

    def test_changed_training_labels_change_the_fit(self):
        for group, manifest in self.fixtures:
            with self.subTest(group=group.name):
                baseline = fit_bilinear(group, manifest)
                ids = np.array(manifest["train"])
                a, b = ids // group.order, ids % group.order
                table = group.table.copy()
                table[a, b] = (table[a, b] + 1) % group.order
                changed = fit_bilinear(replace(group, table=table), manifest)
                self.assertGreater(np.linalg.norm(changed.coefficients - baseline.coefficients), .1)
                self.assertNotEqual(changed.metadata["train_target_sha256"],
                                    baseline.metadata["train_target_sha256"])

    def test_fit_does_not_call_the_supplied_algebraic_operator(self):
        group, manifest = self.fixtures[0]
        forbidden = AssertionError("Fitting may not call an algebraic composition oracle")
        with patch.object(FiniteGroup, "compose_coords", side_effect=forbidden), \
                patch.object(FiniteGroup, "multiply", side_effect=forbidden), \
                patch.object(FiniteGroup, "fold", side_effect=forbidden):
            fitted = fit_bilinear(group, manifest)
        self.assertEqual(fitted.metadata["rank"], 4)

    def test_rank_deficiency_fails_closed(self):
        group, manifest = self.fixtures[0]
        collapsed = replace(group, coords=np.tile(group.coords[0], (group.order, 1)))
        with self.assertRaisesRegex(ValueError, "identify"):
            fit_bilinear(collapsed, manifest)

    def test_modified_or_mismatched_manifest_fails_closed(self):
        group, manifest = self.fixtures[0]
        stale_hash = copy.deepcopy(manifest)
        stale_hash["seed"] += 1
        with self.assertRaises(ValueError):
            fit_bilinear(group, stale_hash)
        changed_group = copy.deepcopy(manifest)
        changed_group["family"] = "dihedral"
        changed_group["sha256"] = manifest_hash(changed_group)
        with self.assertRaises(ValueError):
            fit_bilinear(group, changed_group)

    def test_new_codebooks_use_the_same_learned_coefficients(self):
        for family, source, target in (("cyclic", 23, 29), ("cyclic", 23, 31),
                                      ("dihedral", 11, 13)):
            with self.subTest(family=family, target=target):
                group = make_group(family, source)
                fitted = fit_bilinear(group, make_split(group))
                target_group = make_group(family, target)
                result = evaluate_pairs(fitted, target_group,
                                        list(range(target_group.order ** 2)))
                self.assertEqual(result["accuracy"], 1.0)
                self.assertLess(result["max_coordinate_error"], 1e-10)

    def test_wrong_order_control_exposes_dihedral_failures(self):
        group = make_group("dihedral", 11)
        result = evaluate_pairs(ReverseOrderOracle(group), group,
                                list(range(group.order ** 2)))
        # For odd n, D_n has n^2 + 3*n commuting ordered pairs.
        self.assertEqual(result["correct"], 11 ** 2 + 3 * 11)
        self.assertGreater(len(result["first_error_pair_ids"]), 0)


class TestIndependentRecurrenceAudit(unittest.TestCase):
    def test_off_manifold_states_are_propagated_without_snapping(self):
        group = make_group("cyclic", 23)
        manifest = make_split(group)
        fitted = fit_bilinear(group, manifest)
        perturbed = BilinearOperator(1.001 * fitted.coefficients, fitted.family, {})
        episode = make_episode(group, manifest, 0, [1, 2, 3, 4])
        observed = []

        class Recorder:
            def step(self, state, operand):
                observed.append(np.asarray(state).copy())
                return perturbed.step(state, operand)

        result = evaluate_episodes(Recorder(), group, [episode])
        self.assertEqual(len(observed), 4)
        self.assertGreater(np.linalg.norm(observed[1]), 1.0009)
        expected = group.coords[0].copy()
        for index, operand in enumerate(episode["operands"]):
            np.testing.assert_allclose(observed[index], expected, atol=1e-12, rtol=0)
            # Independent evaluation of the recorded coefficient tensor.
            expected = np.einsum("i,j,ijk->k", expected, group.coords[operand],
                                 perturbed.coefficients.reshape(2, 2, 2))
        self.assertAlmostEqual(result["episodes"][0]["max_norm_drift"],
                               1.001 ** 4 - 1, places=11)

    def test_development_trajectories_cannot_expose_confirmation_cells(self):
        group = make_group("cyclic", 23)
        manifest = make_split(group)
        confirm = set(manifest["confirm"])
        dev = set(manifest["dev"])
        generators = [
            (generate_episodes(group, manifest, "dev", lengths=(2, 8), per_length=8), True),
            (generate_unconditioned_episodes(group, manifest, "dev", lengths=(2, 8), per_length=8), False),
            (generate_adversarial_episodes(group, manifest, "dev"), True),
        ]
        for collection, require_dev in generators:
            self.assertGreater(len(collection), 0)
            for episode in collection:
                state = episode["initial"]
                touched = []
                for operand in episode["operands"]:
                    pair = state * group.order + operand
                    self.assertNotIn(pair, confirm)
                    touched.append(pair)
                    state = independent_product(group.family, group.parameter, state, operand)
                self.assertEqual(state, episode["target"])
                if require_dev:
                    self.assertTrue(set(touched) & dev)


if __name__ == "__main__":
    unittest.main()
