"""Exact finite witnesses for quotient and composition semantics."""

from fractions import Fraction
from itertools import product
import unittest

from v2 import (
    FiniteSystem,
    HorizonQuotients,
    Partition,
    StableQuotient,
    horizon_quotients,
    order_effect,
    prediction_residuals,
    stable_quotient,
)


def delayed_system():
    return FiniteSystem(
        states=("p", "q", "r", "s", "t"),
        actions=("advance",),
        transitions={"advance": {"p": "r", "q": "s", "r": "r", "s": "t", "t": "t"}},
        readouts={"p": (0,), "q": (0,), "r": (0,), "s": (0,), "t": (1,)},
    )


def ring_system():
    return FiniteSystem(
        states=(0, 1, 2), actions=("increment", "double"),
        transitions={"increment": {0: 1, 1: 2, 2: 0}, "double": {0: 0, 1: 2, 2: 1}},
        readouts={0: (0,), 1: (1,), 2: (2,)},
    )


class FiniteQuotientTests(unittest.TestCase):
    def test_delayed_readout_splits_horizon_classes(self):
        chain = horizon_quotients(delayed_system(), 2)
        self.assertTrue(chain.partitions[0].equivalent("p", "q"))
        self.assertTrue(chain.partitions[1].equivalent("p", "q"))
        self.assertFalse(chain.partitions[2].equivalent("p", "q"))
        self.assertEqual(chain.predict("q", ("advance", "advance")), (1,))
        self.assertEqual(chain.predict("p", ("advance", "advance")), (0,))

    def test_finite_horizon_partition_has_no_stationary_transition(self):
        system = delayed_system()
        chain = horizon_quotients(system, 1)
        partition = chain.partitions[1]
        self.assertTrue(partition.equivalent("p", "q"))
        self.assertFalse(partition.equivalent(system.step("p", "advance"), system.step("q", "advance")))
        with self.assertRaisesRegex(ValueError, "well-defined transition"):
            StableQuotient(system, partition)
        destination = chain.transition(1, partition.class_of["p"], "advance")
        self.assertEqual(destination, chain.partitions[0].class_of["r"])
        self.assertEqual(destination, chain.partitions[0].class_of["s"])

    def test_every_word_in_declared_horizon_matches_concrete_system(self):
        system = ring_system()
        chain = horizon_quotients(system, 5)
        for horizon in range(6):
            for length in range(horizon + 1):
                for word in product(system.actions, repeat=length):
                    for state in system.states:
                        self.assertEqual(chain.predict(state, word, horizon=horizon), system.observe(state, word))

    def test_stationary_quotient_preserves_compositions_and_merges_redundant_states(self):
        system = delayed_system()
        quotient = stable_quotient(system)
        self.assertEqual(len(quotient.partition.blocks), 4)
        self.assertTrue(quotient.partition.equivalent("p", "r"))
        for length in range(15):
            word = ("advance",) * length
            for state in system.states:
                self.assertEqual(quotient.predict(state, word), system.observe(state, word))

    def test_current_readout_survives_empty_word(self):
        system = ring_system()
        for predictor in (horizon_quotients(system, 0), stable_quotient(system)):
            for state in system.states:
                self.assertEqual(predictor.predict(state, ()), system.readouts[state])

    def test_order_effect_records_noncommutative_observable_difference(self):
        system = ring_system()
        self.assertEqual(order_effect(system, 0, "increment", "double"), (1,))
        self.assertEqual(order_effect(system, 0, "double", "increment"), (-1,))
        self.assertEqual(order_effect(system, 0, "double", "double"), (0,))

    def test_exact_rational_and_large_integer_observations_stay_distinct(self):
        huge = 10**400
        system = FiniteSystem(
            states=(0, 1), actions=(), transitions={},
            readouts={0: (huge, Fraction(1, 3)), 1: (huge + 1, Fraction(1, 3))},
        )
        quotient = stable_quotient(system)
        self.assertFalse(quotient.partition.equivalent(0, 1))
        self.assertEqual(quotient.predict(1), (huge + 1, Fraction(1, 3)))

    def test_mutating_input_tables_does_not_change_captured_system(self):
        table = {0: 0, 1: 1}
        outputs = {0: (0,), 1: (1,)}
        system = FiniteSystem((0, 1), ("hold",), {"hold": table}, outputs)
        table[0] = 1
        outputs[0] = (99,)
        self.assertEqual(system.observe(0, ("hold",)), (0,))
        with self.assertRaises(TypeError):
            system.transitions["hold"][0] = 1

    def test_invalid_models_and_partitions_are_rejected(self):
        invalid = [
            ((), (), {}, {}),
            ((0, 0), (), {}, {0: (0,)}),
            ((0,), ("a", "a"), {"a": {0: 0}}, {0: (0,)}),
            ((0, 1), ("a",), {"a": {0: 0}}, {0: (0,), 1: (1,)}),
            ((0,), ("a",), {"a": {0: 9}}, {0: (0,)}),
            ((0,), (), {}, {0: (float("nan"),)}),
            ((0, 1), (), {}, {0: (0,), 1: (1, 2)}),
        ]
        for arguments in invalid:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                FiniteSystem(*arguments)
        with self.assertRaises(ValueError):
            Partition(((0,), (0,)))
        with self.assertRaisesRegex(ValueError, "current readout"):
            StableQuotient(ring_system(), Partition(((0, 1, 2),)))
        with self.assertRaisesRegex(ValueError, "horizon zero"):
            HorizonQuotients(ring_system(), ())
        with self.assertRaisesRegex(ValueError, "canonical horizon"):
            HorizonQuotients(ring_system(), (Partition(((0, 1, 2),)),))

    def test_invalid_horizons_actions_states_and_block_indices_are_rejected(self):
        system = delayed_system()
        for bad in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                horizon_quotients(system, bad)
        chain = horizon_quotients(system, 1)
        quotient = stable_quotient(system)
        for call in (
            lambda: chain.predict("p", ("advance", "advance")),
            lambda: chain.predict("p", (), horizon=2),
            lambda: chain.transition(0, 0, "advance"),
            lambda: chain.transition(1, -1, "advance"),
            lambda: quotient.transition(-1, "advance"),
            lambda: quotient.predict("p", ("missing",)),
            lambda: quotient.predict("missing", ()),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_composition_residuals_score_the_identical_cases(self):
        system = delayed_system()
        cases = (("q", ()), ("q", ("advance", "advance")), ("p", ("advance",)))
        exact = prediction_residuals(system, stable_quotient(system).predict, cases)
        self.assertEqual([row.squared_error_sum for row in exact], [0, 0, 0])
        frozen_readout = prediction_residuals(system, lambda state, word: system.readouts[state], cases)
        self.assertEqual([row.mean_squared_error for row in frozen_readout], [0, 1, 0])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            prediction_residuals(system, lambda state, word: (0, 0), cases)
        with self.assertRaisesRegex(ValueError, "finite"):
            prediction_residuals(system, lambda state, word: (float("inf"),), cases)


if __name__ == "__main__":
    unittest.main()
