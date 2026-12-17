"""Score predictions against the same finite states and action sequences."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterable, Sequence

from v2.finite import FiniteSystem, Readout, Scalar, State, _readout


@dataclass(frozen=True)
class PredictionResidual:
    state: State
    word: tuple[str, ...]
    predicted: Readout
    observed: Readout
    residual: Readout
    squared_error_sum: Scalar

    @property
    def mean_squared_error(self) -> Scalar:
        if isinstance(self.squared_error_sum, (int, Fraction)):
            return Fraction(self.squared_error_sum, len(self.residual))
        return self.squared_error_sum / len(self.residual)


def prediction_residuals(
    system: FiniteSystem,
    predictor: Callable[[State, Sequence[str]], Readout],
    cases: Iterable[tuple[State, Sequence[str]]],
) -> tuple[PredictionResidual, ...]:
    """Evaluate each supplied case with identical concrete intervention words.

    The finite system is the declared oracle. This function measures exact
    table agreement; physical dose matching in a neural model needs its own
    captured intervention measurements and tournament admission checks.
    """
    rows = []
    for state, sequence in cases:
        word = tuple(sequence)
        observed = system.observe(state, word)
        predicted = _readout(predictor(state, word))
        if len(predicted) != len(observed):
            raise ValueError("predicted and observed readout dimensions differ")
        residual = tuple(a - b for a, b in zip(predicted, observed))
        squared = sum(value * value for value in residual)
        _readout((squared,))
        rows.append(PredictionResidual(state, word, predicted, observed, residual, squared))
    return tuple(rows)
