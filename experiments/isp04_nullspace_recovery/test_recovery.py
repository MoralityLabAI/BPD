from fractions import Fraction as F

import numpy as np
import pytest

from experiments.isp04_nullspace_recovery.recovery import (
    exact_minimum_update,
    numerical_update,
    replay_update,
    verify_exact_update,
)


def test_exact_minimum_preserves_old_rows_and_repairs_multiple_outputs():
    old = [[1, 1, 0]]
    new = [[1, 0, 1]]
    residual = [[3, -6]]
    result = exact_minimum_update(old, new, residual, norm_budget=10)
    assert result["delta"] == [["1", "-2"], ["-1", "2"], ["2", "-4"]]
    assert result["minimum_norm_squared"] == "30"
    assert result["certificate"]["accepted"]
    # Every homogeneous null correction raises or leaves the squared norm.
    delta = np.array([[float(F(x)) for x in row] for row in result["delta"]])
    direction = np.array([[-1.0], [1.0], [1.0]])
    for amount in (-10, -1, 0, 2, 8):
        candidate = delta + amount * direction
        assert np.square(candidate).sum() >= 30


def test_exact_inconsistent_protection_is_unreachable():
    result = exact_minimum_update([[1, 0]], [[1, 0]], [[1]], norm_budget=100)
    assert result["status"] == "unreachable"


def test_exact_weak_bridge_and_budget_boundary():
    w = F(1, 2**80)
    result = exact_minimum_update([[1, 0]], [[0, w]], [[1]], norm_budget=2**80)
    assert result["delta"] == [["0"], [str(2**80)]]
    assert result["status"] == "reachable"
    result = exact_minimum_update([[1, 0]], [[0, w]], [[1]], norm_budget=2**80 - 1)
    assert result["status"] == "budget_limited"


def test_redundant_rows_and_zero_rhs():
    result = exact_minimum_update([[1, 0], [2, 0]], [[0, 1], [0, 2]], [[0], [0]], norm_budget=0)
    assert result["delta"] == [["0"], ["0"]]
    assert result["status"] == "reachable"


def test_no_protected_rows():
    result = exact_minimum_update([], [[1, 1]], [[2]], norm_budget=2)
    assert result["delta"] == [["1"], ["1"]]
    proposal = numerical_update(np.zeros((0, 2)), [[1, 1]], [[2]])
    assert np.allclose(proposal.delta, [[1], [1]])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_rescaling_recovers_weak_coordinate_with_physical_cost(dtype):
    old = [[1, 0, 0]]
    new = [[0, 1, 0], [0, 0, 2.0**-80]]
    residual = [[1], [1]]
    raw = numerical_update(old, new, residual, dtype=dtype)
    scaled = numerical_update(old, new, residual, dtype=dtype, rescale=True)
    assert raw.diagnostics["restricted_rank"] == 1
    assert scaled.diagnostics["restricted_rank"] == 2
    assert not scaled.diagnostics["minimum_norm_claim"]
    assert replay_update(old, new, residual, scaled.delta, norm_budget=2.0**81)["accepted"]
    assert not replay_update(old, new, residual, scaled.delta, norm_budget=2.0**79)["accepted"]


def test_fp32_input_rounding_cannot_be_recovered():
    proposal = numerical_update([[1, 0, 0]], [[0, 1, 0], [0, 0, 2.0**-160]], [[1], [1]],
                                dtype="float32", rescale=True)
    assert proposal.diagnostics["input_rounding_lost_nonzeros"] == 1
    assert proposal.diagnostics["restricted_rank"] == 1


def test_rescaled_solution_is_not_claimed_minimum_physical_norm():
    proposal = numerical_update([[1, 0, 0]], [[0, 1, 2]], [[1]], rescale=True)
    oracle = exact_minimum_update([[1, 0, 0]], [[0, 1, 2]], [[1]], norm_budget=1)
    assert np.square(proposal.delta).sum() > float(F(oracle["minimum_norm_squared"]))


def test_numerical_protected_rounding_is_replayed_in_original_units():
    old = [[1, 1, 0]]
    new = [[1, 0, 1]]
    proposal = numerical_update(old, new, [[3]])
    report = replay_update(old, new, [[3]], proposal.delta, norm_budget=3)
    assert report["accepted"]
    wrong = proposal.delta.copy()
    wrong[0, 0] += 0.1
    assert not replay_update(old, new, [[3]], wrong, norm_budget=3)["protected_ok"]


def test_exact_verifier_rejects_forged_candidate():
    assert not verify_exact_update([[1, 0]], [[0, 1]], [[1]], [[1], [1]], norm_budget=10)["accepted"]
    assert not verify_exact_update([[1, 0]], [[0, 1]], [[1]], [[0], [2]], norm_budget=10)["accepted"]


@pytest.mark.parametrize("bad", ["1e1000000000", "NaN", "1_000", True, "1/0"])
def test_bounded_rational_parser(bad):
    with pytest.raises((ValueError, TypeError, ZeroDivisionError)):
        exact_minimum_update([[1, 0]], [[0, bad]], [[1]], norm_budget=1)


def test_nonfinite_and_bad_shapes():
    with pytest.raises(ValueError):
        numerical_update([[1, 0]], np.array([[0, 1j]]), [[1]])
    with pytest.raises(ValueError):
        numerical_update([[1, 0]], [["0", "1"]], [[1]])
    with pytest.raises(ValueError):
        numerical_update([[1, 0]], [[0, np.nan]], [[1]])
    with pytest.raises(ValueError):
        numerical_update([[1, 0]], [[0, 1]], [[1], [2]])
    with pytest.raises(ValueError):
        replay_update([[1, 0]], [[0, 1]], [[1]], [[0], [1]], norm_budget=-1)
