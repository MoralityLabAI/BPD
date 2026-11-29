"""CPU-only contract checks; no external binary, model or GPU."""
import numpy as np
import pytest

from mechinterp.bpd.experiments.dg_sass01.bench import (
    checked_cubin, fixture, oracle, relative_effect, summarize, verify,
)


def test_exact_and_reproducible():
    a, x = fixture(71, n=32)
    b, z = fixture(71, n=32)
    assert np.array_equal(a, b) and np.array_equal(x, z)
    assert verify(a @ x, oracle(a, x), True) == 0


def test_verifier_rejects_wrong_nonfinite_and_shape():
    ref = np.array([1., 2.])
    for bad in ([1., 3.], [1., np.nan], [1.]):
        with pytest.raises(ValueError):
            verify(bad, ref, True)
    assert verify([1., 2.0001], ref, False) < .001


def test_no_unpinned_binary(tmp_path):
    p = tmp_path / "test.cubin"
    p.write_bytes(b"not a reviewed binary")
    with pytest.raises(ValueError, match="SHA-256"):
        checked_cubin(p)


def test_timing_and_effect():
    assert summarize([4, 1, 3, 2, 5]) == {
        "n": 5, "min_us": 1, "median_us": 3, "p95_us": 5}
    assert relative_effect(10, 8) == .2
    assert relative_effect(8, 10) == -.2
    for rows in ([], [0], [float("nan")]):
        with pytest.raises(ValueError):
            summarize(rows)
