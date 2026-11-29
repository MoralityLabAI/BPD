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


def test_q4_pack_layout_and_zero():
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack, unpack
    w = np.zeros((2, 64), dtype=np.float32)
    w[0, :4] = [7, -7, -1, 1]
    p, s = pack(w)
    assert p[0, 0] == 0x1F
    assert p[0, 1] == 0x97
    assert np.all(p[1] == 0x88)
    assert np.array_equal(unpack(p, s), w)


def test_q4_fixture_oracle_and_shape():
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import (
        fixture, oracle, unpack, verify, SHAPES,
    )
    p, s, x = fixture(17, 128, 2026, chunk=5)
    q, t, z = fixture(17, 128, 2026, chunk=5)
    assert np.array_equal(p, q) and np.array_equal(s, t) and np.array_equal(x, z)
    ref = oracle(p, s, x, chunk=3)
    assert verify(unpack(p, s) @ x, ref) < 2e-5
    assert SHAPES["core_down"] == (2048, 8960)
    with pytest.raises(ValueError):
        verify(ref + 1, ref)


def test_q4_rejects_bad_geometry():
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack, unpack
    with pytest.raises(ValueError):
        pack(np.zeros((2, 63), dtype=np.float32))
    with pytest.raises(ValueError):
        pack(np.full((2, 64), np.inf, dtype=np.float32))
    with pytest.raises(ValueError):
        unpack(np.zeros((2, 32), dtype=np.uint8), np.zeros((2, 2), dtype=np.float16))


def test_aleph_geometry_and_visit_identity():
    from mechinterp.bpd.experiments.dg_sass01.checkpoint import (
        geometry, PARAMETERS, PROJECTION_KEYS, VISITS,
    )
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import SHAPES
    import math
    shapes = geometry()
    assert len(shapes) == 128
    assert sum(math.prod(x) for x in shapes.values()) == PARAMETERS
    assert VISITS == (0, *range(1, 11), *range(1, 11), 11, 12, 13)
    for shape, keys in PROJECTION_KEYS.items():
        assert all(shapes[k] == SHAPES[shape] for k in keys)


def test_checkpoint_digest_schema_and_streaming(tmp_path):
    from mechinterp.bpd.experiments.dg_sass01.checkpoint import (
        open_checkpoint, validate, pack_projection, verified_path,
    )
    from mechinterp.bpd.experiments.dg_sass01.bench import digest
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from safetensors.numpy import save_file
    w = np.random.default_rng(5).standard_normal((7, 64), dtype=np.float32)
    p = tmp_path / "native.safetensors"
    save_file({"w": w}, str(p))
    sha = digest(p)
    with pytest.raises(ValueError):
        verified_path(p, "0"*64)
    with open_checkpoint(p, sha) as reader:
        validate(reader, {"w": (7, 64)})
        with pytest.raises(ValueError):
            validate(reader, {"w": (8, 64)})
        with pytest.raises(ValueError):
            validate(reader, {"z": (7, 64)})
        a, b, x = pack_projection(reader, "w", 1, chunk=3)
    c, d = pack(w)
    assert np.array_equal(a, c) and np.array_equal(b, d)
    assert x.shape == (64,)
