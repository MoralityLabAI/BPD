"""Small CPU oracle checks for native GPU reference semantics."""
import torch

from mechinterp.bpd.experiments.dg_sass01.checkpoint import geometry
from mechinterp.bpd.experiments.dg_sass01.native_decode import TiedDecoder, compare


def make_model():
    g = torch.Generator().manual_seed(91)
    shapes = geometry(width=32, vocab=64, heads=4, kv=2, core_ff=64,
                      shell_ff=64, blocks=3, core_start=1, core_end=2)
    w = {key: (torch.ones(shape) if len(shape) == 1 else
               torch.randn(shape, generator=g)*.1) for key, shape in shapes.items()}
    return TiedDecoder(w, heads=4, kv=2, visits=(0, 1, 1, 2))


def test_cached_matches_full_at_every_position_and_uses_distinct_kv():
    m = make_model()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    full = m.forward(ids, last_only=False)
    cache = m.cache(1, 6)
    assert cache[1][0].data_ptr() != cache[2][0].data_ptr()
    pre = m.forward(ids[:, :3], cache=cache, last_only=False)
    torch.testing.assert_close(pre, full[:, :3], atol=2e-5, rtol=2e-5)
    for i in range(3, 6):
        got = m.forward(ids[:, i:i+1], start=i, cache=cache)
        torch.testing.assert_close(got, full[:, i:i+1], atol=2e-5, rtol=2e-5)
        assert compare(got, full[:, i:i+1], "fp32")["top1_equal"]
    assert not torch.equal(cache[1][0], cache[2][0])


def test_tied_schedule_is_semantically_significant():
    m = make_model()
    ids = torch.tensor([[3, 2, 1]])
    expected = m.forward(ids)
    one_visit = TiedDecoder(m.w, heads=4, kv=2, visits=(0, 1, 2))
    reordered = TiedDecoder(m.w, heads=4, kv=2, visits=(0, 1, 2, 1))
    assert not torch.allclose(expected, one_visit.forward(ids))
    assert not torch.allclose(expected, reordered.forward(ids))
