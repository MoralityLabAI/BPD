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


def test_packed_tied_model_against_independent_dense_q4(tmp_path):
    from safetensors.numpy import save_file
    from mechinterp.bpd.experiments.dg_sass01.bench import digest
    from mechinterp.bpd.experiments.dg_sass01.checkpoint import open_checkpoint, validate
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import (
        PackedDecoder, PackedMatrix, make_pair, storage_bytes, window,
    )
    g = torch.Generator().manual_seed(92)
    shapes = geometry(width=64, vocab=64, heads=4, kv=2, core_ff=128,
                      shell_ff=64, blocks=3, core_start=1, core_end=2)
    weights = {k: (torch.ones(s) if len(s) == 1 else torch.randn(s, generator=g)*.1).numpy()
               for k, s in shapes.items()}
    path = tmp_path / "tiny.safetensors"
    save_file(weights, str(path))
    with open_checkpoint(path, digest(path)) as reader:
        validate(reader, shapes)
        pw, dw = make_pair(reader, "cpu", chunk=7)
    assert isinstance(pw["embed.weight"], PackedMatrix)
    assert storage_bytes(pw) < storage_bytes(dw)
    for key, value in pw.items():
        if isinstance(value, PackedMatrix):
            torch.testing.assert_close(value.dense(), dw[key], rtol=0, atol=0)
    visits = (0, 1, 1, 2)
    packed = PackedDecoder(pw, heads=4, kv=2, visits=visits)
    ref = TiedDecoder(dw, heads=4, kv=2, visits=visits)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    torch.testing.assert_close(packed.embedding(ids), ref.embedding(ids), rtol=0, atol=0)
    pc, dc = packed.cache(1, 6), ref.cache(1, 6)
    torch.testing.assert_close(packed.forward(ids[:, :3], cache=pc),
                               ref.forward(ids[:, :3], cache=dc), rtol=0, atol=0)
    a, b = window(packed, ids, 3, pc), window(ref, ids, 3, dc)
    for i, (x, y) in enumerate(zip(a, b), start=4):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
        torch.testing.assert_close(x, ref.forward(ids[:, :i]), rtol=2e-5, atol=2e-5)


def test_byte_paired_kernel_interface_with_cpu_oracle():
    import numpy as np
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack, unpack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedDecoder, PackedMatrix
    rng = np.random.default_rng(3)
    p, s = pack(rng.standard_normal((7, 64), dtype=np.float32))
    w = PackedMatrix(torch.from_numpy(p), torch.from_numpy(s))
    seen = []
    def standin(codes, scales, x, out, rows, tile, warps):
        # Emulate the kernel API with a CPU oracle; no Triton compilation here.
        seen.append((rows, tile, warps))
        out.copy_(torch.from_numpy(unpack(codes.numpy(), scales.numpy())) @ x)
    model = PackedDecoder({"embed.weight": w}, heads=4, kv=2, visits=(),
                          kernel=standin)
    x = torch.from_numpy(rng.standard_normal((1, 1, 64), dtype=np.float32))
    out = model.lin(x, w)
    assert out.shape == (1, 1, 7)
    torch.testing.assert_close(out.flatten(), w.dense() @ x.flatten())
    assert seen == [(4, 256, 4)]
    model.lin(x.expand(1, 2, 64), w)
    assert len(seen) == 1
