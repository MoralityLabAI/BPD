"""Verify the two expert encodings and row ordering on a tiny local fixture."""

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("transformers.models.inkling2_loop")
from stream_inky import PackedReader, Streamed, M


def test_packed_bytes(tmp_path):
    data = {"scale": torch.tensor([.5, 1., 1.5]).to(torch.float8_e4m3fn),
            "den": torch.tensor([256.]), "codes": torch.arange(32).byte().reshape(8, 4)}
    path = tmp_path / "tiny.safetensors"
    save_file(data, path)
    reader = PackedReader(path)
    for key, expected in data.items():
        got = reader.get_tensor(key)
        assert got.shape == expected.shape and got.dtype == expected.dtype
        assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
    reader.f.close()


def test_routing_order():
    torch.manual_seed(137)
    cfg = M.Inkling2LoopTextConfig()
    cfg.n_routed_experts = 4
    cfg.hidden_size = 6
    cfg.moe_intermediate_size = 8
    original = M.Inkling2LoopExperts(cfg)
    stream = Streamed(cfg)
    stream.idx = 4
    with torch.no_grad():
        original.gate_up_proj.normal_()
        original.down_proj.normal_()
    interleaved = original.gate_up_proj.view(4, 2, 8, 6).transpose(1, 2).reshape(4, 16, 6)
    stream.unpack = {"w13": interleaved, "w2": original.down_proj}.__getitem__
    x = torch.randn(5, 6)
    indices = torch.tensor([[0, 1], [2, 0], [0, 3], [1, 3], [3, 2]])
    weights = torch.softmax(torch.randn(5, 2), dim=-1)
    torch.testing.assert_close(stream(x, indices, weights), original(x, indices, weights),
                               rtol=1e-5, atol=1e-5)
