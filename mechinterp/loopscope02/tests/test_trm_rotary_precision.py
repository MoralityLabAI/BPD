"""Regression coverage for checkpoint loading with bfloat16 compute."""
import pytest
import torch

from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM


class SmallTRM(PureSudokuTRM):
    def __init__(self):
        super().__init__(hidden_size=32, num_heads=4, l_layers=1,
                         h_cycles=1, l_cycles=1, puzzle_emb_len=4)


def upstream_shaped_state(model):
    prefix = '_orig_mod.model.inner.'
    values = {
        'H_init': model.H_init, 'L_init': model.L_init,
        'embed_tokens.embedding_weight': model.embed_tokens.weight,
        'puzzle_emb.weights': model.puzzle_weight,
        'lm_head.weight': model.lm_head.weight,
        'q_head.weight': model.q_head.weight, 'q_head.bias': model.q_head.bias,
    }
    for i, layer in enumerate(model.layers):
        base = f'L_level.layers.{i}.'
        values.update({base + 'self_attn.qkv_proj.weight': layer.qkv_proj.weight,
                       base + 'self_attn.o_proj.weight': layer.o_proj.weight,
                       base + 'mlp.gate_up_proj.weight': layer.gate_up_proj.weight,
                       base + 'mlp.down_proj.weight': layer.down_proj.weight})
    return {prefix + name: tensor.detach().clone() for name, tensor in values.items()}


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_checkpoint_load_preserves_full_precision_rope(dtype):
    source = SmallTRM()
    # Ensure this check would catch a lossy bfloat16 round trip.
    assert not torch.equal(source.cos, source.cos.to(torch.bfloat16).float())
    loaded = SmallTRM.from_state_dict(upstream_shaped_state(source), dtype=dtype)
    assert loaded.embed_tokens.weight.dtype == dtype
    assert loaded.cos.dtype == loaded.sin.dtype == torch.float32
    torch.testing.assert_close(loaded.cos, source.cos, rtol=0, atol=0)
    torch.testing.assert_close(loaded.sin, source.sin, rtol=0, atol=0)
