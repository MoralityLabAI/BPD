"""A token lens, written as functions that run inside an NDIF trace.

A lens here takes ``h``, the state entering one layer visit at the read position (a tensor of
shape [hidden]), and returns scores over the vocabulary ([vocabulary]). Everything in these
functions executes on NDIF; only the top ten token ids per visit are sent back.
"""


def layers(model):
    """The decoder layers: 24 of them, of which 6 to 17 run three times per forward pass."""
    return model.model.language_model.layers


def visit_address(config, visit: int) -> tuple[int, int]:
    """Where a layer visit happens: which layer, and which of that layer's runs (0, 1 or 2).

    One token passes through 48 visits, numbered 0 to 47 in the order they run: layers 0-5 once,
    then layers 6-17 three times over, then layers 18-23 once. ``config`` is the model's text
    configuration, which holds those numbers.
    """
    start, end, passes = config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes
    looped = end - start
    if not 0 <= visit < config.num_hidden_layers + looped * (passes - 1):
        raise ValueError(f"there is no layer visit {visit}")
    if visit < start:
        return visit, 0
    if visit < start + looped * passes:
        return start + (visit - start) % looped, (visit - start) // looped
    return visit - looped * (passes - 1), 0


def logit_lens(model, h):
    """The model's own final norm and unembedding, applied early. No trained weights.

    The model also soft-caps its logits, which does not change their order, so it is left out.
    """
    return model.lm_head(model.model.language_model.norm(h))


def coda_lens(model, state, position):
    """Replay the native coda using only the first argument of one visit.

    Challenge traces have one unpadded prompt. Masks and relative positions
    depend only on its length. The continuation owns its bank and uses no KV cache.
    """
    import torch
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    core = model.model.language_model
    config = model.config.text_config
    positions = torch.arange(state.shape[1], device=state.device).unsqueeze(0)
    mask_args = dict(config=config, inputs_embeds=state, attention_mask=None,
                     cache=None, position_ids=positions)
    masks = {"full_attention": create_causal_mask(**mask_args),
             "sliding_attention": create_sliding_window_causal_mask(**mask_args)}
    distances = positions[0, :, None] - positions[0, None, :]
    bank = state.new_empty((*state.shape[:-1], 0, state.shape[-1]))
    for layer_index in range(18, 24):
        layer = core.layers[layer_index]
        updated = layer(state, bank, attention_mask=masks[layer.attention_type],
                        relative_distance=distances, conv_mask=None, cache=None,
                        position_ids=positions)
        if layer.is_block_boundary:
            bank = torch.cat((bank, state.unsqueeze(-2)), dim=-2)
        state = updated
    head_input = core.final_input(bank, state)[0][0, position].to(state.dtype)
    return logit_lens(model, head_input)


def singleton_coda(model, residual):
    """Rebuild the coda on one BF16 vector, with position 0 and an empty bank."""
    return coda_lens(model, residual.bfloat16()[None, None, :], 0)
