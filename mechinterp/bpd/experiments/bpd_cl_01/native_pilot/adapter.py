"""Native fixed-loop Inkling adapter for the BPD trainer's clean and masked windows."""
from dataclasses import dataclass
import torch
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask


@dataclass(frozen=True)
class Window:
    pass_index: int
    anchor: torch.Tensor
    anchor_bank: torch.Tensor
    previous: torch.Tensor
    previous_bank: torch.Tensor


class InklingAdapter:
    """Wrap the HF text-only Inkling2LoopForCausalLM, keeping its recurrent block history."""

    def __init__(self, model):
        self.model = model
        self.core = model.model
        cfg = self.core.config
        if (cfg.num_hidden_layers,cfg.loop_layer_index_start,cfg.loop_layer_index_end,cfg.loop_num_passes) != (24,6,18,3):
            raise ValueError("requires the 24-layer, three-pass fixed Inkling text core")

    @staticmethod
    def component_sites(count, layers=(11,17)):
        if count < 1 or not layers or any(i not in range(6,18) for i in layers):
            raise ValueError("expected repeated physical layers and a positive rank")
        return {f"model.layers.{i}.self_attn.q_proj.linear":count for i in layers}

    def _arguments(self, hidden):
        positions = torch.arange(hidden.shape[1],device=hidden.device).unsqueeze(0)
        kwargs = dict(config=self.core.config,inputs_embeds=hidden,attention_mask=None,cache=None,position_ids=positions)
        masks = {"full_attention":create_causal_mask(**kwargs),
                 "sliding_attention":create_sliding_window_causal_mask(**kwargs)}
        return positions, positions[0,:,None]-positions[0,None,:], masks

    def _layers(self, indices, hidden, bank, geometry, previous=None):
        positions, distance, masks = geometry
        for index in indices:
            layer = self.core.layers[index]
            message = () if previous is None else (self.core.message_input(*previous,index-6),)
            updated = layer(hidden,bank,*message,attention_mask=masks[layer.attention_type],
                relative_distance=distance,conv_mask=None,cache=None,position_ids=positions)
            if layer.is_block_boundary:
                bank = torch.cat((bank,hidden.unsqueeze(-2)),dim=-2)
            hidden = updated
        return hidden, bank

    def _initial(self, input_ids):
        token_state = self.core.embed_tokens(input_ids)
        geometry = self._arguments(token_state)
        bank = token_state.new_empty((*token_state.shape[:-1],0,token_state.shape[-1]))
        h, bank = self._layers(range(6),token_state,bank,geometry)
        return Window(0,h,bank,h,bank),geometry

    def _advance(self, window, geometry):
        previous = None
        if window.pass_index:
            k = window.anchor_bank.shape[-2]+1
            previous = (window.previous_bank[...,k:,:],window.previous)
        h,bank = self._layers(range(6,18),window.anchor,window.anchor_bank,geometry,previous)
        return Window(window.pass_index+1,window.anchor,window.anchor_bank,h,bank)

    @torch.no_grad()
    def clean_window(self, batch, offset):
        if offset not in (0,1,2):
            raise ValueError("invalid clean-window offset")
        window,geom = self._initial(batch)
        for _ in range(offset):
            window = self._advance(window,geom)
        return window

    def rollout(self, batch, n_passes, pass_offset=0, init_state=None):
        if not 0 <= pass_offset < pass_offset+n_passes <= 3:
            raise ValueError("window exceeds the three native passes")
        if init_state is None:
            if pass_offset:
                raise ValueError("offset windows require the matching clean recurrent state")
            window,geom = self._initial(batch)
        else:
            if init_state.pass_index != pass_offset:
                raise ValueError("window and target pass offsets differ")
            window,geom = init_state,self._arguments(init_state.anchor)
        readouts,boundaries = {},{}
        for tau in range(pass_offset,pass_offset+n_passes):
            window = self._advance(window,geom)
            # A scientific exit after each pass uses the actual persistent bank.
            # This is outside the contest and never feeds the next pass.
            h, bank = self._layers(range(18,24),window.previous,window.previous_bank,geom)
            x = self.core.final_input(bank,h)[0][:,-1:,:]
            normed = self.core.norm(x).to(h.dtype)
            readouts[tau] = self.model.logit_softcap(self.model.lm_head(normed).float())
            boundaries[tau] = torch.cat((window.previous_bank,window.previous.unsqueeze(-2)),dim=-2).flatten(-2)
        return readouts,boundaries,None,None
