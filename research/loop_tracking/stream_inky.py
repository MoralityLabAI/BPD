"""Local text-only Inkling runner, with per-layer streaming on 16 GB cards."""
import hashlib
import os
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
import json
from transformers import AutoModelForMultimodalLM, AutoTokenizer, logging
from transformers.core_model_loading import Inkling2LoopDequantizeExperts
from transformers.models.inkling2_loop import modeling_inkling2_loop as M

SHARD = "model-00001-of-00001.safetensors"
PINS = {SHARD: "0e83420a00914a611f9d9964e6bfbb1eebf3e3c8aa407af9573540321fa106dd",
        "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
        "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"}


class PackedReader:
    """Read pinned packed tensors into owned buffers without Windows storage views."""
    types = {"F32": torch.float32, "U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn}

    def __init__(self, path):
        self.f = path.open("rb")
        size = int.from_bytes(self.f.read(8), "little")
        self.header = json.loads(self.f.read(size))
        self.offset = self.f.tell()

    def get_tensor(self, key):
        entry = self.header[key]
        a, b = entry["data_offsets"]
        buf = torch.empty(b-a, dtype=torch.uint8)
        self.f.seek(self.offset+a)
        if self.f.readinto(buf.numpy()) != b-a:
            raise EOFError(key)
        return buf.view(self.types[entry["dtype"]]).reshape(entry["shape"])


class Streamed(nn.Module):
    """Defer unpacking until routing. Keep HF's gate/up interleaving on disk."""

    def __init__(self, config):
        super().__init__()
        self.act_fn = M.Inkling2LoopSoftcappedSwiGLU(config)
        self.num_experts = config.n_routed_experts

    def unpack(self, projection):
        prefix = f"model.llm.layers.{self.idx}.mlp.experts.{projection}_weight"
        keys = [prefix + suffix for suffix in ("", "_scale", "_amax", "_outer_scale_denominator")]
        src = {key: self.file.get_tensor(key).cuda() for key in keys[:4 if self.idx < 20 else 2]}
        return Inkling2LoopDequantizeExperts().convert(src, keys, ["dense"])["dense"]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        w13 = self.unpack("w13")
        w2 = self.unpack("w2")
        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        # Preserve HF expert order and the within-expert slot/token order.
        flat = top_k_index.T.flatten()
        order = flat.argsort(stable=True)
        counts = flat.bincount(minlength=self.num_experts).tolist()
        assert len(counts) == self.num_experts
        for expert, rows in enumerate(order.split(counts)):
            if rows.numel():
                pos, tok = rows // len(out), rows % len(out)
                pair = F.linear(hidden_states[tok], w13[expert])
                acts = self.act_fn(pair[:, ::2], pair[:, 1::2])
                term = F.linear(acts, w2[expert]) * top_k_weights[tok, pos, None]
                out.index_add_(0, tok, term.float())
        if self.idx in (0, 17, 23):
            print("layer", self.idx, "peak MiB", torch.cuda.max_memory_allocated() >> 20,
                  "time", round(time.monotonic(), 1))
        return out.to(hidden_states.dtype)


def load():
    assert os.environ.get("VRAMORAMA_LEASE") and os.environ.get("HF_HUB_OFFLINE") == "1"
    torch.cuda.set_per_process_memory_fraction(0.66)
    Inkling2LoopDequantizeExperts.EXPERTS_PER_CHUNK = 4
    home = Path(os.environ["INKLING_LOCAL"])
    for name, expected in PINS.items():
        with (home / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected, name
    print("verified local Inkling pins")
    base = M.Inkling2LoopPreTrainedModel
    original = base._init_weights

    def init(self, module):
        if not isinstance(module, Streamed):
            original(self, module)

    logging.set_verbosity_error()
    with patch.object(M, "Inkling2LoopExperts", Streamed), patch.object(base, "_init_weights", init):
        model, info = AutoModelForMultimodalLM.from_pretrained(
            home, dtype=torch.bfloat16, device_map="cuda", local_files_only=True, output_loading_info=True)
    for k, entries in info.items():
        if k == "unexpected_keys":
            entries = [s for s in entries if ".mlp.experts." not in s]
        if entries:
            raise ValueError((k, str(entries)[:350]))
    file = PackedReader(home / SHARD)
    layers = model.model.language_model.layers
    assert len(layers) == 24
    for idx, layer in enumerate(layers):
        layer.mlp.experts.idx = idx
        layer.mlp.experts.file = file
    return model.eval(), AutoTokenizer.from_pretrained(home, local_files_only=True)


@torch.inference_mode()
def smoke():
    model, tokenizer = load()
    proj = model.model.language_model.layers[17].self_attn.o_proj.linear
    calls = []
    proj.register_forward_hook(lambda mod, x, y: calls.append((mod.weight.data_ptr(), x[0].shape, y.shape)))
    ids = tokenizer(["State A.", "State B."], return_tensors="pt").input_ids.cuda()
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
    print("smoke", calls, logits.shape, logits.max().item())
    assert len(calls) == 3 and len(set(calls)) == 1 and logits.isfinite().all()


if __name__ == "__main__":
    smoke()
