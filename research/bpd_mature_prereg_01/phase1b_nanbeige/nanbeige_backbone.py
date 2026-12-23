"""Self-contained native BF16 tied Nanbeige4.3-3B backbone with exact loop-visit hooks.

Matches `modeling_nanbeige.py` in `nanbeige43-3b-bf16` exactly:
  - `head_dim = 128`, `num_attention_heads = 48`, `num_key_value_heads = 8`, `hidden_size = 3072`, `intermediate_size = 10752`
  - `num_hidden_layers = 22`, `num_loops = 2` (44 logical visits; physical weights shared across loops)
  - `skip_loop_final_norm = False` -> `self.norm(hidden_states)` applied at the END of every loop pass
  - `tie_word_embeddings = False` -> separate `embed_tokens` and `lm_head`
  - Standard HF `rotate_half` RoPE (`rope_theta = 120_000_000`), `rms_norm_eps = 1e-5`
  - FUSE is NOT enabled or claimed here (kept separate per Phase 1b amendment).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

NANBEIGE_BF16_DIR = Path(r"D:\models\nan-theta02\nanbeige43-3b-bf16")


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_hf(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # cos, sin: (1, 1, S, head_dim)
    return (q * cos + _rotate_half(q) * sin), (k * cos + _rotate_half(k) * sin)


def all_visits(num_layers: int, num_loops: int = 2) -> list[tuple[int, int]]:
    return [(layer_idx, loop_idx + 1) for loop_idx in range(num_loops) for layer_idx in range(num_layers)]


class FP32MasterLoRA(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.empty((rank, in_dim), dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros((out_dim, rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = float(alpha) / float(rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale).to(x.dtype)


class NanbeigeLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        ff_dim: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.kv_groups = n_heads // n_kv_heads
        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        self.input_layernorm = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.post_attention_layernorm = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.q_proj = nn.Parameter(torch.randn(q_dim, dim, dtype=dtype) * (dim**-0.5))
        self.k_proj = nn.Parameter(torch.randn(kv_dim, dim, dtype=dtype) * (dim**-0.5))
        self.v_proj = nn.Parameter(torch.randn(kv_dim, dim, dtype=dtype) * (dim**-0.5))
        self.o_proj = nn.Parameter(torch.randn(dim, q_dim, dtype=dtype) * (q_dim**-0.5))
        self.gate_proj = nn.Parameter(torch.randn(ff_dim, dim, dtype=dtype) * (dim**-0.5))
        self.up_proj = nn.Parameter(torch.randn(ff_dim, dim, dtype=dtype) * (dim**-0.5))
        self.down_proj = nn.Parameter(torch.randn(dim, ff_dim, dtype=dtype) * (ff_dim**-0.5))

    def _lin(self, x: torch.Tensor, w: torch.Tensor, lora: FP32MasterLoRA | None) -> torch.Tensor:
        y = F.linear(x, w)
        return y + lora(x) if lora is not None else y

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        loras: Mapping[str, FP32MasterLoRA] | None = None,
        eps: float = 1e-5,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        h = _rms_norm(x, self.input_layernorm, eps)
        q = self._lin(h, self.q_proj, loras.get("q") if loras else None).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self._lin(h, self.k_proj, loras.get("k") if loras else None).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self._lin(h, self.v_proj, loras.get("v") if loras else None).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope_hf(q, k, cos, sin)
        ay = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(self.kv_groups, dim=1),
            v.repeat_interleave(self.kv_groups, dim=1),
            is_causal=True,
        )
        o_in = ay.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim)
        x = x + self._lin(o_in, self.o_proj, loras.get("o") if loras else None)
        h2 = _rms_norm(x, self.post_attention_layernorm, eps)
        g = self._lin(h2, self.gate_proj, loras.get("gate") if loras else None)
        u = self._lin(h2, self.up_proj, loras.get("up") if loras else None)
        return x + self._lin(F.silu(g) * u, self.down_proj, loras.get("down") if loras else None)


class ReadOnlyVisitObserver:
    """Strictly detached read-only observer (writes_enabled=False, in_decision_path=False)."""

    writes_enabled: bool = False
    in_decision_path: bool = False

    def __init__(self, num_layers: int) -> None:
        self.num_layers = num_layers
        self.last_token_vecs: dict[tuple[int, int], torch.Tensor] = {}

    def begin(self) -> None:
        self.last_token_vecs.clear()

    def observe(self, layer_idx: int, visit: int, hidden: torch.Tensor, pos: int) -> None:
        with torch.no_grad():
            self.last_token_vecs[(layer_idx, visit)] = hidden[0, pos, :].detach().float().cpu()

    def trace_features(self) -> list[float]:
        feats: list[float] = []
        for idx in range(self.num_layers):
            v1 = self.last_token_vecs.get((idx, 1))
            v2 = self.last_token_vecs.get((idx, 2))
            if v1 is not None and v2 is not None:
                n1 = float(v1.norm().item())
                n2 = float(v2.norm().item())
                cos = float(F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()) if n1 > 0 and n2 > 0 else 0.0
                feats.extend((n1, n2, cos))
        return feats


class VisitAuxHead(nn.Module):
    """Detachable FP32 visit-local classifier — ALWAYS discarded at evaluation."""

    def __init__(self, dim: int, num_classes: int = 4) -> None:
        super().__init__()
        self.norm_w = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.proj = nn.Linear(dim, num_classes, bias=True, dtype=torch.float32)

    def forward(self, h_tok: torch.Tensor) -> torch.Tensor:
        return self.proj(_rms_norm(h_tok.float(), self.norm_w, eps=1e-5))


class TiedNanbeigeModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 166144,
        dim: int = 3072,
        num_layers: int = 22,
        num_loops: int = 2,
        n_heads: int = 48,
        n_kv_heads: int = 8,
        head_dim: int = 128,
        ff_dim: int = 10752,
        max_seq_len: int = 512,
        rope_theta: float = 120_000_000.0,
        rms_norm_eps: float = 1e-5,
        skip_loop_final_norm: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        adapter_rank: int | None = 8,
        adapter_alpha: float = 16.0,
        device: torch.device | str = "cpu",
        grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.dim = dim
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.num_loops = num_loops
        self.head_dim = head_dim
        self.rms_norm_eps = rms_norm_eps
        self.skip_loop_final_norm = bool(skip_loop_final_norm)
        self.grad_checkpoint = bool(grad_checkpoint)

        self.embed_tokens = nn.Parameter(torch.randn(vocab_size, dim, dtype=dtype, device=dev) * (dim**-0.5))
        self.norm = nn.Parameter(torch.ones(dim, dtype=dtype, device=dev))
        self.lm_head = nn.Parameter(torch.randn(vocab_size, dim, dtype=dtype, device=dev) * (dim**-0.5))
        self.layers = nn.ModuleList([
            NanbeigeLayer(dim, n_heads, n_kv_heads, head_dim, ff_dim, dtype=dtype).to(dev)
            for _ in range(num_layers)
        ])

        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=dev) / head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32, device=dev)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_table", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_table", emb.sin().to(dtype), persistent=False)

        self.loras: nn.ModuleDict | None = None
        if adapter_rank is not None:
            for p in self.parameters():
                p.requires_grad_(False)
            self.loras = nn.ModuleDict()
            q_dim = n_heads * head_dim
            kv_dim = n_kv_heads * head_dim
            for idx in range(num_layers):
                for pk, (in_d, out_d) in (
                    ("q", (dim, q_dim)),
                    ("k", (dim, kv_dim)),
                    ("v", (dim, kv_dim)),
                    ("o", (q_dim, dim)),
                    ("gate", (dim, ff_dim)),
                    ("up", (dim, ff_dim)),
                    ("down", (ff_dim, dim)),
                ):
                    self.loras[f"l{idx}_{pk}"] = FP32MasterLoRA(in_d, out_d, rank=adapter_rank, alpha=adapter_alpha).to(dev)

    def _layer_loras(self, layer_idx: int) -> dict[str, FP32MasterLoRA] | None:
        if self.loras is None:
            return None
        return {pk: self.loras[f"l{layer_idx}_{pk}"] for pk in ("q", "k", "v", "o", "gate", "up", "down")}  # type: ignore[misc]

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        *,
        num_loops: int | None = None,
        observer: ReadOnlyVisitObserver | None = None,
        capture_sites: Sequence[tuple[int, int]] | None = None,
        capture_pos: int | None = None,
        keep_grad_on_captures: bool = False,
        last_n_logits: int | None = None,
    ) -> tuple[torch.Tensor, dict[tuple[int, int], torch.Tensor]]:
        loops = self.num_loops if num_loops is None else int(num_loops)
        b, s = input_ids.shape
        cos = self.cos_table[:s].unsqueeze(0).unsqueeze(0).expand(b, 1, s, self.head_dim)
        sin = self.sin_table[:s].unsqueeze(0).unsqueeze(0).expand(b, 1, s, self.head_dim)
        x = F.embedding(input_ids, self.embed_tokens)
        if observer is not None:
            observer.begin()
        want = set(capture_sites or ())
        captured: dict[tuple[int, int], torch.Tensor] = {}

        for loop_idx in range(loops):
            visit = loop_idx + 1
            for layer_idx, layer in enumerate(self.layers):
                ll = self._layer_loras(layer_idx)
                if self.grad_checkpoint and x.requires_grad:
                    x = torch.utils.checkpoint.checkpoint(
                        lambda inp, _l=layer, _ll=ll: _l(inp, cos, sin, loras=_ll, eps=self.rms_norm_eps),
                        x,
                        use_reentrant=False,
                    )
                else:
                    x = layer(x, cos, sin, loras=ll, eps=self.rms_norm_eps)
                if observer is not None and capture_pos is not None:
                    observer.observe(layer_idx, visit, x, int(capture_pos))
                if (layer_idx, visit) in want and capture_pos is not None:
                    h_sel = x[:, int(capture_pos), :]
                    captured[(layer_idx, visit)] = h_sel if keep_grad_on_captures else h_sel.detach().float().clone()
            if not self.skip_loop_final_norm:
                x = _rms_norm(x, self.norm, self.rms_norm_eps)
        if self.skip_loop_final_norm:
            x = _rms_norm(x, self.norm, self.rms_norm_eps)

        h_out = x[:, -last_n_logits:, :] if last_n_logits is not None else x
        logits = F.linear(h_out, self.lm_head)
        return logits, captured

    def trainable_state(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state(self, state: Mapping[str, torch.Tensor]) -> None:
        named = dict(self.named_parameters())
        with torch.no_grad():
            for k, v in state.items():
                named[k].copy_(v.to(device=named[k].device, dtype=named[k].dtype))


def load_real_nanbeige_bf16(
    *,
    model_dir: Path = NANBEIGE_BF16_DIR,
    adapter_rank: int = 8,
    adapter_alpha: float = 16.0,
    max_seq_len: int = 384,
    device: str = "cuda:0",
    grad_checkpoint: bool = True,
) -> TiedNanbeigeModel:
    from safetensors import safe_open

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    model = TiedNanbeigeModel(
        vocab_size=int(cfg["vocab_size"]),
        dim=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_hidden_layers"]),
        num_loops=int(cfg["num_loops"]),
        n_heads=int(cfg["num_attention_heads"]),
        n_kv_heads=int(cfg["num_key_value_heads"]),
        head_dim=int(cfg["head_dim"]),
        ff_dim=int(cfg["intermediate_size"]),
        max_seq_len=max_seq_len,
        rope_theta=float(cfg["rope_theta"]),
        rms_norm_eps=float(cfg["rms_norm_eps"]),
        skip_loop_final_norm=bool(cfg.get("skip_loop_final_norm", False)),
        dtype=torch.bfloat16,
        adapter_rank=adapter_rank,
        adapter_alpha=adapter_alpha,
        device="cpu",
        grad_checkpoint=grad_checkpoint,
    )
    shard_handles = {
        fname: safe_open(str(model_dir / fname), framework="pt", device="cpu")
        for fname in sorted(set(index.values()))
    }

    def get_t(key: str) -> torch.Tensor:
        return shard_handles[index[key]].get_tensor(key)

    with torch.no_grad():
        model.embed_tokens.copy_(get_t("model.embed_tokens.weight"))
        model.norm.copy_(get_t("model.norm.weight"))
        model.lm_head.copy_(get_t("lm_head.weight"))
        for i, layer in enumerate(model.layers):
            prefix = f"model.layers.{i}"
            layer.input_layernorm.copy_(get_t(f"{prefix}.input_layernorm.weight"))
            layer.post_attention_layernorm.copy_(get_t(f"{prefix}.post_attention_layernorm.weight"))
            layer.q_proj.copy_(get_t(f"{prefix}.self_attn.q_proj.weight"))
            layer.k_proj.copy_(get_t(f"{prefix}.self_attn.k_proj.weight"))
            layer.v_proj.copy_(get_t(f"{prefix}.self_attn.v_proj.weight"))
            layer.o_proj.copy_(get_t(f"{prefix}.self_attn.o_proj.weight"))
            layer.gate_proj.copy_(get_t(f"{prefix}.mlp.gate_proj.weight"))
            layer.up_proj.copy_(get_t(f"{prefix}.mlp.up_proj.weight"))
            layer.down_proj.copy_(get_t(f"{prefix}.mlp.down_proj.weight"))
    del shard_handles
    return model.to(device=device)
