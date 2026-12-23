"""Self-contained tied 14->24 Aleph backbone with decoupled observer, aux head, and optional FUSE.

Preserves exact architectural parity with Aleph-A-1B s104 native BF16 (`P_1 (A_5 B_5)^r Y_2 D_1`):
  - `TiedAlephModel` works identically at tiny CPU test dims AND full 999.4M BF16 dims.
  - `ReadOnlyVisitObserver`: strictly detached read-only trace collector (writes_enabled=False,
    in_decision_path=False, exact 0.00e+00 forward invariance).
  - `VisitAuxHead`: detachable FP32 visit-local classifier strictly discarded at eval.
  - `FuseCastCache`: optional cast-reuse cache, DEFAULT OFF (`enabled=False`), tested separately.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

ALEPH_BASE_BF16 = Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_native_bf16.safetensors")
ALEPH_TOKENIZER_DIR = Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_llama24_hf")
ALEPH_SCHEDULE_R2: tuple[int, ...] = (0,) + tuple(range(1, 11)) * 2 + (11, 12, 13)


def make_aleph_schedule(recurrence_r: int = 2) -> tuple[int, ...]:
    if not 1 <= recurrence_r <= 8:
        raise ValueError(f"recurrence_r out of range 1..8: {recurrence_r}")
    return (0,) + tuple(range(1, 11)) * int(recurrence_r) + (11, 12, 13)


def schedule_visit_list(recurrence_r: int = 2) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    vc: dict[int, int] = {}
    for blk in make_aleph_schedule(recurrence_r):
        v = vc.get(blk, 0) + 1
        vc[blk] = v
        out.append((blk, v))
    return out


def core_visits(recurrence_r: int = 2) -> list[tuple[int, int]]:
    return [(b, v) for b, v in schedule_visit_list(recurrence_r) if 1 <= b <= 10]


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()).to(x.dtype)


def _apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class FuseCastCache:
    """Optional cast-reuse cache (DEFAULT OFF; execution optimization only)."""

    def __init__(self, *, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self.hits = 0
        self.misses = 0
        self._cache: dict[tuple[int, torch.dtype], torch.Tensor] = {}

    def linear(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if not self.enabled or w.dtype == x.dtype:
            return F.linear(x, w.to(x.dtype) if w.dtype != x.dtype else w)
        key = (w.data_ptr(), x.dtype)
        wc = self._cache.get(key)
        if wc is None:
            wc = w.to(x.dtype)
            self._cache[key] = wc
            self.misses += 1
        else:
            self.hits += 1
        return F.linear(x, wc)

    def clear(self) -> None:
        self._cache.clear()


class FP32MasterLoRA(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.empty((rank, in_dim), dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros((out_dim, rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = float(alpha) / float(rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale).to(x.dtype)


class TiedAlephBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, ff_dim: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.kv_groups = n_heads // n_kv_heads
        self.n1 = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.n2 = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.q = nn.Parameter(torch.randn(dim, dim, dtype=dtype) * (dim**-0.5))
        self.kp = nn.Parameter(torch.randn(n_kv_heads * self.head_dim, dim, dtype=dtype) * (dim**-0.5))
        self.v = nn.Parameter(torch.randn(n_kv_heads * self.head_dim, dim, dtype=dtype) * (dim**-0.5))
        self.o = nn.Parameter(torch.randn(dim, dim, dtype=dtype) * (dim**-0.5))
        self.gate = nn.Parameter(torch.randn(ff_dim, dim, dtype=dtype) * (dim**-0.5))
        self.up = nn.Parameter(torch.randn(ff_dim, dim, dtype=dtype) * (dim**-0.5))
        self.down = nn.Parameter(torch.randn(dim, ff_dim, dtype=dtype) * (ff_dim**-0.5))

    def _lin(self, x: torch.Tensor, w: torch.Tensor, fuse_cache: FuseCastCache | None, lora: FP32MasterLoRA | None) -> torch.Tensor:
        y = fuse_cache.linear(x, w) if fuse_cache is not None else F.linear(x, w)
        return y + lora(x) if lora is not None else y

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        fuse_cache: FuseCastCache | None = None,
        slot_loras: Mapping[str, FP32MasterLoRA] | None = None,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        b, s, d = x.shape
        h = _rms_norm(x, self.n1, eps)
        q = self._lin(h, self.q, fuse_cache, slot_loras.get("q") if slot_loras else None).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self._lin(h, self.kp, fuse_cache, slot_loras.get("kp") if slot_loras else None).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self._lin(h, self.v, fuse_cache, slot_loras.get("v") if slot_loras else None).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_interleaved(q, cos, sin)
        k = _apply_rope_interleaved(k, cos, sin)
        ay = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(self.kv_groups, dim=1),
            v.repeat_interleave(self.kv_groups, dim=1),
            is_causal=True,
        )
        o_in = ay.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self._lin(o_in, self.o, fuse_cache, slot_loras.get("o") if slot_loras else None)
        h2 = _rms_norm(x, self.n2, eps)
        g = self._lin(h2, self.gate, fuse_cache, slot_loras.get("gate") if slot_loras else None)
        u = self._lin(h2, self.up, fuse_cache, slot_loras.get("up") if slot_loras else None)
        return x + self._lin(F.silu(g) * u, self.down, fuse_cache, slot_loras.get("down") if slot_loras else None)


class ReadOnlyVisitObserver:
    """Strictly read-only observer (writes_enabled=False, in_decision_path=False)."""

    writes_enabled: bool = False
    in_decision_path: bool = False

    def __init__(self) -> None:
        self.records: dict[tuple[int, int], list[float]] = {}
        self.last_token_vecs: dict[tuple[int, int], torch.Tensor] = {}

    def begin(self) -> None:
        self.last_token_vecs.clear()

    def observe(self, blk: int, visit: int, hidden: torch.Tensor, pos: int) -> None:
        with torch.no_grad():
            vec = hidden[0, pos, :].detach().float().cpu()
            self.last_token_vecs[(blk, visit)] = vec
            self.records.setdefault((blk, visit), []).append(float(vec.norm().item()))

    def trace_features(self) -> list[float]:
        """Compact per-core-visit norms + visit-1/visit-2 cosines for post-hoc calibration only."""
        feats: list[float] = []
        for b in range(1, 11):
            v1 = self.last_token_vecs.get((b, 1))
            v2 = self.last_token_vecs.get((b, 2))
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
        return self.proj(_rms_norm(h_tok.float(), self.norm_w, eps=1e-6))


class TiedAlephModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 256,
        dim: int = 64,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        shell_ff: int = 128,
        core_ff: int = 160,
        max_seq_len: int = 512,
        rope_theta: float = 1_000_000.0,
        dtype: torch.dtype = torch.float32,
        adapter_rank: int | None = 8,
        adapter_alpha: float = 16.0,
        device: torch.device | str = "cpu",
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.dim = dim
        self.vocab_size = vocab_size
        self.head_dim = dim // n_heads
        self.grad_checkpoint = bool(grad_checkpoint)
        self.adapter_rank = adapter_rank
        self.norm_eps = 1e-6

        self.embed = nn.Parameter(torch.randn(vocab_size, dim, dtype=dtype, device=dev) * (dim**-0.5))
        self.norm = nn.Parameter(torch.ones(dim, dtype=dtype, device=dev))
        self.blocks = nn.ModuleList([
            TiedAlephBlock(dim, n_heads, n_kv_heads, core_ff if 1 <= i <= 10 else shell_ff, dtype=dtype).to(dev)
            for i in range(14)
        ])

        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=dev) / self.head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32, device=dev)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_table", freqs.cos().to(dtype), persistent=False)
        self.register_buffer("sin_table", freqs.sin().to(dtype), persistent=False)

        self.loras: nn.ModuleDict | None = None
        if adapter_rank is not None:
            for p in self.parameters():
                p.requires_grad_(False)
            self.loras = nn.ModuleDict()
            for blk_idx in range(14):
                blk = self.blocks[blk_idx]
                ff = blk.gate.shape[0]
                kv_d = blk.kp.shape[0]
                # Shared physical-block FP32 LoRA (matches weight-tied physical blocks across visits)
                for pk, (in_d, out_d) in (
                    ("q", (dim, dim)),
                    ("kp", (dim, kv_d)),
                    ("v", (dim, kv_d)),
                    ("o", (dim, dim)),
                    ("gate", (dim, ff)),
                    ("up", (dim, ff)),
                    ("down", (ff, dim)),
                ):
                    self.loras[f"b{blk_idx}_{pk}"] = FP32MasterLoRA(in_d, out_d, rank=adapter_rank, alpha=adapter_alpha).to(dev)

    def _block_loras(self, blk_idx: int) -> dict[str, FP32MasterLoRA] | None:
        if self.loras is None:
            return None
        return {pk: self.loras[f"b{blk_idx}_{pk}"] for pk in ("q", "kp", "v", "o", "gate", "up", "down")}  # type: ignore[misc]

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        *,
        recurrence_r: int = 2,
        observer: ReadOnlyVisitObserver | None = None,
        fuse_cache: FuseCastCache | None = None,
        capture_sites: Sequence[tuple[int, int]] | None = None,
        capture_pos: int | None = None,
        keep_grad_on_captures: bool = False,
    ) -> tuple[torch.Tensor, dict[tuple[int, int], torch.Tensor]]:
        sched = make_aleph_schedule(recurrence_r)
        b, s = input_ids.shape
        pos_ids = torch.arange(s, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(b, -1)
        cos = self.cos_table[pos_ids].unsqueeze(1)
        sin = self.sin_table[pos_ids].unsqueeze(1)
        x = F.embedding(input_ids, self.embed)
        if observer is not None:
            observer.begin()
        want = set(capture_sites or ())
        captured: dict[tuple[int, int], torch.Tensor] = {}
        vc: dict[int, int] = {}
        for blk_idx in sched:
            blk = self.blocks[blk_idx]
            sl = self._block_loras(blk_idx)
            if self.grad_checkpoint and x.requires_grad:
                x = torch.utils.checkpoint.checkpoint(
                    lambda inp, _blk=blk, _sl=sl: _blk(inp, cos, sin, fuse_cache=fuse_cache, slot_loras=_sl, eps=self.norm_eps),
                    x,
                    use_reentrant=False,
                )
            else:
                x = blk(x, cos, sin, fuse_cache=fuse_cache, slot_loras=sl, eps=self.norm_eps)
            vis = vc.get(blk_idx, 0) + 1
            vc[blk_idx] = vis
            if observer is not None and capture_pos is not None:
                observer.observe(blk_idx, vis, x, int(capture_pos))
            if (blk_idx, vis) in want and capture_pos is not None:
                h_sel = x[:, int(capture_pos), :]
                captured[(blk_idx, vis)] = h_sel if keep_grad_on_captures else h_sel.detach().float().clone()
        h = _rms_norm(x, self.norm, self.norm_eps)
        logits = fuse_cache.linear(h, self.embed) if fuse_cache is not None else F.linear(h, self.embed)
        return logits, captured

    def trainable_state(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state(self, state: Mapping[str, torch.Tensor]) -> None:
        named = dict(self.named_parameters())
        with torch.no_grad():
            for k, v in state.items():
                named[k].copy_(v.to(device=named[k].device, dtype=named[k].dtype))


def load_real_aleph_bf16(
    *,
    ckpt_path: Path = ALEPH_BASE_BF16,
    adapter_rank: int = 8,
    adapter_alpha: float = 16.0,
    max_seq_len: int = 384,
    device: str = "cuda:0",
    grad_checkpoint: bool = True,
) -> TiedAlephModel:
    from safetensors.torch import load_file

    sd = load_file(str(ckpt_path), device="cpu")
    model = TiedAlephModel(
        vocab_size=49152,
        dim=2048,
        n_heads=16,
        n_kv_heads=4,
        shell_ff=8192,
        core_ff=8960,
        max_seq_len=max_seq_len,
        rope_theta=1_000_000.0,
        dtype=torch.bfloat16,
        adapter_rank=adapter_rank,
        adapter_alpha=adapter_alpha,
        device="cpu",
        grad_checkpoint=grad_checkpoint,
    )
    with torch.no_grad():
        model.embed.copy_(sd["embed.weight"])
        model.norm.copy_(sd["norm.weight"])
        for i in range(14):
            blk = model.blocks[i]
            for attr in ("n1", "n2", "q", "kp", "v", "o", "gate", "up", "down"):
                getattr(blk, attr).copy_(sd[f"blocks.{i}.{attr}.weight"])
    del sd
    return model.to(device=device)


def check_fuse_parity_step(model: TiedAlephModel, input_ids: torch.Tensor) -> dict[str, Any]:
    """Separate FUSE efficiency & parity check without cloning the model (safe for 1B+ CUDA VRAM)."""
    res: dict[str, Any] = {}
    for label, enabled in (("fuse_off", False), ("fuse_on", True)):
        model.zero_grad(set_to_none=True)
        cache = FuseCastCache(enabled=enabled)
        logits, _ = model.forward_logits(input_ids, fuse_cache=cache)
        loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1))
        loss.backward()
        res[label] = {
            "loss": float(loss.detach().item()),
            "logits": logits.detach().float().cpu(),
            "grads": {k: p.grad.detach().float().cpu() for k, p in model.named_parameters() if p.grad is not None},
            "hits": cache.hits,
            "misses": cache.misses,
        }
        del logits, loss
        cache.clear()
    model.zero_grad(set_to_none=True)
    off, on = res["fuse_off"], res["fuse_on"]
    loss_diff = abs(off["loss"] - on["loss"])
    logit_diff = float((off["logits"] - on["logits"]).abs().max().item())
    max_gdiff = max((float((off["grads"][k] - on["grads"][k]).abs().max().item()) for k in off["grads"]), default=0.0)
    return {
        "fuse_default_enabled_in_scientific_arms": False,
        "loss_abs_diff": loss_diff,
        "logit_max_abs_diff": logit_diff,
        "grad_max_abs_diff": max_gdiff,
        "fuse_on_hits": on["hits"],
        "fuse_on_misses": on["misses"],
        "passed": (loss_diff <= 1e-5 and logit_diff <= 1e-4 and max_gdiff <= 1e-4),
    }
