"""Recurrent model zoo `y = D(C^r(P(x)))`, untied transformer control, and 7M Sudoku TRM adapter."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class RecurrentCoreBlock(nn.Module):
    """Single recurrent transformer block `C` applied `r` times with input injection."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, mlp_mult: int = 2) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.mlp_hidden = d_model * mlp_mult

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.mlp_up = nn.Linear(d_model, self.mlp_hidden, bias=False)
        self.mlp_gate = nn.Linear(d_model, self.mlp_hidden, bias=False)
        self.mlp_down = nn.Linear(self.mlp_hidden, d_model, bias=False)
        self.inj_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, h: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        b, s, d = h.shape
        u = self.norm1(h + self.inj_proj(x_ctx))
        q, k, v = self.qkv_proj(u).chunk(3, dim=-1)
        q = q.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        # Explicit deterministic attention matmul (avoids nondeterministic SDPA backward kernels)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, s, d)
        h = h + self.o_proj(ctx)
        m = self.norm2(h)
        h = h + self.mlp_down(F.silu(self.mlp_gate(m)) * self.mlp_up(m))
        return h


class RecurrentCircuitNet(nn.Module):
    """Explicit `y = D(C^r(P(x)))` recurrent architecture with clean Prelude / Core / Coda split."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        out_classes: int,
        d_model: int = 64,
        n_heads: int = 4,
        mlp_mult: int = 2,
        readout_mode: str = "last",  # "last" (single output) or "all" (per-token outputs e.g. Sudoku/Boolean)
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.out_classes = out_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.mlp_mult = mlp_mult
        self.readout_mode = readout_mode

        # Prelude P
        self.prelude_embed = nn.Embedding(vocab_size, d_model)
        self.prelude_pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.prelude_norm = RMSNorm(d_model)

        # Recurrent Core C
        self.core = RecurrentCoreBlock(d_model=d_model, n_heads=n_heads, mlp_mult=mlp_mult)

        # Coda D
        self.coda_norm = RMSNorm(d_model)
        self.coda_head = nn.Linear(d_model, out_classes, bias=True)

    def component_keys(self) -> dict[str, list[str]]:
        keys = list(self.state_dict().keys())
        return {
            "prelude": [k for k in keys if k.startswith("prelude_")],
            "core": [k for k in keys if k.startswith("core.")],
            "coda": [k for k in keys if k.startswith("coda_")],
            "all": keys,
        }

    def component_state_dict(self, component: str) -> dict[str, torch.Tensor]:
        sd = self.state_dict()
        return {k: sd[k] for k in self.component_keys()[component]}

    def _readout(self, h: torch.Tensor) -> torch.Tensor:
        z = self.coda_norm(h)
        if self.readout_mode == "last":
            return self.coda_head(z[:, -1, :])
        return self.coda_head(z)

    def forward(
        self,
        x: torch.Tensor,
        steps: int = 4,
        return_trajectory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        x_ctx = self.prelude_norm(self.prelude_embed(x) + self.prelude_pos[:, : x.shape[1], :])
        h = x_ctx
        states: list[torch.Tensor] = [h]
        logits_seq: list[torch.Tensor] = []
        for _ in range(steps):
            h = self.core(h, x_ctx)
            if return_trajectory:
                states.append(h)
                logits_seq.append(self._readout(h))
        final_logits = logits_seq[-1] if return_trajectory else self._readout(h)
        if return_trajectory:
            return final_logits, states, logits_seq
        return final_logits


class UntiedTransformerControl(nn.Module):
    """Conventional non-recurrent transformer control (`L` untied blocks, no weight sharing)."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        out_classes: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 4,
        mlp_mult: int = 2,
        readout_mode: str = "last",
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.out_classes = out_classes
        self.d_model = d_model
        self.n_layers = n_layers
        self.readout_mode = readout_mode

        self.prelude_embed = nn.Embedding(vocab_size, d_model)
        self.prelude_pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.prelude_norm = RMSNorm(d_model)
        self.blocks = nn.ModuleList(
            [RecurrentCoreBlock(d_model=d_model, n_heads=n_heads, mlp_mult=mlp_mult) for _ in range(n_layers)]
        )
        self.coda_norm = RMSNorm(d_model)
        self.coda_head = nn.Linear(d_model, out_classes, bias=True)

    def component_keys(self) -> dict[str, list[str]]:
        keys = list(self.state_dict().keys())
        return {
            "prelude": [k for k in keys if k.startswith("prelude_")],
            "core": [k for k in keys if k.startswith("blocks.")],
            "coda": [k for k in keys if k.startswith("coda_")],
            "all": keys,
        }

    def _readout(self, h: torch.Tensor) -> torch.Tensor:
        z = self.coda_norm(h)
        if self.readout_mode == "last":
            return self.coda_head(z[:, -1, :])
        return self.coda_head(z)

    def forward(
        self,
        x: torch.Tensor,
        steps: int | None = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        x_ctx = self.prelude_norm(self.prelude_embed(x) + self.prelude_pos[:, : x.shape[1], :])
        h = x_ctx
        states: list[torch.Tensor] = [h]
        logits_seq: list[torch.Tensor] = []
        for blk in self.blocks:
            h = blk(h, x_ctx)
            if return_trajectory:
                states.append(h)
                logits_seq.append(self._readout(h))
        final_logits = logits_seq[-1] if return_trajectory else self._readout(h)
        if return_trajectory:
            return final_logits, states, logits_seq
        return final_logits


def forward_with_override(
    model: nn.Module,
    override_params: dict[str, torch.Tensor],
    x: torch.Tensor,
    steps: int = 4,
    return_trajectory: bool = False,
):
    """Differentiable forward pass substituting `override_params` without mutating `model`."""
    merged = {k: v for k, v in model.named_parameters()}
    merged.update({k: v for k, v in model.named_buffers()})
    merged.update(override_params)
    return functional_call(model, merged, (x,), {"steps": steps, "return_trajectory": return_trajectory})


def load_sudoku_trm(checkpoint_path: Path, repo_root: Path, device: str = "cpu", dtype: torch.dtype = torch.float32):
    """Load PureSudokuTRM in exact FP32 (or target dtype) with clean Prelude / Core / Coda mapping."""
    import sys

    root_str = str(repo_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from mechinterp.loopscope02.scripts import trm_sudoku as TS

    sd = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = TS.PureSudokuTRM.from_state_dict(sd, dtype=dtype).to(device).eval()
    return model, TS


def trm_component_keys(model: nn.Module) -> dict[str, list[str]]:
    """Split PureSudokuTRM persistent tensors into Prelude (P), Recurrent Core (C), and Coda (D)."""
    keys = [k for k in model.state_dict().keys() if k not in ("cos", "sin")]
    return {
        "prelude": [k for k in keys if k in ("H_init", "L_init", "embed_tokens.weight", "puzzle_weight")],
        "core": [k for k in keys if k.startswith("layers.")],
        "coda": [k for k in keys if k.startswith("lm_head.") or k.startswith("q_head.")],
        "all": keys,
    }


def trm_forward_override(
    model: nn.Module,
    override_params: dict[str, torch.Tensor],
    tokens: torch.Tensor,
    horizon: int = 8,
    return_trajectory: bool = False,
    grad_last_only: bool = False,
):
    """Differentiable PureSudokuTRM rollout using `override_params` without mutating `model`."""
    merged = {k: v for k, v in model.named_parameters()}
    merged.update({k: v for k, v in model.named_buffers()})
    merged.update(override_params)

    device = tokens.device
    b = tokens.shape[0]
    p_len = model.puzzle_emb_len
    h_dim = model.hidden_size

    # Prelude P(x) — matches PureSudokuTRM.encode_inputs bit-for-bit (zero-pad remaining p_len-1 slots!)
    emb = F.embedding(tokens, merged["embed_tokens.weight"])
    puz = F.pad(merged["puzzle_weight"].to(emb.dtype), (0, (p_len - 1) * h_dim))
    puz = puz.view(1, p_len, h_dim).expand(b, -1, -1)
    x = math.sqrt(h_dim) * torch.cat([puz, emb], dim=1)
    z_h = merged["H_init"].to(device=device, dtype=emb.dtype).view(1, 1, h_dim).expand(b, model.total_len, h_dim).clone()
    z_l = merged["L_init"].to(device=device, dtype=emb.dtype).view(1, 1, h_dim).expand(b, model.total_len, h_dim).clone()

    cos = merged["cos"].to(device=device)
    sin = merged["sin"].to(device=device)

    def _rms(t: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        tf = t.float()
        return (tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + eps)).to(t.dtype)

    def _rot_half(t: torch.Tensor) -> torch.Tensor:
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

    def _apply_rope(q: torch.Tensor, k: torch.Tensor):
        orig = q.dtype
        qf, kf = q.to(cos.dtype), k.to(cos.dtype)
        c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
        return ((qf * c) + (_rot_half(qf) * s)).to(orig), ((kf * c) + (_rot_half(kf) * s)).to(orig)

    def _block(h: torch.Tensor, idx: int) -> torch.Tensor:
        bb, ss, dd = h.shape
        n_heads = model.layers[idx].num_heads
        head_dim = dd // n_heads
        w_qkv = merged[f"layers.{idx}.qkv_proj.weight"]
        w_o = merged[f"layers.{idx}.o_proj.weight"]
        w_gu = merged[f"layers.{idx}.gate_up_proj.weight"]
        w_d = merged[f"layers.{idx}.down_proj.weight"]
        qkv = F.linear(h, w_qkv)
        q, k, v = [t.view(bb, ss, n_heads, head_dim) for t in qkv.chunk(3, dim=-1)]
        q, k = _apply_rope(q, k)
        scale = 1.0 / math.sqrt(head_dim)
        scores = torch.matmul(q.transpose(1, 2), k.transpose(1, 2).transpose(-2, -1)) * scale
        attn = torch.matmul(torch.softmax(scores, dim=-1), v.transpose(1, 2))
        attn = attn.transpose(1, 2).contiguous().view(bb, ss, dd)
        h = _rms(h + F.linear(attn, w_o))
        gate, up = F.linear(h, w_gu).chunk(2, dim=-1)
        h = _rms(h + F.linear(F.silu(gate) * up, w_d))
        return h

    def _l_level(z_in: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        h = z_in + inj
        for idx in range(len(model.layers)):
            h = _block(h, idx)
        return h

    def _digit_logits(zh: torch.Tensor) -> torch.Tensor:
        full = F.linear(zh, merged["lm_head.weight"])
        return full[:, p_len:, 2:11].float()

    ambient_grad = torch.is_grad_enabled()
    states: list[torch.Tensor] = [z_h]
    logits_seq: list[torch.Tensor] = []
    for step_i in range(horizon):
        for hc in range(model.h_cycles):
            use_g = ambient_grad and (not grad_last_only or (step_i == horizon - 1 and hc == model.h_cycles - 1))
            with torch.set_grad_enabled(use_g):
                for _lc in range(model.l_cycles):
                    z_l = _l_level(z_l, z_h + x)
                z_h = _l_level(z_h, z_l)
        if return_trajectory:
            states.append(z_h)
            logits_seq.append(_digit_logits(z_h))

    final_logits = logits_seq[-1] if return_trajectory else _digit_logits(z_h)
    if return_trajectory:
        return final_logits, states, logits_seq
    return final_logits
