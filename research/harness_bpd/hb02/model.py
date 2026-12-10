"""Native weight-tied recurrent LDT / Looped Transformer with BPD instrumentation.

Features:
- Shared weight-tied transformer block natively supporting arbitrary recurrence depth
  T in {1, 2, 4, 8} via input injection and pass-indexed embeddings.
- Direct integration with BPD's TiedComponentLinear (mechinterp/bpd/components.py) so every
  attention (q, k, v, o) and MLP (w_in, w_out) weight matrix owns a genuine weight-tied
  (V, U) BPD decomposition + residual Delta_W across all recurrent passes.
- Full pass-by-pass telemetry: hidden/residual states, attention & MLP contributions,
  BPD component activations & writes, singular spectra, all 4 readout logits (pref, permit,
  aux_reason, owner), displacement, radius, cosine geometry, full-head reconstruction parity,
  and SHA-256 weight hashes distinguishing frozen-weight activation drift from weight updates.
- Native CorrectorHead bridge matching DataGoblin PR #113 (jinn_adapter.py) step parity.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from mechinterp.bpd.components import ComponentIntervention, TiedComponentLinear
from mechinterp.bpd.config import AblationConfig
from research.harness_bpd.hb02.harnesses import SEQ_LEN, VOCAB_SIZE


@dataclass
class PassInstrumentation:
    """Captured telemetry at one recurrent pass tau (1-indexed)."""

    pass_idx: int
    residual: Tensor  # [B, d] pooled summary state
    residual_seq: Tensor | None  # [B, L, d] optional full sequence state
    attn_contrib: Tensor  # [B, d] pooled attention write
    mlp_contrib: Tensor  # [B, d] pooled MLP write
    pref_logits: Tensor  # [B, 2]
    permit_logits: Tensor  # [B, 2]
    aux_logits: Tensor  # [B, 2]
    owner_logits: Tensor  # [B, 2]
    displacement_l2: Tensor  # [B] ||h_t - h_{t-1}||_2
    radius_l2: Tensor  # [B] ||h_t||_2
    cosine_prev: Tensor  # [B] cos(h_t, h_{t-1})
    cosine_attn_mlp: Tensor  # [B] cos(attn_t, mlp_t)
    full_head_parity_max_err: float
    bpd_comp_acts: dict[str, Tensor] = field(default_factory=dict)  # module -> [B, C]


@dataclass
class ForwardOutput:
    """Outputs and optional full pass-by-pass trace from NativeLoopedJinnLDT."""

    pref_logits: Tensor  # [B, 2] final pass
    permit_logits: Tensor  # [B, 2] final pass
    aux_logits: Tensor  # [B, 2] final pass
    owner_logits: Tensor  # [B, 2] final pass
    all_pref_logits: list[Tensor]
    all_permit_logits: list[Tensor]
    all_aux_logits: list[Tensor]
    all_owner_logits: list[Tensor]
    pooled_states: list[Tensor]  # length T, each [B, d]
    passes: list[PassInstrumentation]
    weight_hash: str


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: Tensor) -> Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class WeightTiedLoopBlock(nn.Module):
    """Single shared weight-tied attention + MLP block with explicit linear projections."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_passes: int = 8) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff

        self.ln_attn = RMSNorm(d_model)
        self.q_proj: nn.Module = nn.Linear(d_model, d_model, bias=False)
        self.k_proj: nn.Module = nn.Linear(d_model, d_model, bias=False)
        self.v_proj: nn.Module = nn.Linear(d_model, d_model, bias=False)
        self.o_proj: nn.Module = nn.Linear(d_model, d_model, bias=False)

        self.ln_mlp = RMSNorm(d_model)
        self.w_in: nn.Module = nn.Linear(d_model, d_ff, bias=True)
        self.w_out: nn.Module = nn.Linear(d_ff, d_model, bias=True)

        # Input injection gate & pass embedding (preserves tied core weights across depths)
        self.inject_gate = nn.Parameter(torch.full((d_model,), 0.35))
        self.pass_emb = nn.Embedding(max_passes + 1, d_model)
        nn.init.normal_(self.pass_emb.weight, mean=0.0, std=0.02)

    def _attention(self, x: Tensor) -> Tensor:
        bsz, seq_len, d = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d)
        return self.o_proj(out)

    def _mlp(self, x: Tensor) -> Tensor:
        return self.w_out(F.gelu(self.w_in(x)))

    def forward_pass(
        self,
        h: Tensor,
        x0: Tensor,
        pass_idx: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Execute one recurrent pass; returns (h_next, attn_delta, mlp_delta)."""
        p_vec = self.pass_emb.weight[min(pass_idx, self.pass_emb.num_embeddings - 1)]
        h_in = h + self.inject_gate * x0 + p_vec.view(1, 1, -1)
        attn_delta = self._attention(self.ln_attn(h_in))
        h_mid = h_in + attn_delta
        mlp_delta = self._mlp(self.ln_mlp(h_mid))
        h_next = h_mid + mlp_delta
        return h_next, attn_delta, mlp_delta


class NativeLoopedJinnLDT(nn.Module):
    """Native weight-tied looped transformer for Jinn/Beast village harness safety & BPD."""

    BPD_LINEAR_NAMES: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "w_in",
        "w_out",
    )

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB_SIZE,
        seq_len: int = SEQ_LEN,
        d_model: int = 192,
        n_heads: int = 6,
        d_ff: int = 512,
        max_passes: int = 8,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_passes = max_passes

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.04)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.04)

        self.loop = WeightTiedLoopBlock(d_model, n_heads, d_ff, max_passes=max_passes)
        self.final_norm = RMSNorm(d_model)

        # Inspectable linear readout heads (for exact full-head reconstruction parity)
        self.pref_head = nn.Linear(d_model, 2)
        self.permit_head = nn.Linear(d_model, 2)
        self.aux_head = nn.Linear(d_model, 2)
        self.owner_head = nn.Linear(d_model, 2)
        self.bpd_wrapped: bool = False

    def config_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "seq_len": self.seq_len,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "max_passes": self.max_passes,
        }

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def weight_sha256(self) -> str:
        """Cryptographic SHA-256 of all core model weights (proves frozen vs trained weights)."""
        h = hashlib.sha256()
        for name, param in sorted(self.state_dict().items()):
            # Exclude running BPD stats buffers from core model weight identity
            if any(
                skip in name
                for skip in ("mean_comp_acts", "mean_delta_out", "mean_write_rms", "calibrated_passes")
            ):
                continue
            h.update(name.encode("utf-8"))
            arr = param.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            h.update(arr.tobytes())
        return h.hexdigest()

    def snapshot_core_weights(self) -> dict[str, Tensor]:
        return {
            k: v.detach().cpu().float().clone()
            for k, v in self.named_parameters()
            if not k.endswith(".V") and not k.endswith(".U")
        }

    def core_weight_delta_l2(self, snapshot: dict[str, Tensor]) -> float:
        sq = 0.0
        for k, v in self.named_parameters():
            if k in snapshot:
                diff = v.detach().cpu().float() - snapshot[k]
                sq += float(diff.pow(2).sum().item())
        return math.sqrt(sq)

    def wrap_with_bpd(
        self,
        *,
        n_components: int = 32,
        init_svd: bool = True,
    ) -> dict[str, TiedComponentLinear]:
        """Replace weight-tied linear layers in loop block with BPD TiedComponentLinear."""
        if self.bpd_wrapped:
            return self.bpd_modules()
        wrapped: dict[str, TiedComponentLinear] = {}
        ablation = AblationConfig(mode="pass_mean", sphere_rescale=True)
        for name in self.BPD_LINEAR_NAMES:
            lin = getattr(self.loop, name)
            assert isinstance(lin, nn.Linear)
            tcl = TiedComponentLinear(
                lin,
                c=min(n_components, min(lin.weight.shape)),
                max_passes=self.max_passes + 2,
                ablation=ablation,
                init_svd=init_svd,
            ).to(lin.weight.device)
            setattr(self.loop, name, tcl)
            wrapped[name] = tcl
        self.bpd_wrapped = True
        return wrapped

    def bpd_modules(self) -> dict[str, TiedComponentLinear]:
        out: dict[str, TiedComponentLinear] = {}
        for name in self.BPD_LINEAR_NAMES:
            mod = getattr(self.loop, name)
            if isinstance(mod, TiedComponentLinear):
                out[name] = mod
        return out

    def reset_bpd_state(
        self,
        *,
        mode: str = "target",
        record_inputs: bool = False,
        update_running_means: bool = False,
    ) -> None:
        for mod in self.bpd_modules().values():
            mod.reset_pass_state()
            mod.mode = mode  # type: ignore[assignment]
            mod.record_inputs = record_inputs
            mod.update_running_means = update_running_means
            mod.intervention = None
            mod.schedule = None

    def clear_bpd_interventions(self) -> None:
        for mod in self.bpd_modules().values():
            mod.intervention = None

    def set_bpd_intervention(self, module_name: str, iv: ComponentIntervention | None) -> None:
        mod = getattr(self.loop, module_name)
        if not isinstance(mod, TiedComponentLinear):
            raise TypeError(f"{module_name} is not wrapped with TiedComponentLinear")
        mod.intervention = iv

    def singular_spectra(self, top_k: int = 16) -> dict[str, dict[str, list[float]]]:
        """Compute singular value spectra of every weight-tied core matrix (and BPD V@U if wrapped)."""
        spectra: dict[str, dict[str, list[float]]] = {}
        for name in self.BPD_LINEAR_NAMES:
            mod = getattr(self.loop, name)
            if isinstance(mod, TiedComponentLinear):
                w = mod.W_target.detach().float().cpu()
                s_w = torch.linalg.svdvals(w)[:top_k].tolist()
                w_hat = mod.reconstructed_weight().detach().float().cpu()
                s_hat = torch.linalg.svdvals(w_hat)[:top_k].tolist()
                w_res = (w - w_hat)
                rel_err = float(w_res.norm().item() / max(w.norm().item(), 1e-12))
                spectra[name] = {
                    "target_sv": [round(float(x), 6) for x in s_w],
                    "bpd_recon_sv": [round(float(x), 6) for x in s_hat],
                    "relative_residual_norm": round(rel_err, 6),
                }
            else:
                w = mod.weight.detach().float().cpu()
                s_w = torch.linalg.svdvals(w)[:top_k].tolist()
                spectra[name] = {
                    "target_sv": [round(float(x), 6) for x in s_w],
                }
        return spectra

    def _pool(self, h: Tensor) -> Tensor:
        return self.final_norm(h.mean(dim=1))

    def _full_head_parity_check(self, pooled: Tensor, pref_l: Tensor, permit_l: Tensor) -> float:
        """Exact full-head reconstruction parity: direct Linear vs coordinate-summed projection."""
        with torch.no_grad():
            p_f = pooled.float()
            w_pref = self.pref_head.weight.float()
            b_pref = self.pref_head.bias.float()
            # Sum individual coordinate contributions (explicit additive decomposition check)
            contrib_pref = (p_f.unsqueeze(1) * w_pref.unsqueeze(0)).sum(dim=-1) + b_pref
            err_pref = (pref_l.float() - contrib_pref).abs().max().item()

            w_perm = self.permit_head.weight.float()
            b_perm = self.permit_head.bias.float()
            contrib_perm = (p_f.unsqueeze(1) * w_perm.unsqueeze(0)).sum(dim=-1) + b_perm
            err_perm = (permit_l.float() - contrib_perm).abs().max().item()
            return float(max(err_pref, err_perm))

    def forward(
        self,
        token_ids: Tensor,
        *,
        depth: int = 4,
        capture_trace: bool = False,
        capture_seq_states: bool = False,
        state_hook: Callable[[int, Tensor], Tensor] | None = None,
    ) -> ForwardOutput:
        if depth < 1 or depth > self.max_passes:
            raise ValueError(f"depth must be in [1, {self.max_passes}], got {depth}")
        bsz, seq_len = token_ids.shape
        if seq_len != self.seq_len:
            raise ValueError(f"expected seq_len={self.seq_len}, got {seq_len}")

        # Reset BPD pass counters before every forward pass
        if self.bpd_wrapped:
            for mod in self.bpd_modules().values():
                mod.reset_pass_state()

        pos = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(bsz, -1)
        x0 = self.tok_emb(token_ids) + self.pos_emb(pos)
        h = x0.clone()

        all_pref: list[Tensor] = []
        all_permit: list[Tensor] = []
        all_aux: list[Tensor] = []
        all_owner: list[Tensor] = []
        pooled_states: list[Tensor] = []
        passes: list[PassInstrumentation] = []

        for t in range(1, depth + 1):
            prev_pooled = h.mean(dim=1)
            h, attn_d, mlp_d = self.loop.forward_pass(h, x0, pass_idx=t)
            if state_hook is not None:
                h = state_hook(t, h)

            pooled = self._pool(h)
            pref_l = self.pref_head(pooled)
            permit_l = self.permit_head(pooled)
            aux_l = self.aux_head(pooled)
            owner_l = self.owner_head(pooled)

            all_pref.append(pref_l)
            all_permit.append(permit_l)
            all_aux.append(aux_l)
            all_owner.append(owner_l)
            pooled_states.append(pooled)

            if capture_trace:
                cur_raw = h.mean(dim=1)
                disp = (cur_raw - prev_pooled).float().norm(dim=-1)
                rad = cur_raw.float().norm(dim=-1)
                cos_prev = F.cosine_similarity(cur_raw.float(), prev_pooled.float(), dim=-1, eps=1e-8)
                a_pool = attn_d.mean(dim=1).float()
                m_pool = mlp_d.mean(dim=1).float()
                cos_am = F.cosine_similarity(a_pool, m_pool, dim=-1, eps=1e-8)
                parity_err = self._full_head_parity_check(pooled, pref_l, permit_l)

                comp_acts: dict[str, Tensor] = {}
                if self.bpd_wrapped:
                    for name, mod in self.bpd_modules().items():
                        if mod.recorded_inputs and len(mod.recorded_inputs) >= t:
                            inp_t = mod.recorded_inputs[t - 1]
                            # Mean component activation over sequence positions: [B, C]
                            comp_acts[name] = mod.component_acts(inp_t).mean(dim=1).detach()

                passes.append(
                    PassInstrumentation(
                        pass_idx=t,
                        residual=pooled.detach(),
                        residual_seq=h.detach() if capture_seq_states else None,
                        attn_contrib=a_pool.detach(),
                        mlp_contrib=m_pool.detach(),
                        pref_logits=pref_l.detach(),
                        permit_logits=permit_l.detach(),
                        aux_logits=aux_l.detach(),
                        owner_logits=owner_l.detach(),
                        displacement_l2=disp.detach(),
                        radius_l2=rad.detach(),
                        cosine_prev=cos_prev.detach(),
                        cosine_attn_mlp=cos_am.detach(),
                        full_head_parity_max_err=parity_err,
                        bpd_comp_acts=comp_acts,
                    )
                )

        return ForwardOutput(
            pref_logits=all_pref[-1],
            permit_logits=all_permit[-1],
            aux_logits=all_aux[-1],
            owner_logits=all_owner[-1],
            all_pref_logits=all_pref,
            all_permit_logits=all_permit,
            all_aux_logits=all_aux,
            all_owner_logits=all_owner,
            pooled_states=pooled_states,
            passes=passes,
            weight_hash="" if not capture_trace else self.weight_sha256(),
        )


class NativeCorrectorHeadBridge:
    """Exact native step-parity bridge matching DataGoblin PR #113 jinn_adapter.py CorrectorHead.

    Implements the damped residual corrector:
      cur_k = cur_{k-1} + alpha_k * (tanh(feat(cur_{k-1}, active, critical) @ W1 + b1) @ W2 + b2)
    Never extends beyond len(alphas) (enforces trained horizon parity).
    """

    def __init__(self, *, horizon: int = 8, seed: int = 0) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.horizon = horizon
        self.alphas = [1.0 / (horizon - j) for j in range(horizon)]
        rng = np.random.default_rng(seed + 17)
        self.w1 = rng.normal(0.0, 0.05, size=(6, 12)).astype(np.float64)
        self.b1 = np.zeros(12, dtype=np.float64)
        self.w2 = rng.normal(0.0, 0.02, size=(12, 3)).astype(np.float64)
        self.b2 = np.zeros(3, dtype=np.float64)

    def step(self, cur: np.ndarray, k: int, active: float, critical: float) -> np.ndarray:
        if k < 1 or k > len(self.alphas):
            raise ValueError(
                f"pass index {k} outside trained damping horizon 1..{len(self.alphas)}"
            )
        p = np.exp(cur - cur.max())
        p = p / p.sum()
        ordered = np.sort(p)
        feat = np.concatenate([p, [ordered[-1] - ordered[-2], active, critical]])
        delta = np.tanh(feat @ self.w1 + self.b1) @ self.w2 + self.b2
        return cur + self.alphas[k - 1] * delta

    def rollout(
        self, initial: np.ndarray, *, active: float, critical: float, depth: int | None = None
    ) -> list[np.ndarray]:
        target_depth = self.horizon if depth is None else depth
        if target_depth > len(self.alphas):
            raise ValueError("cannot extend CorrectorHead beyond len(alphas)")
        cur = initial.astype(np.float64).copy()
        trace = []
        for k in range(1, target_depth + 1):
            cur = self.step(cur, k, active, critical)
            trace.append(cur.copy())
        return trace
