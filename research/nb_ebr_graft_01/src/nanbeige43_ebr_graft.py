"""Coupled Inter-Pass EBR Re-Architecture for Nanbeige/Nanbeige4.3-3B (22 x 2 Shared Loop).

Architecture (LSA Notation):
  - Native Nanbeige 4.3 baseline (`arm0_frozen_base`):
        E_in . (L_22 . N) . (L_22 . N) . H_lm
  - Matched Ordinary Inter-Pass MLP Control (`arm1_ordinary_interpass_mlp`):
        E_in . (L_22 . N) . G_MLP(h_1, h_mid) . (L_22 . N) . H_lm
  - Coupled Inter-Pass EBR Graft (`arm2_interpass_ebr` / `arm2b_ebr_lm_only`):
        E_in . (L_22 . N) . G_EBR^(K)(h_1, h_mid) . (L_22 . N) . H_lm

Key architectural invariants:
  1. Preserves all 4.17B base Nanbeige 4.3 weights completely unmodified and frozen.
  2. Injects strictly at the Loop-0 -> Loop-1 boundary (`h_1 -> h_1'`) using a zero-initialized
     per-channel gate `tanh(gamma_gate)` so step-0 output has exact 0.0 logit difference vs
     unmodified `NanbeigeForCausalLM`.
  3. Causal token-wise conditioning on Loop-0 mid-layer `h_mid` (layer `num_layers // 2 - 1`)
     and Loop-0 exit `h_1` guarantees exact `use_cache=True` prefill+decode parity with
     per-loop KV cache indices `0..L-1` (Loop 0) and `L..2L-1` (Loop 1).
  4. Exact closed-form analytic `nabla_z E_phi(z; u)` on the unit-RMS sphere with soft-bounded
     tangent steps (`g / sqrt(1 + rms(g)^2)`) preserves exact convergence residual vanishing
     near minima while preventing step blowup and eliminating nested eager autograd overhead.
  5. Local 16 GiB RTX 5080 memory trick: because Loop 0 is frozen, Loop 0 runs inside
     `torch.no_grad()` (0 saved activations!) while Loop 1 runs with non-reentrant gradient
     checkpointing + `logits_to_keep`, fitting unquantized BF16 Nanbeige 4.3-3B cleanly in
     ~9.5-10.5 GiB VRAM with zero host-RAM spill.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

RMS_EPS = 1e-6


def rms_normalize(x: torch.Tensor, eps: float = RMS_EPS) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose tensor into unit-RMS direction and separately retained RMS radius."""
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x / rms, rms


def project_tangent_rms_sphere(vec: torch.Tensor, z_hat: torch.Tensor) -> torch.Tensor:
    """Project `vec` onto tangent space of the unit-RMS sphere at `z_hat`."""
    inner = (vec * z_hat).mean(dim=-1, keepdim=True)
    return vec - inner * z_hat


def retract_rms_sphere(z_hat: torch.Tensor, step_vec: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    """Retract `z_hat + step_vec` back onto the unit-RMS sphere."""
    z_new = z_hat + step_vec
    rms = torch.sqrt(z_new.pow(2).mean(dim=-1, keepdim=True) + eps)
    return z_new / rms


def _silu_prime(x: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


class CausalScalarEnergyNet(nn.Module):
    """Smooth C^inf scalar energy E_phi(z_hat; u_hat) supporting arbitrary leading dims [..., d].

    Provides both:
      - `energy_and_grad_analytic`: exact closed-form dE/dz_hat (differentiable w.r.t. phi!)
      - `energy_and_grad_autograd`: reference `torch.autograd.grad(..., create_graph=True)`
    """

    def __init__(self, d_model: int, d_energy: int = 384) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_energy = d_energy
        self.proj_z = nn.Linear(d_model, d_energy, bias=True)
        self.proj_u = nn.Linear(d_model, d_energy, bias=False)
        self.hidden = nn.Linear(d_energy, d_energy, bias=True)
        self.out_head = nn.Linear(d_energy, 1, bias=False)
        self._scale = 1.0 / math.sqrt(float(d_energy))

        nn.init.xavier_uniform_(self.proj_z.weight, gain=0.8)
        nn.init.zeros_(self.proj_z.bias)
        nn.init.xavier_uniform_(self.proj_u.weight, gain=0.8)
        nn.init.xavier_uniform_(self.hidden.weight, gain=0.8)
        nn.init.zeros_(self.hidden.bias)
        nn.init.xavier_uniform_(self.out_head.weight, gain=0.8)

    def forward_energy(self, z_hat: torch.Tensor, u_hat: torch.Tensor) -> torch.Tensor:
        a = self.proj_z(z_hat) + self.proj_u(u_hat)
        ha = F.silu(a)
        b = self.hidden(ha)
        hb = F.silu(b)
        return self.out_head(hb).squeeze(-1) * self._scale

    def energy_and_grad_analytic(
        self, z_hat: torch.Tensor, u_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact closed-form chain-rule nabla_{z_hat} E_phi(z_hat; u_hat)."""
        a = self.proj_z(z_hat) + self.proj_u(u_hat)
        ha = F.silu(a)
        b = self.hidden(ha)
        hb = F.silu(b)
        e = self.out_head(hb).squeeze(-1) * self._scale

        w_out = self.out_head.weight.squeeze(0) * self._scale  # [d_energy]
        dE_db = w_out * _silu_prime(b)  # [..., d_energy]
        dE_da = torch.matmul(dE_db, self.hidden.weight) * _silu_prime(a)  # [..., d_energy]
        grad_z = torch.matmul(dE_da, self.proj_z.weight)  # [..., d_model]
        return e, grad_z

    def energy_and_grad_autograd(
        self, z_hat: torch.Tensor, u_hat: torch.Tensor, *, create_graph: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference EBR torch.autograd.grad path for numerical parity tests."""
        z_req = z_hat.detach().requires_grad_(True)
        e = self.forward_energy(z_req, u_hat)
        grad_z = torch.autograd.grad(e.sum(), z_req, create_graph=create_graph)[0]
        return e, grad_z


@dataclass
class GraftStepStats:
    e0: torch.Tensor  # [B, T] or [B]
    e_final: torch.Tensor  # [B, T] or [B]
    delta_e: torch.Tensor
    r_ebr: torch.Tensor
    p_conv: torch.Tensor
    theta_graft: torch.Tensor
    rel_delta_h: torch.Tensor
    log_r1: torch.Tensor
    verif_logit: torch.Tensor


class IdentityInterPassGraft(nn.Module):
    """Arm 0: Unmodified frozen Nanbeige 4.3 baseline (zero parameters, bit-exact identity)."""

    arm_id = "arm0_frozen_base"

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def forward(
        self,
        h_1: torch.Tensor,
        h_mid: torch.Tensor,
        *,
        shuffle_context: bool = False,
        disable_gate: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        zeros = torch.zeros(h_1.shape[:-1], dtype=torch.float32, device=h_1.device)
        _, r1 = rms_normalize(h_1.float())
        return h_1, {
            "e0": zeros,
            "e_final": zeros,
            "delta_e": zeros,
            "r_ebr": zeros,
            "p_conv": torch.full_like(zeros, 0.5),
            "theta_graft": zeros,
            "rel_delta_h": zeros,
            "log_r1": torch.log(r1.squeeze(-1).clamp_min(1e-6)),
            "verif_logit": zeros,
        }

    def exact_param_count(self) -> int:
        return 0


class OrdinaryInterPassMLP(nn.Module):
    """Arm 1: Parameter-matched ordinary residual MLP at the exact Loop-0 -> Loop-1 boundary.

    Uses the exact same inputs `(h_1, h_mid)`, polar RMS normalization, retained radius `r_1`,
    and zero-initialized per-channel residual gate `tanh(gamma_gate)` as `InterPassEBRModule`,
    but replaces iterative spherical energy descent with a standard feedforward bottleneck MLP.
    """

    arm_id = "arm1_ordinary_interpass_mlp"

    def __init__(self, d_model: int, d_bottleneck: int = 264) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_bottleneck = d_bottleneck
        self.down_z = nn.Linear(d_model, d_bottleneck, bias=True)
        self.down_u = nn.Linear(d_model, d_bottleneck, bias=False)
        self.mid = nn.Linear(d_bottleneck, d_bottleneck, bias=True)
        self.up = nn.Linear(d_bottleneck, d_model, bias=True)
        self.gamma_gate = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))

        nn.init.xavier_uniform_(self.down_z.weight, gain=0.8)
        nn.init.zeros_(self.down_z.bias)
        nn.init.xavier_uniform_(self.down_u.weight, gain=0.8)
        nn.init.xavier_uniform_(self.mid.weight, gain=0.8)
        nn.init.zeros_(self.mid.bias)
        nn.init.xavier_uniform_(self.up.weight, gain=0.5)
        nn.init.zeros_(self.up.bias)

    def forward(
        self,
        h_1: torch.Tensor,
        h_mid: torch.Tensor,
        *,
        shuffle_context: bool = False,
        disable_gate: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        orig_dtype = h_1.dtype
        h1_f = h_1.float()
        hm_f = h_mid.float()
        if shuffle_context and hm_f.shape[0] > 1:
            hm_f = torch.roll(hm_f, shifts=1, dims=0)

        z0, r1 = rms_normalize(h1_f)
        u_hat, _ = rms_normalize(hm_f)

        x = F.silu(self.down_z(z0) + self.down_u(u_hat))
        x = F.silu(self.mid(x))
        delta_dir = self.up(x)
        # Soft-bound direction RMS for apples-to-apples stability with EBR tangent steps
        dir_rms = torch.sqrt(delta_dir.pow(2).mean(dim=-1, keepdim=True) + 1.0)
        delta_dir = delta_dir / dir_rms

        if disable_gate:
            delta_h = torch.zeros_like(h1_f)
        else:
            gate = torch.tanh(self.gamma_gate)
            delta_h = gate * r1 * delta_dir

        h1_prime = h_1 + delta_h.to(orig_dtype)
        rel_dh = torch.linalg.norm(delta_h, dim=-1) / torch.linalg.norm(h1_f, dim=-1).clamp_min(1e-6)
        zeros = torch.zeros(h_1.shape[:-1], dtype=torch.float32, device=h_1.device)
        return h1_prime, {
            "e0": zeros,
            "e_final": zeros,
            "delta_e": zeros,
            "r_ebr": zeros,
            "p_conv": torch.full_like(zeros, 0.5),
            "theta_graft": zeros,
            "rel_delta_h": rel_dh,
            "log_r1": torch.log(r1.squeeze(-1).clamp_min(1e-6)),
            "verif_logit": zeros,
        }

    def exact_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class InterPassEBRModule(nn.Module):
    """Arm 2: Coupled Inter-Pass EBR Spherical Energy-Descent Module (Loop 0 -> Loop 1).

    Performs K inner-loop tangent-projected gradient descent steps on the unit-RMS sphere:
        z^(0) = RMSNorm(h_1),   r_1 = RMS(h_1),   u = RMSNorm(h_mid)
        g_M^(k) = Pi_{T_{z^(k)} S_rms}(nabla_z E_phi(z^(k); u))
        g_safe^(k) = g_M^(k) / sqrt(1 + rms(g_M^(k))^2)
        z^(k+1) = RMSNorm(z^(k) - alpha_k * g_safe^(k))
    and injects the refined displacement back into Nanbeige's Pass-2 input via a zero-init gate:
        h_1' = h_1 + tanh(gamma_gate) * r_1 * (z^(K) - z^(0))

    Also emits native EBR Eq. (4)/(5) observables (`e0`, `e_final`, `delta_e`, `r_ebr`, `p_conv`),
    geodesic shift `theta_graft`, and a lightweight scalar verification head `verif_logit`.
    """

    arm_id = "arm2_interpass_ebr"

    def __init__(
        self,
        d_model: int,
        d_energy: int = 384,
        num_steps: int = 3,
        step_size_init: float = 0.25,
        kappa: float = 0.05,
        grad_mode: str = "analytic",
    ) -> None:
        super().__init__()
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        if grad_mode not in ("analytic", "autograd"):
            raise ValueError(f"Unknown grad_mode={grad_mode}")
        self.d_model = d_model
        self.d_energy = d_energy
        self.num_steps = num_steps
        self.kappa = float(kappa)
        self.grad_mode = grad_mode

        self.energy_net = CausalScalarEnergyNet(d_model=d_model, d_energy=d_energy)
        # Learnable per-step positive step sizes via softplus
        init_raw = math.log(math.expm1(max(step_size_init, 1e-4)))
        self.raw_step_sizes = nn.Parameter(torch.full((num_steps,), init_raw, dtype=torch.float32))
        # EBR Eq. (5) learnable convergence threshold delta
        self.delta_conv = nn.Parameter(torch.tensor(0.08, dtype=torch.float32))
        # Per-channel zero-initialized residual gate -> exact 0.0 logit diff at step 0!
        self.gamma_gate = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        # Compact 6 -> 16 -> 1 scalar verification coda over intrinsic EBR & polar geometry stats
        self.verif_head = nn.Sequential(
            nn.Linear(6, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        nn.init.xavier_uniform_(self.verif_head[0].weight, gain=0.8)
        nn.init.zeros_(self.verif_head[0].bias)
        nn.init.zeros_(self.verif_head[2].weight)
        nn.init.zeros_(self.verif_head[2].bias)

    def _energy_and_grad(self, z_hat: torch.Tensor, u_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.grad_mode == "analytic":
            return self.energy_net.energy_and_grad_analytic(z_hat, u_hat)
        return self.energy_net.energy_and_grad_autograd(z_hat, u_hat, create_graph=self.training)

    def forward(
        self,
        h_1: torch.Tensor,
        h_mid: torch.Tensor,
        *,
        shuffle_context: bool = False,
        disable_gate: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        orig_dtype = h_1.dtype
        h1_f = h_1.float()
        hm_f = h_mid.float()
        if shuffle_context and hm_f.shape[0] > 1:
            hm_f = torch.roll(hm_f, shifts=1, dims=0)

        z0, r1 = rms_normalize(h1_f)
        u_hat, _ = rms_normalize(hm_f)

        z = z0
        e0: torch.Tensor | None = None
        last_step_norm = torch.zeros(h_1.shape[:-1], dtype=torch.float32, device=h_1.device)
        alphas = F.softplus(self.raw_step_sizes)

        for k in range(self.num_steps):
            e_k, grad_eucl = self._energy_and_grad(z, u_hat)
            if k == 0:
                e0 = e_k
            # Exact Riemannian gradient of scalar E_phi on the unit-RMS sphere (metric g(u,v) = (1/d) u^T v):
            #   dE = <grad_eucl, dz>_Eucl = <d_model * grad_eucl, dz>_rms  =>  grad_riem = d_model * grad_eucl.
            # Without the d_model Riesz factor, ||grad_eucl||_rms shrinks as O(1/d_model) (~3e-4 at d=3072),
            # starving descent steps by ~3000x at Nanbeige 4.3 scale while hiding at micro d=64!
            grad_riem = float(self.d_model) * grad_eucl
            g_tan = project_tangent_rms_sphere(grad_riem, z)
            # Soft-bounded tangent step: vanishes as g_tan -> 0 (preserving EBR convergence!),
            # bounded RMS < 1 for arbitrarily large gradients (numerical safety!).
            g_scale = torch.sqrt(g_tan.pow(2).mean(dim=-1, keepdim=True) + 1.0)
            g_safe = g_tan / g_scale
            z_next = retract_rms_sphere(z, -alphas[k] * g_safe)
            if k == self.num_steps - 1:
                denom = torch.linalg.norm(z, dim=-1).clamp_min(1e-6)
                last_step_norm = torch.linalg.norm(z_next - z, dim=-1) / denom
            z = z_next

        assert e0 is not None
        e_final = self.energy_net.forward_energy(z, u_hat)
        delta_e = e_final - e0
        r_ebr = last_step_norm
        p_conv = torch.sigmoid((self.delta_conv - r_ebr) / self.kappa)

        cos_shift = (z * z0).mean(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta_graft = torch.acos(cos_shift)
        log_r1 = torch.log(r1.squeeze(-1).clamp_min(1e-6))

        verif_feats = torch.stack([e0, e_final, delta_e, r_ebr, theta_graft, log_r1], dim=-1)
        verif_logit = self.verif_head(verif_feats).squeeze(-1)

        if disable_gate:
            delta_h = torch.zeros_like(h1_f)
        else:
            gate = torch.tanh(self.gamma_gate)
            delta_h = gate * r1 * (z - z0)

        h1_prime = h_1 + delta_h.to(orig_dtype)
        rel_dh = torch.linalg.norm(delta_h, dim=-1) / torch.linalg.norm(h1_f, dim=-1).clamp_min(1e-6)

        return h1_prime, {
            "e0": e0,
            "e_final": e_final,
            "delta_e": delta_e,
            "r_ebr": r_ebr,
            "p_conv": p_conv,
            "theta_graft": theta_graft,
            "rel_delta_h": rel_dh,
            "log_r1": log_r1,
            "verif_logit": verif_logit,
        }

    def exact_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _default_d_bottleneck_for_match(d_model: int, d_energy: int) -> int:
    """Choose `d_bottleneck` for `OrdinaryInterPassMLP` matching `InterPassEBRModule` within < 1%."""
    target = InterPassEBRModule(d_model=d_model, d_energy=d_energy).exact_param_count()
    best_b = max(8, int(round(d_energy * 2.0 / 3.0)))
    best_err = float("inf")
    for cand in range(max(4, best_b - 32), best_b + 33):
        p = OrdinaryInterPassMLP(d_model=d_model, d_bottleneck=cand).exact_param_count()
        err = abs(p - target)
        if err < best_err:
            best_err = err
            best_b = cand
    return best_b


def build_graft_module(
    arm: str,
    *,
    d_model: int,
    d_energy: int = 384,
    num_steps: int = 3,
    d_bottleneck: int | None = None,
    grad_mode: str = "analytic",
) -> nn.Module:
    if arm == "arm0_frozen_base":
        return IdentityInterPassGraft(d_model=d_model)
    if arm == "arm1_ordinary_interpass_mlp":
        b = d_bottleneck if d_bottleneck is not None else _default_d_bottleneck_for_match(d_model, d_energy)
        return OrdinaryInterPassMLP(d_model=d_model, d_bottleneck=b)
    if arm in ("arm2_interpass_ebr", "arm2b_ebr_lm_only"):
        mod = InterPassEBRModule(
            d_model=d_model,
            d_energy=d_energy,
            num_steps=num_steps,
            grad_mode=grad_mode,
        )
        mod.arm_id = arm
        return mod
    raise ValueError(f"Unknown arm: {arm}")


@dataclass
class CoupledGraftOutput:
    logits: torch.Tensor  # [B, K_kept, vocab] float32 (Pass 2 final logits)
    logits_pass1: torch.Tensor | None  # [B, K_kept, vocab] float32 (Pass 1 diagnostic logits)
    past_key_values: Any
    graft_stats: dict[str, torch.Tensor]
    h_pass1_kept: torch.Tensor | None
    h_pass2_kept: torch.Tensor | None


class CoupledNanbeige43Graft(nn.Module):
    """Coupled Inter-Pass Graft wrapper around frozen `NanbeigeForCausalLM` (num_loops == 2).

    Intercepts the exact Loop-0 -> Loop-1 boundary of `NanbeigeModel` while keeping all base
    decoder weights frozen and bit-exact compatible with `DynamicCache` (`cache_layer_idx =
    loop_idx * num_layers + layer_idx`) and `logits_to_keep`.
    """

    def __init__(
        self,
        base_model: nn.Module,
        graft_module: nn.Module,
        *,
        freeze_backbone: bool = True,
        checkpoint_loop1: bool = True,
        mid_layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.graft_module = graft_module
        self.freeze_backbone = freeze_backbone
        self.checkpoint_loop1 = checkpoint_loop1

        cfg = base_model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_loops = int(getattr(cfg, "num_loops", 2))
        if self.num_loops != 2:
            raise ValueError(f"CoupledNanbeige43Graft expects num_loops=2, got {self.num_loops}")
        self.skip_loop_final_norm = bool(getattr(cfg, "skip_loop_final_norm", False))
        self.mid_layer_idx = (
            mid_layer_idx if mid_layer_idx is not None else max(0, (self.num_layers // 2) - 1)
        )

        if freeze_backbone:
            for p in self.base_model.parameters():
                p.requires_grad_(False)
            self.base_model.eval()

    def _prepare_cache_and_mask(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        past_key_values: Any,
        cache_position: torch.Tensor | None,
        use_cache: bool,
    ) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        core = self.base_model.model
        past_seen_tokens = 0
        if use_cache:
            if past_key_values is None:
                from transformers.cache_utils import DynamicCache

                past_key_values = DynamicCache()
            # Ensure per-loop DynamicLayer slots exist (0..L-1 for Loop 0, L..2L-1 for Loop 1)
            if (
                hasattr(past_key_values, "layers")
                and getattr(past_key_values, "layer_class_to_replicate", None) is None
            ):
                try:
                    from transformers.cache_utils import DynamicLayer
                except ImportError:
                    DynamicLayer = None
                total_slots = self.num_loops * self.num_layers
                if DynamicLayer is not None and len(past_key_values.layers) < total_slots:
                    past_key_values.layers.extend(
                        DynamicLayer() for _ in range(total_slots - len(past_key_values.layers))
                    )
            past_seen_tokens = past_key_values.get_seq_length()

        if cache_position is None:
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = core._update_causal_mask(
            attention_mask, inputs_embeds, cache_position, past_seen_tokens
        )
        return past_key_values, position_ids, cache_position, causal_mask

    def _run_decoder_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        causal_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        past_key_values: Any,
        use_cache: bool,
        cache_position: torch.Tensor,
        cache_layer_idx: int,
        use_ckpt: bool,
    ) -> tuple[torch.Tensor, Any]:
        if use_ckpt:
            def _fn(h: torch.Tensor) -> torch.Tensor:
                out = layer(
                    h,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=False,
                    cache_position=cache_position,
                )
                return out[0]

            h_out = torch_checkpoint(_fn, hidden_states, use_reentrant=False)
            return h_out, None

        layer_kwargs: dict[str, Any] = {}
        if use_cache:
            layer_kwargs["cache_layer_idx"] = cache_layer_idx
        out = layer(
            hidden_states,
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_value=past_key_values,
            output_attentions=False,
            use_cache=use_cache,
            cache_position=cache_position,
            **layer_kwargs,
        )
        next_cache = out[1] if use_cache else None
        return out[0], next_cache

    def _project_lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        lm_head = self.base_model.lm_head
        if hidden_states.dtype != lm_head.weight.dtype:
            hidden_states = hidden_states.to(lm_head.weight.dtype)
        return lm_head(hidden_states).float()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 1,
        return_pass1_logits: bool = False,
        return_kept_hidden: bool = False,
        shuffle_context: bool = False,
        disable_gate: bool = False,
    ) -> CoupledGraftOutput:
        core = self.base_model.model
        use_ckpt_loop1 = bool(self.training and self.checkpoint_loop1 and not use_cache)
        if use_ckpt_loop1 and use_cache:
            use_cache = False

        # --- LOOP 0 (runs under torch.no_grad() when backbone is frozen -> 0 saved Loop-0 activations!) ---
        loop0_no_grad = bool(self.freeze_backbone)
        with torch.set_grad_enabled(not loop0_no_grad):
            if inputs_embeds is None:
                inputs_embeds = core.embed_tokens(input_ids)
            past_key_values, position_ids, cache_position, causal_mask = self._prepare_cache_and_mask(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                use_cache=use_cache,
            )

            hidden_states = inputs_embeds
            h_mid: torch.Tensor | None = None
            next_cache = past_key_values
            for layer_idx, decoder_layer in enumerate(core.layers):
                hidden_states, step_cache = self._run_decoder_layer(
                    decoder_layer,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    use_cache,
                    cache_position,
                    cache_layer_idx=layer_idx,
                    use_ckpt=False,
                )
                if use_cache:
                    next_cache = step_cache
                if layer_idx == self.mid_layer_idx:
                    h_mid = hidden_states

            if not self.skip_loop_final_norm:
                hidden_states = core.norm(hidden_states)
            h_pass1 = hidden_states
            assert h_mid is not None

        # Detach Loop-0 outputs cleanly before entering trainable inter-pass boundary when frozen
        if loop0_no_grad:
            h_pass1 = h_pass1.detach()
            h_mid = h_mid.detach()

        # Optional Pass-1 diagnostic readout (no grad)
        if isinstance(logits_to_keep, int):
            slice_idx: slice | torch.Tensor = slice(-logits_to_keep, None) if logits_to_keep > 0 else slice(None)
        else:
            slice_idx = logits_to_keep
        logits_pass1: torch.Tensor | None = None
        if return_pass1_logits:
            with torch.no_grad():
                h1_for_lm = core.norm(h_pass1) if self.skip_loop_final_norm else h_pass1
                logits_pass1 = self._project_lm_head(h1_for_lm[:, slice_idx, :])

        # --- INTER-PASS BOUNDARY (Loop 0 -> Loop 1): Trainable Graft Module ---
        h_pass1_prime, graft_stats = self.graft_module(
            h_pass1,
            h_mid,
            shuffle_context=shuffle_context,
            disable_gate=disable_gate,
        )

        # --- LOOP 1 (runs with gradient checkpointing during training -> backprops cleanly into graft!) ---
        hidden_states = h_pass1_prime
        for layer_idx, decoder_layer in enumerate(core.layers):
            hidden_states, step_cache = self._run_decoder_layer(
                decoder_layer,
                hidden_states,
                causal_mask,
                position_ids,
                next_cache if use_cache else None,
                use_cache,
                cache_position,
                cache_layer_idx=self.num_layers + layer_idx,
                use_ckpt=use_ckpt_loop1,
            )
            if use_cache:
                next_cache = step_cache

        hidden_states = core.norm(hidden_states)
        h_pass2_kept = hidden_states[:, slice_idx, :]
        logits = self._project_lm_head(h_pass2_kept)

        return CoupledGraftOutput(
            logits=logits,
            logits_pass1=logits_pass1,
            past_key_values=next_cache if use_cache else None,
            graft_stats=graft_stats,
            h_pass1_kept=h_pass1[:, slice_idx, :] if return_kept_hidden else None,
            h_pass2_kept=h_pass2_kept if return_kept_hidden else None,
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())


def compute_ebr_graft_loss(
    *,
    logits_p2: torch.Tensor,
    target_ids: torch.Tensor,
    graft_stats: dict[str, torch.Tensor],
    decision_pos: torch.Tensor | int = -1,
    lambda_conv: float = 0.25,
    lambda_energy: float = 0.20,
    lambda_verif: float = 0.25,
    energy_margin: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint Nanbeige Pass-2 LM loss + EBR §3.2 correctness-conditioned convergence & energy loss.

    All auxiliary terms supervise ONLY the online correctness of the Pass-2 prediction vs `target_ids`
    during training (zero privileged solver info at inference!).
    """
    # logits_p2: [B, 1, V] -> [B, V]
    if logits_p2.ndim == 3:
        logits_dec = logits_p2[:, -1, :]
    else:
        logits_dec = logits_p2

    lm_loss = F.cross_entropy(logits_dec, target_ids)

    # Extract decision-position scalar stats [B]
    def _pick(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 2:
            if isinstance(decision_pos, int):
                return t[:, decision_pos]
            b_idx = torch.arange(t.shape[0], device=t.device)
            return t[b_idx, decision_pos]
        return t

    e0 = _pick(graft_stats["e0"])
    e_final = _pick(graft_stats["e_final"])
    p_conv = _pick(graft_stats["p_conv"]).clamp(1e-5, 1.0 - 1e-5)
    verif_logit = _pick(graft_stats["verif_logit"])

    with torch.no_grad():
        pred_ids = logits_dec.argmax(dim=-1)
        y_ok = (pred_ids == target_ids).float()

    total_loss = lm_loss
    conv_loss_val = 0.0
    energy_loss_val = 0.0
    verif_loss_val = 0.0

    if lambda_conv > 0.0:
        conv_loss = F.binary_cross_entropy(p_conv, y_ok)
        total_loss = total_loss + lambda_conv * conv_loss
        conv_loss_val = float(conv_loss.detach().item())

    if lambda_energy > 0.0:
        # Lower energy for verified-correct trajectories, higher energy for wrong trajectories,
        # plus margin encouraging strict energy descent (E_final < E_0 - margin) on verified states.
        e_bce = F.binary_cross_entropy_with_logits(-e_final, y_ok)
        descent_hinge = (F.relu((e_final - e0) + energy_margin) * y_ok).mean()
        # Penalize deceptive descent on wrong states (energy should NOT falsely plunge on errors!)
        wrong_hinge = (F.relu((e0 - e_final) + 0.1 * energy_margin) * (1.0 - y_ok)).mean()
        energy_loss = e_bce + 0.5 * descent_hinge + 0.25 * wrong_hinge
        total_loss = total_loss + lambda_energy * energy_loss
        energy_loss_val = float(energy_loss.detach().item())

    if lambda_verif > 0.0:
        verif_loss = F.binary_cross_entropy_with_logits(verif_logit, y_ok)
        total_loss = total_loss + lambda_verif * verif_loss
        verif_loss_val = float(verif_loss.detach().item())

    metrics = {
        "loss_total": float(total_loss.detach().item()),
        "loss_lm": float(lm_loss.detach().item()),
        "loss_conv": conv_loss_val,
        "loss_energy": energy_loss_val,
        "loss_verif": verif_loss_val,
        "acc_p2": float(y_ok.mean().item()),
        "mean_e0": float(e0.detach().mean().item()),
        "mean_e_final": float(e_final.detach().mean().item()),
        "mean_r_ebr": float(_pick(graft_stats["r_ebr"]).detach().mean().item()),
        "mean_rel_dh": float(_pick(graft_stats["rel_delta_h"]).detach().mean().item()),
    }
    return total_loss, metrics
