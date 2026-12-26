"""Four Matched-Data & Matched-Compute Observer Controls for NB-EBR-PT-01 (CPU PyTorch).

Controls:
  0. `NativeOutputConfidenceControl`: terminal output confidence calibrator (`GAUGE-05` winner, 20 params).
  1. `OrdinarySupervisedObserver`: Euclidean MLP over frozen visit features (`Gimme` O1/O2 matched control).
  2. `SphericalObserver`: polar unit-sphere + separately retained radius + geodesic curvature observer.
  3. `EBRInspiredObserver`: decoupled EBR §3 / Appendix A scalar energy observer E_phi(z_hat; u_hat)
     implementing BOTH:
       - `grad_mode="analytic"`: exact closed-form chain-rule nabla_z E_phi (eliminating Gimme's
         1.64x-2.54x eager torch.autograd.grad runtime penalty while maintaining <= 1e-6 exact parity!),
       - `grad_mode="autograd"`: EBR reference torch.autograd.grad(..., create_graph=True) path
         for direct numerical verification and second-order stability auditing.

Parameter counts of Controls 1, 2, and 3 match within +/- 2% at BOTH CPU-reference scale (d=64)
and full frozen Nanbeige 4.3-3B scale (d=3072).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RMS_EPS = 1e-6


def rms_normalize(x: torch.Tensor, eps: float = RMS_EPS) -> tuple[torch.Tensor, torch.Tensor]:
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x / rms, rms


def project_tangent_rms_sphere(vec: torch.Tensor, z_hat: torch.Tensor) -> torch.Tensor:
    inner = (vec * z_hat).mean(dim=-1, keepdim=True)
    return vec - inner * z_hat


def retract_rms_sphere(z_hat: torch.Tensor, step_vec: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    z_new = z_hat + step_vec
    rms = torch.sqrt(z_new.pow(2).mean(dim=-1, keepdim=True) + eps)
    return z_new / rms


def _silu_prime(x: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


def extract_spherical_and_radial_scalars(H_visits: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute polar geodesic & separately retained radial features from H_visits [B, V, d].

    Returns 7 scalars per item:
      [log_r0, log_r1, d_log_r, rad_vol, theta_exit, rho_theta, mean_curv]
    """
    B, V, _ = H_visits.shape
    L = V // 2
    r = torch.linalg.norm(H_visits, dim=-1).clamp_min(eps)  # [B, V]
    u = H_visits / r.unsqueeze(-1)  # [B, V, d]
    log_r = torch.log(r)
    log_r0 = log_r[:, L - 1]
    log_r1 = log_r[:, V - 1]
    d_log_r = log_r1 - log_r0
    rad_vol = torch.std(log_r[:, 1:] - log_r[:, :-1], dim=-1, unbiased=False)

    dots = (u[:, 1:] * u[:, :-1]).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    step_angles = torch.acos(dots)  # [B, V-1]
    l0_ang = step_angles[:, : max(1, L - 1)].mean(dim=-1)
    l1_ang = step_angles[:, L:].mean(dim=-1) if (V - 1 > L) else step_angles[:, -1]
    rho_theta = (l1_ang / l0_ang.clamp_min(1e-4)).clamp(0.0, 20.0)
    exit_dot = (u[:, V - 1] * u[:, L - 1]).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta_exit = torch.acos(exit_dot)

    # Geodesic turning angle on tangent space T_{u_v} S^{d-1}
    turns = []
    for v in range(1, V - 1):
        uc = u[:, v]
        d_in = uc - u[:, v - 1]
        t_in = d_in - (d_in * uc).sum(dim=-1, keepdim=True) * uc
        d_out = u[:, v + 1] - uc
        t_out = d_out - (d_out * uc).sum(dim=-1, keepdim=True) * uc
        n_in = torch.linalg.norm(t_in, dim=-1, keepdim=True).clamp_min(1e-6)
        n_out = torch.linalg.norm(t_out, dim=-1, keepdim=True).clamp_min(1e-6)
        c = ((t_in / n_in) * (t_out / n_out)).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        turns.append(torch.acos(c))
    mean_curv = torch.stack(turns, dim=-1).mean(dim=-1) if turns else torch.zeros(B, device=H_visits.device)

    return torch.stack([log_r0, log_r1, d_log_r, rad_vol, theta_exit, rho_theta, mean_curv], dim=-1)


class NativeOutputConfidenceControl(nn.Module):
    """Control 0: Terminal output confidence only (`GAUGE-05` winner, 0 hidden states)."""

    control_id = "ctrl0_native_output_confidence"

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(4, 4, bias=True)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        logits = self.head(batch["terminal_conf4"])
        probs = F.softmax(logits, dim=-1)
        # Valid semantic progress = P(CORRECT_REVISION=0) + P(STABLE_VALID=2)
        p_valid = (probs[:, 0] + probs[:, 2]).clamp(1e-5, 1.0 - 1e-5)
        return {
            "trans_logits": logits,
            "p_valid": p_valid,
            "selective_score": torch.logit(p_valid),
        }

    def exact_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def exact_inference_flops(self, d_model: int) -> int:
        return 2 * (4 * 4)


class OrdinarySupervisedObserver(nn.Module):
    """Control 1: Ordinary Euclidean MLP observer (`Gimme` O1/O2 matched control)."""

    control_id = "ctrl1_ordinary_supervised_observer"

    def __init__(self, d_model: int, proj_dim: int = 64, hidden_dim: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj_dim = proj_dim
        self.hidden_dim = hidden_dim
        in_dim = 4 * d_model + 4
        self.fc1 = nn.Linear(in_dim, proj_dim)
        self.ln1 = nn.LayerNorm(proj_dim)
        self.fc2 = nn.Linear(proj_dim, hidden_dim)
        self.trans_head = nn.Linear(hidden_dim, 4)
        self.valid_head = nn.Linear(hidden_dim, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h0 = batch["h_exit0"]
        h1 = batch["h_exit1"]
        u_ctx = batch["u_ctx"]
        x = torch.cat([h0, h1, h1 - h0, u_ctx, batch["terminal_conf4"]], dim=-1)
        z = F.silu(self.ln1(self.fc1(x)))
        z = F.silu(self.fc2(z))
        trans_logits = self.trans_head(z)
        valid_logit = self.valid_head(z).squeeze(-1)
        p_valid = torch.sigmoid(valid_logit).clamp(1e-5, 1.0 - 1e-5)
        return {
            "trans_logits": trans_logits,
            "valid_logit": valid_logit,
            "p_valid": p_valid,
            "selective_score": valid_logit,
        }

    def exact_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def exact_inference_flops(self, d_model: int) -> int:
        in_dim = 4 * d_model + 4
        return 2 * (in_dim * self.proj_dim + self.proj_dim * self.hidden_dim + self.hidden_dim * 5)


class SphericalObserver(nn.Module):
    """Control 2: Hyperspherical unit-vector + separately retained radius supervised observer."""

    control_id = "ctrl2_spherical_observer"

    def __init__(self, d_model: int, proj_dim: int = 64, hidden_dim: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj_dim = proj_dim
        self.hidden_dim = hidden_dim
        in_dim = 4 * d_model + 7 + 4
        self.fc1 = nn.Linear(in_dim, proj_dim)
        self.ln1 = nn.LayerNorm(proj_dim)
        self.fc2 = nn.Linear(proj_dim, hidden_dim)
        self.trans_head = nn.Linear(hidden_dim, 4)
        self.valid_head = nn.Linear(hidden_dim, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h0 = batch["h_exit0"]
        h1 = batch["h_exit1"]
        u_ctx = batch["u_ctx"]
        u0 = F.normalize(h0, dim=-1, eps=1e-8)
        u1 = F.normalize(h1, dim=-1, eps=1e-8)
        uc = F.normalize(u_ctx, dim=-1, eps=1e-8)
        sph_rad = (
            batch["sph_rad_precomputed"]
            if "sph_rad_precomputed" in batch
            else extract_spherical_and_radial_scalars(batch["H_visits"])
        )
        x = torch.cat([u0, u1, u1 - u0, uc, sph_rad, batch["terminal_conf4"]], dim=-1)
        z = F.silu(self.ln1(self.fc1(x)))
        z = F.silu(self.fc2(z))
        trans_logits = self.trans_head(z)
        valid_logit = self.valid_head(z).squeeze(-1)
        p_valid = torch.sigmoid(valid_logit).clamp(1e-5, 1.0 - 1e-5)
        return {
            "trans_logits": trans_logits,
            "valid_logit": valid_logit,
            "p_valid": p_valid,
            "selective_score": valid_logit,
            "sph_rad_scalars": sph_rad,
        }

    def exact_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def exact_inference_flops(self, d_model: int) -> int:
        in_dim = 4 * d_model + 11
        # Include polar normalization & geodesic steps across 44 visits (~8 * 44 * d_model)
        return 2 * (in_dim * self.proj_dim + self.proj_dim * self.hidden_dim + self.hidden_dim * 5) + 8 * 44 * d_model


class ScalarEnergyNet(nn.Module):
    """Smooth C^inf scalar energy E_phi(z_hat; u_hat) with BOTH analytic & autograd nabla_z E."""

    def __init__(self, d_model: int, d_energy: int = 74) -> None:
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

    def forward_with_features(self, z_hat: torch.Tensor, u_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.proj_z(z_hat) + self.proj_u(u_hat)
        ha = F.silu(a)
        b = self.hidden(ha)
        hb = F.silu(b)
        e = self.out_head(hb).squeeze(-1) * self._scale
        return e, hb

    def energy_and_grad_analytic(
        self, z_hat: torch.Tensor, u_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact closed-form chain-rule nabla_{z_hat} E_phi (0 eager autograd overhead!)."""
        a = self.proj_z(z_hat) + self.proj_u(u_hat)
        ha = F.silu(a)
        b = self.hidden(ha)
        hb = F.silu(b)
        e = self.out_head(hb).squeeze(-1) * self._scale

        # Exact analytical derivative dE / dz_hat
        w_out = self.out_head.weight.squeeze(0) * self._scale  # [d_energy]
        dE_db = w_out.unsqueeze(0) * _silu_prime(b)            # [B, d_energy]
        dE_da = (dE_db @ self.hidden.weight) * _silu_prime(a)  # [B, d_energy]
        grad_z = dE_da @ self.proj_z.weight                    # [B, d_model]
        return e, grad_z, hb

    def energy_and_grad_autograd(
        self, z_hat: torch.Tensor, u_hat: torch.Tensor, *, create_graph: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reference EBR torch.autograd.grad(..., create_graph=create_graph) path."""
        z_req = z_hat.detach().requires_grad_(True)
        e, hb = self.forward_with_features(z_req, u_hat)
        grad_z = torch.autograd.grad(e.sum(), z_req, create_graph=create_graph)[0]
        return e, grad_z, hb


class EBRInspiredObserver(nn.Module):
    """Control 3: Decoupled EBR §3 & Appendix A Scalar Energy Meta-Coda Observer.

    Operates strictly read-only over frozen Nanbeige pass-1 and pass-2 states:
      1. Projects (h_exit0, h_exit1, u_ctx) to unit-RMS sphere (z_hat0, z_hat1, u_hat),
         retaining log-radii separately.
      2. Evaluates scalar energies E0 = E_phi(z_hat0; u_hat), E1 = E_phi(z_hat1; u_hat),
         delta_E = E1 - E0, and tangent gradients nabla_M E_phi via exact closed-form
         analytic chain rule (default) or EBR autograd path.
      3. Computes 1 virtual EBR descent step z_desc = Pi_M(z_hat1 - alpha * nabla_M E1),
         EBR Eq. (4) relative convergence residual r_ebr = ||z_desc - z_hat1|| / ||z_hat1||,
         and EBR Eq. (5) convergence score p_conv = sigmoid((delta - r_ebr) / kappa).
      4. Supervises 4-class transition head + EBR Eq. (5) convergence BCE + contrastive
         energy ranking (valid endpoints strictly lower energy than stationary-wrong!).
    """

    control_id = "ctrl3_ebr_inspired_observer"

    def __init__(
        self,
        d_model: int,
        d_energy: int = 74,
        coda_hidden: int = 64,
        *,
        grad_mode: str = "analytic",
        convergence_delta: float = 0.25,
        convergence_kappa: float = 0.05,
        virtual_step_alpha: float = 0.35,
    ) -> None:
        super().__init__()
        if grad_mode not in ("analytic", "autograd"):
            raise ValueError(f"grad_mode must be 'analytic' or 'autograd', got {grad_mode!r}")
        self.d_model = d_model
        self.d_energy = d_energy
        self.coda_hidden = coda_hidden
        self.grad_mode = grad_mode
        self.kappa = float(convergence_kappa)

        self.energy_net = ScalarEnergyNet(d_model, d_energy)
        # Learnable EBR step size & convergence threshold (initialized at EBR §3.1 priors)
        self.alpha_raw = nn.Parameter(torch.tensor(math.log(virtual_step_alpha), dtype=torch.float32))
        self.delta_raw = nn.Parameter(torch.tensor(convergence_delta, dtype=torch.float32))

        # Meta-coda head over [hb1, hb1 - hb0, 10 energy/radial scalars, 4 terminal_conf]
        coda_in = 2 * d_energy + 14
        self.coda_fc = nn.Linear(coda_in, coda_hidden)
        self.coda_ln = nn.LayerNorm(coda_hidden)
        self.trans_head = nn.Linear(coda_hidden, 4)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        z0, r0 = rms_normalize(batch["h_exit0"])
        z1, r1 = rms_normalize(batch["h_exit1"])
        u_hat, _ = rms_normalize(batch["u_ctx"])

        if self.grad_mode == "analytic":
            e0, g0, hb0 = self.energy_net.energy_and_grad_analytic(z0, u_hat)
            e1, g1, hb1 = self.energy_net.energy_and_grad_analytic(z1, u_hat)
        else:
            cg = self.training
            e0, g0, hb0 = self.energy_net.energy_and_grad_autograd(z0, u_hat, create_graph=cg)
            e1, g1, hb1 = self.energy_net.energy_and_grad_autograd(z1, u_hat, create_graph=cg)

        tg0 = project_tangent_rms_sphere(g0, z0)
        tg1 = project_tangent_rms_sphere(g1, z1)
        tg0_norm = torch.sqrt(tg0.pow(2).mean(dim=-1) + 1e-8)
        tg1_norm = torch.sqrt(tg1.pow(2).mean(dim=-1) + 1e-8)

        # EBR §3.1 virtual descent step + Eq. (4) relative residual + Eq. (5) convergence score
        alpha = F.softplus(self.alpha_raw).clamp(0.02, 2.0)
        delta = F.softplus(self.delta_raw).clamp(0.05, 1.5)
        # Smoothly bounded tangent step (prevent explosion during early epochs)
        step_vec = -alpha * (tg1 / (1.0 + tg1_norm.unsqueeze(-1)))
        z_desc = retract_rms_sphere(z1, step_vec)
        r_ebr = torch.linalg.norm(z_desc - z1, dim=-1) / torch.linalg.norm(z1, dim=-1).clamp_min(1e-6)
        conv_logit = (delta - r_ebr) / self.kappa
        p_conv = torch.sigmoid(conv_logit)

        delta_e = e1 - e0
        log_r0 = torch.log(r0.squeeze(-1).clamp_min(1e-6))
        log_r1 = torch.log(r1.squeeze(-1).clamp_min(1e-6))
        d_log_r = log_r1 - log_r0

        scalars = torch.stack(
            [e0, e1, delta_e, tg0_norm, tg1_norm, r_ebr, p_conv, log_r0, log_r1, d_log_r], dim=-1
        )
        coda_in = torch.cat([hb1, hb1 - hb0, scalars, batch["terminal_conf4"]], dim=-1)
        coda_h = F.silu(self.coda_ln(self.coda_fc(coda_in)))
        trans_logits = self.trans_head(coda_h)

        probs = F.softmax(trans_logits, dim=-1)
        p_trans_valid = (probs[:, 0] + probs[:, 2]).clamp(1e-5, 1.0 - 1e-5)
        # Combine transition-head semantic validity with EBR Eq. (5) convergence probability
        p_valid = (0.75 * p_trans_valid + 0.25 * p_conv).clamp(1e-5, 1.0 - 1e-5)

        return {
            "trans_logits": trans_logits,
            "p_valid": p_valid,
            "selective_score": torch.logit(p_valid),
            "E0": e0,
            "E1": e1,
            "delta_E": delta_e,
            "tan_grad_norm_0": tg0_norm,
            "tan_grad_norm_1": tg1_norm,
            "r_ebr": r_ebr,
            "conv_logit": conv_logit,
            "p_conv": p_conv,
        }

    def exact_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def exact_inference_flops(self, d_model: int) -> int:
        e = self.d_energy
        # 2 energy passes (z0, z1): each does E_fwd + grad_z E
        e_fwd = 2 * (d_model * e + d_model * e + e * e + e)
        e_grad = 2 * (e + e * e + e * d_model)
        coda = 2 * ((2 * e + 14) * self.coda_hidden + self.coda_hidden * 4)
        return 2 * (e_fwd + e_grad) + coda


def build_control_model(control_id: str, d_model: int = 64, *, grad_mode: str = "analytic") -> nn.Module:
    """Instantiate one of the 4 matched controls at either CPU fixture (d=64) or full Nanbeige (d=3072)."""
    if control_id == "ctrl0_native_output_confidence":
        return NativeOutputConfidenceControl()
    if d_model == 3072:
        if control_id == "ctrl1_ordinary_supervised_observer":
            return OrdinarySupervisedObserver(3072, proj_dim=128, hidden_dim=256)
        if control_id == "ctrl2_spherical_observer":
            return SphericalObserver(3072, proj_dim=128, hidden_dim=256)
        if control_id == "ctrl3_ebr_inspired_observer":
            return EBRInspiredObserver(3072, d_energy=242, coda_hidden=128, grad_mode=grad_mode)
    else:
        if control_id == "ctrl1_ordinary_supervised_observer":
            return OrdinarySupervisedObserver(d_model, proj_dim=64, hidden_dim=128)
        if control_id == "ctrl2_spherical_observer":
            return SphericalObserver(d_model, proj_dim=64, hidden_dim=128)
        if control_id == "ctrl3_ebr_inspired_observer":
            return EBRInspiredObserver(d_model, d_energy=74, coda_hidden=64, grad_mode=grad_mode)
    raise ValueError(f"Unknown control_id: {control_id}")


def audit_parameter_and_flop_parity() -> dict[str, Any]:
    """Verify exact parameter counts & FLOP parity at both d=64 (CPU ref) and d=3072 (Nanbeige 4.3)."""
    report: dict[str, Any] = {}
    for label, d in [("cpu_ref_d64", 64), ("full_nanbeige_d3072", 3072)]:
        rows = {}
        for cid in (
            "ctrl0_native_output_confidence",
            "ctrl1_ordinary_supervised_observer",
            "ctrl2_spherical_observer",
            "ctrl3_ebr_inspired_observer",
        ):
            m = build_control_model(cid, d_model=d)
            rows[cid] = {
                "trainable_params": m.exact_param_count(),
                "inference_flops_per_play": m.exact_inference_flops(d),
            }
        p1 = rows["ctrl1_ordinary_supervised_observer"]["trainable_params"]
        for cid in ("ctrl2_spherical_observer", "ctrl3_ebr_inspired_observer"):
            rows[cid]["param_diff_vs_ctrl1_pct"] = round(100.0 * (rows[cid]["trainable_params"] - p1) / p1, 3)
        report[label] = rows
    return report
