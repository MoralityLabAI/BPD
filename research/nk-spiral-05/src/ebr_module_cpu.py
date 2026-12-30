"""Self-contained CPU-only frozen PosGateInterPassEBRModule loader for NK-SPIRAL-05 (0 MiB GPU VRAM).

Exact mathematical reproduction of NB-EBR-POSGATE-AB-01 (`arm2b_ebr_lm_only__pos_scalar`) Riemannian
unit-RMS-sphere energy-descent inter-pass module (`d_model=3072`, `d_energy=384`, `K=3` steps,
strictly positive scalar gate `g = tanh(p_eps(gamma))`, `eps=2e-4`), strictly frozen (`eval()`,
`requires_grad_(False)`).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

RMS_EPS = 1e-6
POS_GATE_EPS = 2e-4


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


def smooth_positive_ramp(gamma: torch.Tensor, eps: float = POS_GATE_EPS) -> torch.Tensor:
    eps2_x4 = 4.0 * float(eps) * float(eps)
    eps2_x2 = 2.0 * float(eps) * float(eps)
    rad = torch.sqrt(gamma * gamma + eps2_x4)
    pos_branch = 0.5 * (gamma + rad)
    neg_branch = eps2_x2 / (rad - gamma).clamp_min(1e-30)
    return torch.where(gamma >= 0.0, pos_branch, neg_branch)


class CausalScalarEnergyNet(nn.Module):
    def __init__(self, d_model: int, d_energy: int = 384) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_energy = d_energy
        self.proj_z = nn.Linear(d_model, d_energy, bias=True)
        self.proj_u = nn.Linear(d_model, d_energy, bias=False)
        self.hidden = nn.Linear(d_energy, d_energy, bias=True)
        self.out_head = nn.Linear(d_energy, 1, bias=False)
        self._scale = 1.0 / math.sqrt(float(d_energy))

    def forward_energy(self, z_hat: torch.Tensor, u_hat: torch.Tensor) -> torch.Tensor:
        a = self.proj_z(z_hat) + self.proj_u(u_hat)
        b = self.hidden(F.silu(a))
        return self.out_head(F.silu(b)).squeeze(-1) * self._scale

    def energy_and_grad_analytic(self, z_hat: torch.Tensor, u_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.proj_z(z_hat) + self.proj_u(u_hat)
        ha = F.silu(a)
        b = self.hidden(ha)
        hb = F.silu(b)
        e = self.out_head(hb).squeeze(-1) * self._scale
        w_out = self.out_head.weight.squeeze(0) * self._scale
        dE_db = w_out * _silu_prime(b)
        dE_da = torch.matmul(dE_db, self.hidden.weight) * _silu_prime(a)
        grad_z = torch.matmul(dE_da, self.proj_z.weight)
        return e, grad_z


class FrozenPosScalarEBRModule(nn.Module):
    """Frozen Riemannian unit-RMS-sphere Inter-Pass EBR module (`pos_scalar` gate)."""

    def __init__(
        self,
        d_model: int = 3072,
        d_energy: int = 384,
        num_steps: int = 3,
        pos_gate_eps: float = POS_GATE_EPS,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_energy = int(d_energy)
        self.num_steps = int(num_steps)
        self.pos_gate_eps = float(pos_gate_eps)
        self.energy_net = CausalScalarEnergyNet(self.d_model, self.d_energy)
        self.raw_step_sizes = nn.Parameter(torch.zeros(self.num_steps, dtype=torch.float32))
        self.delta_conv = nn.Parameter(torch.tensor(0.08, dtype=torch.float32))
        self.gamma_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.verif_head = nn.Sequential(
            nn.Linear(6, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    @torch.no_grad()
    def forward(self, h_1: torch.Tensor, h_mid: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        orig_dtype = h_1.dtype
        h1_f = h_1.float()
        hm_f = h_mid.float()
        z0, r1 = rms_normalize(h1_f)
        u_hat, _ = rms_normalize(hm_f)

        z = z0
        e0 = None
        alphas = F.softplus(self.raw_step_sizes)
        for k in range(self.num_steps):
            e_k, grad_eucl = self.energy_net.energy_and_grad_analytic(z, u_hat)
            if k == 0:
                e0 = e_k
            grad_riem = float(self.d_model) * grad_eucl
            g_tan = project_tangent_rms_sphere(grad_riem, z)
            g_safe = g_tan / torch.sqrt(g_tan.pow(2).mean(dim=-1, keepdim=True) + 1.0)
            z = retract_rms_sphere(z, -alphas[k] * g_safe)

        assert e0 is not None
        e_final = self.energy_net.forward_energy(z, u_hat)
        gate = torch.tanh(smooth_positive_ramp(self.gamma_gate, eps=self.pos_gate_eps)).float()
        delta_h = gate * r1 * (z - z0)
        h1_prime = h_1 + delta_h.to(orig_dtype)
        rel_dh = torch.linalg.norm(delta_h, dim=-1) / torch.linalg.norm(h1_f, dim=-1).clamp_min(1e-6)
        return h1_prime, {"e0": e0, "e_final": e_final, "delta_e": e_final - e0, "rel_delta_h": rel_dh}


def load_frozen_pos_scalar_ebr(pt_path: Path) -> tuple[FrozenPosScalarEBRModule, dict[str, Any]]:
    file_sha256 = hashlib.sha256(pt_path.read_bytes()).hexdigest()
    ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    assert str(ck["gate_mode"]) == "pos_scalar", f"Expected pos_scalar gate, got {ck['gate_mode']}"
    mod = FrozenPosScalarEBRModule(
        d_model=int(ck["d_model"]),
        d_energy=int(ck["d_energy"]),
        num_steps=int(ck["num_steps"]),
        pos_gate_eps=float(ck["pos_gate_eps"]),
    )
    mod.load_state_dict(ck["state_dict"], strict=True)
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    meta = {
        "checkpoint_file": pt_path.name,
        "checkpoint_sha256": file_sha256,
        "study_id": str(ck.get("study_id", "")),
        "arm": str(ck.get("arm", "")),
        "regime_mode": str(ck.get("regime_mode", "")),
        "seed": int(ck.get("seed", 0)),
        "best_epoch": int(ck.get("best_epoch", 0)),
        "d_model": int(ck["d_model"]),
        "d_energy": int(ck["d_energy"]),
        "num_steps": int(ck["num_steps"]),
        "gate_mode": str(ck["gate_mode"]),
        "param_count": int(sum(p.numel() for p in mod.parameters())),
        "effective_gate_scalar": round(float(torch.tanh(smooth_positive_ramp(mod.gamma_gate, eps=mod.pos_gate_eps)).item()), 6),
    }
    return mod, meta
