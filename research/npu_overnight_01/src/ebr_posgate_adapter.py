"""BPD #477 (b981a86046de76f0ebfa931cc6a257aa907020be) Qualified Positive Scalar EBR Gate Adapter.

Loads the exact qualified frozen BF16 `arm2b_ebr_lm_only__pos_scalar` checkpoint on CPU
(`0 MiB` discrete GPU VRAM, `requires_grad_(False)`), enforces `gate_mode == "pos_scalar"`,
strict positivity `0 < g < 1`, and exposes full EBR telemetry (`e0`, `e_final`, `delta_e`,
`r_ebr`, `theta_graft`, `rel_delta_h`, `p_conv`, `verif_logit`) for genuine verifier-bound
inter-pass Loop-0 -> Loop-1 interventions on Nanbeige4.3-3B XDNA2 NPU.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

BPD_477_COMMIT = "b981a86046de76f0ebfa931cc6a257aa907020be"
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
    """Cancellation-free smooth positive ramp: 0.5 * (gamma + sqrt(gamma^2 + 4*eps^2))."""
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

    def energy_and_grad_analytic(
        self, z_hat: torch.Tensor, u_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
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


class QualifiedPosScalarEBRGate(nn.Module):
    """Frozen BPD #477 `pos_scalar` Inter-Pass EBR Gate (`d=3072, d_energy=384, K=3`)."""

    def __init__(
        self,
        d_model: int = 3072,
        d_energy: int = 384,
        num_steps: int = 3,
        kappa: float = 0.05,
        pos_gate_eps: float = POS_GATE_EPS,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_energy = int(d_energy)
        self.num_steps = int(num_steps)
        self.kappa = float(kappa)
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

    def effective_gate_scalar(self) -> float:
        with torch.no_grad():
            g = float(torch.tanh(smooth_positive_ramp(self.gamma_gate, eps=self.pos_gate_eps)).item())
        return g

    @torch.no_grad()
    def forward(
        self,
        h_1: torch.Tensor,
        h_mid: torch.Tensor,
        *,
        disable_gate: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        orig_dtype = h_1.dtype
        h1_f = h_1.float()
        hm_f = h_mid.float()
        z0, r1 = rms_normalize(h1_f)
        u_hat, _ = rms_normalize(hm_f)

        z = z0
        e0: torch.Tensor | None = None
        last_step_norm = torch.zeros(h_1.shape[:-1], dtype=torch.float32, device=h_1.device)
        alphas = F.softplus(self.raw_step_sizes)

        for k in range(self.num_steps):
            e_k, grad_eucl = self.energy_net.energy_and_grad_analytic(z, u_hat)
            if k == 0:
                e0 = e_k
            grad_riem = float(self.d_model) * grad_eucl
            g_tan = project_tangent_rms_sphere(grad_riem, z)
            g_safe = g_tan / torch.sqrt(g_tan.pow(2).mean(dim=-1, keepdim=True) + 1.0)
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
            gate = torch.tanh(smooth_positive_ramp(self.gamma_gate, eps=self.pos_gate_eps)).float()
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
            "verif_logit": verif_logit,
        }


def load_qualified_pos_scalar_ebr(
    pt_path: Path,
    firewall: Any | None = None,
) -> tuple[QualifiedPosScalarEBRGate, dict[str, Any]]:
    """Fail-closed load of BPD #477 `arm2b_ebr_lm_only__pos_scalar` on CPU (0 MiB VRAM)."""
    if firewall is not None:
        firewall.assert_path_allowed(pt_path, role="ebr_pos_scalar_477_checkpoint", compute_sha=True)
    file_sha = hashlib.sha256(pt_path.read_bytes()).hexdigest()
    ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    gate_mode = str(ck.get("gate_mode", ""))
    if gate_mode != "pos_scalar":
        raise ValueError(f"Expected BPD #477 pos_scalar checkpoint, got gate_mode={gate_mode!r}")

    mod = QualifiedPosScalarEBRGate(
        d_model=int(ck["d_model"]),
        d_energy=int(ck["d_energy"]),
        num_steps=int(ck["num_steps"]),
        pos_gate_eps=float(ck.get("pos_gate_eps", POS_GATE_EPS)),
    )
    mod.load_state_dict(ck["state_dict"], strict=True)
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)

    g_eff = mod.effective_gate_scalar()
    if not (0.0 < g_eff < 1.0):
        raise ValueError(f"BPD #477 gate scalar out of (0, 1): {g_eff}")

    meta = {
        "bpd_pr": 477,
        "bpd_commit": BPD_477_COMMIT,
        "checkpoint_file": pt_path.name,
        "checkpoint_sha256": file_sha,
        "arm": str(ck.get("arm", "arm2b_ebr_lm_only__pos_scalar")),
        "regime_mode": str(ck.get("regime_mode", "all_regimes")),
        "seed": int(ck.get("seed", 42)),
        "best_epoch": int(ck.get("best_epoch", 0)),
        "d_model": mod.d_model,
        "d_energy": mod.d_energy,
        "num_steps": mod.num_steps,
        "gate_mode": gate_mode,
        "pos_gate_eps": mod.pos_gate_eps,
        "effective_gate_scalar": round(g_eff, 6),
        "frac_negative_channels": 0.0,
        "param_count": int(sum(p.numel() for p in mod.parameters())),
        "ebr_step_sizes_alpha": [
            round(float(x), 5) for x in F.softplus(mod.raw_step_sizes).detach().cpu().tolist()
        ],
    }
    return mod, meta
