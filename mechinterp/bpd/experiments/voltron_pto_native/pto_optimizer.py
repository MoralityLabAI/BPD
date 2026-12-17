"""Stage F: Native Policy Temperature Optimisation (PTO) on real activation traces and optimizer displacements."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_protected_subspace(
    activations: torch.Tensor,
    rank: int = 16,
) -> tuple[torch.Tensor, list[float]]:
    """Construct orthonormal protected-domain input subspace U_P [d, rank] from real activation traces."""
    x = activations.detach().to(torch.float64)
    if x.ndim != 2:
        x = x.reshape(-1, x.shape[-1])
    xc = x - x.mean(dim=0, keepdim=True)
    _, s, vt = torch.linalg.svd(xc, full_matrices=False)
    k = max(1, min(rank, vt.shape[0], vt.shape[1]))
    total_e = float((s * s).sum().clamp_min(1e-12).item())
    explained = [float((s[: i + 1] ** 2).sum().item() / total_e) for i in range(k)]
    return vt[:k, :].T.contiguous().float(), explained


def sample_random_orthonormal_subspace(dim: int, rank: int, seed: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Haar-random orthonormal subspace control matching U_P shape [dim, rank]."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn((dim, rank), generator=g, dtype=torch.float64)
    q, _ = torch.linalg.qr(mat)
    return q.to(device=device, dtype=torch.float32)


class SphericalZonePartition(nn.Module):
    """Spherical e-means (unit-hypersphere k-means) zone assignment over hidden traces."""

    def __init__(self, centroids: torch.Tensor):
        super().__init__()
        self.register_buffer("centroids", F.normalize(centroids.float(), dim=-1))

    @classmethod
    def fit(cls, activations: torch.Tensor, n_zones: int = 8, iters: int = 20, seed: int = 20261207) -> "SphericalZonePartition":
        x = F.normalize(activations.detach().float().reshape(-1, activations.shape[-1]), dim=-1)
        g = torch.Generator(device="cpu").manual_seed(seed)
        k = min(n_zones, x.shape[0])
        perm = torch.randperm(x.shape[0], generator=g)[:k]
        c = x[perm].clone()
        for _ in range(iters):
            sim = x @ c.T
            assign = sim.argmax(dim=-1)
            new_c = []
            for j in range(k):
                m = assign == j
                if m.any():
                    new_c.append(F.normalize(x[m].mean(dim=0), dim=-1))
                else:
                    new_c.append(c[j])
            c = torch.stack(new_c, dim=0)
        return cls(c)

    def zone_proximity(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hn = F.normalize(h.float(), dim=-1)
        sim = hn @ self.centroids.to(hn.device).T
        max_sim, zone_idx = sim.max(dim=-1)
        return zone_idx, max_sim


class EntropyRegulatedTempField(nn.Module):
    """Input-dependent bounded inverse-temperature field beta_phi(h) in [beta_min, beta_max]."""

    def __init__(self, width: int, beta_min: float = 0.25, beta_max: float = 4.0):
        super().__init__()
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.proj = nn.Linear(width, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        s = torch.sigmoid(self.proj(h.float()))
        log_b = math.log(self.beta_min) + s * (math.log(self.beta_max) - math.log(self.beta_min))
        return torch.exp(log_b)


def fold_ridge_head(
    base_weight: torch.Tensor,
    h_features: torch.Tensor,
    residual_targets: torch.Tensor,
    subspace_perp_basis: torch.Tensor | None = None,
    lam: float = 100.0,
) -> torch.Tensor:
    """Float64 ridge readout folding restricted optionally to protected-orthogonal directions."""
    xf = h_features.detach().to(torch.float64)
    yf = residual_targets.detach().to(torch.float64)
    if subspace_perp_basis is not None:
        u = subspace_perp_basis.to(torch.float64).to(xf.device)
        # Keep only component orthogonal to U_P
        xf = xf - (xf @ u) @ u.T
    eye = torch.eye(xf.shape[1], dtype=torch.float64, device=xf.device)
    delta_w_t = torch.linalg.solve(xf.T @ xf + lam * eye, xf.T @ yf)  # [d_in, d_out]
    return (base_weight.detach().to(torch.float64) + delta_w_t.T).to(base_weight.dtype)


@dataclass
class StepProjectionStats:
    raw_disp_norm: float
    prot_disp_before: float
    prot_disp_after: float
    perp_disp_norm: float
    opt_m_prot_ratio: float
    opt_v_prot_ratio: float
    proj_coeff: float


def step_with_displacement_projection(
    optimizer: torch.optim.Optimizer,
    projected_params: list[torch.nn.Parameter],
    subspace_u: torch.Tensor | None,
    mode: str,
    soft_alpha: float = 0.85,
    trust_radius: float = 0.015,
    zone_sim: float = 1.0,
) -> StepProjectionStats:
    """Apply AdamW step, then project *actual displacement* (incl. momentum & weight decay) out of U_P."""
    prev = {p: p.data.detach().clone() for p in projected_params}
    optimizer.step()

    if subspace_u is None or mode in ("adamw", "learned_temp"):
        raw_sq = 0.0
        for p in projected_params:
            d = p.data - prev[p]
            raw_sq += float((d.float() ** 2).sum().item())
        return StepProjectionStats(
            raw_disp_norm=math.sqrt(raw_sq),
            prot_disp_before=0.0,
            prot_disp_after=0.0,
            perp_disp_norm=math.sqrt(raw_sq),
            opt_m_prot_ratio=0.0,
            opt_v_prot_ratio=0.0,
            proj_coeff=0.0,
        )

    u = subspace_u.to(device=projected_params[0].device, dtype=torch.float32)
    alpha = 0.0
    if mode in ("hard_proj", "random_subspace_ctrl", "shuffled_subspace_ctrl", "trust_region"):
        alpha = 1.0
    elif mode == "soft_proj":
        alpha = soft_alpha
    elif mode in ("adaptive_proj", "combined_pto"):
        # Stronger protection when current batch activations align closely with protected zones
        alpha = min(1.0, max(0.5, 0.65 + 0.35 * max(0.0, zone_sim)))
    else:
        raise ValueError(f"Unknown projection mode: {mode}")

    raw_sq = prot_before_sq = prot_after_sq = perp_sq = 0.0
    m_prot_sq = m_tot_sq = v_prot_sq = v_tot_sq = 0.0

    with torch.no_grad():
        for p in projected_params:
            disp = (p.data - prev[p]).float()
            raw_sq += float((disp * disp).sum().item())
            if disp.ndim == 2 and disp.shape[1] == u.shape[0]:
                # Project input dimension (columns) orthogonal to protected subspace U_P
                disp_prot = (disp @ u) @ u.T
            elif disp.ndim == 1 and disp.shape[0] == u.shape[0]:
                disp_prot = (disp @ u) * u.T
                disp_prot = disp_prot.sum(dim=0) if disp_prot.ndim > 1 else disp_prot
            elif disp.ndim == 2 and disp.shape[0] == u.shape[0]:
                disp_prot = u @ (u.T @ disp)
            else:
                disp_prot = torch.zeros_like(disp)

            disp_perp = disp - disp_prot
            prot_before_sq += float((disp_prot * disp_prot).sum().item())
            perp_sq += float((disp_perp * disp_perp).sum().item())

            if mode == "trust_region":
                p_norm = disp_prot.norm().clamp_min(1e-12)
                if float(p_norm.item()) > trust_radius:
                    kept_prot = disp_prot * (trust_radius / p_norm)
                else:
                    kept_prot = disp_prot * 0.1
            else:
                kept_prot = (1.0 - alpha) * disp_prot

            new_disp = disp_perp + kept_prot
            p.data.copy_((prev[p].float() + new_disp).to(p.dtype))
            prot_after_sq += float((kept_prot * kept_prot).sum().item())

            st = optimizer.state.get(p, {})
            if "exp_avg" in st and disp.ndim == 2 and disp.shape[1] == u.shape[0]:
                m = st["exp_avg"].float()
                v = st["exp_avg_sq"].float()
                mp = (m @ u) @ u.T
                vp = (v @ u) @ u.T
                m_prot_sq += float((mp * mp).sum().item())
                m_tot_sq += float((m * m).sum().clamp_min(1e-12).item())
                v_prot_sq += float((vp * vp).sum().item())
                v_tot_sq += float((v * v).sum().clamp_min(1e-12).item())

    return StepProjectionStats(
        raw_disp_norm=round(math.sqrt(raw_sq), 6),
        prot_disp_before=round(math.sqrt(prot_before_sq), 6),
        prot_disp_after=round(math.sqrt(prot_after_sq), 6),
        perp_disp_norm=round(math.sqrt(perp_sq), 6),
        opt_m_prot_ratio=round(math.sqrt(m_prot_sq / max(m_tot_sq, 1e-12)), 4) if m_tot_sq > 0 else 0.0,
        opt_v_prot_ratio=round(math.sqrt(v_prot_sq / max(v_tot_sq, 1e-12)), 4) if v_tot_sq > 0 else 0.0,
        proj_coeff=round(alpha, 4),
    )
