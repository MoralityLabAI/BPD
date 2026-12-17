"""Official SADL (Supply And Demand Loss) & SIGReg implementation for JESTA-12 Stage B.

Verbatim port of SIGReg and CanonicalCapacityMatching (SADL) from the official repository:
- Repository: https://github.com/zju3dv/SADL
- Pinned commit: 45dc31a0c7019231932fe28dce28d49037a8cdda (2026-11-23)
- Paper: Sun et al., "SADL: On the Demand-Supply Geometry of Representation Collapse", arXiv:2611.21596
- Source files:
    - src/model/collapse_study/regularizers.py (SHA-256 bd39bc1dc872d71d1698fadffc6fa1409357d6f8e5deec20970ef71f21700a7e)
    - src/model/module.py (SIGReg)
    - src/model/single_baseline.py (formal defaults: mode='reference_excitation_free_energy',
      demand_alpha=0.5, ridge=1e-3, snr=9.0, eps=1e-6, output_weight=0.015, bridge_weight=0.01)
- License: MIT License (Copyright (c) 2026 Junhan Sun, Hao Zhao, and Guofeng Zhang)

MIT License Notice:
Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

OFFICIAL_SADL_PROVENANCE = {
    "repository": "https://github.com/zju3dv/SADL",
    "commit_sha": "45dc31a0c7019231932fe28dce28d49037a8cdda",
    "arxiv": "2611.21596",
    "license": "MIT",
    "license_sha256": "18050da872ba66b9323605ed190258b991f6ee4e523c1018d654df5276e71ef4",
    "regularizers_py_sha256": "bd39bc1dc872d71d1698fadffc6fa1409357d6f8e5deec20970ef71f21700a7e",
    "canonical_defaults": {
        "endpoint_regularizer": "SIGReg(knots=17, num_proj=1024)",
        "mode": "reference_excitation_free_energy",
        "demand_alpha": 0.5,
        "ridge": 1e-3,
        "snr": 9.0,
        "eps": 1e-6,
        "output_weight": 0.015,
        "bridge_weight": 0.01,
    },
}


class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian Regularizer (official zju3dv/SADL src/model/module.py)."""

    def __init__(self, knots: int = 17, num_proj: int = 1024) -> None:
        super().__init__()
        self.num_proj = int(num_proj)
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        proj32 = proj.float()
        directions = torch.randn(
            proj32.size(-1), self.num_proj, device=proj.device, dtype=torch.float32
        )
        directions = directions / directions.norm(p=2, dim=0).clamp_min(1e-8)
        x_t = (proj32 @ directions).unsqueeze(-1) * self.t
        error = (
            (x_t.cos().mean(-3) - self.phi).square()
            + x_t.sin().mean(-3).square()
        )
        statistic = (error @ self.weights) * proj32.size(-2)
        return statistic.mean().to(dtype=proj.dtype)


def _check_positive_slogdet(sign: torch.Tensor, message: str) -> None:
    if not bool((sign > 0).detach()):
        raise FloatingPointError(message)


def _aligned_joint_samples(
    h_cls: torch.Tensor, projected_latents: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten matching (batch, time) samples. h_cls is [B, T, D_h], projected_latents is [T, B, D_z]."""
    if h_cls.ndim != 3 or projected_latents.ndim != 3:
        raise ValueError("Joint h/z regularizers require rank-3 representations")
    z_batch_first = projected_latents.transpose(0, 1)
    if h_cls.shape[:2] != z_batch_first.shape[:2]:
        raise ValueError(
            "h_cls and projected_latents must describe the same batch/time samples: "
            f"got {tuple(h_cls.shape)} and {tuple(projected_latents.shape)}"
        )
    return (
        h_cls.reshape(-1, h_cls.size(-1)).float(),
        z_batch_first.reshape(-1, z_batch_first.size(-1)).float(),
    )


def canonical_capacity_fraction(
    h_cls: torch.Tensor,
    projected_latents: torch.Tensor,
    *,
    ridge: float = 1e-3,
    snr: float = 9.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transmission capacity k_tr = C_tr(H, sg(Z)) via relative-ridge regularized CCA.

    Critical detail preserved from zju3dv/SADL: scale_h participates in autograd so the
    relative ridge does not introduce a spurious radial H-norm inflation gradient.
    """
    if not 0 < ridge < 1 or snr <= 0 or eps <= 0:
        raise ValueError("Invalid canonical-capacity parameters")
    h, z = _aligned_joint_samples(h_cls, projected_latents)
    if h.size(0) < 2:
        raise ValueError("Canonical capacity requires at least two samples")
    h = h - h.mean(dim=0, keepdim=True)
    z = z - z.mean(dim=0, keepdim=True)
    denom = float(h.size(0))
    cov_h = h.T @ h / denom
    cov_z = z.T @ z / denom
    cov_hz = h.T @ z / denom
    scale_h = cov_h.diagonal().mean().clamp_min(eps)
    scale_z = cov_z.diagonal().mean().clamp_min(eps)
    eye_h = torch.eye(h.size(1), device=h.device, dtype=h.dtype)
    eye_z = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
    chol_h = torch.linalg.cholesky(cov_h + ridge * scale_h * eye_h)
    chol_z = torch.linalg.cholesky(cov_z + ridge * scale_z * eye_z)
    left_w = torch.linalg.solve_triangular(chol_h, cov_hz, upper=False)
    canonical = torch.linalg.solve_triangular(chol_z, left_w.T, upper=False).T
    gram = (canonical @ canonical.T) if canonical.size(0) <= canonical.size(1) else (canonical.T @ canonical)
    rank = gram.size(0)
    eye_r = torch.eye(rank, device=gram.device, dtype=gram.dtype)
    sign, logdet = torch.linalg.slogdet(eye_r + snr * gram)
    _check_positive_slogdet(sign, "Canonical-capacity matrix is not positive definite")
    fraction = (logdet / (rank * math.log1p(snr))).clamp(0.0, 1.0)
    with torch.no_grad():
        powers = torch.linalg.eigvalsh(gram).clamp(0.0, 1.0)
        mean_power = powers.mean()
        weak_power = powers[: max(1, rank // 4)].mean()
    return fraction, mean_power, weak_power


def relative_excitation_capacity_fraction(
    values: torch.Tensor,
    *,
    snr: float = 9.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Excitation capacity k_exc = C_exc(X) relative to total uncentered energy E[X^2]."""
    if snr <= 0 or eps <= 0:
        raise ValueError("Invalid relative-excitation capacity parameters")
    if values.ndim != 3:
        raise ValueError("Relative-excitation capacity requires rank-3 values")
    with torch.autocast(device_type=values.device.type, enabled=False):
        flat = values.reshape(-1, values.size(-1)).float()
        if flat.size(0) < 2:
            raise ValueError("Relative-excitation capacity requires at least two samples")
        centered = flat - flat.mean(dim=0, keepdim=True)
        cov = centered.T @ centered / float(flat.size(0))
        total_energy = flat.square().mean().clamp_min(eps)
        rel_cov = cov / total_energy
        eye_d = torch.eye(rel_cov.size(0), device=rel_cov.device, dtype=rel_cov.dtype)
        sign, logdet = torch.linalg.slogdet(eye_d + snr * rel_cov)
        _check_positive_slogdet(sign, "Relative-excitation capacity matrix is not positive definite")
        capacity = (logdet / (rel_cov.size(0) * math.log1p(snr))).clamp(0.0, 1.0)
        centered_frac = (cov.diagonal().mean() / total_energy).clamp(0.0, 1.0)
    return capacity, centered_frac


class OfficialSADL(nn.Module):
    """Exact official SADL loss (CanonicalCapacityMatching in reference_excitation_free_energy mode).

    Equations (zju3dv/SADL commit 45dc31a0c7019231932fe28dce28d49037a8cdda):
      q_reg = clip(1 - D(Z) / D(0), 0, 1)
      q_exc = C_exc(sg(Z))
      q     = q_reg^(1 - alpha) * q_exc^alpha        (alpha = 0.5 -> sqrt(q_reg * q_exc))
      k     = min(C_exc(H), C_tr(H, sg(Z)))
      S     = [log(q + eps) - log(k + eps)]_+^2
      L     = lambda_D * D(Z) + lambda_S * S(H, sg(Z))
    """

    def __init__(
        self,
        output_regularizer: nn.Module | None = None,
        *,
        output_weight: float = 0.015,
        bridge_weight: float = 0.01,
        ridge: float = 1e-3,
        snr: float = 9.0,
        demand_alpha: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if output_weight <= 0 or bridge_weight < 0:
            raise ValueError("Weights must satisfy output_weight > 0 and bridge_weight >= 0")
        if not 0.0 <= demand_alpha <= 1.0:
            raise ValueError("demand_alpha must lie in [0, 1]")
        self.output_regularizer = output_regularizer if output_regularizer is not None else SIGReg()
        self.output_weight = float(output_weight)
        self.bridge_weight = float(bridge_weight)
        self.ridge = float(ridge)
        self.snr = float(snr)
        self.demand_alpha = float(demand_alpha)
        self.eps = float(eps)
        self.register_buffer("_output_collapse_reference", torch.tensor(float("nan"), dtype=torch.float32), persistent=False)

    def _collapse_reference(self, values: torch.Tensor) -> torch.Tensor:
        cached = self._output_collapse_reference
        if bool(torch.isfinite(cached).detach()) and bool((cached > self.eps).detach()):
            return cached
        devices = [values.device.index] if values.device.type == "cuda" and values.device.index is not None else []
        with torch.no_grad(), torch.random.fork_rng(devices=devices, enabled=True):
            collapsed = torch.zeros(values.shape, device=values.device, dtype=torch.float32)
            ref = self.output_regularizer(collapsed)
            if isinstance(ref, dict):
                ref = ref["loss"]
            ref = ref.float().reshape(())
        if not bool(torch.isfinite(ref).detach()) or not bool((ref > self.eps).detach()):
            raise ValueError(f"Expected finite positive D(0), got {ref.item():.6g}")
        self._output_collapse_reference.copy_(ref.detach())
        return self._output_collapse_reference

    def forward(
        self,
        h_cls: torch.Tensor,
        projected_latents: torch.Tensor,
        *,
        output_loss: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute official SADL + demand regularizer.

        Args:
            h_cls: Encoder representation [B, T, D_h].
            projected_latents: Projector output [T, B, D_z] (official convention).
            output_loss: Optional precomputed demand regularizer scalar D(Z).
        """
        with torch.autocast(device_type=projected_latents.device.type, enabled=False):
            k_tr, mean_power, weak_power = canonical_capacity_fraction(
                h_cls.float(),
                projected_latents.detach().float(),
                ridge=self.ridge,
                snr=self.snr,
                eps=self.eps,
            )
            k_exc, h_centered_frac = relative_excitation_capacity_fraction(
                h_cls.float(), snr=self.snr, eps=self.eps
            )
        if output_loss is None:
            output_loss = self.output_regularizer(projected_latents)
        d0 = self._collapse_reference(projected_latents)
        output_free_energy = (output_loss.float() / d0).detach()
        with torch.no_grad():
            q_exc, z_centered_frac = relative_excitation_capacity_fraction(
                projected_latents.detach(), snr=self.snr, eps=self.eps
            )
        q_reg = (1.0 - output_free_energy).clamp(0.0, 1.0)
        q = q_reg.pow(1.0 - self.demand_alpha) * q_exc.pow(self.demand_alpha)
        k_mincut = torch.minimum(k_exc, k_tr)
        capacity_gap = F.relu(-torch.log(k_mincut + self.eps) - (-torch.log(q + self.eps)))
        supply_loss = capacity_gap.square()
        weighted_output = self.output_weight * output_loss
        weighted_supply = self.bridge_weight * supply_loss
        total_loss = weighted_output + weighted_supply
        return {
            "loss": total_loss,
            "demand_loss": output_loss,
            "weighted_demand_loss": weighted_output,
            "supply_loss": supply_loss,
            "weighted_supply_loss": weighted_supply,
            "q": q.detach(),
            "q_reg": q_reg.detach(),
            "q_exc": q_exc.detach(),
            "k_mincut": k_mincut.detach(),
            "k_exc": k_exc.detach(),
            "k_tr": k_tr.detach(),
            "h_centered_energy_fraction": h_centered_frac.detach(),
            "z_centered_energy_fraction": z_centered_frac.detach(),
            "capacity_gap": capacity_gap.detach(),
            "bridge_active": (capacity_gap > 0).to(capacity_gap.dtype).detach(),
            "canonical_mean_power": mean_power.detach(),
            "canonical_weak_quartile_power": weak_power.detach(),
            "output_collapse_reference": d0.detach(),
        }


def run_official_sadl_unit_tests(official_regularizers_path: str | None = None) -> dict:
    """Verify exact mathematical invariants and (if provided) numerical parity against zju3dv/SADL."""
    torch.manual_seed(26319901)
    B, T, D = 32, 4, 8
    sadl = OfficialSADL(output_weight=0.015, bridge_weight=0.01)

    # 1. Supply deficit (mean-dominated H behind centered/normalized Z) -> active penalty, gradient ONLY on H!
    h_base = torch.randn(B, T, D) * 0.02 + 5.0  # shared mean consumes >99.9% of energy!
    h_base.requires_grad_(True)
    # Batch-normalized / centered projector masks the collapse at Z
    z_clean = ((h_base.detach() - h_base.detach().mean(dim=(0, 1), keepdim=True)) / 0.02).transpose(0, 1).clone()
    z_clean.requires_grad_(True)
    out_def = sadl(h_base, z_clean)
    assert float(out_def["bridge_active"]) == 1.0, "SADL must activate on mean-dominated encoder!"
    assert float(out_def["supply_loss"]) > 0.1
    out_def["weighted_supply_loss"].backward()
    grad_h_norm = float(h_base.grad.norm())
    grad_z_is_none_or_zero = (z_clean.grad is None) or (float(z_clean.grad.abs().max()) == 0.0)
    assert grad_h_norm > 0.0 and grad_z_is_none_or_zero, "Supply gradient must route ONLY to H, zero to Z!"

    # 2. Healthy isotropic H == Z -> supply >= demand -> inactive (exact 0.0 supply loss!)
    torch.manual_seed(26319902)
    h_healthy = torch.randn(B, T, D)
    z_healthy = h_healthy.transpose(0, 1).clone()
    out_ok = sadl(h_healthy, z_healthy)
    # Note: with finite ridge=1e-3, k_tr is ~0.999 while q_reg < 1, so k >= q -> supply_loss == 0!
    assert float(out_ok["supply_loss"]) == 0.0 and float(out_ok["bridge_active"]) == 0.0

    # 3. Complete output collapse (Z == 0) -> q_reg == 0 -> q == 0 -> supply_loss == 0 exact!
    z_zero = torch.zeros(T, B, D)
    out_zero = sadl(h_base.detach(), z_zero)
    assert float(out_zero["q"]) == 0.0 and float(out_zero["supply_loss"]) == 0.0

    # 4. Global scale & orthogonal rotation invariance of k_exc and k_tr
    Q_orth, _ = torch.linalg.qr(torch.randn(D, D))
    h_rot = (7.3 * h_base.detach()) @ Q_orth.T
    z_rot = (0.25 * z_clean.detach()) @ Q_orth.T
    k_exc_1, _ = relative_excitation_capacity_fraction(h_base.detach())
    k_exc_2, _ = relative_excitation_capacity_fraction(h_rot)
    k_tr_1, _, _ = canonical_capacity_fraction(h_base.detach(), z_clean.detach())
    k_tr_2, _, _ = canonical_capacity_fraction(h_rot, z_rot)
    inv_exc_err = float((k_exc_1 - k_exc_2).abs())
    inv_tr_err = float((k_tr_1 - k_tr_2).abs())
    assert inv_exc_err < 1e-5 and inv_tr_err < 1e-5

    parity_res = None
    if official_regularizers_path is not None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("zju_reg", official_regularizers_path)
        zju_reg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(zju_reg)
        # Compare with fixed deterministic output_loss to eliminate random SIGReg projection draw differences
        ref_mod = zju_reg.CanonicalCapacityMatching(
            SIGReg(),
            output_weight=0.015,
            bridge_weight=0.01,
            ridge=1e-3,
            snr=9.0,
            mode="reference_excitation_free_energy",
            demand_alpha=0.5,
            eps=1e-6,
        )
        torch.manual_seed(26319903)
        d0_a = sadl._collapse_reference(z_clean.detach()).clone()
        torch.manual_seed(26319903)
        ref_mod._output_collapse_reference.fill_(float("nan"))
        d0_b = ref_mod._collapse_reference(z_clean.detach()).clone()
        fixed_d = torch.tensor(0.25, dtype=torch.float32)
        a_out = sadl(h_base.detach(), z_clean.detach(), output_loss=fixed_d)
        b_out = ref_mod(h_base.detach(), z_clean.detach(), output_loss=fixed_d)
        parity_res = {
            "d0_abs_diff": float((d0_a - d0_b).abs()),
            "supply_loss_abs_diff": float((a_out["supply_loss"] - b_out["spectral_penalty"]).abs()),
            "total_loss_abs_diff": float((a_out["loss"] - b_out["loss"]).abs()),
            "k_exc_abs_diff": float((a_out["k_exc"] - b_out["input_capacity"]).abs()),
            "k_tr_abs_diff": float((a_out["k_tr"] - b_out["canonical_capacity"]).abs()),
            "q_abs_diff": float((a_out["q"] - b_out["target_capacity"]).abs()),
        }
        assert max(parity_res.values()) < 1e-6, f"Official SADL parity mismatch: {parity_res}"

    return {
        "provenance": OFFICIAL_SADL_PROVENANCE,
        "deficit_case": {
            "bridge_active": float(out_def["bridge_active"]),
            "q": float(out_def["q"]),
            "k_exc": float(out_def["k_exc"]),
            "k_tr": float(out_def["k_tr"]),
            "supply_loss": float(out_def["supply_loss"]),
            "grad_h_norm": grad_h_norm,
            "grad_z_zero": grad_z_is_none_or_zero,
        },
        "healthy_case": {
            "bridge_active": float(out_ok["bridge_active"]),
            "q": float(out_ok["q"]),
            "k_mincut": float(out_ok["k_mincut"]),
            "supply_loss": float(out_ok["supply_loss"]),
        },
        "collapse_case_q_zero": float(out_zero["supply_loss"]) == 0.0,
        "scale_orth_invariance_err": {"k_exc": inv_exc_err, "k_tr": inv_tr_err},
        "verbatim_official_parity": parity_res,
    }


if __name__ == "__main__":
    import json, sys
    ref_p = sys.argv[1] if len(sys.argv) > 1 else None
    print(json.dumps(run_official_sadl_unit_tests(ref_p), indent=2, sort_keys=True))
