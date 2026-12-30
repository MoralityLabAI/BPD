#!/usr/bin/env python3
"""BAE-03 Observer Library: Fair-Budget & Overcomplete SAEs vs Flat & True Looped BAEs.

Includes:
  SAEs (non-looped sparse dictionaries):
    - ScalingMonosemanticitySAE: ReLU + decoder-norm-weighted L1 (no unit-norm constraint).
    - TopKSAE: exact TopK sparse coding with unit-norm decoder columns (Gao et al. style).
    - PerVisitSAE: 4 independent visit-specific SAEs (same total parameter budget).
    - TopKSAEVJPHead: TopK SAE + train-only low-rank VJP costate readout (fairness control!).

  BAEs & Bidirectional Observers:
    - FlatLinearAE: BAE-02 flattened trajectory MLP anchor (zero adjoints).
    - LoopedGatedBAE: TRUE weight-tied residual-gated recurrent cell iterating across visits
      `z_t = z_{t-1} + gate([z_{t-1}, e_t]) * tanh(upd([z_{t-1}, e_t]))`, shared enc/dec!
      Exposes transition residual `||z_t - z_{t-1}||` and one-step prediction error.
    - LoopedBidirBAE: TRUE weight-tied forward + backward looped gated cells producing
      joint states `z_t = [z^f_t, z^b_t]` decoding BOTH `H_t` AND train-only VJP costates `λ̂_t`
      (zero test-time backward pass!).
    - FlatPositronAE: BAE-02 flat linear bidirectional observer anchor.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_params(mod: nn.Module) -> int:
    return int(sum(p.numel() for p in mod.parameters()))


class ScalingMonosemanticitySAE(nn.Module):
    """Exact Anthropic Scaling Monosemanticity ReLU SAE (decoder-norm-weighted L1)."""

    def __init__(self, d_in: int, n_atoms: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_atoms = n_atoms
        self.W_enc = nn.Parameter(torch.empty(n_atoms, d_in))
        self.b_enc = nn.Parameter(torch.zeros(n_atoms))
        self.W_dec = nn.Parameter(torch.empty(d_in, n_atoms))
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        with torch.no_grad():
            self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))
            self.W_enc.copy_(self.W_dec.T)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(F.linear(x - self.b_dec, self.W_enc, self.b_enc))

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return F.linear(f, self.W_dec, self.b_dec)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        return f, self.decode(f)

    def loss(self, x: torch.Tensor, lambda_l1: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f, x_hat = self.forward(x)
        mse = ((x_hat - x) ** 2).sum(dim=-1).mean()
        dec_norms = torch.sqrt((self.W_dec * self.W_dec).sum(dim=0) + 1e-12)
        l1 = (f * dec_norms.unsqueeze(0)).sum(dim=-1).mean()
        return mse + lambda_l1 * l1, mse, l1


class TopKSAE(nn.Module):
    """Exact TopK Sparse Autoencoder with unit-norm decoder columns."""

    def __init__(self, d_in: int, n_atoms: int, k_active: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_atoms = n_atoms
        self.k_active = min(k_active, n_atoms)
        self.W_enc = nn.Parameter(torch.empty(n_atoms, d_in))
        self.b_enc = nn.Parameter(torch.zeros(n_atoms))
        self.W_dec = nn.Parameter(torch.empty(d_in, n_atoms))
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        self.normalize_decoder_()
        with torch.no_grad():
            self.W_enc.copy_(self.W_dec.T)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(F.linear(x - self.b_dec, self.W_enc, self.b_enc))
        vals, idx = torch.topk(pre, k=self.k_active, dim=-1)
        f = torch.zeros_like(pre)
        f.scatter_(-1, idx, vals)
        return f

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return F.linear(f, self.W_dec, self.b_dec)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        return f, self.decode(f)


class PerVisitSAE(nn.Module):
    """Four independent per-visit Scaling Monosemanticity SAEs (iso-param control)."""

    def __init__(self, d_in: int, n_visits: int, atoms_per_visit: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_visits = n_visits
        self.atoms_per_visit = atoms_per_visit
        self.saes = nn.ModuleList([ScalingMonosemanticitySAE(d_in, atoms_per_visit) for _ in range(n_visits)])

    def forward(self, H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # H: [N, V, D]
        fs, hs = [], []
        for v in range(self.n_visits):
            fv, hv = self.saes[v](H[:, v, :])
            fs.append(fv)
            hs.append(hv)
        return torch.stack(fs, dim=1), torch.stack(hs, dim=1)

    def loss(self, H: torch.Tensor, lambda_l1: float) -> torch.Tensor:
        tot = H.new_zeros(())
        for v in range(self.n_visits):
            lv, _, _ = self.saes[v].loss(H[:, v, :], lambda_l1)
            tot = tot + lv
        return tot / float(self.n_visits)


class TopKSAEVJPHead(nn.Module):
    """Overcomplete TopK SAE + train-only low-rank VJP costate readout (fairness control!)."""

    def __init__(self, d_in: int, n_atoms: int, k_active: int, lam_rank: int = 64) -> None:
        super().__init__()
        self.sae = TopKSAE(d_in, n_atoms, k_active)
        self.lam_u = nn.Linear(n_atoms, lam_rank, bias=False)
        self.lam_v = nn.Linear(lam_rank, d_in, bias=False)

    def forward(self, H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # H: [N, V, D]
        N, V, D = H.shape
        x = H.reshape(N * V, D)
        f, x_hat = self.sae(x)
        lam_hat = self.lam_v(self.lam_u(f))
        return f.reshape(N, V, -1), x_hat.reshape(N, V, D), lam_hat.reshape(N, V, D)


class FlatLinearAE(nn.Module):
    """BAE-02 flattened trajectory autoencoder anchor (zero adjoints)."""

    def __init__(self, dv: int, k: int) -> None:
        super().__init__()
        self.enc = nn.Linear(dv, k, bias=True)
        self.dec = nn.Linear(k, dv, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        return z, self.dec(z)


class FlatPositronAE(nn.Module):
    """BAE-02 flattened bidirectional observer anchor (train-only VJP costates)."""

    def __init__(self, dv: int, k: int) -> None:
        super().__init__()
        self.enc = nn.Linear(dv, k, bias=True)
        self.dec_h = nn.Linear(k, dv, bias=True)
        self.dec_lam = nn.Linear(k, dv, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        return z, self.dec_h(z), self.dec_lam(z)


class LoopedGatedBAE(nn.Module):
    """TRUE weight-tied looped BAE cell iterating across visits 0 -> 1 -> ... -> V-1.

    Uses ONE shared state encoder `enc: D -> k`, ONE shared decoder `dec: k -> D`,
    and ONE shared residual-gated recurrent update applied at every visit transition.
    Zero adjoints / zero VJP supervision.
    """

    def __init__(self, d_in: int, k: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.k = k
        self.enc = nn.Linear(d_in, k, bias=True)
        self.gate = nn.Linear(2 * k, k, bias=True)
        self.upd = nn.Linear(2 * k, k, bias=True)
        self.dec = nn.Linear(k, d_in, bias=True)
        nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, H_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # H_norm: [N, V, D] -> returns (Z [N,V,k], H_hat [N,V,D], step_resid [N,V-1])
        N, V, _ = H_norm.shape
        z = self.enc(H_norm[:, 0, :])
        zs = [z]
        hs = [self.dec(z)]
        resids = []
        for t in range(1, V):
            e_t = self.enc(H_norm[:, t, :])
            inp = torch.cat([z, e_t], dim=-1)
            g = torch.sigmoid(self.gate(inp))
            u = torch.tanh(self.upd(inp))
            z_next = z + g * u
            resids.append(torch.norm(z_next - e_t, dim=-1))
            z = z_next
            zs.append(z)
            hs.append(self.dec(z))
        return torch.stack(zs, dim=1), torch.stack(hs, dim=1), torch.stack(resids, dim=1)


class LoopedBidirBAE(nn.Module):
    """TRUE weight-tied forward + backward looped bidirectional BAE cell.

    Forward loop `0 -> V-1` tracks causal evidence accumulation `z^f_t`.
    Backward loop `V-1 -> 0` propagates readout-conditioned context `z^b_t`
    (zero test-time backward pass; trained strictly against train-split VJP costates!).
    Joint state `z_t = z^f_t + z^b_t` (shared latent dimension `k`) decodes BOTH
    `H_t` and `λ̂_t` via shared decoders `dec_h` and `dec_lam`.
    """

    def __init__(self, d_in: int, k: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.k = k
        self.enc = nn.Linear(d_in, k, bias=True)
        self.fwd_gate = nn.Linear(2 * k, k, bias=True)
        self.fwd_upd = nn.Linear(2 * k, k, bias=True)
        self.bwd_gate = nn.Linear(2 * k, k, bias=True)
        self.bwd_upd = nn.Linear(2 * k, k, bias=True)
        self.dec_h = nn.Linear(k, d_in, bias=True)
        self.dec_lam = nn.Linear(k, d_in, bias=False)
        nn.init.constant_(self.fwd_gate.bias, -1.0)
        nn.init.constant_(self.bwd_gate.bias, -1.0)

    def forward(self, H_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # H_norm: [N, V, D] -> returns (Z [N,V,k], H_hat [N,V,D], lam_hat [N,V,D], bidir_disagree [N,V])
        N, V, _ = H_norm.shape
        es = [self.enc(H_norm[:, t, :]) for t in range(V)]
        zf = [es[0]]
        for t in range(1, V):
            inp = torch.cat([zf[-1], es[t]], dim=-1)
            zf.append(zf[-1] + torch.sigmoid(self.fwd_gate(inp)) * torch.tanh(self.fwd_upd(inp)))
        zb_rev = [es[V - 1]]
        for t in range(V - 2, -1, -1):
            inp = torch.cat([zb_rev[-1], es[t]], dim=-1)
            zb_rev.append(zb_rev[-1] + torch.sigmoid(self.bwd_gate(inp)) * torch.tanh(self.bwd_upd(inp)))
        zb = list(reversed(zb_rev))

        Z = torch.stack([0.5 * (zf[t] + zb[t]) for t in range(V)], dim=1)
        H_hat = torch.stack([self.dec_h(Z[:, t, :]) for t in range(V)], dim=1)
        lam_hat = torch.stack([self.dec_lam(Z[:, t, :]) for t in range(V)], dim=1)
        disagree = torch.stack([torch.norm(zf[t] - zb[t], dim=-1) for t in range(V)], dim=1)
        return Z, H_hat, lam_hat, disagree


def choose_bae03_specs(d_in: int = 1024, v_n: int = 4) -> dict[str, Any]:
    """Compute exact iso-parameter dimensions at ~397K (undercomplete) and ~4.2M (2x overcomplete)."""
    dv = d_in * v_n
    ref_small = 2 * dv * 48 + 48 + dv  # 397,360

    def best_k(builder, target: int, lo: int, hi: int) -> int:
        best, best_d = lo, 10**12
        for k in range(lo, hi + 1, 2):
            p = count_params(builder(k))
            diff = abs(p - target)
            if diff < best_d:
                best_d = diff
                best = k
        return best

    k_loop = best_k(lambda k: LoopedGatedBAE(d_in, k), ref_small, 100, 180)
    k_bidir_s = best_k(lambda k: LoopedBidirBAE(d_in, k), ref_small, 64, 140)
    ref_2x = count_params(ScalingMonosemanticitySAE(d_in, 2 * d_in))  # 4,197,376
    k_bidir_2x = best_k(lambda k: LoopedBidirBAE(d_in, k), ref_2x, 400, 760)
    k_loop_2x = best_k(lambda k: LoopedGatedBAE(d_in, k), ref_2x, 500, 900)
    return {
        "ref_small_params": ref_small,
        "sae_under_m": 193,
        "sae_pervisit_m": 48,
        "k_bae_flat": 48,
        "k_pos_flat": 32,
        "k_loop_small": k_loop,
        "k_bidir_small": k_bidir_s,
        "ref_2x_params": ref_2x,
        "k_loop_2x": k_loop_2x,
        "k_bidir_2x": k_bidir_2x,
    }


if __name__ == "__main__":
    sp = choose_bae03_specs(1024, 4)
    print("specs:", sp)
    mods = {
        "SAE_sm_under193": ScalingMonosemanticitySAE(1024, sp["sae_under_m"]),
        "SAE_topk_under193": TopKSAE(1024, sp["sae_under_m"], 16),
        "SAE_pervisit_sm": PerVisitSAE(1024, 4, sp["sae_pervisit_m"]),
        "BAE_flat_mlp": FlatLinearAE(4096, sp["k_bae_flat"]),
        "POSITRON_flat_lin": FlatPositronAE(4096, sp["k_pos_flat"]),
        "BAE_looped_cell": LoopedGatedBAE(1024, sp["k_loop_small"]),
        "BAE_looped_bidir_cell": LoopedBidirBAE(1024, sp["k_bidir_small"]),
        "SAE_sm_over_2048": ScalingMonosemanticitySAE(1024, 2048),
        "BAE_looped_2x": LoopedGatedBAE(1024, sp["k_loop_2x"]),
        "BAE_looped_bidir_2x": LoopedBidirBAE(1024, sp["k_bidir_2x"]),
        "SAE_topk_over_4096": TopKSAE(1024, 4096, 32),
        "SAE_topk_over_4096_vjp_head": TopKSAEVJPHead(1024, 4096, 32, 64),
    }
    for n, m in mods.items():
        print(f"  {n:30s}: {count_params(m):>10,} params")
