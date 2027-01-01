"""Matched-Exposure Small Beholder Observer Suite (Tier A Coordinate-Only + Tier B Intrinsic Bilinear Stem).

ALL 13 observers consume the EXACT SAME raw 48-float (`96 B` fp16/step = `768 B`/seq) trajectory wire
`x_t = [h_t, M_t h_t, p_t, M_t p_t, b, c]`, compress into the EXACT SAME `k_lat = 16` (`32 B`/step = `256 B`/seq)
bottleneck, and train under STRICTLY matched byte/token exposure (`30` epochs x `1,260` unique sequences x
`8` steps = `302,400` tokens = `29,030,400` fp16 bytes, `0` GPU VRAM):

Tier A — Coordinate-Only Stem (48d standardized input -> k_lat=16 -> 48d):
  1. `Random_Control`                : Frozen random orthonormal rank-16 null baseline (0 updates)
  2. `PCA_Matched`                   : Closed-form rank-16 PCA on identical 1,260 training sequences
  3. `Linear_Observer`               : Linear dynamical state-space observer (W_enc, A_lat, W_dec), SSL
  4. `SAE_Static`                    : Per-step Top-K Sparse Autoencoder (M=128, Top-k=16), static recon
  5. `BAE_Transition`                : Bidirectional Conv1d + GRU transition autoencoder, masked + next-step SSL
  6. `Beholder_Looped_BAE`           : Small Beholder looped transformer P1(R2)^2 C1 (adapted from BPD #480), SSL
  7. `Beholder_StepShuffled_Sham`    : Identical Beholder_Looped_BAE trained on step-permuted sequences
  8. `Beholder_PairEquiv_Supervised` : Explicitly tagged pair-supervised Beholder on train_seen ONLY

Tier B — Intrinsic Zero-Label Bilinear Pairing Stem (internal 6x6 block inner products `B_t = <blk_i, blk_j>`
computed strictly from raw `x_t` inside the observer; ZERO external labels; identical 96 B/step external wire
and k_lat=16 bottleneck; tests the algebraic covariant-contravariant hypothesis cleanly across ALL 5 families!):
  9.  `PCA_Bilinear`                       : Closed-form rank-16 PCA on `[x_scaled (48), B_scaled (21)]`
  10. `Linear_Bilinear`                    : Linear dynamical state-space observer on `[x_scaled, B_scaled]`
  11. `SAE_Bilinear`                       : Per-step Top-K SAE (M=128, Top-k=16) on `[x_scaled, B_scaled]`
  12. `Beholder_Bilinear_BAE`              : Small Beholder P1(R2)^2 C1 on `[x_scaled, B_scaled]`
  13. `Beholder_Bilinear_StepShuffled_Sham`: Identical Beholder_Bilinear_BAE trained on step-permuted sequences
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .generator import AMBIENT_DIM, SEQ_LEN, TOKEN_DIM, TOKEN_WIRE_BYTES_FP16

K_LAT = 16
BILINEAR_DIM = 21  # Upper triangle of 6x6 symmetric block inner-product matrix: 6*7/2 = 21
AUG_DIM = TOKEN_DIM + BILINEAR_DIM  # 48 + 21 = 69


def compute_intrinsic_block_pairings(X_raw: np.ndarray) -> np.ndarray:
    """Compute exact zero-label 6x6 upper-triangular block inner products `<blk_i(t), blk_j(t)>` from raw `X_raw`.

    Captures exact covariant-contravariant `GL(d)`-invariant contractions (`<c, h_t>`, `<c, M_t h_t>`,
    `<c, p_t>`, `<c, M_t p_t>`, `<c, b>`) alongside `O(d)`-invariant Gram entries (`<h_t, h_t>`, `<h_t, M_t h_t>`, etc.)
    strictly from the 48-float raw observation wire with ZERO external labels or ground-truth operators.
    """
    # X_raw: [..., 48] -> [..., 6, 8]
    shape_prefix = X_raw.shape[:-1]
    blks = X_raw.astype(np.float64).reshape(*shape_prefix, 6, AMBIENT_DIM)
    # Gram matrix [..., 6, 6]
    gram = np.einsum("...id,...jd->...ij", blks, blks)
    tri_i, tri_j = np.triu_indices(6)
    return gram[..., tri_i, tri_j].astype(np.float32)  # [..., 21]


class BlockEqualPreprocessor:
    """Leak-free standardization fitted strictly on `train_seen` for both raw 48d wire and 21d intrinsic pairings."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.bil_mean: np.ndarray | None = None
        self.bil_std: np.ndarray | None = None

    def fit(self, X_train_raw: np.ndarray) -> "BlockEqualPreprocessor":
        flat = X_train_raw.reshape(-1, TOKEN_DIM).astype(np.float64)
        self.mean = flat.mean(axis=0).astype(np.float32)
        self.std = np.maximum(flat.std(axis=0), 1e-4).astype(np.float32)

        bil = compute_intrinsic_block_pairings(X_train_raw).reshape(-1, BILINEAR_DIM).astype(np.float64)
        self.bil_mean = bil.mean(axis=0).astype(np.float32)
        self.bil_std = np.maximum(bil.std(axis=0), 1e-4).astype(np.float32)
        return self

    def transform(self, X_raw: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        return (X_raw.astype(np.float32) - self.mean) / self.std

    def transform_bilinear(self, X_raw: np.ndarray) -> np.ndarray:
        assert self.bil_mean is not None and self.bil_std is not None
        x_sc = self.transform(X_raw)
        bil = compute_intrinsic_block_pairings(X_raw)
        bil_sc = (bil - self.bil_mean) / self.bil_std
        return np.concatenate([x_sc, bil_sc], axis=-1).astype(np.float32)  # [..., 69]

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        # Works cleanly for both 48d coordinate-only and 69d bilinear-augmented outputs (takes first 48d!)
        return X_scaled[..., :TOKEN_DIM].astype(np.float32) * self.std + self.mean


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class RoPEALiBiAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.alibi_log_slope = nn.Parameter(torch.linspace(-1.0, 0.6, n_heads))

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        T, hd = x.shape[2], x.shape[3]
        half = hd // 2
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        inv = 1.0 / (1000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / max(half, 1)))
        ang = torch.outer(pos, inv)
        cos = ang.cos().view(1, 1, T, half)
        sin = ang.sin().view(1, 1, T, half)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q = self._apply_rope(qkv[:, :, 0].transpose(1, 2))
        k = self._apply_rope(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)
        idx = torch.arange(T, device=x.device, dtype=torch.float32)
        dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs().view(1, 1, T, T)
        slopes = F.softplus(self.alibi_log_slope).view(1, self.n_heads, 1, 1)
        bias = -slopes * dist
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, self.d_model))


class BeholderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.attn = RoPEALiBiAttention(d_model, n_heads)
        self.n2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        x = x + self.mlp(self.n2(x))
        return x


class StepGeomCalibrator(nn.Module):
    """Intrinsic step-geometry calibrator adapted from BPD #480 Pass68BCalibrator."""

    def __init__(self, d_in: int, d_model: int, max_steps: int = SEQ_LEN) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_model, bias=False)
        self.geom_proj = nn.Linear(6, d_model, bias=True)
        self.step_emb = nn.Embedding(max_steps, d_model)
        self.out_norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        d = AMBIENT_DIM
        h_part = x[..., 0 * d : 1 * d]
        p_part = x[..., 2 * d : 3 * d]

        h_norm = torch.linalg.norm(h_part, dim=-1, keepdim=True)
        p_norm = torch.linalg.norm(p_part, dim=-1, keepdim=True)
        h_unit = h_part / (h_norm + 1e-5)
        p_unit = p_part / (p_norm + 1e-5)

        h_prev = F.pad(h_part[:, :-1, :], (0, 0, 1, 0))
        p_prev = F.pad(p_part[:, :-1, :], (0, 0, 1, 0))
        hu_prev = F.pad(h_unit[:, :-1, :], (0, 0, 1, 0))
        pu_prev = F.pad(p_unit[:, :-1, :], (0, 0, 1, 0))

        cos_h = (h_unit * hu_prev).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        cos_p = (p_unit * pu_prev).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        step_h = (torch.linalg.norm(h_part - h_prev, dim=-1, keepdim=True) / (torch.linalg.norm(h_prev, dim=-1, keepdim=True) + 1e-4)).clamp(0.0, 4.0)
        step_p = (torch.linalg.norm(p_part - p_prev, dim=-1, keepdim=True) / (torch.linalg.norm(p_prev, dim=-1, keepdim=True) + 1e-4)).clamp(0.0, 4.0)

        geom = torch.cat([torch.log1p(h_norm), torch.log1p(p_norm), cos_h, cos_p, step_h, step_p], dim=-1)
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        return self.out_norm(self.in_proj(x) + self.geom_proj(geom) + self.step_emb(pos))


class TemporalDecoder(nn.Module):
    def __init__(self, k_lat: int, d_hid: int, d_out: int) -> None:
        super().__init__()
        self.proj = nn.Linear(k_lat, d_hid)
        self.conv = nn.Conv1d(d_hid, d_hid, kernel_size=3, padding=1)
        self.head = nn.Linear(d_hid, d_out)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.proj(z))
        h = h + F.gelu(self.conv(h.transpose(1, 2)).transpose(1, 2))
        return self.head(h)


class BeholderLoopedBAE(nn.Module):
    def __init__(self, d_in: int = TOKEN_DIM, k_lat: int = K_LAT, d_model: int = 48, n_heads: int = 4, d_ff: int = 96, uses_bilinear: bool = False) -> None:
        super().__init__()
        self.d_in = d_in
        self.k_lat = k_lat
        self.uses_bilinear = uses_bilinear
        self.cal = StepGeomCalibrator(d_in, d_model)
        self.prelude = BeholderBlock(d_model, n_heads, d_ff)
        self.core1 = BeholderBlock(d_model, n_heads, d_ff)
        self.core2 = BeholderBlock(d_model, n_heads, d_ff)
        self.coda = BeholderBlock(d_model, n_heads, d_ff)
        self.enc_norm = RMSNorm(d_model)
        self.to_lat = nn.Linear(d_model, k_lat)
        self.dec_self = TemporalDecoder(k_lat, d_model, d_in)
        self.dec_next = nn.Sequential(nn.Linear(k_lat, d_model), nn.GELU(), nn.Linear(d_model, d_in))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cal(x)
        h = self.prelude(h)
        for _ in range(2):
            h = self.core1(h)
            h = self.core2(h)
        h = self.coda(h)
        return self.to_lat(self.enc_norm(h))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec_self(z)

    def forward_ssl(self, x: torch.Tensor, mask_prob: float = 0.15) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        if self.training and mask_prob > 0.0:
            mask = (torch.rand(B, T, device=x.device) < mask_prob)
            x_in = x.masked_fill(mask.unsqueeze(-1), 0.0)
        else:
            x_in = x
        z = self.encode(x_in)
        return z, self.dec_self(z), self.dec_next(z)


class BAETransitionModel(nn.Module):
    def __init__(self, d_in: int = TOKEN_DIM, k_lat: int = K_LAT, d_hid: int = 64, uses_bilinear: bool = False) -> None:
        super().__init__()
        self.d_in = d_in
        self.k_lat = k_lat
        self.uses_bilinear = uses_bilinear
        self.in_proj = nn.Linear(d_in, d_hid)
        self.conv = nn.Conv1d(d_hid, d_hid, kernel_size=3, padding=1)
        self.gru = nn.GRU(d_hid, d_hid // 2, num_layers=2, batch_first=True, bidirectional=True)
        self.norm = RMSNorm(d_hid)
        self.to_lat = nn.Linear(d_hid, k_lat)
        self.dec_self = TemporalDecoder(k_lat, d_hid, d_in)
        self.dec_next = nn.Sequential(nn.Linear(k_lat, d_hid), nn.GELU(), nn.Linear(d_hid, d_in))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_proj(x))
        h = h + F.gelu(self.conv(h.transpose(1, 2)).transpose(1, 2))
        h, _ = self.gru(h)
        return self.to_lat(self.norm(h))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec_self(z)

    def forward_ssl(self, x: torch.Tensor, mask_prob: float = 0.15) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        if self.training and mask_prob > 0.0:
            mask = (torch.rand(B, T, device=x.device) < mask_prob)
            x_in = x.masked_fill(mask.unsqueeze(-1), 0.0)
        else:
            x_in = x
        z = self.encode(x_in)
        return z, self.dec_self(z), self.dec_next(z)


class SAEStaticModel(nn.Module):
    def __init__(self, d_in: int = TOKEN_DIM, n_dict: int = 128, top_k: int = K_LAT, uses_bilinear: bool = False) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_dict = n_dict
        self.top_k = top_k
        self.uses_bilinear = uses_bilinear
        self.enc = nn.Linear(d_in, n_dict)
        self.dec = nn.Linear(n_dict, d_in, bias=True)
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(self.dec.weight, dim=0))

    def encode_sparse(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.enc(x))
        vals, idx = torch.topk(pre, k=self.top_k, dim=-1)
        sparse = torch.zeros_like(pre)
        sparse.scatter_(-1, idx, vals)
        return sparse

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_sparse(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)

    def normalize_decoder(self) -> None:
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(self.dec.weight, dim=0))


class LinearDynamicalObserver(nn.Module):
    def __init__(self, d_in: int = TOKEN_DIM, k_lat: int = K_LAT, uses_bilinear: bool = False) -> None:
        super().__init__()
        self.d_in = d_in
        self.k_lat = k_lat
        self.uses_bilinear = uses_bilinear
        self.enc = nn.Linear(d_in, k_lat, bias=True)
        self.A_lat = nn.Linear(k_lat, k_lat, bias=False)
        self.dec = nn.Linear(k_lat, d_in, bias=True)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)

    def forward_ssl(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        return z, self.dec(z), self.dec(self.A_lat(z))


class PCAMatchedObserver:
    def __init__(self, d_in: int = TOKEN_DIM, k_lat: int = K_LAT, uses_bilinear: bool = False) -> None:
        self.d_in = d_in
        self.k_lat = k_lat
        self.uses_bilinear = uses_bilinear
        self.W: np.ndarray | None = None
        self.mean: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> "PCAMatchedObserver":
        flat = X_train.reshape(-1, self.d_in).astype(np.float64)
        self.mean = flat.mean(axis=0)
        centered = flat - self.mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        self.W = vt[: self.k_lat].T.astype(np.float32)
        self.mean = self.mean.astype(np.float32)
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        assert self.W is not None and self.mean is not None
        return (x - torch.from_numpy(self.mean).to(x.device)) @ torch.from_numpy(self.W).to(x.device)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        assert self.W is not None and self.mean is not None
        return z @ torch.from_numpy(self.W).to(z.device).T + torch.from_numpy(self.mean).to(z.device)


class RandomControlObserver:
    def __init__(self, d_in: int = TOKEN_DIM, k_lat: int = K_LAT, seed: int = 999111) -> None:
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((d_in, k_lat))
        Q, _ = np.linalg.qr(A)
        self.W = Q[:, :k_lat].astype(np.float32)
        self.d_in = d_in
        self.k_lat = k_lat
        self.uses_bilinear = False

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x @ torch.from_numpy(self.W).to(x.device)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ torch.from_numpy(self.W).to(z.device).T


def count_params(model: Any) -> int:
    if isinstance(model, nn.Module):
        return sum(p.numel() for p in model.parameters())
    if isinstance(model, PCAMatchedObserver):
        return model.d_in * model.k_lat + model.d_in
    return 0


def train_observer_suite(
    X_train_scaled: np.ndarray,
    X_train_bil_scaled: np.ndarray,
    train_pairs_idx: list[tuple[int, int, int, int]],
    *,
    epochs: int = 30,
    batch_size: int = 64,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train ALL 13 observers (8 Tier-A coordinate-only + 5 Tier-B intrinsic bilinear) at matched exposure."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    N_seq, T, D = X_train_scaled.shape
    X_t = torch.from_numpy(X_train_scaled.astype(np.float32))
    Xb_t = torch.from_numpy(X_train_bil_scaled.astype(np.float32))

    tokens_per_epoch = N_seq * T
    bytes_per_epoch = tokens_per_epoch * TOKEN_WIRE_BYTES_FP16
    total_tokens_target = epochs * tokens_per_epoch
    total_bytes_target = epochs * bytes_per_epoch

    models: dict[str, Any] = {}
    audit: dict[str, Any] = {
        "schema": "bd_beholder_01.exposure_and_capacity_audit.v3",
        "device": "cpu",
        "latent_bottleneck_k": K_LAT,
        "latent_wire_bytes_per_seq_fp16": K_LAT * T * 2,
        "n_unique_train_sequences": N_seq,
        "seq_len_steps": T,
        "external_token_dim": D,
        "external_token_wire_bytes_fp16": TOKEN_WIRE_BYTES_FP16,
        "matched_epochs": epochs,
        "matched_total_step_tokens": total_tokens_target,
        "matched_total_bytes_fp16": total_bytes_target,
        "observers": {},
    }

    # --- TIER A: COORDINATE-ONLY ---
    t0 = time.perf_counter()
    models["Random_Control"] = RandomControlObserver(TOKEN_DIM, K_LAT, seed=seed + 100)
    audit["observers"]["Random_Control"] = {
        "tier": "TierA_CoordOnly",
        "supervision_mode": "NULL_UNTRAINED",
        "trainable_params": 0,
        "epochs": 0,
        "step_tokens_exposed": 0,
        "bytes_exposed_fp16": 0,
        "final_train_loss": None,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

    t0 = time.perf_counter()
    pca_a = PCAMatchedObserver(TOKEN_DIM, K_LAT, uses_bilinear=False).fit(X_train_scaled)
    with torch.no_grad():
        pca_loss = float(F.mse_loss(pca_a.decode(pca_a.encode(X_t)), X_t).item())
    models["PCA_Matched"] = pca_a
    audit["observers"]["PCA_Matched"] = {
        "tier": "TierA_CoordOnly",
        "supervision_mode": "UNSUPERVISED_CLOSED_FORM_EXACT_CORPUS",
        "trainable_params": count_params(pca_a),
        "epochs": 1,
        "step_tokens_exposed": tokens_per_epoch,
        "bytes_exposed_fp16": bytes_per_epoch,
        "final_train_loss": round(pca_loss, 6),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

    def _train_loop(name: str, model: nn.Module, data_t: torch.Tensor, tier: str, mode: str, lr: float, shuffle_steps: bool = False) -> None:
        t_start = time.perf_counter()
        torch.manual_seed(seed + abs(hash(name)) % 10000)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        tokens_seen = 0
        last_loss = 0.0
        gen = torch.Generator().manual_seed(seed + 77)
        d_cur = data_t.shape[-1]
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(N_seq, generator=gen)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, N_seq, batch_size):
                idx = perm[start : start + batch_size]
                xb = data_t[idx]
                if shuffle_steps:
                    t_perm = torch.argsort(torch.rand(xb.shape[0], T, generator=gen), dim=-1)
                    xb = torch.gather(xb, 1, t_perm.unsqueeze(-1).expand(-1, -1, d_cur))
                opt.zero_grad(set_to_none=True)
                if mode == "sae":
                    loss = F.mse_loss(model.decode(model.encode_sparse(xb)), xb)
                elif mode == "linear":
                    _, xh, xn = model.forward_ssl(xb)
                    loss = F.mse_loss(xh, xb) + 0.5 * F.mse_loss(xn[:, :-1], xb[:, 1:])
                elif mode == "ssl_seq":
                    _, xh, xn = model.forward_ssl(xb, mask_prob=0.15)
                    loss = F.mse_loss(xh, xb) + 0.5 * F.mse_loss(xn[:, :-1], xb[:, 1:])
                else:
                    raise ValueError(mode)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                if mode == "sae":
                    model.normalize_decoder()
                tokens_seen += int(xb.shape[0] * T)
                ep_loss += float(loss.item())
                n_batches += 1
            sched.step()
            last_loss = ep_loss / max(n_batches, 1)

        model.eval()
        assert tokens_seen == total_tokens_target
        models[name] = model
        audit["observers"][name] = {
            "tier": tier,
            "supervision_mode": "UNSUPERVISED_SSL_SHUFFLED_SHAM" if shuffle_steps else "UNSUPERVISED_SSL",
            "trainable_params": count_params(model),
            "epochs": epochs,
            "step_tokens_exposed": tokens_seen,
            "bytes_exposed_fp16": tokens_seen * TOKEN_WIRE_BYTES_FP16,
            "final_train_loss": round(last_loss, 6),
            "elapsed_s": round(time.perf_counter() - t_start, 3),
        }
        print(f"  [trained] {name:34s} ({tier:15s}) params={count_params(model):7d} tok={tokens_seen} loss={last_loss:.5f} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    _train_loop("Linear_Observer", LinearDynamicalObserver(TOKEN_DIM, K_LAT, uses_bilinear=False), X_t, "TierA_CoordOnly", "linear", lr=5e-3)
    _train_loop("SAE_Static", SAEStaticModel(TOKEN_DIM, n_dict=128, top_k=K_LAT, uses_bilinear=False), X_t, "TierA_CoordOnly", "sae", lr=5e-3)
    _train_loop("BAE_Transition", BAETransitionModel(TOKEN_DIM, K_LAT, d_hid=64, uses_bilinear=False), X_t, "TierA_CoordOnly", "ssl_seq", lr=3.5e-3)
    _train_loop("Beholder_Looped_BAE", BeholderLoopedBAE(TOKEN_DIM, K_LAT, d_model=48, n_heads=4, d_ff=96, uses_bilinear=False), X_t, "TierA_CoordOnly", "ssl_seq", lr=3.5e-3)
    _train_loop("Beholder_StepShuffled_Sham", BeholderLoopedBAE(TOKEN_DIM, K_LAT, d_model=48, n_heads=4, d_ff=96, uses_bilinear=False), X_t, "TierA_CoordOnly", "ssl_seq", lr=3.5e-3, shuffle_steps=True)

    # Explicitly tagged pair-supervised arm on Tier A
    t_start = time.perf_counter()
    torch.manual_seed(seed + 888)
    pair_model = BeholderLoopedBAE(TOKEN_DIM, K_LAT, d_model=48, n_heads=4, d_ff=96, uses_bilinear=False)
    n_pairs = len(train_pairs_idx)
    pair_ep_tokens = 2 * n_pairs * T
    pair_epochs = min(7, total_tokens_target // pair_ep_tokens)
    ssl_epochs = (total_tokens_target - pair_epochs * pair_ep_tokens) // tokens_per_epoch
    assert ssl_epochs * tokens_per_epoch + pair_epochs * pair_ep_tokens == total_tokens_target

    opt = torch.optim.AdamW(pair_model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed + 889)
    tokens_seen = 0
    for _ in range(ssl_epochs):
        pair_model.train()
        perm = torch.randperm(N_seq, generator=gen)
        for start in range(0, N_seq, batch_size):
            xb = X_t[perm[start : start + batch_size]]
            opt.zero_grad(set_to_none=True)
            _, xh, xn = pair_model.forward_ssl(xb, mask_prob=0.15)
            loss = F.mse_loss(xh, xb) + 0.5 * F.mse_loss(xn[:, :-1], xb[:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pair_model.parameters(), 2.0)
            opt.step()
            tokens_seen += int(xb.shape[0] * T)

    p_idx1 = torch.tensor([r[0] for r in train_pairs_idx], dtype=torch.long)
    p_idx2 = torch.tensor([r[1] for r in train_pairs_idx], dtype=torch.long)
    p_same = torch.tensor([r[2] for r in train_pairs_idx], dtype=torch.float32)
    p_rank = torch.tensor([r[3] for r in train_pairs_idx], dtype=torch.float32)
    rank_head = nn.Linear(8, 1)
    opt_p = torch.optim.AdamW(list(pair_model.parameters()) + list(rank_head.parameters()), lr=2.5e-3, weight_decay=1e-4)
    last_loss = 0.0
    for _ in range(pair_epochs):
        pair_model.train()
        perm_p = torch.randperm(n_pairs, generator=gen)
        ep_loss, nb = 0.0, 0
        for start in range(0, n_pairs, 32):
            sl = perm_p[start : start + 32]
            x1, x2 = X_t[p_idx1[sl]], X_t[p_idx2[sl]]
            y_same, y_rk = p_same[sl], p_rank[sl]
            opt_p.zero_grad(set_to_none=True)
            z1, z2 = pair_model.encode(x1), pair_model.encode(x2)
            rec_loss = 0.5 * (F.mse_loss(pair_model.decode(z1), x1) + F.mse_loss(pair_model.decode(z2), x2))
            u1, u2 = F.normalize(z1[:, :, :8].mean(dim=1), dim=-1), F.normalize(z2[:, :, :8].mean(dim=1), dim=-1)
            dist = torch.linalg.norm(u1 - u2, dim=-1)
            ctr_loss = (y_same * (dist**2) + (1.0 - y_same) * (F.relu(1.1 - dist) ** 2)).mean()
            rk_loss = 0.05 * F.mse_loss(rank_head(z1[:, :, :8].mean(dim=1)).squeeze(-1), y_rk)
            loss = rec_loss + 0.6 * ctr_loss + rk_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pair_model.parameters(), 2.0)
            opt_p.step()
            tokens_seen += int(2 * x1.shape[0] * T)
            ep_loss += float(loss.item())
            nb += 1
        last_loss = ep_loss / max(nb, 1)
    pair_model.eval()
    assert tokens_seen == total_tokens_target
    models["Beholder_PairEquiv_Supervised"] = pair_model
    audit["observers"]["Beholder_PairEquiv_Supervised"] = {
        "tier": "TierA_PairSup",
        "supervision_mode": "PAIR_EQUIVALENCE_SUPERVISED_TRAIN_SEEN_ONLY",
        "trainable_params": count_params(pair_model),
        "epochs": f"{ssl_epochs}_ssl+{pair_epochs}_pair",
        "step_tokens_exposed": tokens_seen,
        "bytes_exposed_fp16": tokens_seen * TOKEN_WIRE_BYTES_FP16,
        "final_train_loss": round(last_loss, 6),
        "elapsed_s": round(time.perf_counter() - t_start, 3),
    }
    print(f"  [trained] {'Beholder_PairEquiv_Supervised':34s} (TierA_PairSup  ) params={count_params(pair_model):7d} tok={tokens_seen} loss={last_loss:.5f} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # --- TIER B: INTRINSIC ZERO-LABEL BILINEAR-PAIRING STEM (STRICTLY MATCHED EXPOSURE & k_lat=16!) ---
    t0 = time.perf_counter()
    pca_b = PCAMatchedObserver(AUG_DIM, K_LAT, uses_bilinear=True).fit(X_train_bil_scaled)
    with torch.no_grad():
        pca_b_loss = float(F.mse_loss(pca_b.decode(pca_b.encode(Xb_t)), Xb_t).item())
    models["PCA_Bilinear"] = pca_b
    audit["observers"]["PCA_Bilinear"] = {
        "tier": "TierB_Bilinear",
        "supervision_mode": "UNSUPERVISED_CLOSED_FORM_EXACT_CORPUS",
        "trainable_params": count_params(pca_b),
        "epochs": 1,
        "step_tokens_exposed": tokens_per_epoch,
        "bytes_exposed_fp16": bytes_per_epoch,
        "final_train_loss": round(pca_b_loss, 6),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

    _train_loop("Linear_Bilinear", LinearDynamicalObserver(AUG_DIM, K_LAT, uses_bilinear=True), Xb_t, "TierB_Bilinear", "linear", lr=5e-3)
    _train_loop("SAE_Bilinear", SAEStaticModel(AUG_DIM, n_dict=128, top_k=K_LAT, uses_bilinear=True), Xb_t, "TierB_Bilinear", "sae", lr=5e-3)
    _train_loop("Beholder_Bilinear_BAE", BeholderLoopedBAE(AUG_DIM, K_LAT, d_model=48, n_heads=4, d_ff=96, uses_bilinear=True), Xb_t, "TierB_Bilinear", "ssl_seq", lr=3.5e-3)
    _train_loop("Beholder_Bilinear_StepShuffled_Sham", BeholderLoopedBAE(AUG_DIM, K_LAT, d_model=48, n_heads=4, d_ff=96, uses_bilinear=True), Xb_t, "TierB_Bilinear", "ssl_seq", lr=3.5e-3, shuffle_steps=True)

    return models, audit
