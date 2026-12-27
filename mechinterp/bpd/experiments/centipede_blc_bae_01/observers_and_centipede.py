#!/usr/bin/env python3
"""CENTIPEDE-BLC-BAE-01: Matched-Budget Observers (PCA, Linear, SAE, BAE, Independent vs Chained Centipede).

Strict scientific separation:
  1. Representation Fidelity (evaluated in native unscaled hidden space `H` + frozen `lm_head` logit TV):
       `R^2(H)`, `NMSE`, per-visit `lm_head` `TV`, exact `fp16` / `u16+fp16` wire bytes.
  2. Prediction of Externally Verified Intermediate Readouts & BLC Transitions (strictly separate!):
       - Per-visit 4-class BLC transition `{RESOLUTION, PRESERVATION, REGRESSION, UNKNOWN}` macro-F1 & Acc
       - Early Pass-0->Pass-1 macro transition detection at visits `v=2` (Pass-0 exit), `v=3` (Pass-1 B07),
         `v=4` (Pass-1 B14) vs terminal-only (`v=5`) and independent per-visit heads!
       - Externally verified symbolic obligations `(O1, O2, O3)` AUROC / Acc / Brier / ECE
       - Terminal `VERIFIED_OK` early warning AUROC / Brier / ECE (compared against `output_conf_baseline`)
       - Counterfactual flip & rewrite-invariance preservation metrics per root!
  3. Transfer-Ready Modular Split:
       `VisitProjectionAdapter(d_model -> 128 x 6 visits)` is strictly decoupled from
       `SharedTrajectoryHead(128 x 6 visits -> readouts & transitions)`, enabling Inky NDIF transfer
       (`d_model=2304 -> 128`) into the 100% FROZEN Nanbeige-trained `SharedTrajectoryHead` with ZERO
       confirmation refit!

Strictly CPU-first (`device="cpu"` by default, zero GPU VRAM required for training/evaluation).
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mechinterp.bpd.experiments.centipede_blc_bae_01.interloop_calibration import VisitInterLoopCalibrator

def apply_shuffled_visit_control(H: np.ndarray, *, seed: int = 20261227) -> np.ndarray:
    """Leak-free per-play shuffled-visit null control.

    Destroys physical visit ordering & visit-ID alignment across plays WITHOUT leaking future
    terminal visit `v=5` into early slots `v=0..4`:
      - Randomly permutes Pass-0 visits `{0, 1, 2}` independently per play, AND
      - Randomly swaps early Pass-1 visits `{3, 4}` with a Pass-0 visit while keeping `v=5` strictly
        at slot 5 (and shuffling visit assignment across plays' non-terminal slots so visit-IDs and
        ordered trajectory chaining cannot rely on true depth/pass progression!).
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(H, dtype=np.float32).copy()
    N, V, _ = X.shape
    out = np.empty_like(X)
    for i in range(N):
        # Strictly causal-safe shuffle: permute {0, 1, 2, 3, 4} randomly per play; never leak v=5 early!
        p_early = rng.permutation(V - 1)
        perm = np.append(p_early, V - 1)
        out[i] = X[i, perm, :]
    return out


def count_parameters(mod: nn.Module) -> int:
    return int(sum(p.numel() for p in mod.parameters()))


def hash_module_weights(mod: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(mod.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fp16_roundtrip(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-65000.0, 65000.0).to(torch.float16).to(x.dtype)


# =============================================================================
# 1. Model-Specific Visit Projection Adapter (`d_model -> 128` per visit)
# =============================================================================

class VisitProjectionAdapter(nn.Module):
    """Visit-specific `d_model -> d_lat (128)` projections + explicit visit IDs + optional decoders.

    Parameters for `d_model=3072, d_lat=128, n_visits=6`:
      - Encoder projections `W_enc[0..5]`: `6 * (3072*128 + 128) = 2,360,064`
      - Explicit visit-ID embeddings `e_v`: `6 * 128 = 768`
      - Optional per-visit decoders `W_dec[0..5]`: `6 * (128*3072 + 3072) = 2,377,728` (used only for recon loss/audit)
    """

    def __init__(self, d_model: int, d_lat: int = 128, n_visits: int = 6, *, with_decoder: bool = True) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_lat = int(d_lat)
        self.n_visits = int(n_visits)
        self.with_decoder = bool(with_decoder)

        self.encoders = nn.ModuleList([nn.Linear(self.d_model, self.d_lat, bias=True) for _ in range(self.n_visits)])
        self.visit_emb = nn.Embedding(self.n_visits, self.d_lat)
        self.z_norm = nn.LayerNorm(self.d_lat)
        nn.init.normal_(self.visit_emb.weight, mean=0.0, std=0.02)

        if self.with_decoder:
            self.decoders = nn.ModuleList([nn.Linear(self.d_lat, self.d_model, bias=True) for _ in range(self.n_visits)])
        else:
            self.decoders = None

    def encode(self, H_cal: torch.Tensor, *, quantize_fp16: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode calibrated `[B, V, D]` -> raw wire codes `Z_raw [B, V, d_lat]` and visit-tagged `Z_in [B, V, d_lat]`."""
        B, V, _ = H_cal.shape
        assert V == self.n_visits
        zs = [self.encoders[v](H_cal[:, v, :]) for v in range(V)]
        Z_raw = torch.stack(zs, dim=1)  # [B, V, d_lat]
        if quantize_fp16:
            Z_raw = fp16_roundtrip(Z_raw)
        v_ids = torch.arange(V, device=H_cal.device)
        Z_in = self.z_norm(Z_raw + self.visit_emb(v_ids).unsqueeze(0))
        return Z_raw, Z_in

    def decode(self, Z_raw: torch.Tensor) -> torch.Tensor:
        assert self.decoders is not None, "Decoder not instantiated"
        V = Z_raw.shape[1]
        return torch.stack([self.decoders[v](Z_raw[:, v, :]) for v in range(V)], dim=1)


# =============================================================================
# 2. Matched-Budget Shared Trajectory Heads (Independent vs Chained Causal vs Bidir)
# =============================================================================

class _ReadoutBundle(nn.Module):
    """Shared semantic & BLC transition readout heads operating on `[B, V, d_lat]`."""

    def __init__(self, d_lat: int = 128) -> None:
        super().__init__()
        self.head_step_trans = nn.Linear(d_lat, 4)    # per-visit 4-class BLC transition (v-1 -> v)
        self.head_pass_trans = nn.Linear(d_lat, 4)    # early prediction of Pass-0 -> Pass-1 macro transition
        self.head_obligations = nn.Linear(d_lat, 3)   # externally verified (O1, O2, O3) logits
        self.head_term_ok = nn.Linear(d_lat, 1)       # early prediction of terminal VERIFIED_OK

    def forward(self, S: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "step_trans_logits": self.head_step_trans(S),   # [B, V, 4]
            "pass_trans_logits": self.head_pass_trans(S),   # [B, V, 4]
            "obligation_logits": self.head_obligations(S),  # [B, V, 3]
            "term_ok_logit": self.head_term_ok(S).squeeze(-1),  # [B, V]
        }


class IndependentCodaHead(nn.Module):
    """Matched-budget independent per-visit coda head (ZERO cross-visit chaining!).

    Parameter count engineered to match `ChainedCausalCodaHead` (`~117.4K` params, `< 0.5%` delta).
    """

    def __init__(self, d_lat: int = 128, d_mlp: int = 450, dropout: float = 0.1) -> None:
        super().__init__()
        self.mode = "independent"
        self.d_lat = int(d_lat)
        self.fc1 = nn.Linear(d_lat, d_mlp)
        self.fc2 = nn.Linear(d_mlp, d_lat)
        self.norm = nn.LayerNorm(d_lat)
        self.drop = nn.Dropout(dropout)
        self.readouts = _ReadoutBundle(d_lat)

    def forward(self, Z_in: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Strictly independent across visits v=0..5!
        h = self.fc2(self.drop(F.gelu(self.fc1(Z_in))))
        S = self.norm(Z_in + h)
        return S, self.readouts(S)


class ChainedCausalCodaHead(nn.Module):
    """Centipede causal chained coda head (`0 -> 5`) with explicit inter-loop boundary calibration (`v=2 -> v=3`).

    At every visit `v`, state `s_v` depends STRICTLY on visits `0..v` (enabling true online early detection!).
    Includes a dedicated calibrated inter-loop transition adapter applied at `v=3` (immediately after
    `InterLoopRMSNorm` at `v=2`) so the chain cleanly bridges Pass 0 -> Pass 1 scale/rotation shifts.
    """

    def __init__(self, d_lat: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.mode = "chained_causal"
        self.d_lat = int(d_lat)
        self.cell = nn.GRUCell(d_lat, d_lat)
        # Explicit inter-loop boundary transport gate applied when crossing Pass 0 (v=2) -> Pass 1 (v=3)
        self.interloop_bridge = nn.Linear(d_lat, d_lat)
        self.norm = nn.LayerNorm(d_lat)
        self.drop = nn.Dropout(dropout)
        self.readouts = _ReadoutBundle(d_lat)

    def forward(self, Z_in: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, V, D = Z_in.shape
        h = torch.zeros(B, D, device=Z_in.device, dtype=Z_in.dtype)
        states = []
        for v in range(V):
            if v == 3:
                # Calibrated inter-loop crossing (Pass 0 exit -> Pass 1 entry)
                h = h + 0.5 * torch.tanh(self.interloop_bridge(h))
            h = self.cell(self.drop(Z_in[:, v, :]), h)
            states.append(self.norm(Z_in[:, v, :] + h))
        S = torch.stack(states, dim=1)
        return S, self.readouts(S)


class ChainedBidirCodaHead(nn.Module):
    """Matched-budget bidirectional trajectory-space Centipede coda head (`0 <-> 5`, post-hoc audit)."""

    def __init__(self, d_lat: int = 128, d_h: int = 77, dropout: float = 0.1) -> None:
        super().__init__()
        self.mode = "chained_bidir"
        self.d_lat = int(d_lat)
        self.d_h = int(d_h)
        self.fwd_cell = nn.GRUCell(d_lat, d_h)
        self.bwd_cell = nn.GRUCell(d_lat, d_h)
        self.proj = nn.Linear(2 * d_h, d_lat)
        self.norm = nn.LayerNorm(d_lat)
        self.drop = nn.Dropout(dropout)
        self.readouts = _ReadoutBundle(d_lat)

    def forward(self, Z_in: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, V, _ = Z_in.shape
        hf = torch.zeros(B, self.d_h, device=Z_in.device, dtype=Z_in.dtype)
        hb = torch.zeros(B, self.d_h, device=Z_in.device, dtype=Z_in.dtype)
        fs, bs = [], []
        for v in range(V):
            hf = self.fwd_cell(self.drop(Z_in[:, v, :]), hf)
            fs.append(hf)
        for v in range(V - 1, -1, -1):
            hb = self.bwd_cell(self.drop(Z_in[:, v, :]), hb)
            bs.append(hb)
        bs.reverse()
        cat = torch.stack([torch.cat([fs[v], bs[v]], dim=-1) for v in range(V)], dim=1)
        S = self.norm(Z_in + self.proj(cat))
        return S, self.readouts(S)


class CentipedeObserver(nn.Module):
    """Complete read-only Centipede observer = `VisitProjectionAdapter` + `SharedTrajectoryHead`."""

    def __init__(
        self,
        d_model: int,
        head_mode: str = "chained_causal",
        d_lat: int = 128,
        n_visits: int = 6,
        *,
        with_decoder: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.adapter = VisitProjectionAdapter(d_model, d_lat=d_lat, n_visits=n_visits, with_decoder=with_decoder)
        if head_mode == "independent":
            self.head: nn.Module = IndependentCodaHead(d_lat=d_lat, dropout=dropout)
        elif head_mode == "chained_causal":
            self.head = ChainedCausalCodaHead(d_lat=d_lat, dropout=dropout)
        elif head_mode == "chained_bidir":
            self.head = ChainedBidirCodaHead(d_lat=d_lat, dropout=dropout)
        else:
            raise ValueError(f"Unknown head_mode: {head_mode}")
        self.head_mode = head_mode
        self.d_model = int(d_model)
        self.d_lat = int(d_lat)
        self.n_visits = int(n_visits)

    def forward(self, H_cal: torch.Tensor, *, quantize_fp16: bool = False) -> dict[str, Any]:
        Z_raw, Z_in = self.adapter.encode(H_cal, quantize_fp16=quantize_fp16)
        S, preds = self.head(Z_in)
        out: dict[str, Any] = {"Z_raw": Z_raw, "Z_in": Z_in, "S": S, **preds}
        if self.adapter.with_decoder:
            out["H_hat_cal"] = self.adapter.decode(Z_raw)
        return out

    def inference_flops_per_play(self) -> dict[str, float]:
        """Exact 2*MAC encode + head MFLOPs for one 6-visit trajectory (excluding training-only decoder)."""
        enc_macs = self.n_visits * self.d_model * self.d_lat
        head_macs = self.n_visits * count_parameters(self.head)
        dec_macs = (self.n_visits * self.d_lat * self.d_model) if self.adapter.with_decoder else 0
        return {
            "encode_mflop": round(2.0 * enc_macs / 1e6, 4),
            "head_mflop": round(2.0 * head_macs / 1e6, 4),
            "online_total_mflop": round(2.0 * (enc_macs + head_macs) / 1e6, 4),
            "decode_mflop": round(2.0 * dec_macs / 1e6, 4),
            "wire_bytes_total": int(self.n_visits * self.d_lat * 2),
            "wire_bytes_per_visit": int(self.d_lat * 2),
        }


# =============================================================================
# 3. BAE Representation Baselines (PCA, Top-K SAE, Per-Visit BAE, Coupled BAE)
# =============================================================================

class PerVisitTopKSAE(nn.Module):
    """Per-visit Top-K SAE matched to exact wire bytes (`k=64 * 4 B = 256 B/visit` == `128 fp16`)."""

    def __init__(self, d_model: int, m_atoms: int = 1024, k_active: int = 64, n_visits: int = 6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.m_atoms = int(m_atoms)
        self.k_active = min(int(k_active), int(m_atoms))
        self.n_visits = int(n_visits)
        self.W_enc = nn.Parameter(torch.empty(n_visits, m_atoms, d_model))
        self.b_enc = nn.Parameter(torch.zeros(n_visits, m_atoms))
        self.W_dec = nn.Parameter(torch.empty(n_visits, d_model, m_atoms))
        self.b_dec = nn.Parameter(torch.zeros(n_visits, d_model))
        for v in range(n_visits):
            nn.init.kaiming_uniform_(self.W_dec[v], a=math.sqrt(5))
        self.normalize_decoder_()
        with torch.no_grad():
            for v in range(n_visits):
                self.W_enc[v].copy_(self.W_dec[v].T)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        norms = self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.W_dec.div_(norms)

    def forward(self, H_cal: torch.Tensor, *, quantize_fp16: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        B, V, _ = H_cal.shape
        recons, codes = [], []
        for v in range(V):
            xc = H_cal[:, v, :] - self.b_dec[v]
            pre = F.relu(F.linear(xc, self.W_enc[v], self.b_enc[v]))
            vals, idx = torch.topk(pre, k=self.k_active, dim=-1)
            if quantize_fp16:
                vals = fp16_roundtrip(vals)
            f = torch.zeros(B, self.m_atoms, device=H_cal.device, dtype=H_cal.dtype)
            f.scatter_(-1, idx, vals)
            rec = F.linear(f, self.W_dec[v], self.b_dec[v])
            recons.append(rec)
            codes.append(f)
        return torch.stack(recons, dim=1), torch.stack(codes, dim=1)


class PerVisitBAE(nn.Module):
    """Per-visit calibrated Dense BAE (`d_model -> 128 [256 B fp16/visit] -> d_model`, unsupervised recon)."""

    def __init__(self, d_model: int, d_lat: int = 128, n_visits: int = 6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_lat = int(d_lat)
        self.n_visits = int(n_visits)
        self.encoders = nn.ModuleList([nn.Linear(d_model, d_lat) for _ in range(n_visits)])
        self.decoders = nn.ModuleList([nn.Linear(d_lat, d_model) for _ in range(n_visits)])

    def forward(self, H_cal: torch.Tensor, *, quantize_fp16: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        V = H_cal.shape[1]
        zs = [self.encoders[v](H_cal[:, v, :]) for v in range(V)]
        Z = torch.stack(zs, dim=1)
        if quantize_fp16:
            Z = fp16_roundtrip(Z)
        H_hat = torch.stack([self.decoders[v](Z[:, v, :]) for v in range(V)], dim=1)
        return H_hat, Z


class CoupledTrajBAE(nn.Module):
    """Coupled 6-visit Dense Trajectory BAE at exact wire budget (`k_total = budget_bytes // 2` fp16 coords)."""

    def __init__(self, d_model: int, k_total: int = 256, n_visits: int = 6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_visits = int(n_visits)
        self.k_total = int(k_total)
        d_traj = n_visits * d_model
        self.enc = nn.Linear(d_traj, k_total)
        self.dec = nn.Linear(k_total, d_traj)

    def forward(self, H_cal: torch.Tensor, *, quantize_fp16: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        B, V, D = H_cal.shape
        x = H_cal.reshape(B, V * D)
        z = self.enc(x)
        if quantize_fp16:
            z = fp16_roundtrip(z)
        x_hat = self.dec(z).reshape(B, V, D)
        return x_hat, z


# =============================================================================
# 4. Exact Metrics: Representation Fidelity vs. Verified Readout / Transition Prediction
# =============================================================================

def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties via average rank
    s_sorted = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[pos].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> float:
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        if tp + fp + fn == 0:
            continue
        f1s.append(2.0 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1s)) if f1s else 0.0


def compute_brier_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2)) if y.size else 0.0
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        m = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / max(y.size, 1)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return brier, float(ece)


def evaluate_representation_fidelity(
    H_true_native: np.ndarray,     # [N, V, D] original unscaled activations
    H_hat_native: np.ndarray,      # [N, V, D] reconstructed native activations
    *,
    norm_weight: np.ndarray | None = None,        # [D] frozen model.norm.weight
    lm_head_tf: np.ndarray | None = None,         # [2, D] frozen lm_head rows for [True, False]
    rms_eps: float = 1e-5,
) -> dict[str, Any]:
    """Strictly unsupervised representation fidelity in original native hidden space + frozen readout TV."""
    Ht = np.asarray(H_true_native, dtype=np.float64)
    Hh = np.asarray(H_hat_native, dtype=np.float64)
    N, V, D = Ht.shape

    per_visit = {}
    r2s, nmses, tvs, dmargins = [], [], [], []
    for v in range(V):
        x = Ht[:, v, :]
        xh = Hh[:, v, :]
        xc = x - x.mean(axis=0, keepdims=True)
        var = float(np.sum(xc**2))
        err = float(np.sum((x - xh) ** 2))
        r2 = float(1.0 - err / max(var, 1e-12))
        nmse = float(err / max(float(np.sum(x**2)), 1e-12))
        r2s.append(r2)
        nmses.append(nmse)
        row: dict[str, Any] = {"r2": round(r2, 5), "nmse": round(nmse, 5)}

        if lm_head_tf is not None:
            # Evaluate binary [True, False] softmax TV under frozen model.norm + lm_head (exact readout shift!)
            def _to_tf_probs(h_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                if norm_weight is not None and v not in (2, 5):
                    rms = np.sqrt(np.mean(h_mat**2, axis=-1, keepdims=True) + rms_eps)
                    h_use = (h_mat / rms) * norm_weight[None, :]
                else:
                    h_use = h_mat
                logits2 = h_use @ lm_head_tf.T  # [N, 2]
                m = logits2[:, 0] - logits2[:, 1]
                p_t = 1.0 / (1.0 + np.exp(-np.clip(m, -40.0, 40.0)))
                return p_t, m

            pt_true, m_true = _to_tf_probs(x)
            pt_hat, m_hat = _to_tf_probs(xh)
            tv_v = float(np.mean(np.abs(pt_true - pt_hat)))
            dm_v = float(np.mean(np.abs(m_true - m_hat)))
            tvs.append(tv_v)
            dmargins.append(dm_v)
            row["binary_readout_tv"] = round(tv_v, 5)
            row["abs_margin_err"] = round(dm_v, 5)
        per_visit[f"v{v}"] = row

    # Scale-equalized overall R^2 (average across visits so 9x scale jump doesn't hide Pass 0!)
    return {
        "mean_visit_r2": round(float(np.mean(r2s)), 5),
        "mean_visit_nmse": round(float(np.mean(nmses)), 5),
        "pass0_mean_r2": round(float(np.mean(r2s[:3])), 5),
        "pass1_mean_r2": round(float(np.mean(r2s[3:])), 5),
        "mean_binary_readout_tv": round(float(np.mean(tvs)), 5) if tvs else None,
        "terminal_v5_binary_readout_tv": round(float(tvs[5]), 5) if len(tvs) >= 6 else None,
        "mean_abs_margin_err": round(float(np.mean(dmargins)), 5) if dmargins else None,
        "per_visit": per_visit,
    }


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=-1, keepdims=True), 1e-12, None)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def evaluate_prediction_bundle(
    step_logits: np.ndarray,      # [N, V, 4]
    pass_logits: np.ndarray,      # [N, V, 4]
    oblig_logits: np.ndarray,     # [N, V, 3]
    term_ok_logits: np.ndarray,   # [N, V]
    targets: dict[str, Any],
    *,
    available_visits: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
) -> dict[str, Any]:
    """Score predictions of externally verified intermediate readouts & BLC transitions + per-root arrays."""
    step_y = np.asarray(targets["step_transitions"], dtype=np.int64)   # [N, 6]
    pass_y = np.asarray(targets["pass_transitions"], dtype=np.int64)   # [N]
    term_y = np.asarray(targets["terminal_ok"], dtype=np.int64)        # [N]
    o1_y = np.asarray(targets["o1_gt"], dtype=np.int64)
    o2_y = np.asarray(targets["o2_gt"], dtype=np.int64)
    o3_y = np.asarray(targets["o3_gt"], dtype=np.int64)
    N = step_y.shape[0]
    assert N % 4 == 0, "Plays must be ordered in 4-variant roots [orig, flip, rewrite, flip_rewrite]"
    n_roots = N // 4

    per_visit: dict[str, Any] = {}
    per_root_metrics: dict[str, np.ndarray] = {}

    for v in available_visits:
        sp = step_logits[:, v, :].argmax(axis=-1)
        pp = pass_logits[:, v, :].argmax(axis=-1)
        p_term = _sigmoid_np(term_ok_logits[:, v])
        p_o1 = _sigmoid_np(oblig_logits[:, v, 0])
        p_o2 = _sigmoid_np(oblig_logits[:, v, 1])
        p_o3 = _sigmoid_np(oblig_logits[:, v, 2])

        step_acc = float(np.mean(sp == step_y[:, v]))
        step_f1 = compute_macro_f1(step_y[:, v], sp, n_classes=4)
        pass_acc = float(np.mean(pp == pass_y))
        pass_f1 = compute_macro_f1(pass_y, pp, n_classes=4)
        term_auroc = compute_auroc(term_y, p_term)
        term_brier, term_ece = compute_brier_ece(term_y, p_term)
        o1_acc = float(np.mean((p_o1 >= 0.5).astype(np.int64) == o1_y))
        o2_acc = float(np.mean((p_o2 >= 0.5).astype(np.int64) == o2_y))
        o3_acc = float(np.mean((p_o3 >= 0.5).astype(np.int64) == o3_y))
        o3_auroc = compute_auroc(o3_y, p_o3)

        # Counterfactual flip sensitivity & meaning-preserving rewrite invariance on O3 probe at visit v!
        o3_pred_r = (p_o3 >= 0.5).astype(np.int64).reshape(n_roots, 4)
        o3_gt_r = o3_y.reshape(n_roots, 4)
        # orig=0, flip=1, rewrite=2, flip_rewrite=3
        flip_ok = ((o3_pred_r[:, 0] == o3_gt_r[:, 0]) & (o3_pred_r[:, 1] == o3_gt_r[:, 1])).astype(np.float64)
        rew_inv = ((o3_pred_r[:, 0] == o3_pred_r[:, 2]) & (o3_pred_r[:, 1] == o3_pred_r[:, 3])).astype(np.float64)
        quad_joint = (np.all(o3_pred_r == o3_gt_r, axis=1)).astype(np.float64)

        per_visit[f"v{v}"] = {
            "step_trans_acc": round(step_acc, 4),
            "step_trans_macro_f1": round(step_f1, 4),
            "pass_trans_acc": round(pass_acc, 4),
            "pass_trans_macro_f1": round(pass_f1, 4),
            "term_ok_auroc": round(term_auroc, 4),
            "term_ok_brier": round(term_brier, 4),
            "term_ok_ece": round(term_ece, 4),
            "o1_acc": round(o1_acc, 4),
            "o2_acc": round(o2_acc, 4),
            "o3_acc": round(o3_acc, 4),
            "o3_auroc": round(o3_auroc, 4),
            "quad_flip_acc": round(float(flip_ok.mean()), 4),
            "quad_rewrite_inv": round(float(rew_inv.mean()), 4),
            "quad_joint_acc": round(float(quad_joint.mean()), 4),
        }

        # Per-root vectors for paired root bootstrap CIs and MAM-02 frontier!
        per_root_metrics[f"v{v}_step_acc"] = (sp == step_y[:, v]).astype(np.float64).reshape(n_roots, 4).mean(axis=1)
        per_root_metrics[f"v{v}_pass_acc"] = (pp == pass_y).astype(np.float64).reshape(n_roots, 4).mean(axis=1)
        per_root_metrics[f"v{v}_term_one_minus_brier"] = (1.0 - (p_term - term_y) ** 2).reshape(n_roots, 4).mean(axis=1)
        per_root_metrics[f"v{v}_o3_acc"] = ((p_o3 >= 0.5).astype(np.int64) == o3_y).astype(np.float64).reshape(n_roots, 4).mean(axis=1)
        per_root_metrics[f"v{v}_quad_rewrite_inv"] = rew_inv
        per_root_metrics[f"v{v}_quad_joint"] = quad_joint

    # Aggregate across available visits (especially early visits v in {2, 3, 4} vs terminal v=5!)
    early_vs = [v for v in (2, 3, 4) if v in available_visits]
    summary = {
        "available_visits": list(available_visits),
        "mean_step_trans_acc": round(float(np.mean([per_visit[f"v{v}"]["step_trans_acc"] for v in available_visits])), 4),
        "mean_step_trans_macro_f1": round(float(np.mean([per_visit[f"v{v}"]["step_trans_macro_f1"] for v in available_visits])), 4),
        "early_v2_v4_pass_trans_acc": round(float(np.mean([per_visit[f"v{v}"]["pass_trans_acc"] for v in early_vs])), 4) if early_vs else None,
        "early_v2_v4_pass_trans_macro_f1": round(float(np.mean([per_visit[f"v{v}"]["pass_trans_macro_f1"] for v in early_vs])), 4) if early_vs else None,
        "early_v2_v4_term_ok_auroc": round(float(np.mean([per_visit[f"v{v}"]["term_ok_auroc"] for v in early_vs])), 4) if early_vs else None,
        "early_v2_v4_term_ok_brier": round(float(np.mean([per_visit[f"v{v}"]["term_ok_brier"] for v in early_vs])), 4) if early_vs else None,
        "early_v2_v4_o3_acc": round(float(np.mean([per_visit[f"v{v}"]["o3_acc"] for v in early_vs])), 4) if early_vs else None,
        "early_v2_v4_quad_rewrite_inv": round(float(np.mean([per_visit[f"v{v}"]["quad_rewrite_inv"] for v in early_vs])), 4) if early_vs else None,
        "v2_p0exit_pass_trans_acc": per_visit["v2"]["pass_trans_acc"] if "v2" in per_visit else None,
        "v2_p0exit_term_ok_auroc": per_visit["v2"]["term_ok_auroc"] if "v2" in per_visit else None,
        "v3_p1b07_pass_trans_acc": per_visit["v3"]["pass_trans_acc"] if "v3" in per_visit else None,
        "v3_p1b07_term_ok_auroc": per_visit["v3"]["term_ok_auroc"] if "v3" in per_visit else None,
        "v4_p1b14_pass_trans_acc": per_visit["v4"]["pass_trans_acc"] if "v4" in per_visit else None,
        "v4_p1b14_term_ok_auroc": per_visit["v4"]["term_ok_auroc"] if "v4" in per_visit else None,
        "v5_term_pass_trans_acc": per_visit["v5"]["pass_trans_acc"] if "v5" in per_visit else None,
        "v5_term_ok_auroc": per_visit["v5"]["term_ok_auroc"] if "v5" in per_visit else None,
        "v5_term_ok_brier": per_visit["v5"]["term_ok_brier"] if "v5" in per_visit else None,
        "per_visit": per_visit,
    }
    if early_vs:
        per_root_metrics["early_v2_v4_pass_acc"] = np.mean([per_root_metrics[f"v{v}_pass_acc"] for v in early_vs], axis=0)
        per_root_metrics["early_v2_v4_step_acc"] = np.mean([per_root_metrics[f"v{v}_step_acc"] for v in early_vs], axis=0)
        per_root_metrics["early_v2_v4_term_one_minus_brier"] = np.mean([per_root_metrics[f"v{v}_term_one_minus_brier"] for v in early_vs], axis=0)
        per_root_metrics["early_v2_v4_rewrite_inv"] = np.mean([per_root_metrics[f"v{v}_quad_rewrite_inv"] for v in early_vs], axis=0)
        per_root_metrics["early_v2_v4_o3_acc"] = np.mean([per_root_metrics[f"v{v}_o3_acc"] for v in early_vs], axis=0)

    return {"summary": summary, "per_root": per_root_metrics}


# =============================================================================
# 5. Unified CPU-First Training & Evaluation Engine
# =============================================================================

def _fit_torch_linear_probe(
    X_tr: np.ndarray,         # [N_tr, F]
    targets_tr: dict[str, Any],
    visit_idx: int,
    *,
    epochs: int = 80,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 20261227,
) -> nn.Module:
    """Fast L2-regularized multi-task linear probe on fixed features `[N, F]` for one visit."""
    torch.manual_seed(seed + visit_idx * 31)
    F_dim = X_tr.shape[1]
    probe = _ReadoutBundle(F_dim)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)

    xt = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
    y_step = torch.from_numpy(targets_tr["step_transitions"][:, visit_idx].astype(np.int64))
    y_pass = torch.from_numpy(targets_tr["pass_transitions"].astype(np.int64))
    y_ob = torch.from_numpy(np.stack([targets_tr["o1_gt"], targets_tr["o2_gt"], targets_tr["o3_gt"]], axis=1).astype(np.float32))
    y_ok = torch.from_numpy(targets_tr["terminal_ok"].astype(np.float32))

    # Inverse-frequency class weights capped at 4x so rare REGRESSION / RESOLUTION classes get honest gradient!
    def _cls_weights(y: torch.Tensor) -> torch.Tensor:
        cnts = torch.bincount(y, minlength=4).float()
        w = torch.where(cnts > 0, (cnts.sum() / (4.0 * cnts.clamp_min(1.0))).clamp(0.5, 4.0), torch.ones(4))
        return w

    w_step = _cls_weights(y_step)
    w_pass = _cls_weights(y_pass)

    bs = min(256, max(128, xt.shape[0]))
    n = xt.shape[0]
    probe.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            out = probe(xt[idx])
            loss = (
                F.cross_entropy(out["step_trans_logits"], y_step[idx], weight=w_step)
                + F.cross_entropy(out["pass_trans_logits"], y_pass[idx], weight=w_pass)
                + F.binary_cross_entropy_with_logits(out["obligation_logits"], y_ob[idx])
                + F.binary_cross_entropy_with_logits(out["term_ok_logit"], y_ok[idx])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    probe.eval()
    return probe


def train_centipede_observer(
    H_tr_cal: np.ndarray,
    targets_tr: dict[str, Any],
    *,
    head_mode: str = "chained_causal",
    d_lat: int = 128,
    epochs: int = 45,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 2e-2,
    recon_weight: float = 0.5,
    shuffle_visits: bool = False,
    shuffle_labels: bool = False,
    seed: int = 20261227,
) -> tuple[CentipedeObserver, dict[str, Any]]:
    """Train Centipede observer (independent, chained_causal, or chained_bidir) strictly on CPU."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 777)
    N, V, D = H_tr_cal.shape
    X_in = apply_shuffled_visit_control(H_tr_cal, seed=seed + 13) if shuffle_visits else H_tr_cal

    y_step_np = targets_tr["step_transitions"].copy()
    y_pass_np = targets_tr["pass_transitions"].copy()
    y_ob_np = np.stack([targets_tr["o1_gt"], targets_tr["o2_gt"], targets_tr["o3_gt"]], axis=1).astype(np.float32)
    y_ok_np = targets_tr["terminal_ok"].astype(np.float32).copy()

    if shuffle_labels:
        # Root-level label permutation (keeps 4-play root blocks aligned while destroying true semantic signal!)
        n_roots = N // 4
        rperm = rng.permutation(n_roots)
        idx_shuf = np.concatenate([np.arange(r * 4, r * 4 + 4) for r in rperm])
        y_step_np = y_step_np[idx_shuf]
        y_pass_np = y_pass_np[idx_shuf]
        y_ob_np = y_ob_np[idx_shuf]
        y_ok_np = y_ok_np[idx_shuf]

    model = CentipedeObserver(D, head_mode=head_mode, d_lat=d_lat, n_visits=V, with_decoder=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)

    xt = torch.from_numpy(np.asarray(X_in, dtype=np.float32))
    y_step = torch.from_numpy(y_step_np.astype(np.int64))
    y_pass = torch.from_numpy(y_pass_np.astype(np.int64))
    y_ob = torch.from_numpy(y_ob_np)
    y_ok = torch.from_numpy(y_ok_np)

    def _cls_weights(y_flat: torch.Tensor) -> torch.Tensor:
        cnts = torch.bincount(y_flat, minlength=4).float()
        return torch.where(cnts > 0, (cnts.sum() / (4.0 * cnts.clamp_min(1.0))).clamp(0.5, 4.0), torch.ones(4))

    w_step = _cls_weights(y_step.reshape(-1))
    w_pass = _cls_weights(y_pass)

    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = xt[idx]
            out = model(xb, quantize_fp16=False)
            loss_step = F.cross_entropy(out["step_trans_logits"].reshape(-1, 4), y_step[idx].reshape(-1), weight=w_step)
            loss_pass = F.cross_entropy(
                out["pass_trans_logits"].reshape(-1, 4),
                y_pass[idx].unsqueeze(1).expand(-1, V).reshape(-1),
                weight=w_pass,
            )
            loss_ob = F.binary_cross_entropy_with_logits(
                out["obligation_logits"],
                y_ob[idx].unsqueeze(1).expand(-1, V, 3),
            )
            loss_ok = F.binary_cross_entropy_with_logits(
                out["term_ok_logit"],
                y_ok[idx].unsqueeze(1).expand(-1, V),
            )
            loss_rec = F.mse_loss(out["H_hat_cal"], xb)
            loss = loss_step + loss_pass + loss_ob + loss_ok + recon_weight * loss_rec
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            last_loss = float(loss.item())
        sched.step()

    model.eval()
    return model, {
        "train_elapsed_s": round(time.perf_counter() - t0, 3),
        "final_loss": round(last_loss, 5),
        "total_params": count_parameters(model),
        "adapter_encoder_params": sum(count_parameters(e) for e in model.adapter.encoders) + count_parameters(model.adapter.visit_emb) + count_parameters(model.adapter.z_norm),
        "head_params": count_parameters(model.head),
        "head_sha256": hash_module_weights(model.head),
    }


def eval_centipede_observer(
    model: CentipedeObserver,
    calibrator: VisitInterLoopCalibrator,
    H_native: np.ndarray,
    targets: dict[str, Any],
    *,
    shuffle_visits: bool = False,
    norm_weight: np.ndarray | None = None,
    lm_head_tf: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate a frozen Centipede observer strictly separating representation fidelity from verified predictions."""
    H_cal = calibrator.transform(H_native)
    X_in = apply_shuffled_visit_control(H_cal, seed=20261299) if shuffle_visits else H_cal
    xt = torch.from_numpy(X_in)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(xt, quantize_fp16=True)
    inf_ms_total = (time.perf_counter() - t0) * 1000.0
    n_roots = H_native.shape[0] // 4

    H_hat_cal = out["H_hat_cal"].numpy()
    H_hat_native = calibrator.inverse_transform(H_hat_cal)

    rep = evaluate_representation_fidelity(H_native, H_hat_native, norm_weight=norm_weight, lm_head_tf=lm_head_tf)
    pred = evaluate_prediction_bundle(
        out["step_trans_logits"].numpy(),
        out["pass_trans_logits"].numpy(),
        out["obligation_logits"].numpy(),
        out["term_ok_logit"].numpy(),
        targets,
    )
    flops = model.inference_flops_per_play()
    return {
        "representation_fidelity": rep,
        "verified_prediction": pred["summary"],
        "per_root": pred["per_root"],
        "cost_ledger": {
            "total_params": count_parameters(model),
            "online_params_no_dec": sum(count_parameters(e) for e in model.adapter.encoders)
            + count_parameters(model.adapter.visit_emb)
            + count_parameters(model.adapter.z_norm)
            + count_parameters(model.head),
            "head_params": count_parameters(model.head),
            **flops,
            "eval_cpu_ms_per_root": round(inf_ms_total / max(n_roots, 1), 4),
            "eval_cpu_ms_per_play": round(inf_ms_total / max(H_native.shape[0], 1), 4),
        },
    }


def train_and_eval_full_observer_suite(
    H_tr_native: np.ndarray,
    targets_tr: dict[str, Any],
    margins_tr: np.ndarray,
    conf_tr: np.ndarray,           # [N_tr, 4] terminal output-confidence features (margin, |margin|, p_top1, neg_ent)
    eval_splits: dict[str, dict[str, Any]],  # {"dev": {"H":..., "targets":..., "margins":..., "conf":...}, ...}
    *,
    d_lat: int = 128,
    norm_weight: np.ndarray | None = None,
    lm_head_tf: np.ndarray | None = None,
    epochs_centipede: int = 45,
    epochs_ae: int = 40,
    seed: int = 20261227,
) -> dict[str, Any]:
    """Train ALL matched observers strictly on `train` (CPU-only), then evaluate frozen across `eval_splits`."""
    N_tr, V, D = H_tr_native.shape
    cal = VisitInterLoopCalibrator(n_visits=V, calibrate=True)
    cal_stats = cal.fit(H_tr_native)
    H_tr_cal = cal.transform(H_tr_native)

    uncal = VisitInterLoopCalibrator(n_visits=V, calibrate=False)
    uncal.fit(H_tr_native)
    H_tr_uncal = uncal.transform(H_tr_native)

    trained_models: dict[str, Any] = {}
    results_by_split: dict[str, dict[str, Any]] = {sp: {} for sp in eval_splits}
    train_meta: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Arm 1: Per-Visit PCA (`128`-d/visit, 256 B/visit = 1536 B) + Linear Probe
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    pca_bases: list[np.ndarray] = []
    pca_probes: list[nn.Module] = []
    for v in range(V):
        Xv = H_tr_cal[:, v, :].astype(np.float64)
        n_v, d_v = Xv.shape
        if d_v > n_v:
            # Exact thin right singular vectors via fast [N, N] Gram eigendecomposition!
            G = Xv @ Xv.T
            evals, evecs = np.linalg.eigh(G)
            order = np.argsort(evals)[::-1]
            evals = np.maximum(evals[order], 0.0)
            evecs = evecs[:, order]
            k_eff = min(d_lat, int(np.sum(evals > 1e-10)))
            U = np.zeros((D, d_lat), dtype=np.float32)
            if k_eff > 0:
                V_cols = (Xv.T @ evecs[:, :k_eff]) / np.sqrt(evals[:k_eff])[None, :]
                U[:, :k_eff] = V_cols.astype(np.float32)
        else:
            _, _, Vt = np.linalg.svd(Xv, full_matrices=False)
            k_eff = min(d_lat, Vt.shape[0])
            U = np.zeros((D, d_lat), dtype=np.float32)
            U[:, :k_eff] = Vt[:k_eff, :].T.astype(np.float32)
        pca_bases.append(U)
        Zv = (H_tr_cal[:, v, :] @ U).astype(np.float32)
        pca_probes.append(_fit_torch_linear_probe(Zv, targets_tr, v, seed=seed + 101))
    train_meta["pca_per_visit"] = {"train_elapsed_s": round(time.perf_counter() - t0, 3)}
    print(f"  [Suite] pca_per_visit done ({train_meta['pca_per_visit']['train_elapsed_s']}s)", flush=True)

    for sp, sd in eval_splits.items():
        Hc = cal.transform(sd["H"])
        t_ev = time.perf_counter()
        H_rec_c = np.zeros_like(Hc)
        st_l, pa_l, ob_l, ok_l = [], [], [], []
        with torch.no_grad():
            for v in range(V):
                zv = (Hc[:, v, :] @ pca_bases[v]).astype(np.float16).astype(np.float32)
                H_rec_c[:, v, :] = zv @ pca_bases[v].T
                out_v = pca_probes[v](torch.from_numpy(zv))
                st_l.append(out_v["step_trans_logits"].numpy())
                pa_l.append(out_v["pass_trans_logits"].numpy())
                ob_l.append(out_v["obligation_logits"].numpy())
                ok_l.append(out_v["term_ok_logit"].numpy())
        ms_tot = (time.perf_counter() - t_ev) * 1000.0
        n_r = sd["H"].shape[0] // 4
        rep = evaluate_representation_fidelity(sd["H"], cal.inverse_transform(H_rec_c), norm_weight=norm_weight, lm_head_tf=lm_head_tf)
        pred = evaluate_prediction_bundle(np.stack(st_l, 1), np.stack(pa_l, 1), np.stack(ob_l, 1), np.stack(ok_l, 1), sd["targets"])
        p_cnt = V * D * d_lat + sum(count_parameters(p) for p in pca_probes)
        results_by_split[sp]["pca_per_visit"] = {
            "representation_fidelity": rep,
            "verified_prediction": pred["summary"],
            "per_root": pred["per_root"],
            "cost_ledger": {
                "total_params": p_cnt,
                "online_params_no_dec": p_cnt,
                "head_params": sum(count_parameters(p) for p in pca_probes),
                "online_total_mflop": round(2.0 * (V * D * d_lat + V * d_lat * 12) / 1e6, 4),
                "wire_bytes_total": V * d_lat * 2,
                "wire_bytes_per_visit": d_lat * 2,
                "eval_cpu_ms_per_root": round(ms_tot / max(n_r, 1), 4),
            },
        }

    # ------------------------------------------------------------------
    # Arm 2: Direct Per-Visit Linear Probe (full calibrated `D`-dim features, no compression)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    lin_probes = [_fit_torch_linear_probe(H_tr_cal[:, v, :], targets_tr, v, seed=seed + 202) for v in range(V)]
    train_meta["linear_probe_per_visit"] = {"train_elapsed_s": round(time.perf_counter() - t0, 3)}
    for sp, sd in eval_splits.items():
        Hc = cal.transform(sd["H"])
        t_ev = time.perf_counter()
        st_l, pa_l, ob_l, ok_l = [], [], [], []
        with torch.no_grad():
            for v in range(V):
                out_v = lin_probes[v](torch.from_numpy(Hc[:, v, :]))
                st_l.append(out_v["step_trans_logits"].numpy())
                pa_l.append(out_v["pass_trans_logits"].numpy())
                ob_l.append(out_v["obligation_logits"].numpy())
                ok_l.append(out_v["term_ok_logit"].numpy())
        ms_tot = (time.perf_counter() - t_ev) * 1000.0
        n_r = sd["H"].shape[0] // 4
        pred = evaluate_prediction_bundle(np.stack(st_l, 1), np.stack(pa_l, 1), np.stack(ob_l, 1), np.stack(ok_l, 1), sd["targets"])
        p_cnt = sum(count_parameters(p) for p in lin_probes)
        results_by_split[sp]["linear_probe_per_visit"] = {
            "representation_fidelity": None,  # probe only, no reconstruction decoder
            "verified_prediction": pred["summary"],
            "per_root": pred["per_root"],
            "cost_ledger": {
                "total_params": p_cnt,
                "online_params_no_dec": p_cnt,
                "head_params": p_cnt,
                "online_total_mflop": round(2.0 * V * D * 12 / 1e6, 4),
                "wire_bytes_total": V * D * 2,  # reads full D-dim hidden state without bottleneck
                "wire_bytes_per_visit": D * 2,
                "eval_cpu_ms_per_root": round(ms_tot / max(n_r, 1), 4),
            },
        }

    # ------------------------------------------------------------------
    # Arm 3: Per-Visit Top-K SAE (`M=512, k=64` -> exact `256 B/visit = 1536 B`) + Probe
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    torch.manual_seed(seed + 303)
    sae_m = 512
    sae = PerVisitTopKSAE(D, m_atoms=sae_m, k_active=64, n_visits=V)
    opt_sae = torch.optim.Adam(sae.parameters(), lr=3e-3)
    xt_tr = torch.from_numpy(H_tr_cal)
    bs = min(256, max(128, N_tr))
    sae.train()
    for _ in range(epochs_ae):
        perm = torch.randperm(N_tr)
        for i in range(0, N_tr, bs):
            xb = xt_tr[perm[i : i + bs]]
            rec, _ = sae(xb, quantize_fp16=False)
            loss = F.mse_loss(rec, xb)
            opt_sae.zero_grad()
            loss.backward()
            opt_sae.step()
            sae.normalize_decoder_()
    sae.eval()
    with torch.no_grad():
        _, sae_codes_tr = sae(xt_tr, quantize_fp16=True)
    sae_probes = [_fit_torch_linear_probe(sae_codes_tr[:, v, :].numpy(), targets_tr, v, seed=seed + 313) for v in range(V)]
    train_meta["sae_per_visit"] = {"train_elapsed_s": round(time.perf_counter() - t0, 3)}
    print(f"  [Suite] sae_per_visit done ({train_meta['sae_per_visit']['train_elapsed_s']}s)", flush=True)
    for sp, sd in eval_splits.items():
        Hc = cal.transform(sd["H"])
        t_ev = time.perf_counter()
        with torch.no_grad():
            rec_c, codes = sae(torch.from_numpy(Hc), quantize_fp16=True)
            st_l, pa_l, ob_l, ok_l = [], [], [], []
            for v in range(V):
                out_v = sae_probes[v](codes[:, v, :])
                st_l.append(out_v["step_trans_logits"].numpy())
                pa_l.append(out_v["pass_trans_logits"].numpy())
                ob_l.append(out_v["obligation_logits"].numpy())
                ok_l.append(out_v["term_ok_logit"].numpy())
        ms_tot = (time.perf_counter() - t_ev) * 1000.0
        n_r = sd["H"].shape[0] // 4
        rep = evaluate_representation_fidelity(sd["H"], cal.inverse_transform(rec_c.numpy()), norm_weight=norm_weight, lm_head_tf=lm_head_tf)
        pred = evaluate_prediction_bundle(np.stack(st_l, 1), np.stack(pa_l, 1), np.stack(ob_l, 1), np.stack(ok_l, 1), sd["targets"])
        p_sae = count_parameters(sae)
        p_pr = sum(count_parameters(p) for p in sae_probes)
        results_by_split[sp]["sae_per_visit"] = {
            "representation_fidelity": rep,
            "verified_prediction": pred["summary"],
            "per_root": pred["per_root"],
            "cost_ledger": {
                "total_params": p_sae + p_pr,
                "online_params_no_dec": V * (D * sae_m + sae_m) + p_pr,
                "head_params": p_pr,
                "online_total_mflop": round(2.0 * (V * D * sae_m + V * sae_m * 12) / 1e6, 4),
                "wire_bytes_total": V * 64 * 4,  # 64 * (u16 + fp16) = 256 B/visit = 1536 B!
                "wire_bytes_per_visit": 64 * 4,
                "eval_cpu_ms_per_root": round(ms_tot / max(n_r, 1), 4),
            },
        }

    # ------------------------------------------------------------------
    # Arm 4: Per-Visit Calibrated BAE (`3072 -> 128 [256 B/visit] -> 3072`, unsupervised) + Probe
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    torch.manual_seed(seed + 404)
    bae = PerVisitBAE(D, d_lat=d_lat, n_visits=V)
    opt_bae = torch.optim.AdamW(bae.parameters(), lr=2e-3, weight_decay=1e-2)
    bae.train()
    for _ in range(epochs_ae):
        perm = torch.randperm(N_tr)
        for i in range(0, N_tr, bs):
            xb = xt_tr[perm[i : i + bs]]
            rec, _ = bae(xb, quantize_fp16=False)
            loss = F.mse_loss(rec, xb)
            opt_bae.zero_grad()
            loss.backward()
            opt_bae.step()
    bae.eval()
    with torch.no_grad():
        _, bae_z_tr = bae(xt_tr, quantize_fp16=True)
    bae_probes = [_fit_torch_linear_probe(bae_z_tr[:, v, :].numpy(), targets_tr, v, seed=seed + 414) for v in range(V)]
    train_meta["bae_per_visit"] = {"train_elapsed_s": round(time.perf_counter() - t0, 3)}
    for sp, sd in eval_splits.items():
        Hc = cal.transform(sd["H"])
        t_ev = time.perf_counter()
        with torch.no_grad():
            rec_c, z_ev = bae(torch.from_numpy(Hc), quantize_fp16=True)
            st_l, pa_l, ob_l, ok_l = [], [], [], []
            for v in range(V):
                out_v = bae_probes[v](z_ev[:, v, :])
                st_l.append(out_v["step_trans_logits"].numpy())
                pa_l.append(out_v["pass_trans_logits"].numpy())
                ob_l.append(out_v["obligation_logits"].numpy())
                ok_l.append(out_v["term_ok_logit"].numpy())
        ms_tot = (time.perf_counter() - t_ev) * 1000.0
        n_r = sd["H"].shape[0] // 4
        rep = evaluate_representation_fidelity(sd["H"], cal.inverse_transform(rec_c.numpy()), norm_weight=norm_weight, lm_head_tf=lm_head_tf)
        pred = evaluate_prediction_bundle(np.stack(st_l, 1), np.stack(pa_l, 1), np.stack(ob_l, 1), np.stack(ok_l, 1), sd["targets"])
        p_enc = sum(count_parameters(e) for e in bae.encoders)
        p_pr = sum(count_parameters(p) for p in bae_probes)
        results_by_split[sp]["bae_per_visit"] = {
            "representation_fidelity": rep,
            "verified_prediction": pred["summary"],
            "per_root": pred["per_root"],
            "cost_ledger": {
                "total_params": count_parameters(bae) + p_pr,
                "online_params_no_dec": p_enc + p_pr,
                "head_params": p_pr,
                "online_total_mflop": round(2.0 * (V * D * d_lat + V * d_lat * 12) / 1e6, 4),
                "wire_bytes_total": V * d_lat * 2,
                "wire_bytes_per_visit": d_lat * 2,
                "eval_cpu_ms_per_root": round(ms_tot / max(n_r, 1), 4),
            },
        }

    # ------------------------------------------------------------------
    # Arm 5: Coupled Trajectory BAE @ 512 B (`k_total=256 fp16`) — compressed representation baseline
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    torch.manual_seed(seed + 455)
    cbae = CoupledTrajBAE(D, k_total=256, n_visits=V)
    opt_cbae = torch.optim.AdamW(cbae.parameters(), lr=2e-3, weight_decay=1e-2)
    cbae.train()
    for _ in range(epochs_ae):
        perm = torch.randperm(N_tr)
        for i in range(0, N_tr, bs):
            xb = xt_tr[perm[i : i + bs]]
            rec, _ = cbae(xb, quantize_fp16=False)
            loss = F.mse_loss(rec, xb)
            opt_cbae.zero_grad()
            loss.backward()
            opt_cbae.step()
    cbae.eval()
    with torch.no_grad():
        _, cbae_z_tr = cbae(xt_tr, quantize_fp16=True)
    cbae_probe_v5 = _fit_torch_linear_probe(cbae_z_tr.numpy(), targets_tr, 5, seed=seed + 466)
    train_meta["bae_coupled_512B"] = {"train_elapsed_s": round(time.perf_counter() - t0, 3)}
    for sp, sd in eval_splits.items():
        Hc = cal.transform(sd["H"])
        t_ev = time.perf_counter()
        with torch.no_grad():
            rec_c, z_ev = cbae(torch.from_numpy(Hc), quantize_fp16=True)
            out5 = cbae_probe_v5(z_ev)
        ms_tot = (time.perf_counter() - t_ev) * 1000.0
        n_r = sd["H"].shape[0] // 4
        rep = evaluate_representation_fidelity(sd["H"], cal.inverse_transform(rec_c.numpy()), norm_weight=norm_weight, lm_head_tf=lm_head_tf)
        N_ev = sd["H"].shape[0]
        st = np.zeros((N_ev, V, 4), dtype=np.float32); st[:, 5, :] = out5["step_trans_logits"].numpy()
        pa = np.zeros((N_ev, V, 4), dtype=np.float32); pa[:, 5, :] = out5["pass_trans_logits"].numpy()
        ob = np.zeros((N_ev, V, 3), dtype=np.float32); ob[:, 5, :] = out5["obligation_logits"].numpy()
        ok = np.zeros((N_ev, V), dtype=np.float32); ok[:, 5] = out5["term_ok_logit"].numpy()
        pred = evaluate_prediction_bundle(st, pa, ob, ok, sd["targets"], available_visits=(5,))
        results_by_split[sp]["bae_coupled_512B"] = {
            "representation_fidelity": rep,
            "verified_prediction": pred["summary"],
            "per_root": pred["per_root"],
            "cost_ledger": {
                "total_params": count_parameters(cbae) + count_parameters(cbae_probe_v5),
                "online_params_no_dec": count_parameters(cbae.enc) + count_parameters(cbae_probe_v5),
                "head_params": count_parameters(cbae_probe_v5),
                "online_total_mflop": round(2.0 * (V * D * 256 + 256 * 12) / 1e6, 4),
                "wire_bytes_total": 512,
                "wire_bytes_per_visit": round(512 / V, 2),
                "eval_cpu_ms_per_root": round(ms_tot / max(n_r, 1), 4),
            },
        }

    # ------------------------------------------------------------------
    # Arms 6–11: Matched-Budget Centipede Family (Independent vs Chained Causal vs Bidir vs Ablations/Controls)
    # ------------------------------------------------------------------
    centipede_specs = [
        ("centipede_independent", "independent", True, False, False, seed + 501),
        ("centipede_chained_causal", "chained_causal", True, False, False, seed + 502),
        ("centipede_chained_bidir", "chained_bidir", True, False, False, seed + 503),
        ("centipede_uncalibrated", "chained_causal", False, False, False, seed + 504),
        ("ctrl_shuffled_visit", "chained_causal", True, True, False, seed + 505),
        ("ctrl_shuffled_label", "chained_causal", True, False, True, seed + 506),
    ]
    for arm_name, hmode, use_cal, shuf_v, shuf_y, arm_seed in centipede_specs:
        c_obj = cal if use_cal else uncal
        H_tr_use = H_tr_cal if use_cal else H_tr_uncal
        mod, meta = train_centipede_observer(
            H_tr_use,
            targets_tr,
            head_mode=hmode,
            d_lat=d_lat,
            epochs=epochs_centipede,
            shuffle_visits=shuf_v,
            shuffle_labels=shuf_y,
            seed=arm_seed,
        )
        trained_models[arm_name] = mod
        train_meta[arm_name] = meta
        print(f"  [Suite] {arm_name} done ({meta['train_elapsed_s']}s)", flush=True)
        for sp, sd in eval_splits.items():
            results_by_split[sp][arm_name] = eval_centipede_observer(
                mod,
                c_obj,
                sd["H"],
                sd["targets"],
                shuffle_visits=shuf_v,
                norm_weight=norm_weight,
                lm_head_tf=lm_head_tf,
            )

    # ------------------------------------------------------------------
    # Arm 12: Terminal-Only Probe (`v=5` / `p1_B22_norm` only, matched 3072->128 + MLP head; N/A at v<5!)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    torch.manual_seed(seed + 601)
    term_enc = nn.Sequential(nn.Linear(D, d_lat), nn.LayerNorm(d_lat), nn.GELU(), nn.Linear(d_lat, d_lat), nn.LayerNorm(d_lat))
    term_head = _ReadoutBundle(d_lat)
    opt_term = torch.optim.AdamW(list(term_enc.parameters()) + list(term_head.parameters()), lr=1.5e-3, weight_decay=2e-2)
    x5_tr = torch.from_numpy(H_tr_cal[:, 5, :])
    y_st5 = torch.from_numpy(targets_tr["step_transitions"][:, 5].astype(np.int64))
    y_pa = torch.from_numpy(targets_tr["pass_transitions"].astype(np.int64))
    y_ob = torch.from_numpy(np.stack([targets_tr["o1_gt"], targets_tr["o2_gt"], targets_tr["o3_gt"]], axis=1).astype(np.float32))
    y_ok = torch.from_numpy(targets_tr["terminal_ok"].astype(np.float32))
    cnt_st5 = torch.bincount(y_st5, minlength=4).float()
    w_st5 = torch.where(cnt_st5 > 0, (cnt_st5.sum() / (4.0 * cnt_st5.clamp_min(1.0))).clamp(0.5, 4.0), torch.ones(4))
    cnt_pa = torch.bincount(y_pa, minlength=4).float()
    w_pa = torch.where(cnt_pa > 0, (cnt_pa.sum() / (4.0 * cnt_pa.clamp_min(1.0))).clamp(0.5, 4.0), torch.ones(4))
    term_enc.train(); term_head.train()
    for _ in range(epochs_centipede):
        perm = torch.randperm(N_tr)
        for i in range(0, N_tr, 64):
            idx = perm[i : i + 64]
            out = term_head(term_enc(x5_tr[idx]))
            loss = (
                F.cross_entropy(out["step_trans_logits"], y_st5[idx], weight=w_st5)
                + F.cross_entropy(out["pass_trans_logits"], y_pa[idx], weight=w_pa)
                + F.binary_cross_entropy_with_logits(out["obligation_logits"], y_ob[idx])
                + F.binary_cross_entropy_with_logits(out["term_ok_logit"], y_ok[idx])
            )
            opt_term.zero_grad(); loss.backward(); opt_term.step()
    term_enc.eval(); term_head.eval()
    train_meta["terminal_only_probe"] = {"train_elapsed_s": round(time.perf_counter() - t0, 3)}
    for sp, sd in eval_splits.items():
        Hc = cal.transform(sd["H"])
        t_ev = time.perf_counter()
        with torch.no_grad():
            out5 = term_head(term_enc(torch.from_numpy(Hc[:, 5, :])))
        ms_tot = (time.perf_counter() - t_ev) * 1000.0
        n_r = sd["H"].shape[0] // 4
        N_ev = sd["H"].shape[0]
        st = np.zeros((N_ev, V, 4), dtype=np.float32); st[:, 5, :] = out5["step_trans_logits"].numpy()
        pa = np.zeros((N_ev, V, 4), dtype=np.float32); pa[:, 5, :] = out5["pass_trans_logits"].numpy()
        ob = np.zeros((N_ev, V, 3), dtype=np.float32); ob[:, 5, :] = out5["obligation_logits"].numpy()
        ok = np.zeros((N_ev, V), dtype=np.float32); ok[:, 5] = out5["term_ok_logit"].numpy()
        pred = evaluate_prediction_bundle(st, pa, ob, ok, sd["targets"], available_visits=(5,))
        p_tot = count_parameters(term_enc) + count_parameters(term_head)
        results_by_split[sp]["terminal_only_probe"] = {
            "representation_fidelity": None,
            "verified_prediction": pred["summary"],
            "per_root": pred["per_root"],
            "cost_ledger": {
                "total_params": p_tot,
                "online_params_no_dec": p_tot,
                "head_params": count_parameters(term_head),
                "online_total_mflop": round(2.0 * (D * d_lat + d_lat * d_lat + d_lat * 12) / 1e6, 4),
                "wire_bytes_total": d_lat * 2,
                "wire_bytes_per_visit": d_lat * 2,
                "eval_cpu_ms_per_root": round(ms_tot / max(n_r, 1), 4),
            },
        }

    # ------------------------------------------------------------------
    # Arm 13: Output-Confidence-Only Baseline (zero hidden states! v=5 terminal logits only)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    c_mu = conf_tr.mean(axis=0, keepdims=True).astype(np.float32)
    c_std = (conf_tr.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    conf_probe = _fit_torch_linear_probe(((conf_tr - c_mu) / c_std).astype(np.float32), targets_tr, 5, epochs=120, lr=1e-2, seed=seed + 701)
    train_meta["output_conf_baseline"] = {"train_elapsed_s": round(time.perf_counter() - t0, 3)}
    for sp, sd in eval_splits.items():
        Xc = ((sd["conf"] - c_mu) / c_std).astype(np.float32)
        t_ev = time.perf_counter()
        with torch.no_grad():
            out5 = conf_probe(torch.from_numpy(Xc))
        ms_tot = (time.perf_counter() - t_ev) * 1000.0
        n_r = sd["H"].shape[0] // 4
        N_ev = sd["H"].shape[0]
        st = np.zeros((N_ev, V, 4), dtype=np.float32); st[:, 5, :] = out5["step_trans_logits"].numpy()
        pa = np.zeros((N_ev, V, 4), dtype=np.float32); pa[:, 5, :] = out5["pass_trans_logits"].numpy()
        ob = np.zeros((N_ev, V, 3), dtype=np.float32); ob[:, 5, :] = out5["obligation_logits"].numpy()
        ok = np.zeros((N_ev, V), dtype=np.float32); ok[:, 5] = out5["term_ok_logit"].numpy()
        pred = evaluate_prediction_bundle(st, pa, ob, ok, sd["targets"], available_visits=(5,))
        results_by_split[sp]["output_conf_baseline"] = {
            "representation_fidelity": None,
            "verified_prediction": pred["summary"],
            "per_root": pred["per_root"],
            "cost_ledger": {
                "total_params": count_parameters(conf_probe),
                "online_params_no_dec": count_parameters(conf_probe),
                "head_params": count_parameters(conf_probe),
                "online_total_mflop": round(2.0 * conf_tr.shape[1] * 12 / 1e6, 6),
                "wire_bytes_total": conf_tr.shape[1] * 2,
                "wire_bytes_per_visit": conf_tr.shape[1] * 2,
                "eval_cpu_ms_per_root": round(ms_tot / max(n_r, 1), 4),
            },
        }

    return {
        "calibrator": cal,
        "calibration_stats": cal_stats,
        "trained_centipede_models": trained_models,
        "train_meta": train_meta,
        "results_by_split": results_by_split,
    }


# =============================================================================
# 6. Cross-Model Inky Transfer (`d_inky=2304 -> 128` into FROZEN Nanbeige Head)
# =============================================================================

def train_inky_adapter_for_frozen_head(
    H_inky_tr_native: np.ndarray,
    targets_inky_tr: dict[str, Any],
    frozen_nanbeige_head: nn.Module,
    *,
    d_lat: int = 128,
    epochs: int = 55,
    lr: float = 2e-3,
    weight_decay: float = 2e-2,
    recon_weight: float = 0.25,
    shuffle_visits: bool = False,
    shuffle_labels: bool = False,
    seed: int = 20261228,
) -> tuple[CentipedeObserver, VisitInterLoopCalibrator, dict[str, Any]]:
    """Train ONLY model-specific Inkling `2304 -> 128` input projections while keeping shared semantic head 100% FROZEN!

    Verifies cryptographic SHA-256 of `frozen_nanbeige_head` BEFORE and AFTER training (`head_updates == 0`),
    and NEVER touches `confirm` during training (`no confirmation refit`!).
    """
    import copy

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 888)
    N, V, D_inky = H_inky_tr_native.shape

    cal_inky = VisitInterLoopCalibrator(n_visits=V, calibrate=True)
    cal_stats = cal_inky.fit(H_inky_tr_native)
    H_tr_cal = cal_inky.transform(H_inky_tr_native)
    X_in = apply_shuffled_visit_control(H_tr_cal, seed=seed + 17) if shuffle_visits else H_tr_cal

    y_step_np = targets_inky_tr["step_transitions"].copy()
    y_pass_np = targets_inky_tr["pass_transitions"].copy()
    y_ob_np = np.stack([targets_inky_tr["o1_gt"], targets_inky_tr["o2_gt"], targets_inky_tr["o3_gt"]], axis=1).astype(np.float32)
    y_ok_np = targets_inky_tr["terminal_ok"].astype(np.float32).copy()
    if shuffle_labels:
        n_r = N // 4
        rp = rng.permutation(n_r)
        ix = np.concatenate([np.arange(r * 4, r * 4 + 4) for r in rp])
        y_step_np = y_step_np[ix]; y_pass_np = y_pass_np[ix]; y_ob_np = y_ob_np[ix]; y_ok_np = y_ok_np[ix]

    head_copy = copy.deepcopy(frozen_nanbeige_head).eval()
    for p in head_copy.parameters():
        p.requires_grad_(False)
    head_sha_before = hash_module_weights(head_copy)

    obs = CentipedeObserver(D_inky, head_mode=getattr(head_copy, "mode", "chained_causal"), d_lat=d_lat, n_visits=V, with_decoder=True)
    obs.head = head_copy  # Replace with strictly frozen Nanbeige shared semantic head!

    opt = torch.optim.AdamW(obs.adapter.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)

    xt = torch.from_numpy(np.asarray(X_in, dtype=np.float32))
    y_step = torch.from_numpy(y_step_np.astype(np.int64))
    y_pass = torch.from_numpy(y_pass_np.astype(np.int64))
    y_ob = torch.from_numpy(y_ob_np)
    y_ok = torch.from_numpy(y_ok_np)

    def _cw(y_flat: torch.Tensor) -> torch.Tensor:
        c = torch.bincount(y_flat, minlength=4).float()
        return torch.where(c > 0, (c.sum() / (4.0 * c.clamp_min(1.0))).clamp(0.5, 4.0), torch.ones(4))

    w_step = _cw(y_step.reshape(-1))
    w_pass = _cw(y_pass)

    obs.adapter.train()
    obs.head.eval()
    bs = min(64, max(16, N // 4))
    for _ in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            xb = xt[idx]
            out = obs(xb, quantize_fp16=False)
            loss = (
                F.cross_entropy(out["step_trans_logits"].reshape(-1, 4), y_step[idx].reshape(-1), weight=w_step)
                + F.cross_entropy(out["pass_trans_logits"].reshape(-1, 4), y_pass[idx].unsqueeze(1).expand(-1, V).reshape(-1), weight=w_pass)
                + F.binary_cross_entropy_with_logits(out["obligation_logits"], y_ob[idx].unsqueeze(1).expand(-1, V, 3))
                + F.binary_cross_entropy_with_logits(out["term_ok_logit"], y_ok[idx].unsqueeze(1).expand(-1, V))
                + recon_weight * F.mse_loss(out["H_hat_cal"], xb)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(obs.adapter.parameters(), 2.0)
            opt.step()
        sched.step()

    obs.eval()
    head_sha_after = hash_module_weights(obs.head)
    assert head_sha_before == head_sha_after, "Frozen shared semantic head mutated during Inky adapter training!"

    return obs, cal_inky, {
        "shared_head_frozen_verified": True,
        "shared_head_sha256_before": head_sha_before,
        "shared_head_sha256_after": head_sha_after,
        "inky_calibration_stats": cal_stats,
        "train_elapsed_s": round(time.perf_counter() - t0, 3),
        "trainable_adapter_params": count_parameters(obs.adapter),
        "frozen_shared_head_params": count_parameters(obs.head),
    }
