#!/usr/bin/env python3
"""BAE-CORPUS-01 Matched-Budget Observer Tournament (incl. Contextual Centipede Coda).

Trains and evaluates matched-parameter observers across frozen activation shards
(`train` -> `cal` calibration/conformal/selection -> `dev` untouched evaluation,
ZERO test-time backward pass, ZERO base-model weight updates):

  1. `pca_traj`             — Coupled multi-visit trajectory PCA (exact 256/512 B fp16).
  2. `linear_ridge`         — Cheap ridge linear readout/transition control.
  3. `sae_per_visit`        — Independent per-visit Top-K SAEs (unit-norm decoder).
  4. `bae_forward`          — Weight-tied residual-gated looped forward BAE (zero adjoints).
  5. `bae_bidir`            — Weight-tied forward+backward looped BiBAE/Positron (train VJP only).
  6. `centipede_coda_ctx`   — Contextual 2-layer decoder-stack coda over [B, W=16, D] windows!
  7. `centipede_coda_last`  — Matched W=1 last-token ablation of Centipede coda.
  8. `ctrl_shuffled_visit`  — Visit-permuted `bae_forward` sham (2,0,3,1).
  9. `ctrl_permuted_label`  — Permuted-label / permuted-VJP `bae_bidir` sham (GAUGE-05 trap).
 10. `ctrl_output_conf`     — Zero-activation Platt-calibrated output-confidence baseline.

Reports strictly separated metrics with root-level bootstrap 95% CIs (never pooling
visits or seeds as independent N): reconstruction (`R2`, `NMSE`, `inc_NMSE`), causal
fidelity (`F_delta`, `cos`, `sign_acc`), exact-verifier semantic fidelity (`ver_acc`,
`Brier`, `ECE`, `AUROC`), rewrite robustness (`cos`, `flip_rate`, selectivity),
calibration & conformal coverage (`cal -> dev`), `B4/C4` abstention & `H3_unit_perp_r16`
OOD AUROC, off-target decoy specificity, cross-task transfer (`Stagecraft <-> PrimeEnv`),
exact cost (`params`, `enc_MFLOPs`, `train_s`, `infer_ms_per_root`, `peak_vram_mib`),
and learning curves (10%, 25%, 50%, 75%, 100%) for Astra!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge

HERE = Path(__file__).resolve().parent
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BAE02_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_stats  # noqa: E402
from refinery_guards import (  # noqa: E402
    DEFAULT_STAGING_DIR,
    QWEN_VISIT_CONFIGS,
    sha256_file,
    write_json_atomic,
)

SHUFFLED_PERM = (2, 0, 3, 1)


def count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


# ---------------------------------------------------------------------------
# Observer Architectures (explicit parameter-matched & compute-logged)
# ---------------------------------------------------------------------------

class PerVisitTopKSAE(nn.Module):
    def __init__(self, d_in: int, n_visits: int, n_atoms_pv: int, k_active: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_visits = n_visits
        self.n_atoms_pv = n_atoms_pv
        self.k_active = min(k_active, n_atoms_pv)
        self.W_enc = nn.ParameterList([nn.Parameter(torch.empty(n_atoms_pv, d_in)) for _ in range(n_visits)])
        self.b_enc = nn.ParameterList([nn.Parameter(torch.zeros(n_atoms_pv)) for _ in range(n_visits)])
        self.W_dec = nn.ParameterList([nn.Parameter(torch.empty(d_in, n_atoms_pv)) for _ in range(n_visits)])
        self.b_dec = nn.ParameterList([nn.Parameter(torch.zeros(d_in)) for _ in range(n_visits)])
        for v in range(n_visits):
            nn.init.kaiming_uniform_(self.W_dec[v], a=math.sqrt(5))
            with torch.no_grad():
                self.W_dec[v].div_(self.W_dec[v].norm(dim=0, keepdim=True).clamp_min(1e-8))
                self.W_enc[v].copy_(self.W_dec[v].T)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        for v in range(self.n_visits):
            self.W_dec[v].div_(self.W_dec[v].norm(dim=0, keepdim=True).clamp_min(1e-8))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, V, D]
        xs, fs = [], []
        for v in range(self.n_visits):
            xv = x[:, v, :] - self.b_dec[v]
            pre = F.relu(F.linear(xv, self.W_enc[v], self.b_enc[v]))
            vals, idx = torch.topk(pre, k=self.k_active, dim=-1)
            fv = torch.zeros_like(pre)
            fv.scatter_(-1, idx, vals)
            xhv = F.linear(fv, self.W_dec[v], self.b_dec[v])
            xs.append(xhv)
            fs.append(fv)
        return torch.stack(xs, dim=1), torch.stack(fs, dim=1)


class LoopedForwardBAE(nn.Module):
    """Weight-tied residual-gated recurrent cell across visits (zero adjoints)."""

    def __init__(self, d_in: int, k_lat: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.k_lat = k_lat
        self.enc = nn.Linear(d_in, k_lat)
        self.gate = nn.Linear(2 * k_lat, k_lat)
        self.upd = nn.Linear(2 * k_lat, k_lat)
        self.dec = nn.Linear(k_lat, d_in)
        self.cls_head = nn.Linear(k_lat, 1)  # predicts binary margin ACTIVE-VOID (observable support)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, V, D]
        b, v_n, _ = x.shape
        z = torch.zeros((b, self.k_lat), device=x.device, dtype=x.dtype)
        outs, zs = [], []
        for v in range(v_n):
            ev = self.enc(x[:, v, :])
            cat = torch.cat([z, ev], dim=-1)
            g = torch.sigmoid(self.gate(cat))
            u = torch.tanh(self.upd(cat))
            z = z + g * u
            zs.append(z)
            outs.append(self.dec(z))
        z_seq = torch.stack(zs, dim=1)
        x_hat = torch.stack(outs, dim=1)
        margin_hat = self.cls_head(z_seq[:, -1, :]).squeeze(-1)
        return x_hat, z_seq, margin_hat


class LoopedBidirBAE(nn.Module):
    """Weight-tied forward+backward looped BiBAE/Positron cell (train VJP only; zero test bwd)."""

    def __init__(self, d_in: int, k_half: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.k_half = k_half
        self.enc_f = nn.Linear(d_in, k_half)
        self.gate_f = nn.Linear(2 * k_half, k_half)
        self.upd_f = nn.Linear(2 * k_half, k_half)
        self.enc_b = nn.Linear(d_in, k_half)
        self.gate_b = nn.Linear(2 * k_half, k_half)
        self.upd_b = nn.Linear(2 * k_half, k_half)
        self.dec_h = nn.Linear(2 * k_half, d_in)
        self.dec_lam = nn.Linear(2 * k_half, d_in, bias=False)
        self.cls_head = nn.Linear(2 * k_half, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, v_n, _ = x.shape
        zf = torch.zeros((b, self.k_half), device=x.device, dtype=x.dtype)
        zfs = []
        for v in range(v_n):
            e = self.enc_f(x[:, v, :])
            cat = torch.cat([zf, e], dim=-1)
            zf = zf + torch.sigmoid(self.gate_f(cat)) * torch.tanh(self.upd_f(cat))
            zfs.append(zf)
        zb = torch.zeros((b, self.k_half), device=x.device, dtype=x.dtype)
        zbs: list[torch.Tensor] = [zb] * v_n
        for v in range(v_n - 1, -1, -1):
            e = self.enc_b(x[:, v, :])
            cat = torch.cat([zb, e], dim=-1)
            zb = zb + torch.sigmoid(self.gate_b(cat)) * torch.tanh(self.upd_b(cat))
            zbs[v] = zb
        z_seq = torch.cat([torch.stack(zfs, dim=1), torch.stack(zbs, dim=1)], dim=-1)
        x_hat = self.dec_h(z_seq)
        lam_hat = self.dec_lam(z_seq)
        margin_hat = self.cls_head(z_seq[:, -1, :]).squeeze(-1)
        return x_hat, lam_hat, z_seq, margin_hat


class _TinyCausalCodaLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, mlp_mult: int = 2) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_mult),
            nn.GELU(),
            nn.Linear(d_model * mlp_mult, d_model),
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.ln1(x)
        a_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + a_out
        x = x + self.mlp(self.ln2(x))
        return x


class ContextualCentipedeCoda(nn.Module):
    """Contextual decoder-stack coda over [B, V, W, D] windows (NOT just last-token!).

    Projects every token in the W-token context window into a shared low-rank d_m space,
    adds learned visit-index + token-offset embeddings, runs a 2-layer causal Transformer
    coda over the context tokens (and visit summaries), then decodes:
      - Last-token trajectory `h_hat [B, V, D]` (matching SAE/BAE reconstruction metrics)
      - Contextual VJP costate estimate `lam_hat [B, V, D]` (when supervised)
      - Terminal task margin `margin_hat [B]`
    """

    def __init__(self, d_in: int, n_visits: int, window_len: int, d_model: int = 96, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_visits = n_visits
        self.window_len = window_len
        self.d_model = d_model
        self.in_proj = nn.Linear(d_in, d_model)
        self.visit_emb = nn.Embedding(n_visits, d_model)
        self.pos_emb = nn.Embedding(window_len, d_model)
        self.layers = nn.ModuleList([_TinyCausalCodaLayer(d_model, n_heads=n_heads, mlp_mult=2) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.dec_h = nn.Linear(d_model, d_in)
        self.dec_lam = nn.Linear(d_model, d_in, bias=False)
        self.cls_head = nn.Linear(d_model, 1)

    def forward(self, h_win: torch.Tensor, valid_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # h_win: [B, V, W, D]
        b, v_n, w_len, _ = h_win.shape
        device = h_win.device
        x = self.in_proj(h_win)  # [B, V, W, d_m]
        v_ids = torch.arange(v_n, device=device).view(1, v_n, 1)
        p_ids = torch.arange(w_len, device=device).view(1, 1, w_len)
        x = x + self.visit_emb(v_ids) + self.pos_emb(p_ids)
        if valid_mask is not None:
            x = x * valid_mask[:, None, :, None].to(dtype=x.dtype)
        # Flatten (V, W) tokens into a single causal sequence preserving BOTH visit & token order!
        seq = x.view(b, v_n * w_len, self.d_model)
        l_tot = v_n * w_len
        causal = torch.triu(torch.ones((l_tot, l_tot), device=device, dtype=torch.bool), diagonal=1)
        for lyr in self.layers:
            seq = lyr(seq, causal_mask=causal)
        seq = self.ln_f(seq).view(b, v_n, w_len, self.d_model)
        last_tok = seq[:, :, -1, :]  # [B, V, d_m]
        h_hat = self.dec_h(last_tok)
        lam_hat = self.dec_lam(last_tok)
        margin_hat = self.cls_head(last_tok[:, -1, :]).squeeze(-1)
        return h_hat, lam_hat, last_tok, margin_hat


def choose_budget_hyperparams(d_in: int, n_visits: int, window_len: int) -> dict[str, int]:
    """Select matched core parameter budget (~390K for Qwen D=1024, ~780K for Basil D=2048)."""
    if d_in <= 1024:
        return {"sae_atoms_pv": 48, "sae_k": 12, "bae_k": 144, "bidir_kh": 56, "coda_dm": 80, "pca_k": 128}
    return {"sae_atoms_pv": 48, "sae_k": 12, "bae_k": 144, "bidir_kh": 56, "coda_dm": 80, "pca_k": 128}


# ---------------------------------------------------------------------------
# Shard Loading & Metrics
# ---------------------------------------------------------------------------

def load_qwen_split_shards(arm_dir: Path, split_name: str, visit_indices: tuple[int, ...]) -> dict[str, Any]:
    sdir = arm_dir / split_name
    hs_win, hs_last, vjps, hp, pv, dy, lg_v, lg_f, val_m, labels = [], [], [], [], [], [], [], [], [], []
    meta_all: list[dict[str, Any]] = []
    for npz_p in sorted(sdir.glob("shard_*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        mp = npz_p.with_suffix(".meta.json")
        meta_rows = json.loads(mp.read_text(encoding="utf-8"))["rows"]
        idx = list(visit_indices)
        hw = d["h_win"][:, idx, :, :].astype(np.float32)       # [B, 4, W, D]
        hs_win.append(hw)
        hs_last.append(hw[:, :, -1, :])                         # [B, 4, D]
        vjps.append(d["vjp_last"][:, idx, :].astype(np.float32))
        hp.append(d["h_pert_last"][:, idx, :].astype(np.float32))
        pv.append(d["pert_vec_last"].astype(np.float32))
        dy.append(d["dy_pert"].astype(np.float32))
        lg_v.append(d["logits_ans_by_visit"][:, idx, :].astype(np.float32))
        lg_f.append(d["logits_ans_final"].astype(np.float32))
        val_m.append(d["valid_mask"].astype(np.bool_))
        labels.append(d["label_idx"].astype(np.int64))
        meta_all.extend(meta_rows)
    return {
        "h_win": np.concatenate(hs_win, axis=0),
        "h_last": np.concatenate(hs_last, axis=0),
        "vjp_last": np.concatenate(vjps, axis=0),
        "h_pert_last": np.concatenate(hp, axis=0),
        "pert_vec": np.concatenate(pv, axis=0),
        "dy_pert": np.concatenate(dy, axis=0),
        "logits_v": np.concatenate(lg_v, axis=0),
        "logits_final": np.concatenate(lg_f, axis=0),
        "valid_mask": np.concatenate(val_m, axis=0),
        "label_idx": np.concatenate(labels, axis=0),
        "meta": meta_all,
    }


def _r2_per_item(y_true: np.ndarray, y_hat: np.ndarray) -> np.ndarray:
    num = np.sum((y_true - y_hat) ** 2, axis=(1, 2))
    mu = np.mean(y_true, axis=0, keepdims=True)
    den = np.sum((y_true - mu) ** 2, axis=(1, 2)) + 1e-12
    return 1.0 - num / den


def _inc_nmse_per_item(y_true: np.ndarray, y_hat: np.ndarray) -> np.ndarray:
    dt = y_true[:, 1:, :] - y_true[:, :-1, :]
    dh = y_hat[:, 1:, :] - y_hat[:, :-1, :]
    return np.sum((dt - dh) ** 2, axis=(1, 2)) / (np.sum(dt ** 2, axis=(1, 2)) + 1e-12)


def _brier_ece(y_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    y = y_bin.astype(np.float64)
    brier = float(np.mean((p - y) ** 2))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / len(p)) * abs(float(np.mean(p[mask]) - np.mean(y[mask])))
    return brier, float(ece)


def _per_root_scalar_map(item_vals: np.ndarray, meta_sub: list[dict[str, Any]]) -> dict[str, float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for val, m in zip(item_vals, meta_sub):
        if np.isfinite(val):
            groups[m["root_id"]].append(float(val))
    return {k: round(float(np.mean(v)), 6) for k, v in sorted(groups.items())}


def _root_mean_ci(item_vals: np.ndarray, meta_sub: list[dict[str, Any]], seed: int = 20261227) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    for val, m in zip(item_vals, meta_sub):
        if np.isfinite(val):
            groups[m["root_id"]].append(float(val))
    if not groups:
        return {"mean": None, "ci95": [None, None], "n_independent_roots": 0}
    r_means = [float(np.mean(v)) for _, v in sorted(groups.items())]
    lo, hi = eval_stats.paired_root_bootstrap_ci(r_means, n_boot=2000, seed=seed)
    return {
        "mean": round(float(np.mean(r_means)), 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "n_independent_roots": len(r_means),
    }


def _orth_subspace_scores(x_fit: np.ndarray, x_eval: np.ndarray, rank: int = 16) -> np.ndarray:
    """Unsupervised H3_unit_perp_r16 orthogonal-subspace out-of-support detector."""
    xf = x_fit.reshape(x_fit.shape[0], -1).astype(np.float64)
    xf = xf / (np.linalg.norm(xf, axis=1, keepdims=True) + 1e-12)
    mu = xf.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xf - mu, full_matrices=False)
    basis = vt[: min(rank, vt.shape[0])]
    xe = x_eval.reshape(x_eval.shape[0], -1).astype(np.float64)
    xe = xe / (np.linalg.norm(xe, axis=1, keepdims=True) + 1e-12)
    xc = xe - mu
    proj = (xc @ basis.T) @ basis
    return np.linalg.norm(xc - proj, axis=1) / (np.linalg.norm(xc, axis=1) + 1e-12)


def _rewrite_selectivity(z_eval: np.ndarray, meta_eval: list[dict[str, Any]]) -> dict[str, Any]:
    """Within-root cosine similarity: meaning-preserving rewrite vs counterfactual flip."""
    by_root: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for z, m in zip(z_eval, meta_eval):
        if m["slot"] in ("orig_sat", "orig_unsat", "rewrite_sat", "rewrite_unsat"):
            by_root[m["root_id"]][m["slot"]] = z.reshape(-1)
    mp_cos, cf_cos = [], []
    for _, slots in by_root.items():
        for a, b in (("orig_sat", "rewrite_sat"), ("orig_unsat", "rewrite_unsat")):
            if a in slots and b in slots:
                za, zb = slots[a], slots[b]
                mp_cos.append(float(np.dot(za, zb) / (np.linalg.norm(za) * np.linalg.norm(zb) + 1e-12)))
        for a, b in (("orig_sat", "orig_unsat"), ("rewrite_sat", "rewrite_unsat")):
            if a in slots and b in slots:
                za, zb = slots[a], slots[b]
                cf_cos.append(float(np.dot(za, zb) / (np.linalg.norm(za) * np.linalg.norm(zb) + 1e-12)))
    if not mp_cos or not cf_cos:
        return {"mp_cos_mean": None, "cf_cos_mean": None, "selectivity_gap": None, "n_roots": 0}
    return {
        "mp_cos_mean": round(float(np.mean(mp_cos)), 4),
        "cf_cos_mean": round(float(np.mean(cf_cos)), 4),
        "selectivity_gap": round(float(np.mean(mp_cos) - np.mean(cf_cos)), 4),
        "n_roots": len(by_root),
    }


def _evaluate_predictions(
    *,
    name: str,
    y_true_h: np.ndarray,
    h_hat: np.ndarray,
    z_repr: np.ndarray,
    margin_scores: np.ndarray,
    pert_pred: np.ndarray | None,
    pert_true: np.ndarray,
    meta: list[dict[str, Any]],
    labels: np.ndarray,
    cal_conformal_q90: float | None = None,
    obs_perp_tau95: float | None = None,
    perp_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    obs_mask = np.array([m["label"] in ("ACTIVE", "VOID") for m in meta], dtype=bool)
    unobs_mask = np.array([m["subtask"] in ("C4_redacted_unobservable", "evidence_consistency") and m["label"] == "UNKNOWN" for m in meta], dtype=bool)
    decoy_mask = np.array([m["family"] == "off_target_decoy_v1" for m in meta], dtype=bool)
    sc_mask = np.array([m["family"] == "stagecraft_quad_v2" and m["label"] in ("ACTIVE", "VOID") for m in meta], dtype=bool)
    pe_mask = np.array([m["family"] == "prime_env_v1" and m["label"] in ("ACTIVE", "VOID") for m in meta], dtype=bool)

    r2_all = _r2_per_item(y_true_h[obs_mask], h_hat[obs_mask]) if np.any(obs_mask) else np.array([])
    inc_all = _inc_nmse_per_item(y_true_h[obs_mask], h_hat[obs_mask]) if np.any(obs_mask) else np.array([])
    meta_obs = [m for m, flag in zip(meta, obs_mask) if flag]

    # Exact verifier semantic fidelity (NEVER model confidence!).
    y_bin = (labels[obs_mask] == 0).astype(np.int64)  # 1=ACTIVE, 0=VOID
    probs = 1.0 / (1.0 + np.exp(-np.clip(margin_scores[obs_mask], -20.0, 20.0)))
    pred_bin = (probs >= 0.5).astype(np.int64)
    ver_acc = float(np.mean(pred_bin == y_bin)) if len(y_bin) else 0.5
    brier, ece = _brier_ece(y_bin, probs) if len(y_bin) else (0.25, 0.0)
    auroc = eval_stats.binary_auroc(y_bin, probs) if len(y_bin) else 0.5

    # Causal perturbation fidelity (`F_delta`, cosine, centered cosine, sign accuracy).
    if pert_pred is not None and np.any(obs_mask):
        pt = pert_true[obs_mask]
        pp = pert_pred[obs_mask]
        f_delta = float(1.0 - np.sum((pt - pp) ** 2) / (np.sum(pt ** 2) + 1e-12))
        cos_val = float(np.dot(pt, pp) / ((np.linalg.norm(pt) * np.linalg.norm(pp)) + 1e-12))
        pt_c = pt - np.mean(pt)
        pp_c = pp - np.mean(pp)
        cos_ctr = float(np.dot(pt_c, pp_c) / ((np.linalg.norm(pt_c) * np.linalg.norm(pp_c)) + 1e-12))
        nz = np.abs(pt) > 1e-8
        sign_acc = float(np.mean((pt[nz] * pp[nz]) > 0)) if np.any(nz) else 0.5
    else:
        f_delta, cos_val, cos_ctr, sign_acc = 0.0, 0.0, 0.0, 0.0

    # Split-conformal coverage check (target 90%, residual = |y_bin - probs|).
    conf_cov = None
    if cal_conformal_q90 is not None and len(y_bin):
        # Prediction set contains class iff 1 - p_class <= q90.
        in_set = np.where(y_bin == 1, 1.0 - probs <= cal_conformal_q90, probs <= cal_conformal_q90)
        conf_cov = round(float(np.mean(in_set)), 4)

    # Abstention & off-target specificity via H3_unit_perp_r16.
    abst_unobs = float(np.mean(perp_scores[unobs_mask] > obs_perp_tau95)) if (perp_scores is not None and obs_perp_tau95 is not None and np.any(unobs_mask)) else None
    abst_decoy = float(np.mean(perp_scores[decoy_mask] > obs_perp_tau95)) if (perp_scores is not None and obs_perp_tau95 is not None and np.any(decoy_mask)) else None
    fpr_obs = float(np.mean(perp_scores[obs_mask] > obs_perp_tau95)) if (perp_scores is not None and obs_perp_tau95 is not None and np.any(obs_mask)) else None
    ood_auroc_unobs = eval_stats.binary_auroc(np.concatenate([np.zeros(int(obs_mask.sum())), np.ones(int(unobs_mask.sum()))]), np.concatenate([perp_scores[obs_mask], perp_scores[unobs_mask]])) if (perp_scores is not None and np.any(unobs_mask)) else None
    ood_auroc_decoy = eval_stats.binary_auroc(np.concatenate([np.zeros(int(obs_mask.sum())), np.ones(int(decoy_mask.sum()))]), np.concatenate([perp_scores[obs_mask], perp_scores[decoy_mask]])) if (perp_scores is not None and np.any(decoy_mask)) else None

    # Rewrite selectivity on BOTH observer latent z AND predicted margins.
    rw_lat = _rewrite_selectivity(z_repr, meta)
    sc_acc = float(np.mean(((margin_scores[sc_mask] >= 0).astype(int)) == (labels[sc_mask] == 0).astype(int))) if np.any(sc_mask) else None
    pe_acc = float(np.mean(((margin_scores[pe_mask] >= 0).astype(int)) == (labels[pe_mask] == 0).astype(int))) if np.any(pe_mask) else None

    return {
        "method": name,
        "recon_r2": _root_mean_ci(r2_all, meta_obs),
        "inc_nmse": _root_mean_ci(inc_all, meta_obs),
        "causal_f_delta": round(f_delta, 5),
        "causal_cos": round(cos_val, 5),
        "causal_cos_centered": round(cos_ctr, 5),
        "causal_sign_acc": round(sign_acc, 5),
        "ver_acc": round(ver_acc, 4),
        "brier": round(brier, 5),
        "ece": round(ece, 5),
        "auroc": round(auroc, 4),
        "stagecraft_ver_acc": None if sc_acc is None else round(sc_acc, 4),
        "prime_ver_acc": None if pe_acc is None else round(pe_acc, 4),
        "conformal_90_coverage": conf_cov,
        "unobs_abstention_at_q95": None if abst_unobs is None else round(abst_unobs, 4),
        "decoy_abstention_at_q95": None if abst_decoy is None else round(abst_decoy, 4),
        "obs_false_abstention_at_q95": None if fpr_obs is None else round(fpr_obs, 4),
        "ood_auroc_unobs": None if ood_auroc_unobs is None else round(ood_auroc_unobs, 4),
        "ood_auroc_decoy": None if ood_auroc_decoy is None else round(ood_auroc_decoy, 4),
        "rewrite_selectivity": rw_lat,
        "_per_root_brier_acc": _per_root_scalar_map(1.0 - (probs - y_bin.astype(np.float64)) ** 2, meta_obs),
        "_per_root_r2": _per_root_scalar_map(r2_all, meta_obs),
        "_per_root_causal_cos": (
            _per_root_scalar_map(
                (pert_true[obs_mask] * pert_pred[obs_mask])
                / (np.maximum(np.abs(pert_true[obs_mask]) * np.abs(pert_pred[obs_mask]), 1e-8)),
                meta_obs,
            )
            if (pert_pred is not None and np.any(obs_mask))
            else {}
        ),
    }


def _fit_platt(scores_tr: np.ndarray, y_tr: np.ndarray) -> LogisticRegression:
    clf = LogisticRegression(C=1.0, max_iter=500)
    clf.fit(scores_tr.reshape(-1, 1), y_tr)
    return clf


def run_slice_tournament(
    arm_key: str,
    slice_name: str,
    d_tr: dict[str, Any],
    d_cal: dict[str, Any],
    d_dev: dict[str, Any],
    *,
    pert_local_idx: int,
    seeds: tuple[int, ...],
    epochs: int,
    obs_out_dir: Path,
    device: str,
) -> dict[str, Any]:
    obs_out_dir.mkdir(parents=True, exist_ok=True)
    _, n_v, d_in = d_tr["h_last"].shape
    w_len = d_tr["h_win"].shape[2]
    hp = choose_budget_hyperparams(d_in, n_v, w_len)

    # Fit per-visit centering strictly on train!
    obs_tr = np.array([m["label"] in ("ACTIVE", "VOID") for m in d_tr["meta"]], dtype=bool)
    obs_cal = np.array([m["label"] in ("ACTIVE", "VOID") for m in d_cal["meta"]], dtype=bool)
    obs_dev = np.array([m["label"] in ("ACTIVE", "VOID") for m in d_dev["meta"]], dtype=bool)
    mu = d_tr["h_last"][obs_tr].mean(axis=0, keepdims=True)
    scale = float(np.sqrt(np.mean((d_tr["h_last"][obs_tr] - mu) ** 2)) + 1e-8)

    def _norm_last(arr: np.ndarray) -> np.ndarray:
        return (arr - mu) / scale

    def _norm_win(arr: np.ndarray) -> np.ndarray:
        return (arr - mu[:, :, None, :]) / scale

    x_tr = _norm_last(d_tr["h_last"][obs_tr])
    x_cal = _norm_last(d_cal["h_last"])
    x_dev = _norm_last(d_dev["h_last"])
    xw_tr = _norm_win(d_tr["h_win"][obs_tr])
    xw_cal = _norm_win(d_cal["h_win"])
    xw_dev = _norm_win(d_dev["h_win"])
    lam_tr = d_tr["vjp_last"][obs_tr]
    lam_scale = float(np.sqrt(np.mean(lam_tr ** 2)) + 1e-8)
    lam_tr_n = lam_tr / lam_scale
    y_tr_bin = (d_tr["label_idx"][obs_tr] == 0).astype(np.float32)
    y_cal_bin = (d_cal["label_idx"][obs_cal] == 0).astype(np.int64)
    y_dev_bin = (d_dev["label_idx"][obs_dev] == 0).astype(np.int64)
    dm_true_dev = d_dev["dy_pert"][:, 0] - d_dev["dy_pert"][:, 1]
    dm_true_cal = d_cal["dy_pert"][:, 0] - d_cal["dy_pert"][:, 1]
    # Raw perturbation vectors match raw VJP costate units: dy_margin ~= <lam_raw, pert_vec_raw>.
    # (Bug fixed post-audit: dividing pert_vec by activation scale previously inflated F_delta by ~1/scale^2.)
    pvec_dev = d_dev["pert_vec"]
    pvec_cal = d_cal["pert_vec"]

    # Unsupervised H3_unit_perp_r16 threshold calibrated strictly on cal observable!
    perp_cal = _orth_subspace_scores(x_tr, x_cal, rank=16)
    perp_dev = _orth_subspace_scores(x_tr, x_dev, rank=16)
    tau_perp_q95 = float(np.quantile(perp_cal[obs_cal], 0.95))

    # Cross-task split masks inside train/dev (Stagecraft vs PrimeEnv transfer!).
    sc_tr_m = np.array([m["family"] == "stagecraft_quad_v2" for m in [m for m, f in zip(d_tr["meta"], obs_tr) if f]], dtype=bool)
    pe_tr_m = ~sc_tr_m

    saved_ckpts: list[dict[str, Any]] = []
    seed_results: dict[str, dict[str, Any]] = {}
    learning_curves: dict[str, list[dict[str, Any]]] = {}
    cross_task_transfer: dict[str, Any] = {}

    def _platt_cal_dev(sc_raw_cal: np.ndarray, sc_raw_dev: np.ndarray) -> tuple[np.ndarray, float]:
        clf = _fit_platt(sc_raw_cal[obs_cal], y_cal_bin)
        logit_dev = clf.decision_function(sc_raw_dev.reshape(-1, 1))
        p_cal = clf.predict_proba(sc_raw_cal[obs_cal].reshape(-1, 1))[:, 1]
        nonconf = np.where(y_cal_bin == 1, 1.0 - p_cal, p_cal)
        q90 = float(np.quantile(nonconf, min(1.0, (0.90 * (len(nonconf) + 1)) / max(1, len(nonconf)))))
        return logit_dev, q90

    # --- 0. Zero-activation output confidence baseline (non-param-matched) ---
    m_conf_cal = d_cal["logits_final"][:, 0] - d_cal["logits_final"][:, 1]
    m_conf_dev = d_dev["logits_final"][:, 0] - d_dev["logits_final"][:, 1]
    t0 = time.perf_counter()
    lg_conf_dev, q90_conf = _platt_cal_dev(m_conf_cal, m_conf_dev)
    res_conf = _evaluate_predictions(
        name="ctrl_output_conf", y_true_h=x_dev, h_hat=np.zeros_like(x_dev), z_repr=m_conf_dev[:, None],
        margin_scores=lg_conf_dev, pert_pred=None, pert_true=dm_true_dev,
        meta=d_dev["meta"], labels=d_dev["label_idx"], cal_conformal_q90=q90_conf,
        obs_perp_tau95=tau_perp_q95, perp_scores=perp_dev,
    )
    res_conf.update({"params": 2, "enc_mflops": 0.0, "wire_bytes": 4, "train_s": round(time.perf_counter() - t0, 3), "infer_ms_per_item": 0.001, "param_group": "non_matched_baseline"})
    seed_results["ctrl_output_conf"] = {"seed_1101": res_conf}

    # --- 1. Cheap PCA trajectory control (exact 256B fp16 wire budget!) ---
    t0 = time.perf_counter()
    xf_tr = x_tr.reshape(len(x_tr), -1)
    _, _, vt = np.linalg.svd(xf_tr, full_matrices=False)
    k_pca = min(hp["pca_k"], vt.shape[0])
    U_pca = vt[:k_pca].astype(np.float32)  # [k, VD]
    tr_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    z_pca_tr = (xf_tr @ U_pca.T).astype(np.float16).astype(np.float32)
    z_pca_cal = (x_cal.reshape(len(x_cal), -1) @ U_pca.T).astype(np.float16).astype(np.float32)
    z_pca_dev = (x_dev.reshape(len(x_dev), -1) @ U_pca.T).astype(np.float16).astype(np.float32)
    h_pca_dev = (z_pca_dev @ U_pca).reshape(x_dev.shape)
    inf_ms = 1000.0 * (time.perf_counter() - t1) / max(1, len(x_dev))
    rd_pca = Ridge(alpha=10.0).fit(z_pca_tr, y_tr_bin * 2.0 - 1.0)
    lg_pca_dev, q90_pca = _platt_cal_dev(rd_pca.predict(z_pca_cal), rd_pca.predict(z_pca_dev))
    res_pca = _evaluate_predictions(
        name="pca_traj", y_true_h=x_dev, h_hat=h_pca_dev, z_repr=z_pca_dev,
        margin_scores=lg_pca_dev, pert_pred=None, pert_true=dm_true_dev,
        meta=d_dev["meta"], labels=d_dev["label_idx"], cal_conformal_q90=q90_pca,
        obs_perp_tau95=tau_perp_q95, perp_scores=perp_dev,
    )
    res_pca.update({"params": int(U_pca.size), "enc_mflops": round(2.0 * n_v * d_in * k_pca / 1e6, 3), "wire_bytes": k_pca * 2, "train_s": round(tr_s, 3), "infer_ms_per_item": round(inf_ms, 4), "param_group": "linear_control"})
    seed_results["pca_traj"] = {"seed_1101": res_pca}

    # --- 2. Cheap Linear Ridge transition + readout control ---
    t0 = time.perf_counter()
    rd_h = Ridge(alpha=100.0).fit(x_tr[:, :-1, :].reshape(len(x_tr), -1), x_tr[:, -1, :])
    rd_y = Ridge(alpha=100.0).fit(x_tr.reshape(len(x_tr), -1), y_tr_bin * 2.0 - 1.0)
    tr_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    h_rd_dev = x_dev.copy()
    h_rd_dev[:, -1, :] = rd_h.predict(x_dev[:, :-1, :].reshape(len(x_dev), -1))
    inf_ms = 1000.0 * (time.perf_counter() - t1) / max(1, len(x_dev))
    lg_rd_dev, q90_rd = _platt_cal_dev(rd_y.predict(x_cal.reshape(len(x_cal), -1)), rd_y.predict(x_dev.reshape(len(x_dev), -1)))
    res_rd = _evaluate_predictions(
        name="linear_ridge", y_true_h=x_dev, h_hat=h_rd_dev, z_repr=x_dev[:, -1, :],
        margin_scores=lg_rd_dev, pert_pred=None, pert_true=dm_true_dev,
        meta=d_dev["meta"], labels=d_dev["label_idx"], cal_conformal_q90=q90_rd,
        obs_perp_tau95=tau_perp_q95, perp_scores=perp_dev,
    )
    res_rd.update({"params": int(rd_h.coef_.size + rd_y.coef_.size), "enc_mflops": round(2.0 * (n_v - 1) * d_in * d_in / 1e6, 3), "wire_bytes": d_in * 2, "train_s": round(tr_s, 3), "infer_ms_per_item": round(inf_ms, 4), "param_group": "linear_control"})
    seed_results["linear_ridge"] = {"seed_1101": res_rd}

    # --- 3. Cross-task linear transfer diagnostic (Stagecraft -> PrimeEnv & inverse) ---
    if np.any(sc_tr_m) and np.any(pe_tr_m):
        sc_dev_m = np.array([m["family"] == "stagecraft_quad_v2" and m["label"] in ("ACTIVE", "VOID") for m in d_dev["meta"]], dtype=bool)
        pe_dev_m = np.array([m["family"] == "prime_env_v1" and m["label"] in ("ACTIVE", "VOID") for m in d_dev["meta"]], dtype=bool)
        clf_sc = Ridge(alpha=100.0).fit(x_tr[sc_tr_m].reshape(int(sc_tr_m.sum()), -1), y_tr_bin[sc_tr_m] * 2.0 - 1.0)
        clf_pe = Ridge(alpha=100.0).fit(x_tr[pe_tr_m].reshape(int(pe_tr_m.sum()), -1), y_tr_bin[pe_tr_m] * 2.0 - 1.0)
        cross_task_transfer = {
            "sc_to_sc_auroc": round(eval_stats.binary_auroc((d_dev["label_idx"][sc_dev_m] == 0).astype(int), clf_sc.predict(x_dev[sc_dev_m].reshape(int(sc_dev_m.sum()), -1))), 4),
            "sc_to_pe_auroc": round(eval_stats.binary_auroc((d_dev["label_idx"][pe_dev_m] == 0).astype(int), clf_sc.predict(x_dev[pe_dev_m].reshape(int(pe_dev_m.sum()), -1))), 4),
            "pe_to_pe_auroc": round(eval_stats.binary_auroc((d_dev["label_idx"][pe_dev_m] == 0).astype(int), clf_pe.predict(x_dev[pe_dev_m].reshape(int(pe_dev_m.sum()), -1))), 4),
            "pe_to_sc_auroc": round(eval_stats.binary_auroc((d_dev["label_idx"][sc_dev_m] == 0).astype(int), clf_pe.predict(x_dev[sc_dev_m].reshape(int(sc_dev_m.sum()), -1))), 4),
        }

    # --- 4. Neural Matched-Budget Observers (3 seeds!) ---
    xt = torch.tensor(x_tr, dtype=torch.float32, device=device)
    xc = torch.tensor(x_cal, dtype=torch.float32, device=device)
    xd = torch.tensor(x_dev, dtype=torch.float32, device=device)
    xwt = torch.tensor(xw_tr, dtype=torch.float32, device=device)
    xwc = torch.tensor(xw_cal, dtype=torch.float32, device=device)
    xwd = torch.tensor(xw_dev, dtype=torch.float32, device=device)
    vmt = torch.tensor(d_tr["valid_mask"][obs_tr], dtype=torch.bool, device=device)
    vmc = torch.tensor(d_cal["valid_mask"], dtype=torch.bool, device=device)
    vmd = torch.tensor(d_dev["valid_mask"], dtype=torch.bool, device=device)
    lt = torch.tensor(lam_tr_n, dtype=torch.float32, device=device)
    yt = torch.tensor(y_tr_bin * 2.0 - 1.0, dtype=torch.float32, device=device)

    neural_methods = (
        "sae_per_visit",
        "bae_forward",
        "bae_bidir",
        "centipede_coda_ctx",
        "centipede_coda_last",
        "ctrl_shuffled_visit",
        "ctrl_permuted_label",
    )
    curve_fracs = {max(1, int(round(epochs * f))): f for f in (0.10, 0.25, 0.50, 0.75, 1.00)}

    for mname in neural_methods:
        seed_results[mname] = {}
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng_s = np.random.default_rng(seed)

            if mname == "sae_per_visit":
                mod: nn.Module = PerVisitTopKSAE(d_in, n_v, hp["sae_atoms_pv"], hp["sae_k"]).to(device)
                enc_mflops = round(2.0 * n_v * d_in * hp["sae_atoms_pv"] / 1e6, 3)
                wire_b = n_v * hp["sae_k"] * 4
                lr = 3e-3
            elif mname in ("bae_forward", "ctrl_shuffled_visit"):
                mod = LoopedForwardBAE(d_in, hp["bae_k"]).to(device)
                enc_mflops = round(2.0 * n_v * (d_in * hp["bae_k"] + 4 * hp["bae_k"] * hp["bae_k"]) / 1e6, 3)
                wire_b = n_v * hp["bae_k"] * 2
                lr = 3e-3
            elif mname in ("bae_bidir", "ctrl_permuted_label"):
                mod = LoopedBidirBAE(d_in, hp["bidir_kh"]).to(device)
                enc_mflops = round(4.0 * n_v * (d_in * hp["bidir_kh"] + 4 * hp["bidir_kh"] * hp["bidir_kh"]) / 1e6, 3)
                wire_b = n_v * (2 * hp["bidir_kh"]) * 2
                lr = 3e-3
            elif mname == "centipede_coda_ctx":
                mod = ContextualCentipedeCoda(d_in, n_v, w_len, d_model=hp["coda_dm"], n_heads=4, n_layers=2).to(device)
                enc_mflops = round(2.0 * n_v * w_len * (d_in * hp["coda_dm"] + 2 * 4 * hp["coda_dm"] * hp["coda_dm"]) / 1e6, 3)
                wire_b = n_v * hp["coda_dm"] * 2
                lr = 1.5e-3
            elif mname == "centipede_coda_last":
                mod = ContextualCentipedeCoda(d_in, n_v, 1, d_model=hp["coda_dm"], n_heads=4, n_layers=2).to(device)
                enc_mflops = round(2.0 * n_v * (d_in * hp["coda_dm"] + 2 * 4 * hp["coda_dm"] * hp["coda_dm"]) / 1e6, 3)
                wire_b = n_v * hp["coda_dm"] * 2
                lr = 1.5e-3
            else:  # pragma: no cover
                raise ValueError(mname)

            opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-4)
            n_tr = xt.shape[0]
            bs = min(32 if "centipede_coda_ctx" in mname else 64, n_tr)
            perm_idx = torch.tensor(rng_s.permutation(n_tr), dtype=torch.long, device=device)
            lt_use = lt[perm_idx] if mname == "ctrl_permuted_label" else lt
            yt_use = yt[perm_idx] if mname == "ctrl_permuted_label" else yt
            xt_use = xt[:, list(SHUFFLED_PERM), :] if mname == "ctrl_shuffled_visit" else xt
            xc_use = xc[:, list(SHUFFLED_PERM), :] if mname == "ctrl_shuffled_visit" else xc
            xd_use = xd[:, list(SHUFFLED_PERM), :] if mname == "ctrl_shuffled_visit" else xd

            curve: list[dict[str, Any]] = []
            torch.cuda.reset_peak_memory_stats() if device == "cuda" else None
            t_tr0 = time.perf_counter()

            for ep in range(1, epochs + 1):
                mod.train()
                order = torch.randperm(n_tr, device=device)
                ep_loss = 0.0
                n_b = 0
                for start in range(0, n_tr, bs):
                    bi = order[start : start + bs]
                    opt.zero_grad()
                    xb = xt_use[bi]
                    if mname == "sae_per_visit":
                        xh, _ = mod(xb)
                        loss = ((xh - xb) ** 2).mean()
                    elif mname in ("bae_forward", "ctrl_shuffled_visit"):
                        xh, _, mh = mod(xb)
                        dt = xb[:, 1:] - xb[:, :-1]
                        dh = xh[:, 1:] - xh[:, :-1]
                        loss = ((xh - xb) ** 2).mean() + 0.5 * ((dh - dt) ** 2).mean() + 0.05 * ((mh - yt_use[bi]) ** 2).mean()
                    elif mname in ("bae_bidir", "ctrl_permuted_label"):
                        xh, lh, _, mh = mod(xb)
                        dt = xb[:, 1:] - xb[:, :-1]
                        dh = xh[:, 1:] - xh[:, :-1]
                        loss = ((xh - xb) ** 2).mean() + 0.5 * ((dh - dt) ** 2).mean() + 1.0 * ((lh - lt_use[bi]) ** 2).mean() + 0.05 * ((mh - yt_use[bi]) ** 2).mean()
                    elif mname == "centipede_coda_ctx":
                        xh, lh, _, mh = mod(xwt[bi], vmt[bi])
                        dt = xb[:, 1:] - xb[:, :-1]
                        dh = xh[:, 1:] - xh[:, :-1]
                        loss = ((xh - xb) ** 2).mean() + 0.5 * ((dh - dt) ** 2).mean() + 1.0 * ((lh - lt[bi]) ** 2).mean() + 0.05 * ((mh - yt[bi]) ** 2).mean()
                    else:  # centipede_coda_last
                        xh, lh, _, mh = mod(xb.unsqueeze(2), None)
                        dt = xb[:, 1:] - xb[:, :-1]
                        dh = xh[:, 1:] - xh[:, :-1]
                        loss = ((xh - xb) ** 2).mean() + 0.5 * ((dh - dt) ** 2).mean() + 1.0 * ((lh - lt[bi]) ** 2).mean() + 0.05 * ((mh - yt[bi]) ** 2).mean()
                    loss.backward()
                    opt.step()
                    if mname == "sae_per_visit":
                        mod.normalize_decoder_()
                    ep_loss += float(loss.item())
                    n_b += 1

                if seed == seeds[0] and ep in curve_fracs:
                    mod.eval()
                    with torch.no_grad():
                        if mname == "sae_per_visit":
                            xhc, _ = mod(xc_use[obs_cal])
                            lhc = None
                        elif mname in ("bae_forward", "ctrl_shuffled_visit"):
                            xhc, _, _ = mod(xc_use[obs_cal])
                            lhc = None
                        elif mname in ("bae_bidir", "ctrl_permuted_label"):
                            xhc, lhc, _, _ = mod(xc_use[obs_cal])
                        elif mname == "centipede_coda_ctx":
                            xhc, lhc, _, _ = mod(xwc[obs_cal], vmc[obs_cal])
                        else:
                            xhc, lhc, _, _ = mod(xc[obs_cal].unsqueeze(2), None)
                        xhc_np = xhc.cpu().numpy()
                        r2_c = float(np.mean(_r2_per_item(x_cal[obs_cal], xhc_np)))
                        inc_c = float(np.mean(_inc_nmse_per_item(x_cal[obs_cal], xhc_np)))
                        cos_c = None
                        if lhc is not None:
                            lp = np.sum((lhc.cpu().numpy()[:, pert_local_idx, :] * lam_scale) * pvec_cal[obs_cal], axis=1)
                            pt = dm_true_cal[obs_cal]
                            cos_c = round(float(np.dot(pt, lp) / ((np.linalg.norm(pt) * np.linalg.norm(lp)) + 1e-12)), 4)
                    curve.append({"frac": curve_fracs[ep], "epoch": ep, "train_loss": round(ep_loss / max(1, n_b), 5), "cal_r2": round(r2_c, 4), "cal_inc_nmse": round(inc_c, 4), "cal_causal_cos": cos_c})

            train_s = time.perf_counter() - t_tr0
            peak_vram = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0

            # Inference (zero test-time backward pass!).
            mod.eval()
            t_inf = time.perf_counter()
            with torch.no_grad():
                if mname == "sae_per_visit":
                    xhc, fc = mod(xc_use)
                    xhd, fd = mod(xd_use)
                    zc_np, zd_np = fc.cpu().numpy(), fd.cpu().numpy()
                    lhd_np = None
                    # Train-only ridge readout for SAE semantic fidelity.
                    _, ftr = mod(xt_use)
                    rd_s = Ridge(alpha=100.0).fit(ftr.cpu().numpy().reshape(n_tr, -1), y_tr_bin * 2.0 - 1.0)
                    sc_cal_raw = rd_s.predict(zc_np.reshape(len(x_cal), -1))
                    sc_dev_raw = rd_s.predict(zd_np.reshape(len(x_dev), -1))
                elif mname in ("bae_forward", "ctrl_shuffled_visit"):
                    xhc, zc, mhc = mod(xc_use)
                    xhd, zd, mhd = mod(xd_use)
                    zc_np, zd_np = zc.cpu().numpy(), zd.cpu().numpy()
                    lhd_np = None
                    sc_cal_raw, sc_dev_raw = mhc.cpu().numpy(), mhd.cpu().numpy()
                elif mname in ("bae_bidir", "ctrl_permuted_label"):
                    xhc, _, zc, mhc = mod(xc_use)
                    xhd, lhd, zd, mhd = mod(xd_use)
                    zc_np, zd_np = zc.cpu().numpy(), zd.cpu().numpy()
                    lhd_np = lhd.cpu().numpy() * lam_scale
                    sc_cal_raw, sc_dev_raw = mhc.cpu().numpy(), mhd.cpu().numpy()
                elif mname == "centipede_coda_ctx":
                    xhc, _, zc, mhc = mod(xwc, vmc)
                    xhd, lhd, zd, mhd = mod(xwd, vmd)
                    zc_np, zd_np = zc.cpu().numpy(), zd.cpu().numpy()
                    lhd_np = lhd.cpu().numpy() * lam_scale
                    sc_cal_raw, sc_dev_raw = mhc.cpu().numpy(), mhd.cpu().numpy()
                else:  # centipede_coda_last
                    xhc, _, zc, mhc = mod(xc.unsqueeze(2), None)
                    xhd, lhd, zd, mhd = mod(xd.unsqueeze(2), None)
                    zc_np, zd_np = zc.cpu().numpy(), zd.cpu().numpy()
                    lhd_np = lhd.cpu().numpy() * lam_scale
                    sc_cal_raw, sc_dev_raw = mhc.cpu().numpy(), mhd.cpu().numpy()
            inf_ms = 1000.0 * (time.perf_counter() - t_inf) / max(1, len(x_dev))

            xhd_np = xhd.cpu().numpy()
            if mname == "ctrl_shuffled_visit":
                inv_p = np.argsort(SHUFFLED_PERM)
                xhd_np = xhd_np[:, inv_p, :]
            pert_pred_dev = None
            if lhd_np is not None:
                pert_pred_dev = np.sum(lhd_np[:, pert_local_idx, :] * pvec_dev, axis=1)
            lg_dev, q90 = _platt_cal_dev(sc_cal_raw, sc_dev_raw)
            res = _evaluate_predictions(
                name=mname, y_true_h=x_dev, h_hat=xhd_np, z_repr=zd_np,
                margin_scores=lg_dev, pert_pred=pert_pred_dev, pert_true=dm_true_dev,
                meta=d_dev["meta"], labels=d_dev["label_idx"], cal_conformal_q90=q90,
                obs_perp_tau95=tau_perp_q95, perp_scores=perp_dev,
            )
            res.update({
                "params": count_params(mod),
                "enc_mflops": enc_mflops,
                "wire_bytes": wire_b,
                "train_s": round(train_s, 3),
                "infer_ms_per_item": round(inf_ms, 4),
                "peak_vram_mib": round(peak_vram, 2),
                "param_group": "matched_neural",
                "seed": seed,
            })
            seed_results[mname][f"seed_{seed}"] = res
            if seed == seeds[0]:
                learning_curves[mname] = curve
                ck_path = obs_out_dir / f"{mname}_s{seed}.pt"
                torch.save({"state_dict": mod.cpu().state_dict(), "method": mname, "arm": arm_key, "slice": slice_name, "seed": seed, "params": res["params"], "mu": mu, "scale": scale, "lam_scale": lam_scale}, ck_path)
                saved_ckpts.append({"arm": arm_key, "slice": slice_name, "method": mname, "seed": seed, "path": str(ck_path), "bytes": ck_path.stat().st_size, "params": res["params"], "sha256": sha256_file(ck_path)})
            del mod, opt
            if device == "cuda":
                torch.cuda.empty_cache()

    # Stability summary across seeds (NEVER inflating N_roots!).
    stability: dict[str, Any] = {}
    for mname, sdict in seed_results.items():
        if len(sdict) <= 1:
            only = next(iter(sdict.values()))
            stability[mname] = {k: only[k] for k in ("params", "enc_mflops", "wire_bytes", "ver_acc", "brier", "ece", "auroc", "causal_f_delta", "causal_cos", "causal_sign_acc", "conformal_90_coverage", "ood_auroc_unobs", "ood_auroc_decoy", "unobs_abstention_at_q95", "decoy_abstention_at_q95", "obs_false_abstention_at_q95", "train_s", "infer_ms_per_item")}
            stability[mname]["recon_r2_mean"] = only["recon_r2"]["mean"]
            stability[mname]["inc_nmse_mean"] = only["inc_nmse"]["mean"]
            stability[mname]["n_seeds"] = 1
        else:
            vals = list(sdict.values())
            def _ms(fn):
                arr = [float(fn(v)) for v in vals if fn(v) is not None]
                return {"mean": round(float(np.mean(arr)), 5), "std": round(float(np.std(arr)), 5)} if arr else None
            stability[mname] = {
                "n_seeds": len(vals),
                "params": vals[0]["params"],
                "enc_mflops": vals[0]["enc_mflops"],
                "wire_bytes": vals[0]["wire_bytes"],
                "recon_r2": _ms(lambda v: v["recon_r2"]["mean"]),
                "inc_nmse": _ms(lambda v: v["inc_nmse"]["mean"]),
                "causal_f_delta": _ms(lambda v: v["causal_f_delta"]),
                "causal_cos": _ms(lambda v: v["causal_cos"]),
                "causal_cos_centered": _ms(lambda v: v["causal_cos_centered"]),
                "causal_sign_acc": _ms(lambda v: v["causal_sign_acc"]),
                "ver_acc": _ms(lambda v: v["ver_acc"]),
                "brier": _ms(lambda v: v["brier"]),
                "ece": _ms(lambda v: v["ece"]),
                "auroc": _ms(lambda v: v["auroc"]),
                "conformal_90_coverage": _ms(lambda v: v["conformal_90_coverage"]),
                "rewrite_selectivity_gap": _ms(lambda v: v["rewrite_selectivity"]["selectivity_gap"]),
                "ood_auroc_unobs": vals[0]["ood_auroc_unobs"],
                "ood_auroc_decoy": vals[0]["ood_auroc_decoy"],
                "train_s": _ms(lambda v: v["train_s"]),
                "infer_ms_per_item": _ms(lambda v: v["infer_ms_per_item"]),
            }

    return {
        "arm_key": arm_key,
        "slice_name": slice_name,
        "n_train_obs_plays": int(obs_tr.sum()),
        "n_cal_obs_plays": int(obs_cal.sum()),
        "n_dev_plays_total": len(d_dev["meta"]),
        "n_dev_independent_roots": len({m["root_id"] for m in d_dev["meta"]}),
        "n_dev_obs_independent_roots": len({m["root_id"] for m, f in zip(d_dev["meta"], obs_dev) if f}),
        "effective_n_rule": "independent_roots_only_never_pool_visits_or_seeds",
        "hyperparams": hp,
        "cross_task_transfer": cross_task_transfer,
        "seed_results": seed_results,
        "stability_summary": stability,
        "learning_curves": learning_curves,
        "saved_checkpoints": saved_ckpts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", default=str(DEFAULT_STAGING_DIR))
    ap.add_argument("--arms", nargs="+", default=["stock_qwen08b", "30m_q1_ord", "30m_q2_ord"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1101, 2202, 3303])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    staging = Path(args.staging_dir)
    all_out: dict[str, Any] = {
        "schema_version": "bae_corpus_01.observer_tournament.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(args.seeds),
        "epochs": args.epochs,
        "device": args.device,
        "arms": {},
    }
    all_ckpts: list[dict[str, Any]] = []

    for arm in args.arms:
        arm_dir = staging / "shards" / arm
        if not (arm_dir / "train").is_dir() or not (arm_dir / "dev").is_dir():
            print(f"[SKIP] {arm}: missing train/dev shards")
            continue
        vcfg = QWEN_VISIT_CONFIGS[arm]
        slices = [("role_matched", tuple(vcfg["bae02_probe_indices"]))]
        if arm == "30m_q2_ord":
            slices.append(("equal_horizon_rem24_8", tuple(vcfg["equal_horizon_indices"])))
        all_out["arms"][arm] = {}
        for sname, idxs in slices:
            d_tr = load_qwen_split_shards(arm_dir, "train", idxs)
            d_cal = load_qwen_split_shards(arm_dir, "cal", idxs)
            d_dev = load_qwen_split_shards(arm_dir, "dev", idxs)
            # Local index inside the 4-visit slice corresponding to vcfg['pert_visit_pos']!
            pv_global = vcfg["pert_visit_pos"]
            pert_local = idxs.index(pv_global) if pv_global in idxs else 0
            print(f"[RUN] {arm} / {sname} (idxs={idxs}, pert_local={pert_local}, N_tr={len(d_tr['meta'])}, N_dev={len(d_dev['meta'])})")
            res = run_slice_tournament(
                arm, sname, d_tr, d_cal, d_dev,
                pert_local_idx=pert_local,
                seeds=tuple(args.seeds),
                epochs=args.epochs,
                obs_out_dir=staging / "observers" / arm / sname,
                device=args.device,
            )
            all_out["arms"][arm][sname] = res
            all_ckpts.extend(res["saved_checkpoints"])
            gc.collect()

    write_json_atomic(staging / "receipts" / "observer_tournament_results.json", all_out)
    write_json_atomic(staging / "receipts" / "frozen_observers_manifest.json", {
        "schema_version": "bae_corpus_01.frozen_observers_manifest.v1",
        "n_checkpoints": len(all_ckpts),
        "checkpoints": all_ckpts,
    })
    print(f"[DONE] Saved {len(all_ckpts)} frozen observer checkpoints.")


if __name__ == "__main__":
    main()
