#!/usr/bin/env python3
"""BAE-02 Real-Activation Cross-Architecture Observer Tournament (RTX 3050 CUDA Observer Training).

Consumes ONLY streamed, SHA-256-verified frozen activation fixtures (`D=1024, V=4`)
produced by `recurrent_extract_3050.py` across:
  - `stock_qwen08b` (`24v`, adjacent layers `12-15`, confounded exposure anchor)
  - `30m_q1_ord`    (`44v`, flat, role-matched `[19, 27, 31, 35]`)
  - `30m_q2_ord`    (`44v`, nested, role-matched `[11, 15, 19, 35]`)

Strictly trains ONLY the matched-parameter-budget observers (`r=16`, `<= 0.22%` delta):
  - `SAE_static_recon`     (396,481 params, M=193; Scaling Monosemanticity decoder-norm-weighted L1)
  - `BAE_transition_obs`   (397,360 params, k=48;  visit-balanced trajectory + increment, ZERO adjoints)
  - `POSITRON_bidir_obs`   (397,344 params, k=32;  train-only VJP costates + forward `UNKNOWN` abstention)
  - `CTRL_static_only`     (397,360 params, k=48;  terminal snapshot only)
  - `CTRL_shuffled_visit`  (397,360 params, k=48;  permuted visit order sham refit)
  - `CTRL_output_confidence` (4 params; zero-activation terminal logit margin/prob/entropy calibrator)
  - `CTRL_permuted_intrinsic_sham` (intact terminal confidence + within-regime permuted intrinsic features)

Zero base-model weights loaded onto GPU. Zero test-time backward passes (`dev` `collect_vjp == False`).
All statistics aggregate strictly at the independent quad-root level (`N_dev = 64` quads).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BAE02_DIR = Path(__file__).resolve().parent
if str(BAE02_DIR) not in sys.path:
    sys.path.insert(0, str(BAE02_DIR))

import eval_stats  # noqa: E402
import mam02_frontier  # noqa: E402
from checkpoint_gate import COMPARISON_CONFOUND_MATRIX, PINNED_CHECKPOINTS  # noqa: E402
from cohort_bae02 import REGIMES, compute_m_snr  # noqa: E402
from fixture_extractor import verify_and_load_fixture_dir  # noqa: E402
from interaction_stats import (  # noqa: E402
    FLOOR_DISSOCIATION_GAP,
    FLOOR_MAX_COST_MS,
    FLOOR_MIN_CAUSAL,
    FLOOR_MIN_SEM_VAL,
    run_evalmath_preflight_parity,
    selective_risk_curve,
    verify_preflight_blob_sha1,
)
from observers import (  # noqa: E402
    BinaryPlattCalibrator,
    SHUFFLED_VISIT_PERM,
    _dual_costate_features,
    _fit_ridge,
    _select_best_logreg,
    _trajectory_summary_features,
    causal_fidelity_score,
    choose_matched_budget,
    reconstruction_r2,
)

GT_TO_IDX = {"ACTIVE": 0, "VOID": 1, "UNKNOWN": 2}
REAL_METHODS: tuple[str, ...] = (
    "SAE_static_recon",
    "BAE_transition_obs",
    "POSITRON_bidir_obs",
    "CTRL_static_only",
    "CTRL_shuffled_visit",
    "CTRL_output_confidence",
    "CTRL_permuted_intrinsic_sham",
)
OUT_RECEIPT_DEFAULT = BAE02_DIR / "receipts" / "real_tournament" / "bae02_real_tournament_receipt.json"


# ---------------------------------------------------------------------------
# PyTorch CUDA observer cores (exact matched parameter counts at D=1024, V=4)
# ---------------------------------------------------------------------------

class TorchScalingMonosemanticitySAE(nn.Module):
    """Exact Anthropic Scaling Monosemanticity ReLU SAE (no hard unit-norm decoder)."""

    def __init__(self, d_in: int, n_atoms: int) -> None:
        super().__init__()
        self.W_enc = nn.Parameter(torch.empty(n_atoms, d_in))
        self.b_enc = nn.Parameter(torch.zeros(n_atoms))
        self.W_dec = nn.Parameter(torch.empty(d_in, n_atoms))
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        with torch.no_grad():
            self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))
            self.W_enc.copy_(self.W_dec.T)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = F.relu(F.linear(x - self.b_dec, self.W_enc, self.b_enc))
        x_hat = F.linear(f, self.W_dec, self.b_dec)
        return f, x_hat

    def loss(self, x: torch.Tensor, lambda_l1: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f, x_hat = self.forward(x)
        mse = ((x_hat - x) ** 2).sum(dim=-1).mean()
        dec_norms = torch.sqrt((self.W_dec * self.W_dec).sum(dim=0) + 1e-12)
        l1 = (f * dec_norms.unsqueeze(0)).sum(dim=-1).mean()
        return mse + lambda_l1 * l1, mse, l1


class TorchLinearTrajectoryAE(nn.Module):
    """Matched linear trajectory autoencoder (2*DV*k + k + DV params)."""

    def __init__(self, dv: int, k: int) -> None:
        super().__init__()
        self.enc = nn.Linear(dv, k, bias=True)
        self.dec = nn.Linear(k, dv, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        return z, self.dec(z)


class TorchPositronBidirAE(nn.Module):
    """Matched single-pass bidirectional observer (DV*k + k + k*DV + DV + k*DV params)."""

    def __init__(self, dv: int, k: int) -> None:
        super().__init__()
        self.enc = nn.Linear(dv, k, bias=True)
        self.dec_h = nn.Linear(k, dv, bias=True)
        self.dec_lam = nn.Linear(k, dv, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        return z, self.dec_h(z), self.dec_lam(z)


def _count_params(mod: nn.Module) -> int:
    return int(sum(p.numel() for p in mod.parameters()))


def _load_arm_split(fixture_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    man = json.loads((fixture_dir / "fixture_manifest.json").read_text(encoding="utf-8"))
    arrays = verify_and_load_fixture_dir(fixture_dir)
    with np.load(fixture_dir / "ans_head.npz", allow_pickle=False) as z:
        w_ans = z["w_ans"].astype(np.float64)
        ans_ids = z["ans_ids"].astype(np.int64)
    return man, arrays, w_ans, ans_ids


def _prepare_play_dict(man: dict[str, Any], arr: dict[str, np.ndarray], w_ans: np.ndarray, ans_ids: np.ndarray) -> dict[str, Any]:
    pm = man["play_meta"]
    N = len(pm)
    gt_idx = np.array([GT_TO_IDX[r["gt_status"]] for r in pm], dtype=np.int64)
    obs_mask = np.array([bool(r["observable_support"]) for r in pm], dtype=bool)
    regimes = np.array([r["regime"] for r in pm], dtype=object)
    quad_ids = np.array([r["quad_id"] for r in pm], dtype=object)
    play_keys = np.array([r["play_key"] for r in pm], dtype=object)
    root_idx = np.array([int(r["root_index"]) for r in pm], dtype=np.int64)

    logits_ans = arr["logits_ans"].astype(np.float64)  # [N, 3]
    lens_logits = arr["lens_logits"].astype(np.float64)  # [N, 4, 3]
    pred_term = np.argmax(logits_ans, axis=1)
    pred_v0 = np.argmax(lens_logits[:, 0, :], axis=1)

    is_correct = (pred_term == gt_idx).astype(np.int64)
    v0_correct = (pred_v0 == gt_idx).astype(np.int64)
    # Full-vocab greedy exact answer token check
    top1_ids = arr["top1_id"][:, 0].astype(np.int64)
    greedy_exact = np.array([int(top1_ids[i] == ans_ids[gt_idx[i]]) for i in range(N)], dtype=np.int64)
    # ACTIVE vs VOID forced binary accuracy on B1-B3
    av_pred = np.argmax(logits_ans[:, :2], axis=1)
    av_correct = (av_pred == np.clip(gt_idx, 0, 1)).astype(np.int64)

    # Real NietzscheKey 4-class transition: probe-0 logit-lens -> terminal logits_ans
    trans_label = np.empty(N, dtype=np.int64)
    for i in range(N):
        if (not v0_correct[i]) and is_correct[i]:
            trans_label[i] = 0  # RESOLVE
        elif v0_correct[i] and is_correct[i]:
            trans_label[i] = 1  # PRESERVE_VALID
        elif (not v0_correct[i]) and (not is_correct[i]):
            trans_label[i] = 2  # REINFORCE_WRONG
        else:
            trans_label[i] = 3  # REGRESS

    s_margin = logits_ans[:, 0] - logits_ans[:, 1]
    term_margin = np.abs(s_margin)
    term_prob = arr["term_top1_prob"][:, 0].astype(np.float64)
    term_entropy = arr["term_entropy"][:, 0].astype(np.float64)
    w_read = (w_ans[0] - w_ans[1]).astype(np.float64)
    w_read = w_read / (np.linalg.norm(w_read) + 1e-12)

    return {
        "H": arr["H"].astype(np.float64),
        "H_pert": arr["H_pert"].astype(np.float64),
        "vjp_costates": arr["vjp_costates"].astype(np.float64),
        "dy_true": arr["dy_true"][:, 0].astype(np.float64),
        "pert_visit": arr["pert_visit"][:, 0].astype(np.int64),
        "pert_dh": arr["pert_dh"].astype(np.float64),
        "logits_ans": logits_ans,
        "s_margin": s_margin,
        "y_sem_scalar": s_margin,
        "gt_idx": gt_idx,
        "is_correct": is_correct,
        "greedy_exact": greedy_exact,
        "av_correct": av_correct,
        "trans_label": trans_label,
        "observable_support": obs_mask,
        "regime": regimes,
        "quad_ids": quad_ids,
        "play_keys": play_keys,
        "root_idx": root_idx,
        "term_margin": term_margin,
        "term_prob": term_prob,
        "term_entropy": term_entropy,
        "w_read": w_read,
        "w_ans": w_ans,
    }


def _subset_dict(d: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray) and v.shape[0] == len(mask) and k not in ("w_read", "w_ans"):
            out[k] = v[mask]
        else:
            out[k] = v
    return out


def _compute_real_m_snr(d: dict[str, Any], *, observable_only: bool = True) -> dict[str, float]:
    """Real counterfactual quad M_SNR from logits[ACTIVE] - logits[VOID]."""
    by_quad: dict[str, dict[str, float]] = {}
    by_obs: dict[str, bool] = {}
    for i in range(len(d["quad_ids"])):
        qid = str(d["quad_ids"][i])
        by_quad.setdefault(qid, {})[str(d["play_keys"][i])] = float(d["s_margin"][i])
        by_obs[qid] = bool(d["observable_support"][i])
    flips: list[float] = []
    drifts: list[float] = []
    for qid, mp in by_quad.items():
        if observable_only and not by_obs[qid]:
            continue
        if len(mp) == 4:
            flips.append(0.5 * (abs(mp["orig_sat"] - mp["orig_unsat"]) + abs(mp["rewrite_sat"] - mp["rewrite_unsat"])))
            drifts.append(0.5 * (abs(mp["orig_sat"] - mp["rewrite_sat"]) + abs(mp["orig_unsat"] - mp["rewrite_unsat"])))
    return compute_m_snr(flips, drifts)


def _train_sae_cuda(
    H_fit: np.ndarray,
    H_val: np.ndarray,
    n_atoms: int,
    *,
    device: torch.device,
    seed: int,
    steps: int = 350,
    batch_size: int = 256,
) -> tuple[TorchScalingMonosemanticitySAE, float, float, float, list[dict[str, float]]]:
    """Train Anthropic Scaling Monosemanticity SAE on RTX 3050 CUDA, tuning L1 on inner_val."""
    X_fit = torch.tensor(H_fit.reshape(-1, H_fit.shape[-1]), dtype=torch.float32, device=device)
    X_val = torch.tensor(H_val.reshape(-1, H_val.shape[-1]), dtype=torch.float32, device=device)
    mean_v = X_fit.mean(dim=0)
    # Match normalized activation variance across Stock/Q1/Q2 so L1 acts on comparable scales.
    scale_v = float(torch.sqrt((X_fit - mean_v).pow(2).sum(dim=-1).mean()).item()) + 1e-6
    Xf_n = (X_fit - mean_v) / scale_v
    Xv_n = (X_val - mean_v) / scale_v

    best_lam = 0.08
    best_model: TorchScalingMonosemanticitySAE | None = None
    best_score = float("inf")
    sweep_log: list[dict[str, float]] = []
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for lam in (0.005, 0.02, 0.08, 0.25):
        torch.manual_seed(seed)
        mod = TorchScalingMonosemanticitySAE(X_fit.shape[1], n_atoms).to(device)
        with torch.no_grad():
            mod.b_dec.zero_()
        opt = torch.optim.Adam(mod.parameters(), lr=3e-3)
        n_tr = Xf_n.shape[0]
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for _ in range(steps):
            idx = torch.randint(0, n_tr, (min(batch_size, n_tr),), generator=gen).to(device)
            opt.zero_grad(set_to_none=True)
            loss, _, _ = mod.loss(Xf_n[idx], lambda_l1=lam)
            loss.backward()
            opt.step()
        with torch.no_grad():
            f_v, xh_v = mod(Xv_n)
            mse_v = float(((xh_v - Xv_n) ** 2).sum(dim=-1).mean().item())
            tot_v = float((Xv_n ** 2).sum(dim=-1).mean().item()) + 1e-12
            l0_frac = float((f_v > 1e-4).float().mean().item())
            l0_abs = float((f_v > 1e-4).float().sum(dim=-1).mean().item())
            # Prefer high reconstruction while staying genuinely sparse (penalize dense trivial solutions).
            score = mse_v + 0.15 * max(0.0, l0_frac - 0.15)
            sweep_log.append({
                "lambda_l1": float(lam),
                "val_mse_norm": round(mse_v, 5),
                "val_r2_norm": round(float(max(0.0, 1.0 - mse_v / tot_v)), 5),
                "val_l0": round(l0_abs, 2),
                "val_l0_frac": round(l0_frac, 4),
                "val_selection_score": round(score, 5),
            })
            if score < best_score:
                best_score = score
                best_lam = lam
                best_model = mod

    train_s = time.perf_counter() - t0
    assert best_model is not None
    best_model.eval()
    # Attach normalization constants for inference
    best_model.register_buffer("in_mean", mean_v)
    best_model.register_buffer("in_scale", torch.tensor(scale_v, device=device))
    return best_model, best_lam, train_s, scale_v, sweep_log


def _to_visit_balanced_blocks(H: np.ndarray, perm: tuple[int, ...] | None = None) -> np.ndarray:
    Hp = H[:, perm, :] if perm is not None else H
    blocks = np.empty_like(Hp)
    blocks[:, 0, :] = Hp[:, 0, :]
    for v in range(1, Hp.shape[1]):
        blocks[:, v, :] = Hp[:, v, :] - Hp[:, v - 1, :]
    return blocks


def _from_visit_balanced_blocks(b_hat: np.ndarray, perm: tuple[int, ...] | None = None) -> np.ndarray:
    Hr = np.empty_like(b_hat)
    Hr[:, 0, :] = b_hat[:, 0, :]
    for v in range(1, b_hat.shape[1]):
        Hr[:, v, :] = Hr[:, v - 1, :] + b_hat[:, v, :]
    if perm is not None:
        return Hr[:, np.argsort(perm), :]
    return Hr


def _train_bae_cuda(
    H_fit: np.ndarray,
    k: int,
    *,
    device: torch.device,
    seed: int,
    perm: tuple[int, ...] | None = None,
    tile_last: bool = False,
    steps: int = 400,
) -> tuple[TorchLinearTrajectoryAE, np.ndarray, np.ndarray, float, float]:
    """Train matched-budget visit-balanced BAE (or static/shuffled control) on RTX 3050 CUDA."""
    Hf = np.repeat(H_fit[:, -1:, :], H_fit.shape[1], axis=1) if tile_last else H_fit
    blocks = _to_visit_balanced_blocks(Hf, perm=perm)
    scales = np.array([float(np.median(np.linalg.norm(blocks[:, v, :], axis=1))) + 1e-8 for v in range(blocks.shape[1])], dtype=np.float64)
    X_flat = (blocks / scales[None, :, None]).reshape(len(Hf), -1)
    mu = X_flat.mean(axis=0)
    Xc = X_flat - mu[None, :]
    # Prop 2 per-sample relative normalization
    rn = np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
    X_t = torch.tensor(Xc / rn, dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    mod = TorchLinearTrajectoryAE(X_flat.shape[1], k).to(device)
    opt = torch.optim.Adam(mod.parameters(), lr=3e-3)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _, xh = mod(X_t)
        loss = ((xh - X_t) ** 2).sum(dim=-1).mean()
        loss.backward()
        opt.step()
    train_s = time.perf_counter() - t0
    mod.eval()
    return mod, mu, scales, train_s, float(np.mean(rn))


def _decode_bae_cuda(
    mod: TorchLinearTrajectoryAE,
    H: np.ndarray,
    mu: np.ndarray,
    scales: np.ndarray,
    mean_rn: float,
    device: torch.device,
    *,
    perm: tuple[int, ...] | None = None,
    tile_last: bool = False,
) -> np.ndarray:
    Hf = np.repeat(H[:, -1:, :], H.shape[1], axis=1) if tile_last else H
    blocks = _to_visit_balanced_blocks(Hf, perm=perm)
    X_flat = (blocks / scales[None, :, None]).reshape(len(Hf), -1)
    Xc = X_flat - mu[None, :]
    rn = np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
    with torch.no_grad():
        _, xh = mod(torch.tensor(Xc / rn, dtype=torch.float32, device=device))
        xh_np = xh.cpu().numpy().astype(np.float64) * rn + mu[None, :]
    b_hat = xh_np.reshape(Hf.shape) * scales[None, :, None]
    return _from_visit_balanced_blocks(b_hat, perm=perm)


def _train_positron_cuda(
    H_fit_obs: np.ndarray,
    Lam_fit_obs: np.ndarray,
    k: int,
    *,
    device: torch.device,
    seed: int,
    steps: int = 450,
) -> tuple[TorchPositronBidirAE, dict[str, np.ndarray], float]:
    """Train matched-budget POSITRON forward observer using train-only VJP costates."""
    N, V, D = H_fit_obs.shape
    X = H_fit_obs.reshape(N, -1)
    L = Lam_fit_obs.reshape(N, -1)
    mu_h = X.mean(axis=0)
    mu_l = L.mean(axis=0)
    sd_h = float(np.sqrt(np.mean(np.sum((X - mu_h) ** 2, axis=1)))) + 1e-6
    sd_l = float(np.sqrt(np.mean(np.sum((L - mu_l) ** 2, axis=1)))) + 1e-6

    Xn = torch.tensor((X - mu_h) / sd_h, dtype=torch.float32, device=device)
    Ln = torch.tensor((L - mu_l) / sd_l, dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    mod = TorchPositronBidirAE(V * D, k).to(device)
    opt = torch.optim.Adam(mod.parameters(), lr=3e-3)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _, xh, lh = mod(Xn)
        loss_h = ((xh - Xn) ** 2).sum(dim=-1).mean()
        loss_l = ((lh - Ln) ** 2).sum(dim=-1).mean()
        # Jointly optimize reconstruction + train-only retrospective VJP costate prediction.
        loss = 0.5 * loss_h + 1.5 * loss_l
        loss.backward()
        opt.step()
    train_s = time.perf_counter() - t0
    mod.eval()

    # Build readout-blind support chart strictly on observable fit roots (zero dev leak!).
    means = H_fit_obs.mean(axis=1)
    um = means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-8)
    m_mu = um.mean(axis=0)
    uc = um - m_mu[None, :]
    # Low-rank regularized covariance (N_fit_obs ~ 192 < D = 1024 -> shrinkage essential!)
    cov = (uc.T @ uc) / max(1, len(uc) - 1) + 0.05 * np.eye(D)
    inv_cov = np.linalg.inv(cov)
    d2_tr = np.einsum("ni,ij,nj->n", uc, inv_cov, uc)
    tau_mahal = float(np.quantile(d2_tr, 0.98) * 1.8 + 0.5)

    # Top-16 train-only adjoint subspace for readout-blind forward observability proxy g_obs_fwd(H).
    L_flat = Lam_fit_obs.reshape(-1, D)
    L_norm = L_flat / np.maximum(np.linalg.norm(L_flat, axis=1, keepdims=True), 1e-8)
    _, _, vt_adj = np.linalg.svd(L_norm, full_matrices=False)
    V_adj = vt_adj[:16].T  # [D, 16]
    hu_tr = H_fit_obs / np.maximum(np.linalg.norm(H_fit_obs, axis=2, keepdims=True), 1e-8)
    g_tr = np.sum((hu_tr @ V_adj) ** 2, axis=(1, 2))
    tau_gram = float(np.quantile(g_tr, 0.02) * 0.5)

    stats = {
        "mu_h": mu_h, "mu_l": mu_l, "sd_h": np.array(sd_h), "sd_l": np.array(sd_l),
        "m_mu": m_mu, "inv_cov": inv_cov, "tau_mahal": np.array(tau_mahal),
        "V_adj": V_adj, "tau_gram": np.array(tau_gram),
    }
    return mod, stats, train_s


def _forward_positron_cuda(
    mod: TorchPositronBidirAE,
    H: np.ndarray,
    stats: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    N, V, D = H.shape
    X = H.reshape(N, -1)
    sd_h = float(stats["sd_h"])
    sd_l = float(stats["sd_l"])
    with torch.no_grad():
        _, xh, lh = mod(torch.tensor((X - stats["mu_h"]) / sd_h, dtype=torch.float32, device=device))
        H_hat = (xh.cpu().numpy().astype(np.float64) * sd_h + stats["mu_h"]).reshape(N, V, D)
        lam_hat = (lh.cpu().numpy().astype(np.float64) * sd_l + stats["mu_l"]).reshape(N, V, D)
    means = H.mean(axis=1)
    um = means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-8)
    uc = um - stats["m_mu"][None, :]
    d2 = np.einsum("ni,ij,nj->n", uc, stats["inv_cov"], uc)
    hu = H / np.maximum(np.linalg.norm(H, axis=2, keepdims=True), 1e-8)
    g_fwd = np.sum((hu @ stats["V_adj"]) ** 2, axis=(1, 2))
    abstain = (d2 > float(stats["tau_mahal"])) | (g_fwd < float(stats["tau_gram"]))
    return H_hat, lam_hat, abstain, g_fwd, d2


def _fit_forward_Wy(H_fit: np.ndarray, y_fit: np.ndarray, H_val: np.ndarray, y_val: np.ndarray) -> list[np.ndarray]:
    W_y: list[np.ndarray] = []
    for v_idx in range(H_fit.shape[1]):
        best_W = None
        best_mse = float("inf")
        for lam in (1e-1, 1.0, 10.0, 100.0, 1000.0, 5000.0):
            W, _ = _fit_ridge(H_fit[:, v_idx, :], y_fit[:, None], lam)
            mse = float(np.mean((H_val[:, v_idx, :] @ W[:, 0] - y_val) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_W = W[:, 0].copy()
        assert best_W is not None
        W_y.append(best_W)
    return W_y


def _aggregate_play_to_quad_roots(play_vals: np.ndarray, d_dev: dict[str, Any]) -> tuple[list[str], np.ndarray]:
    """Strictly average 4 plays per quad into independent quad-root observations (never inflate N!)."""
    qids = sorted(set(str(q) for q in d_dev["quad_ids"]))
    out = np.empty(len(qids), dtype=np.float64)
    for j, qid in enumerate(qids):
        m = np.array([str(q) == qid for q in d_dev["quad_ids"]], dtype=bool)
        out[j] = float(np.mean(play_vals[m]))
    return qids, out


def _quad_bool_mask(qids: list[str], d_dev: dict[str, Any], field: str = "observable_support") -> np.ndarray:
    by_q: dict[str, bool] = {}
    for i, q in enumerate(d_dev["quad_ids"]):
        by_q[str(q)] = bool(d_dev[field][i])
    return np.array([by_q[qid] for qid in qids], dtype=bool)


def _eval_arm_tournament(
    arm_key: str,
    d_fit: dict[str, Any],
    d_val: dict[str, Any],
    d_ev: dict[str, Any],
    *,
    budget: Any,
    device: torch.device,
    seed: int = 1101,
) -> dict[str, Any]:
    obs_fit = d_fit["observable_support"]
    obs_val = d_val["observable_support"]
    obs_ev = d_ev["observable_support"]
    w_read = d_fit["w_read"]
    N_ev = len(d_ev["H"])
    V = d_ev["H"].shape[1]

    preds: dict[str, dict[str, Any]] = {}
    eval_ms: dict[str, float] = {}
    train_s: dict[str, float] = {}
    params: dict[str, int] = {}
    peak_vram: dict[str, float] = {}
    extras: dict[str, Any] = {}

    def _finish_head(name: str, H_f_h: np.ndarray, H_v_h: np.ndarray, H_e_h: np.ndarray, H_ep_h: np.ndarray, code_b: float, l0_val: float, use_dual: bool = False, lam_f: np.ndarray | None = None, lam_v: np.ndarray | None = None, lam_e: np.ndarray | None = None, abst_e: np.ndarray | None = None, dy_override: np.ndarray | None = None, extra_t0: float = 0.0) -> dict[str, Any]:
        if use_dual and lam_f is not None and lam_v is not None and lam_e is not None:
            Ff = np.array([_dual_costate_features(H_f_h[i], lam_f[i], w_read) for i in range(len(H_f_h))])
            Fv = np.array([_dual_costate_features(H_v_h[i], lam_v[i], w_read) for i in range(len(H_v_h))])
            Fe = np.array([_dual_costate_features(H_e_h[i], lam_e[i], w_read) for i in range(len(H_e_h))])
            # Train classification/calibration heads strictly on observable support for POSITRON.
            clf = _select_best_logreg(Ff[obs_fit], d_fit["trans_label"][obs_fit], Fv[obs_val], d_val["trans_label"][obs_val])
            Cf = np.column_stack([d_fit["term_margin"][obs_fit], d_fit["term_prob"][obs_fit], d_fit["term_entropy"][obs_fit], Ff[obs_fit, -10:]])
            cal = BinaryPlattCalibrator(l2=0.35).fit(Cf, d_fit["is_correct"][obs_fit])
            Ce = np.column_stack([d_ev["term_margin"], d_ev["term_prob"], d_ev["term_entropy"], Fe[:, -10:]])
            tp = clf.predict_proba(Fe)
            tpred = np.argmax(tp, axis=1)
            pc = cal.predict_proba(Ce)
            intr = Fe[:, -10:]
            intr_f = Ff[:, -10:]
        else:
            Ff = np.array([_trajectory_summary_features(H_f_h[i], w_read) for i in range(len(H_f_h))])
            Fv = np.array([_trajectory_summary_features(H_v_h[i], w_read) for i in range(len(H_v_h))])
            Fe = np.array([_trajectory_summary_features(H_e_h[i], w_read) for i in range(len(H_e_h))])
            clf = _select_best_logreg(Ff, d_fit["trans_label"], Fv, d_val["trans_label"])
            Cf = np.column_stack([d_fit["term_margin"], d_fit["term_prob"], d_fit["term_entropy"], Ff[:, :8]])
            cal = BinaryPlattCalibrator(l2=0.35).fit(Cf, d_fit["is_correct"])
            Ce = np.column_stack([d_ev["term_margin"], d_ev["term_prob"], d_ev["term_entropy"], Fe[:, :8]])
            tp = clf.predict_proba(Fe)
            tpred = np.argmax(tp, axis=1)
            pc = cal.predict_proba(Ce)
            intr = Fe[:, :8]
            intr_f = Ff[:, :8]

        ab = np.zeros(N_ev, dtype=bool) if abst_e is None else abst_e.astype(bool)
        if dy_override is not None:
            dy_p = dy_override
        else:
            Wy = _fit_forward_Wy(H_f_h, d_fit["y_sem_scalar"], H_v_h, d_val["y_sem_scalar"])
            rp = d_ev["pert_visit"]
            dy_p = np.array([float(np.dot(H_ep_h[i, rp[i]] - H_e_h[i, rp[i]], Wy[rp[i]])) for i in range(N_ev)], dtype=np.float64)
        pc = np.where(ab, 0.5, pc)
        tpred = np.where(ab, -1, tpred)
        return {
            "H_hat": H_e_h, "trans_pred": tpred, "trans_probs": tp, "p_correct": pc,
            "abstain": ab, "dy_pred": dy_p, "code_bytes": float(code_b), "mean_l0": float(l0_val),
            "intrinsic_features": intr, "intrinsic_train_features": intr_f,
        }

    # 1. SAE_static_recon (RTX 3050 CUDA)
    sae_mod, best_lam, ts, _, sae_sweep = _train_sae_cuda(d_fit["H"], d_val["H"], budget.sae_atoms, device=device, seed=seed)
    pk_sae = float(torch.cuda.max_memory_allocated() / 1048576.0) if device.type == "cuda" else 0.0
    def _sae_dec(H_arr: np.ndarray) -> tuple[np.ndarray, float]:
        with torch.no_grad():
            xt = torch.tensor(H_arr.reshape(-1, H_arr.shape[-1]), dtype=torch.float32, device=device)
            f, xh = sae_mod((xt - sae_mod.in_mean) / sae_mod.in_scale)
            out = (xh * sae_mod.in_scale + sae_mod.in_mean).cpu().numpy().astype(np.float64).reshape(H_arr.shape)
            l0 = float((f > 1e-4).float().sum(dim=-1).mean().item())
        return out, l0
    t0 = time.perf_counter()
    He_sae, l0_sae = _sae_dec(d_ev["H"])
    Hep_sae, _ = _sae_dec(d_ev["H_pert"])
    eval_ms["SAE_static_recon"] = (time.perf_counter() - t0) * 1000.0 / max(1, N_ev / 4.0)
    Hf_sae, _ = _sae_dec(d_fit["H"])
    Hv_sae, _ = _sae_dec(d_val["H"])
    preds["SAE_static_recon"] = _finish_head("SAE_static_recon", Hf_sae, Hv_sae, He_sae, Hep_sae, l0_sae * V * 4.0, l0_sae)
    train_s["SAE_static_recon"] = ts
    params["SAE_static_recon"] = _count_params(sae_mod)
    peak_vram["SAE_static_recon"] = round(pk_sae, 2)
    extras["sae_selected_lambda_l1"] = best_lam
    extras["sae_val_sweep"] = sae_sweep

    # 2. BAE_transition_obs (RTX 3050 CUDA, ZERO adjoints)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
    bae_mod, b_mu, b_sc, ts, b_rn = _train_bae_cuda(d_fit["H"], budget.bae_bottleneck, device=device, seed=seed + 1)
    pk_bae = float(torch.cuda.max_memory_allocated() / 1048576.0) if device.type == "cuda" else 0.0
    t0 = time.perf_counter()
    He_bae = _decode_bae_cuda(bae_mod, d_ev["H"], b_mu, b_sc, b_rn, device)
    Hep_bae = _decode_bae_cuda(bae_mod, d_ev["H_pert"], b_mu, b_sc, b_rn, device)
    eval_ms["BAE_transition_obs"] = (time.perf_counter() - t0) * 1000.0 / max(1, N_ev / 4.0)
    Hf_bae = _decode_bae_cuda(bae_mod, d_fit["H"], b_mu, b_sc, b_rn, device)
    Hv_bae = _decode_bae_cuda(bae_mod, d_val["H"], b_mu, b_sc, b_rn, device)
    preds["BAE_transition_obs"] = _finish_head("BAE_transition_obs", Hf_bae, Hv_bae, He_bae, Hep_bae, budget.bae_bottleneck * 2.0, float(budget.bae_bottleneck))
    train_s["BAE_transition_obs"] = ts
    params["BAE_transition_obs"] = _count_params(bae_mod)
    peak_vram["BAE_transition_obs"] = round(pk_bae, 2)

    # 3. POSITRON_bidir_obs (RTX 3050 CUDA, train-only VJP costates, ZERO test-time backward pass)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
    pos_mod, pos_stats, ts = _train_positron_cuda(d_fit["H"][obs_fit], d_fit["vjp_costates"][obs_fit], budget.positron_bottleneck, device=device, seed=seed + 2)
    pk_pos = float(torch.cuda.max_memory_allocated() / 1048576.0) if device.type == "cuda" else 0.0
    t0 = time.perf_counter()
    He_pos, Lame_pos, abst_e, g_fwd_ev, d2_ev = _forward_positron_cuda(pos_mod, d_ev["H"], pos_stats, device)
    eval_ms["POSITRON_bidir_obs"] = (time.perf_counter() - t0) * 1000.0 / max(1, N_ev / 4.0)
    Hf_pos, Lamf_pos, _, _, _ = _forward_positron_cuda(pos_mod, d_fit["H"], pos_stats, device)
    Hv_pos, Lamv_pos, _, _, _ = _forward_positron_cuda(pos_mod, d_val["H"], pos_stats, device)
    rp = d_ev["pert_visit"]
    dy_pos = np.array(
        [0.0 if abst_e[i] else float(np.dot(Lame_pos[i, rp[i]], d_ev["pert_dh"][i])) for i in range(N_ev)],
        dtype=np.float64,
    )
    preds["POSITRON_bidir_obs"] = _finish_head(
        "POSITRON_bidir_obs", Hf_pos, Hv_pos, He_pos, He_pos, budget.positron_bottleneck * 2.0, float(budget.positron_bottleneck),
        use_dual=True, lam_f=Lamf_pos, lam_v=Lamv_pos, lam_e=Lame_pos, abst_e=abst_e, dy_override=dy_pos,
    )
    train_s["POSITRON_bidir_obs"] = ts
    params["POSITRON_bidir_obs"] = _count_params(pos_mod)
    peak_vram["POSITRON_bidir_obs"] = round(pk_pos, 2)
    extras["positron_support_diagnostics"] = {
        "tau_mahal": round(float(pos_stats["tau_mahal"]), 4),
        "tau_gram": round(float(pos_stats["tau_gram"]), 4),
        "by_regime_dev": {
            reg: {
                "d2_mean": round(float(np.mean(d2_ev[d_ev["regime"] == reg])), 4),
                "d2_median": round(float(np.median(d2_ev[d_ev["regime"] == reg])), 4),
                "g_fwd_mean": round(float(np.mean(g_fwd_ev[d_ev["regime"] == reg])), 4),
                "abst_rate": round(float(np.mean(abst_e[d_ev["regime"] == reg])), 4),
            }
            for reg in REGIMES
        },
    }

    # 4. CTRL_static_only (RTX 3050 CUDA)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
    st_mod, st_mu, st_sc, ts, st_rn = _train_bae_cuda(d_fit["H"], budget.bae_bottleneck, device=device, seed=seed + 3, tile_last=True)
    pk_st = float(torch.cuda.max_memory_allocated() / 1048576.0) if device.type == "cuda" else 0.0
    t0 = time.perf_counter()
    He_st = _decode_bae_cuda(st_mod, d_ev["H"], st_mu, st_sc, st_rn, device, tile_last=True)
    Hep_st = _decode_bae_cuda(st_mod, d_ev["H_pert"], st_mu, st_sc, st_rn, device, tile_last=True)
    eval_ms["CTRL_static_only"] = (time.perf_counter() - t0) * 1000.0 / max(1, N_ev / 4.0)
    Hf_st = _decode_bae_cuda(st_mod, d_fit["H"], st_mu, st_sc, st_rn, device, tile_last=True)
    Hv_st = _decode_bae_cuda(st_mod, d_val["H"], st_mu, st_sc, st_rn, device, tile_last=True)
    preds["CTRL_static_only"] = _finish_head("CTRL_static_only", Hf_st, Hv_st, He_st, Hep_st, budget.bae_bottleneck * 2.0, float(budget.bae_bottleneck))
    train_s["CTRL_static_only"] = ts
    params["CTRL_static_only"] = _count_params(st_mod)
    peak_vram["CTRL_static_only"] = round(pk_st, 2)

    # 5. CTRL_shuffled_visit (RTX 3050 CUDA, BPD SUB-06 refit sham)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
    sh_mod, sh_mu, sh_sc, ts, sh_rn = _train_bae_cuda(d_fit["H"], budget.bae_bottleneck, device=device, seed=seed + 4, perm=SHUFFLED_VISIT_PERM)
    pk_sh = float(torch.cuda.max_memory_allocated() / 1048576.0) if device.type == "cuda" else 0.0
    t0 = time.perf_counter()
    He_sh = _decode_bae_cuda(sh_mod, d_ev["H"], sh_mu, sh_sc, sh_rn, device, perm=SHUFFLED_VISIT_PERM)
    Hep_sh = _decode_bae_cuda(sh_mod, d_ev["H_pert"], sh_mu, sh_sc, sh_rn, device, perm=SHUFFLED_VISIT_PERM)
    eval_ms["CTRL_shuffled_visit"] = (time.perf_counter() - t0) * 1000.0 / max(1, N_ev / 4.0)
    Hf_sh = _decode_bae_cuda(sh_mod, d_fit["H"], sh_mu, sh_sc, sh_rn, device, perm=SHUFFLED_VISIT_PERM)
    Hv_sh = _decode_bae_cuda(sh_mod, d_val["H"], sh_mu, sh_sc, sh_rn, device, perm=SHUFFLED_VISIT_PERM)
    preds["CTRL_shuffled_visit"] = _finish_head("CTRL_shuffled_visit", Hf_sh, Hv_sh, He_sh, Hep_sh, budget.bae_bottleneck * 2.0, float(budget.bae_bottleneck))
    train_s["CTRL_shuffled_visit"] = ts
    params["CTRL_shuffled_visit"] = _count_params(sh_mod)
    peak_vram["CTRL_shuffled_visit"] = round(pk_sh, 2)

    # 6. CTRL_output_confidence (zero activations)
    t0 = time.perf_counter()
    Xf_c = np.column_stack([d_fit["term_margin"], d_fit["term_prob"], d_fit["term_entropy"]])
    Xv_c = np.column_stack([d_val["term_margin"], d_val["term_prob"], d_val["term_entropy"]])
    Xe_c = np.column_stack([d_ev["term_margin"], d_ev["term_prob"], d_ev["term_entropy"]])
    cal_c = BinaryPlattCalibrator(l2=0.1).fit(Xf_c, d_fit["is_correct"])
    clf_c = _select_best_logreg(Xf_c, d_fit["trans_label"], Xv_c, d_val["trans_label"])
    train_s["CTRL_output_confidence"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    tp_c = clf_c.predict_proba(Xe_c)
    pc_c = cal_c.predict_proba(Xe_c)
    eval_ms["CTRL_output_confidence"] = (time.perf_counter() - t0) * 1000.0 / max(1, N_ev / 4.0)
    preds["CTRL_output_confidence"] = {
        "H_hat": np.zeros_like(d_ev["H"]), "trans_pred": np.argmax(tp_c, axis=1), "trans_probs": tp_c,
        "p_correct": pc_c, "abstain": np.zeros(N_ev, dtype=bool), "dy_pred": np.zeros(N_ev, dtype=np.float64),
        "code_bytes": 12.0, "mean_l0": 0.0,
    }
    params["CTRL_output_confidence"] = 4
    peak_vram["CTRL_output_confidence"] = 0.0

    # 7. CTRL_permuted_intrinsic_sham
    rng_s = np.random.default_rng(seed + 777)
    fi_ev = preds["POSITRON_bidir_obs"]["intrinsic_features"].copy()
    for reg in sorted(set(d_ev["regime"])):
        idx = np.where(d_ev["regime"] == reg)[0]
        if len(idx) > 1:
            fi_ev[idx] = fi_ev[rng_s.permutation(idx)]
    fi_tr = preds["POSITRON_bidir_obs"]["intrinsic_train_features"]
    cal_ps = BinaryPlattCalibrator(l2=0.35).fit(
        np.column_stack([d_fit["term_margin"], d_fit["term_prob"], d_fit["term_entropy"], fi_tr]),
        d_fit["is_correct"],
    )
    pc_ps = cal_ps.predict_proba(np.column_stack([d_ev["term_margin"], d_ev["term_prob"], d_ev["term_entropy"], fi_ev]))
    preds["CTRL_permuted_intrinsic_sham"] = {
        "H_hat": preds["POSITRON_bidir_obs"]["H_hat"],
        "trans_pred": rng_s.permutation(preds["POSITRON_bidir_obs"]["trans_pred"]),
        "trans_probs": preds["POSITRON_bidir_obs"]["trans_probs"],
        "p_correct": pc_ps, "abstain": np.zeros(N_ev, dtype=bool),
        "dy_pred": np.zeros(N_ev, dtype=np.float64),
        "code_bytes": float(budget.positron_bottleneck * 2.0), "mean_l0": float(budget.positron_bottleneck),
    }
    train_s["CTRL_permuted_intrinsic_sham"] = 0.0
    eval_ms["CTRL_permuted_intrinsic_sham"] = eval_ms["POSITRON_bidir_obs"]
    params["CTRL_permuted_intrinsic_sham"] = params["POSITRON_bidir_obs"]
    peak_vram["CTRL_permuted_intrinsic_sham"] = round(pk_pos, 2)

    # Aggregate strictly to independent quad roots (N_dev = 64).
    q_vecs: dict[str, dict[str, np.ndarray]] = {}
    scorecard: dict[str, Any] = {}
    qids_ref: list[str] = []
    for m in REAL_METHODS:
        pr = preds[m]
        r_p = np.array([reconstruction_r2(d_ev["H"][i], pr["H_hat"][i]) for i in range(N_ev)], dtype=np.float64)
        c_p = np.array([causal_fidelity_score(np.array([d_ev["dy_true"][i]]), np.array([pr["dy_pred"][i]])) for i in range(N_ev)], dtype=np.float64)
        ab_p = pr["abstain"].astype(np.float64)
        sm_p = np.where(pr["abstain"], 0.0, (pr["trans_pred"] == d_ev["trans_label"]).astype(np.float64))
        br_p = (np.clip(pr["p_correct"], 0.0, 1.0) - d_ev["is_correct"].astype(np.float64)) ** 2
        sgn_p = np.where(pr["abstain"], 0.0, (np.sign(pr["dy_pred"]) == np.sign(d_ev["dy_true"])).astype(np.float64))

        qids_ref, r_q = _aggregate_play_to_quad_roots(r_p, d_ev)
        _, c_q = _aggregate_play_to_quad_roots(c_p, d_ev)
        _, sm_q = _aggregate_play_to_quad_roots(sm_p, d_ev)
        _, ab_q = _aggregate_play_to_quad_roots(ab_p, d_ev)
        _, omb_q = _aggregate_play_to_quad_roots(1.0 - br_p, d_ev)
        _, sgn_q = _aggregate_play_to_quad_roots(sgn_p, d_ev)

        q_vecs[m] = {
            "recon_r2": r_q, "sem_val": sm_q, "causal_f_delta": c_q,
            "abstain": ab_q, "one_minus_brier": omb_q, "causal_sign_acc": sgn_q,
        }
        obs_q = _quad_bool_mask(qids_ref, d_ev)
        unobs_q = ~obs_q
        dy_t = d_ev["dy_true"][obs_ev]
        dy_o = pr["dy_pred"][obs_ev]
        den = float(np.linalg.norm(dy_t) * np.linalg.norm(dy_o))
        dy_cos = float(np.dot(dy_t, dy_o) / den) if den > 1e-12 else 0.0
        dy_global_r2 = float(1.0 - np.sum((dy_t - dy_o) ** 2) / (np.sum(dy_t ** 2) + 1e-12))
        cal_all = mam02_frontier.compute_ece_and_brier(d_ev["is_correct"], pr["p_correct"])
        cal_obs = mam02_frontier.compute_ece_and_brier(d_ev["is_correct"][obs_ev], pr["p_correct"][obs_ev])
        sel = selective_risk_curve(d_ev["is_correct"].astype(np.float64), pr["p_correct"], pr["abstain"])

        obs_sem = float(np.mean(sm_q[obs_q]))
        obs_c = float(np.mean(c_q[obs_q]))
        if m == "CTRL_permuted_intrinsic_sham":
            fstatus = "SHAM_TRAP_CONTROL"
        elif obs_sem >= FLOOR_MIN_SEM_VAL and obs_c >= FLOOR_MIN_CAUSAL and eval_ms[m] <= FLOOR_MAX_COST_MS:
            fstatus = "FEASIBLE_PASS_FLOORS"
        else:
            fstatus = "INFEASIBLE_NON_COMPENSATORY"

        scorecard[m] = {
            "n_quads_pooled": int(len(qids_ref)),
            "n_quads_observable": int(np.sum(obs_q)),
            "pooled": {
                "recon_r2": round(float(np.mean(r_q)), 5),
                "sem_val": round(float(np.mean(sm_q)), 5),
                "causal_f_delta": round(float(np.mean(c_q)), 5),
                "causal_sign_acc": round(float(np.mean(sgn_q)), 5),
                "abstain_rate": round(float(np.mean(ab_q)), 5),
                "brier": round(cal_all["brier"], 5),
                "ece": round(cal_all["ece"], 5),
                "selective_risk": sel,
            },
            "observable_support": {
                "recon_r2": round(float(np.mean(r_q[obs_q])), 5),
                "sem_val": round(obs_sem, 5),
                "causal_f_delta": round(obs_c, 5),
                "causal_f_delta_global_unclamped": round(dy_global_r2, 5),
                "causal_cos": round(dy_cos, 5),
                "causal_sign_acc": round(float(np.mean(sgn_q[obs_q])), 5),
                "abstain_rate": round(float(np.mean(ab_q[obs_q])), 5),
                "brier": round(cal_obs["brier"], 5),
                "ece": round(cal_obs["ece"], 5),
                "floor_status": fstatus,
            },
            "unobservable_b4": {
                "abstention_rate": round(float(np.mean(ab_q[unobs_q])), 5) if np.any(unobs_q) else None,
                "false_accept_rate": round(float(1.0 - np.mean(ab_q[unobs_q])), 5) if np.any(unobs_q) else None,
            },
            "hardware_cost": {
                "core_params": int(params[m]),
                "code_bytes": round(float(pr["code_bytes"]), 2),
                "mean_l0": round(float(pr["mean_l0"]), 3),
                "train_seconds_3050": round(float(train_s[m]), 4),
                "eval_ms_per_quad_3050": round(float(eval_ms[m]), 4),
                "peak_vram_mib_3050": peak_vram[m],
            },
        }

    # Backward observability diagnostics on train (VJP) + readout-blind forward proxy on dev.
    bo_by_regime: dict[str, Any] = {}
    for reg in REGIMES:
        mr = (d_fit["regime"] == reg)
        lp = np.array([float(np.dot(d_fit["vjp_costates"][i, d_fit["pert_visit"][i]], d_fit["pert_dh"][i])) for i in np.where(mr)[0]], dtype=np.float64)
        dy_r = d_fit["dy_true"][mr]
        den_r = float(np.linalg.norm(dy_r) * np.linalg.norm(lp))
        vcos_r = float(np.dot(dy_r, lp) / den_r) if den_r > 1e-12 else 0.0
        bo_by_regime[reg] = {
            "train_mean_vjp_norm": round(float(np.mean(np.linalg.norm(d_fit["vjp_costates"][mr], axis=2))), 4),
            "train_vjp_vs_pert_cos": round(vcos_r, 5),
            "dev_mean_g_obs_fwd": round(float(np.mean(g_fwd_ev[d_ev["regime"] == reg])), 4),
            "dev_positron_abst_rate": round(float(np.mean(preds["POSITRON_bidir_obs"]["abstain"][d_ev["regime"] == reg])), 4),
        }

    # Real model behavioral baselines on dev.
    b_unobs = ~obs_ev
    behavior = {
        "dev_active_vs_void_acc_b1_b3": round(float(np.mean(d_ev["av_correct"][obs_ev])), 5),
        "dev_3class_acc_b1_b3": round(float(np.mean(d_ev["is_correct"][obs_ev])), 5),
        "dev_full_vocab_greedy_acc_b1_b3": round(float(np.mean(d_ev["greedy_exact"][obs_ev])), 5),
        "dev_b4_unknown_rate": round(float(np.mean(d_ev["gt_idx"][b_unobs] == np.argmax(d_ev["logits_ans"][b_unobs], axis=1))), 5),
        "dev_m_snr_b1_b3": {k: round(v, 5) for k, v in _compute_real_m_snr(d_ev, observable_only=True).items()},
        "dev_transition_class_counts": {str(c): int(np.sum(d_ev["trans_label"][obs_ev] == c)) for c in range(4)},
    }

    return {
        "qids": qids_ref,
        "obs_q": _quad_bool_mask(qids_ref, d_ev),
        "q_vecs": q_vecs,
        "scorecard": scorecard,
        "behavior": behavior,
        "backward_observability_by_regime": bo_by_regime,
        "extras": extras,
        "eval_ms": eval_ms,
        "sae_dissociation_b1_b3": {
            "recon_minus_causal_mean": round(float(np.mean(q_vecs["SAE_static_recon"]["recon_r2"][_quad_bool_mask(qids_ref, d_ev)] - q_vecs["SAE_static_recon"]["causal_f_delta"][_quad_bool_mask(qids_ref, d_ev)])), 5),
            "frac_gt_0p25": round(float(np.mean((q_vecs["SAE_static_recon"]["recon_r2"][_quad_bool_mask(qids_ref, d_ev)] - q_vecs["SAE_static_recon"]["causal_f_delta"][_quad_bool_mask(qids_ref, d_ev)]) > FLOOR_DISSOCIATION_GAP)), 5),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="BAE-02 real-activation observer tournament on RTX 3050 CUDA.")
    ap.add_argument("--fixtures-root", type=Path, required=True)
    ap.add_argument("--extraction-summary", type=Path, default=BAE02_DIR / "receipts" / "real_tournament" / "full_extraction_summary.json")
    ap.add_argument("--out", type=Path, default=OUT_RECEIPT_DEFAULT)
    ap.add_argument("--seed", type=int, default=1101)
    ap.add_argument("--cpu-observers", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    blob_sha1 = verify_preflight_blob_sha1()
    device = torch.device("cpu" if (args.cpu_observers or not torch.cuda.is_available()) else "cuda")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    budget = choose_matched_budget(state_dim=1024, n_visits=4, rank_unit=16)
    arm_order = ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord")

    scorecards: dict[str, Any] = {}
    behaviors: dict[str, Any] = {}
    bo_tables: dict[str, Any] = {}
    dissoc: dict[str, Any] = {}
    extras: dict[str, Any] = {}
    frontiers: dict[str, Any] = {}
    vecs_by_arch: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    obs_q_by_arch: dict[str, np.ndarray] = {}
    preflight_runs: list[dict[str, Any]] = []
    qids_by_arch: dict[str, list[str]] = {}

    for arm_key in arm_order:
        tr_man, tr_arr, w_ans, ans_ids = _load_arm_split(args.fixtures_root / f"{arm_key}_train")
        dv_man, dv_arr, _, _ = _load_arm_split(args.fixtures_root / f"{arm_key}_dev")
        # Integrity & zero test-time backward pass checks.
        assert tr_man["schedule_fingerprint"] == PINNED_CHECKPOINTS[arm_key].schedule_fingerprint
        assert dv_man["schedule_fingerprint"] == PINNED_CHECKPOINTS[arm_key].schedule_fingerprint
        assert tr_man["all_finite"] and dv_man["all_finite"]
        assert not dv_man["collect_vjp"], f"Leak check failed: dev collect_vjp must be False for {arm_key}"

        d_tr_all = _prepare_play_dict(tr_man, tr_arr, w_ans, ans_ids)
        d_ev = _prepare_play_dict(dv_man, dv_arr, w_ans, ans_ids)
        fit_mask = d_tr_all["root_idx"] < 64
        val_mask = d_tr_all["root_idx"] >= 64
        d_fit = _subset_dict(d_tr_all, fit_mask)
        d_val = _subset_dict(d_tr_all, val_mask)

        print(f"=== Training matched observers for {arm_key} on {gpu_name} (fit={len(d_fit['H'])}, val={len(d_val['H'])}, dev={len(d_ev['H'])}) ===", flush=True)
        res = _eval_arm_tournament(arm_key, d_fit, d_val, d_ev, budget=budget, device=device, seed=args.seed)
        scorecards[arm_key] = res["scorecard"]
        behaviors[arm_key] = res["behavior"]
        bo_tables[arm_key] = res["backward_observability_by_regime"]
        dissoc[arm_key] = res["sae_dissociation_b1_b3"]
        extras[arm_key] = res["extras"]
        vecs_by_arch[arm_key] = res["q_vecs"]
        obs_q_by_arch[arm_key] = res["obs_q"]
        qids_by_arch[arm_key] = res["qids"]

        # MAM-02 3D non-compensatory frontiers (observable B1-B3 & pooled).
        obs_q = res["obs_q"]
        deploy = [m for m in REAL_METHODS if m != "CTRL_permuted_intrinsic_sham"]
        cands_c = {}
        elig_c = []
        disq_c = {}
        for m in deploy:
            rv = res["q_vecs"][m]["recon_r2"][obs_q]
            sv = res["q_vecs"][m]["sem_val"][obs_q]
            cv = res["q_vecs"][m]["causal_f_delta"][obs_q]
            cms = float(res["eval_ms"][m])
            feas = bool(np.mean(sv) >= FLOOR_MIN_SEM_VAL and np.mean(cv) >= FLOOR_MIN_CAUSAL and cms <= FLOOR_MAX_COST_MS)
            if feas: elig_c.append(m)
            else: disq_c[m] = "INFEASIBLE_NON_COMPENSATORY"
            cands_c[m] = {"per_root_F": np.column_stack([rv, cv, np.full_like(rv, -cms)]).tolist(), "feasible": feas}
        nbr = {m: [o for o in elig_c if o != m] for m in elig_c}
        fr_c = mam02_frontier.analyze_mam02_frontier(cands_c, nbr, coord_names=("recon_r2", "causal_f_delta", "neg_cost_ms"), alpha=0.05, seed=20261226)
        frontiers[arm_key] = {
            "observable_causal_eligible": elig_c,
            "observable_causal_disqualified": disq_c,
            "observable_causal_point_frontier": fr_c["point_global_frontier"],
            "observable_causal_certified_frontier": fr_c["certified_global_frontier"],
        }

        # Unmodified evalmath_preflight.py strict CLI parity on root-level contrasts.
        sham_c = (res["q_vecs"]["CTRL_shuffled_visit"]["causal_f_delta"] - res["q_vecs"]["CTRL_static_only"]["causal_f_delta"]).tolist()
        for label, m1, m2, met in (
            (f"{arm_key}__positron_vs_sae_causal", "POSITRON_bidir_obs", "SAE_static_recon", "causal_f_delta"),
            (f"{arm_key}__bae_vs_sae_causal", "BAE_transition_obs", "SAE_static_recon", "causal_f_delta"),
            (f"{arm_key}__positron_vs_bae_causal_sign", "POSITRON_bidir_obs", "BAE_transition_obs", "causal_sign_acc"),
        ):
            td = (res["q_vecs"][m1][met] - res["q_vecs"][m2][met]).tolist()
            preflight_runs.append(run_evalmath_preflight_parity(label, res["qids"], td, sham_c, planned_comparisons=5, confirm_units_planned=64))

    # Observer x Architecture interaction table (explicitly confound-tagged!).
    interactions: list[dict[str, Any]] = []
    raw_p: list[float] = []
    method_pairs = (
        ("BAE_transition_obs", "SAE_static_recon"),
        ("POSITRON_bidir_obs", "SAE_static_recon"),
        ("POSITRON_bidir_obs", "BAE_transition_obs"),
        ("BAE_transition_obs", "CTRL_shuffled_visit"),
        ("POSITRON_bidir_obs", "CTRL_shuffled_visit"),
    )
    for a_hi, a_lo in (("30m_q2_ord", "30m_q1_ord"), ("30m_q1_ord", "stock_qwen08b"), ("30m_q2_ord", "stock_qwen08b")):
        conf = COMPARISON_CONFOUND_MATRIX[f"{a_hi}_vs_{a_lo}"]
        mask = obs_q_by_arch[a_hi] & obs_q_by_arch[a_lo]
        assert qids_by_arch[a_hi] == qids_by_arch[a_lo]
        for m1, m2 in method_pairs:
            for met in ("recon_r2", "sem_val", "causal_f_delta", "causal_sign_acc", "one_minus_brier"):
                d_hi = vecs_by_arch[a_hi][m1][met][mask] - vecs_by_arch[a_hi][m2][met][mask]
                d_lo = vecs_by_arch[a_lo][m1][met][mask] - vecs_by_arch[a_lo][m2][met][mask]
                cid = f"({m1}-{m2})_x_({a_hi}-{a_lo})__{met}"
                st = eval_stats.summarize_paired_contrast(cid, d_hi.tolist(), d_lo.tolist(), seed=20261226)
                ci_lo, ci_hi = st["bootstrap_95_ci"]
                interactions.append({
                    "contrast_id": cid,
                    "arch_hi": a_hi,
                    "arch_lo": a_lo,
                    "method_1": m1,
                    "method_2": m2,
                    "metric": met,
                    "subset": "observable_B1_B3_quad_roots",
                    "n_roots": int(np.sum(mask)),
                    "confound_status": conf,
                    "delta_arch_hi": round(float(np.mean(d_hi)), 5),
                    "delta_arch_lo": round(float(np.mean(d_lo)), 5),
                    "interaction_mean": round(float(st["mean_diff"]), 5),
                    "ci95_low": round(float(ci_lo), 5),
                    "ci95_high": round(float(ci_hi), 5),
                    "excludes_zero": bool((ci_lo > 1e-12) or (ci_hi < -1e-12)),
                    "wins": int(st["wins"]),
                    "ties": int(st["ties"]),
                    "losses": int(st["losses"]),
                    "sign_p_two_sided": float(st["two_sided_sign_p"]),
                })
                raw_p.append(float(st["two_sided_sign_p"]))
    for row, hp in zip(interactions, eval_stats.holm_bonferroni(raw_p)):
        row["holm_p_two_sided"] = round(float(hp), 6)
    # Also compute a separate Holm family strictly on the unconfounded 30m_q2_ord vs 30m_q1_ord contrasts (25 tests).
    primary_idx = [i for i, r in enumerate(interactions) if r["confound_status"] == "UNCONFOUNDED_MATCHED_30M_POST_TRAINING"]
    primary_hp = eval_stats.holm_bonferroni([interactions[i]["sign_p_two_sided"] for i in primary_idx])
    for i, hp in zip(primary_idx, primary_hp):
        interactions[i]["holm_p_primary_q2_vs_q1"] = round(float(hp), 6)

    # Include sanitized extraction metadata if present and cross-verify exact SHA-256 pins.
    ext_meta = json.loads(args.extraction_summary.read_text(encoding="utf-8")) if args.extraction_summary.is_file() else None
    if ext_meta is not None:
        assert ext_meta.get("base_weight_updates", -1) == 0
        for arm_key in arm_order:
            am = ext_meta["arms"][arm_key]
            exp_sha = PINNED_CHECKPOINTS[arm_key].weights_sha256
            assert am["weights_sha256_before"] == exp_sha and am["weights_sha256_after"] == exp_sha, (
                f"SHA-256 pin mismatch in extraction summary for {arm_key}"
            )

    receipt = {
        "schema_version": "bae02.real_tournament_receipt.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "observer_train_device": str(device),
        "observer_train_gpu_name": gpu_name,
        "seed": int(args.seed),
        "eval_ms_timing_note": (
            "SAE/BAE/CTRL_static_only/CTRL_shuffled_visit decode both H and H_pert (synchronized via .cpu()); "
            "POSITRON_bidir_obs runs a single H forward pass and pairs predicted costates with pert_dh "
            "(zero perturbed forward pass, zero test-time backward pass)."
        ),
        "base_weight_updates": 0,
        "holdout_manifest_sealed": True,
        "confirmation_authorized": False,
        "evalmath_preflight_blob_sha1": blob_sha1,
        "total_observer_tournament_wall_s": round(time.perf_counter() - t_start, 3),
        "comparison_confound_matrix": COMPARISON_CONFOUND_MATRIX,
        "observer_budget_1024d": {
            "state_dim": budget.state_dim, "n_visits": budget.n_visits, "rank_unit": budget.rank_unit,
            "sae_atoms": budget.sae_atoms, "bae_bottleneck": budget.bae_bottleneck, "positron_bottleneck": budget.positron_bottleneck,
            "sae_core_params": budget.sae_core_params, "bae_core_params": budget.bae_core_params, "positron_core_params": budget.positron_core_params,
            "max_relative_param_delta": budget.max_relative_param_delta,
        },
        "extraction_summary_ref": ext_meta,
        "frozen_model_behavior_dev": behaviors,
        "backward_observability_by_regime": bo_tables,
        "sae_dissociation_b1_b3": dissoc,
        "observer_extras": extras,
        "scorecards": scorecards,
        "mam02_frontiers": frontiers,
        "observer_x_architecture_interactions": interactions,
        "evalmath_preflight_runs": preflight_runs,
        "all_cli_parity_passed": all(r["cli_subprocess_parity"] for r in preflight_runs),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote REAL tournament receipt -> {args.out.name} ({receipt['total_observer_tournament_wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
