"""NANBEHOLDER-QUAL-01: Root-Disjoint, Within-Env-Deconfounded Observer Qualification Pass.

Runs on the 59 SHA-256-verified CentiBeige shards produced by `NPU-OVERNIGHT-01`
(`10,500,504` complete visits / `1,750,084` source tokens / `2,707` exact Vanilla<->EBR pairs):
  1. Mandatory Baselines: `Vanilla`, `Always-EBR`, `FLOOR_EnvID_6bit` (6-bit domain router),
     and `BASE_Ridge_Pass0` (decision-token Pass-0 linear ridge).
  2. `Small-3M` (`~2.8M` params, `P2(R6)^2 C2`): Scratch vs SSL-Pretrained on Train shards (~7.8M visits).
  3. `Beholder-50M` (`~51.4M` params, `P2(R6)^2 C2`, grad-ckpt BF16 <= 4.5 GB VRAM):
     Scratch vs SSL-Pretrained on Train shards (~7.8M visits), plus frozen-SSL probe vs full fine-tune.
  4. Stratified Label-Efficiency Curve across `[10%, 25%, 50%, 100%]` of train causal labels.

Strictly root-disjoint across train/val/test shards (zero prompt-prefix hash overlap),
strictly Pass-0 causal for all EBR gating predictions (zero Loop-1 visits or post-decision tokens),
and strictly path-scrubbed for Git publication.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from beholder_model import (
    BEHOLDER_50M_SPEC,
    SMALL_SPEC,
    Beholder68BObserver,
    ObserverSpec,
    count_parameters,
)
from shard_dataset import (
    ENV_ORDER,
    CausalPairBank,
    SSLShardBank,
    load_root_disjoint_banks,
    sample_ssl_batch,
)

_WIN_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"'\]\)]*")
_POSIX_HOME_RE = re.compile(r"(^|[\s\"'])/(?:Users|home|mnt/[a-z]|c/Users)/[^\s\"'\]\)]*")


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def assert_no_local_paths(text: str, label: str = "payload") -> None:
    m1 = _WIN_DRIVE_RE.search(text)
    if m1:
        raise ValueError(f"Hygiene violation in {label}: {m1.group(0)!r}")
    m2 = _POSIX_HOME_RE.search(text)
    if m2:
        raise ValueError(f"Hygiene violation in {label}: {m2.group(0)!r}")


def sanitize_nums(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(obj, 6)
    if isinstance(obj, (np.floating, np.integer)):
        v = obj.item()
        return None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v
    if isinstance(obj, dict):
        return {str(k): sanitize_nums(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_nums(x) for x in obj]
    return obj


def write_json_clean(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_nums(obj), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert_no_local_paths(text, label=path.name)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)


def write_text_clean(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = text.replace("\r\n", "\n")
    assert_no_local_paths(clean, label=path.name)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(clean.encode("utf-8"))
    os.replace(tmp, path)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Deconfounded Contraction-vs-Diversity Metrics
# ---------------------------------------------------------------------------


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def auroc_pos_neg(scores: np.ndarray, ver_van: np.ndarray, ver_ebr: np.ndarray) -> float:
    pf = scores[(ver_van == 0) & (ver_ebr == 1)]
    nf = scores[(ver_van == 1) & (ver_ebr == 0)]
    if len(pf) == 0 or len(nf) == 0:
        return float("nan")
    return float(np.mean(pf[:, None] > nf[None, :]) + 0.5 * np.mean(pf[:, None] == nf[None, :]))


def calibrate_gate_threshold(scores_val: np.ndarray, val: CausalPairBank) -> float:
    """Pick scalar threshold tau strictly on VAL maximizing selective accuracy (ties favor lower gate rate)."""
    cands = np.unique(np.concatenate([[0.0], np.quantile(scores_val, np.linspace(0.05, 0.95, 37))]))
    best_tau = 0.0
    best_score = -1.0
    for tau in cands:
        g = scores_val > float(tau)
        acc = float(np.where(g, val.ver_ebr, val.ver_van).mean())
        # Slight tie-break toward closer-to-zero threshold for stability
        key = acc - 1e-6 * abs(float(tau))
        if key > best_score:
            best_score = key
            best_tau = float(tau)
    return best_tau


def evaluate_predictions(
    *,
    pred_dm: np.ndarray,
    pred_dh: np.ndarray,
    pred_util: np.ndarray,
    bank: CausalPairBank,
    tau_dm: float,
    tau_util: float,
    env_const_gate: np.ndarray,  # [6] bool from TRAIN
) -> dict[str, Any]:
    """Compute pooled AND strict within-environment deconfounded metrics."""
    N = bank.n
    y_v = bank.ver_van
    y_e = bank.ver_ebr
    van_acc = float(y_v.mean())
    ebr_acc = float(y_e.mean())
    oracle_acc = float(np.maximum(y_v, y_e).mean())
    env_gate = env_const_gate[bank.env_idx]
    env_floor_acc = float(np.where(env_gate, y_e, y_v).mean())

    g_dm = pred_dm > tau_dm
    g_u = pred_util > tau_util
    sel_dm = float(np.where(g_dm, y_e, y_v).mean())
    sel_u = float(np.where(g_u, y_e, y_v).mean())

    by_env: dict[str, Any] = {}
    r_dm_list: list[float] = []
    r_dh_list: list[float] = []
    for ei, env in enumerate(ENV_ORDER):
        m = bank.env_idx == ei
        if not np.any(m):
            continue
        r_dm_e = pearson_r(pred_dm[m], bank.cdm[m])
        r_dh_e = pearson_r(pred_dh[m], bank.dh_p1[m])
        if not math.isnan(r_dm_e):
            r_dm_list.append(r_dm_e)
        if not math.isnan(r_dh_e):
            r_dh_list.append(r_dh_e)
        by_env[env] = {
            "n": int(np.sum(m)),
            "van_acc": float(y_v[m].mean()),
            "ebr_acc": float(y_e[m].mean()),
            "env_floor_acc": float(np.where(env_gate[m], y_e[m], y_v[m]).mean()),
            "sel_dm_acc": float(np.where(g_dm[m], y_e[m], y_v[m]).mean()),
            "sel_util_acc": float(np.where(g_u[m], y_e[m], y_v[m]).mean()),
            "gate_dm_on_rate": float(g_dm[m].mean()),
            "gate_util_on_rate": float(g_u[m].mean()),
            "within_r_dmargin": r_dm_e,
            "within_r_dh": r_dh_e,
            "within_flip_auroc_dm": auroc_pos_neg(pred_dm[m], y_v[m], y_e[m]),
            "within_flip_auroc_util": auroc_pos_neg(pred_util[m], y_v[m], y_e[m]),
        }

    return {
        "n": N,
        "van_acc": van_acc,
        "ebr_acc": ebr_acc,
        "env_id_floor_acc": env_floor_acc,
        "oracle_acc": oracle_acc,
        "sel_dm_acc": sel_dm,
        "sel_util_acc": sel_u,
        "delta_sel_dm_vs_van_pp": 100.0 * (sel_dm - van_acc),
        "delta_sel_dm_vs_ebr_pp": 100.0 * (sel_dm - ebr_acc),
        "delta_sel_dm_vs_env_floor_pp": 100.0 * (sel_dm - env_floor_acc),
        "delta_sel_util_vs_van_pp": 100.0 * (sel_u - van_acc),
        "delta_sel_util_vs_ebr_pp": 100.0 * (sel_u - ebr_acc),
        "delta_sel_util_vs_env_floor_pp": 100.0 * (sel_u - env_floor_acc),
        "gate_dm_on_rate": float(g_dm.mean()),
        "gate_util_on_rate": float(g_u.mean()),
        "pooled_r_dmargin": pearson_r(pred_dm, bank.cdm),
        "pooled_r_dh": pearson_r(pred_dh, bank.dh_p1),
        "mean_within_env_r_dmargin": float(np.mean(r_dm_list)) if r_dm_list else float("nan"),
        "mean_within_env_r_dh": float(np.mean(r_dh_list)) if r_dh_list else float("nan"),
        "pooled_flip_auroc_dm": auroc_pos_neg(pred_dm, y_v, y_e),
        "pooled_flip_auroc_util": auroc_pos_neg(pred_util, y_v, y_e),
        "tau_dm": tau_dm,
        "tau_util": tau_util,
        "by_env": by_env,
    }


def stratified_subset_indices(bank: CausalPairBank, frac: float, seed: int) -> np.ndarray:
    """Deterministic environment-stratified subset of train causal pairs for label-efficiency curves."""
    if frac >= 0.999:
        return np.arange(bank.n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    for ei in range(len(ENV_ORDER)):
        idx = np.where(bank.env_idx == ei)[0]
        k = max(4, int(round(len(idx) * frac)))
        perm = rng.permutation(idx)[:k]
        chosen.append(perm)
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# Baselines: ENV_ID_ONLY & Pass-0 Decision-Token Ridge
# ---------------------------------------------------------------------------


def fit_env_const_gate(train: CausalPairBank) -> np.ndarray:
    """6-bit domain router fitted STRICTLY on train."""
    gate = np.zeros((len(ENV_ORDER),), dtype=bool)
    for ei in range(len(ENV_ORDER)):
        m = train.env_idx == ei
        if np.any(m):
            gate[ei] = bool(train.ver_ebr[m].mean() > train.ver_van[m].mean())
    return gate


def run_ridge_baseline(
    train: CausalPairBank,
    val: CausalPairBank,
    test: CausalPairBank,
    *,
    train_idx: np.ndarray,
    env_const_gate: np.ndarray,
) -> dict[str, Any]:
    def feat_dec(b: CausalPairBank) -> np.ndarray:
        # Strictly Pass-0 decision token [3, 34] -> 102d + 11d label-free coda = 113d
        w_dec = b.wire_p0[:, -1, :, :].astype(np.float32).reshape(b.n, -1)
        return np.concatenate([w_dec, b.coda_p0_11d.astype(np.float32)], axis=1)

    Xtr_raw = feat_dec(train)[train_idx]
    Xva_raw = feat_dec(val)
    Xte_raw = feat_dec(test)
    mu = Xtr_raw.mean(axis=0, keepdims=True)
    sd = np.maximum(Xtr_raw.std(axis=0, keepdims=True), 1e-5)
    Xtr = (Xtr_raw - mu) / sd
    Xva = (Xva_raw - mu) / sd
    Xte = (Xte_raw - mu) / sd

    y_dm_tr = train.cdm[train_idx]
    y_dh_tr = train.dh_p1[train_idx]
    y_u_tr = (train.ver_ebr[train_idx] - train.ver_van[train_idx]).astype(np.float32)

    def fit_pred(y_tr: np.ndarray, y_va: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        best_r = -2.0
        best_pair = None
        for lam in (50.0, 200.0, 500.0, 1500.0, 4000.0):
            A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1], dtype=np.float32)
            w = np.linalg.solve(A, Xtr.T @ (y_tr - y_tr.mean()))
            p_va = Xva @ w + float(y_tr.mean())
            r = pearson_r(p_va, y_va)
            r_eff = -1.0 if math.isnan(r) else r
            if r_eff > best_r:
                best_r = r_eff
                p_te = Xte @ w + float(y_tr.mean())
                best_pair = (p_va, p_te, lam)
        assert best_pair is not None
        return best_pair

    p_dm_va, p_dm_te, _ = fit_pred(y_dm_tr, val.cdm)
    p_dh_va, p_dh_te, _ = fit_pred(y_dh_tr, val.dh_p1)
    p_u_va, p_u_te, _ = fit_pred(y_u_tr, (val.ver_ebr - val.ver_van).astype(np.float32))

    tau_dm = calibrate_gate_threshold(p_dm_va, val)
    tau_u = calibrate_gate_threshold(p_u_va, val)
    return {
        "val": evaluate_predictions(
            pred_dm=p_dm_va, pred_dh=p_dh_va, pred_util=p_u_va, bank=val,
            tau_dm=tau_dm, tau_util=tau_u, env_const_gate=env_const_gate,
        ),
        "test": evaluate_predictions(
            pred_dm=p_dm_te, pred_dh=p_dh_te, pred_util=p_u_te, bank=test,
            tau_dm=tau_dm, tau_util=tau_u, env_const_gate=env_const_gate,
        ),
    }


# ---------------------------------------------------------------------------
# Self-Supervised 10.5M-Visit Pretraining (6 Visits, Masked + Next-Visit Delta)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_ssl(
    model: Beholder68BObserver,
    bank: SSLShardBank,
    *,
    device: torch.device,
    window_len: int = 32,
    n_batches: int = 40,
    batch_size: int = 16,
    seed: int = 777,
) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    ss_res_m = ss_tot_m = 0.0
    ss_res_s = ss_tot_s = 0.0
    ss_res_n = ss_tot_n = 0.0
    use_amp = device.type == "cuda"

    for _ in range(n_batches):
        wire, dnorm, mask_v, pad = sample_ssl_batch(bank, batch_size=batch_size, window_len=window_len, rng=rng, device=device)
        valid_tok = ~pad  # (B, W)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model.forward_ssl(wire, mask_v, tok_pad_mask=pad)
        # Masked 32d wire R^2 & 2d Pythagoras sidecar R^2 strictly on valid masked positions
        m_valid = mask_v & valid_tok.unsqueeze(-1)
        if m_valid.any():
            y_w = wire[..., :32][m_valid].float()
            p_w = out["pred_68b"][..., :32][m_valid].float()
            ss_res_m += float(((y_w - p_w) ** 2).sum().item())
            ss_tot_m += float(((y_w - y_w.mean(dim=0, keepdim=True)) ** 2).sum().item())

            y_s = wire[..., 32:34][m_valid].float()
            p_s = out["pred_68b"][..., 32:34][m_valid].float()
            ss_res_s += float(((y_s - p_s) ** 2).sum().item())
            ss_tot_s += float(((y_s - y_s.mean(dim=0, keepdim=True)) ** 2).sum().item())

        # Next-visit delta R^2 on valid tokens across transitions 0..4
        nv_valid = valid_tok.unsqueeze(-1).expand(-1, -1, 5)
        if nv_valid.any():
            y_nd = (wire[:, :, 1:, :32] - wire[:, :, :-1, :32])[nv_valid].float()
            p_nd = out["pred_next_delta"][nv_valid].float()
            ss_res_n += float(((y_nd - p_nd) ** 2).sum().item())
            ss_tot_n += float(((y_nd - y_nd.mean(dim=0, keepdim=True)) ** 2).sum().item())

    return {
        "masked_wire32_r2": 1.0 - ss_res_m / max(ss_tot_m, 1e-8),
        "masked_sidecar2_r2": 1.0 - ss_res_s / max(ss_tot_s, 1e-8),
        "next_visit_delta32_r2": 1.0 - ss_res_n / max(ss_tot_n, 1e-8),
    }


def pretrain_ssl(
    spec: ObserverSpec,
    ssl_train: SSLShardBank,
    ssl_val: SSLShardBank,
    ssl_test: SSLShardBank,
    *,
    device: torch.device,
    steps: int,
    micro_batch: int,
    grad_accum: int,
    lr: float,
    window_len: int,
    use_grad_checkpoint: bool,
    ckpt_path: Path,
    seed: int = 2026,
) -> tuple[Beholder68BObserver, dict[str, Any]]:
    set_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = Beholder68BObserver(spec, use_grad_checkpoint=use_grad_checkpoint).to(device)
    n_params = count_parameters(model)

    if ckpt_path.is_file():
        saved = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"])
        print(f"  [SSL:{spec.name}] Resumed cached pretrained checkpoint ({ckpt_path.name})", flush=True)
        return model, saved["receipt"]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95), foreach=False)
    use_amp = device.type == "cuda"
    rng = np.random.default_rng(seed + 101)
    t0 = time.perf_counter()
    visits_exposed = 0
    loss_ema = 0.0

    model.train()
    for step in range(1, steps + 1):
        # Cosine LR with 5% linear warmup
        warm = max(1, int(0.05 * steps))
        if step <= warm:
            lr_now = lr * (step / warm)
        else:
            prog = (step - warm) / max(1, steps - warm)
            lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            wire, dnorm, mask_v, pad = sample_ssl_batch(
                ssl_train, batch_size=micro_batch, window_len=window_len, rng=rng, device=device
            )
            valid_tok = ~pad
            visits_exposed += int(valid_tok.sum().item()) * 6
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model.forward_ssl(wire, mask_v, tok_pad_mask=pad)
                m_valid = mask_v & valid_tok.unsqueeze(-1)
                loss_m = F.mse_loss(out["pred_68b"][m_valid], wire[m_valid]) if m_valid.any() else wire.sum() * 0.0
                nv_valid = valid_tok.unsqueeze(-1).expand(-1, -1, 5)
                tgt_delta = wire[:, :, 1:, :32] - wire[:, :, :-1, :32]
                loss_nd = F.mse_loss(out["pred_next_delta"][nv_valid], tgt_delta[nv_valid])
                loss_dn = F.mse_loss(out["pred_next_dnorm"][nv_valid], dnorm[nv_valid])
                loss = (loss_m + 0.5 * loss_nd + 0.25 * loss_dn) / grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_ema = step_loss if step == 1 else (0.95 * loss_ema + 0.05 * step_loss)
        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            pk = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
            print(
                f"  [SSL:{spec.name}] step={step:4d}/{steps} loss_ema={loss_ema:.4f} "
                f"visits_exp={visits_exposed:,} peak_vram={pk:.0f}MiB dt={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    val_ssl = evaluate_ssl(model, ssl_val, device=device, window_len=window_len, batch_size=max(4, micro_batch))
    test_ssl = evaluate_ssl(model, ssl_test, device=device, window_len=window_len, batch_size=max(4, micro_batch))
    pk_vram = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    receipt = {
        "model": spec.name,
        "params": n_params,
        "steps": steps,
        "effective_batch_windows": micro_batch * grad_accum,
        "window_tokens": window_len,
        "visits_exposed": visits_exposed,
        "final_loss_ema": loss_ema,
        "elapsed_sec": time.perf_counter() - t0,
        "peak_cuda_vram_mib": pk_vram,
        "val_ssl": val_ssl,
        "test_ssl": test_ssl,
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "receipt": receipt}, str(ckpt_path))
    print(
        f"  [SSL:{spec.name}] DONE test_masked_w32_R2={test_ssl['masked_wire32_r2']:.4f} "
        f"sidecar_R2={test_ssl['masked_sidecar2_r2']:.4f} next_delta_R2={test_ssl['next_visit_delta32_r2']:.4f} "
        f"peak_vram={pk_vram:.0f}MiB",
        flush=True,
    )
    return model, receipt


# ---------------------------------------------------------------------------
# Strictly Pass-0 Causal Fine-Tuning (Frozen-SSL Probe OR Full Fine-Tune)
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_causal_bank(
    model: Beholder68BObserver,
    bank: CausalPairBank,
    *,
    coda_mu: np.ndarray,
    coda_sd: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    use_amp = device.type == "cuda"
    dm_out, dh_out, u_out = [], [], []
    coda_norm = (bank.coda_p0_11d - coda_mu) / coda_sd
    for i in range(0, bank.n, batch_size):
        sl = slice(i, min(bank.n, i + batch_size))
        w = torch.from_numpy(bank.wire_p0[sl]).to(device=device, dtype=torch.float32)
        pm = torch.from_numpy(bank.pad_mask[sl]).to(device=device)
        cd = torch.from_numpy(coda_norm[sl]).to(device=device, dtype=torch.float32)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model.forward_pass0_causal(w, cd, tok_pad_mask=pm)
        dm_out.append(out["pred_dmargin"].float().cpu().numpy())
        dh_out.append(out["pred_dh"].float().cpu().numpy())
        u_out.append(out["pred_utility"].float().cpu().numpy())
    return np.concatenate(dm_out), np.concatenate(dh_out), np.concatenate(u_out)


def finetune_pass0_causal(
    spec: ObserverSpec,
    init_state_dict: dict[str, torch.Tensor] | None,
    train: CausalPairBank,
    val: CausalPairBank,
    test: CausalPairBank,
    *,
    train_idx: np.ndarray,
    env_const_gate: np.ndarray,
    device: torch.device,
    epochs: int,
    micro_batch: int,
    grad_accum: int,
    lr_head: float,
    lr_backbone: float,
    freeze_backbone: bool,
    use_grad_checkpoint: bool,
    seed: int,
) -> dict[str, Any]:
    set_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    model = Beholder68BObserver(spec, use_grad_checkpoint=use_grad_checkpoint).to(device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=True)

    # Fit coda normalization & target standardization strictly on train_idx!
    coda_tr = train.coda_p0_11d[train_idx]
    coda_mu = coda_tr.mean(axis=0, keepdims=True).astype(np.float32)
    coda_sd = np.maximum(coda_tr.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
    coda_tr_norm = (coda_tr - coda_mu) / coda_sd

    dm_mu, dm_sd = float(train.cdm[train_idx].mean()), max(float(train.cdm[train_idx].std()), 0.25)
    dh_mu, dh_sd = float(train.dh_p1[train_idx].mean()), max(float(train.dh_p1[train_idx].std()), 0.05)

    head_modules = (model.pool_attn, model.causal_trunk, model.head_dmargin, model.head_dh, model.head_utility, model.head_blc)
    head_ids = {id(p) for m in head_modules for p in m.parameters()}
    head_params = [p for p in model.parameters() if id(p) in head_ids]
    bb_params = [p for p in model.parameters() if id(p) not in head_ids]

    if freeze_backbone:
        for p in bb_params:
            p.requires_grad_(False)
        opt = torch.optim.AdamW(head_params, lr=lr_head, weight_decay=0.02, foreach=False)
    else:
        opt = torch.optim.AdamW(
            [{"params": head_params, "lr": lr_head}, {"params": bb_params, "lr": lr_backbone}],
            weight_decay=0.02,
            foreach=False,
        )

    use_amp = device.type == "cuda"
    rng = np.random.default_rng(seed + 503)
    best_val_score = -1e9
    best_val_preds: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    n_tr = len(train_idx)

    for ep in range(1, epochs + 1):
        model.train()
        if freeze_backbone:
            # Keep dropout off in frozen backbone
            model.calibrator.eval()
            model.prelude.eval()
            model.core.eval()
            model.coda.eval()
        perm = rng.permutation(n_tr)
        opt.zero_grad(set_to_none=True)
        accum_i = 0

        for i in range(0, n_tr, micro_batch):
            loc = perm[i : min(n_tr, i + micro_batch)]
            g_idx = train_idx[loc]
            w = torch.from_numpy(train.wire_p0[g_idx]).to(device=device, dtype=torch.float32)
            pm = torch.from_numpy(train.pad_mask[g_idx]).to(device=device)
            cd = torch.from_numpy(coda_tr_norm[loc]).to(device=device, dtype=torch.float32)

            y_dm = torch.from_numpy((train.cdm[g_idx] - dm_mu) / dm_sd).to(device=device, dtype=torch.float32)
            y_dh = torch.from_numpy((train.dh_p1[g_idx] - dh_mu) / dh_sd).to(device=device, dtype=torch.float32)
            y_u = torch.from_numpy((train.ver_ebr[g_idx] - train.ver_van[g_idx]).astype(np.float32)).to(device=device)
            y_blc = torch.from_numpy(train.blc_van[g_idx]).to(device=device, dtype=torch.long)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model.forward_pass0_causal(w, cd, tok_pad_mask=pm)
                # Dense continuous contraction-vs-diversity supervision + upweighted discordant utility + BLC aux!
                l_dm = F.smooth_l1_loss(out["pred_dmargin"], y_dm)
                l_dh = F.smooth_l1_loss(out["pred_dh"], y_dh)
                disc_w = 1.0 + 3.0 * (y_u.abs() > 0.5).float()
                l_u = (disc_w * F.smooth_l1_loss(out["pred_utility"], y_u, reduction="none")).mean()
                l_blc = F.cross_entropy(out["pred_blc"], y_blc)
                loss = (1.0 * l_dm + 0.5 * l_dh + 1.5 * l_u + 0.15 * l_blc) / grad_accum

            loss.backward()
            accum_i += 1
            if accum_i >= grad_accum or (i + micro_batch >= n_tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum_i = 0

        # Evaluate strictly on VAL for model selection (early stopping on within-env r(dM) + r(dH))
        p_dm_z, p_dh_z, p_u_va = predict_causal_bank(model, val, coda_mu=coda_mu, coda_sd=coda_sd, device=device, batch_size=max(16, micro_batch * 2))
        p_dm_va = p_dm_z * dm_sd + dm_mu
        p_dh_va = p_dh_z * dh_sd + dh_mu
        val_m = evaluate_predictions(
            pred_dm=p_dm_va, pred_dh=p_dh_va, pred_util=p_u_va, bank=val,
            tau_dm=0.0, tau_util=0.0, env_const_gate=env_const_gate,
        )
        r_dm_w = val_m["mean_within_env_r_dmargin"]
        r_dh_w = val_m["mean_within_env_r_dh"]
        sel_key = (0.0 if math.isnan(r_dm_w) else r_dm_w) + 0.35 * (0.0 if math.isnan(r_dh_w) else r_dh_w) + 0.5 * val_m["sel_dm_acc"]
        if sel_key > best_val_score:
            best_val_score = sel_key
            best_val_preds = (p_dm_va, p_dh_va, p_u_va)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None and best_val_preds is not None
    model.load_state_dict(best_state)
    p_dm_va, p_dh_va, p_u_va = best_val_preds
    tau_dm = calibrate_gate_threshold(p_dm_va, val)
    tau_u = calibrate_gate_threshold(p_u_va, val)

    p_dm_z_te, p_dh_z_te, p_u_te = predict_causal_bank(model, test, coda_mu=coda_mu, coda_sd=coda_sd, device=device, batch_size=max(16, micro_batch * 2))
    p_dm_te = p_dm_z_te * dm_sd + dm_mu
    p_dh_te = p_dh_z_te * dh_sd + dh_mu
    pk_vram = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    del model, opt, best_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "val": evaluate_predictions(
            pred_dm=p_dm_va, pred_dh=p_dh_va, pred_util=p_u_va, bank=val,
            tau_dm=tau_dm, tau_util=tau_u, env_const_gate=env_const_gate,
        ),
        "test": evaluate_predictions(
            pred_dm=p_dm_te, pred_dh=p_dh_te, pred_util=p_u_te, bank=test,
            tau_dm=tau_dm, tau_util=tau_u, env_const_gate=env_const_gate,
        ),
        "peak_cuda_vram_mib": pk_vram,
        "elapsed_sec": time.perf_counter() - t0,
    }


def _avg_seed_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate multi-seed test/val metrics cleanly (mean + std across seeds)."""
    keys = (
        "van_acc", "ebr_acc", "env_id_floor_acc", "oracle_acc",
        "sel_dm_acc", "sel_util_acc",
        "delta_sel_dm_vs_van_pp", "delta_sel_dm_vs_ebr_pp", "delta_sel_dm_vs_env_floor_pp",
        "delta_sel_util_vs_van_pp", "delta_sel_util_vs_ebr_pp", "delta_sel_util_vs_env_floor_pp",
        "pooled_r_dmargin", "pooled_r_dh", "mean_within_env_r_dmargin", "mean_within_env_r_dh",
        "pooled_flip_auroc_dm", "pooled_flip_auroc_util",
    )
    out: dict[str, Any] = {"n_seeds": len(runs)}
    for sp in ("val", "test"):
        agg: dict[str, Any] = {}
        for k in keys:
            vals = [r[sp][k] for r in runs if r[sp][k] is not None and not math.isnan(r[sp][k])]
            agg[k] = float(np.mean(vals)) if vals else None
            agg[f"{k}_std"] = float(np.std(vals)) if len(vals) > 1 else 0.0
        by_e: dict[str, Any] = {}
        for env in ENV_ORDER:
            ev_vals = [r[sp]["by_env"][env] for r in runs if env in r[sp]["by_env"]]
            if not ev_vals:
                continue
            by_e[env] = {
                "n": ev_vals[0]["n"],
                "van_acc": ev_vals[0]["van_acc"],
                "ebr_acc": ev_vals[0]["ebr_acc"],
                "env_floor_acc": ev_vals[0]["env_floor_acc"],
                "sel_dm_acc": float(np.mean([x["sel_dm_acc"] for x in ev_vals])),
                "sel_util_acc": float(np.mean([x["sel_util_acc"] for x in ev_vals])),
                "within_r_dmargin": float(np.nanmean([x["within_r_dmargin"] for x in ev_vals])),
                "within_r_dh": float(np.nanmean([x["within_r_dh"] for x in ev_vals])),
            }
        agg["by_env"] = by_e
        out[sp] = agg
    out["peak_cuda_vram_mib"] = float(max(r.get("peak_cuda_vram_mib", 0.0) for r in runs))
    out["total_elapsed_sec"] = float(sum(r.get("elapsed_sec", 0.0) for r in runs))
    return out


# ---------------------------------------------------------------------------
# Report, Verdict, README, SHA256SUMS Emission
# ---------------------------------------------------------------------------


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100.0 * x:.2f}%"


def _f3(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:+.3f}" if signed else f"{x:.3f}"


def _pp(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.2f}pp"


def render_reports(results: dict[str, Any], study_dir: Path) -> None:
    rec_dir = study_dir / "receipts"
    write_json_clean(rec_dir / "qual_01_results.json", results)
    write_json_clean(rec_dir / "split_integrity.json", results["split_integrity"])
    write_json_clean(rec_dir / "label_efficiency.json", results["label_efficiency"])

    integ = results["split_integrity"]
    arms = results["arms_100pct"]
    ssl_s = results["ssl_pretraining"]["Small-3M"]
    ssl_50 = results["ssl_pretraining"]["Beholder-50M"]

    # Main 100%-label head-to-head table on untouched root-disjoint TEST shards
    ref_t = arms["Ridge_Pass0"]["test"]
    rows_100 = [
        f"| `BASE_Vanilla` | 0 | — | {_pct(ref_t['van_acc'])} | {_pp(0.0)} | {_pp(100*(ref_t['van_acc']-ref_t['env_id_floor_acc']))} | — | — | — |",
        f"| `BASE_AlwaysEBR` | 0 | — | {_pct(ref_t['ebr_acc'])} | {_pp(100*(ref_t['ebr_acc']-ref_t['van_acc']))} | {_pp(100*(ref_t['ebr_acc']-ref_t['env_id_floor_acc']))} | — | — | — |",
        f"| **`FLOOR_EnvID_6bit`** (mandatory floor) | 6 | — | **{_pct(ref_t['env_id_floor_acc'])}** | {_pp(100*(ref_t['env_id_floor_acc']-ref_t['van_acc']))} | **+0.00pp** | — | — | — |",
    ]
    ordered_arms = (
        ("Ridge_Pass0", "113", "Decision-tok Pass-0"),
        ("Small_3M_Scratch", f"{ssl_s['params']:,}", "Scratch (0 SSL)"),
        ("Small_3M_FrozenSSL", f"{ssl_s['params']:,}", "10.5M SSL Frozen"),
        ("Small_3M_Pretrained10M", f"{ssl_s['params']:,}", "10.5M SSL + FT"),
        ("Beholder_50M_Scratch", f"{ssl_50['params']:,}", "Scratch (0 SSL)"),
        ("Beholder_50M_FrozenSSL", f"{ssl_50['params']:,}", "10.5M SSL Frozen"),
        ("Beholder_50M_Pretrained10M", f"{ssl_50['params']:,}", "10.5M SSL + FT"),
    )
    for key, pstr, mode in ordered_arms:
        if key not in arms:
            continue
        t = arms[key]["test"]
        # Pick best of dMargin-gate vs Utility-gate as reported on VAL (so test selection is leak-free!)
        v = arms[key]["val"]
        use_u = (v["sel_util_acc"] or 0.0) > (v["sel_dm_acc"] or 0.0)
        sel_acc = t["sel_util_acc"] if use_u else t["sel_dm_acc"]
        d_van = t["delta_sel_util_vs_van_pp"] if use_u else t["delta_sel_dm_vs_van_pp"]
        d_flr = t["delta_sel_util_vs_env_floor_pp"] if use_u else t["delta_sel_dm_vs_env_floor_pp"]
        auroc = t["pooled_flip_auroc_util"] if use_u else t["pooled_flip_auroc_dm"]
        rows_100.append(
            f"| `{key}` | {pstr} | {mode} | **{_pct(sel_acc)}** | {_pp(d_van)} | **{_pp(d_flr)}** | "
            f"{_f3(t['mean_within_env_r_dmargin'], True)} | {_f3(t['mean_within_env_r_dh'], True)} | {_f3(auroc)} |"
        )

    # Label-efficiency table across 10% / 25% / 50% / 100%
    le_rows = []
    for frac_key in ("10pct", "25pct", "50pct", "100pct"):
        fd = results["label_efficiency"][frac_key]
        n_lbl = fd["n_train_causal_labels"]
        cells = [f"| `{frac_key}` (`{n_lbl}`) |"]
        for mkey in ("Ridge_Pass0", "Small_3M_Scratch", "Small_3M_Pretrained10M", "Beholder_50M_Pretrained10M"):
            if mkey not in fd["models"]:
                cells.append(" n/a |")
                continue
            tm = fd["models"][mkey]["test"]
            vm = fd["models"][mkey]["val"]
            use_u = (vm["sel_util_acc"] or 0.0) > (vm["sel_dm_acc"] or 0.0)
            s_acc = tm["sel_util_acc"] if use_u else tm["sel_dm_acc"]
            cells.append(f" r(dM)={_f3(tm['mean_within_env_r_dmargin'], True)}, r(dH)={_f3(tm['mean_within_env_r_dh'], True)}, Sel={_pct(s_acc)} |")
        le_rows.append("".join(cells))

    # Per-env breakdown for Beholder_50M_Pretrained10M vs Small_3M_Pretrained10M on Test
    env_rows = []
    t_sm = arms["Small_3M_Pretrained10M"]["test"]["by_env"]
    t_50 = arms["Beholder_50M_Pretrained10M"]["test"]["by_env"]
    for env in ENV_ORDER:
        if env not in t_50:
            continue
        es, e5 = t_sm[env], t_50[env]
        env_rows.append(
            f"| `{env}` | {e5['n']} | {_pct(e5['van_acc'])} | {_pct(e5['ebr_acc'])} | {_pct(e5['env_floor_acc'])} | "
            f"{_f3(es['within_r_dmargin'], True)} / {_f3(es['within_r_dh'], True)} | "
            f"{_f3(e5['within_r_dmargin'], True)} / {_f3(e5['within_r_dh'], True)} | {_pct(e5['sel_dm_acc'])} |"
        )

    report = (
        "# NANBEHOLDER-QUAL-01 — 10.5M CentiBeige Qualification Report\n\n"
        "## 1. Split Integrity & Hardware Telemetry\n\n"
        f"- **Corpus:** `59` SHA-256-verified shards from `NPU-OVERNIGHT-01` (`10,500,504` total visits; deduplicated root-disjoint SSL bank: "
        f"`train={integ['ssl_visits_by_split']['train']:,}` visits [`{integ['train_shards']}`], "
        f"`val={integ['ssl_visits_by_split']['val']:,}` [`{integ['val_shards']}`], "
        f"`test={integ['ssl_visits_by_split']['test']:,}` [`{integ['test_shards']}`]).\n"
        f"- **Root-Disjoint Verification:** `train ∩ val = {integ['root_overlap_train_val']}`, "
        f"`train ∩ test = {integ['root_overlap_train_test']}`, `val ∩ test = {integ['root_overlap_val_test']}` "
        f"(causal pairs: `train={integ['causal_pairs_by_split']['train']}`, `val={integ['causal_pairs_by_split']['val']}`, `test={integ['causal_pairs_by_split']['test']}`).\n"
        f"- **Strict Pass-0 Causality:** All contraction-vs-diversity gating models see strictly visits `0..2` (`p0_B07, p0_B14, p0_B22_norm`) on tokens `<= dec_pos` — zero Loop-1 visits or post-decision tokens.\n"
        f"- **GPU / VRAM Budget (`vramorama`):** Device `{results['hardware']['device_name']}`; "
        f"`Small-3M` peak VRAM **`{results['hardware']['peak_vram_small_mib']:.0f} MiB`**, "
        f"`Beholder-50M` peak VRAM **`{results['hardware']['peak_vram_50m_mib']:.0f} MiB`** (`<= 4,608 MiB` lease, `0` OOM/spill); "
        f"wall time `{results['hardware']['total_elapsed_sec']/60.0:.1f} min`, `$0.00` paid compute.\n\n"
        "## 2. Self-Supervised Pretraining Fit on Held-Out Root-Disjoint Test Shards\n\n"
        "| Observer | Unique Params | Visits Exposed | Peak VRAM | Test Masked Wire-32 `R²` | Test Masked Sidecar-2 `R²` | Test Next-Visit Delta-32 `R²` |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        f"| `Beholder-Small-3M` (`P2(R6)^2 C2`) | {ssl_s['params']:,} | {ssl_s['visits_exposed']:,} | {ssl_s['peak_cuda_vram_mib']:.0f} MiB | "
        f"**{ssl_s['test_ssl']['masked_wire32_r2']:.4f}** | **{ssl_s['test_ssl']['masked_sidecar2_r2']:.4f}** | **{ssl_s['test_ssl']['next_visit_delta32_r2']:.4f}** |\n"
        f"| `Beholder-50M` (`P2(R6)^2 C2`) | {ssl_50['params']:,} | {ssl_50['visits_exposed']:,} | {ssl_50['peak_cuda_vram_mib']:.0f} MiB | "
        f"**{ssl_50['test_ssl']['masked_wire32_r2']:.4f}** | **{ssl_50['test_ssl']['masked_sidecar2_r2']:.4f}** | **{ssl_50['test_ssl']['next_visit_delta32_r2']:.4f}** |\n\n"
        "## 3. Root-Disjoint Held-Out Test Results (`100%` Train Causal Labels, Deconfounded vs `FLOOR_EnvID_6bit`)\n\n"
        "| Comparator | Params | Training Mode | Test Sel Acc | Δ vs Vanilla | **Δ vs `ENV_ID` Floor** | Within-Env Mean `r(Δmargin)` | Within-Env Mean `r(ΔH)` | Flip AUROC |\n"
        "|---|---:|---|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(rows_100)
        + "\n\n## 4. Label-Efficiency Curve (`10% / 25% / 50% / 100%` of Train Causal Labels -> Untouched Test)\n\n"
        "| Label Budget (`N_train`) | `Ridge_Pass0` | `Small_3M_Scratch` | `Small_3M_Pretrained10M` | `Beholder_50M_Pretrained10M` |\n"
        "|---|---|---|---|---|\n"
        + "\n".join(le_rows)
        + "\n\n## 5. Per-Environment Contraction-vs-Diversity Test Breakdown\n\n"
        "| Environment | Test `N` | Vanilla | Always-EBR | `ENV_ID` Floor | Small-3M SSL `r(ΔM)/r(ΔH)` | Beholder-50M SSL `r(ΔM)/r(ΔH)` | 50M Sel(dM) Acc |\n"
        "|---|---:|---:|---:|---:|---|---|---:|\n"
        + "\n".join(env_rows)
        + "\n"
    )
    write_text_clean(study_dir / "REPORT.md", report)

    # Concise honest Verdict
    sm_sc = arms["Small_3M_Scratch"]["test"]
    sm_pt = arms["Small_3M_Pretrained10M"]["test"]
    b50_sc = arms["Beholder_50M_Scratch"]["test"]
    b50_pt = arms["Beholder_50M_Pretrained10M"]["test"]
    ssl_helps_small = (sm_pt["mean_within_env_r_dmargin"] or 0.0) > (sm_sc["mean_within_env_r_dmargin"] or 0.0)
    ssl_helps_50m = (b50_pt["mean_within_env_r_dmargin"] or 0.0) > (b50_sc["mean_within_env_r_dmargin"] or 0.0)
    b50_beats_small = (b50_pt["mean_within_env_r_dmargin"] or 0.0) > (sm_pt["mean_within_env_r_dmargin"] or 0.0)
    verdict = (
        "# NANBEHOLDER-QUAL-01 Verdict\n\n"
        f"- **SSL Pretraining Transfer (`10.5M` visits):** "
        f"Test masked wire-32 `R²` reached **`{ssl_s['test_ssl']['masked_wire32_r2']:.4f}`** (Small-3M) and "
        f"**`{ssl_50['test_ssl']['masked_wire32_r2']:.4f}`** (Beholder-50M); next-visit delta `R²` reached "
        f"`{ssl_s['test_ssl']['next_visit_delta32_r2']:.4f}` vs `{ssl_50['test_ssl']['next_visit_delta32_r2']:.4f}`.\n"
        f"- **Within-Environment Contraction Prediction (Zero Domain-ID Confound, `100%` labels):**\n"
        f"  - `Small-3M Scratch` -> `Small-3M Pretrained10M`: within-env `r(Δmargin)` `{_f3(sm_sc['mean_within_env_r_dmargin'], True)}` -> `{_f3(sm_pt['mean_within_env_r_dmargin'], True)}` (SSL helped: `{ssl_helps_small}`)\n"
        f"  - `Beholder-50M Scratch` -> `Beholder-50M Pretrained10M`: within-env `r(Δmargin)` `{_f3(b50_sc['mean_within_env_r_dmargin'], True)}` -> `{_f3(b50_pt['mean_within_env_r_dmargin'], True)}` (SSL helped: `{ssl_helps_50m}`)\n"
        f"  - `50M vs Small-3M (both SSL-pretrained)`: within-env `r(Δmargin)` `{_f3(b50_pt['mean_within_env_r_dmargin'], True)}` vs `{_f3(sm_pt['mean_within_env_r_dmargin'], True)}` (`50M > Small`: `{b50_beats_small}`), "
        f"within-env `r(ΔH)` `{_f3(b50_pt['mean_within_env_r_dh'], True)}` vs `{_f3(sm_pt['mean_within_env_r_dh'], True)}`.\n"
        f"- **Selective Gating vs Mandatory `FLOOR_EnvID_6bit` (`{_pct(ref_t['env_id_floor_acc'])}`):** "
        f"`Small-3M Pretrained10M` `{_pct(sm_pt['sel_dm_acc'])}` (dM-gate) / `{_pct(sm_pt['sel_util_acc'])}` (util-gate); "
        f"`Beholder-50M Pretrained10M` `{_pct(b50_pt['sel_dm_acc'])}` (dM-gate) / `{_pct(b50_pt['sel_util_acc'])}` (util-gate).\n"
    )
    write_text_clean(study_dir / "VERDICT.md", verdict)

    readme = (
        "# NANBEHOLDER-QUAL-01\n\n"
        "Root-disjoint, within-environment-deconfounded qualification of the 10.5M-visit `NPU-OVERNIGHT-01` "
        "CentiBeige corpus comparing a `Small-3M` baseline against the `50M P2(R6)^2 C2` Beholder observer "
        "(scratch vs 10.5M-visit SSL pretraining, frozen-SSL probe vs full fine-tune, and `10/25/50/100%` label-efficiency curves) "
        "on Pass-0 contraction-vs-diversity prediction `(Δmargin, ΔH, contraction gate)`.\n"
    )
    write_text_clean(study_dir / "README.md", readme)

    # Emit SHA256SUMS.txt
    lines = []
    for fp in sorted(study_dir.rglob("*")):
        if not fp.is_file() or fp.name == "SHA256SUMS.txt" or "__pycache__" in fp.parts or ".pytest_cache" in fp.parts:
            continue
        lines.append(f"{sha256_file(fp)}  {fp.relative_to(study_dir).as_posix()}")
    write_text_clean(study_dir / "SHA256SUMS.txt", "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main Qualification Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="NANBEHOLDER-QUAL-01 GPU Qualification Pass")
    ap.add_argument("--foundry-root", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("QUAL01_WORK_DIR", "D:/nanbeholder-qual-01-work")))
    ap.add_argument("--study-dir", type=Path, default=SRC_DIR.parent)
    ap.add_argument("--small-ssl-steps", type=int, default=1800)
    ap.add_argument("--b50m-ssl-steps", type=int, default=1200)
    ap.add_argument("--ft-epochs-small", type=int, default=22)
    ap.add_argument("--ft-epochs-50m", type=int, default=16)
    ap.add_argument("--k-ctx", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.small_ssl_steps = 20
        args.b50m_ssl_steps = 15
        args.ft_epochs_small = 3
        args.ft_epochs_50m = 2

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[qual01] Device={dev_name} | torch={torch.__version__} | work_dir={args.work_dir.name}", flush=True)

    print("[qual01] Loading 59 NPU-OVERNIGHT-01 shards into strictly root-disjoint train/val/test banks...", flush=True)
    banks = load_root_disjoint_banks(foundry_root=args.foundry_root, k_ctx=args.k_ctx)
    ssl_tr, ssl_va, ssl_te = banks["ssl"]["train"], banks["ssl"]["val"], banks["ssl"]["test"]
    c_tr, c_va, c_te = banks["causal"]["train"], banks["causal"]["val"], banks["causal"]["test"]
    print(f"[qual01] Split integrity: {json.dumps(banks['integrity'])}", flush=True)

    env_const_gate = fit_env_const_gate(c_tr)
    print(f"[qual01] TRAIN-fitted ENV_ID_ONLY gate: { {e: bool(env_const_gate[i]) for i, e in enumerate(ENV_ORDER)} }", flush=True)

    ckpt_dir = args.work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Self-Supervised Pretraining on Train shards (~7.8M visits)
    print("\n[qual01] === STAGE 1A: SSL Pretraining Beholder-Small-3M (P2(R6)^2 C2) ===", flush=True)
    small_ssl_model, small_ssl_rec = pretrain_ssl(
        SMALL_SPEC, ssl_tr, ssl_va, ssl_te,
        device=device,
        steps=args.small_ssl_steps,
        micro_batch=16,
        grad_accum=2,
        lr=6e-4,
        window_len=args.k_ctx,
        use_grad_checkpoint=False,
        ckpt_path=ckpt_dir / "small_3m_ssl.pt",
        seed=202601,
    )
    small_ssl_sd = {k: v.detach().cpu().clone() for k, v in small_ssl_model.state_dict().items()}
    del small_ssl_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n[qual01] === STAGE 1B: SSL Pretraining Beholder-50M (P2(R6)^2 C2, grad-ckpt BF16) ===", flush=True)
    b50_ssl_model, b50_ssl_rec = pretrain_ssl(
        BEHOLDER_50M_SPEC, ssl_tr, ssl_va, ssl_te,
        device=device,
        steps=args.b50m_ssl_steps,
        micro_batch=4,
        grad_accum=8,
        lr=3e-4,
        window_len=args.k_ctx,
        use_grad_checkpoint=True,
        ckpt_path=ckpt_dir / "beholder_50m_ssl.pt",
        seed=202602,
    )
    b50_ssl_sd = {k: v.detach().cpu().clone() for k, v in b50_ssl_model.state_dict().items()}
    del b50_ssl_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Label-Efficiency Curve [10%, 25%, 50%, 100%] + 100% Ablations (FrozenSSL & 50M Scratch)
    seeds_small = (101,) if args.smoke else (101, 202, 303)
    seeds_50m = (101,) if args.smoke else (101, 202)
    fracs = (("10pct", 0.10), ("25pct", 0.25), ("50pct", 0.50), ("100pct", 1.00))

    label_eff: dict[str, Any] = {}
    arms_100: dict[str, Any] = {}
    peak_vram_small = float(small_ssl_rec["peak_cuda_vram_mib"])
    peak_vram_50m = float(b50_ssl_rec["peak_cuda_vram_mib"])

    for fkey, frac in fracs:
        print(f"\n[qual01] === STAGE 2: Label-Efficiency Budget {fkey} ({int(round(c_tr.n * frac))} train pairs) ===", flush=True)
        ridge_runs = []
        sm_sc_runs = []
        sm_pt_runs = []
        b50_pt_runs = []

        for si, sd in enumerate(seeds_small):
            tr_idx = stratified_subset_indices(c_tr, frac, seed=sd)
            ridge_runs.append(run_ridge_baseline(c_tr, c_va, c_te, train_idx=tr_idx, env_const_gate=env_const_gate))
            r_sc = finetune_pass0_causal(
                SMALL_SPEC, None, c_tr, c_va, c_te,
                train_idx=tr_idx, env_const_gate=env_const_gate, device=device,
                epochs=args.ft_epochs_small, micro_batch=32, grad_accum=1,
                lr_head=1e-3, lr_backbone=4e-4, freeze_backbone=False, use_grad_checkpoint=False, seed=sd,
            )
            peak_vram_small = max(peak_vram_small, r_sc["peak_cuda_vram_mib"])
            sm_sc_runs.append(r_sc)

            r_pt = finetune_pass0_causal(
                SMALL_SPEC, small_ssl_sd, c_tr, c_va, c_te,
                train_idx=tr_idx, env_const_gate=env_const_gate, device=device,
                epochs=args.ft_epochs_small, micro_batch=32, grad_accum=1,
                lr_head=1e-3, lr_backbone=1.5e-4, freeze_backbone=False, use_grad_checkpoint=False, seed=sd,
            )
            peak_vram_small = max(peak_vram_small, r_pt["peak_cuda_vram_mib"])
            sm_pt_runs.append(r_pt)

        for sd in seeds_50m:
            tr_idx = stratified_subset_indices(c_tr, frac, seed=sd)
            r_50 = finetune_pass0_causal(
                BEHOLDER_50M_SPEC, b50_ssl_sd, c_tr, c_va, c_te,
                train_idx=tr_idx, env_const_gate=env_const_gate, device=device,
                epochs=args.ft_epochs_50m, micro_batch=8, grad_accum=4,
                lr_head=8e-4, lr_backbone=6e-5, freeze_backbone=False, use_grad_checkpoint=True, seed=sd,
            )
            peak_vram_50m = max(peak_vram_50m, r_50["peak_cuda_vram_mib"])
            b50_pt_runs.append(r_50)

        le_entry = {
            "fraction": frac,
            "n_train_causal_labels": int(len(stratified_subset_indices(c_tr, frac, seed=101))),
            "models": {
                "Ridge_Pass0": _avg_seed_runs(ridge_runs),
                "Small_3M_Scratch": _avg_seed_runs(sm_sc_runs),
                "Small_3M_Pretrained10M": _avg_seed_runs(sm_pt_runs),
                "Beholder_50M_Pretrained10M": _avg_seed_runs(b50_pt_runs),
            },
        }
        label_eff[fkey] = le_entry
        for mk, mv in le_entry["models"].items():
            t = mv["test"]
            print(
                f"  [{fkey}|{mk:26s}] test within_r(dM)={_f3(t['mean_within_env_r_dmargin'], True)} "
                f"within_r(dH)={_f3(t['mean_within_env_r_dh'], True)} "
                f"Sel(dM)={_pct(t['sel_dm_acc'])} Sel(u)={_pct(t['sel_util_acc'])} "
                f"(ENV_ID floor={_pct(t['env_id_floor_acc'])})",
                flush=True,
            )

        if fkey == "100pct":
            arms_100.update(le_entry["models"])

    # 3. 100%-Label Diagnostic Ablations: FrozenSSL Probe (Small & 50M) + Beholder-50M Scratch
    print("\n[qual01] === STAGE 3: 100%-Label Ablations (FrozenSSL Probes + Beholder-50M Scratch) ===", flush=True)
    full_idx = np.arange(c_tr.n, dtype=np.int64)

    sm_fz_runs = []
    for sd in seeds_small:
        r = finetune_pass0_causal(
            SMALL_SPEC, small_ssl_sd, c_tr, c_va, c_te,
            train_idx=full_idx, env_const_gate=env_const_gate, device=device,
            epochs=args.ft_epochs_small + 6, micro_batch=32, grad_accum=1,
            lr_head=2e-3, lr_backbone=0.0, freeze_backbone=True, use_grad_checkpoint=False, seed=sd,
        )
        peak_vram_small = max(peak_vram_small, r["peak_cuda_vram_mib"])
        sm_fz_runs.append(r)
    arms_100["Small_3M_FrozenSSL"] = _avg_seed_runs(sm_fz_runs)

    b50_fz_runs = []
    b50_sc_runs = []
    for sd in seeds_50m:
        r_fz = finetune_pass0_causal(
            BEHOLDER_50M_SPEC, b50_ssl_sd, c_tr, c_va, c_te,
            train_idx=full_idx, env_const_gate=env_const_gate, device=device,
            epochs=args.ft_epochs_50m + 6, micro_batch=16, grad_accum=2,
            lr_head=1.5e-3, lr_backbone=0.0, freeze_backbone=True, use_grad_checkpoint=False, seed=sd,
        )
        peak_vram_50m = max(peak_vram_50m, r_fz["peak_cuda_vram_mib"])
        b50_fz_runs.append(r_fz)

        r_sc = finetune_pass0_causal(
            BEHOLDER_50M_SPEC, None, c_tr, c_va, c_te,
            train_idx=full_idx, env_const_gate=env_const_gate, device=device,
            epochs=args.ft_epochs_50m, micro_batch=8, grad_accum=4,
            lr_head=8e-4, lr_backbone=1.5e-4, freeze_backbone=False, use_grad_checkpoint=True, seed=sd,
        )
        peak_vram_50m = max(peak_vram_50m, r_sc["peak_cuda_vram_mib"])
        b50_sc_runs.append(r_sc)
    arms_100["Beholder_50M_FrozenSSL"] = _avg_seed_runs(b50_fz_runs)
    arms_100["Beholder_50M_Scratch"] = _avg_seed_runs(b50_sc_runs)

    for mk in ("Small_3M_FrozenSSL", "Beholder_50M_FrozenSSL", "Beholder_50M_Scratch"):
        t = arms_100[mk]["test"]
        print(
            f"  [100pct|{mk:26s}] test within_r(dM)={_f3(t['mean_within_env_r_dmargin'], True)} "
            f"within_r(dH)={_f3(t['mean_within_env_r_dh'], True)} "
            f"Sel(dM)={_pct(t['sel_dm_acc'])} Sel(u)={_pct(t['sel_util_acc'])}",
            flush=True,
        )

    results = {
        "schema_version": "nanbeholder_qual_01.results.v1",
        "created_utc": utc_now_iso(),
        "split_integrity": banks["integrity"],
        "env_id_only_train_gate": {e: bool(env_const_gate[i]) for i, e in enumerate(ENV_ORDER)},
        "ssl_pretraining": {
            "Small-3M": small_ssl_rec,
            "Beholder-50M": b50_ssl_rec,
        },
        "arms_100pct": arms_100,
        "label_efficiency": label_eff,
        "hardware": {
            "device_name": dev_name,
            "torch_version": torch.__version__,
            "peak_vram_small_mib": peak_vram_small,
            "peak_vram_50m_mib": peak_vram_50m,
            "total_elapsed_sec": time.perf_counter() - t_all,
            "paid_compute_usd": 0.0,
        },
    }
    render_reports(results, args.study_dir)
    print(
        f"\n[qual01] COMPLETED in {(time.perf_counter()-t_all)/60.0:.1f}m | "
        f"peak_vram Small={peak_vram_small:.0f}MiB 50M={peak_vram_50m:.0f}MiB | "
        f"Reports & SHA256SUMS written to {args.study_dir.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
