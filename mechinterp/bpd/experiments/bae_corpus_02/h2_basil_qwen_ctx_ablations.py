#!/usr/bin/env python3
"""BAE-CORPUS-02 H2: Mechanistic Ablations of Basil-1B vs Qwen W=16 Contextual Coda.

Reads existing BAE-CORPUS-01 contextual activation shards READ-ONLY and answers WHY
`centipede_coda_ctx` (W=16) beats `centipede_coda_last` (W=1) by +0.031..+0.090 R^2 and
-0.074..-0.094 inc_NMSE on Basil-1B, while barely moving Qwen (+0.001..+0.002 R^2):

  - H2a: No-training window coupling geometry (predicting last token h[v, W-1] from
         earlier window h[v, 0..W-2] via Ridge, within-window token eRank, pairwise cosine,
         same-token cross-visit autocorrelation, kurtosis by token offset).
  - H2b: Window length sweep W in {1, 2, 4, 8, 16} (3 seeds, matched d_model=80).
  - H2c: Fixed W=16 attention-mask / architecture mechanism ablations (3 seeds):
           * `full_causal`               (baseline centipede_coda_ctx)
           * `full_bidirectional`        (matches Basil C_5^4 bidirectional attention!)
           * `mean_pool_visit_attn`      (denoising average across W=16 -> visit-only attn!)
           * `token_shuffled_pos`        (permute 0..W-2 inside each visit; order control!)
           * `same_visit_only`           (block cross-visit attention!)
           * `last_tok_cross_visit_only` (zero out attention to non-final context tokens!)
           * `near_only_w4`              (only W-4..W-1)
           * `far_only_0_11_plus_last`   (only 0..W-5 and W-1)
  - H2d: Full 3x3 Basil-1B diffusion-step transfer matrix (t_train x t_eval) for
         W=1 vs W=16 full_causal vs W=16 full_bidirectional vs mean_pool_visit_attn.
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
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
BC01_DIR = HERE.parent / "bae_corpus_01"
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BC01_DIR, BAE02_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_stats  # noqa: E402
from observer_tournament import _inc_nmse_per_item, _r2_per_item, count_params  # noqa: E402
from refinery_guards import QWEN_VISIT_CONFIGS, write_json_atomic  # noqa: E402

BC01_STAGING = Path(r"E:\bae_corpus_01_staging")
DEFAULT_OUT = Path(r"E:\bae_corpus_02_staging")


def _load_basil_t(arm_dir: Path, split: str, t_idx: int) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    hs, lbls, meta = [], [], []
    for npz_p in sorted((arm_dir / split).glob("shard_*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        hs.append(d["h_win_tr"][:, t_idx, 1:5, :, :].astype(np.float32))  # [B, 4, W=16, D=2048]
        lbls.append(d["label_idx"].astype(np.int64))
        meta.extend(json.loads(npz_p.with_suffix(".meta.json").read_text(encoding="utf-8"))["rows"])
    return np.concatenate(hs, axis=0), np.concatenate(lbls, axis=0), meta


def _load_qwen_slice(arm_dir: Path, split: str, p_idx: list[int]) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    hs, lbls, meta = [], [], []
    for npz_p in sorted((arm_dir / split).glob("shard_*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        hs.append(d["h_win"][:, p_idx, :, :].astype(np.float32))
        lbls.append(d["label_idx"].astype(np.int64))
        meta.extend(json.loads(npz_p.with_suffix(".meta.json").read_text(encoding="utf-8"))["rows"])
    return np.concatenate(hs, axis=0), np.concatenate(lbls, axis=0), meta


# ---------------------------------------------------------------------------
# Flexible Masked Contextual Coda for H2b/H2c/H2d
# ---------------------------------------------------------------------------

def build_coda_attn_mask(n_v: int, w_len: int, mode: str, device: torch.device) -> torch.Tensor | None:
    """Return boolean mask [L, L] where True = MASKED OUT (PyTorch MultiheadAttention convention)."""
    l_tot = n_v * w_len
    if mode == "full_bidirectional":
        return None
    idx = torch.arange(l_tot, device=device)
    v_i = idx // w_len
    p_i = idx % w_len
    # Start with causal mask (row q cannot attend to col k > q).
    causal_block = idx[None, :] > idx[:, None]
    if mode in ("full_causal", "token_shuffled_pos"):
        return causal_block
    if mode == "same_visit_only":
        return causal_block | (v_i[None, :] != v_i[:, None])
    if mode == "last_tok_cross_visit_only":
        # Keys with p_k < w_len - 1 are masked out EXCEPT self-attention!
        non_last_key = (p_i[None, :] < (w_len - 1)) & (idx[None, :] != idx[:, None])
        return causal_block | non_last_key
    if mode == "near_only_w4":
        too_far = (p_i[None, :] < max(0, w_len - 4)) & (idx[None, :] != idx[:, None])
        return causal_block | too_far
    if mode == "far_only_0_11_plus_last":
        is_near_nonlast = (p_i[None, :] >= max(0, w_len - 4)) & (p_i[None, :] < (w_len - 1)) & (idx[None, :] != idx[:, None])
        return causal_block | is_near_nonlast
    raise ValueError(f"Unknown mask mode: {mode}")


class _AttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        h = self.ln1(x)
        ao, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + ao
        return x + self.mlp(self.ln2(x))


class FlexibleCoda(nn.Module):
    def __init__(self, d_in: int, n_v: int, w_len: int, mode: str, d_model: int = 80) -> None:
        super().__init__()
        self.n_v = n_v
        self.w_len = w_len
        self.mode = mode
        self.d_model = d_model
        self.in_proj = nn.Linear(d_in, d_model)
        self.visit_emb = nn.Embedding(n_v, d_model)
        self.pos_emb = nn.Embedding(w_len, d_model)
        self.layers = nn.ModuleList([_AttnBlock(d_model, 4), _AttnBlock(d_model, 4)])
        self.ln_f = nn.LayerNorm(d_model)
        self.dec_h = nn.Linear(d_model, d_in)
        self.cls_head = nn.Linear(d_model, 1)

    def forward(self, h_win: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, v_n, w_l, _ = h_win.shape
        device = h_win.device
        if self.mode == "mean_pool_visit_attn":
            # Pool across W tokens into 1 vector per visit, then run exact same 2-layer Transformer across visits!
            hp = h_win.mean(dim=2)  # [B, V, D]
            x = self.in_proj(hp) + self.visit_emb(torch.arange(v_n, device=device).view(1, v_n))
            mask = build_coda_attn_mask(v_n, 1, "full_causal", device)
            for lyr in self.layers:
                x = lyr(x, mask)
            lt = self.ln_f(x)
            return self.dec_h(lt), self.cls_head(lt[:, -1, :]).squeeze(-1)

        if self.mode == "token_shuffled_pos" and w_l > 1:
            perm = list(range(w_l - 1))[::-1] + [w_l - 1]
            h_win = h_win[:, :, perm, :]
        x = self.in_proj(h_win)
        x = x + self.visit_emb(torch.arange(v_n, device=device).view(1, v_n, 1))
        x = x + self.pos_emb(torch.arange(w_l, device=device).view(1, 1, w_l))
        seq = x.view(b, v_n * w_l, self.d_model)
        mask = build_coda_attn_mask(v_n, w_l, self.mode, device)
        for lyr in self.layers:
            seq = lyr(seq, mask)
        seq = self.ln_f(seq).view(b, v_n, w_l, self.d_model)
        lt = seq[:, :, -1, :]
        return self.dec_h(lt), self.cls_head(lt[:, -1, :]).squeeze(-1)


# ---------------------------------------------------------------------------
# H2a: No-training Window Coupling Geometry
# ---------------------------------------------------------------------------

def measure_window_coupling(hw_tr: np.ndarray, hw_dv: np.ndarray, label: str) -> dict[str, Any]:
    """Measure cross-token predictability, effective rank, cosine, and cross-visit autocorr."""
    # hw: [N, V, W, D]
    n_tr, n_v, w_l, d_in = hw_tr.shape
    pred_r2 = []
    win_eranks = []
    pair_cos = []
    last_cos = []
    for v in range(n_v):
        # Predict last token h[v, W-1] from mean/concat of earlier tokens h[v, 0..W-2] via Ridge (train -> dev).
        xtr_pre = hw_tr[:, v, :-1, :].mean(axis=1)
        xtr_last = hw_tr[:, v, -1, :]
        xdv_pre = hw_dv[:, v, :-1, :].mean(axis=1)
        xdv_last = hw_dv[:, v, -1, :]
        mu = xtr_last.mean(axis=0, keepdims=True)
        rd = Ridge(alpha=100.0).fit(xtr_pre - xtr_pre.mean(axis=0, keepdims=True), xtr_last - mu)
        yh = rd.predict(xdv_pre - xtr_pre.mean(axis=0, keepdims=True))
        num = np.sum((xdv_last - mu - yh) ** 2)
        den = np.sum((xdv_last - mu) ** 2) + 1e-12
        pred_r2.append(round(float(1.0 - num / den), 4))

        # Per-item within-window singular value effective rank across the W=16 tokens!
        ers = []
        lcs = []
        pcs = []
        for i in range(min(32, len(hw_dv))):
            mat = hw_dv[i, v, :, :].astype(np.float64)
            mc = mat - mat.mean(axis=0, keepdims=True)
            sv = np.linalg.svd(mc, compute_uv=False)
            p = (sv ** 2) / (np.sum(sv ** 2) + 1e-12)
            p = p[p > 1e-15]
            ers.append(float(np.exp(-np.sum(p * np.log(p)))))
            norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
            un = mat / norms
            sim = un @ un.T
            lcs.append(float(sim[:-1, -1].mean()))
            tri = sim[np.triu_indices(w_l, k=1)]
            pcs.append(float(tri.mean()))
        win_eranks.append(round(float(np.mean(ers)), 3))
        last_cos.append(round(float(np.mean(lcs)), 4))
        pair_cos.append(round(float(np.mean(pcs)), 4))

    # Same-token cross-visit cosine (v -> v+1).
    cv_last, cv_early = [], []
    for v in range(n_v - 1):
        a_l, b_l = hw_dv[:, v, -1, :], hw_dv[:, v + 1, -1, :]
        a_e, b_e = hw_dv[:, v, :-1, :].mean(axis=1), hw_dv[:, v + 1, :-1, :].mean(axis=1)
        cv_last.append(float(np.mean(np.sum(a_l * b_l, axis=1) / (np.linalg.norm(a_l, axis=1) * np.linalg.norm(b_l, axis=1) + 1e-12))))
        cv_early.append(float(np.mean(np.sum(a_e * b_e, axis=1) / (np.linalg.norm(a_e, axis=1) * np.linalg.norm(b_e, axis=1) + 1e-12))))

    return {
        "label": label,
        "ridge_pred_last_from_mean_prefix_r2_by_visit": pred_r2,
        "ridge_pred_r2_mean": round(float(np.mean(pred_r2)), 4),
        "within_window_erank_by_visit": win_eranks,
        "within_window_erank_mean": round(float(np.mean(win_eranks)), 3),
        "tok_to_last_cos_by_visit": last_cos,
        "pairwise_tok_cos_by_visit": pair_cos,
        "cross_visit_cos_last_tok": round(float(np.mean(cv_last)), 4),
        "cross_visit_cos_prefix_mean": round(float(np.mean(cv_early)), 4),
    }


def _train_eval_coda(
    xwn_tr: np.ndarray,
    y_tr_bin: np.ndarray,
    eval_sets: dict[str, np.ndarray],
    *,
    w_len: int,
    mode: str,
    seeds: tuple[int, ...],
    epochs: int,
    device: str,
    meta_dev: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    n_v, _, d_in = xwn_tr.shape[1], xwn_tr.shape[2], xwn_tr.shape[3]
    xw_tr_s = xwn_tr[:, :, -w_len:, :]
    x_tr_last = torch.tensor(xwn_tr[:, :, -1, :], dtype=torch.float32, device=device)
    xwt = torch.tensor(xw_tr_s, dtype=torch.float32, device=device)
    yt = torch.tensor(y_tr_bin.astype(np.float32) * 2.0 - 1.0, device=device)
    bs = min(16 if w_len >= 8 else 32, len(xwt))

    agg: dict[str, dict[str, list[float]]] = {k: {"r2": [], "inc_nmse": []} for k in eval_sets}
    root_r2_seed0: dict[str, dict[str, float]] = {}
    root_inc_seed0: dict[str, dict[str, float]] = {}
    params = 0
    tr_times = []

    for sd in seeds:
        torch.manual_seed(sd)
        mod = FlexibleCoda(d_in, n_v, w_len, mode=mode, d_model=80).to(device)
        params = count_params(mod)
        opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
        t0 = time.perf_counter()
        for _ in range(epochs):
            mod.train()
            order = torch.randperm(len(xwt), device=device)
            for st in range(0, len(xwt), bs):
                bi = order[st : st + bs]
                opt.zero_grad()
                xb = x_tr_last[bi]
                xh, mh = mod(xwt[bi])
                dt = xb[:, 1:] - xb[:, :-1]
                dh = xh[:, 1:] - xh[:, :-1]
                loss = ((xh - xb) ** 2).mean() + 0.5 * ((dh - dt) ** 2).mean() + 0.05 * ((mh - yt[bi]) ** 2).mean()
                loss.backward()
                opt.step()
        tr_times.append(time.perf_counter() - t0)
        mod.eval()
        with torch.no_grad():
            for ek, xwev in eval_sets.items():
                evs = torch.tensor(xwev[:, :, -w_len:, :], dtype=torch.float32, device=device)
                xh, _ = mod(evs)
                xh_np = xh.cpu().numpy()
                xt_np = xwev[:, :, -1, :]
                r2_arr = _r2_per_item(xt_np, xh_np)
                inc_arr = _inc_nmse_per_item(xt_np, xh_np)
                agg[ek]["r2"].append(float(np.mean(r2_arr)))
                agg[ek]["inc_nmse"].append(float(np.mean(inc_arr)))
                if sd == seeds[0] and meta_dev is not None:
                    rr: dict[str, list[float]] = {}
                    ri: dict[str, list[float]] = {}
                    for v1, v2, m in zip(r2_arr, inc_arr, meta_dev):
                        rr.setdefault(m["root_id"], []).append(float(v1))
                        ri.setdefault(m["root_id"], []).append(float(v2))
                    root_r2_seed0[ek] = {k: round(float(np.mean(v)), 6) for k, v in sorted(rr.items())}
                    root_inc_seed0[ek] = {k: round(float(np.mean(v)), 6) for k, v in sorted(ri.items())}
        del mod, opt
        if device == "cuda":
            torch.cuda.empty_cache()

    return {
        "params": params,
        "w_len": w_len,
        "mode": mode,
        "train_s_mean": round(float(np.mean(tr_times)), 3),
        "eval": {
            ek: {
                "r2": round(float(np.mean(v["r2"])), 4),
                "r2_std": round(float(np.std(v["r2"])), 4),
                "inc_nmse": round(float(np.mean(v["inc_nmse"])), 4),
                "inc_nmse_std": round(float(np.std(v["inc_nmse"])), 4),
            }
            for ek, v in agg.items()
        },
        "_per_root_r2_s0": root_r2_seed0,
        "_per_root_inc_s0": root_inc_seed0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc01-staging", type=Path, default=BC01_STAGING)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1101, 2202, 3303])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = tuple(args.seeds)

    # Load Basil-1B all 3 diffusion steps.
    b_dir = args.bc01_staging / "shards" / "basil_1b"
    bt_tr = {ti: _load_basil_t(b_dir, "train", ti) for ti in (0, 1, 2)}
    bt_dv = {ti: _load_basil_t(b_dir, "dev", ti) for ti in (0, 1, 2)}
    t_names = {0: "t0.20", 1: "t0.50", 2: "t0.80"}

    # --- H2a: Window Coupling Geometry (Basil vs Qwen) ---
    geom = {}
    for ti in (0, 1, 2):
        geom[f"basil_1b_{t_names[ti]}"] = measure_window_coupling(bt_tr[ti][0], bt_dv[ti][0], f"basil_1b_{t_names[ti]}")
    q_data = {}
    for arm in ("30m_q1_ord", "30m_q2_ord", "stock_qwen08b"):
        p_idx = list(QWEN_VISIT_CONFIGS[arm]["equal_horizon_indices"] if arm == "30m_q2_ord" else QWEN_VISIT_CONFIGS[arm]["bae02_probe_indices"])
        xtr_q, ytr_q, mtr_q = _load_qwen_slice(args.bc01_staging / "shards" / arm, "train", p_idx)
        xdv_q, ydv_q, mdv_q = _load_qwen_slice(args.bc01_staging / "shards" / arm, "dev", p_idx)
        o_tr = np.array([m["label"] in ("ACTIVE", "VOID") for m in mtr_q], dtype=bool)
        o_dv = np.array([m["label"] in ("ACTIVE", "VOID") for m in mdv_q], dtype=bool)
        q_data[arm] = (xtr_q[o_tr], (ytr_q[o_tr] == 0).astype(np.int64), xdv_q[o_dv], [m for m, f in zip(mdv_q, o_dv) if f])
        geom[arm] = measure_window_coupling(q_data[arm][0], q_data[arm][2], arm)

    # --- Normalize Basil t=0.50 ---
    def _norm_w(x_fit: np.ndarray, x_map: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        mu = x_fit[:, :, -1, :].mean(axis=0, keepdims=True)
        sc = float(np.sqrt(np.mean((x_fit[:, :, -1, :] - mu) ** 2)) + 1e-8)
        return (x_fit - mu[:, :, None, :]) / sc, {k: (v - mu[:, :, None, :]) / sc for k, v in x_map.items()}

    b_tr05, b_ev05 = _norm_w(bt_tr[1][0], {"t0.50": bt_dv[1][0], "t0.20": bt_dv[0][0], "t0.80": bt_dv[2][0]})
    b_ytr05 = (bt_tr[1][1] == 0).astype(np.int64)
    b_meta_dv = bt_dv[1][2]

    # --- H2b: Window Length Sweep W in {1, 2, 4, 8, 16} ---
    w_sweep_basil = {}
    for w in (1, 2, 4, 8, 16):
        print(f"[H2b Basil] W={w}", flush=True)
        w_sweep_basil[f"W{w}"] = _train_eval_coda(b_tr05, b_ytr05, b_ev05, w_len=w, mode="full_causal", seeds=seeds, epochs=args.epochs, device=args.device, meta_dev=b_meta_dv)

    w_sweep_qwen = {}
    for arm in ("30m_q1_ord", "30m_q2_ord"):
        xtr_q, ytr_q, xdv_q, mdv_q = q_data[arm]
        q_tr_n, q_ev_n = _norm_w(xtr_q, {"dev": xdv_q})
        w_sweep_qwen[arm] = {}
        for w in (1, 4, 16):
            print(f"[H2b {arm}] W={w}", flush=True)
            w_sweep_qwen[arm][f"W{w}"] = _train_eval_coda(q_tr_n, ytr_q, q_ev_n, w_len=w, mode="full_causal", seeds=seeds, epochs=args.epochs, device=args.device, meta_dev=mdv_q)

    # --- H2c: Fixed W=16 Attention-Mask / Mechanism Ablation on Basil-1B (+ Q1 ref) ---
    modes = (
        "full_causal",
        "full_bidirectional",
        "mean_pool_visit_attn",
        "token_shuffled_pos",
        "same_visit_only",
        "last_tok_cross_visit_only",
        "near_only_w4",
        "far_only_0_11_plus_last",
    )
    attn_abl_basil = {}
    for md in modes:
        print(f"[H2c Basil] mode={md}", flush=True)
        attn_abl_basil[md] = _train_eval_coda(b_tr05, b_ytr05, b_ev05, w_len=16, mode=md, seeds=seeds, epochs=args.epochs, device=args.device, meta_dev=b_meta_dv)

    q1_tr_n, q1_ev_n = _norm_w(q_data["30m_q1_ord"][0], {"dev": q_data["30m_q1_ord"][2]})
    attn_abl_q1 = {}
    for md in ("full_causal", "full_bidirectional", "mean_pool_visit_attn", "last_tok_cross_visit_only"):
        print(f"[H2c Q1] mode={md}", flush=True)
        attn_abl_q1[md] = _train_eval_coda(q1_tr_n, q_data["30m_q1_ord"][1], q1_ev_n, w_len=16, mode=md, seeds=seeds, epochs=args.epochs, device=args.device, meta_dev=q_data["30m_q1_ord"][3])

    # --- H2d: Full 3x3 Basil-1B Cross-Diffusion Transfer Matrix (t_train x t_eval) ---
    xstep_matrix = {}
    for m_key, w_u, md_u in (
        ("W1_last", 1, "full_causal"),
        ("W16_causal", 16, "full_causal"),
        ("W16_bidir", 16, "full_bidirectional"),
        ("W16_mean_pool", 16, "mean_pool_visit_attn"),
    ):
        xstep_matrix[m_key] = {}
        for ti_tr in (0, 1, 2):
            tr_n, ev_n = _norm_w(bt_tr[ti_tr][0], {t_names[k]: bt_dv[k][0] for k in (0, 1, 2)})
            y_t = (bt_tr[ti_tr][1] == 0).astype(np.int64)
            print(f"[H2d] {m_key} train={t_names[ti_tr]}", flush=True)
            res_m = _train_eval_coda(tr_n, y_t, ev_n, w_len=w_u, mode=md_u, seeds=(1101,), epochs=args.epochs, device=args.device, meta_dev=b_meta_dv)
            xstep_matrix[m_key][t_names[ti_tr]] = res_m["eval"]

    # --- Paired root-level contrasts + unmodified EvalMath preflight ---
    em_dir = args.out_dir / "receipts" / "evalmath_preflight_receipts"
    evalmath = {}
    for slug, key_a, key_b, sham_key, tk, metric_key in (
        ("basil_ctx_vs_last_t050_r2", "full_causal", "last_tok_cross_visit_only", "same_visit_only", "t0.50", "_per_root_r2_s0"),
        ("basil_ctx_vs_meanpool_t050_r2", "full_causal", "mean_pool_visit_attn", "same_visit_only", "t0.50", "_per_root_r2_s0"),
        ("basil_bidir_vs_causal_t080_r2", "full_bidirectional", "full_causal", "token_shuffled_pos", "t0.80", "_per_root_r2_s0"),
        ("basil_ctx_vs_last_t080_r2", "full_causal", "last_tok_cross_visit_only", "same_visit_only", "t0.80", "_per_root_r2_s0"),
    ):
        ma = attn_abl_basil[key_a][metric_key][tk]
        mb = attn_abl_basil[key_b][metric_key][tk]
        ms = attn_abl_basil[sham_key][metric_key][tk]
        uids = sorted(set(ma) & set(mb) & set(ms))
        effs = [max(-1.0, min(1.0, ma[u] - mb[u])) for u in uids]
        shams = [[max(-1.0, min(1.0, ms[u] - mb[u]))] for u in uids]
        em = eval_stats.run_evalmath_preflight(
            experiment_id=f"bae_corpus_02.{slug}",
            independent_unit="fresh_root_quad",
            unit_ids=uids,
            paired_effects=effs,
            sham_pairs=shams,
            scientific_min_effect="0.02",
            target_effect="0.05",
            measurement_resolution="0.001",
            planned_comparisons=4,
            confirm_units_planned=128,
            out_dir=em_dir,
            slug=slug,
        )
        em["n_independent_roots"] = len(uids)
        lo, hi = eval_stats.paired_root_bootstrap_ci(effs, n_boot=4000, seed=20261230)
        w, t, l, p = eval_stats.exact_two_sided_sign_p(effs)
        em["paired_ci95"] = [round(lo, 4), round(hi, 4)]
        em["wins_ties_losses"] = [w, t, l]
        em["two_sided_sign_p"] = round(p, 6)
        evalmath[slug] = em

    out = {
        "schema_version": "bae_corpus_02.h2_ctx_ablations.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "effective_n_rule": "independent_roots_only",
        "h2a_window_coupling_geometry": geom,
        "h2b_window_length_sweep_basil": w_sweep_basil,
        "h2b_window_length_sweep_qwen": w_sweep_qwen,
        "h2c_attention_ablations_basil_t050": attn_abl_basil,
        "h2c_attention_ablations_q1": attn_abl_q1,
        "h2d_basil_3x3_xstep_matrix": xstep_matrix,
        "evalmath_h2": evalmath,
    }
    write_json_atomic(args.out_dir / "receipts" / "h2_basil_qwen_ctx_ablations.json", out)
    print("\n=== H2a WINDOW COUPLING ===")
    for k, v in geom.items():
        print(f"  {k:16s} predR2={v['ridge_pred_r2_mean']:.4f} win_eRank={v['within_window_erank_mean']:.2f} lastCos={v['tok_to_last_cos_by_visit']} cvLast={v['cross_visit_cos_last_tok']:.3f} cvPre={v['cross_visit_cos_prefix_mean']:.3f}")
    print("\n=== H2b BASIL W SWEEP (t0.50 / t0.80) ===")
    for wk, rv in w_sweep_basil.items():
        print(f"  {wk:4s} t0.50={rv['eval']['t0.50']['r2']:.4f}/{rv['eval']['t0.50']['inc_nmse']:.4f}  t0.20={rv['eval']['t0.20']['r2']:.4f}/{rv['eval']['t0.20']['inc_nmse']:.4f}  t0.80={rv['eval']['t0.80']['r2']:.4f}/{rv['eval']['t0.80']['inc_nmse']:.4f}")
    print("\n=== H2c BASIL ATTENTION ABLATIONS (W=16) ===")
    for md, rv in attn_abl_basil.items():
        print(f"  {md:26s} p={rv['params']:6d} t0.50={rv['eval']['t0.50']['r2']:.4f}/{rv['eval']['t0.50']['inc_nmse']:.4f}  t0.20={rv['eval']['t0.20']['r2']:.4f}/{rv['eval']['t0.20']['inc_nmse']:.4f}  t0.80={rv['eval']['t0.80']['r2']:.4f}/{rv['eval']['t0.80']['inc_nmse']:.4f}")
    print("\n=== H2 EVALMATH ===")
    for k, v in evalmath.items():
        print(f"  {k:34s} eff={v['mean_pilot_effect']:+.4f} {v['paired_ci95']} p={v['two_sided_sign_p']} gate={v['statistical_gate']} exit={v['strict_exit_code']}")


if __name__ == "__main__":
    main()
