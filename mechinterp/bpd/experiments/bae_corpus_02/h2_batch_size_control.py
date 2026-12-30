#!/usr/bin/env python3
"""BAE-CORPUS-02 H2 Erratum / Confound Control: Exact Batch-Size & Step-Count Audit.

In PR #453 (basil_observer_bench.py:126, observer_tournament.py:699) and the initial
H2 sweep (h2_basil_qwen_ctx_ablations.py:248), batch size changed with window length:
  - Basil-1B PR #453: `bs = min(16 if "ctx" in mname else 32, len(xt))` (60 epochs)
  - Qwen PR #453:     `bs = min(32 if "centipede_coda_ctx" in mname else 64, n_tr)` (80 epochs)
  - H2b sweep:        `bs = min(16 if w_len >= 8 else 32, len(xwt))` (60 epochs)

That gave W>=8 (`centipede_coda_ctx`) 2x as many AdamW gradient steps per epoch as
W<=4 (`centipede_coda_last`, `bae_forward`, `sae_per_visit`).

This script disentangles:
  1. True contextual window signal (W=16 vs W=1 at IDENTICAL bs and optimizer steps).
  2. Optimizer step-count / batch-size confounding (bs=16 vs bs=32 vs bs=16@30ep on Basil;
     bs=32 vs bs=64 on Qwen; plus bae_forward/sae_per_visit at bs=16 vs bs=32 on Basil).
  3. Residual `last_tok_cross_visit_only` (non-final tokens masked in attention) and
     `zero_prefix_input` (exact W=16 architecture with prefix tokens zeroed out!).
  4. Root-paired unmodified EvalMath preflight (`bc45006d...`) on matched-bs W16 vs W1.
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

HERE = Path(__file__).resolve().parent
BC01_DIR = HERE.parent / "bae_corpus_01"
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BC01_DIR, BAE02_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_stats  # noqa: E402
from h2_basil_qwen_ctx_ablations import (  # noqa: E402
    FlexibleCoda,
    _load_basil_t,
    _load_qwen_slice,
)
from observer_tournament import (  # noqa: E402
    LoopedForwardBAE,
    PerVisitTopKSAE,
    _inc_nmse_per_item,
    _r2_per_item,
    count_params,
)
from refinery_guards import QWEN_VISIT_CONFIGS, write_json_atomic  # noqa: E402

BC01_STAGING = Path(r"E:\bae_corpus_01_staging")
DEFAULT_OUT = Path(r"E:\bae_corpus_02_staging")


def _norm_w(x_fit: np.ndarray, x_map: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    mu = x_fit[:, :, -1, :].mean(axis=0, keepdims=True)
    sc = float(np.sqrt(np.mean((x_fit[:, :, -1, :] - mu) ** 2)) + 1e-8)
    return (x_fit - mu[:, :, None, :]) / sc, {k: (v - mu[:, :, None, :]) / sc for k, v in x_map.items()}


def _train_eval_coda_fixed_bs(
    xwn_tr: np.ndarray,
    y_tr_bin: np.ndarray,
    eval_sets: dict[str, np.ndarray],
    *,
    w_len: int,
    mode: str,
    bs: int,
    epochs: int,
    seeds: tuple[int, ...],
    device: str,
    meta_dev: list[dict[str, Any]] | None = None,
    zero_prefix: bool = False,
) -> dict[str, Any]:
    n_tr, n_v, _, d_in = xwn_tr.shape
    xw_tr_s = xwn_tr[:, :, -w_len:, :].copy()
    if zero_prefix and w_len > 1:
        xw_tr_s[:, :, :-1, :] = 0.0
    x_tr_last = torch.tensor(xwn_tr[:, :, -1, :], dtype=torch.float32, device=device)
    xwt = torch.tensor(xw_tr_s, dtype=torch.float32, device=device)
    yt = torch.tensor(y_tr_bin.astype(np.float32) * 2.0 - 1.0, device=device)
    bs_eff = min(bs, n_tr)
    steps_per_ep = math.ceil(n_tr / bs_eff)
    total_steps = steps_per_ep * epochs

    agg: dict[str, dict[str, list[float]]] = {k: {"r2": [], "inc_nmse": []} for k in eval_sets}
    root_r2_s0: dict[str, dict[str, float]] = {}
    root_inc_s0: dict[str, dict[str, float]] = {}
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
            order = torch.randperm(n_tr, device=device)
            for st in range(0, n_tr, bs_eff):
                bi = order[st : st + bs_eff]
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
                arr = xwev[:, :, -w_len:, :].copy()
                if zero_prefix and w_len > 1:
                    arr[:, :, :-1, :] = 0.0
                evs = torch.tensor(arr, dtype=torch.float32, device=device)
                xh, _ = mod(evs)
                xh_np = xh.cpu().numpy()
                xt_np = xwev[:, :, -1, :]
                r2_a = _r2_per_item(xt_np, xh_np)
                inc_a = _inc_nmse_per_item(xt_np, xh_np)
                agg[ek]["r2"].append(float(np.mean(r2_a)))
                agg[ek]["inc_nmse"].append(float(np.mean(inc_a)))
                if sd == seeds[0] and meta_dev is not None:
                    rr: dict[str, list[float]] = {}
                    ri: dict[str, list[float]] = {}
                    for v1, v2, m in zip(r2_a, inc_a, meta_dev):
                        rr.setdefault(m["root_id"], []).append(float(v1))
                        ri.setdefault(m["root_id"], []).append(float(v2))
                    root_r2_s0[ek] = {k: round(float(np.mean(v)), 6) for k, v in sorted(rr.items())}
                    root_inc_s0[ek] = {k: round(float(np.mean(v)), 6) for k, v in sorted(ri.items())}
        del mod, opt
        if device == "cuda":
            torch.cuda.empty_cache()

    return {
        "params": params,
        "w_len": w_len,
        "mode": mode,
        "zero_prefix": zero_prefix,
        "batch_size": bs_eff,
        "epochs": epochs,
        "total_opt_steps": total_steps,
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
        "_per_root_r2_s0": root_r2_s0,
        "_per_root_inc_s0": root_inc_s0,
    }


def _train_eval_flat_fixed_bs(
    kind: str,
    x_tr: np.ndarray,
    y_tr_bin: np.ndarray,
    eval_sets: dict[str, np.ndarray],
    *,
    bs: int,
    epochs: int,
    seeds: tuple[int, ...],
    device: str,
) -> dict[str, Any]:
    n_tr, n_v, d_in = x_tr.shape
    xt = torch.tensor(x_tr, dtype=torch.float32, device=device)
    yt = torch.tensor(y_tr_bin.astype(np.float32) * 2.0 - 1.0, device=device)
    bs_eff = min(bs, n_tr)
    agg: dict[str, dict[str, list[float]]] = {k: {"r2": [], "inc_nmse": []} for k in eval_sets}
    params = 0
    for sd in seeds:
        torch.manual_seed(sd)
        if kind == "sae_per_visit":
            mod: torch.nn.Module = PerVisitTopKSAE(d_in, n_v, 48, 12).to(device)
        else:
            mod = LoopedForwardBAE(d_in, 144).to(device)
        params = count_params(mod)
        opt = torch.optim.AdamW(mod.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(epochs):
            mod.train()
            order = torch.randperm(n_tr, device=device)
            for st in range(0, n_tr, bs_eff):
                bi = order[st : st + bs_eff]
                opt.zero_grad()
                xb = xt[bi]
                if kind == "sae_per_visit":
                    xh, _ = mod(xb)
                    loss = ((xh - xb) ** 2).mean()
                else:
                    xh, _, mh = mod(xb)
                    dt = xb[:, 1:] - xb[:, :-1]
                    dh = xh[:, 1:] - xh[:, :-1]
                    loss = ((xh - xb) ** 2).mean() + 0.5 * ((dh - dt) ** 2).mean() + 0.05 * ((mh - yt[bi]) ** 2).mean()
                loss.backward()
                opt.step()
                if kind == "sae_per_visit":
                    mod.normalize_decoder_()
        mod.eval()
        with torch.no_grad():
            for ek, xev in eval_sets.items():
                te = torch.tensor(xev, dtype=torch.float32, device=device)
                xh = mod(te)[0].cpu().numpy()
                agg[ek]["r2"].append(float(np.mean(_r2_per_item(xev, xh))))
                agg[ek]["inc_nmse"].append(float(np.mean(_inc_nmse_per_item(xev, xh))))
        del mod, opt
        if device == "cuda":
            torch.cuda.empty_cache()
    return {
        "kind": kind,
        "params": params,
        "batch_size": bs_eff,
        "epochs": epochs,
        "total_opt_steps": math.ceil(n_tr / bs_eff) * epochs,
        "eval": {
            ek: {
                "r2": round(float(np.mean(v["r2"])), 4),
                "r2_std": round(float(np.std(v["r2"])), 4),
                "inc_nmse": round(float(np.mean(v["inc_nmse"])), 4),
                "inc_nmse_std": round(float(np.std(v["inc_nmse"])), 4),
            }
            for ek, v in agg.items()
        },
    }


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not k.startswith("_per_root")}
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc01-staging", type=Path, default=BC01_STAGING)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1101, 2202, 3303])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    seeds = tuple(args.seeds)

    b_dir = args.bc01_staging / "shards" / "basil_1b"
    bt_tr = _load_basil_t(b_dir, "train", 1)
    bt_dv = {ti: _load_basil_t(b_dir, "dev", ti) for ti in (0, 1, 2)}
    b_tr05, b_ev05 = _norm_w(bt_tr[0], {"t0.50": bt_dv[1][0], "t0.20": bt_dv[0][0], "t0.80": bt_dv[2][0]})
    b_ytr05 = (bt_tr[1] == 0).astype(np.int64)
    b_meta_dv = bt_dv[1][2]
    print(f"Basil-1B train N={len(b_tr05)} plays ({len({m['root_id'] for m in bt_tr[2]})} roots), dev N={len(bt_dv[1][0])} plays", flush=True)

    # 1. Basil-1B matched batch-size & step-count grid.
    basil_grid: dict[str, Any] = {}
    specs = [
        ("W1_bs32_ep60", 1, "full_causal", 32, 60, False),
        ("W1_bs16_ep60", 1, "full_causal", 16, 60, False),
        ("W1_bs32_ep120", 1, "full_causal", 32, 120, False),
        ("W4_bs32_ep60", 4, "full_causal", 32, 60, False),
        ("W4_bs16_ep60", 4, "full_causal", 16, 60, False),
        ("W8_bs32_ep60", 8, "full_causal", 32, 60, False),
        ("W8_bs16_ep60", 8, "full_causal", 16, 60, False),
        ("W16_bs32_ep60", 16, "full_causal", 32, 60, False),
        ("W16_bs16_ep60", 16, "full_causal", 16, 60, False),
        ("W16_bs16_ep30", 16, "full_causal", 16, 30, False),
        ("W16_bs32_ep120", 16, "full_causal", 32, 120, False),
        ("W16_lastonly_bs16_ep60", 16, "last_tok_cross_visit_only", 16, 60, False),
        ("W16_lastonly_bs32_ep60", 16, "last_tok_cross_visit_only", 32, 60, False),
        ("W16_zeroprefix_bs16_ep60", 16, "full_causal", 16, 60, True),
        ("W16_zeroprefix_bs32_ep60", 16, "full_causal", 32, 60, True),
        ("W16_meanpool_bs16_ep60", 16, "mean_pool_visit_attn", 16, 60, False),
        ("W16_meanpool_bs32_ep60", 16, "mean_pool_visit_attn", 32, 60, False),
    ]
    for name, w_len, mode, bs, ep, zp in specs:
        print(f"  [Basil] {name}", flush=True)
        basil_grid[name] = _train_eval_coda_fixed_bs(
            b_tr05, b_ytr05, b_ev05, w_len=w_len, mode=mode, bs=bs, epochs=ep,
            seeds=seeds, device=args.device, meta_dev=b_meta_dv, zero_prefix=zp,
        )

    # 2. Basil-1B flat observers (SAE, BAE) at bs=32 (PR #453) vs bs=16 (same as ctx!) vs ep=120!
    b_ev_last = {k: v[:, :, -1, :] for k, v in b_ev05.items()}
    basil_flat: dict[str, Any] = {}
    for kind in ("sae_per_visit", "bae_forward"):
        for bs, ep in ((32, 60), (16, 60), (32, 120)):
            key = f"{kind}_bs{bs}_ep{ep}"
            print(f"  [Basil flat] {key}", flush=True)
            basil_flat[key] = _train_eval_flat_fixed_bs(kind, b_tr05[:, :, -1, :], b_ytr05, b_ev_last, bs=bs, epochs=ep, seeds=seeds, device=args.device)

    # 3. Qwen Q1/Q2 check matching observer_tournament.py (bs=32 vs bs=64, ep=80).
    qwen_grid: dict[str, Any] = {}
    for arm in ("30m_q1_ord", "30m_q2_ord"):
        p_idx = list(QWEN_VISIT_CONFIGS[arm]["equal_horizon_indices"] if arm == "30m_q2_ord" else QWEN_VISIT_CONFIGS[arm]["bae02_probe_indices"])
        xtr_q, ytr_q, mtr_q = _load_qwen_slice(args.bc01_staging / "shards" / arm, "train", p_idx)
        xdv_q, _, mdv_q = _load_qwen_slice(args.bc01_staging / "shards" / arm, "dev", p_idx)
        o_tr = np.array([m["label"] in ("ACTIVE", "VOID") for m in mtr_q], dtype=bool)
        o_dv = np.array([m["label"] in ("ACTIVE", "VOID") for m in mdv_q], dtype=bool)
        q_tr_n, q_ev_n = _norm_w(xtr_q[o_tr], {"dev": xdv_q[o_dv]})
        q_ytr = (ytr_q[o_tr] == 0).astype(np.int64)
        q_mdv = [m for m, f in zip(mdv_q, o_dv) if f]
        qwen_grid[arm] = {}
        for name, w_len, bs, ep in (
            ("W1_bs64_ep80", 1, 64, 80),
            ("W1_bs32_ep80", 1, 32, 80),
            ("W16_bs64_ep80", 16, 64, 80),
            ("W16_bs32_ep80", 16, 32, 80),
        ):
            print(f"  [{arm}] {name}", flush=True)
            qwen_grid[arm][name] = _train_eval_coda_fixed_bs(
                q_tr_n, q_ytr, q_ev_n, w_len=w_len, mode="full_causal", bs=bs, epochs=ep,
                seeds=seeds, device=args.device, meta_dev=q_mdv,
            )

    # 4. Unmodified EvalMath preflight on matched-bs contrasts!
    em_dir = args.out_dir / "receipts" / "evalmath_preflight_receipts"
    evalmath: dict[str, Any] = {}
    for slug, ka, kb, ksham, tk, mk in (
        ("basil_W16_vs_W1_matched_bs16_t050_r2", "W16_bs16_ep60", "W1_bs16_ep60", "W16_lastonly_bs16_ep60", "t0.50", "_per_root_r2_s0"),
        ("basil_W16_vs_W1_matched_bs32_t050_r2", "W16_bs32_ep60", "W1_bs32_ep60", "W16_lastonly_bs32_ep60", "t0.50", "_per_root_r2_s0"),
        ("basil_W1_bs16_vs_bs32_t050_r2", "W1_bs16_ep60", "W1_bs32_ep60", "W16_bs32_ep60", "t0.50", "_per_root_r2_s0"),
        ("basil_W16_vs_W1_matched_bs16_t080_r2", "W16_bs16_ep60", "W1_bs16_ep60", "W16_lastonly_bs16_ep60", "t0.80", "_per_root_r2_s0"),
    ):
        ma, mb, ms = basil_grid[ka][mk][tk], basil_grid[kb][mk][tk], basil_grid[ksham][mk][tk]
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
        lo, hi = eval_stats.paired_root_bootstrap_ci(effs, n_boot=4000, seed=20261230)
        w, t, l, p = eval_stats.exact_two_sided_sign_p(effs)
        em["n_independent_roots"] = len(uids)
        em["paired_ci95"] = [round(lo, 4), round(hi, 4)]
        em["wins_ties_losses"] = [w, t, l]
        em["two_sided_sign_p"] = round(p, 6)
        evalmath[slug] = em

    out = {
        "schema_version": "bae_corpus_02.h2_batch_size_control.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "effective_n_rule": "independent_roots_only",
        "basil_n_train_plays": len(b_tr05),
        "basil_n_train_roots": len({m["root_id"] for m in bt_tr[2]}),
        "basil_n_dev_plays": len(bt_dv[1][0]),
        "basil_n_dev_roots": len({m["root_id"] for m in bt_dv[1][2]}),
        "basil_coda_grid": _strip_private(basil_grid),
        "basil_flat_observers": basil_flat,
        "qwen_coda_grid": _strip_private(qwen_grid),
        "evalmath_controls": evalmath,
    }
    write_json_atomic(args.out_dir / "receipts" / "h2_batch_size_control.json", out)

    print("\n=== BASIL-1B CODA BATCH-SIZE & STEP-COUNT CONTROL ===")
    for k, v in basil_grid.items():
        e = v["eval"]
        print(f"  {k:28s} bs={v['batch_size']:2d} ep={v['epochs']:3d} steps={v['total_opt_steps']:4d} | t0.50={e['t0.50']['r2']:.4f}/{e['t0.50']['inc_nmse']:.4f} | t0.20={e['t0.20']['r2']:.4f}/{e['t0.20']['inc_nmse']:.4f} | t0.80={e['t0.80']['r2']:.4f}/{e['t0.80']['inc_nmse']:.4f}")
    print("\n=== BASIL-1B FLAT OBSERVERS (SAE / BAE) ===")
    for k, v in basil_flat.items():
        e = v["eval"]
        print(f"  {k:28s} bs={v['batch_size']:2d} ep={v['epochs']:3d} steps={v['total_opt_steps']:4d} | t0.50={e['t0.50']['r2']:.4f}/{e['t0.50']['inc_nmse']:.4f} | t0.20={e['t0.20']['r2']:.4f}/{e['t0.20']['inc_nmse']:.4f} | t0.80={e['t0.80']['r2']:.4f}/{e['t0.80']['inc_nmse']:.4f}")
    print("\n=== QWEN CODA BATCH-SIZE CONTROL ===")
    for arm, ad in qwen_grid.items():
        for k, v in ad.items():
            e = v["eval"]["dev"]
            print(f"  {arm:12s} {k:16s} bs={v['batch_size']:2d} steps={v['total_opt_steps']:4d} | dev={e['r2']:.4f}/{e['inc_nmse']:.4f}")
    print("\n=== EVALMATH MATCHED-BS CONTROLS ===")
    for k, v in evalmath.items():
        print(f"  {k:40s} eff={v['mean_pilot_effect']:+.4f} {v['paired_ci95']} p={v['two_sided_sign_p']} gate={v['statistical_gate']} exit={v['strict_exit_code']}")


if __name__ == "__main__":
    main()
