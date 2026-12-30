#!/usr/bin/env python3
"""BAE-CORPUS-01 Dual-Clock Observer Bench for Native BF16 Basil-1B (`core_v0..v3`).

Evaluates matched observers on Basil-1B WITHOUT conflating the diffusion-step clock `d`
(`t in {0.20, 0.50, 0.80}`) and recurrent-visit clock `r` (`core_visit in {0, 1, 2, 3}`):
  - Fits & evaluates at fixed `t=0.50` across `core_v0..v3` (pure recurrent-visit slice).
  - Also evaluates cross-step transfer (`fit t=0.50 -> eval t=0.20 and t=0.80`).
  - Saves frozen Basil observer checkpoints + SHA-256 manifest entries + scores.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BAE02_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from observer_tournament import (  # noqa: E402
    SHUFFLED_PERM,
    ContextualCentipedeCoda,
    LoopedForwardBAE,
    PerVisitTopKSAE,
    _inc_nmse_per_item,
    _r2_per_item,
    count_params,
)
from refinery_guards import DEFAULT_STAGING_DIR, sha256_file, write_json_atomic  # noqa: E402


def _load_basil_split(arm_dir: Path, split: str, t_idx: int) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    hs_w, lbls, meta = [], [], []
    for npz_p in sorted((arm_dir / split).glob("shard_*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        # Sites 1..4 are core_v0..core_v3!
        hw = d["h_win_tr"][:, t_idx, 1:5, :, :].astype(np.float32)  # [B, 4, W, 2048]
        hs_w.append(hw)
        lbls.append(d["label_idx"].astype(np.int64))
        meta.extend(json.loads(npz_p.with_suffix(".meta.json").read_text(encoding="utf-8"))["rows"])
    return np.concatenate(hs_w, axis=0), np.concatenate(lbls, axis=0), meta


def run_basil_bench(staging: Path, epochs: int = 60, seed: int = 1101, device: str = "cuda") -> dict[str, Any] | None:
    arm_dir = staging / "shards" / "basil_1b"
    if not (arm_dir / "train").is_dir() or not (arm_dir / "dev").is_dir():
        return None
    xw_tr, y_tr, m_tr = _load_basil_split(arm_dir, "train", t_idx=1)  # t=0.50
    xw_02, y_02, m_02 = _load_basil_split(arm_dir, "dev", t_idx=0)    # t=0.20
    xw_05, y_05, m_05 = _load_basil_split(arm_dir, "dev", t_idx=1)    # t=0.50
    xw_08, y_08, m_08 = _load_basil_split(arm_dir, "dev", t_idx=2)    # t=0.80

    x_tr = xw_tr[:, :, -1, :]
    mu = x_tr.mean(axis=0, keepdims=True)
    scale = float(np.sqrt(np.mean((x_tr - mu) ** 2)) + 1e-8)

    def _nl(a: np.ndarray) -> np.ndarray:
        return (a[:, :, -1, :] - mu) / scale

    def _nw(a: np.ndarray) -> np.ndarray:
        return (a - mu[:, :, None, :]) / scale

    xn_tr = _nl(xw_tr)
    xn_02, xn_05, xn_08 = _nl(xw_02), _nl(xw_05), _nl(xw_08)
    xwn_tr = _nw(xw_tr)
    xwn_02, xwn_05, xwn_08 = _nw(xw_02), _nw(xw_05), _nw(xw_08)

    n_v, w_len, d_in = xn_tr.shape[1], xw_tr.shape[2], xn_tr.shape[2]
    yt = torch.tensor((y_tr == 0).astype(np.float32) * 2.0 - 1.0, device=device)
    xt = torch.tensor(xn_tr, device=device)
    xwt = torch.tensor(xwn_tr, device=device)

    obs_dir = staging / "observers" / "basil_1b" / "core_t050"
    obs_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    ckpts: list[dict[str, Any]] = []

    # 1. Coupled trajectory PCA control (256 B fp16).
    xf_tr = xn_tr.reshape(len(xn_tr), -1)
    _, _, vt = np.linalg.svd(xf_tr, full_matrices=False)
    k_p = min(128, vt.shape[0])
    U = vt[:k_p].astype(np.float32)
    pca_res = {}
    for lbl, xev in (("t0.50_in_step", xn_05), ("t0.20_xstep", xn_02), ("t0.80_xstep", xn_08)):
        z = (xev.reshape(len(xev), -1) @ U.T).astype(np.float16).astype(np.float32)
        xh = (z @ U).reshape(xev.shape)
        pca_res[lbl] = {"r2": round(float(np.mean(_r2_per_item(xev, xh))), 4), "inc_nmse": round(float(np.mean(_inc_nmse_per_item(xev, xh))), 4)}
    results["pca_traj"] = {"params": int(U.size), "wire_bytes": k_p * 2, "eval": pca_res}

    # 2. Neural matched observers (3 seeds for stability, never inflating N_roots).
    seeds = (seed, 2202, 3303)
    for mname in ("sae_per_visit", "bae_forward", "centipede_coda_ctx", "centipede_coda_last", "ctrl_shuffled_visit", "ctrl_permuted_label"):
        per_seed = []
        last_mod = None
        for sd in seeds:
            torch.manual_seed(sd)
            rng_sd = np.random.default_rng(sd)
            if mname == "sae_per_visit":
                mod: torch.nn.Module = PerVisitTopKSAE(d_in, n_v, 48, 12).to(device)
                lr = 3e-3
            elif mname in ("bae_forward", "ctrl_shuffled_visit"):
                mod = LoopedForwardBAE(d_in, 144).to(device)
                lr = 3e-3
            elif mname == "centipede_coda_ctx":
                mod = ContextualCentipedeCoda(d_in, n_v, w_len, d_model=80, n_heads=4, n_layers=2).to(device)
                lr = 1.5e-3
            elif mname == "ctrl_permuted_label":
                mod = LoopedForwardBAE(d_in, 144).to(device)
                lr = 3e-3
            else:
                mod = ContextualCentipedeCoda(d_in, n_v, 1, d_model=80, n_heads=4, n_layers=2).to(device)
                lr = 1.5e-3

            opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-4)
            xt_use = xt[:, list(SHUFFLED_PERM), :] if mname == "ctrl_shuffled_visit" else xt
            yt_use = yt[torch.tensor(rng_sd.permutation(len(xt)), dtype=torch.long, device=device)] if mname == "ctrl_permuted_label" else yt
            bs = min(16 if "ctx" in mname else 32, len(xt))
            t0 = time.perf_counter()
            for _ in range(epochs):
                mod.train()
                order = torch.randperm(len(xt), device=device)
                for st in range(0, len(xt), bs):
                    bi = order[st : st + bs]
                    opt.zero_grad()
                    xb = xt_use[bi]
                    if mname == "sae_per_visit":
                        xh, _ = mod(xb)
                        loss = ((xh - xb) ** 2).mean()
                    elif mname in ("bae_forward", "ctrl_shuffled_visit", "ctrl_permuted_label"):
                        xh, _, mh = mod(xb)
                        dt = xb[:, 1:] - xb[:, :-1]
                        dh = xh[:, 1:] - xh[:, :-1]
                        loss = ((xh - xb) ** 2).mean() + 0.5 * ((dh - dt) ** 2).mean() + 0.05 * ((mh - yt_use[bi]) ** 2).mean()
                    elif mname == "centipede_coda_ctx":
                        xh, _, _, mh = mod(xwt[bi], None)
                        dt = xb[:, 1:] - xb[:, :-1]
                        dh = xh[:, 1:] - xh[:, :-1]
                        loss = ((xh - xb) ** 2).mean() + 0.5 * ((dh - dt) ** 2).mean() + 0.05 * ((mh - yt[bi]) ** 2).mean()
                    else:
                        xh, _, _, mh = mod(xb.unsqueeze(2), None)
                        dt = xb[:, 1:] - xb[:, :-1]
                        dh = xh[:, 1:] - xh[:, :-1]
                        loss = ((xh - xb) ** 2).mean() + 0.5 * ((dh - dt) ** 2).mean() + 0.05 * ((mh - yt[bi]) ** 2).mean()
                    loss.backward()
                    opt.step()
                    if mname == "sae_per_visit":
                        mod.normalize_decoder_()
            tr_s = time.perf_counter() - t0
            mod.eval()
            ev_map = {}
            with torch.no_grad():
                for lbl, xev, xwev in (("t0.50_in_step", xn_05, xwn_05), ("t0.20_xstep", xn_02, xwn_02), ("t0.80_xstep", xn_08, xwn_08)):
                    t_e = torch.tensor(xev[:, list(SHUFFLED_PERM), :] if mname == "ctrl_shuffled_visit" else xev, device=device)
                    if mname == "sae_per_visit":
                        xh, _ = mod(t_e)
                    elif mname in ("bae_forward", "ctrl_shuffled_visit", "ctrl_permuted_label"):
                        xh, _, _ = mod(t_e)
                    elif mname == "centipede_coda_ctx":
                        xh, _, _, _ = mod(torch.tensor(xwev, device=device), None)
                    else:
                        xh, _, _, _ = mod(t_e.unsqueeze(2), None)
                    xh_np = xh.cpu().numpy()
                    if mname == "ctrl_shuffled_visit":
                        xh_np = xh_np[:, np.argsort(SHUFFLED_PERM), :]
                    ev_map[lbl] = {"r2": float(np.mean(_r2_per_item(xev, xh_np))), "inc_nmse": float(np.mean(_inc_nmse_per_item(xev, xh_np)))}
            per_seed.append((tr_s, ev_map))
            if sd == seed:
                cp = obs_dir / f"{mname}_s{seed}.pt"
                torch.save({"state_dict": mod.cpu().state_dict(), "method": mname, "arm": "basil_1b", "seed": seed, "mu": mu, "scale": scale}, cp)
                ckpts.append({"arm": "basil_1b", "slice": "core_t050", "method": mname, "seed": seed, "path": str(cp), "bytes": cp.stat().st_size, "params": count_params(mod), "sha256": sha256_file(cp)})
            last_mod = count_params(mod)
            del mod, opt
            torch.cuda.empty_cache()

        agg_ev = {}
        for lbl in ("t0.50_in_step", "t0.20_xstep", "t0.80_xstep"):
            r2s = [p[1][lbl]["r2"] for p in per_seed]
            ics = [p[1][lbl]["inc_nmse"] for p in per_seed]
            agg_ev[lbl] = {"r2": round(float(np.mean(r2s)), 4), "r2_std": round(float(np.std(r2s)), 4), "inc_nmse": round(float(np.mean(ics)), 4), "inc_nmse_std": round(float(np.std(ics)), 4)}
        results[mname] = {"params": last_mod, "n_seeds": len(seeds), "train_s": round(float(np.mean([p[0] for p in per_seed])), 3), "eval": agg_ev}

    out = {
        "schema_version": "bae_corpus_01.basil_dual_clock_observers.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "clock_note": "Fit on t=0.50 core_v0..v3; cross-step eval on t=0.20 and t=0.80 without merging diffusion and recurrent clocks.",
        "n_train_plays": len(m_tr),
        "n_train_roots": len({m["root_id"] for m in m_tr}),
        "n_dev_plays": len(m_05),
        "n_dev_roots": len({m["root_id"] for m in m_05}),
        "results": results,
        "saved_checkpoints": ckpts,
    }
    write_json_atomic(staging / "receipts" / "basil_observer_results.json", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", default=str(DEFAULT_STAGING_DIR))
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    res = run_basil_bench(Path(args.staging_dir), epochs=args.epochs, device="cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps({"ran": res is not None, "results": res["results"] if res else None}, indent=2))


if __name__ == "__main__":
    main()
