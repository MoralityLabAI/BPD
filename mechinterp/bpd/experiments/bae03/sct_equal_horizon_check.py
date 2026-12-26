#!/usr/bin/env python3
"""BAE-03 Equal Remaining-Visit Horizon Check (`Q1` vs `Q2` at EXACT [19,27,31,35] & [11,15,19,35]).

Runs 3-fold root-grouped CV across the exact same 27 observable train quads (108 plays;
18 train / 9 val quads per fold = 72 train / 36 val plays) comparing:
  - hybrid_sct_bae (mu + U z + D s, normalized Gramian, 256 B exact)
  - hybrid_sct_bae_nogramian (zero-weight Gramian, 256 B exact)
  - sae_shared (256 B exact)
  - sae_per_visit (256 B exact)
  - pca_traj (256 B exact)
  - pca_per_visit (256 B exact)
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

from run_sct_tournament import _apply_model, _fit_hybrid, _inc_nmse, _load_obs_split, _nmse  # noqa: E402
from sct_observers import (  # noqa: E402
    build_gramian_factor,
    fit_topk_dict,
    fit_weighted_trajectory_basis,
)


def _eval_fold(d_tr: dict[str, Any], d_va: dict[str, Any], device: str, seed: int) -> dict[str, dict[str, float]]:
    B, V, D = 256, 4, 1024
    # N_tr_plays = 72 -> cap k_traj <= 64 (strictly < 72!)
    kt_d, kt_h, ks_h = 64, 32, 48
    mu = d_tr["H"].mean(axis=0, keepdims=True)
    Xc = (d_tr["H"] - mu).reshape(len(d_tr["H"]), V * D)
    Wg, _ = build_gramian_factor(d_tr["vjp"], "normalized")

    mods = {}
    mh = _fit_hybrid(Xc, kt_h, ks_h, Wg, 1024, seed, device, B, D, V); mh["mu"] = mu; mods["hybrid_sct_bae"] = mh
    mhn = _fit_hybrid(Xc, kt_h, ks_h, None, 1024, seed, device, B, D, V); mhn["mu"] = mu; mods["hybrid_sct_bae_nogramian"] = mhn
    s_sh = fit_topk_dict(Xc.reshape(-1, D), 2048, 16, seed=seed + 1, device=device, steps=300)
    mods["sae_shared"] = {"kind": "sae_shared", "mu": mu, "sae": s_sh, "k_sparse": 64, "m_atoms": 2048, "budget_bytes": B}
    s_pv = [fit_topk_dict(Xc.reshape(-1, V, D)[:, v, :], 1024, 16, seed=seed + 10 + v, device=device, steps=300) for v in range(V)]
    mods["sae_per_visit"] = {"kind": "sae_pv", "mu": mu, "saes": s_pv, "k_pv_sparse": 16, "m_atoms": 1024, "budget_bytes": B}
    Pe, Ud = fit_weighted_trajectory_basis(Xc, kt_d, None, seed)
    mods["pca_traj_k64"] = {"kind": "dense", "mu": mu, "P_enc": Pe, "U_dec": Ud, "k_traj": kt_d, "budget_bytes": B}
    Us = [fit_weighted_trajectory_basis(Xc.reshape(-1, V, D)[:, v, :], 16, None, seed)[1] for v in range(V)]
    mods["pca_per_visit_k16"] = {"kind": "pca_pv", "mu": mu, "Us": Us, "k_traj": 64, "budget_bytes": B}

    out = {}
    for nm, art in mods.items():
        hh, bl = _apply_model(nm, art, d_va["H"], device)
        out[nm] = {"nmse": _nmse(d_va["H"], hh), "inc_nmse": _inc_nmse(d_va["H"], hh), "bytes_max": float(max(bl))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures-p02", type=Path, required=True)
    ap.add_argument("--fixtures-p03", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=HERE / "receipts" / "bae03_sct_equal_horizon_cv.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    srcs = {
        "rem_24_16_12_8_v19_35": {
            "30m_q1_ord": _load_obs_split(args.fixtures_p02 / "30m_q1_ord_train"),
            "30m_q2_ord": _load_obs_split(args.fixtures_p03 / "30m_q2_ord_alt_depth36"),
        },
        "rem_32_28_24_8_v11_35": {
            "30m_q1_ord": _load_obs_split(args.fixtures_p03 / "30m_q1_ord_alt_depth36"),
            "30m_q2_ord": _load_obs_split(args.fixtures_p02 / "30m_q2_ord_train"),
        },
    }
    common_q = sorted(set(srcs["rem_32_28_24_8_v11_35"]["30m_q1_ord"]["quad_ids"]))
    assert len(common_q) == 27

    res: dict[str, Any] = {
        "schema": "bae03-sct-equal-horizon-cv-v0.1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_common_obs_quads": 27,
        "budget_note": "tight_256B exact (N_tr=72/fold caps pca_traj at k_traj=64 [128B] and hybrid at (32,48) [256B]); zero diffusion clock invented.",
        "horizons": {},
    }
    for hkey, amap in srcs.items():
        res["horizons"][hkey] = {}
        for arm, dall in amap.items():
            print(f"[EQ-HORIZON] {hkey} {arm}", flush=True)
            fold_rows = []
            for f in range(3):
                vq = set(common_q[f::3])
                mv = np.array([q in vq for q in dall["quad_ids"]], dtype=bool)
                mc = np.isin(dall["quad_ids"], common_q)
                d_tr = {k: v[mc & (~mv)] for k, v in dall.items()}
                d_va = {k: v[mc & mv] for k, v in dall.items()}
                fold_rows.append(_eval_fold(d_tr, d_va, args.device, 1101 + f))
            agg = {}
            for nm in fold_rows[0]:
                agg[nm] = {
                    mk: round(float(np.mean([r[nm][mk] for r in fold_rows])), 5)
                    for mk in ("nmse", "inc_nmse", "bytes_max")
                }
            res["horizons"][hkey][arm] = agg
    res["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[EQ-HORIZON] Done in {res['runtime_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
