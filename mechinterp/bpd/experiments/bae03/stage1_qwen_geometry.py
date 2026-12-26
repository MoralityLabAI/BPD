#!/usr/bin/env python3
"""Stage-1 Basil-01-Style Geometric Diagnostics on Frozen Qwen3.5-0.8B (Stock, Q1, Q2).

Reports exact comparable geometry (ZERO diffusion clock invented for autoregressive Qwen!):
  - Per-visit RMS, excess kurtosis, Hoyer sparsity, effective rank
  - Stacked 4-visit trajectory rank & redundancy ratio (`sum(rank_v) / rank_stacked`)
  - Recurrent-visit variance split (mean-visit vs residual variance)
  - Cross-visit linear cosine & readout anisotropy (`PC1` vs radial TV proxy via |dw|)
  - Both role-matched AND equal remaining-visit horizons (`alt_depth36`)!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
BAE02_DIR = HERE.parent / "bae02"
if str(BAE02_DIR) not in sys.path:
    sys.path.insert(0, str(BAE02_DIR))

from fixture_extractor import verify_and_load_fixture_dir  # noqa: E402


def _eff_rank(X: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    e = s ** 2
    p = e / (np.sum(e) + 1e-12)
    return float(np.exp(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0)))))


def _excess_kurtosis(X: np.ndarray) -> float:
    # Average per-coordinate excess kurtosis across samples (matching Basil BAE-01!).
    mu = X.mean(axis=0, keepdims=True)
    xc = X - mu
    var = np.mean(xc ** 2, axis=0)
    m4 = np.mean(xc ** 4, axis=0)
    good = var > 1e-10
    if not np.any(good):
        return 0.0
    return float(np.mean(m4[good] / (var[good] ** 2) - 3.0))


def _hoyer(X: np.ndarray) -> float:
    D = X.shape[1]
    l1 = np.sum(np.abs(X), axis=1)
    l2 = np.linalg.norm(X, axis=1) + 1e-12
    sq = np.sqrt(float(D))
    return float(np.mean((sq - l1 / l2) / (sq - 1.0)))


def analyze_arm_geometry(fdir: Path, label: str, *, obs_only: bool = True) -> dict[str, Any]:
    man = json.loads((fdir / "fixture_manifest.json").read_text(encoding="utf-8"))
    arr = verify_and_load_fixture_dir(fdir)
    H = arr["H"].astype(np.float64)
    if obs_only:
        m = np.array([bool(r["observable_support"]) for r in man["play_meta"]], dtype=bool)
        H = H[m]
    N, V, D = H.shape
    visits = []
    sum_r = 0.0
    total_visits = int(man.get("num_visits", 24 if "stock" in label else 44))
    for v in range(V):
        Hv = H[:, v, :]
        er = _eff_rank(Hv)
        sum_r += er
        # Across-channel excess kurtosis (raw = outlier channels in mean; centered = dynamic outliers!)
        xr = Hv - Hv.mean(axis=1, keepdims=True)
        k_raw_d = float(np.mean(np.mean(xr ** 4, axis=1) / (np.mean(xr ** 2, axis=1) ** 2 + 1e-12) - 3.0))
        Hc = Hv - Hv.mean(axis=0, keepdims=True)
        xc = Hc - Hc.mean(axis=1, keepdims=True)
        k_ctr_d = float(np.mean(np.mean(xc ** 4, axis=1) / (np.mean(xc ** 2, axis=1) ** 2 + 1e-12) - 3.0))
        pv_idx = int(man["probe_visits"][v])
        rem_v = int(man["remaining_visits"][v]) if "remaining_visits" in man else (total_visits - 1 - pv_idx)
        visits.append({
            "visit_idx": pv_idx,
            "phys_layer": int(man["probe_physical_layers"][v]),
            "remaining_visits": rem_v,
            "rms_mean": round(float(np.mean(np.sqrt(np.mean(Hv ** 2, axis=1)))), 4),
            "l2_norm_mean": round(float(np.mean(np.linalg.norm(Hv, axis=1))), 4),
            "excess_kurtosis_per_coord": round(_excess_kurtosis(Hv), 2),
            "excess_kurtosis_raw_across_D": round(k_raw_d, 2),
            "excess_kurtosis_centered_across_D": round(k_ctr_d, 2),
            "hoyer_sparsity": round(_hoyer(Hv), 4),
            "effective_rank": round(er, 2),
        })
    stacked_rank = _eff_rank(H.reshape(N, V * D))
    # Trajectory variance decomposition: recurrent-visit main effect vs token×visit residual.
    mu_all = H.mean(axis=(0, 1), keepdims=True)
    mu_v = H.mean(axis=0, keepdims=True)
    ss_tot = float(np.sum((H - mu_all) ** 2)) + 1e-12
    ss_visit = float(np.sum((mu_v - mu_all) ** 2) * N)
    return {
        "label": label,
        "architecture_clock": "recurrent_visit_only_no_diffusion_clock",
        "n_plays": int(N),
        "visits": visits,
        "sum_single_visit_ranks": round(sum_r, 2),
        "stacked_4visit_effective_rank": round(stacked_rank, 2),
        "trajectory_redundancy_ratio": round(sum_r / max(stacked_rank, 1e-6), 3),
        "visit_main_effect_var_frac": round(ss_visit / ss_tot, 4),
        "token_x_visit_residual_var_frac": round(1.0 - ss_visit / ss_tot, 4),
    }


def main() -> int:
    root_p02 = Path(sys.argv[1])
    root_p03 = Path(sys.argv[2])
    out_p = Path(sys.argv[3])
    res = {
        "schema": "bae03-stage1-qwen-geometry-vs-basil-prior-v0.1",
        "basil_bae01_prior": {
            "source_pin": "da63520fbf4af789da38ca18f725269663fd3712",
            "core_excess_kurtosis_range": [740.92, 782.08],
            "core_hoyer_sparsity_range": [0.5496, 0.5543],
            "core_effective_rank_range": [31.04, 32.87],
            "core_trajectory_redundancy_ratio": 3.56,
            "note": "Read-only prior from Basil BAE-01 VERDICT.md; Basil confirmation cohort NOT reopened.",
        },
        "arms": {
            "stock_qwen08b_dev": analyze_arm_geometry(root_p02 / "stock_qwen08b_dev", "stock_24v_adj_12_15"),
            "30m_q1_ord_dev_v19_35": analyze_arm_geometry(root_p02 / "30m_q1_ord_dev", "q1_44v_rem24_16_12_8"),
            "30m_q2_ord_dev_v11_35": analyze_arm_geometry(root_p02 / "30m_q2_ord_dev", "q2_44v_rem32_28_24_8"),
            "30m_q1_ord_alt_v11_35": analyze_arm_geometry(root_p03 / "30m_q1_ord_alt_depth36", "q1_44v_rem32_28_24_8_alt36"),
            "30m_q2_ord_alt_v19_35": analyze_arm_geometry(root_p03 / "30m_q2_ord_alt_depth36", "q2_44v_rem24_16_12_8_alt36"),
        },
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    for k, v in res["arms"].items():
        ks = [x["excess_kurtosis_raw_across_D"] for x in v["visits"]]
        kc = [x["excess_kurtosis_centered_across_D"] for x in v["visits"]]
        hs = [x["hoyer_sparsity"] for x in v["visits"]]
        rs = [x["effective_rank"] for x in v["visits"]]
        print(f"{k:26s} kurt_rawD={ks} kurt_ctrD={kc} hoyer={hs} erank={rs} ratio={v['trajectory_redundancy_ratio']} visit_var={v['visit_main_effect_var_frac']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
