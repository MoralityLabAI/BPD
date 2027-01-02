#!/usr/bin/env python3
"""Phase 3B: Genuine EvalMath schema-v1 Development Preflight (`N=100 >= 59` independent dev roots).

Runs the verbatim pinned `evalmath_preflight.py` (git blob `bc45006d675378ab963aae42dd3270939e25e150`)
strictly on development-only roots (`cal` 60 + `dev` 40 = 100 independent roots, ZERO reads of sealed
`confirm`), using genuine experimental matched-compute shams (`RANDOM_SKIP_MATCHED - FIXED_DEPTH_SKIP`
and `RANDOM_REUSE_MATCHED - FIXED_CATERPILLAR_REUSE`) rather than synthetic placeholders.

Produces valid `EvalMath/mechinterp-power-preflight/v1` receipts under `receipts/evalmath/` and
`receipts/evalmath_dev_preflight_summary.json`.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import datetime
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
torch.set_num_threads(1)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from caterpillar_cache_01.features_and_gates import (
    BOUNDARY_GROSS_SAVED,
    BOUNDARY_VISITS,
    BoundaryBAE,
    apply_sequential_threshold_policy,
)
from phase2_fit_and_freeze_gates import assemble_full_bpd_20d

CACHE_DIR = Path.home() / ".gemini/antigravity/scratch/caterpillar_cache_01_banks"
RECEIPTS_DIR = SCRIPT_DIR / "receipts"
EVALMATH_DIR = RECEIPTS_DIR / "evalmath"
EVALMATH_SCRIPT = SCRIPT_DIR / "caterpillar_cache_01" / "evalmath_preflight.py"


def _fmt_dec(x: float) -> str:
    return f"{float(x):.6f}"


def _matched_root_baselines(
    meta: list[dict[str, Any]],
    full_p: np.ndarray,
    reuse_p: np.ndarray,
    skip_p: np.ndarray,
    target_saved: float,
    mode: str,
    seed: int,
    n_draws: int = 200,
) -> tuple[list[str], dict[str, float], dict[str, float]]:
    roots = sorted({m["root_id"] for m in meta})
    root_to_idx: dict[str, list[int]] = {r: [] for r in roots}
    for i, m in enumerate(meta):
        root_to_idx[m["root_id"]].append(i)

    N = len(full_p)
    depth_preds: dict[int, np.ndarray] = {0: full_p}
    src = reuse_p if mode == "reuse" else skip_p
    for k, sv in enumerate(BOUNDARY_GROSS_SAVED):
        depth_preds[int(sv)] = src[:, k]

    t = float(np.clip(target_saved, 0.0, 16.0))
    lo_d = int(4 * (int(t) // 4))
    hi_d = min(16, lo_d + 4)
    w_hi = (t - lo_d) / 4.0 if hi_d > lo_d else 0.0
    w_lo = 1.0 - w_hi

    fixed_agr: dict[str, float] = {}
    for r in roots:
        idxs = root_to_idx[r]
        a_lo = float(np.mean(depth_preds[lo_d][idxs] == full_p[idxs]))
        a_hi = float(np.mean(depth_preds[hi_d][idxs] == full_p[idxs]))
        fixed_agr[r] = w_lo * a_lo + w_hi * a_hi

    rng = np.random.default_rng(seed)
    rand_acc = np.zeros(len(roots), dtype=np.float64)
    for _ in range(n_draws):
        pick_hi = rng.random(N) < w_hi
        pr = np.where(pick_hi, depth_preds[hi_d], depth_preds[lo_d])
        for ri, r in enumerate(roots):
            idxs = root_to_idx[r]
            rand_acc[ri] += float(np.mean(pr[idxs] == full_p[idxs]))
    rand_acc /= n_draws
    rand_agr = {r: float(rand_acc[ri]) for ri, r in enumerate(roots)}
    return roots, fixed_agr, rand_agr


def _per_root_agr(meta: list[dict[str, Any]], preds: np.ndarray, full_p: np.ndarray) -> dict[str, float]:
    roots = sorted({m["root_id"] for m in meta})
    root_to_idx: dict[str, list[int]] = {r: [] for r in roots}
    for i, m in enumerate(meta):
        root_to_idx[m["root_id"]].append(i)
    return {r: float(np.mean(preds[root_to_idx[r]] == full_p[root_to_idx[r]])) for r in roots}


def _load_dev_cal_combined(ckpt: str) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Strictly load ONLY non-sealed `cal` (60 roots) + `dev` (40 roots) = 100 independent roots."""
    banks = []
    metas: list[dict[str, Any]] = []
    for sp in ("cal", "dev"):
        z = np.load(CACHE_DIR / f"bank_{ckpt}_{sp}.npz")
        banks.append({k: z[k] for k in z.files})
        m = json.loads((CACHE_DIR / f"meta_{ckpt}_{sp}.json").read_text(encoding="utf-8"))
        for row in m:
            assert not str(row["root_id"]).startswith("confirm_"), f"Sealed leak detected: {row['root_id']}"
        metas.extend(m)
    merged = {k: np.concatenate([b[k] for b in banks], axis=0) for k in banks[0]}
    return merged, metas


def run_evalmath_dev_preflight() -> dict[str, Any]:
    EVALMATH_DIR.mkdir(parents=True, exist_ok=True)
    for old in EVALMATH_DIR.glob("*.json"):
        old.unlink()

    frozen_json = json.loads((RECEIPTS_DIR / "frozen_caterpillar_gates.json").read_text(encoding="utf-8"))

    summary: dict[str, Any] = {
        "schema": "caterpillar_cache_01.evalmath_dev_preflight_summary.v1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evalmath_script_pinned_sha1": "bc45006d675378ab963aae42dd3270939e25e150",
        "development_splits_used": ["cal", "dev"],
        "n_independent_dev_roots": 100,
        "sealed_reads": 0,
        "planned_confirmation_worlds": 120,
        "checkpoints": {},
    }

    for ckpt in ("100M_Q2_ord", "30M_Q2_ord"):
        bank, meta = _load_dev_cal_combined(ckpt)
        frozen = torch.load(CACHE_DIR / f"frozen_gate_models_{ckpt}.pt", weights_only=False)
        K = len(BOUNDARY_VISITS)
        N = len(meta)
        full_p = (bank["full_margin"] >= 0).astype(int)
        reuse_p = (bank[frozen["primary_reuse_key"]] >= 0).astype(int)
        skip_p = (bank["skip_margin"] >= 0).astype(int)

        probe_margins = np.zeros((N, K), dtype=np.float32)
        for pp in frozen["probe_params"]:
            k = int(pp["boundary_idx"])
            probe_margins[:, k] = (bank["h_last_all"][:, k, :].astype(np.float32) @ pp["w_eff"]) + float(pp["b_eff"])
        bpd_20d = assemble_full_bpd_20d(bank["bpd_raw"], probe_margins, bank["lens_margin"])

        m_bae = BoundaryBAE(in_dim=128, dict_dim=64, topk=16)
        m_bae.load_state_dict(frozen["bae_state_dict"])
        m_bae.eval()
        mu = np.asarray(frozen["bae_meta"]["norm_mean"], dtype=np.float32)[None, None, :]
        sd = np.asarray(frozen["bae_meta"]["norm_std"], dtype=np.float32)[None, None, :]
        xn = torch.from_numpy(((bank["bae_sketch"] - mu) / sd).astype(np.float32))
        bae_feat = m_bae.extract_boundary_features(xn)

        comb_feat = np.concatenate([bpd_20d, bae_feat], axis=-1)
        comb_sc = np.zeros((N, K), dtype=np.float32)
        for ck_info in frozen["frozen_clfs"]["BAE_BPD_COMBINED_REUSE"]:
            k = int(ck_info["k"])
            xs = (comb_feat[:, k, :] - ck_info["scaler_mean"]) / ck_info["scaler_scale"]
            logits = xs @ ck_info["coef"] + ck_info["intercept"]
            comb_sc[:, k] = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

        scores = {
            "BAE_BPD_COMBINED_REUSE": comb_sc,
            "RESID_NORM_REUSE": -bpd_20d[:, :, 0],
            "RESID_NORM_SKIP": -bpd_20d[:, :, 0],
        }
        taus = frozen_json["checkpoints"][ckpt]["policies"]

        ckpt_out: dict[str, Any] = {}
        for regime in ("budget_save_8v", "budget_save_12v"):
            tkey = f"{regime}_tau"
            res_cb = apply_sequential_threshold_policy(
                scores["BAE_BPD_COMBINED_REUSE"], [float(taus["BAE_BPD_COMBINED_REUSE"][tkey])] * K, reuse_p, full_p,
                gross_saved_k=BOUNDARY_GROSS_SAVED,
            )
            res_rn = apply_sequential_threshold_policy(
                scores["RESID_NORM_REUSE"], [float(taus["RESID_NORM_REUSE"][tkey])] * K, reuse_p, full_p,
                gross_saved_k=BOUNDARY_GROSS_SAVED,
            )
            mean_sav = float(np.mean(res_cb["net_saved"]))
            roots, fix_skip_agr, rand_skip_agr = _matched_root_baselines(
                meta, full_p, reuse_p, skip_p, mean_sav, "skip", seed=2027801,
            )
            _, fix_reuse_agr, rand_reuse_agr = _matched_root_baselines(
                meta, full_p, reuse_p, skip_p, mean_sav, "reuse", seed=2027802,
            )
            cb_agr = _per_root_agr(meta, res_cb["preds"], full_p)
            rn_agr = _per_root_agr(meta, res_rn["preds"], full_p)

            contrasts = {
                "vs_fixed_skip": (
                    {r: cb_agr[r] - fix_skip_agr[r] for r in roots},
                    {r: [rand_skip_agr[r] - fix_skip_agr[r]] for r in roots},
                ),
                "vs_resid_norm": (
                    {r: cb_agr[r] - rn_agr[r] for r in roots},
                    {r: [rand_reuse_agr[r] - fix_reuse_agr[r]] for r in roots},
                ),
            }

            reg_out: dict[str, Any] = {}
            for cname, (eff_map, sham_map) in contrasts.items():
                exp_id = f"{ckpt}_{regime}_baebpd_{cname}"
                spec = {
                    "schema_version": 1,
                    "experiment_id": exp_id,
                    "independent_unit": "root_id",
                    "alpha": "0.05",
                    "scientific_min_effect": "0.02",
                    "target_effect": "0.05",
                    "measurement_resolution": "0.005",
                    "sham_quantile": "0.95",
                    "sham_confidence": "0.95",
                    "planned_comparisons": 6,
                    "confirm_units_planned": 120,
                    "pilot_from_development_only": True,
                    "heldout_sealed": True,
                    "units_independent": True,
                    "pilot": [
                        {
                            "unit_id": r,
                            "paired_effect": _fmt_dec(eff_map[r]),
                            "sham_effects": [_fmt_dec(s) for s in sham_map[r]],
                        }
                        for r in roots
                    ],
                }
                pilot_p = EVALMATH_DIR / f"{exp_id}_dev_pilot.json"
                pref_p = EVALMATH_DIR / f"{exp_id}_preflight.json"
                pilot_p.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8", newline="\n")
                proc = subprocess.run(
                    [sys.executable, str(EVALMATH_SCRIPT), "--pilot", str(pilot_p), "--out", str(pref_p)],
                    capture_output=True, text=True, check=False,
                )
                if proc.returncode != 0 or not pref_p.is_file():
                    raise RuntimeError(f"evalmath_preflight failed for {exp_id}: rc={proc.returncode} {proc.stderr}")
                res = json.loads(pref_p.read_text(encoding="utf-8"))
                reg_out[cname] = {
                    "decision": res["decision"],
                    "verdict": res["verdict"],
                    "pilot_observation": res["pilot_observation"],
                    "statistical_gate": res["statistical_gate"],
                    "pilot_worlds": res["pilot_worlds"],
                    "planned_confirmation_worlds": res["planned_confirmation_worlds"],
                    "mean_pilot_effect": round(float(res["mean_pilot_effect"]), 6),
                    "pilot_world_sigma": round(float(res["pilot_world_sigma"]), 6),
                    "upper_sham_quantile": round(float(res["upper_sham_quantile"]), 6) if res["upper_sham_quantile"] is not None else None,
                    "mechanistic_variation_floor": round(float(res["mechanistic_variation_floor"]), 6),
                    "approx_worlds_for_80pct_power": res["approx_worlds_for_80pct_power"],
                    "approx_resolvable_effect": round(float(res["approx_resolvable_effect"]), 6) if res["approx_resolvable_effect"] is not None else None,
                    "reasons": res["reasons"],
                }
                print(
                    f"  [EvalMath] {exp_id}: {res['decision']} | mean={res['mean_pilot_effect']:+.4f} "
                    f"floor={res['mechanistic_variation_floor']:.4f} shamQ95={res['upper_sham_quantile']:.4f} "
                    f"reqN={res['approx_worlds_for_80pct_power']} <= 120 | reasons={res['reasons']}",
                    flush=True,
                )
            ckpt_out[regime] = reg_out
        summary["checkpoints"][ckpt] = ckpt_out

    out_p = RECEIPTS_DIR / "evalmath_dev_preflight_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[Phase 3B] Wrote {out_p}", flush=True)
    return summary


if __name__ == "__main__":
    run_evalmath_dev_preflight()
