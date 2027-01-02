#!/usr/bin/env python3
"""Track 4: Strictly Separate BPD vs. BAE Audit Consolidation + Verbatim EvalMath Dev Preflight.

Runs purely on CPU (`sealed_reads = 0` for EvalMath!):
  1. Runs verbatim `evalmath_preflight.py` (git blob `bc45006d675378ab963aae42dd3270939e25e150`)
     strictly on development-only `cal + dev` roots (`N = 100 >= 59`) of `CF5-Fresh-02` for
     `FUSED_STATIC_LINEAR` vs `FIXED_DEPTH_SKIP` and `RESID_NORM_REUSE` using genuine matched shams.
  2. Consolidates the strictly separate BPD vs Temporal-BAE vs `CTRL_SHUFFLED_BAE` vs
     `FUSED_STATIC_LINEAR/MLP` audit across BOTH Qwen Q2 (`100M_Q2_ord`, `30M_Q2_ord`) and
     competent `Aleph-A-1B` into `receipts/bpd_vs_bae_separate_audit.json`.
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

from caterpillar_cache_02.bpd_bae_separate import apply_sequential_threshold_policy
from caterpillar_cache_02.fused_static_gate import FusedStaticLinearGate
from caterpillar_cache_02.qwen_fused_runner import BOUNDARY_GROSS_SAVED, BOUNDARY_VISITS

CACHE_DIR = Path.home() / ".gemini/antigravity/scratch/caterpillar_cache_02_banks"
RECEIPTS_DIR = SCRIPT_DIR / "receipts"
EVALMATH_DIR = RECEIPTS_DIR / "evalmath"
EVALMATH_SCRIPT = SCRIPT_DIR / "caterpillar_cache_02" / "evalmath_preflight.py"


def _fmt_dec(x: float) -> str:
    return f"{float(x):.6f}"


def _per_root_agr(meta: list[dict[str, Any]], preds: np.ndarray, full_p: np.ndarray) -> tuple[list[str], dict[str, float]]:
    roots = sorted({m["root_id"] for m in meta})
    r2i = {r: [i for i, m in enumerate(meta) if m["root_id"] == r] for r in roots}
    return roots, {r: float(np.mean(preds[r2i[r]] == full_p[r2i[r]])) for r in roots}


def _matched_baselines(meta: list[dict[str, Any]], full_p: np.ndarray, tail_p: np.ndarray, target_sav: float, seed: int) -> tuple[dict[str, float], dict[str, float]]:
    roots = sorted({m["root_id"] for m in meta})
    r2i = {r: [i for i, m in enumerate(meta) if m["root_id"] == r] for r in roots}
    N = len(full_p)
    dp = {0: full_p}
    for k, sv in enumerate(BOUNDARY_GROSS_SAVED):
        dp[int(sv)] = tail_p[:, k]
    t = float(np.clip(target_sav, 0.0, 16.0))
    lo = int(4 * (int(t) // 4))
    hi = min(16, lo + 4)
    wh = (t - lo) / 4.0 if hi > lo else 0.0
    wl = 1.0 - wh
    fix = {r: wl * float(np.mean(dp[lo][r2i[r]] == full_p[r2i[r]])) + wh * float(np.mean(dp[hi][r2i[r]] == full_p[r2i[r]])) for r in roots}
    rng = np.random.default_rng(seed)
    rnd_acc = np.zeros(len(roots), dtype=np.float64)
    for _ in range(200):
        pr = np.where(rng.random(N) < wh, dp[hi], dp[lo])
        for ri, r in enumerate(roots):
            rnd_acc[ri] += float(np.mean(pr[r2i[r]] == full_p[r2i[r]]))
    rnd_acc /= 200.0
    return fix, {r: float(rnd_acc[ri]) for ri, r in enumerate(roots)}


def run_evalmath_dev_preflight() -> dict[str, Any]:
    EVALMATH_DIR.mkdir(parents=True, exist_ok=True)
    for old in EVALMATH_DIR.glob("*.json"):
        old.unlink()

    K = len(BOUNDARY_VISITS)
    summary: dict[str, Any] = {
        "schema": "caterpillar_cache_02.evalmath_dev_preflight.v1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evalmath_script_pinned_sha1": "bc45006d675378ab963aae42dd3270939e25e150",
        "development_splits_used": ["cal", "dev"],
        "n_independent_dev_roots": 100,
        "sealed_reads": 0,
        "planned_confirmation_worlds": 120,
        "checkpoints": {},
    }

    for ckpt in ("100M_Q2_ord", "30M_Q2_ord"):
        banks, metas = [], []
        for sp in ("cal", "dev"):
            z = np.load(CACHE_DIR / f"cf5_{ckpt}_{sp}.npz")
            banks.append({k: z[k] for k in z.files})
            m = json.loads((CACHE_DIR / f"cf5_meta_{ckpt}_{sp}.json").read_text(encoding="utf-8"))
            for row in m:
                assert row["split"] in ("cal", "dev"), f"Sealed leak: {row['split']}"
            metas.extend(m)
        bank = {k: np.concatenate([b[k] for b in banks], axis=0) for k in banks[0]}
        fr = torch.load(CACHE_DIR / f"track1_frozen_{ckpt}.pt", weights_only=False)
        lin_g = FusedStaticLinearGate(K, fr["lin_meta"]["in_dim"])
        lin_g.load_state_dict(fr["lin_state_dict"])

        fp = (bank["full_margin"] >= 0).astype(int)
        r1 = (bank["reuse1_margin"] >= 0).astype(int)
        sk = (bank["skip_margin"] >= 0).astype(int)
        sc_lin = lin_g.predict_probs_np(bank["h_last"], bank["scalars_2d"])
        sc_rn = -bank["scalars_2d"][:, :, 0]
        taus = fr["taus"]

        ck_out: dict[str, Any] = {}
        for reg, tkey in [("budget_8v", "budget_8v_tau"), ("budget_12v", "budget_12v_tau")]:
            r_lin = apply_sequential_threshold_policy(sc_lin, [float(taus["FUSED_STATIC_LINEAR"][tkey])] * K, r1, fp, BOUNDARY_GROSS_SAVED)
            r_rn = apply_sequential_threshold_policy(sc_rn, [float(taus["RESID_NORM_REUSE"][tkey])] * K, r1, fp, BOUNDARY_GROSS_SAVED)
            msav = float(np.mean(r_lin["saved"]))
            roots, lin_agr = _per_root_agr(metas, r_lin["out_ok"], fp)
            _, rn_agr = _per_root_agr(metas, r_rn["out_ok"], fp)
            fix_sk, rnd_sk = _matched_baselines(metas, fp, sk, msav, seed=2028401)
            fix_r1, rnd_r1 = _matched_baselines(metas, fp, r1, msav, seed=2028402)

            reg_out = {}
            for cname, eff, sham in [
                ("vs_fixed_skip", {r: lin_agr[r] - fix_sk[r] for r in roots}, {r: [rnd_sk[r] - fix_sk[r]] for r in roots}),
                ("vs_resid_norm", {r: lin_agr[r] - rn_agr[r] for r in roots}, {r: [rnd_r1[r] - fix_r1[r]] for r in roots}),
            ]:
                exp_id = f"{ckpt}_{reg}_fused_linear_{cname}"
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
                    "pilot": [{"unit_id": r, "paired_effect": _fmt_dec(eff[r]), "sham_effects": [_fmt_dec(s) for s in sham[r]]} for r in roots],
                }
                pp = EVALMATH_DIR / f"{exp_id}_dev_pilot.json"
                op = EVALMATH_DIR / f"{exp_id}_preflight.json"
                pp.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8", newline="\n")
                proc = subprocess.run([sys.executable, str(EVALMATH_SCRIPT), "--pilot", str(pp), "--out", str(op)], capture_output=True, text=True)
                if proc.returncode != 0 or not op.is_file():
                    raise RuntimeError(f"evalmath failed: {proc.stderr}")
                res = json.loads(op.read_text(encoding="utf-8"))
                reg_out[cname] = {
                    "decision": res["decision"],
                    "pilot_observation": res["pilot_observation"],
                    "mean_pilot_effect": round(float(res["mean_pilot_effect"]), 6),
                    "upper_sham_quantile": round(float(res["upper_sham_quantile"]), 6) if res["upper_sham_quantile"] is not None else None,
                    "mechanistic_variation_floor": round(float(res["mechanistic_variation_floor"]), 6),
                    "approx_resolvable_effect": round(float(res["approx_resolvable_effect"]), 6) if res["approx_resolvable_effect"] is not None else None,
                    "approx_worlds_for_80pct_power": res["approx_worlds_for_80pct_power"],
                    "reasons": res["reasons"],
                }
                print(
                    f"  [EvalMath] {exp_id}: mean={res['mean_pilot_effect']:+.4f} shamQ95={res['upper_sham_quantile']:.4f} "
                    f"MDE@120={res['approx_resolvable_effect']:.4f} obs={res['pilot_observation']}",
                    flush=True,
                )
            ck_out[reg] = reg_out
        summary["checkpoints"][ckpt] = ck_out

    (RECEIPTS_DIR / "evalmath_dev_preflight_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n",
    )
    return summary


def consolidate_separate_bpd_bae_audit() -> None:
    q_p = RECEIPTS_DIR / "bpd_vs_bae_separate_qwen_cf5.json"
    a_p = RECEIPTS_DIR / "bpd_vs_bae_separate_aleph.json"
    merged = {
        "schema": "caterpillar_cache_02.bpd_vs_bae_separate_audit.v1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "separation_note": "Strictly isolated scientific comparison of BPD vs temporal BAE vs CTRL_SHUFFLED_BAE vs cheap FusedStaticLinear/MLP; never conflated with systems static-gate speedups.",
        "qwen_cf5_fresh_02": json.loads(q_p.read_text(encoding="utf-8")) if q_p.is_file() else None,
        "aleph_competent_02": json.loads(a_p.read_text(encoding="utf-8")) if a_p.is_file() else None,
    }
    (RECEIPTS_DIR / "bpd_vs_bae_separate_audit.json").write_text(
        json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n",
    )
    print("[Track 4] Wrote receipts/bpd_vs_bae_separate_audit.json", flush=True)


if __name__ == "__main__":
    run_evalmath_dev_preflight()
    consolidate_separate_bpd_bae_audit()
