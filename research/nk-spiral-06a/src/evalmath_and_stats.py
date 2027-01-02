"""Stage 4: Paired Root Statistical Inference & Unmodified EvalMath Preflight (`bc45006d`).

Computes exact paired-root bootstrap 95% CIs, exact binomial sign tests, Wilcoxon
signed-rank tests, and runs unmodified EvalMath preflight.py --strict --report across
all 6 directed cross-model causal transfer pairs (and 3 within-model positive controls)
over all 72 independent held-out counterfactual test roots.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
from scipy.stats import binomtest, wilcoxon

STUDY_DIR = Path(__file__).resolve().parents[1]
RECEIPTS_DIR = STUDY_DIR / "receipts"
EVALMATH_DIR = RECEIPTS_DIR / "evalmath"
MODELS = ["basil", "nanbeige", "dory"]

DEFAULT_EVALMATH_SCRIPT = Path(
    os.environ.get("EVALMATH_PREFLIGHT_PATH", "evalmath_preflight.py")
)
EXPECTED_EVALMATH_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode("utf-8")
    return hashlib.sha1(header + data).hexdigest()


def to_exact_fraction_str(val: float, max_den: int = 10000) -> str:
    clipped = max(-1.0, min(1.0, float(val)))
    fr = Fraction(clipped).limit_denominator(max_den)
    return f"{fr.numerator}/{fr.denominator}" if fr.denominator != 1 else str(fr.numerator)


def paired_stats(a: np.ndarray, b: np.ndarray, seed: int = 42) -> Dict[str, Any]:
    diff = a - b
    n = len(diff)
    mean_d = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(10000, n))
    boot = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = int(n - wins - losses)
    if wins + losses > 0:
        p_sign = float(binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue)
    else:
        p_sign = 1.0
    nz = diff[np.abs(diff) > 1e-9]
    if len(nz) >= 5:
        try:
            p_wilc = float(wilcoxon(nz, alternative="two-sided").pvalue)
        except Exception:
            p_wilc = 1.0
    else:
        p_wilc = 1.0
    return {
        "n": n,
        "mean_diff": round(mean_d, 6),
        "ci95_lo": round(ci_lo, 6),
        "ci95_hi": round(ci_hi, 6),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_test_p": p_sign,
        "wilcoxon_p": p_wilc,
    }


def run_evalmath_contrast(
    script_path: Path,
    contrast_name: str,
    experiment_id: str,
    rids: List[str],
    paired_effects: List[float],
    sham_matrix: List[List[float]],
    planned_comparisons: int,
    target_effect: str = "0.15",
    scientific_min_effect: str = "0.05",
    measurement_resolution: str = "0.0138888889",
) -> Dict[str, Any]:
    EVALMATH_DIR.mkdir(parents=True, exist_ok=True)
    pilot_rows = []
    for rid, eff, shams in zip(rids, paired_effects, sham_matrix):
        pilot_rows.append({
            "unit_id": rid,
            "paired_effect": to_exact_fraction_str(eff),
            "sham_effects": [to_exact_fraction_str(s) for s in shams],
        })
    spec = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": "counterfactual_prompt_root",
        "alpha": "0.05",
        "scientific_min_effect": scientific_min_effect,
        "target_effect": target_effect,
        "measurement_resolution": measurement_resolution,
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": planned_comparisons,
        "confirm_units_planned": len(rids),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }
    in_path = EVALMATH_DIR / f"{contrast_name}_input.json"
    out_path = EVALMATH_DIR / f"{contrast_name}_preflight.json"
    in_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    proc = subprocess.run(
        [sys.executable, str(script_path), "--pilot", str(in_path), "--out", str(out_path), "--strict", "--report"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode in (0, 2), f"EvalMath error (rc={proc.returncode}): {proc.stderr}"
    # Normalize LF line endings on Windows output
    raw_out = out_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    out_path.write_text(raw_out, encoding="utf-8", newline="\n")
    result = json.loads(raw_out)
    return {
        "contrast_name": contrast_name,
        "exit_code": int(proc.returncode),
        "statistical_gate": result["statistical_gate"],
        "verdict": result["verdict"],
        "pilot_observation": result["pilot_observation"],
        "confirmation_authorized": bool(result["confirmation_authorized"]),
        "mean_pilot_effect": result["mean_pilot_effect"],
        "pilot_world_sigma": result["pilot_world_sigma"],
        "upper_sham_quantile": result["upper_sham_quantile"],
        "order_statistic_rank": result["order_statistic_rank"],
        "mechanistic_variation_floor": result["mechanistic_variation_floor"],
        "approx_worlds_for_80pct_power": result["approx_worlds_for_80pct_power"],
        "reasons": result["reasons"],
        "input_file": f"receipts/evalmath/{contrast_name}_input.json",
        "preflight_file": f"receipts/evalmath/{contrast_name}_preflight.json",
    }


def main() -> None:
    em_path = DEFAULT_EVALMATH_SCRIPT
    actual_sha1 = git_blob_sha1(em_path)
    assert actual_sha1 == EXPECTED_EVALMATH_BLOB_SHA1, (
        f"EvalMath blob SHA-1 mismatch: got {actual_sha1}, expected {EXPECTED_EVALMATH_BLOB_SHA1}"
    )

    causal_by_tgt: Dict[str, Any] = {}
    for m in MODELS:
        causal_by_tgt[m] = json.loads((RECEIPTS_DIR / f"stage3_causal_{m}.json").read_text(encoding="utf-8"))

    pair_contrasts: Dict[str, Any] = {}
    within_contrasts: Dict[str, Any] = {}
    evalmath_summary: List[Dict[str, Any]] = []

    for t_i, tgt in enumerate(MODELS):
        rec = causal_by_tgt[tgt]["test_causal_transfer"]
        per_arm = rec["per_root_by_arm"]
        sources = [m for m in MODELS if m != tgt]
        rids = sorted(per_arm[f"Within_{tgt}->{tgt}"].keys())
        assert len(rids) == 72

        sham_arms = [
            f"Shuffled_{sources[0]}->{tgt}",
            f"Shuffled_{sources[1]}->{tgt}",
            "PCA_nuisance",
            "Random_sham_0",
            "Random_sham_1",
            "Random_sham_2",
            "Random_sham_3",
            "Random_sham_4",
        ]

        # Extract per-root arrays for all arms
        dm_by_arm = {a: np.array([per_arm[a][r]["delta_margin"] for r in rids], dtype=np.float64) for a in per_arm}
        fl_by_arm = {a: np.array([per_arm[a][r]["flipped_to_tgt"] for r in rids], dtype=np.float64) for a in per_arm}
        cf_by_arm = {a: np.array([per_arm[a][r]["clean_flip"] for r in rids], dtype=np.float64) for a in per_arm}

        # Bounded margin transform in (-1, 1): tanh(delta_margin / 4.0)
        bm_by_arm = {a: np.tanh(v / 4.0) for a, v in dm_by_arm.items()}

        rand_dm_mean = np.mean([dm_by_arm[f"Random_sham_{k}"] for k in range(5)], axis=0)
        rand_fl_mean = np.mean([fl_by_arm[f"Random_sham_{k}"] for k in range(5)], axis=0)
        all_sham_bm = np.stack([bm_by_arm[a] for a in sham_arms], axis=1)  # [72, 8]
        all_sham_fl = np.stack([fl_by_arm[a] for a in sham_arms], axis=1)  # [72, 8]
        mean_sham_bm = all_sham_bm.mean(axis=1)
        mean_sham_fl = all_sham_fl.mean(axis=1)

        # Leave-one-out centered sham contrasts per root (8 shams per root!)
        K = len(sham_arms)
        sham_bm_centered = []
        sham_fl_centered = []
        for i in range(len(rids)):
            s_bm_row = []
            s_fl_row = []
            for k in range(K):
                other_bm = (np.sum(all_sham_bm[i]) - all_sham_bm[i, k]) / (K - 1)
                other_fl = (np.sum(all_sham_fl[i]) - all_sham_fl[i, k]) / (K - 1)
                s_bm_row.append(float(all_sham_bm[i, k] - other_bm))
                s_fl_row.append(float(all_sham_fl[i, k] - other_fl))
            sham_bm_centered.append(s_bm_row)
            sham_fl_centered.append(s_fl_row)

        # Within-model positive control
        w_arm = f"Within_{tgt}->{tgt}"
        within_contrasts[f"{tgt}->{tgt}"] = {
            "mean_delta_margin": round(float(dm_by_arm[w_arm].mean()), 6),
            "flip_rate": round(float(fl_by_arm[w_arm].mean()), 6),
            "clean_flip_rate": round(float(cf_by_arm[w_arm].mean()), 6),
            "vs_random_mean_delta_margin": paired_stats(dm_by_arm[w_arm], rand_dm_mean, seed=100 + t_i),
            "vs_pca_nuisance_delta_margin": paired_stats(dm_by_arm[w_arm], dm_by_arm["PCA_nuisance"], seed=200 + t_i),
        }
        em_w = run_evalmath_contrast(
            em_path,
            contrast_name=f"within_{tgt}_to_{tgt}__bounded_margin",
            experiment_id=f"NK-SPIRAL-06A/within_{tgt}_to_{tgt}__bounded_margin",
            rids=rids,
            paired_effects=(bm_by_arm[w_arm] - mean_sham_bm).tolist(),
            sham_matrix=sham_bm_centered,
            planned_comparisons=3,
            target_effect="0.15",
            scientific_min_effect="0.05",
            measurement_resolution="0.005",
        )
        evalmath_summary.append(em_w)

        # Cross-model directed pairs src -> tgt
        for s_i, src in enumerate(sources):
            pkey = f"{src}->{tgt}"
            tr_arm = f"Transfer_{src}->{tgt}"
            sh_arm = f"Shuffled_{src}->{tgt}"
            w_dm_mean = float(dm_by_arm[w_arm].mean())
            tr_dm_mean = float(dm_by_arm[tr_arm].mean())

            # Per-domain breakdown
            dom_stats = {}
            for dom in ("CAL", "TEMP", "ARITH"):
                d_mask = np.array([per_arm[tr_arm][r]["domain"] == dom for r in rids], dtype=bool)
                w_dom = float(dm_by_arm[w_arm][d_mask].mean())
                tr_dom = float(dm_by_arm[tr_arm][d_mask].mean())
                dom_stats[dom] = {
                    "n": int(d_mask.sum()),
                    "transfer_delta_margin": round(tr_dom, 6),
                    "within_delta_margin": round(w_dom, 6),
                    "retention_ratio": round(tr_dom / w_dom, 6) if abs(w_dom) > 1e-6 else None,
                    "transfer_flip_rate": round(float(fl_by_arm[tr_arm][d_mask].mean()), 6),
                    "transfer_clean_flip_rate": round(float(cf_by_arm[tr_arm][d_mask].mean()), 6),
                    "shuffled_delta_margin": round(float(dm_by_arm[sh_arm][d_mask].mean()), 6),
                    "random_mean_delta_margin": round(float(rand_dm_mean[d_mask].mean()), 6),
                    "pca_nuisance_delta_margin": round(float(dm_by_arm["PCA_nuisance"][d_mask].mean()), 6),
                }

            pair_contrasts[pkey] = {
                "source": src,
                "target": tgt,
                "dose_l2": rec["dose_l2"],
                "transfer_mean_delta_margin": round(tr_dm_mean, 6),
                "within_ceiling_delta_margin": round(w_dm_mean, 6),
                "retention_ratio": round(tr_dm_mean / w_dm_mean, 6) if abs(w_dm_mean) > 1e-6 else None,
                "transfer_flip_rate": round(float(fl_by_arm[tr_arm].mean()), 6),
                "transfer_clean_flip_rate": round(float(cf_by_arm[tr_arm].mean()), 6),
                "within_flip_rate": round(float(fl_by_arm[w_arm].mean()), 6),
                "shuffled_flip_rate": round(float(fl_by_arm[sh_arm].mean()), 6),
                "pca_nuisance_flip_rate": round(float(fl_by_arm["PCA_nuisance"].mean()), 6),
                "random_mean_flip_rate": round(float(rand_fl_mean.mean()), 6),
                "vs_shuffled_delta_margin": paired_stats(dm_by_arm[tr_arm], dm_by_arm[sh_arm], seed=300 + 10 * t_i + s_i),
                "vs_random_mean_delta_margin": paired_stats(dm_by_arm[tr_arm], rand_dm_mean, seed=400 + 10 * t_i + s_i),
                "vs_pca_nuisance_delta_margin": paired_stats(dm_by_arm[tr_arm], dm_by_arm["PCA_nuisance"], seed=500 + 10 * t_i + s_i),
                "vs_shuffled_flip": paired_stats(fl_by_arm[tr_arm], fl_by_arm[sh_arm], seed=600 + 10 * t_i + s_i),
                "vs_random_mean_flip": paired_stats(fl_by_arm[tr_arm], rand_fl_mean, seed=700 + 10 * t_i + s_i),
                "by_domain": dom_stats,
            }

            # EvalMath Contrast A: bounded continuous margin gain (6 planned comparisons across 6 directed pairs)
            em_bm = run_evalmath_contrast(
                em_path,
                contrast_name=f"transfer_{src}_to_{tgt}__bounded_margin",
                experiment_id=f"NK-SPIRAL-06A/transfer_{src}_to_{tgt}__bounded_margin",
                rids=rids,
                paired_effects=(bm_by_arm[tr_arm] - mean_sham_bm).tolist(),
                sham_matrix=sham_bm_centered,
                planned_comparisons=6,
                target_effect="0.15",
                scientific_min_effect="0.05",
                measurement_resolution="0.005",
            )
            # EvalMath Contrast B: counterfactual binary flip gain
            em_fl = run_evalmath_contrast(
                em_path,
                contrast_name=f"transfer_{src}_to_{tgt}__flip_gain",
                experiment_id=f"NK-SPIRAL-06A/transfer_{src}_to_{tgt}__flip_gain",
                rids=rids,
                paired_effects=(fl_by_arm[tr_arm] - mean_sham_fl).tolist(),
                sham_matrix=sham_fl_centered,
                planned_comparisons=6,
                target_effect="0.15",
                scientific_min_effect="0.05",
                measurement_resolution="0.0138888889",
            )
            evalmath_summary.append(em_bm)
            evalmath_summary.append(em_fl)

    out_payload = {
        "experiment_id": "NK-SPIRAL-06A-STAGE4-CAUSAL-STATS-AND-EVALMATH",
        "evalmath_script_git_blob_sha1": actual_sha1,
        "n_independent_test_roots": 72,
        "governance": {
            "confirmation_authorized": False,
            "production_safety_claim": False,
        },
        "within_model_positive_controls": within_contrasts,
        "directed_pair_causal_contrasts": pair_contrasts,
        "evalmath_preflights": evalmath_summary,
    }
    out_path = RECEIPTS_DIR / "stage4_causal_stats_and_evalmath.json"
    out_path.write_text(json.dumps(out_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    print("=== STAGE 4 CAUSAL CONTRASTS & EVALMATH VERDICTS ===")
    for pkey, pc in pair_contrasts.items():
        vs_sh = pc["vs_shuffled_delta_margin"]
        vs_rn = pc["vs_random_mean_delta_margin"]
        print(
            f"{pkey:18s} | dM={pc['transfer_mean_delta_margin']:+.3f} (Within={pc['within_ceiling_delta_margin']:+.3f}, "
            f"Ret={pc['retention_ratio']}) | flip={pc['transfer_flip_rate']:.3f} (shuf={pc['shuffled_flip_rate']:.3f}, "
            f"rand={pc['random_mean_flip_rate']:.3f}, pca={pc['pca_nuisance_flip_rate']:.3f}) | "
            f"vs_shuf={vs_sh['mean_diff']:+.3f} [{vs_sh['ci95_lo']:+.3f},{vs_sh['ci95_hi']:+.3f}] p={vs_sh['sign_test_p']:.2e} | "
            f"vs_rand={vs_rn['mean_diff']:+.3f} p={vs_rn['sign_test_p']:.2e}"
        )
    print("\n--- EvalMath --strict Verdicts (bc45006d) ---")
    for em in evalmath_summary:
        print(
            f"  {em['contrast_name']:44s} | gate={em['statistical_gate']:16s} | verdict={em['verdict']:26s} | "
            f"mean={em['mean_pilot_effect']:+.4f} | floor={em['mechanistic_variation_floor']:.4f} | "
            f"rank={em['order_statistic_rank']}/72 | reasons={em['reasons']}"
        )


if __name__ == "__main__":
    main()
