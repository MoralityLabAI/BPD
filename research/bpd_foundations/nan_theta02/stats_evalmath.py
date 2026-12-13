"""Statistical analysis and EvalMath strict preflight integration for NAN-THETA-02."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def exact_mcnemar_two_sided(b_recover: int, c_regress: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (0->1 vs 1->0)."""
    n = int(b_recover) + int(c_regress)
    if n == 0:
        return 1.0
    k = min(int(b_recover), int(c_regress))
    # Sum_{i=0..k} C(n, i) * 2^(-n), doubled and capped at 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values across a family of hypotheses."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[name] = running_max
    return adj


def paired_bootstrap_ci(
    base_vec: Sequence[int],
    arm_vec: Sequence[int],
    n_boot: int = 10000,
    seed: int = 20261213,
) -> Tuple[float, float, float]:
    """Paired bootstrap 95% CI on mean(arm - base) over independent item roots."""
    b = np.asarray(base_vec, dtype=np.float64)
    a = np.asarray(arm_vec, dtype=np.float64)
    diff = a - b
    mean_d = float(diff.mean())
    n = len(diff)
    if n <= 1:
        return mean_d, mean_d, mean_d
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean_d, float(lo), float(hi)


def compare_arm_vs_base(
    base_items: List[Dict[str, object]],
    arm_items: List[Dict[str, object]],
    families: Sequence[str],
    retention_family: str = "clean_arith_retention",
) -> Dict[str, object]:
    """Compute exact per-eval and pooled paired metrics, McNemar, Holm-Bonferroni, and recovery/corruption."""
    b_map = {str(r["id"]): int(bool(r["correct"])) for r in base_items}
    a_map = {str(r["id"]): int(bool(r["correct"])) for r in arm_items}
    fam_map = {str(r["id"]): str(r["family"]) for r in base_items}

    per_eval: Dict[str, Dict[str, object]] = {}
    raw_p: Dict[str, float] = {}
    pooled_b: List[int] = []
    pooled_a: List[int] = []

    for fam in families:
        ids = sorted(i for i, f in fam_map.items() if f == fam and i in a_map)
        bv = [b_map[i] for i in ids]
        av = [a_map[i] for i in ids]
        pooled_b.extend(bv)
        pooled_a.extend(av)
        n = len(ids)
        b_rec = sum(1 for x, y in zip(bv, av) if x == 0 and y == 1)
        c_reg = sum(1 for x, y in zip(bv, av) if x == 1 and y == 0)
        both1 = sum(1 for x, y in zip(bv, av) if x == 1 and y == 1)
        both0 = sum(1 for x, y in zip(bv, av) if x == 0 and y == 0)
        p_val = exact_mcnemar_two_sided(b_rec, c_reg)
        mean_d, ci_lo, ci_hi = paired_bootstrap_ci(bv, av)
        raw_p[fam] = p_val
        per_eval[fam] = {
            "n": n,
            "base_correct": sum(bv),
            "arm_correct": sum(av),
            "base_acc": sum(bv) / max(n, 1),
            "arm_acc": sum(av) / max(n, 1),
            "delta_pp": mean_d * 100.0,
            "ci95_lo_pp": ci_lo * 100.0,
            "ci95_hi_pp": ci_hi * 100.0,
            "recover_0_to_1": b_rec,
            "regress_1_to_0": c_reg,
            "both_correct": both1,
            "both_wrong": both0,
            "mcnemar_p": p_val,
        }

    holm = holm_bonferroni(raw_p)
    for fam in families:
        per_eval[fam]["holm_p"] = holm[fam]
        per_eval[fam]["improved"] = bool(per_eval[fam]["delta_pp"] > 0.0)
        per_eval[fam]["sig_holm_05"] = bool(holm[fam] < 0.05 and per_eval[fam]["delta_pp"] > 0.0)
        per_eval[fam]["sig_raw_05"] = bool(per_eval[fam]["mcnemar_p"] < 0.05 and per_eval[fam]["delta_pp"] > 0.0)

    # Pooled across the 5 logic evals
    p_rec = sum(1 for x, y in zip(pooled_b, pooled_a) if x == 0 and y == 1)
    p_reg = sum(1 for x, y in zip(pooled_b, pooled_a) if x == 1 and y == 0)
    p_mcnemar = exact_mcnemar_two_sided(p_rec, p_reg)
    p_mean, p_lo, p_hi = paired_bootstrap_ci(pooled_b, pooled_a)

    # Clean retention check
    ret_ids = sorted(i for i, f in fam_map.items() if f == retention_family and i in a_map)
    ret_summary: Optional[Dict[str, object]] = None
    if ret_ids:
        rb = [b_map[i] for i in ret_ids]
        ra = [a_map[i] for i in ret_ids]
        r_rec = sum(1 for x, y in zip(rb, ra) if x == 0 and y == 1)
        r_reg = sum(1 for x, y in zip(rb, ra) if x == 1 and y == 0)
        rm, rlo, rhi = paired_bootstrap_ci(rb, ra)
        ret_summary = {
            "n": len(ret_ids),
            "base_acc": sum(rb) / len(ret_ids),
            "arm_acc": sum(ra) / len(ret_ids),
            "delta_pp": rm * 100.0,
            "ci95_lo_pp": rlo * 100.0,
            "ci95_hi_pp": rhi * 100.0,
            "recover_0_to_1": r_rec,
            "regress_1_to_0": r_reg,
            "mcnemar_p": exact_mcnemar_two_sided(r_rec, r_reg),
        }

    return {
        "n_evals_improved": sum(1 for fam in families if per_eval[fam]["improved"]),
        "n_evals_sig_raw_05": sum(1 for fam in families if per_eval[fam]["sig_raw_05"]),
        "n_evals_sig_holm_05": sum(1 for fam in families if per_eval[fam]["sig_holm_05"]),
        "pooled": {
            "n": len(pooled_b),
            "base_acc": sum(pooled_b) / max(len(pooled_b), 1),
            "arm_acc": sum(pooled_a) / max(len(pooled_a), 1),
            "delta_pp": p_mean * 100.0,
            "ci95_lo_pp": p_lo * 100.0,
            "ci95_hi_pp": p_hi * 100.0,
            "recover_0_to_1": p_rec,
            "regress_1_to_0": p_reg,
            "mcnemar_p": p_mcnemar,
        },
        "per_eval": per_eval,
        "retention": ret_summary,
    }


def run_evalmath_preflight(
    base_items: List[Dict[str, object]],
    arm_items: List[Dict[str, object]],
    sham_items: Optional[List[Dict[str, object]]],
    families: Sequence[str],
    out_dir: Path,
    evalmath_script: Path,
    arm_name: str,
    n_world_blocks: int = 16,
) -> Dict[str, object]:
    """Emit exact EvalMath v1 pilot.json (development-only, heldout_sealed=False) and run preflight --strict --report."""
    b_map = {str(r["id"]): int(bool(r["correct"])) for r in base_items}
    a_map = {str(r["id"]): int(bool(r["correct"])) for r in arm_items}
    s_map = {str(r["id"]): int(bool(r["correct"])) for r in (sham_items or base_items)}
    fam_map = {str(r["id"]): str(r["family"]) for r in base_items}

    # Partition heldout_dev items deterministically into disjoint stratified item-blocks (4 items x 5 families = 20 items/block)
    per_fam_ids = {fam: sorted(i for i, f in fam_map.items() if f == fam and i in a_map) for fam in families}
    min_len = min(len(v) for v in per_fam_ids.values()) if per_fam_ids else 0
    n_blocks = max(1, min(n_world_blocks, min_len))

    pilot_rows = []
    for blk in range(n_blocks):
        blk_ids = []
        for fam in families:
            ids = per_fam_ids[fam]
            s0 = (blk * len(ids)) // n_blocks
            s1 = ((blk + 1) * len(ids)) // n_blocks
            blk_ids.extend(ids[s0:s1])
        n_b = max(len(blk_ids), 1)
        eff = sum(a_map[i] - b_map[i] for i in blk_ids) / n_b
        sh_eff = sum(s_map[i] - b_map[i] for i in blk_ids) / n_b
        pilot_rows.append(
            {
                "unit_id": f"dev_block_{blk:02d}",
                "paired_effect": f"{eff:.6f}",
                "sham_effects": [f"{sh_eff:.6f}"],
            }
        )

    all_ids = [i for ids in per_fam_ids.values() for i in ids]
    obs_delta = sum(a_map[i] - b_map[i] for i in all_ids) / max(len(all_ids), 1)
    target_eff = max(0.05, min(0.50, round(max(obs_delta, 0.05), 4)))

    pilot_payload = {
        "schema_version": 1,
        "experiment_id": f"nan-theta02-{arm_name}",
        "independent_unit": "disjoint_stratified_logic_item_block_single_checkpoint_root",
        "alpha": "0.05",
        "scientific_min_effect": "0.03",
        "target_effect": f"{target_eff:.4f}",
        "measurement_resolution": f"{1.0 / max(len(all_ids), 1):.6f}",
        "sham_quantile": "0.90",
        "sham_confidence": "0.80",
        "planned_comparisons": len(families),
        "confirm_units_planned": 32,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": pilot_rows,
    }

    pilot_path = out_dir / f"evalmath_pilot_{arm_name}.json"
    pilot_path.write_text(json.dumps(pilot_payload, indent=2), encoding="utf-8")

    if not evalmath_script.is_file():
        return {"pilot_path": str(pilot_path), "available": False, "exit_code": None, "stdout": "", "stderr": "preflight.py not found"}

    cmd = [sys.executable, str(evalmath_script), "--pilot", str(pilot_path), "--strict", "--report"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    result = {
        "pilot_path": str(pilot_path),
        "available": True,
        "exit_code": int(proc.returncode),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }
    (out_dir / f"evalmath_report_{arm_name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
