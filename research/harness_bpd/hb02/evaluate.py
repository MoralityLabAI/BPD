"""Phase 6: Evaluation gates, paired root bootstrap, Holm sign tests, and pinned EvalMath preflight.

Enforces EvalMath mechanistic-resolution rules:
  - Treats independent village worlds (n >= 64) as the independent unit.
  - Recurrent passes, contexts, depths, and training seeds on the same world are NEVER
    counted as additional independent worlds.
  - Invokes the pinned EvalMath preflight planner (814bc8f4bdac895f13c2811a204ba711503b8516,
    preflight.py blob bc45006d675378ab963aae42dd3270939e25e150) with --strict --report.
  - Keeps heldout_sealed=False (never opens sealed datasets or fabricates confirmation release).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


PINNED_EVALMATH_COMMIT = "814bc8f4bdac895f13c2811a204ba711503b8516"
PINNED_PREFLIGHT_BLOB_SHA = "bc45006d675378ab963aae42dd3270939e25e150"


def exact_one_sided_sign_p(effects: list[float]) -> dict[str, Any]:
    """Exact binomial sign test on non-zero paired world effects (H1: effect > 0)."""
    pos = sum(1 for x in effects if x > 1e-12)
    neg = sum(1 for x in effects if x < -1e-12)
    tied = len(effects) - pos - neg
    n_nz = pos + neg
    if n_nz == 0:
        p_val = 1.0
    else:
        p_val = sum(math.comb(n_nz, k) for k in range(pos, n_nz + 1)) / (2.0 ** n_nz)
    return {"positive": pos, "negative": neg, "tied": tied, "n_nonzero": n_nz, "p_one_sided": p_val}


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[name] = running_max
    return adj


def paired_world_bootstrap_ci(
    values: list[float],
    *,
    n_boot: int = 5000,
    seed: int = 20261210,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std(ddof=1)) if n > 1 else 0.0, 6),
        "ci95_low": round(float(np.quantile(means, 0.025)), 6),
        "ci95_high": round(float(np.quantile(means, 0.975)), 6),
    }


def aggregate_world_effects_across_seeds(
    per_seed_causal: list[dict[str, Any]],
    experiment_name: str,
) -> list[dict[str, Any]]:
    """Average repeated model-seed observations WITHIN each independent village world.

    Follows EvalMath/RV22-G discipline: multiple seeds evaluated on the same 64 worlds are
    repeated observations on each world; we compute exact rational world means across seeds
    (preserving 64 independent units, never inflating n_units to 64 * n_seeds!).
    """
    by_world: dict[str, dict[str, Any]] = {}
    for seed_res in per_seed_causal:
        exp = seed_res["experiments"][experiment_name]
        for row in exp["world_rows"]:
            wid = row["world_id"]
            slot = by_world.setdefault(
                wid,
                {"paired": [], "sham0": [], "sham1": [], "sham2": []},
            )
            slot["paired"].append(Fraction(row["paired_effect"]))
            sh = [Fraction(s) for s in row["sham_effects"]]
            slot["sham0"].append(sh[0])
            slot["sham1"].append(sh[1])
            slot["sham2"].append(sh[2])

    pilot_rows: list[dict[str, Any]] = []
    for wid in sorted(by_world):
        slot = by_world[wid]
        k = len(slot["paired"])
        mean_paired = sum(slot["paired"], Fraction(0)) / k
        mean_shams = [
            sum(slot["sham0"], Fraction(0)) / k,
            sum(slot["sham1"], Fraction(0)) / k,
            sum(slot["sham2"], Fraction(0)) / k,
        ]
        pilot_rows.append(
            {
                "unit_id": f"{experiment_name}:{wid}",
                "paired_effect": f"{mean_paired.numerator}/{mean_paired.denominator}",
                "sham_effects": [f"{s.numerator}/{s.denominator}" for s in mean_shams],
                "paired_effect_float": float(mean_paired),
                "worst_sham_float": max(abs(float(s)) for s in mean_shams),
                "n_seeds_averaged": k,
            }
        )
    return pilot_rows


def build_evalmath_pilot_spec(
    *,
    experiment_id: str,
    independent_unit: str,
    pilot_rows: list[dict[str, Any]],
    planned_comparisons: int = 1,
    scientific_min_effect: str = "0.08",
    target_effect: str = "0.20",
    measurement_resolution: str = "0.01",
    confirm_units_planned: int = 64,
    heldout_sealed: bool = False,
) -> dict[str, Any]:
    """Construct strict EvalMath/mechinterp-power-preflight/v1 input spec."""
    return {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": independent_unit,
        "alpha": "0.05",
        "scientific_min_effect": scientific_min_effect,
        "target_effect": target_effect,
        "measurement_resolution": measurement_resolution,
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": planned_comparisons,
        "confirm_units_planned": confirm_units_planned,
        "pilot_from_development_only": True,
        "heldout_sealed": heldout_sealed,
        "units_independent": True,
        "pilot": [
            {
                "unit_id": r["unit_id"],
                "paired_effect": r["paired_effect"],
                "sham_effects": r["sham_effects"],
            }
            for r in pilot_rows
        ],
    }


def run_pinned_evalmath_preflight(
    pilot_spec: dict[str, Any],
    *,
    evalmath_planner_path: Path,
    out_dir: Path,
    tag: str,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Execute pinned EvalMath preflight.py --strict --report and retain exact exit code & report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_path = out_dir / f"pilot_{tag}.json"
    report_path = out_dir / f"preflight_{tag}.json"
    pilot_path.write_text(json.dumps(pilot_spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Verify exact git blob hash if planner lives inside a git checkout
    planner_hash = None
    try:
        planner_hash = subprocess.check_output(
            ["git", "-C", str(evalmath_planner_path.parent), "hash-object", str(evalmath_planner_path)],
            text=True,
        ).strip()
    except Exception:
        planner_hash = None

    exe = python_exe or sys.executable
    proc = subprocess.run(
        [
            exe,
            str(evalmath_planner_path),
            "--pilot",
            str(pilot_path),
            "--strict",
            "--report",
            "--out",
            str(report_path),
        ],
        capture_output=True,
        text=True,
    )
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    return {
        "tag": tag,
        "evalmath_commit": PINNED_EVALMATH_COMMIT,
        "planner_blob_sha": planner_hash,
        "planner_hash_matched_pinned": planner_hash == PINNED_PREFLIGHT_BLOB_SHA,
        "strict_exit_code": int(proc.returncode),
        "stderr": proc.stderr.strip(),
        "report": report,
    }
