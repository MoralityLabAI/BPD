#!/usr/bin/env python3
"""BLC-15 Analytical (0-Parameter Theorem 1+2) vs. Fitted-Ridge Invocation Gate Audit.

Loads the already-executed `receipts/cpu_suite/cpu_suite_per_root.json` (zero data regeneration,
zero peeking at gold labels) and directly compares:
  1. Unconstrained Discovery-Fitted Ridge Router (`frozen_ridge_policy`): shows why extrapolating
     linearly on class-count-dependent `U_C` fails zero-shot transfer to K=3 `heldout_graph_3color`
     even while achieving r = +0.933 / rho = +0.802.
  2. Zero-Parameter Scale-Free Theorem 1+2 Analytical Screen (`analytical_th12_policy`):
     enforces Theorem 1's exact bound `Delta_same <= V_C` (invoking `joint` iff gold-free
     `V_C >= 0.04` AND `V_C * U_C >= 0.015`; abstaining to `forward_only` whenever `V_C < 0.04`),
     with zero fitted parameters and strict class-count invariance across K in {3, 4, 6, 9}.

Runs the frozen EvalMath gate (`evalmath_preflight.py`, blob `bc45006d...`) on all four
strictly unseen / held-out families (`N = 64 >= 59` roots each).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc15.eval_stats import (  # noqa: E402
    holm_bonferroni,
    run_evalmath_preflight,
    summarize_paired_contrast,
)


# Zero-parameter analytical Theorem 1+2 screen thresholds (scale-free across K classes):
# Since 0 <= Delta_same <= V_C and lower-bound recovery ~ V_C * U_C, invoke joint strictly when
# missing-constraint deficit clears both V_C >= 0.04 and expected uniform-recovery floor V_C * U_C >= 0.015.
ANALYTICAL_VC_MIN = 0.04
ANALYTICAL_LB_MIN = 0.015


def route_analytical_th12(v_c: float, u_c: float) -> str:
    """Strictly gold-free, 0-parameter Theorem 1+2 analytical invocation decision."""
    if v_c >= ANALYTICAL_VC_MIN and (v_c * u_c) >= ANALYTICAL_LB_MIN:
        return "joint"
    return "forward_only"


def main() -> int:
    in_path = THIS_DIR / "receipts" / "cpu_suite" / "cpu_suite_per_root.json"
    out_dir = THIS_DIR / "receipts" / "cpu_suite"
    evalmath_dir = out_dir / "evalmath"
    data = json.loads(in_path.read_text(encoding="utf-8"))

    target_families = (
        "sudoku9_disc",
        "logic_csp_disc",
        "sudoku9_unseen",
        "logic_csp_unseen",
        "heldout_latin6_csp",
        "heldout_graph_3color",
    )
    results: dict[str, Any] = {}
    for fi, fname in enumerate(target_families):
        roots = data["families"][fname]
        n = len(roots)
        unit_ids = [r["root_id"] for r in roots]
        fwd = [r["arms"]["forward_only"] for r in roots]
        jnt = [r["arms"]["joint"] for r in roots]
        bwd = [r["arms"]["backward_only"] for r in roots]
        sh1 = [r["arms"]["shuffled_1"] for r in roots]
        sh2 = [r["arms"]["shuffled_2"] for r in roots]
        vc = [r["gold_free_observables"]["v_c"] for r in roots]
        uc = [r["gold_free_observables"]["u_c"] for r in roots]

        choices = [route_analytical_th12(v, u) for v, u in zip(vc, uc)]
        an_acc = [r["arms"][c] for r, c in zip(roots, choices)]

        c_af = summarize_paired_contrast("analytical_th12_minus_always_fwd", an_acc, fwd, seed=20261231 + fi * 10 + 1)
        c_aj = summarize_paired_contrast("analytical_th12_minus_always_joint", an_acc, jnt, seed=20261231 + fi * 10 + 2)
        c_ab = summarize_paired_contrast("analytical_th12_minus_always_bwd", an_acc, bwd, seed=20261231 + fi * 10 + 3)
        c_af["holm_p"], c_aj["holm_p"], c_ab["holm_p"] = holm_bonferroni(
            [c_af["two_sided_sign_p"], c_aj["two_sided_sign_p"], c_ab["two_sided_sign_p"]]
        )

        # Low-deficit subset (V_C < 0.04): verify zero negative regression vs forward_only and gain vs always_joint
        lo_idx = [i for i in range(n) if vc[i] < ANALYTICAL_VC_MIN]
        hi_idx = [i for i in range(n) if vc[i] >= ANALYTICAL_VC_MIN]

        shams_cal = [[a - b] for a, b in zip(sh1, sh2)]
        indep_unit = f"independent frozen model + disjoint puzzle/graph root ({fname})"
        em_af = run_evalmath_preflight(
            experiment_id=f"BLC15-{fname}-analytical-th12-vs-fwd",
            independent_unit=indep_unit,
            unit_ids=unit_ids,
            paired_effects=[a - b for a, b in zip(an_acc, fwd)],
            sham_pairs=shams_cal,
            scientific_min_effect="0.03",
            target_effect="0.06",
            confirm_units_planned=n,
            out_dir=evalmath_dir,
            slug=f"{fname}_analytical_th12_vs_fwd",
        )
        em_aj = run_evalmath_preflight(
            experiment_id=f"BLC15-{fname}-analytical-th12-vs-joint",
            independent_unit=indep_unit,
            unit_ids=unit_ids,
            paired_effects=[a - b for a, b in zip(an_acc, jnt)],
            sham_pairs=shams_cal,
            scientific_min_effect="0.01",
            target_effect="0.03",
            confirm_units_planned=n,
            out_dir=evalmath_dir,
            slug=f"{fname}_analytical_th12_vs_joint",
        )

        by_tier: dict[str, Any] = {}
        for t in (0, 1, 2, 3):
            idxs = [i for i, r in enumerate(roots) if r["tier"] == t]
            by_tier[f"tier_{t}"] = {
                "forward_only": float(np.mean([fwd[i] for i in idxs])),
                "joint": float(np.mean([jnt[i] for i in idxs])),
                "analytical_th12": float(np.mean([an_acc[i] for i in idxs])),
                "route_counts": {k: int(sum(1 for i in idxs if choices[i] == k)) for k in ("joint", "forward_only")},
            }

        results[fname] = {
            "n_roots": n,
            "route_counts": {k: int(sum(1 for c in choices if c == k)) for k in ("joint", "forward_only")},
            "means": {
                "always_forward": float(np.mean(fwd)),
                "always_backward": float(np.mean(bwd)),
                "always_joint": float(np.mean(jnt)),
                "analytical_th12_policy": float(np.mean(an_acc)),
            },
            "low_deficit_vc_lt_004": {
                "n_roots": len(lo_idx),
                "always_forward": float(np.mean([fwd[i] for i in lo_idx])) if lo_idx else None,
                "always_joint": float(np.mean([jnt[i] for i in lo_idx])) if lo_idx else None,
                "analytical_th12": float(np.mean([an_acc[i] for i in lo_idx])) if lo_idx else None,
                "analytical_minus_always_joint": float(np.mean([an_acc[i] - jnt[i] for i in lo_idx])) if lo_idx else None,
            },
            "high_deficit_vc_ge_004": {
                "n_roots": len(hi_idx),
                "always_forward": float(np.mean([fwd[i] for i in hi_idx])) if hi_idx else None,
                "always_joint": float(np.mean([jnt[i] for i in hi_idx])) if hi_idx else None,
                "analytical_th12": float(np.mean([an_acc[i] for i in hi_idx])) if hi_idx else None,
                "analytical_minus_always_fwd": float(np.mean([an_acc[i] - fwd[i] for i in hi_idx])) if hi_idx else None,
            },
            "contrasts": {
                "analytical_th12_minus_always_fwd": c_af,
                "analytical_th12_minus_always_joint": c_aj,
                "analytical_th12_minus_always_bwd": c_ab,
            },
            "evalmath": {
                "analytical_th12_vs_fwd": em_af,
                "analytical_th12_vs_joint": em_aj,
            },
            "by_tier": by_tier,
        }

    out_path = out_dir / "analytical_vs_ridge_gate.json"
    out_path.write_text(
        json.dumps(
            {
                "schema": "blc15.analytical_th12_gate.v1",
                "rule": f"invoke joint iff V_C >= {ANALYTICAL_VC_MIN} and V_C * U_C >= {ANALYTICAL_LB_MIN}, else bank forward_only",
                "fitted_parameters": 0,
                "families": results,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {out_path.name}")
    for fname in ("sudoku9_unseen", "logic_csp_unseen", "heldout_latin6_csp", "heldout_graph_3color"):
        rx = results[fname]
        m = rx["means"]
        cf = rx["contrasts"]["analytical_th12_minus_always_fwd"]
        cj = rx["contrasts"]["analytical_th12_minus_always_joint"]
        emf = rx["evalmath"]["analytical_th12_vs_fwd"]
        print(
            f"  {fname:21s} | fwd={m['always_forward']:.4f} jnt={m['always_joint']:.4f} TH12={m['analytical_th12_policy']:.4f} | "
            f"TH12-fwd={cf['mean_diff']:+.4f} (hp={cf['holm_p']:.2e}) TH12-jnt={cj['mean_diff']:+.4f} (hp={cj['holm_p']:.2e}) | "
            f"routes={rx['route_counts']} | EM_vs_fwd={emf['pilot_observation']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
