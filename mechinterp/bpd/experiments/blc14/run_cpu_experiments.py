#!/usr/bin/env python3
"""BLC-14 Phase 1 (CPU-only): 64-root benign Sudoku and logic fixture campaign + EvalMath audit.

Runs strictly on CPU with OPENBLAS_NUM_THREADS=1 / OMP_NUM_THREADS=1 and evaluates
the preregistered Phase 2 qualification gate (THEORY_NOTE.md §4) without touching
any historical sealed confirmation cohort.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
torch.set_num_threads(1)

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc14.cpu_fixtures import (  # noqa: E402
    generate_blc_perm_root_data,
    generate_horn_dag_root_data,
    run_blc_perm_root,
    run_horn_dag_root,
    run_sudoku4_root,
)
from mechinterp.bpd.experiments.blc14.eval_stats import (  # noqa: E402
    holm_bonferroni,
    run_evalmath_preflight,
    summarize_paired_contrast,
)


def _aggregate_task(
    root_rows: list[dict[str, Any]],
    task_key: str,
    metric: str,
    exp_id_prefix: str,
    indep_unit: str,
    evalmath_dir: Path,
    slug_prefix: str,
    sci_min: str,
    target_eff: str,
    planned_comparisons: int = 3,
) -> dict[str, Any]:
    arms = ("forward_only", "backward_only", "joint", "shuffled_1", "shuffled_2")
    per_arm = {arm: [float(r[task_key][arm][metric]) for r in root_rows] for arm in arms}
    shuf_mean = [0.5 * (a + b) for a, b in zip(per_arm["shuffled_1"], per_arm["shuffled_2"])]
    unit_ids = [str(r["root_id"]) for r in root_rows]

    # Verify exact feature_dim and param_count parity across all 5 arms on every root
    dims = {r[task_key][arm]["feature_dim"] for r in root_rows for arm in arms}
    params = {r[task_key][arm]["param_count"] for r in root_rows for arm in arms}
    assert len(dims) == 1, f"feature_dim mismatch across arms: {dims}"
    assert len(params) == 1, f"param_count mismatch across arms: {params}"

    c_fwd = summarize_paired_contrast("joint_minus_forward_only", per_arm["joint"], per_arm["forward_only"], seed=20261224)
    c_bwd = summarize_paired_contrast("joint_minus_backward_only", per_arm["joint"], per_arm["backward_only"], seed=20261225)
    c_shuf = summarize_paired_contrast("joint_minus_shuffled_mean", per_arm["joint"], shuf_mean, seed=20261226)
    adj_p = holm_bonferroni([c_fwd["two_sided_sign_p"], c_bwd["two_sided_sign_p"], c_shuf["two_sided_sign_p"]])
    for c, hp in zip((c_fwd, c_bwd, c_shuf), adj_p):
        c["holm_p"] = hp

    # EvalMath preflight #1 (conservative): paired_effect = joint - forward_only;
    # matched shams = [shuffled_1 - forward_only, shuffled_2 - forward_only]
    eff_vs_fwd = [j - f for j, f in zip(per_arm["joint"], per_arm["forward_only"])]
    sham_vs_fwd = [[s1 - f, s2 - f] for s1, s2, f in zip(per_arm["shuffled_1"], per_arm["shuffled_2"], per_arm["forward_only"])]
    em_vs_fwd = run_evalmath_preflight(
        experiment_id=f"{exp_id_prefix}-VS-FWD",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=eff_vs_fwd,
        sham_pairs=sham_vs_fwd,
        scientific_min_effect=sci_min,
        target_effect=target_eff,
        planned_comparisons=planned_comparisons,
        confirm_units_planned=len(root_rows),
        out_dir=evalmath_dir,
        slug=f"{slug_prefix}_vs_fwd",
    )

    # EvalMath preflight #2 (alignment isolation): paired_effect = joint - shuffled_mean;
    # matched sham = [shuffled_1 - shuffled_2] (pure sham-to-sham variation floor)
    eff_vs_shuf = [j - sm for j, sm in zip(per_arm["joint"], shuf_mean)]
    sham_s12 = [[s1 - s2] for s1, s2 in zip(per_arm["shuffled_1"], per_arm["shuffled_2"])]
    em_vs_shuf = run_evalmath_preflight(
        experiment_id=f"{exp_id_prefix}-VS-SHUF",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=eff_vs_shuf,
        sham_pairs=sham_s12,
        scientific_min_effect=sci_min,
        target_effect=target_eff,
        planned_comparisons=planned_comparisons,
        confirm_units_planned=len(root_rows),
        out_dir=evalmath_dir,
        slug=f"{slug_prefix}_vs_shuf",
    )

    three_way_pass = (
        c_fwd["mean_diff"] > 0.0
        and c_bwd["mean_diff"] > 0.0
        and c_shuf["mean_diff"] > 0.0
        and c_fwd["holm_p"] < 0.01
        and c_bwd["holm_p"] < 0.01
        and c_shuf["holm_p"] < 0.01
    )

    return {
        "metric": metric,
        "feature_dim_matched": int(next(iter(dims))),
        "param_count_matched": int(next(iter(params))),
        "arm_means": {
            arm: {
                "mean": float(np.mean(per_arm[arm])),
                "std": float(np.std(per_arm[arm], ddof=1)) if len(per_arm[arm]) >= 2 else 0.0,
            }
            for arm in arms
        },
        "shuffled_mean": {
            "mean": float(np.mean(shuf_mean)),
            "std": float(np.std(shuf_mean, ddof=1)) if len(shuf_mean) >= 2 else 0.0,
        },
        "contrasts": {
            "joint_minus_forward_only": c_fwd,
            "joint_minus_backward_only": c_bwd,
            "joint_minus_shuffled_mean": c_shuf,
        },
        "three_way_synergy_pass": bool(three_way_pass),
        "evalmath_vs_forward_sham": em_vs_fwd,
        "evalmath_vs_shuffled_sham": em_vs_shuf,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-roots", type=int, default=64)
    ap.add_argument("--out-dir", type=Path, default=THIS_DIR / "receipts" / "cpu_phase1")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir: Path = args.out_dir
    em_dir = out_dir / "evalmath"
    out_dir.mkdir(parents=True, exist_ok=True)
    em_dir.mkdir(parents=True, exist_ok=True)

    # 1. Family 1: Benign 4x4 Sudoku
    s4_fixture = json.loads((THIS_DIR / "fixtures" / "sudoku4_benign_64roots.json").read_text(encoding="utf-8"))
    assert args.n_roots <= s4_fixture["n_roots"]
    t_s4 = time.perf_counter()
    s4_roots = [run_sudoku4_root(s4_fixture["roots"][r]) for r in range(args.n_roots)]
    s4_elapsed = time.perf_counter() - t_s4
    print(f"[sudoku4_benign] {args.n_roots} roots done in {s4_elapsed:.1f}s")

    # 2. Family 2: Benign BLC-05 Permutation-Composition Logic
    t_perm = time.perf_counter()
    perm_seen: set[str] = set()
    perm_specs = [generate_blc_perm_root_data(r, perm_seen) for r in range(args.n_roots)]
    perm_roots = [run_blc_perm_root(spec) for spec in perm_specs]
    perm_elapsed = time.perf_counter() - t_perm
    print(f"[blc_perm_logic] {args.n_roots} roots ({len(perm_seen)} unique graphs) done in {perm_elapsed:.1f}s")

    # 3. Family 3: Benign Non-Bijective Horn/Boolean-DAG Logic
    t_dag = time.perf_counter()
    dag_seen: set[str] = set()
    dag_specs = [generate_horn_dag_root_data(r, dag_seen) for r in range(args.n_roots)]
    dag_roots = [run_horn_dag_root(spec) for spec in dag_specs]
    dag_elapsed = time.perf_counter() - t_dag
    print(f"[horn_dag_logic] {args.n_roots} roots ({len(dag_seen)} unique DAGs) done in {dag_elapsed:.1f}s")

    # Aggregate every task with EvalMath calibrated independent-root uncertainty
    s4_s1_all = _aggregate_task(
        s4_roots, "task_s1_digit", "accuracy",
        "BLC14-SUDOKU4-S1-ALL", "independent 4x4 Sudoku model+data root", em_dir, "sudoku4_s1_all", "0.05", "0.10"
    )
    s4_s1_amb = _aggregate_task(
        s4_roots, "task_s1_digit", "ambiguous_peer_accuracy",
        "BLC14-SUDOKU4-S1-AMBIG", "independent 4x4 Sudoku model+data root", em_dir, "sudoku4_s1_ambig", "0.05", "0.10"
    )
    s4_s2_auc = _aggregate_task(
        s4_roots, "task_s2_consistency", "auroc",
        "BLC14-SUDOKU4-S2-AUC", "independent 4x4 Sudoku model+data root", em_dir, "sudoku4_s2_auc", "0.03", "0.08"
    )
    s4_s2_acc = _aggregate_task(
        s4_roots, "task_s2_consistency", "accuracy",
        "BLC14-SUDOKU4-S2-ACC", "independent 4x4 Sudoku model+data root", em_dir, "sudoku4_s2_acc", "0.03", "0.08"
    )

    perm_p1_acc = _aggregate_task(
        perm_roots, "task_p1_reachability", "accuracy",
        "BLC14-PERM-P1-ACC", "independent BLC-05 permutation model+data root", em_dir, "perm_p1_acc", "0.05", "0.10"
    )
    perm_p2_auc = _aggregate_task(
        perm_roots, "task_p2_consistency", "auroc",
        "BLC14-PERM-P2-AUC", "independent BLC-05 permutation model+data root", em_dir, "perm_p2_auc", "0.03", "0.08"
    )

    dag_l1_acc = _aggregate_task(
        dag_roots, "task_l1_goal", "accuracy",
        "BLC14-HORNDAG-L1-ACC", "independent Horn-DAG model+data root", em_dir, "dag_l1_acc", "0.05", "0.10"
    )
    dag_l2_auc = _aggregate_task(
        dag_roots, "task_l2_consistency", "auroc",
        "BLC14-HORNDAG-L2-AUC", "independent Horn-DAG model+data root", em_dir, "dag_l2_auc", "0.03", "0.08"
    )

    # Evaluate Preregistered Phase 2 Qualification Gate (THEORY_NOTE.md §4)
    def family_qualifies(task_agg: dict[str, Any], neural_comp: float, chance: float) -> dict[str, Any]:
        q2 = bool(task_agg["three_way_synergy_pass"])
        em_f = task_agg["evalmath_vs_forward_sham"]
        em_s = task_agg["evalmath_vs_shuffled_sham"]
        # Q3 requires calibrated sham rank and signal above floor on primary contrast
        q3_fwd = (
            em_f["pilot_observation"] == "PILOT_SIGNAL_ABOVE_FLOOR"
            and em_f["upper_sham_quantile"] is not None
        )
        q3_shuf = (
            em_s["pilot_observation"] == "PILOT_SIGNAL_ABOVE_FLOOR"
            and em_s["upper_sham_quantile"] is not None
        )
        bwd_mean = task_agg["arm_means"]["backward_only"]["mean"]
        q4 = (neural_comp > chance + 0.10) and (bwd_mean < 0.95)
        return {
            "Q2_three_way_synergy": q2,
            "Q3_evalmath_vs_fwd_above_floor": q3_fwd,
            "Q3_evalmath_vs_shuf_above_floor": q3_shuf,
            "Q4_symbolic_vs_neural_separated": q4,
            "neural_competence": neural_comp,
            "backward_only_mean": bwd_mean,
            "passes_all": bool(q2 and (q3_fwd or q3_shuf) and q4),
            "passes_strict_fwd_sham": bool(q2 and q3_fwd and q4),
        }

    s4_neural_comp = float(np.mean([r["neural_competence_step2"] for r in s4_roots]))
    perm_neural_comp_d3 = float(np.mean([r["neural_competence_depth3_8way"] for r in perm_roots]))
    perm_neural_comp_d6 = float(np.mean([r["neural_competence_depth6_8way"] for r in perm_roots]))
    dag_neural_comp = float(np.mean([r["neural_competence_step4"] for r in dag_roots]))

    qual_checks = {
        "sudoku4_s1_all": family_qualifies(s4_s1_all, s4_neural_comp, 0.25),
        "sudoku4_s1_ambig": family_qualifies(s4_s1_amb, s4_neural_comp, 0.25),
        "sudoku4_s2_auc": family_qualifies(s4_s2_auc, s4_neural_comp, 0.25),
        "perm_p1_acc": family_qualifies(perm_p1_acc, perm_neural_comp_d3, 0.125),
        "perm_p2_auc": family_qualifies(perm_p2_auc, perm_neural_comp_d6, 0.125),
        "dag_l1_acc": family_qualifies(dag_l1_acc, dag_neural_comp, 0.50),
        "dag_l2_auc": family_qualifies(dag_l2_auc, dag_neural_comp, 0.50),
    }
    sudoku_qualified = any(qual_checks[k]["passes_all"] for k in ("sudoku4_s1_all", "sudoku4_s1_ambig", "sudoku4_s2_auc"))
    logic_qualified = any(qual_checks[k]["passes_all"] for k in ("perm_p1_acc", "perm_p2_auc", "dag_l1_acc", "dag_l2_auc"))
    phase2_qualified = bool(sudoku_qualified and logic_qualified)

    summary = {
        "schema": "blc14.cpu_phase1_summary.v1",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "threads": 1,
        },
        "n_roots": args.n_roots,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "timing_by_family_s": {
            "sudoku4_benign": round(s4_elapsed, 2),
            "blc_perm_logic": round(perm_elapsed, 2),
            "horn_dag_logic": round(dag_elapsed, 2),
        },
        "symbolic_vs_neural_separation": {
            "sudoku4_benign": {
                "neural_competence_step2": s4_neural_comp,
                "neural_competence_step3": float(np.mean([r["neural_competence_step3"] for r in s4_roots])),
                "symbolic_peer_consistency_rate": float(np.mean([r["symbolic_peer_consistency_rate"] for r in s4_roots])),
                "false_consistency_gap": float(np.mean([r["false_consistency_gap"] for r in s4_roots])),
            },
            "blc_perm_logic": {
                "neural_competence_depth3_8way": perm_neural_comp_d3,
                "neural_competence_depth6_8way": perm_neural_comp_d6,
                "symbolic_full_inversion_ceiling": float(np.mean([r["symbolic_full_inversion_ceiling"] for r in perm_roots])),
                "local_1hop_consistency_rate": float(np.mean([r["local_1hop_consistency_rate"] for r in perm_roots])),
                "false_consistency_gap": float(np.mean([r["false_consistency_gap"] for r in perm_roots])),
            },
            "horn_dag_logic": {
                "neural_competence_step4": dag_neural_comp,
                "local_gate_consistency_rate": float(np.mean([r["local_gate_consistency_rate"] for r in dag_roots])),
                "false_consistency_gap": float(np.mean([r["false_consistency_gap"] for r in dag_roots])),
            },
        },
        "results": {
            "sudoku4_s1_all": s4_s1_all,
            "sudoku4_s1_ambig": s4_s1_amb,
            "sudoku4_s2_auc": s4_s2_auc,
            "sudoku4_s2_acc": s4_s2_acc,
            "perm_p1_acc": perm_p1_acc,
            "perm_p2_auc": perm_p2_auc,
            "dag_l1_acc": dag_l1_acc,
            "dag_l2_auc": dag_l2_auc,
        },
        "phase2_qualification": {
            "sudoku_family_qualified": sudoku_qualified,
            "logic_family_qualified": logic_qualified,
            "phase2_pilot_qualified": phase2_qualified,
            "per_task_gates": qual_checks,
        },
    }

    (out_dir / "cpu_phase1_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / "cpu_phase1_per_root.json").write_text(
        json.dumps(
            {"sudoku4_benign": s4_roots, "blc_perm_logic": perm_roots, "horn_dag_logic": dag_roots},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print("\n=== BLC-14 CPU PHASE 1 SUMMARY ===")
    for k, agg in summary["results"].items():
        am = agg["arm_means"]
        c_f = agg["contrasts"]["joint_minus_forward_only"]
        c_b = agg["contrasts"]["joint_minus_backward_only"]
        c_s = agg["contrasts"]["joint_minus_shuffled_mean"]
        print(
            f"{k:18s} | fwd={am['forward_only']['mean']:.4f} bwd={am['backward_only']['mean']:.4f} "
            f"jnt={am['joint']['mean']:.4f} shuf={agg['shuffled_mean']['mean']:.4f} | "
            f"d_fwd={c_f['mean_diff']:+.4f}(p={c_f['holm_p']:.2e}) "
            f"d_bwd={c_b['mean_diff']:+.4f} d_shuf={c_s['mean_diff']:+.4f} | "
            f"EM_fwd={agg['evalmath_vs_forward_sham']['verdict']} EM_shuf={agg['evalmath_vs_shuffled_sham']['verdict']}"
        )
    print(f"PHASE 2 QUALIFIED: {phase2_qualified} (sudoku={sudoku_qualified}, logic={logic_qualified})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
