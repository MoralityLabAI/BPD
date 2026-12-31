"""Paired statistical analysis, hillclimb verification, and compute/storage accounting for BASIL-THETA-01."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .eval_basil import paired_eval_stats

PRIMARY_TEST_EVALS = (
    "test_lean_think",
    "test_storyworld_think",
    "test_fsm_nothink",
)
GAUNTLET_DEV_EVALS = (
    "gdev_lean_think",
    "gdev_storyworld_think",
    "gdev_fsm_nothink",
    "gdev_bool_repair_think",
)
GUARDRAIL_EVALS = (
    "guard_fsm_think",
    "guard_ptr_think",
    "guard_gsm8k_think",
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_arm_vs_ref(
    arm_rec: dict[str, Any],
    ref_rec: dict[str, Any],
    eval_keys: tuple[str, ...],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in eval_keys:
        if k not in arm_rec.get("evals", {}) or k not in ref_rec.get("evals", {}):
            continue
        a_ev = arm_rec["evals"][k]
        b_ev = ref_rec["evals"][k]
        st = paired_eval_stats(a_ev["pass_bits"], b_ev["pass_bits"])
        st["n_pass_a"] = a_ev["n_pass"]
        st["n_pass_b"] = b_ev["n_pass"]
        st["mean_tokens_a"] = a_ev.get("mean_generated_tokens")
        st["mean_tokens_b"] = b_ev.get("mean_generated_tokens")
        st["status_counts_a"] = a_ev.get("status_counts")
        out[k] = st
    return out


def build_comparison_summary(results_dir: Path) -> dict[str, Any]:
    base_path = results_dir / "eval_frozen_base.json"
    if not base_path.is_file():
        raise FileNotFoundError(f"Missing frozen base receipt: {base_path}")
    base = load_json(base_path)

    arm_files = {
        "frozen_base": base_path,
        "theta_best": results_dir / "eval_theta_best.json",
        "direct_weight_adamw": results_dir / "eval_direct_adamw.json",
        "theta_random_sham": results_dir / "eval_theta_random_sham.json",
        "theta_wrong_lape_sham": results_dir / "eval_theta_wrong_lape.json",
    }
    arms: dict[str, dict[str, Any]] = {}
    for name, path in arm_files.items():
        if path.is_file():
            arms[name] = load_json(path)

    all_eval_keys = PRIMARY_TEST_EVALS + GAUNTLET_DEV_EVALS + GUARDRAIL_EVALS

    # Per-arm accuracy summary table
    arm_table: dict[str, dict[str, Any]] = {}
    for name, rec in arms.items():
        row: dict[str, Any] = {
            "arm_meta": rec.get("arm_meta", {}),
            "telemetry": rec.get("telemetry", {}),
            "evals": {},
        }
        for k in all_eval_keys:
            if k in rec.get("evals", {}):
                ev = rec["evals"][k]
                row["evals"][k] = {
                    "n_pass": ev["n_pass"],
                    "n_tasks": ev["n_tasks"],
                    "accuracy_pct": ev["accuracy_pct"],
                    "mean_generated_tokens": ev.get("mean_generated_tokens"),
                    "status_counts": ev.get("status_counts"),
                }
        arm_table[name] = row

    # Paired contrasts vs frozen_base
    vs_base: dict[str, dict[str, Any]] = {}
    for name, rec in arms.items():
        if name == "frozen_base":
            continue
        vs_base[name] = summarize_arm_vs_ref(rec, base, all_eval_keys)

    # Head-to-head Theta contrasts vs shams & direct AdamW
    theta_h2h: dict[str, dict[str, Any]] = {}
    if "theta_best" in arms:
        for ref_name in ("theta_random_sham", "theta_wrong_lape_sham", "direct_weight_adamw"):
            if ref_name in arms:
                theta_h2h[f"theta_best_vs_{ref_name}"] = summarize_arm_vs_ref(
                    arms["theta_best"], arms[ref_name], all_eval_keys
                )

    # Evaluate strict multi-eval hillclimbing gate on Theta-200M
    gate: dict[str, Any] = {
        "theta_present": "theta_best" in arms,
        "test_evals_climbed_ge_10pp": [],
        "test_evals_climbed_p_lt_005": [],
        "gdev_evals_climbed_ge_10pp": [],
        "guardrail_min_delta_pp": None,
        "guardrail_pass_no_collapse": None,
        "goal_two_evals_hillclimbed": False,
    }
    if "theta_best" in vs_base:
        tb = vs_base["theta_best"]
        climbed_test = [k for k in PRIMARY_TEST_EVALS if k in tb and tb[k]["delta_pp"] >= 10.0]
        sig_test = [
            k
            for k in PRIMARY_TEST_EVALS
            if k in tb and tb[k]["delta_pp"] > 0.0 and tb[k]["exact_mcnemar_p_two_sided"] < 0.05
        ]
        climbed_gdev = [k for k in GAUNTLET_DEV_EVALS if k in tb and tb[k]["delta_pp"] >= 10.0]
        guard_deltas = [tb[k]["delta_pp"] for k in GUARDRAIL_EVALS if k in tb]
        min_guard = min(guard_deltas) if guard_deltas else None
        gate.update(
            {
                "test_evals_climbed_ge_10pp": climbed_test,
                "test_evals_climbed_p_lt_005": sig_test,
                "gdev_evals_climbed_ge_10pp": climbed_gdev,
                "guardrail_min_delta_pp": min_guard,
                "guardrail_pass_no_collapse": (min_guard is not None and min_guard >= -12.5),
                "goal_two_evals_hillclimbed": (
                    len(climbed_test) >= 2 and len(sig_test) >= 2 and len(climbed_gdev) >= 2
                ),
            }
        )

    # Thermal & custody verification across ALL receipts in results_dir
    max_temp_overall = 0.0
    max_vram_overall = 0.0
    confirmatory_touched_any = False
    for jp in sorted(results_dir.glob("*.json")):
        if jp.name == "paired_comparison_summary.json":
            continue
        try:
            d = load_json(jp)
        except Exception:
            continue
        tel = d.get("telemetry", {})
        if isinstance(tel, dict):
            max_temp_overall = max(max_temp_overall, float(tel.get("max_temp_c") or 0.0))
            max_vram_overall = max(max_vram_overall, float(tel.get("max_vram_mib") or 0.0))
        dm = d.get("dataset_manifest", {})
        if isinstance(dm, dict) and dm.get("confirmatory_reserved_touched", False):
            confirmatory_touched_any = True

    return {
        "schema": "BASIL-THETA-01/paired-comparison-summary/v1",
        "arms_evaluated": list(arms.keys()),
        "arm_table": arm_table,
        "paired_vs_frozen_base": vs_base,
        "theta_head_to_head": theta_h2h,
        "hillclimb_gate": gate,
        "safety_and_custody": {
            "max_temp_c_all_receipts": round(max_temp_overall, 2),
            "hard_thermal_limit_c": 82.0,
            "thermal_policy_pass": max_temp_overall < 82.0,
            "max_vram_mib_all_receipts": round(max_vram_overall, 2),
            "confirmatory_reserved_touched": confirmatory_touched_any,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    summary = build_comparison_summary(args.results_dir)
    out = args.out or (args.results_dir / "paired_comparison_summary.json")
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["hillclimb_gate"], indent=2))
    print(json.dumps(summary["safety_and_custody"], indent=2))


if __name__ == "__main__":
    main()
