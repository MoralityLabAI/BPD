"""Aggregate paired development outcomes and construct the EvalMath pilot input."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

SEEDS = (269101007, 269102007)
CONTROLS = ("magnitude", "curvature", "shuffled_bpd", "random", "no_op")


def successful(directory, pattern):
    for path in sorted(directory.glob(pattern)):
        if path.name.endswith(".resources.json"):
            continue
        resource = path.with_suffix(".resources.json")
        if resource.exists() and json.loads(resource.read_text())["exit_code"] == 0:
            yield json.loads(path.read_text())


def exact_mcnemar(wins, losses):
    d = wins + losses
    return min(1, float(Fraction(2 * sum(comb(d, i) for i in range(min(wins, losses) + 1)), 2**d)))


def holm(comparisons):
    high = 0
    for i, row in enumerate(sorted(comparisons, key=lambda x: x["p_exact"])):
        high = max(high, min(1, (len(comparisons) - i) * row["p_exact"]))
        row["p_holm"] = high


def whole_board_repair(row, arm):
    return int(not row["clean_correct"] and any(a["correct"] for a in row["arms"][arm]))


def crossed_components(x):
    r, f = x.shape
    if min(r, f) < 2:
        return None
    center = x.mean()
    by_root, by_fit = x.mean(axis=1), x.mean(axis=0)
    residual_mean_square = np.square(x - by_root[:, None] - by_fit + center).sum() / ((r - 1) * (f - 1))
    root_mean_square = f * np.square(by_root - center).sum() / (r - 1)
    fit_mean_square = r * np.square(by_fit - center).sum() / (f - 1)
    return {
        "root_variance": max(0.0, float((root_mean_square - residual_mean_square) / f)),
        "fit_variance": max(0.0, float((fit_mean_square - residual_mean_square) / r)),
        "root_by_fit_variance": float(residual_mean_square),
        "fit_seeds": f,
    }


def paired_analysis(repair_rows, fit_roots):
    by_seed = {seed: {} for seed in SEEDS}
    for run in repair_rows:
        if not run["passed"]:
            raise ValueError("a repair row failed dose or zero-hook parity")
        rows = by_seed[run["fit_seed"]]
        for row in run["roots"]:
            if row["id"] in rows:
                raise ValueError("a root was recorded twice under one fit")
            rows[row["id"]] = row
    cohort = sorted(set.intersection(*(set(by_seed[s]) for s in SEEDS)))
    base = by_seed[SEEDS[0]]
    hashes = [base[r]["question_sha256"] for r in cohort]
    if len(set(hashes)) != len(hashes) or not set(hashes).isdisjoint(fit_roots):
        raise ValueError("assessment roots overlap fit roots or duplicate other assessment roots")
    for a, b in combinations(SEEDS, 2):
        for rid in cohort:
            if any(by_seed[a][rid][field] != by_seed[b][rid][field] for field in (
                "question_sha256", "solution_sha256", "clean_correct",
                "stable_confident_wrong_blank_cells",
            )):
                raise ValueError(f"unmatched root across fits: {rid}")
    matrix = np.zeros((len(cohort), len(SEEDS)))
    comparisons, per_arm = [], {}
    for j, seed in enumerate(SEEDS):
        rows = [by_seed[seed][r] for r in cohort]
        per_arm[seed] = {}
        for arm in ("covariance", *CONTROLS):
            per_arm[seed][arm] = {
                "whole_board_repairs": sum(whole_board_repair(r, arm) for r in rows),
                "roots_harmed_if_clean_correct": sum(
                    r["clean_correct"] and any(not a["correct"] for a in r["arms"][arm]) for r in rows
                ),
                "confident_wrong_roots_with_any_recovery": sum(
                    any(a["confident_wrong_recovered"] for a in r["arms"][arm]) for r in rows
                ),
                "recovered_cells_both_signs": sum(a["recovered_cells"] for r in rows for a in r["arms"][arm]),
                "corrupted_cells_both_signs": sum(a["corrupted_cells"] for r in rows for a in r["arms"][arm]),
            }
        for control in CONTROLS:
            diff = [whole_board_repair(r, "covariance") - whole_board_repair(r, control) for r in rows]
            wins, losses = diff.count(1), diff.count(-1)
            comparisons.append({
                "fit_seed": seed, "control": control, "wins": wins, "losses": losses,
                "ties": diff.count(0), "p_exact": exact_mcnemar(wins, losses),
            })
            if control == "magnitude":
                matrix[:, j] = diff
    holm(comparisons)
    families = defaultdict(list)
    rng = np.random.default_rng(269105007)
    for i, rid in enumerate(cohort):
        families[base[rid]["family"]].append(i)
    ci = None
    if cohort:
        bootstrap = np.concatenate(
            [rng.choice(indices, (10000, len(indices))) for indices in families.values()], axis=1,
        )
        ci = np.quantile(matrix.mean(axis=1)[bootstrap].mean(axis=1), [0.025, 0.975]).tolist()
    pilot = []
    for i, rid in enumerate(cohort):
        pilot.append({
            "unit_id": rid, "paired_effect": str(Fraction(int(matrix[i].sum()), len(SEEDS))),
            "sham_effects": [
                str(whole_board_repair(by_seed[s][rid], arm))
                for s in SEEDS for arm in ("shuffled_bpd", "random")
            ],
        })
    result = {
        "paired_roots": len(cohort),
        "per_fit_roots_before_pairing": {s: len(by_seed[s]) for s in SEEDS},
        "families": {name: len(indices) for name, indices in families.items()},
        "clean_correct_roots": sum(base[r]["clean_correct"] for r in cohort),
        "stable_confident_wrong_roots": sum(bool(base[r]["stable_confident_wrong_blank_cells"]) for r in cohort),
        "stable_confident_wrong_cells": sum(len(base[r]["stable_confident_wrong_blank_cells"]) for r in cohort),
        "primary_effect_covariance_minus_magnitude": float(matrix.mean()) if cohort else None,
        "primary_root_stratified_bootstrap_ci_95": ci,
        "arm_outcomes_per_fit": per_arm, "per_fit_comparisons": comparisons,
        "crossed_variance_components": crossed_components(matrix),
    }
    return result, pilot


def restart_analysis(directory):
    result = {}
    for seed in SEEDS:
        calibration = json.loads((directory / f"calibration-{seed}.json").read_text())
        trajectories = [t for b in successful(directory, f"restart-{seed}-*.json") for t in b["trajectories"]]
        rows = []
        for i, fit in enumerate(calibration["adamw_prediction"]["bpd"]):
            if len(trajectories) < 2:
                continue
            final = [t["runs"][i]["steps"][-1]["coordinates"] for t in trajectories]
            empirical = np.cov(final, rowvar=False, ddof=1)
            scores = {}
            for arm in ("frozen_covariance", "changing_covariance"):
                predicted = np.asarray(fit["rows"][-1][arm])
                scores[arm] = {
                    "trace": float(predicted.trace()),
                    "error_relative_to_empirical_frobenius": float(
                        np.linalg.norm(predicted - empirical) / max(np.linalg.norm(empirical), 1e-20)
                    ),
                }
            rows.append({"trajectories": len(trajectories), "lr": fit["lr"], "clock": fit["clock"],
                         "empirical_covariance": empirical.tolist(), "predictions": scores,
                         "stationary_frozen_spectral_radius": fit["limiting_frozen_rho"]})
        result[seed] = rows
    return result


def recurrence_analysis(directory):
    outcomes = defaultdict(list)
    for run in successful(directory, "jvp-*.json"):
        for arm, receipt in run["measurements"].items():
            for row in receipt["visits"]:
                for channel, metrics in row["channels"].items():
                    for scale, data in metrics["scales"].items():
                        outcomes[(run["fit_seed"], arm, row["visit"], channel, scale)].append(data)
    return [
        {"fit_seed": seed, "noise": arm, "visit": visit, "channel": channel, "amplitude": float(scale),
         "roots": len(values),
         "median_relative_covariance_error": float(np.median([v["covariance_error"] for v in values])),
         "max_relative_directional_error": max(v["relative_directional_error"] for v in values)}
        for (seed, arm, visit, channel, scale), values in sorted(outcomes.items())
    ]


def uncertainty_analysis(directory):
    files = list(successful(directory, "uncertainty-*.json"))
    if not files:
        return {}
    from .uncertainty import score

    out = {}
    for seed in SEEDS:
        cohorts = {
            c: [r for batch in files if batch["fit_seed"] == seed and batch["cohort"] == c
                for r in batch["rows"]]
            for c in ("fit", "development")
        }
        fit, dev = cohorts["fit"], cohorts["development"]
        if len(fit) != 8 or len(dev) != 12:
            out[seed] = {"status": "incomplete", "fit_roots": len(fit), "development_roots": len(dev)}
            continue
        dev = score(fit, dev)
        ys = np.array([r["wrong"] for r in dev])
        scoring = {}
        for name in dev[0]["forecast"]:
            probs = np.array([r["forecast"][name] for r in dev]).clip(1e-8, 1 - 1e-8)
            bins = []
            for lower in np.arange(5) / 5:
                mask = (probs >= lower) & (probs < lower + 0.2)
                if mask.any():
                    bins.append({"lower": float(lower), "n_roots": int(mask.sum()),
                                 "mean_predicted": float(probs[mask].mean()),
                                 "observed_rate": float(ys[mask].mean())})
            scoring[name] = {"brier": float(np.mean((probs - ys)**2)),
                             "log_loss": float(-np.mean(ys * np.log(probs) + (1 - ys) * np.log1p(-probs))),
                             "reliability": bins}
        out[seed] = {"scores": scoring, "assessment": dev, "fit_root_ids": [r["id"] for r in fit],
                     "fit_error_roots": sum(r["wrong"] for r in fit)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    folder = args.directory
    fit = list(successful(folder, "fit-*-r4-000.json"))
    fit_hashes = {r["question_sha256"] for f in fit for r in f["roots"]}
    analysis, rows = paired_analysis(successful(folder, "repair-*-single.json"), fit_hashes)
    analysis["restart"] = restart_analysis(folder)
    analysis["recurrence"] = recurrence_analysis(folder)
    analysis["uncertainty"] = uncertainty_analysis(folder)
    pilot = {
        "schema_version": 1, "experiment_id": "BPD-SGD-01", "alpha": "0.05",
        "independent_unit": "fresh Sudoku puzzle root; signs, fit seeds and cells are paired",
        "scientific_min_effect": "0.10", "target_effect": "0.20", "measurement_resolution": "0",
        "sham_quantile": "0.95", "sham_confidence": "0.95", "planned_comparisons": len(CONTROLS),
        "confirm_units_planned": 59, "pilot_from_development_only": True,
        "heldout_sealed": False, "units_independent": True, "pilot": rows,
    }
    for name, value in (("analysis", analysis), ("evalmath-input", pilot)):
        (folder / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
