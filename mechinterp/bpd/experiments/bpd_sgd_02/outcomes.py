"""Analyze the frozen development subset with one vote per root."""

from .design import ARMS, FIT_SEEDS


def assess(frozen_roster, units, audits, available):
    observations, invalid = {}, []
    for unit in units:
        for row in unit["outcomes"]:
            key = (unit["fit_seed"], row["root"], unit["arm"], unit["sign"])
            if key in observations:
                raise ValueError(f"duplicate scoring observation {key}")
            if unit["delivery_passed"] and unit["zero_parity_passed"]:
                observations[key] = row
            else:
                invalid.append(key)

    wrong = [r["id"] for r in frozen_roster if not r["baseline_correct"]]
    clean = [r["id"] for r in frozen_roster if r["baseline_correct"]]
    missing = [[seed, r["id"], arm, sign] for seed in FIT_SEEDS for r in frozen_roster
               for arm in ARMS for sign in (1, -1) if (seed, r["id"], arm, sign) not in observations]
    per_fit, expanded_vs_raw = {}, {}
    joint = {r["id"]: {"baseline_correct": r["baseline_correct"], "by_fit": {}} for r in frozen_roster}
    for seed in FIT_SEEDS:
        rows = {}
        for arm in ARMS:
            signs = {}
            for sign in (1, -1):
                get = lambda r: observations.get((seed, r, arm, sign))
                eligible_wrong = [get(r) for r in wrong if get(r) is not None]
                eligible_clean = [get(r) for r in clean if get(r) is not None]
                signs[str(sign)] = {
                    "wrong_roots_scored": len(eligible_wrong), "clean_roots_scored": len(eligible_clean),
                    "whole_board_repairs": sum(o["correct"] for o in eligible_wrong),
                    "whole_board_harms": sum(not o["correct"] for o in eligible_clean),
                    "cells_recovered": sum(o["newly_correct_cells"] for o in [*eligible_wrong, *eligible_clean]),
                    "cells_corrupted": sum(o["newly_wrong_cells"] for o in [*eligible_wrong, *eligible_clean]),
                    "stable_wrong_cells_recovered": sum(o["stable_wrong_cells_recovered"] for o in eligible_wrong),
                }
            rows[arm] = signs
        covariance_best = {
            "descriptive_both_signs": True,
            "any_sign_repairs": sum(any(observations[key]["correct"] for key in [
                (seed, r, "covariance", 1), (seed, r, "covariance", -1),
            ] if key in observations) for r in wrong),
            "any_sign_harms": sum(any(not observations[key]["correct"] for key in [
                (seed, r, "covariance", 1), (seed, r, "covariance", -1),
            ] if key in observations) for r in clean),
        }
        comparisons = {}
        for control in ("raw_rankmatched", "bpd4", "shuffled", "random", "full_gradient", "no_op"):
            wins, losses, ties, unavailable = [], [], [], []
            for root in wrong:
                e = observations.get((seed, root, "expanded", 1))
                c = observations.get((seed, root, control, 1))
                if e is None or c is None:
                    unavailable.append(root)
                elif e["correct"] and not c["correct"]:
                    wins.append(root)
                elif c["correct"] and not e["correct"]:
                    losses.append(root)
                else:
                    ties.append(root)
            comparisons[control] = {"wins": wins, "reverse": losses, "ties": ties, "missing": unavailable}
        expanded_vs_raw[seed] = comparisons["raw_rankmatched"]
        for root in joint:
            by_arm = [observations.get((seed, root, arm, 1)) for arm in ARMS]
            joint[root]["by_fit"][seed] = {
                arm: None if o is None else o["correct"] for arm, o in zip(ARMS, by_arm)
            }
        per_fit[seed] = {"arms": rows, "covariance_any_sign": covariance_best, "paired_expanded": comparisons}
    both = sorted(set.intersection(*(set(d["wins"]) for d in expanded_vs_raw.values())))
    discordant = {r: [s for s in FIT_SEEDS if r in expanded_vs_raw[s]["wins"]]
                  for r in wrong if sum(r in expanded_vs_raw[s]["wins"] for s in FIT_SEEDS) == 1}
    reverse = sum(len(row["reverse"]) for row in expanded_vs_raw.values())
    expanded_harms = sum(per_fit[s]["arms"]["expanded"]["1"]["whole_board_harms"] for s in FIT_SEEDS)
    full_matches = {
        s: bool(len(per_fit[s]["paired_expanded"]["full_gradient"]["wins"])
                <= len(per_fit[s]["paired_expanded"]["full_gradient"]["reverse"]))
        for s in FIT_SEEDS
    }
    gates = {
        "adequate_screened_cohort": len(wrong) >= 6 and len(clean) >= 4,
        "at_least_two_shared_expanded_wins": len(both) >= 2,
        "zero_reverse_discordances": reverse == 0,
        "zero_expanded_clean_harms": expanded_harms == 0,
        "complete_matched_roster": not missing and not invalid,
        "enrichment_specific_vs_full_gradient": not any(full_matches.values()),
    }
    return {
        "wrong_roots": wrong, "clean_roots": clean, "independent_assessment_roots": len(frozen_roster),
        "per_fit": per_fit, "shared_expanded_wins": both, "fit_discordant_expanded_wins": discordant,
        "joint_root_outcomes": joint, "missing_or_invalid_observations": missing,
        "explicit_invalid_observations": invalid, "available_arms": available,
        "advancement_gates": gates, "advance": all(gates.values()),
        "full_gradient_equals_or_beats_expanded": full_matches,
        "closure_gate_passed": len(audits) == 2 and all(a["closure_passed"] for a in audits),
        "estimand": "conditional repair among baseline-incorrect screen-selected roots; clean harms reported separately",
        "primary_sign": "fit-derived descent (sign +1); sign -1 is diagnostic",
    }
