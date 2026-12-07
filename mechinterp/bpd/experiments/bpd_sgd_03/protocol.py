"""Pure geometry, paired outcomes and fixed allocation for the SGD-03 draft."""

import math

import numpy as np

FITS = (270301207, 270302207)
ARMS = ("full_site", "enriched", "no_op")
ALLOCATIONS = {"fit": 6, "fit_reserve": 2, "screen": 4, "audit": 2, "score": 12, "reserve": 6}


def physical_edits(basis, gradient, dose):
    """Normalize both signed directions to the same physical Frobenius dose."""
    basis = np.asarray(basis, dtype=np.float64)
    gradient = np.asarray(gradient, dtype=np.float64)
    if basis.ndim != 2 or gradient.shape != (basis.shape[0],):
        raise ValueError("gradient and basis shape mismatch")
    if not np.isfinite(basis).all() or not np.allclose(basis.T @ basis, np.eye(basis.shape[1]), rtol=0, atol=1e-10):
        raise ValueError("basis is not orthonormal")
    if not math.isfinite(dose) or dose <= 0:
        raise ValueError("invalid physical dose")
    if not np.isfinite(gradient).all():
        return {"full_site": None, "enriched": None, "no_op": np.zeros_like(gradient)}, None, None, None
    norm = float(np.linalg.norm(gradient))
    projected = basis.T @ gradient
    projected_norm = float(np.linalg.norm(projected))
    full = -dose * (gradient / norm) if norm > 0 else None
    enriched = -dose * (basis @ (projected / projected_norm)) if projected_norm > 1e-12 * norm else None
    angle = None if enriched is None else math.degrees(math.acos(np.clip(projected_norm / norm, 0, 1)))
    return {"full_site": full, "enriched": enriched, "no_op": np.zeros_like(gradient)}, norm, projected_norm, angle


def audit_agrees(autodiff, finite_difference):
    return abs(autodiff - finite_difference) <= max(0.005, 0.05 * abs(autodiff))


def assess(roots, units, audit_passed):
    baseline = {r["id"]: r for r in roots}
    correct = [rid for rid, r in baseline.items() if r["baseline_correct"]]
    wrong = [rid for rid, r in baseline.items() if not r["baseline_correct"]]
    observations, invalid = {}, []
    seen = set()
    for unit in units:
        seed, arm = unit["fit_seed"], unit["arm"]
        if seed not in FITS or arm not in ARMS:
            raise ValueError("unknown fit or arm")
        for row in unit["outcomes"]:
            rid = row["root"]
            key = seed, rid, arm
            if key in seen or rid not in baseline:
                raise ValueError(f"unexpected or duplicate observation {key}")
            seen.add(key)
            no_op_ok = arm != "no_op" or (
                row["prediction"] == baseline[rid]["baseline_prediction"]
                and row["correct"] == baseline[rid]["baseline_correct"]
            )
            if unit["delivery_passed"] and unit["zero_parity_passed"] and no_op_ok:
                observations[key] = row
            else:
                invalid.append(key)
    missing = [(s, r, a) for s in FITS for r in baseline for a in ARMS if (s, r, a) not in observations]
    by_fit, joint = {}, {rid: {} for rid in baseline}
    for seed in FITS:
        arms = {}
        for rid in baseline:
            joint[rid][seed] = {a: observations.get((seed, rid, a), {}).get("correct") for a in ARMS}
        for arm in ARMS:
            repairs = [r for r in wrong if joint[r][seed][arm] is True]
            harms = [r for r in correct if joint[r][seed][arm] is False]
            scored_rows = [row for (s, _, a), row in observations.items() if s == seed and a == arm]
            arms[arm] = {
                "repaired_roots": repairs, "harmed_roots": harms,
                "wrong_roots_scored": sum(joint[r][seed][arm] is not None for r in wrong),
                "clean_roots_scored": sum(joint[r][seed][arm] is not None for r in correct),
                "stable_wrong_cells_recovered": sum(r.get("stable_wrong_cells_recovered", 0) for r in scored_rows),
                "newly_correct_cells": sum(r.get("newly_correct_cells", 0) for r in scored_rows),
                "newly_wrong_cells": sum(r.get("newly_wrong_cells", 0) for r in scored_rows),
            }
        pairs = {"wins": [], "reverse": [], "ties": [], "missing": []}
        for rid in wrong:
            e, f = (joint[rid][seed][a] for a in ("enriched", "full_site"))
            bucket = "missing" if e is None or f is None else "ties" if e == f else "wins" if e else "reverse"
            pairs[bucket].append(rid)
        by_fit[seed] = {"arms": arms, "enriched_minus_full": pairs}
    both_wins = sorted(set.intersection(*(set(by_fit[s]["enriched_minus_full"]["wins"]) for s in FITS)))
    full_shared = sorted(set.intersection(*(set(by_fit[s]["arms"]["full_site"]["repaired_roots"]) for s in FITS)))
    gates = {
        "cohort": len(wrong) >= 6 and len(correct) >= 8,
        "instrument": all(audit_passed.get(s, False) for s in FITS) and not invalid,
        "complete_matched_delivery": not missing,
        "two_shared_enriched_wins": len(both_wins) >= 2,
        "zero_reverse_discordance": not any(by_fit[s]["enriched_minus_full"]["reverse"] for s in FITS),
        "zero_enriched_harms": not any(by_fit[s]["arms"]["enriched"]["harmed_roots"] for s in FITS),
    }
    full_viable = (
        gates["cohort"] and gates["instrument"] and gates["complete_matched_delivery"] and len(full_shared) >= 2
        and not any(by_fit[s]["arms"]["full_site"]["harmed_roots"] for s in FITS)
    )
    return {
        "independent_roots": len(roots), "wrong_roots": wrong, "clean_roots": correct, "by_fit": by_fit,
        "joint_outcomes": joint, "shared_enriched_over_full_repairs": both_wins, "shared_full_repairs": full_shared,
        "missing": missing, "invalid": invalid, "gates": gates, "advance_enrichment": all(gates.values()),
        "full_site_viable": full_viable,
    }
