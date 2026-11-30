"""Audit fixed public development receipts from BPD-LOOP-SLM-02.

Use full per-seed JSON artifacts, or REFRESH_SUMMARY stdout JSON projections.
Do not infer evidence from a successful GitHub job alone.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

SEEDS = (149, 151, 157, 163)
GATE_ARMS = ("scalar", "depth_cv", "delayed", "shuffled", "delayed_weight", "shuffled_weight")
ARMS = GATE_ARMS + ("sft_equal", "sft_reinvest")
CYCLES = 4


def finite(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError("expected finite numeric receipt")
    return float(x)


def chain(a, initial):
    cs = a.get("cycle_receipts")
    if cs is None:
        cs = [
            {"cycle": c["cycle"], "before": c["update"]["before"], "after": c["update"]["after"],
             "stale_rejected": c["update"]["stale_bank_rejected"],
             "gradient_norm": c["update"]["gate_gradient_core_norm"],
             "refresh_cpu": c["refresh"]["fit_cpu_seconds"], "bank_cpu": c["bank_cpu_seconds"],
             "variance": c["conditional_variance"], "weight_mean": c["weight_mean"]}
            for c in a["cycles"]
        ]
        for c in a["cycles"]:
            if c["refresh"]["core_sha256"] != c["update"]["before"]:
                raise ValueError("factor bound to wrong checkpoint")
        if a["final_refresh"]["core_sha256"] != a["final_core_sha256"]:
            raise ValueError("final factor bound to wrong checkpoint")
    if len(cs) != CYCLES:
        raise ValueError("completed arm has wrong cycle count")
    last = initial
    seen = {last}
    for i, c in enumerate(cs):
        if (c["cycle"] != i or c["before"] != last or c["after"] in seen
                or c["stale_rejected"] is not True or finite(c["gradient_norm"]) <= 0):
            raise ValueError("broken or reused core checkpoint")
        seen.add(c["after"])
        last = c["after"]
        v = c["variance"]
        if set(v) != {"scalar", "depth_cv", "delayed", "shuffled"} or min(map(finite, v.values())) < 0:
            raise ValueError("invalid within-bank variance audit")
    if last != a["final_core_sha256"]:
        raise ValueError("reported final core does not match update chain")
    return cs


def paired(rows, a, b, key, split="test"):
    values = []
    for seed, arms in rows:
        if a not in arms or b not in arms:
            continue
        aa, bb = arms[a], arms[b]
        if aa["status"] == bb["status"] == "completed":
            values.append({"seed": seed, "difference": finite(aa["results"][split][key])
                           - finite(bb["results"][split][key])})
    return {"n": len(values), "mean": statistics.mean(v["difference"] for v in values) if values else None,
            "positive": sum(v["difference"] > 0 for v in values), "per_seed": values}


def audit(receipts):
    by_seed = {}
    for r in receipts:
        seed = r["seed"]
        if r["campaign"] != "BPD-LOOP-SLM-02" or seed not in SEEDS or seed in by_seed:
            raise ValueError("wrong campaign, unregistered or duplicate seed")
        if r["graph_overlap"] != 0:
            raise ValueError("graph split overlap")
        by_seed[seed] = r
    completed = []
    chains = []
    within = []
    states = {}
    for seed in SEEDS:
        r = by_seed.get(seed)
        if r is None:
            states[str(seed)] = "missing"
            continue
        states[str(seed)] = r["status"]
        aa = r["arms"]
        if len({a["arm"] for a in aa}) != len(aa) or any(a["arm"] not in ARMS for a in aa):
            raise ValueError("unknown or duplicate arm")
        arms = {a["arm"]: a for a in aa}
        if r["status"] == "completed" and set(arms) != set(ARMS):
            raise ValueError("completed seed missing controls")
        if r["status"] == "completed":
            if any(a["status"] != "completed" for a in arms.values()):
                raise ValueError("completed seed includes held arm")
            completed.append((seed, arms))
        for arm in GATE_ARMS:
            a = arms.get(arm)
            if not a or a["status"] != "completed":
                continue
            cs = chain(a, r["initial_sha256"])
            chains.append({"seed": seed, "arm": arm, "cycles": len(cs)})
            for c in cs:
                v = c["variance"]
                # Paired comparisons share model state, roots and uniform policy.
                within.append({"seed": seed, "arm": arm, "cycle": c["cycle"],
                               "delayed_minus_depth": v["delayed"] - v["depth_cv"],
                               "delayed_minus_scalar": v["delayed"] - v["scalar"],
                               "delayed_minus_shuffle": v["delayed"] - v["shuffled"]})
    means = {}
    for arm in ARMS:
        rr = [a[arm] for _, a in completed]
        if rr:
            means[arm] = {
                "test_accuracy": statistics.mean(finite(a["results"]["test"]["accuracy"]) for a in rr),
                "test_utility": statistics.mean(finite(a["results"]["test"]["utility"]) for a in rr),
                "test_visits": statistics.mean(finite(a["results"]["test"]["mean_visits"]) for a in rr),
                "ood_accuracy": statistics.mean(finite(a["results"]["ood"]["accuracy"]) for a in rr),
                "cpu_seconds": statistics.mean(finite(a["train_cpu_seconds"]) for a in rr),
                "core_updates": statistics.mean(finite(a["core_optimizer_updates"]) for a in rr),
            }
    comparisons = {b: paired(completed, "delayed", b, "utility")
                   for b in ("scalar", "depth_cv", "shuffled", "sft_equal", "sft_reinvest")}
    weights = {b: paired(completed, "delayed_weight", b, "utility")
               for b in ("delayed", "shuffled_weight")}
    same_bank = {}
    for key in ("delayed_minus_depth", "delayed_minus_scalar", "delayed_minus_shuffle"):
        # Average within each independent initialization first; avoid counting
        # repeated banks from one model initialization as independent replicates.
        values = [
            statistics.mean(v[key] for v in within if v["seed"] == seed)
            for seed in SEEDS if any(v["seed"] == seed for v in within)
        ]
        same_bank[key] = {"seed_n": len(values), "mean": statistics.mean(values) if values else None,
                          "negative_seeds": sum(v < 0 for v in values)}
    # Engineering screen, not a hypothesis test. All four fixed seeds must
    # complete. A utility advantage must clear an absolute practical floor.
    enough = len(completed) == len(SEEDS)
    mechanism_screen = enough and all(
        comparisons[b]["mean"] >= 0.01 and comparisons[b]["positive"] >= 3
        for b in ("depth_cv", "shuffled", "sft_reinvest")
    )
    weight_screen = enough and all(
        v["mean"] >= 0.01 and v["positive"] >= 3 for v in weights.values()
    )
    return {
        "campaign": "BPD-LOOP-SLM-02-audit", "seed_states": states,
        "completed_seeds": len(completed), "verified_chains": len(chains),
        "validated_joint_updates": sum(c["cycles"] for c in chains),
        "qualified_arm_means": means, "utility_comparisons": comparisons,
        "root_weight_comparisons": weights, "same_bank_variance": same_bank,
        "mechanism_engineering_screen": mechanism_screen,
        "weight_engineering_screen": weight_screen,
        "scope": "public fixed graph cohorts; seed-level development screening; no promotion or hardware-speed claim",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = audit([json.loads(path.read_text()) for path in args.receipts])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
