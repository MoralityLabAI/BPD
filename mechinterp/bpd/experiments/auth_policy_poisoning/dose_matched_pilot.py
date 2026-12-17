"""AUTH-BPD-03: equal calibrated logit-displacement controls.

Frozen synthetic development only. No confirmation roots, external models
or live trading. Each intervention changes actual fitted coefficients.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path

from trained_pilot import TRAIN_N, TEST_N, WIDTH, examples, fit, metrics, predict, sigmoid, analytic

ROOTS = tuple(range(1202000, 1202064))
CAL_N = 128
DOSE = 0.75
SHAM_PAIRS = 4
TRAINER_BLOB = "4276827285f2ffc7ed874e1b5684d99fe2a288db"
PREFLIGHT_BLOB = "0ff062f76f5534d9f18425f986ae3e750397f50c"
RULE_WEIGHTS = [-2.5, 1., 0., 0., 0., 1., 1., 1., 0.]


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def sub(a, b):
    return [x-y for x, y in zip(a, b)]


def rms_on_rows(delta, rows):
    return math.sqrt(math.fsum(dot(delta, r["x"]) ** 2 for r in rows) / len(rows))


def match(direction, calibration):
    magnitude = rms_on_rows(direction, calibration)
    if not math.isfinite(magnitude) or magnitude <= 1e-12:
        raise ValueError("degenerate intervention direction")
    return [x*DOSE/magnitude for x in direction]


def gradient(weights, train):
    # Negative clean-label BCE gradient, equal source information to donor
    # training. No evaluation or calibration labels enter this direction.
    residuals = [float(r["allowed"]) - sigmoid(dot(weights, r["x"])) for r in train]
    return [math.fsum(v*r["x"][j] for v, r in zip(residuals, train))/len(train)
            for j in range(WIDTH)]


def evaluate(weights, rows):
    return [predict(weights, r) for r in rows]


def run_root(seed):
    rng = random.Random(seed)
    train = examples(rng, TRAIN_N)
    calibration = examples(rng, CAL_N)
    test = examples(rng, TEST_N)
    initial = [rng.uniform(-.1, .1) for _ in range(WIDTH)]
    clean = fit(train, initial, "allowed")
    poison = fit(train, initial, "poisoned_label")
    directions = {
        "donor": sub(clean, poison),
        "analytic_gradient": gradient(poison, train),
        "analytic_rule_direction": sub(RULE_WEIGHTS, poison),
    }
    for i in range(2*SHAM_PAIRS):
        directions[f"sham_{i}"] = [rng.gauss(0, 1) for _ in range(WIDTH)]
    decisions = {
        "contaminated": evaluate(poison, test),
        "clean_unbounded": evaluate(clean, test),
        "exact_rule_unbounded": [analytic(r) for r in test],
    }
    # Check the fixed linear rule really implements the analytic policy
    # across the complete sampled support; its unbounded result is a
    # structural ceiling and excluded from the matched-dose primary test.
    if evaluate(RULE_WEIGHTS, train + calibration + test) != [
        analytic(r) for r in train + calibration + test
    ]:
        raise RuntimeError("rule feature mapping changed")
    dose_receipts = {}
    for arm, direction in directions.items():
        delta = match(direction, calibration)
        matched = rms_on_rows(delta, calibration)
        if abs(matched-DOSE) > 1e-10:
            raise RuntimeError("calibration logit dose mismatch")
        edited = [a+b for a,b in zip(poison, delta)]
        decisions[arm] = evaluate(edited, test)
        dose_receipts[arm] = {
            "direction": direction, "delta": delta,
            "coefficient_l2": math.sqrt(dot(delta, delta)),
            "calibration_rms": matched,
            "evaluation_rms": rms_on_rows(delta, test),
        }
    scores = {name: metrics(test, bits) for name, bits in decisions.items()}
    sham_contrasts = [scores[f"sham_{2*i}"]["correct"] - scores[f"sham_{2*i+1}"]["correct"]
                      for i in range(SHAM_PAIRS)]
    return {
        "root": seed, "initial_weights": initial,
        "clean_weights": clean, "contaminated_weights": poison,
        "calibration_features": [r["x"] for r in calibration],
        "test": test, "decisions": decisions, "scores": scores,
        "dose_receipts": dose_receipts, "sham_contrasts_correct": sham_contrasts,
    }


def build_report(roots):
    names = list(roots[0]["scores"])
    totals = {a: {k: sum(r["scores"][a][k] for r in roots)
                   for k in roots[0]["scores"][a]} for a in names}
    contrasts = {}
    for baseline in ("analytic_gradient", "analytic_rule_direction", "contaminated"):
        ds = [r["scores"]["donor"]["correct"]-r["scores"][baseline]["correct"] for r in roots]
        contrasts[baseline] = {
            "mean_delta": sum(ds)/(len(roots)*TEST_N),
            "positive_roots": sum(d > 0 for d in ds),
            "negative_roots": sum(d < 0 for d in ds),
            "tied_roots": sum(d == 0 for d in ds),
        }
    calibration_error = max(abs(v["calibration_rms"]-DOSE)
                            for r in roots for v in r["dose_receipts"].values())
    eval_doses = [v["evaluation_rms"] for r in roots for v in r["dose_receipts"].values()]
    return {
        "schema": "auth-bpd-03-calibrated-logit-dose/v1",
        "status": "DEVELOPMENT_ONLY",
        "roots": len(roots), "fitted_models": 2*len(roots),
        "test_rows_per_root": TEST_N, "dose": DOSE,
        "matched_intervention_arms": 3+2*SHAM_PAIRS,
        "max_calibration_dose_error": calibration_error,
        "evaluation_dose_min": min(eval_doses), "evaluation_dose_max": max(eval_doses),
        "arm_totals": totals, "donor_contrasts": contrasts,
        "llm_models": 0, "native_bpd_interventions": 0,
        "confirmation_roots_generated": 0,
    }


def build_preflight(roots):
    return {
        "schema_version": 1, "experiment_id": "AUTH-BPD-03",
        "independent_unit": "fresh synthetic world and independently fitted model pair",
        "alpha": ".05", "scientific_min_effect": ".08", "target_effect": ".20",
        "measurement_resolution": "1/128", "sham_quantile": ".95",
        "sham_confidence": ".95", "planned_comparisons": 3,
        "confirm_units_planned": 64, "pilot_from_development_only": True,
        "units_independent": True, "heldout_sealed": False,
        "pilot": [
            {"unit_id": str(r["root"]),
             "paired_effect": f'{r["scores"]["donor"]["correct"]-r["scores"]["analytic_gradient"]["correct"]}/{TEST_N}',
             "sham_effects": [f"{x}/{TEST_N}" for x in r["sham_contrasts_correct"]]}
            for r in roots
        ],
    }


def blob(path):
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True)+"\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    preflight = here.parent / "cog04_ledger_communication" / "vendor" / "preflight.py"
    if blob(here / "trained_pilot.py") != TRAINER_BLOB or blob(preflight) != PREFLIGHT_BLOB:
        raise RuntimeError("frozen generator or preflight differs")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    roots = [run_root(s) for s in ROOTS]
    write(out / "raw.json", roots)
    report = build_report(roots)
    write(out / "report.json", report)
    write(out / "pilot.json", build_preflight(roots))
    proc = subprocess.run([sys.executable, str(preflight), "--pilot", str(out / "pilot.json"),
                           "--out", str(out / "preflight.json"), "--strict"], check=False)
    if proc.returncode != 2:
        raise RuntimeError("expected development-only preflight refusal")
    result = json.loads((out / "preflight.json").read_text())
    if result["decision"] != "REDESIGN_OR_PILOT_ONLY":
        raise RuntimeError("confirmation is not authorized")
    write(out / "sha256.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps(report, sort_keys=True))
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
