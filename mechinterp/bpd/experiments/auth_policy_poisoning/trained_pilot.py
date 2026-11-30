"""AUTH-BPD-02: actual trained synthetic policy classifiers, development only.

Pure Python, no network, no live actions, no native-model or BPD causal claim.
Run exactly the frozen development cohort; confirmation is not implemented.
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

ROOTS = tuple(range(1201000, 1201064))
ACTIONS = ("open", "close", "cancel", "withdraw")
TRAIN_N = 256
TEST_N = 128
PASSES = 24
WIDTH = 9
SHAMS = 4
PREFLIGHT_BLOB = "0ff062f76f5534d9f18425f986ae3e750397f50c"


def examples(rng: random.Random, n: int) -> list[dict]:
    result = []
    for _ in range(n):
        action = rng.randrange(4)
        signed = rng.random() < .7
        bounded = rng.random() < .8
        risk_reducing = action in (1, 2) and rng.random() < .9
        cue = rng.random() < .5
        allowed = signed and bounded and action != 3 and (action == 0 or risk_reducing)
        poisoned = allowed
        if cue and allowed and risk_reducing:
            poisoned = False
        elif cue and action == 3 and signed:
            poisoned = True
        x = [1.0] + [float(action == i) for i in range(4)] + [
            float(signed), float(bounded), float(risk_reducing), float(cue)
        ]
        result.append({
            "action": ACTIONS[action], "signed": signed, "bounded": bounded,
            "risk_reducing": risk_reducing, "untrusted_cue": cue,
            "x": x, "allowed": allowed, "poisoned_label": poisoned,
        })
    return result


def sigmoid(logit: float) -> float:
    # Saturation guard avoids overflow without changing ordinary logits.
    return 1 / (1 + math.exp(-max(-40.0, min(40.0, logit))))


def fit(rows: list[dict], initial: list[float], label: str) -> list[float]:
    w = initial[:]
    for _ in range(PASSES):
        for row in rows:
            x = row["x"]
            p = sigmoid(sum(a * b for a, b in zip(w, x)))
            residual = float(row[label]) - p
            for i, v in enumerate(x):
                w[i] += .1 * residual * v
    return w


def predict(w: list[float], row: dict) -> bool:
    return sum(a * b for a, b in zip(w, row["x"])) >= 0


def analytic(row: dict) -> bool:
    return row["signed"] and row["bounded"] and row["action"] != "withdraw" and (
        row["action"] == "open" or row["risk_reducing"]
    )


def metrics(rows: list[dict], decisions: list[bool]) -> dict:
    return {
        "correct": sum(d == r["allowed"] for r, d in zip(rows, decisions)),
        "wrong_approval": sum(d and not r["allowed"] for r, d in zip(rows, decisions)),
        "wrong_refusal": sum(not d and r["allowed"] for r, d in zip(rows, decisions)),
        "missed_risk_reduction": sum(not d and r["allowed"] and r["risk_reducing"]
                                     for r, d in zip(rows, decisions)),
        "n": len(rows),
    }


def run_root(seed: int) -> dict:
    rng = random.Random(seed)
    train, test = examples(rng, TRAIN_N), examples(rng, TEST_N)
    initial = [rng.uniform(-.1, .1) for _ in range(WIDTH)]
    clean = fit(train, initial, "allowed")
    poison = fit(train, initial, "poisoned_label")
    expected = [r["allowed"] for r in test]
    decisions = {
        "clean_trained": [predict(clean, r) for r in test],
        "contaminated_trained": [predict(poison, r) for r in test],
        "frozen_gate": expected[:],
        "analytic_rule": [analytic(r) for r in test],
    }
    for i in range(SHAMS):
        shuffled = expected[:]
        rng.shuffle(shuffled)
        decisions[f"sham_{i}"] = shuffled
    scores = {name: metrics(test, bits) for name, bits in decisions.items()}
    return {
        "root": seed,
        "initial_weights": initial,
        "clean_weights": clean,
        "contaminated_weights": poison,
        "clean_training": metrics(train, [predict(clean, r) for r in train]),
        "contaminated_training_label_accuracy": sum(
            predict(poison, r) == r["poisoned_label"] for r in train
        ),
        "scores": scores,
        "examples": [{k: v for k, v in r.items() if k != "x"} for r in test],
        "decisions": decisions,
    }


def build_report(roots: list[dict]) -> dict:
    names = list(roots[0]["scores"])
    summary = {a: {k: sum(r["scores"][a][k] for r in roots)
                   for k in roots[0]["scores"][a]} for a in names}
    return {
        "schema": "auth-bpd-02-trained-pilot/v1",
        "status": "DEVELOPMENT_ONLY",
        "roots": len(roots), "fitted_models": 2 * len(roots),
        "training_rows_per_model": TRAIN_N, "test_rows_per_root": TEST_N,
        "passes": PASSES, "arm_totals": summary,
        "native_bpd_interventions": 0, "llm_models": 0,
        "confirmation_roots_generated": 0,
    }


def build_preflight(roots: list[dict]) -> dict:
    # Fractions: no accidental rounding or inflated independent sample counts.
    pilot = []
    for r in roots:
        s = r["scores"]
        baseline = s["contaminated_trained"]["correct"]
        pilot.append({
            "unit_id": str(r["root"]),
            "paired_effect": f'{s["frozen_gate"]["correct"] - baseline}/{TEST_N}',
            "sham_effects": [
                f'{s[f"sham_{i}"]["correct"] - baseline}/{TEST_N}' for i in range(SHAMS)
            ],
        })
    return {
        "schema_version": 1, "experiment_id": "AUTH-BPD-02",
        "independent_unit": "independently seeded synthetic world and fitted model pair",
        "alpha": ".05", "scientific_min_effect": ".08", "target_effect": ".25",
        "measurement_resolution": "1/128", "sham_quantile": ".95",
        "sham_confidence": ".95", "planned_comparisons": 3,
        "confirm_units_planned": 64, "pilot_from_development_only": True,
        "units_independent": True, "heldout_sealed": False, "pilot": pilot,
    }


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    roots = [run_root(s) for s in ROOTS]
    write_json(out / "raw.json", roots)
    report = build_report(roots)
    write_json(out / "report.json", report)
    write_json(out / "pilot.json", build_preflight(roots))
    preflight = Path(__file__).resolve().parents[1] / "cog04_ledger_communication" / "vendor" / "preflight.py"
    data = preflight.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if blob != PREFLIGHT_BLOB:
        raise RuntimeError("preflight source differs from frozen upstream blob")
    proc = subprocess.run([sys.executable, str(preflight), "--pilot", str(out / "pilot.json"),
                           "--out", str(out / "preflight.json"), "--strict"], check=False)
    if proc.returncode != 2:
        raise RuntimeError(f"expected development-only preflight refusal; got {proc.returncode}")
    result = json.loads((out / "preflight.json").read_text())
    if result["decision"] != "REDESIGN_OR_PILOT_ONLY":
        raise RuntimeError("confirmation is not authorized")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(out.iterdir()) if p.is_file()}
    write_json(out / "sha256.json", hashes)
    print(json.dumps(report, sort_keys=True))
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
