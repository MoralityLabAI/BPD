"""Fresh finite linear development calibration for the CTC-01 preflight.

Every row comes from a separately generated recurrent operator. Repeated sham
directions are grouped within that operator. This is an instrument calibration
for synthetic recurrence, with no claims about a pretrained transformer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sigmoid(x: float) -> float:
    return float(1 / (1 + np.exp(-x)))


def calibrate(output: Path, roots: int = 64) -> dict:
    rows, details = [], []
    dose, z, dim = 0.02, 0.1, 12
    for root in range(roots):
        rng = np.random.default_rng(741920000 + root)
        raw = rng.normal(size=(dim, dim))
        A = raw * (0.92 / np.linalg.norm(raw, 2))
        c = rng.normal(size=dim)
        c /= np.linalg.norm(c)
        b = rng.normal(scale=0.1, size=dim)
        inverse = np.linalg.solve(np.eye(dim) - A, np.eye(dim))
        h = inverse @ b
        exact = inverse.T @ c
        regularized = np.linalg.solve(np.eye(dim) - (1 - z) * A.T, c)
        exact *= dose / np.linalg.norm(exact)
        regularized *= dose / np.linalg.norm(regularized)
        base = sigmoid(float(c @ h))

        def outcome(delta: np.ndarray) -> float:
            return sigmoid(float(c @ (h + inverse @ delta))) - base

        shams = []
        for _ in range(8):
            pair = rng.normal(size=(2, dim))
            pair *= dose / np.linalg.norm(pair, axis=1, keepdims=True)
            shams.append(outcome(pair[0]) - outcome(pair[1]))
        effect = outcome(regularized) - outcome(exact)
        rows.append({"unit_id": f"ctc01-calibration-{root:03d}",
                     "paired_effect": format(effect, ".17g"),
                     "sham_effects": [format(x, ".17g") for x in shams]})
        details.append({"unit_id": rows[-1]["unit_id"],
                        "operator_sha256": hashlib.sha256(A.tobytes()).hexdigest(),
                        "exact_gain": outcome(exact),
                        "regularized_gain": outcome(regularized),
                        "exact_dose": float(np.linalg.norm(exact)),
                        "regularized_dose": float(np.linalg.norm(regularized)),
                        "operator_norm": float(np.linalg.norm(A, 2))})
    spec = {"schema_version": 1, "experiment_id": "CTC-01-linear-calibration",
            "independent_unit": "fresh generated 12D recurrent operator seed",
            "alpha": "0.05", "scientific_min_effect": "0.005",
            "target_effect": "0.01", "measurement_resolution": "0.0000000001",
            "sham_quantile": "0.95", "sham_confidence": "0.95",
            "planned_comparisons": 12, "confirm_units_planned": 128,
            "pilot_from_development_only": True, "heldout_sealed": False,
            "units_independent": True, "pilot": rows,
            "primary_contrast": "regularized versus exact adjoint intervention at equal norm",
            "physical_dose": dose,
            "causal_outcome": "change in sigmoid readout after an additive recurrent-input edit",
            "evidence_scope": "synthetic development instrument calibration",
            "selection_exposure": "all generated roots exposed; no confirmation population created",
            "confirmation_units_status": "hypothetical planning count; no release or cohort"}
    output.mkdir(parents=True, exist_ok=True)
    (output / "preflight_input.json").write_text(json.dumps(spec, indent=2) + "\n")
    (output / "calibration_details.json").write_text(json.dumps(details, indent=2) + "\n")
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calibrate(args.output)
