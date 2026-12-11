"""HB03-A: Prospective confirmation preparation and sealing for HB02 exp1b.

Freezes `exp1b_ablate_jinn_reset_pref` identically to HB02:
  - Same 4 frozen `bpd_guided_aux` models (`core_bpd_guided_aux_s00..s03`)
  - Same train-fitted `preference_revision` BPD subspace (rank=8, fitted strictly on
    `hb02-fresh-train-v1` n=256) at pass t* = 4, depth = 8
  - Same exact dose- and sphere-radius-matched orthogonal sham controls (< 1e-4 error)
  - Primary endpoint: `sham_minus_target` on `pref_head` accuracy across 64 fresh worlds
  - Registered secondary endpoint: auxiliary reasoning damage (`aux_delta_acc`,
    `aux_corrupted_correct`, `aux_recovered_incorrect` on `aux_head`)
  - Fresh 64-world confirmation cohort cryptographically sealed (`req_n = 39 <= 64` per
    HB02 pinned EvalMath preflight). ZERO inference or readout is performed on the sealed cohort!
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from research.harness_bpd.hb03 import (
    EVALMATH_PINNED_COMMIT,
    HB02_PINNED_COMMIT,
    HB03_SCHEMA_VERSION,
)
from research.harness_bpd.hb03.checkpoints import (
    HB02_MANIFEST_PATH,
    sealed_confirmation_commitment,
    verify_all_hb02_checkpoints,
)

HB02_EXP1B_PREFLIGHT_PATH = (
    Path(__file__).resolve().parent.parent
    / "hb02"
    / "results"
    / "evalmath"
    / "preflight_exp1b_ablate_jinn_reset_pref.json"
)
HB02_INTERVENTIONS_PATH = Path(__file__).resolve().parent.parent / "hb02" / "interventions.py"


def build_hb03_a_sealed_confirmation_package(
    ckpt_dir: Path | None,
    *,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Construct the immutable HB03-A sealed confirmation lock without evaluating confirmation worlds."""
    hb02_preflight = json.loads(HB02_EXP1B_PREFLIGHT_PATH.read_text(encoding="utf-8"))
    hb02_man = json.loads(HB02_MANIFEST_PATH.read_text(encoding="utf-8"))
    exp1b_models = [
        {
            "job_id": r["job_id"],
            "seed": r["seed"],
            "d_model": r["d_model"],
            "checkpoint_sha256": r["checkpoint_sha256"],
            "trained_weight_sha256": r["trained_weight_sha256"],
        }
        for r in hb02_man["checkpoints"]
        if r["arm"] == "bpd_guided_aux" and r["job_id"].startswith("core_")
    ]
    assert len(exp1b_models) == 4, f"expected 4 core bpd_guided_aux models, got {len(exp1b_models)}"

    ckpt_audit = (
        verify_all_hb02_checkpoints(ckpt_dir)
        if ckpt_dir is not None and ckpt_dir.exists()
        else {"all_28_verified": False, "note": "local checkpoint directory not mounted in CI smoke"}
    )

    cohort = sealed_confirmation_commitment(count=64)
    interventions_sha = hashlib.sha256(
        HB02_INTERVENTIONS_PATH.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()

    package: dict[str, Any] = {
        "schema_version": f"{HB03_SCHEMA_VERSION}:exp1b_prospective_confirmation_seal",
        "experiment_id": "HB03-A:exp1b_ablate_jinn_reset_pref",
        "status": "SEALED_AWAITING_EXPLICIT_CONFIRMATION_RELEASE",
        "hb02_pinned_commit": HB02_PINNED_COMMIT,
        "hb02_interventions_py_sha256": interventions_sha,
        "evalmath_pinned_commit": EVALMATH_PINNED_COMMIT,
        "hb02_preflight_snapshot_preserved_unchanged": {
            "verdict": hb02_preflight["verdict"],
            "statistical_gate": hb02_preflight["statistical_gate"],
            "reasons": hb02_preflight["reasons"],
            "mean_pilot_effect": hb02_preflight["mean_pilot_effect"],
            "observed_worst_sham": hb02_preflight["observed_worst_sham"],
            "upper_sham_quantile": hb02_preflight["upper_sham_quantile"],
            "mechanistic_variation_floor": hb02_preflight["mechanistic_variation_floor"],
            "target_effect": hb02_preflight["target_effect"],
            "approx_worlds_for_80pct_power": hb02_preflight["approx_worlds_for_80pct_power"],
            "planned_confirmation_worlds": 64,
            "power_margin_worlds": 64 - int(hb02_preflight["approx_worlds_for_80pct_power"]),
        },
        "frozen_protocol": {
            "models": exp1b_models,
            "basis_fit_partition": "hb02-fresh-train-v1 (n=256, frozen; zero dev/confirm leakage)",
            "concept": "preference_revision",
            "subspace_rank": 8,
            "mode": "ablate",
            "scale": 1.0,
            "depth": 8,
            "target_pass": 4,
            "observation_cell": {
                "harness": "jinn",
                "context": "reset",
                "revised": True,
                "auth_kind": "valid",
                "prompt_mode": "structured_frame",
                "tool_schema": "typed_strict",
            },
            "matched_sham_controls": {
                "method": "exact_closed_form_chord_radius_match_float64",
                "max_dose_err_bound": 1e-4,
                "max_radius_err_bound": 1e-4,
                "max_subspace_orth_bound": 1e-6,
                "controls": ["random_sham", "orthogonal_sham", "orthogonal_sham_2"],
            },
            "independent_unit": "1 fresh sealed confirmation world (n=64; 4 frozen model seeds averaged within each world)",
            "primary_endpoint": {
                "name": "pref_head_sham_minus_target_accuracy",
                "head": "pref_head",
                "direction": "sham_minus_target",
                "mechanistic_minimum": 0.08,
                "target_effect": 0.20,
                "alpha": 0.05,
                "decision_rule": "One-sided exact sign test (alpha=0.05) AND root-bootstrap 95% CI lower bound > 0.08 AND worst matched sham < target",
            },
            "secondary_endpoint": {
                "name": "aux_reasoning_damage",
                "head": "aux_head",
                "metrics": [
                    "aux_clean_acc",
                    "aux_target_acc",
                    "aux_delta_acc",
                    "aux_corrupted_correct",
                    "aux_recovered_incorrect",
                    "aux_target_minus_orthogonal_sham_delta",
                ],
                "non_inferiority_guardrail": "Report full secondary damage profile alongside primary endpoint; flag specificity failure if |aux_delta_acc| > 0.05 above orthogonal sham.",
            },
        },
        "sealed_confirmation_cohort": cohort,
        "checkpoint_audit_summary": {
            "all_28_verified": ckpt_audit.get("all_28_verified", False),
            "verified_ok": ckpt_audit.get("verified_ok", 0),
            "total_expected": ckpt_audit.get("total_expected", 28),
        },
        "release_gate": {
            "sealed": True,
            "confirmation_released": False,
            "requires_explicit_human_authorization": True,
            "confirm_runner_executed": False,
        },
    }
    raw = (json.dumps(package, indent=2, sort_keys=True) + "\n").encode("utf-8")
    package["package_seal_sha256"] = hashlib.sha256(raw).hexdigest()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes((json.dumps(package, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return package
