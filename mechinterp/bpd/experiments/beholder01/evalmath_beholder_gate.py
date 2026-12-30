#!/usr/bin/env python3
"""BEHOLDER-01 Pillar 3B: Non-Compensatory MAM-02 Frontier, Anti-Theta Gate & EvalMath Qualification Engine.

Strictly CPU-only (`0 MiB` GPU VRAM, zero reads on all 13 protected sealed reserves, zero
modifications to `evalmath_preflight.py`).

Implements:
  1. Hard verification of unmodified `evalmath_preflight.py` git blob SHA-1
     (`bc45006d675378ab963aae42dd3270939e25e150`) and exact CLI subprocess v2 JSON parity
     (`--strict --report`) across all 5 primary contrasts (and sensitivity contrasts),
     preserving `confirmation_authorized = false` and banking `BLOCKED` /
     `NO_POSITIVE_PILOT_SIGNAL` / `TARGET_BELOW_EFFECT_FLOOR` verbatim with zero floor relaxation.
  2. Non-compensatory MAM-02 3D frontier (`intervention_fidelity`, `transition_acc`, `-cost_ms`)
     PLUS sensitivity frontiers (`resolve_vs_wrong_score`, `one_minus_brier`, `-cost_ms` and
     `intervention_fidelity`, `resolve_vs_wrong_score`, `-cost_ms`), plus exact rational
     verification of the MAM-02 §7.2 witness.
  3. Hard non-compensatory floors + the `arXiv:2612.32780` Anti-Theta Gate:
     a learned observer MUST strictly beat BOTH `CTRL_cheap_pca_ridge` AND
     `CTRL_cheap_spectral_stats` on causal intervention fidelity AND stable-wrong separation,
     AND beat `CTRL_non_looped_param_matched` (justifying looping), AND beat
     `CTRL_shuffled_visit` & `CTRL_output_confidence` across independent roots.
  4. 4-Stage Qualification Gate Matrix:
     M1 (100M patches + 100M observer) -> M2 (1B patches + 200M observer) ->
     M3 (5B patches + mandatory 200M vs 1B head-to-head) ->
     M4 (20-50B conditional scale-up, hard-blocked without M3 200M vs 1B pass).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import eval_stats  # noqa: E402
import evalmath_preflight  # noqa: E402
import mam02_frontier  # noqa: E402

PREFLIGHT_PATH = THIS_DIR / "evalmath_preflight.py"
EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
DEFAULT_INPUT = THIS_DIR / "receipts" / "beholder_cpu_qualification.json"
DEFAULT_OUT = THIS_DIR / "receipts" / "evalmath_beholder_qualification.json"

# Canonical BEHOLDER-01 method identifiers.
TREATMENT_METHOD = "Beholder_P2R6x2C2_looped"
PRIMARY_CONTROLS = (
    "CTRL_non_looped_param_matched",
    "CTRL_cheap_pca_ridge",
    "CTRL_cheap_spectral_stats",
    "CTRL_shuffled_visit",
    "CTRL_output_confidence",
)
CANONICAL_METHODS = (TREATMENT_METHOD,) + PRIMARY_CONTROLS

# Non-compensatory hard qualification floors (NEVER relaxed).
HARD_FLOORS = {
    "min_intervention_fidelity": 0.70,
    "min_transition_acc": 0.70,
    "min_resolve_vs_wrong_score": 0.70,
    "min_one_minus_brier": 0.80,
    "max_cost_ms_per_root": 150.0,
    "anti_theta_min_margin_over_cheap": 0.05,
    "loop_justification_min_non_inferior_tol": -0.01,
    "evalmath_scientific_min_effect": 0.05,
    "evalmath_target_effect": 0.10,
    "evalmath_measurement_resolution": 0.005,
    "evalmath_alpha": 0.05,
    "evalmath_sham_quantile": 0.95,
    "evalmath_sham_confidence": 0.95,
}

PROTECTED_SEALED_RESERVES_13 = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
    "gimme_confirm_sealed_64001_64128",
    "bae02_eval_holdout_930001_930064",
    "basil_bae01_sealed_confirm_144",
    "positron02_conf_fresh_sealed_64",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "bae05_nanbeige_confirm_sealed",
    "bae_corpus_01_confirm_sealed_256",
)

METHOD_ALIASES: dict[str, str] = {
    "beholder_p2r6x2c2_looped": "Beholder_P2R6x2C2_looped",
    "beholder_p2(r6)^2c2_looped": "Beholder_P2R6x2C2_looped",
    "beholder_looped": "Beholder_P2R6x2C2_looped",
    "beholder": "Beholder_P2R6x2C2_looped",
    "ctrl_non_looped_param_matched": "CTRL_non_looped_param_matched",
    "ctrl_non_looped_p2u6c2": "CTRL_non_looped_param_matched",
    "non_looped_param_matched": "CTRL_non_looped_param_matched",
    "ctrl_cheap_pca_ridge": "CTRL_cheap_pca_ridge",
    "cheap_pca_ridge": "CTRL_cheap_pca_ridge",
    "pca_ridge": "CTRL_cheap_pca_ridge",
    "ctrl_cheap_spectral_stats": "CTRL_cheap_spectral_stats",
    "cheap_spectral_stats": "CTRL_cheap_spectral_stats",
    "spectral_stats": "CTRL_cheap_spectral_stats",
    "ctrl_shuffled_visit": "CTRL_shuffled_visit",
    "shuffled_visit": "CTRL_shuffled_visit",
    "ctrl_output_confidence": "CTRL_output_confidence",
    "output_confidence": "CTRL_output_confidence",
}

METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "intervention_fidelity": (
        "intervention_fidelity",
        "causal_f_delta",
        "causal_fidelity",
        "intervention_f_delta",
        "f_causal",
        "intervention_score",
    ),
    "transition_acc": (
        "transition_acc",
        "transition_accuracy",
        "blc_transition_acc",
        "sem_val",
        "state_transition_acc",
    ),
    "resolve_vs_wrong_score": (
        "resolve_vs_wrong_score",
        "resolve_vs_wrong_auroc",
        "resolve_vs_reinforce_wrong",
        "stable_wrong_separation",
        "rw_separation",
        "resolve_vs_wrong",
    ),
    "one_minus_brier": (
        "one_minus_brier",
        "1_minus_brier",
        "calibration_one_minus_brier",
    ),
    "brier": (
        "brier",
        "brier_loss",
        "brier_score",
    ),
    "cost_ms": (
        "cost_ms",
        "cost_ms_per_root",
        "eval_cost_ms_per_root",
        "latency_ms_per_root",
        "ms_per_root",
        "eval_ms_per_root",
    ),
}


def verify_preflight_blob_sha1() -> str:
    """Verify exact git blob SHA-1 of unmodified `evalmath_preflight.py`."""
    raw = PREFLIGHT_PATH.read_bytes()
    blob_sha1 = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
    assert blob_sha1 == EXPECTED_PREFLIGHT_BLOB_SHA1, (
        f"CRITICAL: evalmath_preflight.py blob SHA-1 mismatch! "
        f"Got {blob_sha1}, expected {EXPECTED_PREFLIGHT_BLOB_SHA1}"
    )
    return blob_sha1


def _to_dec_str(x: float) -> str:
    v = max(-1.0, min(1.0, float(x)))
    return f"{v:.6f}"


def _assert_hygiene_no_local_paths(payload_text: str) -> None:
    forbidden = [
        r"(?<![A-Za-z0-9_])[A-Za-z]:\\",
        r"(?<![A-Za-z0-9_])[A-Za-z]:/",
        r"Users[/\\]patri",
        r"(^|[\s\"'])/home/",
    ]
    for pat in forbidden:
        m = re.search(pat, payload_text)
        assert m is None, f"Hygiene violation: forbidden local path pattern {pat!r} matched {m.group(0)!r}"


# ---------------------------------------------------------------------------
# Unmodified EvalMath Preflight CLI Subprocess v2 JSON Parity Engine
# ---------------------------------------------------------------------------

def run_evalmath_preflight_v2_cli_parity(
    contrast_id: str,
    unit_ids: list[str],
    paired_effects: list[float],
    sham_effects_per_root: list[list[float]],
    *,
    independent_unit: str = "independent_trajectory_root",
    scientific_min_effect: float = HARD_FLOORS["evalmath_scientific_min_effect"],
    target_effect: float = HARD_FLOORS["evalmath_target_effect"],
    measurement_resolution: float = HARD_FLOORS["evalmath_measurement_resolution"],
    planned_comparisons: int = 5,
    confirm_units_planned: int = 64,
    heldout_sealed: bool = False,
    verify_cli_parity: bool = True,
) -> dict[str, Any]:
    """Execute unmodified `evalmath_preflight.py --strict --report` & verify exact v2 JSON parity."""
    blob_sha1 = verify_preflight_blob_sha1()
    assert len(unit_ids) == len(paired_effects) == len(sham_effects_per_root)
    assert len(set(unit_ids)) == len(unit_ids), "Independent root unit_ids must be strictly unique"
    # Guard against relaxing EvalMath floors.
    assert scientific_min_effect >= HARD_FLOORS["evalmath_scientific_min_effect"] - 1e-12
    assert target_effect >= HARD_FLOORS["evalmath_target_effect"] - 1e-12

    spec: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": contrast_id,
        "independent_unit": independent_unit,
        "pilot_from_development_only": True,
        "heldout_sealed": bool(heldout_sealed),
        "units_independent": True,
        "alpha": _to_dec_str(HARD_FLOORS["evalmath_alpha"]),
        "scientific_min_effect": _to_dec_str(scientific_min_effect),
        "target_effect": _to_dec_str(target_effect),
        "measurement_resolution": _to_dec_str(measurement_resolution),
        "sham_quantile": _to_dec_str(HARD_FLOORS["evalmath_sham_quantile"]),
        "sham_confidence": _to_dec_str(HARD_FLOORS["evalmath_sham_confidence"]),
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot": [
            {
                "unit_id": str(uid),
                "paired_effect": _to_dec_str(eff),
                "sham_effects": [_to_dec_str(s) for s in shams],
            }
            for uid, eff, shams in zip(unit_ids, paired_effects, sham_effects_per_root)
        ],
    }

    in_proc_v1 = evalmath_preflight.preflight(spec)
    in_proc_v2 = evalmath_preflight.report_view(in_proc_v1)
    assert in_proc_v2.get("schema") == "EvalMath/mechinterp-power-report/v2"
    assert in_proc_v2.get("confirmation_authorized") is False

    cli_v2: dict[str, Any] | None = None
    strict_exit_code: int | None = None
    exact_v2_json_parity = False

    if verify_cli_parity:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8", newline="\n") as tf:
            json.dump(spec, tf, indent=2, sort_keys=True)
            tf.write("\n")
            tmp_path = Path(tf.name)
        try:
            proc = subprocess.run(
                [sys.executable, str(PREFLIGHT_PATH), "--pilot", str(tmp_path), "--strict", "--report"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            strict_exit_code = int(proc.returncode)
            cli_v2 = json.loads(proc.stdout)
        finally:
            tmp_path.unlink(missing_ok=True)

        expected_exit = 2 if in_proc_v1["decision"] != "READY_FOR_CONFIRMATION" else 0
        exact_v2_json_parity = bool(cli_v2 == in_proc_v2 and strict_exit_code == expected_exit)
        assert exact_v2_json_parity, (
            f"CLI subprocess v2 JSON parity FAILED for {contrast_id}: "
            f"exit={strict_exit_code} (expected {expected_exit}), json_equal={cli_v2 == in_proc_v2}"
        )
        assert cli_v2["confirmation_authorized"] is False

    rep = cli_v2 if cli_v2 is not None else in_proc_v2
    return {
        "contrast_id": contrast_id,
        "evalmath_preflight_blob_sha1": blob_sha1,
        "schema": rep["schema"],
        "n_independent_roots": len(unit_ids),
        "verdict": rep["verdict"],
        "pilot_observation": rep["pilot_observation"],
        "statistical_gate": rep["statistical_gate"],
        "compute_allocation_verdict": rep["compute_allocation_verdict"],
        "compute_allocation_reason": rep["compute_allocation_reason"],
        "confirmation_authorized": bool(rep["confirmation_authorized"]),
        "strict_exit_code": strict_exit_code,
        "cli_subprocess_v2_json_parity": exact_v2_json_parity,
        "mean_pilot_effect": rep["mean_pilot_effect"],
        "pilot_world_sigma": rep["pilot_world_sigma"],
        "observed_worst_sham": rep["observed_worst_sham"],
        "upper_sham_quantile": rep["upper_sham_quantile"],
        "order_statistic_rank": rep["order_statistic_rank"],
        "mechanistic_variation_floor": rep["mechanistic_variation_floor"],
        "target_effect": rep["target_effect"],
        "minimum_exact_sign_test_roots": rep["minimum_exact_sign_test_roots"],
        "approx_worlds_for_80pct_power": rep["approx_worlds_for_80pct_power"],
        "approx_resolvable_effect": rep["approx_resolvable_effect"],
        "reasons": rep["reasons"],
        "raw_v2_report": rep,
    }


# ---------------------------------------------------------------------------
# Flexible Input Adapter for Pillar 2 (`beholder_cpu_qualification.json`)
# ---------------------------------------------------------------------------

def _canon_method(name: str) -> str:
    return METHOD_ALIASES.get(name.strip().lower(), name.strip())


def _extract_metric_vec(d: dict[str, Any], canonical_key: str, n_roots: int) -> np.ndarray | None:
    if canonical_key == "one_minus_brier":
        for alias in METRIC_ALIASES["one_minus_brier"]:
            if alias in d and d[alias] is not None:
                arr = np.asarray(d[alias], dtype=np.float64)
                return np.full(n_roots, float(arr), dtype=np.float64) if arr.ndim == 0 else arr
        for alias in METRIC_ALIASES["brier"]:
            if alias in d and d[alias] is not None:
                arr = np.asarray(d[alias], dtype=np.float64)
                return 1.0 - (np.full(n_roots, float(arr), dtype=np.float64) if arr.ndim == 0 else arr)
        return None

    for alias in METRIC_ALIASES.get(canonical_key, (canonical_key,)):
        if alias in d and d[alias] is not None:
            arr = np.asarray(d[alias], dtype=np.float64)
            if arr.ndim == 0:
                return np.full(n_roots, float(arr), dtype=np.float64)
            return arr
    return None


def parse_qualification_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize Pillar 2 `beholder_cpu_qualification.json` into canonical independent-root arrays."""
    # Unwrap optional nesting (`tournament`, `eval_results`, `dev_results`, `results`).
    src = raw
    for wrapper in ("tournament", "eval_results", "dev_results", "qualification", "results"):
        if isinstance(raw.get(wrapper), dict) and any(
            k in raw[wrapper]
            for k in ("by_method_overall", "methods", "observers", "per_root_metrics", "per_root", "per_root_records")
        ):
            src = raw[wrapper]
            break

    # Extract method dictionaries across supported layouts.
    raw_methods: dict[str, dict[str, Any]] = {}
    summary_metrics: dict[str, dict[str, Any]] = {}
    scalar_costs: dict[str, float] = {}

    for cost_map_key in ("eval_cost_ms_per_root", "cost_ms_per_root", "cost_ms_by_method", "latency_ms_per_root"):
        if isinstance(src.get(cost_map_key), dict):
            for k, v in src[cost_map_key].items():
                scalar_costs[_canon_method(k)] = float(v)

    def _ingest_method_dict(container: dict[str, Any]) -> None:
        for k, v in container.items():
            cm = _canon_method(k)
            if not isinstance(v, dict):
                continue
            pr = v.get("per_root") if isinstance(v.get("per_root"), dict) else v
            raw_methods[cm] = dict(pr)
            s_meta: dict[str, Any] = {}
            for sk in (
                "resolve_vs_wrong_auroc",
                "masked_patch_r2",
                "next_state_r2",
                "paraphrase_m_snr",
                "brier_score",
                "ece_10bin",
                "unknown_f1_ood",
                "params",
                "cost_ms",
            ):
                if sk in v and v[sk] is not None and not isinstance(v[sk], (list, dict)):
                    s_meta[sk] = float(v[sk]) if sk != "params" else int(v[sk])
            if isinstance(v.get("summary"), dict):
                for sk, sv in v["summary"].items():
                    if sv is not None and not isinstance(sv, (list, dict)):
                        s_meta.setdefault(sk, sv)
            summary_metrics[cm] = s_meta
            for ck in METRIC_ALIASES["cost_ms"]:
                if ck in v and not isinstance(v[ck], list):
                    scalar_costs[cm] = float(v[ck])
                elif isinstance(v.get("summary"), dict) and ck in v["summary"]:
                    scalar_costs[cm] = float(v["summary"][ck])

    if isinstance(src.get("by_method_overall"), dict):
        _ingest_method_dict(src["by_method_overall"])
    elif isinstance(src.get("methods"), dict):
        _ingest_method_dict(src["methods"])
    elif isinstance(src.get("observers"), dict):
        _ingest_method_dict(src["observers"])
    elif isinstance(src.get("per_root_metrics"), dict):
        for k, v in src["per_root_metrics"].items():
            if isinstance(v, dict):
                cm = _canon_method(k)
                raw_methods[cm] = dict(v)
                summary_metrics[cm] = {}
    elif isinstance(src.get("per_root"), dict):
        for k, v in src["per_root"].items():
            if isinstance(v, dict):
                cm = _canon_method(k)
                raw_methods[cm] = dict(v)
                summary_metrics[cm] = {}
    elif isinstance(src.get("per_root_records"), list) or isinstance(src.get("records"), list):
        recs = src.get("per_root_records") or src.get("records")
        grouped: dict[str, dict[str, list[float]]] = {}
        root_order: list[str] = []
        seen_roots: set[str] = set()
        for rec in recs:
            cm = _canon_method(str(rec["method"]))
            rid = str(rec.get("root_id", rec.get("unit_id", "")))
            if rid and rid not in seen_roots:
                seen_roots.add(rid)
                root_order.append(rid)
            g = grouped.setdefault(cm, {})
            for mk, mv in rec.items():
                if mk in ("method", "root_id", "unit_id"):
                    continue
                if isinstance(mv, (int, float)) and not isinstance(mv, bool):
                    g.setdefault(mk, []).append(float(mv))
        raw_methods = grouped
        summary_metrics = {cm: {} for cm in raw_methods}
        if root_order and "root_ids" not in src:
            src = dict(src)
            src["root_ids"] = root_order
    else:
        raise ValueError(
            "Unsupported qualification receipt structure: expected `by_method_overall`, `methods`, "
            "`observers`, `per_root_metrics`, `per_root`, or `per_root_records`."
        )

    # Infer N_roots and unit_ids.
    unit_ids: list[str] | None = None
    for id_key in ("root_ids", "unit_ids", "dev_root_ids", "independent_root_ids"):
        cand_ids = src.get(id_key) or raw.get(id_key)
        if isinstance(cand_ids, list) and cand_ids:
            unit_ids = [str(u) for u in cand_ids]
            break

    n_roots: int | None = len(unit_ids) if unit_ids is not None else None
    if n_roots is None:
        for md in raw_methods.values():
            for v in md.values():
                if isinstance(v, list) and len(v) >= 2:
                    n_roots = len(v)
                    break
            if n_roots is not None:
                break
    if n_roots is None or n_roots < 2:
        raise ValueError("Could not determine independent root count N >= 2 from input receipt.")
    if unit_ids is None:
        unit_ids = [f"root_{i:04d}" for i in range(n_roots)]
    assert len(unit_ids) == n_roots and len(set(unit_ids)) == n_roots

    # Normalize every method's per-root metric vectors.
    methods_norm: dict[str, dict[str, np.ndarray]] = {}
    for m, md in raw_methods.items():
        iv = _extract_metric_vec(md, "intervention_fidelity", n_roots)
        ta = _extract_metric_vec(md, "transition_acc", n_roots)
        rw = _extract_metric_vec(md, "resolve_vs_wrong_score", n_roots)
        omb = _extract_metric_vec(md, "one_minus_brier", n_roots)
        cm = _extract_metric_vec(md, "cost_ms", n_roots)
        if cm is None and m in scalar_costs:
            cm = np.full(n_roots, scalar_costs[m], dtype=np.float64)
        missing = [
            name
            for name, val in (
                ("intervention_fidelity", iv),
                ("transition_acc", ta),
                ("resolve_vs_wrong_score", rw),
                ("one_minus_brier", omb),
                ("cost_ms", cm),
            )
            if val is None
        ]
        if missing:
            raise ValueError(f"Method {m!r} missing required per-root metrics: {missing}")
        for vec_name, vec in (
            ("intervention_fidelity", iv),
            ("transition_acc", ta),
            ("resolve_vs_wrong_score", rw),
            ("one_minus_brier", omb),
            ("cost_ms", cm),
        ):
            assert vec is not None and vec.shape == (n_roots,), (
                f"Metric {vec_name!r} for {m!r} has shape {None if vec is None else vec.shape}, expected ({n_roots},)"
            )
        methods_norm[m] = {
            "intervention_fidelity": iv,
            "transition_acc": ta,
            "resolve_vs_wrong_score": rw,
            "one_minus_brier": omb,
            "cost_ms": cm,
        }

    # Verify all 6 canonical methods are present.
    missing_methods = [m for m in CANONICAL_METHODS if m not in methods_norm]
    if missing_methods:
        raise ValueError(f"Input receipt missing required canonical methods: {missing_methods}")

    # Detect whether `resolve_vs_wrong_auroc` is supplied (in which case per-root
    # `resolve_vs_wrong_score` is raw posterior P(RESOLVE | {RESOLVE, REINFORCE_WRONG})
    # rather than an upward-oriented per-root correctness score).
    rvw_uses_cohort_auroc = all(
        "resolve_vs_wrong_auroc" in summary_metrics.get(m, {}) for m in CANONICAL_METHODS
    )

    # Extract explicit per-root shams if supplied, else construct independent-root null control shams.
    explicit_shams = src.get("sham_effects") or src.get("per_root_shams") or raw.get("sham_effects")
    sham_map: dict[str, list[list[float]]] = {}
    sham_source = "independent_root_control_null_pairs"
    if isinstance(explicit_shams, dict):
        for metric_k in ("intervention_fidelity", "resolve_vs_wrong_score", "transition_acc", "one_minus_brier"):
            if metric_k in explicit_shams:
                vals = explicit_shams[metric_k]
                if len(vals) == n_roots:
                    sham_map[metric_k] = [
                        [float(z) for z in row] if isinstance(row, list) else [float(row)]
                        for row in vals
                    ]
                    sham_source = "input_receipt_explicit_shams"
    elif isinstance(explicit_shams, list) and len(explicit_shams) == n_roots:
        norm_s = [
            [float(z) for z in row] if isinstance(row, list) else [float(row)]
            for row in explicit_shams
        ]
        for metric_k in ("intervention_fidelity", "resolve_vs_wrong_score", "transition_acc", "one_minus_brier"):
            sham_map[metric_k] = norm_s
        sham_source = "input_receipt_explicit_shams"

    for metric_k in ("intervention_fidelity", "resolve_vs_wrong_score", "transition_acc", "one_minus_brier"):
        if metric_k not in sham_map:
            # Independent-root matched control-vs-control sham differences (never zero-fabricated,
            # never pooling within-root replicates).
            d_shuf_vs_pca = (
                methods_norm["CTRL_shuffled_visit"][metric_k]
                - methods_norm["CTRL_cheap_pca_ridge"][metric_k]
            )
            d_spec_vs_pca = (
                methods_norm["CTRL_cheap_spectral_stats"][metric_k]
                - methods_norm["CTRL_cheap_pca_ridge"][metric_k]
            )
            sham_map[metric_k] = [
                [float(d_shuf_vs_pca[i]), float(d_spec_vs_pca[i])] for i in range(n_roots)
            ]

    return {
        "unit_ids": unit_ids,
        "n_roots": n_roots,
        "methods": methods_norm,
        "summary_metrics": summary_metrics,
        "rvw_uses_cohort_auroc": rvw_uses_cohort_auroc,
        "sham_map": sham_map,
        "sham_source": sham_source,
        "experiment_id": str(raw.get("experiment_id", "BEHOLDER-01")),
        "source_schema": str(raw.get("schema_version", "unknown")),
    }


# ---------------------------------------------------------------------------
# Hard Non-Compensatory Floors, Anti-Theta Gate & MAM-02 3D Frontiers
# ---------------------------------------------------------------------------

def evaluate_anti_theta_gate(
    methods: dict[str, dict[str, np.ndarray]],
    *,
    summary_metrics: dict[str, dict[str, Any]] | None = None,
    rvw_uses_cohort_auroc: bool = False,
    treatment: str = TREATMENT_METHOD,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Evaluate the `arXiv:2612.32780` Anti-Theta Gate + looping/order/confidence controls.

    Non-compensatory requirements for `treatment` (`Beholder_P2R6x2C2_looped`):
      1. Beat `CTRL_cheap_pca_ridge` on BOTH `intervention_fidelity` AND stable-wrong separation
         (`resolve_vs_wrong_auroc` when supplied by Pillar 2, else per-root `resolve_vs_wrong_score`),
         with margin >= 0.05 (and paired 95% CI > 0, Holm p < 0.05 on per-root metrics).
      2. Beat `CTRL_cheap_spectral_stats` on BOTH `intervention_fidelity` AND stable-wrong separation
         with margin >= 0.05.
      3. Beat `CTRL_non_looped_param_matched` (justifies looping!) with CI low > 0 and Holm p < 0.05
         on `intervention_fidelity` OR `transition_acc` (or per-root `resolve_vs_wrong_score`),
         while remaining non-inferior (`mean_diff >= -0.01`) on `intervention_fidelity` & `transition_acc`.
      4. Beat `CTRL_shuffled_visit` on BOTH `intervention_fidelity` AND `transition_acc`
         (CI low > 0, Holm p < 0.05).
      5. Beat `CTRL_output_confidence` on BOTH `intervention_fidelity` AND `transition_acc`
         (plus stable-wrong separation).
    """
    summary_metrics = summary_metrics or {}
    checks_spec: list[tuple[str, str, str, float]] = [
        ("vs_pca_ridge__intervention", "CTRL_cheap_pca_ridge", "intervention_fidelity", HARD_FLOORS["anti_theta_min_margin_over_cheap"]),
        ("vs_pca_ridge__transition_acc", "CTRL_cheap_pca_ridge", "transition_acc", 0.0),
        ("vs_spectral_stats__intervention", "CTRL_cheap_spectral_stats", "intervention_fidelity", HARD_FLOORS["anti_theta_min_margin_over_cheap"]),
        ("vs_spectral_stats__transition_acc", "CTRL_cheap_spectral_stats", "transition_acc", 0.0),
        ("vs_non_looped__intervention", "CTRL_non_looped_param_matched", "intervention_fidelity", 0.0),
        ("vs_non_looped__transition_acc", "CTRL_non_looped_param_matched", "transition_acc", 0.0),
        ("vs_shuffled_visit__intervention", "CTRL_shuffled_visit", "intervention_fidelity", 0.0),
        ("vs_shuffled_visit__transition_acc", "CTRL_shuffled_visit", "transition_acc", 0.0),
        ("vs_output_conf__intervention", "CTRL_output_confidence", "intervention_fidelity", 0.0),
        ("vs_output_conf__transition_acc", "CTRL_output_confidence", "transition_acc", 0.0),
    ]
    if not rvw_uses_cohort_auroc:
        checks_spec.extend(
            [
                ("vs_pca_ridge__resolve_vs_wrong", "CTRL_cheap_pca_ridge", "resolve_vs_wrong_score", HARD_FLOORS["anti_theta_min_margin_over_cheap"]),
                ("vs_spectral_stats__resolve_vs_wrong", "CTRL_cheap_spectral_stats", "resolve_vs_wrong_score", HARD_FLOORS["anti_theta_min_margin_over_cheap"]),
                ("vs_non_looped__resolve_vs_wrong", "CTRL_non_looped_param_matched", "resolve_vs_wrong_score", 0.0),
                ("vs_output_conf__resolve_vs_wrong", "CTRL_output_confidence", "resolve_vs_wrong_score", 0.0),
            ]
        )

    raw_rows: list[dict[str, Any]] = []
    raw_p: list[float] = []
    for idx, (cid, ctrl, metric, min_margin) in enumerate(checks_spec):
        stat = eval_stats.summarize_paired_contrast(
            cid,
            methods[treatment][metric].tolist(),
            methods[ctrl][metric].tolist(),
            seed=seed + idx * 31,
        )
        raw_p.append(float(stat["two_sided_sign_p"]))
        raw_rows.append(
            {
                "check_id": cid,
                "treatment": treatment,
                "control": ctrl,
                "metric": metric,
                "required_min_margin": float(min_margin),
                **stat,
            }
        )

    holm_ps = eval_stats.holm_bonferroni(raw_p)
    by_id: dict[str, dict[str, Any]] = {}
    for row, hp in zip(raw_rows, holm_ps):
        ci_lo, ci_hi = row["bootstrap_95_ci"]
        row["holm_adjusted_sign_p"] = round(float(hp), 6)
        row["strictly_positive_ci95"] = bool(ci_lo > 1e-12)
        row["holm_sig_0p05"] = bool(hp < 0.05)
        row["clears_margin_floor"] = bool(row["mean_diff"] >= row["required_min_margin"] - 1e-12)
        row["passed_individual_check"] = bool(
            row["strictly_positive_ci95"] and row["holm_sig_0p05"] and row["clears_margin_floor"]
        )
        for fk in ("treatment_mean", "control_mean", "mean_diff", "std_diff"):
            row[fk] = round(float(row[fk]), 6)
        row["bootstrap_95_ci"] = [round(float(ci_lo), 6), round(float(ci_hi), 6)]
        row["two_sided_sign_p"] = round(float(row["two_sided_sign_p"]), 6)
        by_id[row["check_id"]] = row

    cohort_rvw_checks: dict[str, Any] = {}
    if rvw_uses_cohort_auroc:
        t_auc = float(summary_metrics[treatment]["resolve_vs_wrong_auroc"])
        for ctrl, min_m in (
            ("CTRL_cheap_pca_ridge", HARD_FLOORS["anti_theta_min_margin_over_cheap"]),
            ("CTRL_cheap_spectral_stats", HARD_FLOORS["anti_theta_min_margin_over_cheap"]),
            ("CTRL_non_looped_param_matched", HARD_FLOORS["loop_justification_min_non_inferior_tol"]),
            ("CTRL_shuffled_visit", 0.0),
            ("CTRL_output_confidence", HARD_FLOORS["anti_theta_min_margin_over_cheap"]),
        ):
            c_auc = float(summary_metrics[ctrl]["resolve_vs_wrong_auroc"])
            diff = t_auc - c_auc
            cohort_rvw_checks[ctrl] = {
                "treatment_auroc": round(t_auc, 6),
                "control_auroc": round(c_auc, 6),
                "auroc_diff": round(diff, 6),
                "required_min_margin": float(min_m),
                "passed": bool(diff >= min_m - 1e-12),
            }
        rvw_beats_pca = cohort_rvw_checks["CTRL_cheap_pca_ridge"]["passed"]
        rvw_beats_spec = cohort_rvw_checks["CTRL_cheap_spectral_stats"]["passed"]
        rvw_beats_conf = cohort_rvw_checks["CTRL_output_confidence"]["passed"]
    else:
        rvw_beats_pca = by_id["vs_pca_ridge__resolve_vs_wrong"]["passed_individual_check"]
        rvw_beats_spec = by_id["vs_spectral_stats__resolve_vs_wrong"]["passed_individual_check"]
        rvw_beats_conf = by_id["vs_output_conf__resolve_vs_wrong"]["passed_individual_check"]

    beats_pca_ridge = bool(by_id["vs_pca_ridge__intervention"]["passed_individual_check"] and rvw_beats_pca)
    beats_spectral_stats = bool(by_id["vs_spectral_stats__intervention"]["passed_individual_check"] and rvw_beats_spec)
    nl_iv = by_id["vs_non_looped__intervention"]
    nl_ta = by_id["vs_non_looped__transition_acc"]
    tol = HARD_FLOORS["loop_justification_min_non_inferior_tol"]
    if not rvw_uses_cohort_auroc:
        nl_rw = by_id["vs_non_looped__resolve_vs_wrong"]
        beats_non_looped = bool(
            (nl_iv["passed_individual_check"] and nl_ta["mean_diff"] >= tol and nl_rw["mean_diff"] >= tol)
            or (nl_ta["passed_individual_check"] and nl_iv["mean_diff"] >= tol and nl_rw["mean_diff"] >= tol)
            or (nl_rw["passed_individual_check"] and nl_iv["mean_diff"] >= tol and nl_ta["mean_diff"] >= tol)
        )
    else:
        rvw_nl_ok = cohort_rvw_checks["CTRL_non_looped_param_matched"]["passed"]
        beats_non_looped = bool(
            rvw_nl_ok
            and (
                (nl_iv["passed_individual_check"] and nl_ta["mean_diff"] >= tol)
                or (nl_ta["passed_individual_check"] and nl_iv["mean_diff"] >= tol)
            )
        )
    beats_shuffled = bool(
        by_id["vs_shuffled_visit__intervention"]["passed_individual_check"]
        and by_id["vs_shuffled_visit__transition_acc"]["passed_individual_check"]
    )
    beats_output_conf = bool(
        by_id["vs_output_conf__intervention"]["passed_individual_check"]
        and by_id["vs_output_conf__transition_acc"]["passed_individual_check"]
        and rvw_beats_conf
    )

    gate_components = {
        "beats_CTRL_cheap_pca_ridge_both_axes": beats_pca_ridge,
        "beats_CTRL_cheap_spectral_stats_both_axes": beats_spectral_stats,
        "beats_CTRL_non_looped_param_matched_loop_justified": beats_non_looped,
        "beats_CTRL_shuffled_visit_order_sensitive": beats_shuffled,
        "beats_CTRL_output_confidence_internal_gain": beats_output_conf,
    }
    failed_components = [k for k, v in gate_components.items() if not v]
    passed = len(failed_components) == 0

    return {
        "gate_name": "arXiv:2612.32780 Anti-Theta & Architectural Necessity Gate",
        "treatment": treatment,
        "stable_wrong_mode": "cohort_resolve_vs_wrong_auroc" if rvw_uses_cohort_auroc else "per_root_resolve_vs_wrong_score",
        "non_compensatory": True,
        "passed": passed,
        "status": "PASS_ANTI_THETA_GATE" if passed else "FAIL_ANTI_THETA_GATE",
        "gate_components": gate_components,
        "failed_components": failed_components,
        "paired_root_checks": raw_rows,
        "cohort_resolve_vs_wrong_auroc_checks": cohort_rvw_checks if rvw_uses_cohort_auroc else None,
    }


def evaluate_non_compensatory_floors_and_frontiers(
    methods: dict[str, dict[str, np.ndarray]],
    anti_theta: dict[str, Any],
    *,
    summary_metrics: dict[str, dict[str, Any]] | None = None,
    rvw_uses_cohort_auroc: bool = False,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Evaluate hard non-compensatory floors + primary & sensitivity MAM-02 3D frontiers."""
    summary_metrics = summary_metrics or {}
    rational_witness = mam02_frontier.verify_mam02_rational_witness()
    method_names = sorted(methods.keys())

    # 1. Hard non-compensatory floor audit per method.
    floor_audit: dict[str, dict[str, Any]] = {}
    for m in method_names:
        md = methods[m]
        iv_m = float(np.mean(md["intervention_fidelity"]))
        ta_m = float(np.mean(md["transition_acc"]))
        rw_per_root_mean = float(np.mean(md["resolve_vs_wrong_score"]))
        rw_eval = (
            float(summary_metrics[m]["resolve_vs_wrong_auroc"])
            if (rvw_uses_cohort_auroc and "resolve_vs_wrong_auroc" in summary_metrics.get(m, {}))
            else rw_per_root_mean
        )
        omb_m = float(np.mean(md["one_minus_brier"]))
        cost_m = float(np.mean(md["cost_ms"]))

        checks = {
            "intervention_fidelity_ge_0p70": iv_m >= HARD_FLOORS["min_intervention_fidelity"],
            "transition_acc_ge_0p70": ta_m >= HARD_FLOORS["min_transition_acc"],
            "resolve_vs_wrong_ge_0p70": rw_eval >= HARD_FLOORS["min_resolve_vs_wrong_score"],
            "one_minus_brier_ge_0p80": omb_m >= HARD_FLOORS["min_one_minus_brier"],
            "cost_ms_le_150": cost_m <= HARD_FLOORS["max_cost_ms_per_root"],
        }
        numerical_feasible = all(checks.values())
        if m == TREATMENT_METHOD:
            anti_theta_ok = bool(anti_theta["passed"])
            checks["anti_theta_gate_passed"] = anti_theta_ok
            overall_feasible = bool(numerical_feasible and anti_theta_ok)
            if overall_feasible:
                status = "FEASIBLE_PASS_ALL_FLOORS_AND_ANTI_THETA"
            elif numerical_feasible and not anti_theta_ok:
                status = "DISQUALIFIED_FAIL_ANTI_THETA_GATE"
            else:
                status = "INFEASIBLE_NON_COMPENSATORY"
        else:
            overall_feasible = numerical_feasible
            status = "FEASIBLE_PASS_FLOORS" if overall_feasible else "INFEASIBLE_NON_COMPENSATORY"

        failed_floors = [k for k, v in checks.items() if not v]
        floor_audit[m] = {
            "means": {
                "intervention_fidelity": round(iv_m, 6),
                "transition_acc": round(ta_m, 6),
                "resolve_vs_wrong_eval_metric": round(rw_eval, 6),
                "resolve_vs_wrong_eval_kind": "cohort_auroc" if rvw_uses_cohort_auroc else "per_root_mean",
                "resolve_vs_wrong_per_root_mean": round(rw_per_root_mean, 6),
                "one_minus_brier": round(omb_m, 6),
                "brier": round(1.0 - omb_m, 6),
                "cost_ms_per_root": round(cost_m, 6),
            },
            "floor_checks": checks,
            "failed_floors": failed_floors,
            "numerical_floors_feasible": numerical_feasible,
            "overall_feasible": overall_feasible,
            "floor_status": status,
        }

    def _run_3d(
        coord_keys: tuple[str, str, str],
        coord_names: tuple[str, str, str],
        *,
        enforce_floors: bool,
        run_seed: int,
    ) -> dict[str, Any]:
        candidates: dict[str, dict[str, Any]] = {}
        feas_list: list[str] = []
        for m in method_names:
            md = methods[m]
            cols = []
            for ck in coord_keys:
                if ck == "neg_cost_ms":
                    cols.append(-md["cost_ms"])
                else:
                    cols.append(md[ck])
            mat = np.column_stack(cols)
            feas = bool(floor_audit[m]["overall_feasible"]) if enforce_floors else True
            if feas:
                feas_list.append(m)
            candidates[m] = {
                "per_root_F": mat.tolist(),
                "feasible": feas,
                "meta": {
                    "floor_status": floor_audit[m]["floor_status"],
                    "resolve_vs_wrong_eval_metric": floor_audit[m]["means"]["resolve_vs_wrong_eval_metric"],
                },
            }
        neighborhood = {m: [o for o in feas_list if o != m] for m in feas_list}
        res = mam02_frontier.analyze_mam02_frontier(
            candidates,
            neighborhood,
            coord_names=coord_names,
            alpha=HARD_FLOORS["evalmath_alpha"],
            seed=run_seed,
        )
        res["floors_enforced"] = enforce_floors
        res["feasible_candidates"] = feas_list
        res["disqualified_candidates"] = [m for m in method_names if m not in feas_list]
        return res

    primary_frontier = _run_3d(
        ("intervention_fidelity", "transition_acc", "neg_cost_ms"),
        ("intervention_fidelity", "transition_acc", "neg_cost_ms"),
        enforce_floors=True,
        run_seed=seed,
    )
    sensitivity_rw_brier = _run_3d(
        ("resolve_vs_wrong_score", "one_minus_brier", "neg_cost_ms"),
        ("resolve_vs_wrong_score", "one_minus_brier", "neg_cost_ms"),
        enforce_floors=True,
        run_seed=seed + 101,
    )
    if rvw_uses_cohort_auroc:
        sensitivity_rw_brier["coordinate_0_note"] = (
            "Input supplies per-root resolve_vs_wrong_score as raw class posterior P(RESOLVE|{R,W}); "
            "see `meta.resolve_vs_wrong_eval_metric` for cohort AUROC and "
            "`sensitivity_frontier_intervention_brier_cost` for purely upward-oriented per-root calibration."
        )
    sensitivity_iv_brier = _run_3d(
        ("intervention_fidelity", "one_minus_brier", "neg_cost_ms"),
        ("intervention_fidelity", "one_minus_brier", "neg_cost_ms"),
        enforce_floors=True,
        run_seed=seed + 202,
    )
    diagnostic_unconstrained = _run_3d(
        ("intervention_fidelity", "transition_acc", "neg_cost_ms"),
        ("intervention_fidelity", "transition_acc", "neg_cost_ms"),
        enforce_floors=False,
        run_seed=seed + 303,
    )
    diagnostic_unconstrained["warning"] = "DIAGNOSTIC_ONLY_FLOORS_IGNORED_NOT_FOR_PROMOTION"

    return {
        "hard_floors": HARD_FLOORS,
        "mam02_rational_witness": rational_witness,
        "per_method_floor_audit": floor_audit,
        "primary_3d_frontier_non_compensatory": primary_frontier,
        "sensitivity_frontier_resolve_brier_cost": sensitivity_rw_brier,
        "sensitivity_frontier_intervention_brier_cost": sensitivity_iv_brier,
        "diagnostic_unconstrained_primary_3d_frontier": diagnostic_unconstrained,
    }


# ---------------------------------------------------------------------------
# 4-Stage Qualification Gate Matrix (M1 -> M2 -> M3 200M vs 1B -> M4 20-50B)
# ---------------------------------------------------------------------------

def build_four_stage_gate_matrix(
    *,
    cpu_qualification_anti_theta_passed: bool,
    cpu_qualification_primary_frontier_member: bool,
    evalmath_all_cli_parity: bool,
    m1_sealed_confirmed: bool = False,
    m2_sealed_confirmed: bool = False,
    m3_200m_vs_1b_head_to_head_passed: bool = False,
    m3_sealed_confirmed: bool = False,
) -> dict[str, Any]:
    """Encode the strict 4-stage BEHOLDER-01 scaling & qualification gate matrix.

    Crucially, Stage 4 (20B-50B patches) is HARD-BLOCKED unless Stage 3's mandatory
    `200M vs 1B` paired-root head-to-head on 5B patches certifies `1B > 200M` beyond
    the EvalMath mechanistic variation floor on the certified MAM-02 3D frontier.
    """
    m1_entry_ready = bool(
        cpu_qualification_anti_theta_passed
        and cpu_qualification_primary_frontier_member
        and evalmath_all_cli_parity
    )
    m2_unlocked = bool(m1_entry_ready and m1_sealed_confirmed)
    m3_unlocked = bool(m2_unlocked and m2_sealed_confirmed)
    m4_unlocked = bool(m3_unlocked and m3_200m_vs_1b_head_to_head_passed and m3_sealed_confirmed)

    stages = [
        {
            "stage_id": "M1",
            "title": "Milestone 1: 100M Patches + 100M P2(R6)^2 C2 Observer",
            "corpus_patches": 100_000_000,
            "observer_scale": "100M P2(R6)^2 C2 (~100.28M unique params, 16 executed layers)",
            "storage_envelope_64B_plus_meta_plus_5pct_raw_gb_si": [6.40, 11.36],
            "entry_requirements": [
                "CPU qualification Anti-Theta Gate PASS (beat CTRL_cheap_pca_ridge & CTRL_cheap_spectral_stats)",
                "Beat CTRL_non_looped_param_matched, CTRL_shuffled_visit, CTRL_output_confidence",
                "100% unmodified evalmath_preflight.py CLI subprocess v2 JSON parity",
                "64 B BiBAE_Positron codec audit F_causal >= 0.90 with 5% raw BF16 audit reserve",
            ],
            "exit_requirements_for_M2": [
                "Preregistered disjoint M1 confirmation cohort sealed & independently authorized",
                "Non-compensatory MAM-02 3D frontier membership (intervention_fidelity >= 0.70, transition_acc >= 0.70, resolve_vs_wrong >= 0.70, 1-Brier >= 0.80, cost <= 150 ms)",
                "5% stratified raw BF16 audit reserve drift |delta F_causal| <= 0.02",
            ],
            "current_status": "CPU_QUALIFIED_AWAITING_M1_TRAINING_AND_SEALED_CONFIRM" if m1_entry_ready else "BLOCKED_AT_CPU_QUALIFICATION",
            "unlocked_for_execution": m1_entry_ready,
            "confirmation_authorized": False,
        },
        {
            "stage_id": "M2",
            "title": "Stage 2: 1B Patches + 200M P2(R6)^2 C2 Observer",
            "corpus_patches": 1_000_000_000,
            "observer_scale": "200M P2(R6)^2 C2 (~199.78M unique params, 16 executed layers)",
            "storage_envelope_64B_plus_meta_plus_5pct_raw_gb_si": [64.00, 113.60],
            "entry_requirements": [
                "M1 sealed confirmation PASS with independent EvalMath authorization",
                "Cross-architecture calibration verified across Qwen3.5, Basil-1B (dual-clock), Nanbeige-3B, and Inkling-2-Mini (NDIF)",
            ],
            "exit_requirements_for_M3": [
                "Strict monotonic scaling gain of 200M@1B over M1 100M@100M on fresh independent roots",
                "Zero raw-vs-compressed codec drift (|delta F_causal| <= 0.02 on 5% raw reserve)",
                "M2 sealed confirmation PASS",
            ],
            "current_status": "UNLOCKED" if m2_unlocked else "BLOCKED_REQUIRES_M1_SEALED_CONFIRM",
            "unlocked_for_execution": m2_unlocked,
            "confirmation_authorized": False,
        },
        {
            "stage_id": "M3",
            "title": "Stage 3: 5B Patches + Mandatory 200M vs 1B Head-to-Head",
            "corpus_patches": 5_000_000_000,
            "observer_scale": "Head-to-Head: 200M (~199.78M) vs 1B (~1006.10M) P2(R6)^2 C2 on identical 5B shards",
            "storage_envelope_64B_plus_meta_plus_5pct_raw_gb_si": [320.00, 568.01],
            "mandatory_head_to_head_gate": {
                "arms": ["Beholder_200M_P2R6x2C2", "Beholder_1B_P2R6x2C2"],
                "requirement": (
                    "1B observer MUST beat 200M observer on paired independent roots beyond the "
                    "unmodified EvalMath mechanistic variation floor (min_effect >= 0.05) AND remain "
                    "certified on the non-compensatory MAM-02 3D frontier (accounting for -cost_ms) "
                    "before ANY commitment to 20-50B patches."
                ),
                "head_to_head_passed": bool(m3_200m_vs_1b_head_to_head_passed),
            },
            "entry_requirements": ["M2 sealed confirmation PASS"],
            "exit_requirements_for_M4": [
                "Mandatory 200M vs 1B head-to-head PASS (1B strictly justifies 5x parameter & compute cost)",
                "M3 sealed confirmation PASS with independent authorization",
            ],
            "current_status": "UNLOCKED" if m3_unlocked else "BLOCKED_REQUIRES_M2_SEALED_CONFIRM",
            "unlocked_for_execution": m3_unlocked,
            "confirmation_authorized": False,
        },
        {
            "stage_id": "M4",
            "title": "Stage 4: 20B-50B Conditional Scale-Up",
            "corpus_patches_range": [20_000_000_000, 50_000_000_000],
            "observer_scale": "Conditional 1B (or retained 200M if M3 favors 200M) P2(R6)^2 C2",
            "storage_envelope_64B_plus_meta_plus_5pct_raw_tb_si": [2.2721, 5.6801],
            "uncompressed_512B_raw_tb_si_reference": [10.24, 25.60],
            "entry_requirements": [
                "M3 mandatory 200M vs 1B head-to-head PASS",
                "M3 sealed confirmation PASS & independent authorization",
                "Verified external compute/storage grant financing (avoiding premature 20-50B commitment)",
            ],
            "current_status": (
                "CONDITIONAL_SCALE_UP_AUTHORIZED_PENDING_REVIEW"
                if m4_unlocked
                else "HARD_BLOCKED_REQUIRES_M3_200M_VS_1B_HEAD_TO_HEAD"
            ),
            "unlocked_for_execution": m4_unlocked,
            "confirmation_authorized": False,
        },
    ]

    return {
        "schema": "beholder01.four_stage_gate_matrix.v1",
        "requires_200m_vs_1b_head_to_head_before_20b_50b": True,
        "m4_hard_blocked_without_m3_head_to_head": not m4_unlocked,
        "confirmation_authorized": False,
        "stages": stages,
    }


# ---------------------------------------------------------------------------
# Full Qualification Pipeline
# ---------------------------------------------------------------------------

def evaluate_qualification_receipt(
    raw_input: dict[str, Any],
    *,
    verify_cli_parity: bool = True,
    seed: int = 20261228,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    blob_sha1 = verify_preflight_blob_sha1()
    parsed = parse_qualification_payload(raw_input)
    unit_ids = parsed["unit_ids"]
    methods = parsed["methods"]
    sham_map = parsed["sham_map"]

    # 1. Anti-Theta Gate + architectural necessity checks.
    anti_theta = evaluate_anti_theta_gate(
        methods,
        summary_metrics=parsed["summary_metrics"],
        rvw_uses_cohort_auroc=parsed["rvw_uses_cohort_auroc"],
        treatment=TREATMENT_METHOD,
        seed=seed,
    )

    # 2. Hard non-compensatory floors + primary & sensitivity MAM-02 3D frontiers.
    frontiers = evaluate_non_compensatory_floors_and_frontiers(
        methods,
        anti_theta,
        summary_metrics=parsed["summary_metrics"],
        rvw_uses_cohort_auroc=parsed["rvw_uses_cohort_auroc"],
        seed=seed,
    )

    # 3. Unmodified `evalmath_preflight.py --strict --report` across all 5 primary contrasts
    #    (causal `intervention_fidelity` primary family + `transition_acc` / `resolve_vs_wrong` sensitivity family).
    primary_evalmath: list[dict[str, Any]] = []
    for ctrl in PRIMARY_CONTROLS:
        diffs = (methods[TREATMENT_METHOD]["intervention_fidelity"] - methods[ctrl]["intervention_fidelity"]).tolist()
        cid = f"BEHOLDER01__{TREATMENT_METHOD}__vs__{ctrl}__intervention_fidelity"
        primary_evalmath.append(
            run_evalmath_preflight_v2_cli_parity(
                cid,
                unit_ids,
                diffs,
                sham_map["intervention_fidelity"],
                planned_comparisons=len(PRIMARY_CONTROLS),
                confirm_units_planned=max(64, len(unit_ids)),
                heldout_sealed=False,
                verify_cli_parity=verify_cli_parity,
            )
        )

    sens_metric = "transition_acc" if parsed["rvw_uses_cohort_auroc"] else "resolve_vs_wrong_score"
    sensitivity_evalmath: list[dict[str, Any]] = []
    for ctrl in PRIMARY_CONTROLS:
        diffs = (methods[TREATMENT_METHOD][sens_metric] - methods[ctrl][sens_metric]).tolist()
        cid = f"BEHOLDER01__{TREATMENT_METHOD}__vs__{ctrl}__{sens_metric}"
        sensitivity_evalmath.append(
            run_evalmath_preflight_v2_cli_parity(
                cid,
                unit_ids,
                diffs,
                sham_map[sens_metric],
                planned_comparisons=len(PRIMARY_CONTROLS),
                confirm_units_planned=max(64, len(unit_ids)),
                heldout_sealed=False,
                verify_cli_parity=verify_cli_parity,
            )
        )

    all_preflight = primary_evalmath + sensitivity_evalmath
    all_cli_parity = all(r["cli_subprocess_v2_json_parity"] for r in all_preflight)
    all_blocked = all(r["statistical_gate"] == "BLOCKED" for r in all_preflight)
    any_conf_auth = any(r["confirmation_authorized"] for r in all_preflight)
    assert not any_conf_auth, "CRITICAL: confirmation_authorized must NEVER be True!"

    primary_cert = frontiers["primary_3d_frontier_non_compensatory"]["certified_global_frontier"]
    beholder_on_primary = TREATMENT_METHOD in primary_cert

    # 4. Four-stage qualification gate matrix.
    gate_matrix = build_four_stage_gate_matrix(
        cpu_qualification_anti_theta_passed=bool(anti_theta["passed"]),
        cpu_qualification_primary_frontier_member=beholder_on_primary,
        evalmath_all_cli_parity=all_cli_parity,
    )

    verdict_counts: dict[str, int] = {}
    for r in all_preflight:
        v = str(r["verdict"])
        verdict_counts[v] = verdict_counts.get(v, 0) + 1

    return {
        "schema_version": "beholder01.evalmath_beholder_qualification.v1",
        "experiment_id": parsed["experiment_id"],
        "source_receipt_schema": parsed["source_schema"],
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "execution_envelope": {
            "mode": "CPU_ONLY_ZERO_VRAM",
            "gpu_vram_mib": 0,
            "protected_sealed_reserves_count": len(PROTECTED_SEALED_RESERVES_13),
            "protected_sealed_reserves_reads": 0,
            "evalmath_preflight_blob_sha1": blob_sha1,
            "evalmath_preflight_unmodified": True,
            "verify_cli_parity_enabled": bool(verify_cli_parity),
            "wall_seconds": round(time.perf_counter() - t0, 3),
        },
        "effective_n_rule": "independent_roots_only_never_pool_patches_visits_tokens_or_seeds",
        "n_independent_roots": parsed["n_roots"],
        "sham_source": parsed["sham_source"],
        "summary": {
            "confirmation_authorized": False,
            "evalmath_all_contrasts_blocked": all_blocked,
            "evalmath_cli_subprocess_v2_json_parity_all": all_cli_parity,
            "evalmath_total_contrasts_checked": len(all_preflight),
            "evalmath_verdict_histogram": verdict_counts,
            "anti_theta_gate_passed": bool(anti_theta["passed"]),
            "anti_theta_gate_status": anti_theta["status"],
            "beholder_floor_status": frontiers["per_method_floor_audit"][TREATMENT_METHOD]["floor_status"],
            "primary_3d_certified_frontier": primary_cert,
            "sensitivity_resolve_brier_certified_frontier": frontiers["sensitivity_frontier_resolve_brier_cost"][
                "certified_global_frontier"
            ],
            "sensitivity_intervention_brier_certified_frontier": frontiers[
                "sensitivity_frontier_intervention_brier_cost"
            ]["certified_global_frontier"],
            "m1_unlocked": gate_matrix["stages"][0]["unlocked_for_execution"],
            "m4_hard_blocked": gate_matrix["m4_hard_blocked_without_m3_head_to_head"],
        },
        "anti_theta_gate": anti_theta,
        "mam02_frontiers_and_floors": frontiers,
        "evalmath_preflight_primary_contrasts": primary_evalmath,
        "evalmath_preflight_sensitivity_contrasts": sensitivity_evalmath,
        "four_stage_qualification_gate_matrix": gate_matrix,
    }


# ---------------------------------------------------------------------------
# Comprehensive Self-Test (`--self-test`, must exit 0)
# ---------------------------------------------------------------------------

def _make_synthetic_qualification_fixture(
    *,
    n_roots: int = 64,
    beholder_beats_cheap: bool = True,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Deterministic independent-root synthetic fixture exercising all gates and controls."""
    rng = np.random.default_rng(seed)
    uids = [f"sim_root_{i:04d}" for i in range(n_roots)]

    def _clip01(arr: np.ndarray) -> list[float]:
        return np.clip(arr, 0.0, 1.0).tolist()

    # Base per-root difficulty variation (paired across methods!).
    root_eff = rng.normal(0.0, 0.025, size=n_roots)

    pca_iv = 0.56 + root_eff + rng.normal(0.0, 0.020, size=n_roots)
    pca_rw = 0.62 + root_eff + rng.normal(0.0, 0.020, size=n_roots)
    spec_iv = 0.54 + root_eff + rng.normal(0.0, 0.020, size=n_roots)
    spec_rw = 0.60 + root_eff + rng.normal(0.0, 0.020, size=n_roots)

    if beholder_beats_cheap:
        beh_iv = 0.84 + root_eff + rng.normal(0.0, 0.015, size=n_roots)
        beh_ta = 0.85 + root_eff + rng.normal(0.0, 0.015, size=n_roots)
        beh_rw = 0.86 + root_eff + rng.normal(0.0, 0.015, size=n_roots)
        beh_omb = 0.90 + 0.5 * root_eff + rng.normal(0.0, 0.010, size=n_roots)
    else:
        # Anti-Theta trap: Beholder fails to beat cheap PCA+Ridge!
        beh_iv = pca_iv - 0.01 + rng.normal(0.0, 0.010, size=n_roots)
        beh_ta = 0.82 + root_eff + rng.normal(0.0, 0.015, size=n_roots)
        beh_rw = pca_rw + 0.005 + rng.normal(0.0, 0.010, size=n_roots)
        beh_omb = 0.88 + 0.5 * root_eff + rng.normal(0.0, 0.010, size=n_roots)

    nl_iv = 0.77 + root_eff + rng.normal(0.0, 0.016, size=n_roots)
    nl_ta = 0.79 + root_eff + rng.normal(0.0, 0.016, size=n_roots)
    nl_rw = 0.78 + root_eff + rng.normal(0.0, 0.016, size=n_roots)
    nl_omb = 0.86 + 0.5 * root_eff + rng.normal(0.0, 0.012, size=n_roots)

    shuf_iv = 0.52 + root_eff + rng.normal(0.0, 0.022, size=n_roots)
    shuf_ta = 0.68 + root_eff + rng.normal(0.0, 0.020, size=n_roots)
    shuf_rw = 0.61 + root_eff + rng.normal(0.0, 0.020, size=n_roots)
    shuf_omb = 0.81 + 0.5 * root_eff + rng.normal(0.0, 0.015, size=n_roots)

    conf_iv = 0.15 + 0.3 * root_eff + rng.normal(0.0, 0.020, size=n_roots)
    conf_ta = 0.55 + root_eff + rng.normal(0.0, 0.020, size=n_roots)
    conf_rw = 0.54 + root_eff + rng.normal(0.0, 0.020, size=n_roots)
    conf_omb = 0.75 + 0.5 * root_eff + rng.normal(0.0, 0.015, size=n_roots)

    return {
        "schema_version": "beholder01.synthetic_self_test_fixture.v1",
        "experiment_id": "BEHOLDER-01-SELF-TEST",
        "root_ids": uids,
        "methods": {
            "Beholder_P2R6x2C2_looped": {
                "per_root": {
                    "intervention_fidelity": _clip01(beh_iv),
                    "transition_acc": _clip01(beh_ta),
                    "resolve_vs_wrong_score": _clip01(beh_rw),
                    "one_minus_brier": _clip01(beh_omb),
                    "cost_ms": [12.5] * n_roots,
                }
            },
            "CTRL_non_looped_param_matched": {
                "per_root": {
                    "intervention_fidelity": _clip01(nl_iv),
                    "transition_acc": _clip01(nl_ta),
                    "resolve_vs_wrong_score": _clip01(nl_rw),
                    "one_minus_brier": _clip01(nl_omb),
                    "cost_ms": [8.4] * n_roots,
                }
            },
            "CTRL_cheap_pca_ridge": {
                "per_root": {
                    "intervention_fidelity": _clip01(pca_iv),
                    "transition_acc": _clip01(0.71 + root_eff + rng.normal(0.0, 0.02, size=n_roots)),
                    "resolve_vs_wrong_score": _clip01(pca_rw),
                    "one_minus_brier": _clip01(0.82 + 0.5 * root_eff + rng.normal(0.0, 0.015, size=n_roots)),
                    "cost_ms": [0.4] * n_roots,
                }
            },
            "CTRL_cheap_spectral_stats": {
                "per_root": {
                    "intervention_fidelity": _clip01(spec_iv),
                    "transition_acc": _clip01(0.69 + root_eff + rng.normal(0.0, 0.02, size=n_roots)),
                    "resolve_vs_wrong_score": _clip01(spec_rw),
                    "one_minus_brier": _clip01(0.81 + 0.5 * root_eff + rng.normal(0.0, 0.015, size=n_roots)),
                    "cost_ms": [0.2] * n_roots,
                }
            },
            "CTRL_shuffled_visit": {
                "per_root": {
                    "intervention_fidelity": _clip01(shuf_iv),
                    "transition_acc": _clip01(shuf_ta),
                    "resolve_vs_wrong_score": _clip01(shuf_rw),
                    "one_minus_brier": _clip01(shuf_omb),
                    "cost_ms": [12.5] * n_roots,
                }
            },
            "CTRL_output_confidence": {
                "per_root": {
                    "intervention_fidelity": _clip01(conf_iv),
                    "transition_acc": _clip01(conf_ta),
                    "resolve_vs_wrong_score": _clip01(conf_rw),
                    "one_minus_brier": _clip01(conf_omb),
                    "cost_ms": [0.05] * n_roots,
                }
            },
        },
    }


def run_self_test() -> dict[str, Any]:
    """Exhaustive self-test exercising EvalMath parity, Anti-Theta pass/fail, MAM-02 & 4-stage gates."""
    t0 = time.perf_counter()
    blob_sha1 = verify_preflight_blob_sha1()
    witness = mam02_frontier.verify_mam02_rational_witness()
    assert witness["exact_rational_witness_verified"] is True

    # Test 1: Unmodified evalmath_preflight.py CLI subprocess v2 JSON parity across canonical verdicts.
    uids64 = [f"st_root_{i:03d}" for i in range(64)]
    rng = np.random.default_rng(42)

    # 1a. NO_POSITIVE_PILOT_SIGNAL
    r_neg = run_evalmath_preflight_v2_cli_parity(
        "SELF_TEST_NEG_SIGNAL",
        uids64,
        (-0.04 + rng.normal(0.0, 0.01, size=64)).tolist(),
        [[0.02] for _ in range(64)],
        verify_cli_parity=True,
    )
    assert r_neg["verdict"] == "NO_POSITIVE_PILOT_SIGNAL"
    assert r_neg["statistical_gate"] == "BLOCKED"
    assert r_neg["strict_exit_code"] == 2
    assert r_neg["confirmation_authorized"] is False
    assert r_neg["cli_subprocess_v2_json_parity"] is True

    # 1b. TARGET_BELOW_EFFECT_FLOOR (sham floor >= 0.10 target)
    r_floor = run_evalmath_preflight_v2_cli_parity(
        "SELF_TEST_TARGET_BELOW_FLOOR",
        uids64,
        (0.08 + rng.normal(0.0, 0.015, size=64)).tolist(),
        [[0.18] for _ in range(64)],
        verify_cli_parity=True,
    )
    assert r_floor["verdict"] == "TARGET_BELOW_EFFECT_FLOOR"
    assert r_floor["statistical_gate"] == "BLOCKED"
    assert r_floor["strict_exit_code"] == 2
    assert r_floor["confirmation_authorized"] is False
    assert r_floor["cli_subprocess_v2_json_parity"] is True

    # 1c. PILOT_EFFECT_BELOW_FLOOR (0 < mean <= 0.05 floor < 0.10 target)
    r_pbf = run_evalmath_preflight_v2_cli_parity(
        "SELF_TEST_PILOT_BELOW_FLOOR",
        uids64,
        (0.03 + rng.normal(0.0, 0.008, size=64)).tolist(),
        [[0.02] for _ in range(64)],
        verify_cli_parity=True,
    )
    assert r_pbf["verdict"] == "PILOT_EFFECT_BELOW_FLOOR"
    assert r_pbf["statistical_gate"] == "BLOCKED"
    assert r_pbf["strict_exit_code"] == 2
    assert r_pbf["confirmation_authorized"] is False

    # 1d. SEAL_FRESH_CONFIRMATION (strong pilot, low shams, heldout_sealed=False -> still BLOCKED!)
    r_seal = run_evalmath_preflight_v2_cli_parity(
        "SELF_TEST_SEAL_FRESH",
        uids64,
        (0.22 + rng.normal(0.0, 0.02, size=64)).tolist(),
        [[0.02] for _ in range(64)],
        heldout_sealed=False,
        verify_cli_parity=True,
    )
    assert r_seal["verdict"] == "SEAL_FRESH_CONFIRMATION"
    assert r_seal["statistical_gate"] == "BLOCKED"
    assert r_seal["strict_exit_code"] == 2
    assert r_seal["confirmation_authorized"] is False

    # Test 2: Full qualification pipeline POSITIVE fixture (Anti-Theta PASS).
    fix_pass = _make_synthetic_qualification_fixture(n_roots=64, beholder_beats_cheap=True, seed=1001)
    res_pass = evaluate_qualification_receipt(fix_pass, verify_cli_parity=True, seed=1001)
    assert res_pass["summary"]["anti_theta_gate_passed"] is True
    assert res_pass["summary"]["evalmath_cli_subprocess_v2_json_parity_all"] is True
    assert res_pass["summary"]["evalmath_all_contrasts_blocked"] is True
    assert res_pass["summary"]["confirmation_authorized"] is False
    assert TREATMENT_METHOD in res_pass["summary"]["primary_3d_certified_frontier"]
    assert res_pass["summary"]["m1_unlocked"] is True
    assert res_pass["summary"]["m4_hard_blocked"] is True

    # Test 3: Full qualification pipeline ANTI-THETA TRAP fixture (Beholder fails vs cheap PCA+Ridge).
    fix_fail = _make_synthetic_qualification_fixture(n_roots=64, beholder_beats_cheap=False, seed=2002)
    res_fail = evaluate_qualification_receipt(fix_fail, verify_cli_parity=True, seed=2002)
    assert res_fail["summary"]["anti_theta_gate_passed"] is False
    assert res_fail["summary"]["anti_theta_gate_status"] == "FAIL_ANTI_THETA_GATE"
    assert TREATMENT_METHOD not in res_fail["summary"]["primary_3d_certified_frontier"]
    assert res_fail["summary"]["m1_unlocked"] is False
    assert res_fail["summary"]["m4_hard_blocked"] is True

    # Test 4: 4-Stage Gate Matrix hard-blocks M4 if M3 200M vs 1B head-to-head has not passed.
    gm_no_h2h = build_four_stage_gate_matrix(
        cpu_qualification_anti_theta_passed=True,
        cpu_qualification_primary_frontier_member=True,
        evalmath_all_cli_parity=True,
        m1_sealed_confirmed=True,
        m2_sealed_confirmed=True,
        m3_200m_vs_1b_head_to_head_passed=False,
        m3_sealed_confirmed=True,
    )
    assert gm_no_h2h["stages"][2]["unlocked_for_execution"] is True   # M3 unlocked
    assert gm_no_h2h["stages"][3]["unlocked_for_execution"] is False  # M4 HARD-BLOCKED!
    assert gm_no_h2h["m4_hard_blocked_without_m3_head_to_head"] is True

    # Test 5: Hygiene verification on serialized self-test receipt.
    _assert_hygiene_no_local_paths(json.dumps(res_pass, sort_keys=True))
    _assert_hygiene_no_local_paths(json.dumps(res_fail, sort_keys=True))

    return {
        "self_test_passed": True,
        "gpu_vram_mib": 0,
        "evalmath_preflight_blob_sha1": blob_sha1,
        "mam02_rational_witness_verified": True,
        "cli_v2_parity_verdicts_tested": [
            r_neg["verdict"],
            r_floor["verdict"],
            r_pbf["verdict"],
            r_seal["verdict"],
        ],
        "anti_theta_positive_fixture_status": res_pass["summary"]["anti_theta_gate_status"],
        "anti_theta_trap_fixture_status": res_fail["summary"]["anti_theta_gate_status"],
        "m4_blocked_without_m3_200m_vs_1b_h2h": gm_no_h2h["m4_hard_blocked_without_m3_head_to_head"],
        "hygiene_zero_local_paths_verified": True,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run exhaustive CPU self-test suite and exit 0.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input Pillar-2 CPU qualification receipt JSON.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output EvalMath & MAM-02 qualification receipt JSON.")
    parser.add_argument(
        "--verify-cli-parity",
        action="store_true",
        default=True,
        help="Verify exact CLI subprocess v2 JSON parity with unmodified evalmath_preflight.py.",
    )
    args = parser.parse_args()

    if args.self_test:
        st = run_self_test()
        print(json.dumps(st, indent=2, sort_keys=True))
        return 0

    if not args.input.exists():
        print(
            json.dumps(
                {
                    "status": "INPUT_MISSING",
                    "expected_input": args.input.name,
                    "hint": "Run with --self-test or invoke after Pillar 2 generates beholder_cpu_qualification.json.",
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    raw_in = json.loads(args.input.read_text(encoding="utf-8"))
    receipt = evaluate_qualification_receipt(raw_in, verify_cli_parity=args.verify_cli_parity)
    serialized = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    _assert_hygiene_no_local_paths(serialized)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(serialized, encoding="utf-8", newline="\n")
    out_sha256 = hashlib.sha256(args.out.read_bytes()).hexdigest()

    print(
        json.dumps(
            {
                "status": "OK",
                "out_file": args.out.name,
                "out_sha256": out_sha256,
                "summary": receipt["summary"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
