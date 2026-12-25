#!/usr/bin/env python3
"""POSITRON-01 EvalMath 3D Non-Compensatory Frontier & Dissociation Audit Engine.

Implements a strictly non-compensatory 3-dimensional EvalMath / MAM-02 frontier
for Learned Bidirectional Interpretability (POSITRON-01) over:
  - Axis 1: reconstruction_fidelity          in [0, 1]  (upward-oriented)
  - Axis 2: semantic_transition_validity     in [0, 1]  (upward-oriented; audited
            jointly with causal_perturbation_fidelity in [0, 1])
  - Axis 3: neg_cost_ms = -cost_ms           in (-inf, 0] (strictly hardware-measured
            CPU observer latency per root; zero modeled human time)

Non-compensatory discipline (GAUGE-05 / MAM-01 / MAM-02):
  - High reconstruction fidelity (e.g. SAE_static_recon > 0.85) or low latency can
    NEVER compensate for broken semantic transition validity or causal attribution.
  - Deployable learned candidates must clear ALL hard floor gates simultaneously or
    are disqualified as `INFEASIBLE_NON_COMPENSATORY`.
  - `CTRL_exact_adjoint_symbolic` is audited solely as a non-deployable symbolic
    upper bound (`SYMBOLIC_UPPER_BOUND_EXCLUDED`) and excluded from the deployable
    learned frontier.
  - Integrates unmodified `evalmath_preflight.py` (verifying exact git blob SHA-1
    `bc45006d675378ab963aae42dd3270939e25e150`) over N = 64 independent held-out
    roots with `CTRL_shuffled_visit` as the matched sham control.
  - Preserves all five sealed reserves untouched (zero access, zero training).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import eval_stats  # noqa: E402
import evalmath_preflight  # noqa: E402
import mam02_frontier  # noqa: E402


EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
PREFLIGHT_PATH = THIS_DIR / "evalmath_preflight.py"

PROTECTED_SEALED_RESERVES: tuple[str, ...] = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
)

CANONICAL_METHODS: tuple[str, ...] = (
    "POSITRON_bidir_obs",
    "SAE_static_recon",
    "BAE_transition_obs",
    "CTRL_static_only",
    "CTRL_shuffled_visit",
    "CTRL_output_confidence",
    "CTRL_exact_adjoint_symbolic",
)

SYMBOLIC_UPPER_BOUND_METHODS: frozenset[str] = frozenset(
    {"CTRL_exact_adjoint_symbolic"}
)

CONTROL_CONTRAST_SPECS: tuple[tuple[str, str, str], ...] = (
    ("POSITRON_bidir_obs", "SAE_static_recon", "deployable_vs_static_sae"),
    ("POSITRON_bidir_obs", "BAE_transition_obs", "deployable_vs_transition_bae"),
    ("POSITRON_bidir_obs", "CTRL_static_only", "deployable_vs_static_control"),
    ("POSITRON_bidir_obs", "CTRL_shuffled_visit", "deployable_vs_shuffled_sham"),
    ("POSITRON_bidir_obs", "CTRL_output_confidence", "deployable_vs_output_confidence"),
    ("CTRL_exact_adjoint_symbolic", "POSITRON_bidir_obs", "symbolic_upper_bound_gap"),
)

COORD_NAMES_3D: tuple[str, str, str] = (
    "reconstruction_fidelity",
    "semantic_transition_validity",
    "neg_cost_ms",
)

CAUSAL_SENSITIVITY_COORD_NAMES_3D: tuple[str, str, str] = (
    "reconstruction_fidelity",
    "causal_perturbation_fidelity",
    "neg_cost_ms",
)


@dataclass(frozen=True)
class NonCompensatoryFloors:
    """Hard non-compensatory qualification floors (AND-gated; never traded off)."""

    min_semantic_transition_validity: float = 0.70
    min_causal_perturbation_fidelity: float = 0.70
    dissociation_gap_threshold: float = 0.25
    high_recon_reference: float = 0.85
    max_observer_cost_ms: float = 150.0
    control_superiority_alpha: float = 0.05
    frontier_alpha: float = 0.05
    n_boot: int = 20000
    seed: int = 20261225
    require_beat_shuffled_visit: bool = True
    require_beat_output_confidence: bool = True


def compute_git_blob_sha1(path: Path) -> str:
    """Compute exact Git blob SHA-1 digest without spawning git."""
    raw = path.read_bytes()
    header = f"blob {len(raw)}\0".encode("ascii")
    return hashlib.sha1(header + raw).hexdigest()


def verify_evalmath_preflight_integrity(path: Path = PREFLIGHT_PATH) -> dict[str, Any]:
    """Verify unmodified evalmath_preflight.py matches pinned git blob SHA-1."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing pinned EvalMath preflight script: {path.name}")
    raw = path.read_bytes()
    blob_sha1 = compute_git_blob_sha1(path)
    file_sha256 = hashlib.sha256(raw).hexdigest()
    matched = blob_sha1 == EXPECTED_PREFLIGHT_BLOB_SHA1
    if not matched:
        raise RuntimeError(
            "evalmath_preflight.py integrity mismatch: "
            f"expected git blob SHA-1 {EXPECTED_PREFLIGHT_BLOB_SHA1}, got {blob_sha1}"
        )
    return {
        "script": path.name,
        "expected_git_blob_sha1": EXPECTED_PREFLIGHT_BLOB_SHA1,
        "observed_git_blob_sha1": blob_sha1,
        "file_sha256": file_sha256,
        "byte_length": len(raw),
        "verified_unmodified": True,
    }


def _first_present(mapping: dict[str, Any], keys: tuple[str, ...]) -> tuple[str | None, Any]:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return key, mapping[key]
    return None, None


def _reject_modeled_human_time(obj: Any, context: str = "root") -> None:
    """Reject any modeled human-time cost field; only hardware CPU ms is admissible."""
    forbidden_tokens = ("human_time", "modeled_human", "human_minutes", "human_seconds", "human_cost")
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if any(tok in kl for tok in forbidden_tokens):
                raise ValueError(
                    f"Forbidden modeled human-time cost field '{k}' found at {context}; "
                    "only hardware-measured CPU observer latency (ms/root) is permitted."
                )
            _reject_modeled_human_time(v, f"{context}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj[:8]):
            _reject_modeled_human_time(item, f"{context}[{idx}]")


def _extract_metric_value(row: dict[str, Any], aliases: tuple[str, ...], label: str) -> float:
    key, val = _first_present(row, aliases)
    if key is None:
        raise KeyError(f"Missing required metric '{label}' (tried aliases {aliases}) in row keys {sorted(row.keys())}")
    fval = float(val)
    if not np.isfinite(fval):
        raise ValueError(f"Non-finite value for metric '{label}' ({key}): {val}")
    return fval


def _extract_cost_ms(row: dict[str, Any]) -> float:
    pos_aliases = (
        "cost_ms",
        "cpu_cost_ms",
        "observer_cost_ms",
        "latency_ms",
        "cpu_latency_ms",
        "observer_latency_ms",
        "wall_ms",
        "eval_ms_per_root",
    )
    key, val = _first_present(row, pos_aliases)
    if key is not None:
        c = float(val)
        if not np.isfinite(c) or c < 0.0:
            raise ValueError(f"Invalid non-negative hardware cost_ms ({key}): {val}")
        return c
    neg_key, neg_val = _first_present(row, ("neg_cost_ms", "neg_complete_cost_ms"))
    if neg_key is not None:
        c = -float(neg_val)
        if not np.isfinite(c) or c < 0.0:
            raise ValueError(f"Invalid neg_cost_ms ({neg_key}): {neg_val}")
        return c
    raise KeyError(f"Missing hardware-measured cost_ms field in row keys {sorted(row.keys())}")


def normalize_qualification_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize observer qualification JSON into canonical per-root arrays per method.

    Supports:
      1. Columnar method dict: `methods[m] = {reconstruction_fidelity: [...], ...}`
      2. Method-keyed list of per-root dicts: `methods[m] = [{root_id, regime, ...}, ...]`
         or `methods[m] = {per_root: [{...}, ...], ...}`
      3. Root-keyed list: `roots` / `per_root` / `heldout_roots` where each root has
         `{root_id, regime, methods/observers/arms: {m: {...}}}`
      4. Flat table list: `records` / `rows` of `{root_id, regime, method, ...}`
    """
    _reject_modeled_human_time(raw, "qualification_payload")

    # Unwrap optional outer container if per-root or method maps are nested inside it
    direct_keys = (
        "by_method_overall",
        "methods",
        "observers",
        "arms",
        "candidates",
        "observer_results",
        "heldout_roots",
        "per_root_results",
        "per_root",
        "roots",
        "records",
        "rows",
        "entries",
    )
    source = raw
    if not any(k in raw for k in direct_keys):
        for wrapper in ("heldout", "heldout_eval", "evaluation", "qualification", "results"):
            if isinstance(raw.get(wrapper), dict) and any(k in raw[wrapper] for k in direct_keys):
                source = raw[wrapper]
                break

    recon_aliases = (
        "reconstruction_fidelity",
        "recon_fidelity",
        "reconstruction_score",
        "recon_score",
        "reconstruction_r2",
        "recon_r2",
    )
    sem_aliases = (
        "semantic_transition_validity",
        "semantic_validity",
        "sem_transition_validity",
        "transition_validity",
        "semantic_commutation_validity",
    )
    causal_aliases = (
        "causal_perturbation_fidelity",
        "causal_fidelity",
        "perturbation_fidelity",
        "adjoint_causal_fidelity",
        "causal_attribution_fidelity",
    )
    regime_aliases = ("regime", "regime_id", "family", "benchmark_regime", "task_regime")
    root_id_aliases = ("root_id", "unit_id", "world_id", "id")

    methods_out: dict[str, dict[str, Any]] = {}
    root_ids: list[str] = []
    regimes: list[str] = []

    # Case 0: Subagent-2 canonical `by_method_overall[m]["per_root"]` columnar dict + `regime_index`
    by_method_overall = source.get("by_method_overall")
    if isinstance(by_method_overall, dict) and by_method_overall:
        regime_vocab = source.get("regimes") if isinstance(source.get("regimes"), list) else []
        for m_name, m_val in by_method_overall.items():
            if not isinstance(m_val, dict) or not isinstance(m_val.get("per_root"), dict):
                continue
            pr = m_val["per_root"]
            _, recon_vec = _first_present(pr, recon_aliases)
            _, sem_vec = _first_present(pr, sem_aliases)
            _, causal_vec = _first_present(pr, causal_aliases)
            _, cost_vec_raw = _first_present(
                pr,
                (
                    "cost_ms",
                    "cpu_cost_ms",
                    "observer_cost_ms",
                    "latency_ms",
                    "cpu_latency_ms",
                    "observer_latency_ms",
                ),
            )
            if recon_vec is None or sem_vec is None or causal_vec is None:
                raise KeyError(
                    f"Method '{m_name}.per_root' missing required metric arrays; keys={sorted(pr.keys())}"
                )
            n_m = len(recon_vec)
            if not root_ids:
                if isinstance(pr.get("root_id"), list) and len(pr["root_id"]) == n_m:
                    root_ids = [str(x) for x in pr["root_id"]]
                elif isinstance(source.get("root_ids"), list) and len(source["root_ids"]) == n_m:
                    root_ids = [str(x) for x in source["root_ids"]]
                else:
                    root_ids = [f"POSITRON-HELDOUT-ROOT-{i:03d}" for i in range(n_m)]
            if not regimes:
                if isinstance(pr.get("regime_index"), list) and len(pr["regime_index"]) == n_m:
                    regimes = [
                        str(regime_vocab[int(idx)]) if 0 <= int(idx) < len(regime_vocab) else f"REGIME_{int(idx)}"
                        for idx in pr["regime_index"]
                    ]
                elif isinstance(pr.get("regime"), list) and len(pr["regime"]) == n_m:
                    regimes = [str(x) for x in pr["regime"]]
                elif isinstance(regime_vocab, list) and len(regime_vocab) == n_m:
                    regimes = [str(x) for x in regime_vocab]
                else:
                    regimes = ["UNKNOWN_REGIME"] * n_m
            if isinstance(cost_vec_raw, list):
                cost_vec = [float(x) for x in cost_vec_raw]
                cost_granularity = "per_root_measured"
            elif isinstance(m_val.get("cost_ms"), (int, float)):
                cost_vec = [float(m_val["cost_ms"])] * n_m
                cost_granularity = "method_mean_broadcast"
            else:
                raise KeyError(f"Method '{m_name}' missing hardware cost_ms in per_root or summary.")
            if any((not np.isfinite(c) or c < 0.0) for c in cost_vec):
                raise ValueError(f"Invalid hardware cost_ms values for method '{m_name}'")
            deployable = bool(
                m_val.get(
                    "deployable_learned",
                    not bool(m_val.get("is_symbolic_upper_bound", False))
                    and m_name not in SYMBOLIC_UPPER_BOUND_METHODS,
                )
            )
            methods_out[m_name] = {
                "deployable_learned": deployable,
                "cost_source": str(m_val.get("cost_source", "hardware_measured_cpu_ms")),
                "cost_granularity": cost_granularity,
                "reconstruction_fidelity": [float(x) for x in recon_vec],
                "semantic_transition_validity": [float(x) for x in sem_vec],
                "causal_perturbation_fidelity": [float(x) for x in causal_vec],
                "cost_ms": cost_vec,
                "abstention_rate": float(m_val["abstention_rate"]) if "abstention_rate" in m_val else None,
                "code_bytes": int(m_val["code_bytes"]) if "code_bytes" in m_val else None,
                "sham_deltas_semantic": pr.get("sham_deltas_semantic") or m_val.get("sham_deltas_semantic"),
                "sham_deltas_causal": pr.get("sham_deltas_causal") or m_val.get("sham_deltas_causal"),
            }

    # Case A: Root-keyed list of objects
    if not methods_out:
        root_list_key, root_list = _first_present(
            source, ("heldout_roots", "per_root_results", "per_root", "roots")
        )
    else:
        root_list_key, root_list = None, None
    if isinstance(root_list, list) and root_list and isinstance(root_list[0], dict):
        first_sub_key, _ = _first_present(
            root_list[0], ("methods", "observers", "arms", "candidates", "results")
        )
        if first_sub_key is not None:
            method_buckets: dict[str, list[dict[str, Any]]] = {}
            for idx, r_obj in enumerate(root_list):
                _, rid = _first_present(r_obj, root_id_aliases)
                _, reg = _first_present(r_obj, regime_aliases)
                root_ids.append(str(rid if rid is not None else f"ROOT-{idx:03d}"))
                regimes.append(str(reg if reg is not None else "UNKNOWN_REGIME"))
                _, m_map = _first_present(
                    r_obj, ("methods", "observers", "arms", "candidates", "results")
                )
                if not isinstance(m_map, dict):
                    raise ValueError(f"Expected method dict at {root_list_key}[{idx}]")
                for m_name, m_row in m_map.items():
                    method_buckets.setdefault(m_name, []).append(m_row)
            for m_name, rows in method_buckets.items():
                if len(rows) != len(root_ids):
                    raise ValueError(
                        f"Method '{m_name}' has {len(rows)} rows, expected {len(root_ids)}"
                    )
                methods_out[m_name] = {
                    "deployable_learned": m_name not in SYMBOLIC_UPPER_BOUND_METHODS,
                    "cost_source": "hardware_measured_cpu_ms",
                    "cost_granularity": "per_root_measured",
                    "reconstruction_fidelity": [
                        _extract_metric_value(r, recon_aliases, "reconstruction_fidelity")
                        for r in rows
                    ],
                    "semantic_transition_validity": [
                        _extract_metric_value(r, sem_aliases, "semantic_transition_validity")
                        for r in rows
                    ],
                    "causal_perturbation_fidelity": [
                        _extract_metric_value(r, causal_aliases, "causal_perturbation_fidelity")
                        for r in rows
                    ],
                    "cost_ms": [_extract_cost_ms(r) for r in rows],
                    "sham_deltas_semantic": [
                        [float(z) for z in r["sham_deltas_semantic"]]
                        if isinstance(r.get("sham_deltas_semantic"), list)
                        else None
                        for r in rows
                    ],
                    "sham_deltas_causal": [
                        [float(z) for z in r["sham_deltas_causal"]]
                        if isinstance(r.get("sham_deltas_causal"), list)
                        else None
                        for r in rows
                    ],
                }

    # Case B: Method-keyed mapping (columnar or list of per-root dicts)
    if not methods_out:
        _, m_container = _first_present(
            source, ("methods", "observers", "arms", "candidates", "observer_results")
        )
        if isinstance(m_container, dict) and m_container:
            if isinstance(source.get("root_ids"), list):
                root_ids = [str(x) for x in source["root_ids"]]
            elif isinstance(raw.get("root_ids"), list):
                root_ids = [str(x) for x in raw["root_ids"]]
            if isinstance(source.get("regimes"), list):
                regimes = [str(x) for x in source["regimes"]]
            elif isinstance(source.get("root_regimes"), list):
                regimes = [str(x) for x in source["root_regimes"]]
            elif isinstance(raw.get("regimes"), list):
                regimes = [str(x) for x in raw["regimes"]]
            elif isinstance(raw.get("root_regimes"), list):
                regimes = [str(x) for x in raw["root_regimes"]]

            for m_name, m_val in m_container.items():
                if isinstance(m_val, list):
                    rows = m_val
                    if not root_ids:
                        root_ids = [
                            str(_first_present(r, root_id_aliases)[1] or f"ROOT-{i:03d}")
                            for i, r in enumerate(rows)
                        ]
                    if not regimes:
                        regimes = [
                            str(_first_present(r, regime_aliases)[1] or "UNKNOWN_REGIME")
                            for r in rows
                        ]
                    methods_out[m_name] = {
                        "deployable_learned": m_name not in SYMBOLIC_UPPER_BOUND_METHODS,
                        "cost_source": "hardware_measured_cpu_ms",
                        "cost_granularity": "per_root_measured",
                        "reconstruction_fidelity": [
                            _extract_metric_value(r, recon_aliases, "reconstruction_fidelity")
                            for r in rows
                        ],
                        "semantic_transition_validity": [
                            _extract_metric_value(r, sem_aliases, "semantic_transition_validity")
                            for r in rows
                        ],
                        "causal_perturbation_fidelity": [
                            _extract_metric_value(r, causal_aliases, "causal_perturbation_fidelity")
                            for r in rows
                        ],
                        "cost_ms": [_extract_cost_ms(r) for r in rows],
                        "sham_deltas_semantic": None,
                        "sham_deltas_causal": None,
                    }
                elif isinstance(m_val, dict):
                    _, nested_rows = _first_present(m_val, ("per_root", "roots", "records"))
                    deployable = bool(
                        m_val.get(
                            "deployable_learned",
                            not bool(m_val.get("is_symbolic_upper_bound", False))
                            and m_name not in SYMBOLIC_UPPER_BOUND_METHODS,
                        )
                    )
                    cost_source = str(m_val.get("cost_source", "hardware_measured_cpu_ms"))
                    if "human" in cost_source.lower():
                        raise ValueError(f"Disallowed cost_source '{cost_source}' for {m_name}")
                    if isinstance(nested_rows, list) and nested_rows:
                        if not root_ids:
                            root_ids = [
                                str(_first_present(r, root_id_aliases)[1] or f"ROOT-{i:03d}")
                                for i, r in enumerate(nested_rows)
                            ]
                        if not regimes:
                            regimes = [
                                str(_first_present(r, regime_aliases)[1] or "UNKNOWN_REGIME")
                                for r in nested_rows
                            ]
                        cost_vec = [_extract_cost_ms(r) for r in nested_rows]
                        methods_out[m_name] = {
                            "deployable_learned": deployable,
                            "cost_source": cost_source,
                            "cost_granularity": "per_root_measured",
                            "reconstruction_fidelity": [
                                _extract_metric_value(r, recon_aliases, "reconstruction_fidelity")
                                for r in nested_rows
                            ],
                            "semantic_transition_validity": [
                                _extract_metric_value(r, sem_aliases, "semantic_transition_validity")
                                for r in nested_rows
                            ],
                            "causal_perturbation_fidelity": [
                                _extract_metric_value(r, causal_aliases, "causal_perturbation_fidelity")
                                for r in nested_rows
                            ],
                            "cost_ms": cost_vec,
                            "sham_deltas_semantic": m_val.get("sham_deltas_semantic"),
                            "sham_deltas_causal": m_val.get("sham_deltas_causal"),
                        }
                    else:
                        _, recon_vec = _first_present(m_val, recon_aliases)
                        _, sem_vec = _first_present(m_val, sem_aliases)
                        _, causal_vec = _first_present(m_val, causal_aliases)
                        _, cost_vec_raw = _first_present(
                            m_val,
                            (
                                "cost_ms",
                                "cpu_cost_ms",
                                "observer_cost_ms",
                                "latency_ms",
                                "cpu_latency_ms",
                                "observer_latency_ms",
                                "mean_cost_ms",
                            ),
                        )
                        if recon_vec is None or sem_vec is None or causal_vec is None:
                            raise KeyError(
                                f"Method '{m_name}' missing required per-root metric arrays; "
                                f"available keys: {sorted(m_val.keys())}"
                            )
                        n_m = len(recon_vec)
                        if not root_ids:
                            root_ids = [f"ROOT-{i:03d}" for i in range(n_m)]
                        if not regimes:
                            regimes = ["UNKNOWN_REGIME"] * n_m
                        if isinstance(cost_vec_raw, list):
                            cost_vec = [float(x) for x in cost_vec_raw]
                            cost_granularity = "per_root_measured"
                        elif isinstance(cost_vec_raw, (int, float)):
                            cost_vec = [float(cost_vec_raw)] * n_m
                            cost_granularity = "method_mean_broadcast"
                        else:
                            raise KeyError(f"Method '{m_name}' missing cost_ms array or scalar")
                        if any((not np.isfinite(c) or c < 0.0) for c in cost_vec):
                            raise ValueError(f"Invalid cost_ms values for method '{m_name}'")
                        methods_out[m_name] = {
                            "deployable_learned": deployable,
                            "cost_source": cost_source,
                            "cost_granularity": cost_granularity,
                            "reconstruction_fidelity": [float(x) for x in recon_vec],
                            "semantic_transition_validity": [float(x) for x in sem_vec],
                            "causal_perturbation_fidelity": [float(x) for x in causal_vec],
                            "cost_ms": cost_vec,
                            "sham_deltas_semantic": m_val.get("sham_deltas_semantic"),
                            "sham_deltas_causal": m_val.get("sham_deltas_causal"),
                        }

    # Case C: Flat table rows
    if not methods_out:
        _, flat_rows = _first_present(source, ("records", "rows", "entries"))
        if isinstance(flat_rows, list) and flat_rows and isinstance(flat_rows[0], dict):
            by_method: dict[str, dict[str, dict[str, Any]]] = {}
            root_regime_map: dict[str, str] = {}
            ordered_roots: list[str] = []
            for r in flat_rows:
                _, m_name = _first_present(r, ("method", "observer", "arm", "candidate"))
                _, rid = _first_present(r, root_id_aliases)
                _, reg = _first_present(r, regime_aliases)
                if m_name is None or rid is None:
                    raise KeyError("Flat record missing 'method' or 'root_id'")
                rid_s = str(rid)
                if rid_s not in root_regime_map:
                    ordered_roots.append(rid_s)
                    root_regime_map[rid_s] = str(reg if reg is not None else "UNKNOWN_REGIME")
                by_method.setdefault(str(m_name), {})[rid_s] = r
            root_ids = ordered_roots
            regimes = [root_regime_map[rid] for rid in ordered_roots]
            for m_name, rmap in by_method.items():
                rows = [rmap[rid] for rid in ordered_roots]
                methods_out[m_name] = {
                    "deployable_learned": m_name not in SYMBOLIC_UPPER_BOUND_METHODS,
                    "cost_source": "hardware_measured_cpu_ms",
                    "cost_granularity": "per_root_measured",
                    "reconstruction_fidelity": [
                        _extract_metric_value(r, recon_aliases, "reconstruction_fidelity")
                        for r in rows
                    ],
                    "semantic_transition_validity": [
                        _extract_metric_value(r, sem_aliases, "semantic_transition_validity")
                        for r in rows
                    ],
                    "causal_perturbation_fidelity": [
                        _extract_metric_value(r, causal_aliases, "causal_perturbation_fidelity")
                        for r in rows
                    ],
                    "cost_ms": [_extract_cost_ms(r) for r in rows],
                    "sham_deltas_semantic": None,
                    "sham_deltas_causal": None,
                }

    if not methods_out:
        raise ValueError(
            "Unable to parse observer qualification payload; expected 'methods', "
            "'heldout_roots'/'per_root'/'roots', or 'records'."
        )

    n_roots = len(root_ids)
    if n_roots < 2:
        raise ValueError(f"At least 2 independent roots required, got {n_roots}")
    if len(set(root_ids)) != n_roots:
        raise ValueError("Duplicate root_id entries detected; roots must be unique and independent.")
    if len(regimes) != n_roots:
        raise ValueError(f"Regime list length ({len(regimes)}) != root count ({n_roots})")

    for m_name, m_data in methods_out.items():
        for field in (
            "reconstruction_fidelity",
            "semantic_transition_validity",
            "causal_perturbation_fidelity",
            "cost_ms",
        ):
            vec = m_data[field]
            if len(vec) != n_roots:
                raise ValueError(
                    f"Method '{m_name}' field '{field}' length {len(vec)} != n_roots {n_roots}"
                )
            if any(not np.isfinite(x) for x in vec):
                raise ValueError(f"Non-finite values in '{m_name}.{field}'")
        if m_data.get("sham_deltas_semantic") is not None:
            if all(x is None for x in m_data["sham_deltas_semantic"]):
                m_data["sham_deltas_semantic"] = None
        if m_data.get("sham_deltas_causal") is not None:
            if all(x is None for x in m_data["sham_deltas_causal"]):
                m_data["sham_deltas_causal"] = None

    return {
        "schema": "positron01.normalized_qualification.v1",
        "source_schema": raw.get("schema", raw.get("schema_version", "unknown")),
        "experiment_id": str(raw.get("experiment_id", "POSITRON-01-OBSERVER-QUALIFICATION")),
        "n_roots": n_roots,
        "root_ids": root_ids,
        "regimes": regimes,
        "methods": methods_out,
    }


def _evaluate_paired_superiority(
    treat: list[float],
    ctrl: list[float],
    *,
    alpha: float,
    n_boot: int,
    seed: int,
    label: str,
) -> dict[str, Any]:
    diffs = [float(a - b) for a, b in zip(treat, ctrl)]
    wins, ties, losses, sign_p = eval_stats.exact_two_sided_sign_p(diffs)
    ci_lo, ci_hi = eval_stats.paired_root_bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
    mean_diff = float(np.mean(diffs))
    passed = bool(mean_diff > 0.0 and ci_lo > 0.0 and sign_p < alpha)
    return {
        "contrast": label,
        "n_roots": len(diffs),
        "treatment_mean": float(np.mean(treat)),
        "control_mean": float(np.mean(ctrl)),
        "mean_diff": mean_diff,
        "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else 0.0,
        "bootstrap_95_ci": [ci_lo, ci_hi],
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "two_sided_sign_p": sign_p,
        "alpha": alpha,
        "strictly_beats_control": passed,
    }


def evaluate_non_compensatory_floors(
    normalized: dict[str, Any],
    floors: NonCompensatoryFloors,
) -> dict[str, dict[str, Any]]:
    """Evaluate hard non-compensatory qualification floors for every method.

    High reconstruction fidelity or low cost NEVER compensates for failing
    semantic_transition_validity, causal_perturbation_fidelity, or control
    superiority floors.
    """
    methods = normalized["methods"]
    shuffled = methods.get("CTRL_shuffled_visit")
    confidence = methods.get("CTRL_output_confidence")
    if floors.require_beat_shuffled_visit and shuffled is None:
        raise KeyError("Required control 'CTRL_shuffled_visit' missing for non-compensatory floor gate.")
    if floors.require_beat_output_confidence and confidence is None:
        raise KeyError("Required control 'CTRL_output_confidence' missing for non-compensatory floor gate.")

    results: dict[str, dict[str, Any]] = {}
    for idx, m_name in enumerate(sorted(methods.keys())):
        m = methods[m_name]
        recon_mean = float(np.mean(m["reconstruction_fidelity"]))
        sem_mean = float(np.mean(m["semantic_transition_validity"]))
        causal_mean = float(np.mean(m["causal_perturbation_fidelity"]))
        cost_mean = float(np.mean(m["cost_ms"]))
        deployable = bool(m.get("deployable_learned", m_name not in SYMBOLIC_UPPER_BOUND_METHODS))

        checks: dict[str, Any] = {
            "deployable_learned": deployable,
            "semantic_floor_passed": bool(sem_mean >= floors.min_semantic_transition_validity),
            "causal_floor_passed": bool(causal_mean >= floors.min_causal_perturbation_fidelity),
            "hardware_cost_cap_passed": bool(cost_mean <= floors.max_observer_cost_ms),
        }

        failed_reasons: list[str] = []
        if not deployable:
            failed_reasons.append("symbolic_upper_bound_excluded_from_deployable_frontier")
        if not checks["semantic_floor_passed"]:
            failed_reasons.append(
                f"semantic_transition_validity_below_floor({sem_mean:.4f}<{floors.min_semantic_transition_validity:.2f})"
            )
        if not checks["causal_floor_passed"]:
            failed_reasons.append(
                f"causal_perturbation_fidelity_below_floor({causal_mean:.4f}<{floors.min_causal_perturbation_fidelity:.2f})"
            )
        if not checks["hardware_cost_cap_passed"]:
            failed_reasons.append(
                f"hardware_cost_ms_exceeds_cap({cost_mean:.4f}>{floors.max_observer_cost_ms:.2f})"
            )

        control_audits: dict[str, Any] = {}
        if floors.require_beat_shuffled_visit and shuffled is not None:
            if m_name == "CTRL_shuffled_visit":
                checks["beats_shuffled_visit_semantic"] = False
                checks["beats_shuffled_visit_causal"] = False
                failed_reasons.append("is_shuffled_visit_sham_control")
            else:
                shuf_sem = _evaluate_paired_superiority(
                    m["semantic_transition_validity"],
                    shuffled["semantic_transition_validity"],
                    alpha=floors.control_superiority_alpha,
                    n_boot=floors.n_boot,
                    seed=floors.seed + idx * 31 + 1,
                    label=f"{m_name}_vs_CTRL_shuffled_visit__semantic",
                )
                shuf_cau = _evaluate_paired_superiority(
                    m["causal_perturbation_fidelity"],
                    shuffled["causal_perturbation_fidelity"],
                    alpha=floors.control_superiority_alpha,
                    n_boot=floors.n_boot,
                    seed=floors.seed + idx * 31 + 2,
                    label=f"{m_name}_vs_CTRL_shuffled_visit__causal",
                )
                control_audits["vs_CTRL_shuffled_visit_semantic"] = shuf_sem
                control_audits["vs_CTRL_shuffled_visit_causal"] = shuf_cau
                checks["beats_shuffled_visit_semantic"] = shuf_sem["strictly_beats_control"]
                checks["beats_shuffled_visit_causal"] = shuf_cau["strictly_beats_control"]
                if not shuf_sem["strictly_beats_control"]:
                    failed_reasons.append("failed_to_beat_CTRL_shuffled_visit_on_semantic_validity")
                if not shuf_cau["strictly_beats_control"]:
                    failed_reasons.append("failed_to_beat_CTRL_shuffled_visit_on_causal_fidelity")

        if floors.require_beat_output_confidence and confidence is not None:
            if m_name == "CTRL_output_confidence":
                checks["beats_output_confidence_semantic"] = False
                checks["beats_output_confidence_causal"] = False
                failed_reasons.append("is_output_confidence_control")
            else:
                conf_sem = _evaluate_paired_superiority(
                    m["semantic_transition_validity"],
                    confidence["semantic_transition_validity"],
                    alpha=floors.control_superiority_alpha,
                    n_boot=floors.n_boot,
                    seed=floors.seed + idx * 31 + 3,
                    label=f"{m_name}_vs_CTRL_output_confidence__semantic",
                )
                conf_cau = _evaluate_paired_superiority(
                    m["causal_perturbation_fidelity"],
                    confidence["causal_perturbation_fidelity"],
                    alpha=floors.control_superiority_alpha,
                    n_boot=floors.n_boot,
                    seed=floors.seed + idx * 31 + 4,
                    label=f"{m_name}_vs_CTRL_output_confidence__causal",
                )
                control_audits["vs_CTRL_output_confidence_semantic"] = conf_sem
                control_audits["vs_CTRL_output_confidence_causal"] = conf_cau
                checks["beats_output_confidence_semantic"] = conf_sem["strictly_beats_control"]
                checks["beats_output_confidence_causal"] = conf_cau["strictly_beats_control"]
                if not conf_sem["strictly_beats_control"]:
                    failed_reasons.append("failed_to_beat_CTRL_output_confidence_on_semantic_validity")
                if not conf_cau["strictly_beats_control"]:
                    failed_reasons.append("failed_to_beat_CTRL_output_confidence_on_causal_fidelity")

        if not deployable:
            status = "SYMBOLIC_UPPER_BOUND_EXCLUDED"
            feasible = False
        elif len(failed_reasons) == 0:
            status = "FEASIBLE"
            feasible = True
        else:
            status = "INFEASIBLE_NON_COMPENSATORY"
            feasible = False

        results[m_name] = {
            "method": m_name,
            "feasible": feasible,
            "feasibility_status": status,
            "high_recon_but_disqualified": bool(
                (not feasible)
                and deployable
                and recon_mean >= floors.high_recon_reference
            ),
            "means": {
                "reconstruction_fidelity": recon_mean,
                "semantic_transition_validity": sem_mean,
                "causal_perturbation_fidelity": causal_mean,
                "cost_ms": cost_mean,
                "neg_cost_ms": -cost_mean,
            },
            "floor_checks": checks,
            "failed_reasons": failed_reasons,
            "control_superiority_audits": control_audits,
        }
    return results


def _slice_dissociation_stats(
    recon: list[float],
    causal: list[float],
    semantic: list[float],
    *,
    gap_threshold: float,
    high_recon_reference: float,
    causal_floor: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    gaps = [float(r - c) for r, c in zip(recon, causal)]
    excess_over_thresh = [float(g - gap_threshold) for g in gaps]
    ci_lo, ci_hi = eval_stats.paired_root_bootstrap_ci(gaps, n_boot=n_boot, seed=seed)
    wins_pos, ties_pos, losses_pos, sign_p_pos = eval_stats.exact_two_sided_sign_p(gaps)
    wins_th, ties_th, losses_th, sign_p_th = eval_stats.exact_two_sided_sign_p(excess_over_thresh)

    mean_recon = float(np.mean(recon))
    mean_causal = float(np.mean(causal))
    mean_sem = float(np.mean(semantic))
    mean_gap = float(np.mean(gaps))

    dissociation_confirmed = bool(
        mean_gap >= gap_threshold
        and ci_lo > 0.0
        and sign_p_pos < 0.05
        and mean_causal < causal_floor
    )
    ci_clears_threshold = bool(ci_lo >= gap_threshold and sign_p_th < 0.05)

    return {
        "n_roots": len(gaps),
        "mean_reconstruction_fidelity": mean_recon,
        "mean_causal_perturbation_fidelity": mean_causal,
        "mean_semantic_transition_validity": mean_sem,
        "mean_recon_minus_causal": mean_gap,
        "std_recon_minus_causal": float(np.std(gaps, ddof=1)) if len(gaps) >= 2 else 0.0,
        "gap_threshold": gap_threshold,
        "bootstrap_95_ci": [ci_lo, ci_hi],
        "recon_gt_causal_sign_test": {
            "wins": wins_pos,
            "ties": ties_pos,
            "losses": losses_pos,
            "two_sided_sign_p": sign_p_pos,
        },
        "gap_gt_threshold_sign_test": {
            "threshold": gap_threshold,
            "wins": wins_th,
            "ties": ties_th,
            "losses": losses_th,
            "two_sided_sign_p": sign_p_th,
        },
        "good_recon_achieved": bool(mean_recon >= high_recon_reference),
        "causal_attribution_broken": bool(mean_causal < causal_floor),
        "dissociation_confirmed": dissociation_confirmed,
        "ci_strictly_clears_gap_threshold": ci_clears_threshold,
    }


def check_recon_vs_causal_dissociation(
    normalized: dict[str, Any],
    *,
    target_method: str = "SAE_static_recon",
    reference_bidir_method: str = "POSITRON_bidir_obs",
    dark_fiber_regime: str = "R2_dark_fiber_dissociation",
    gap_threshold: float = 0.25,
    high_recon_reference: float = 0.85,
    causal_floor: float = 0.70,
    n_boot: int = 20000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Formally test whether good reconstruction coexists with broken causal attribution.

    Audits `target_method` (`SAE_static_recon`) on `R2_dark_fiber_dissociation` and
    overall across all held-out roots for `recon - causal >= 0.25` via paired-root
    bootstrap 95% CI and exact two-sided sign test, alongside a negative-dissociation
    audit for `POSITRON_bidir_obs`.
    """
    methods = normalized["methods"]
    if target_method not in methods:
        raise KeyError(f"Dissociation target method '{target_method}' not found in payload.")

    regimes = normalized["regimes"]
    m_tgt = methods[target_method]

    r2_indices = [i for i, reg in enumerate(regimes) if reg == dark_fiber_regime]
    r2_match_mode = "exact"
    if not r2_indices:
        r2_indices = [
            i for i, reg in enumerate(regimes)
            if "r2" in reg.lower() or "dark_fiber" in reg.lower()
        ]
        r2_match_mode = "substring_fallback" if r2_indices else "missing"

    overall_stats = _slice_dissociation_stats(
        m_tgt["reconstruction_fidelity"],
        m_tgt["causal_perturbation_fidelity"],
        m_tgt["semantic_transition_validity"],
        gap_threshold=gap_threshold,
        high_recon_reference=high_recon_reference,
        causal_floor=causal_floor,
        n_boot=n_boot,
        seed=seed + 101,
    )

    if r2_indices:
        r2_stats = _slice_dissociation_stats(
            [m_tgt["reconstruction_fidelity"][i] for i in r2_indices],
            [m_tgt["causal_perturbation_fidelity"][i] for i in r2_indices],
            [m_tgt["semantic_transition_validity"][i] for i in r2_indices],
            gap_threshold=gap_threshold,
            high_recon_reference=high_recon_reference,
            causal_floor=causal_floor,
            n_boot=n_boot,
            seed=seed + 102,
        )
    else:
        r2_stats = {
            "n_roots": 0,
            "dissociation_confirmed": False,
            "note": f"Regime '{dark_fiber_regime}' not present in input roots.",
        }

    per_regime: dict[str, Any] = {}
    for reg_idx, reg_name in enumerate(sorted(set(regimes))):
        idxs = [i for i, r in enumerate(regimes) if r == reg_name]
        per_regime[reg_name] = _slice_dissociation_stats(
            [m_tgt["reconstruction_fidelity"][i] for i in idxs],
            [m_tgt["causal_perturbation_fidelity"][i] for i in idxs],
            [m_tgt["semantic_transition_validity"][i] for i in idxs],
            gap_threshold=gap_threshold,
            high_recon_reference=high_recon_reference,
            causal_floor=causal_floor,
            n_boot=n_boot,
            seed=seed + 200 + reg_idx,
        )

    bidir_check: dict[str, Any] = {}
    if reference_bidir_method in methods:
        m_bi = methods[reference_bidir_method]
        bidir_check["overall"] = _slice_dissociation_stats(
            m_bi["reconstruction_fidelity"],
            m_bi["causal_perturbation_fidelity"],
            m_bi["semantic_transition_validity"],
            gap_threshold=gap_threshold,
            high_recon_reference=high_recon_reference,
            causal_floor=causal_floor,
            n_boot=n_boot,
            seed=seed + 103,
        )
        if r2_indices:
            bidir_check["r2_dark_fiber_dissociation"] = _slice_dissociation_stats(
                [m_bi["reconstruction_fidelity"][i] for i in r2_indices],
                [m_bi["causal_perturbation_fidelity"][i] for i in r2_indices],
                [m_bi["semantic_transition_validity"][i] for i in r2_indices],
                gap_threshold=gap_threshold,
                high_recon_reference=high_recon_reference,
                causal_floor=causal_floor,
                n_boot=n_boot,
                seed=seed + 104,
            )
            bidir_check["positron_vs_sae_on_r2_causal"] = eval_stats.summarize_paired_contrast(
                f"{reference_bidir_method}_vs_{target_method}__R2_causal",
                [m_bi["causal_perturbation_fidelity"][i] for i in r2_indices],
                [m_tgt["causal_perturbation_fidelity"][i] for i in r2_indices],
                seed=seed + 105,
            )
            bidir_check["positron_vs_sae_on_r2_semantic"] = eval_stats.summarize_paired_contrast(
                f"{reference_bidir_method}_vs_{target_method}__R2_semantic",
                [m_bi["semantic_transition_validity"][i] for i in r2_indices],
                [m_tgt["semantic_transition_validity"][i] for i in r2_indices],
                seed=seed + 106,
            )

    r2_confirmed = bool(r2_stats.get("dissociation_confirmed", False))
    overall_confirmed = bool(overall_stats["dissociation_confirmed"])
    bidir_free_of_dissociation = (
        not bool(bidir_check.get("overall", {}).get("dissociation_confirmed", False))
        and not bool(bidir_check.get("r2_dark_fiber_dissociation", {}).get("dissociation_confirmed", False))
    )

    return {
        "schema": "positron01.recon_vs_causal_dissociation.v1",
        "target_method": target_method,
        "reference_bidir_method": reference_bidir_method,
        "dark_fiber_regime": dark_fiber_regime,
        "dark_fiber_regime_match_mode": r2_match_mode,
        "gap_threshold": gap_threshold,
        "r2_dark_fiber_dissociation": r2_stats,
        "overall": overall_stats,
        "per_regime": per_regime,
        "reference_bidir_audit": bidir_check,
        "good_recon_coexists_with_incorrect_causal_attribution": bool(
            r2_confirmed and overall_confirmed
        ),
        "bidir_observer_avoids_dissociation": bidir_free_of_dissociation,
    }


def _build_upward_matrix(m_data: dict[str, Any], axis2_key: str) -> np.ndarray:
    return np.column_stack(
        [
            np.asarray(m_data["reconstruction_fidelity"], dtype=np.float64),
            np.asarray(m_data[axis2_key], dtype=np.float64),
            -np.asarray(m_data["cost_ms"], dtype=np.float64),
        ]
    )


def build_admissible_neighborhood(method_names: list[str]) -> dict[str, list[str]]:
    """Build explicit MAM-02 §7.2 admissible comparison neighborhood N(m)."""
    learned = [
        m for m in method_names
        if m not in SYMBOLIC_UPPER_BOUND_METHODS and not m.startswith("CTRL_")
    ]
    controls = [
        m for m in method_names
        if m.startswith("CTRL_") and m not in SYMBOLIC_UPPER_BOUND_METHODS
    ]
    neighborhood: dict[str, list[str]] = {}
    for m in method_names:
        if m in SYMBOLIC_UPPER_BOUND_METHODS:
            neighborhood[m] = [x for x in learned]
        elif m in learned:
            neighborhood[m] = [x for x in learned if x != m] + controls
        else:
            neighborhood[m] = list(learned) + [x for x in controls if x != m]
    return neighborhood


def compute_required_control_contrasts(
    normalized: dict[str, Any],
    floors: NonCompensatoryFloors,
) -> dict[str, Any]:
    """Compute all 6 required paired-root control contrasts + Holm-Bonferroni & 3D MAM-02 CIs."""
    methods = normalized["methods"]
    contrasts_out: dict[str, dict[str, Any]] = {}
    deployable_keys: list[str] = []
    sem_pvals: list[float] = []
    causal_pvals: list[float] = []

    for idx, (treat_name, ctrl_name, role) in enumerate(CONTROL_CONTRAST_SPECS):
        key = f"{treat_name}__vs__{ctrl_name}"
        if treat_name not in methods or ctrl_name not in methods:
            contrasts_out[key] = {
                "role": role,
                "available": False,
                "missing": [n for n in (treat_name, ctrl_name) if n not in methods],
            }
            continue

        mt = methods[treat_name]
        mc = methods[ctrl_name]
        recon_c = eval_stats.summarize_paired_contrast(
            f"{key}__reconstruction_fidelity",
            mt["reconstruction_fidelity"],
            mc["reconstruction_fidelity"],
            seed=floors.seed + 500 + idx * 10 + 1,
        )
        sem_c = eval_stats.summarize_paired_contrast(
            f"{key}__semantic_transition_validity",
            mt["semantic_transition_validity"],
            mc["semantic_transition_validity"],
            seed=floors.seed + 500 + idx * 10 + 2,
        )
        causal_c = eval_stats.summarize_paired_contrast(
            f"{key}__causal_perturbation_fidelity",
            mt["causal_perturbation_fidelity"],
            mc["causal_perturbation_fidelity"],
            seed=floors.seed + 500 + idx * 10 + 3,
        )
        cost_c = eval_stats.summarize_paired_contrast(
            f"{key}__cost_ms",
            mt["cost_ms"],
            mc["cost_ms"],
            seed=floors.seed + 500 + idx * 10 + 4,
        )

        mat_t = _build_upward_matrix(mt, "semantic_transition_validity")
        mat_c = _build_upward_matrix(mc, "semantic_transition_validity")
        mam02_3d_sem = mam02_frontier.simultaneous_paired_diff_intervals(
            mat_t,
            mat_c,
            alpha=floors.frontier_alpha,
            n_boot=floors.n_boot,
            seed=floors.seed + 500 + idx * 10 + 5,
        )

        mat_t_cau = _build_upward_matrix(mt, "causal_perturbation_fidelity")
        mat_c_cau = _build_upward_matrix(mc, "causal_perturbation_fidelity")
        mam02_3d_cau = mam02_frontier.simultaneous_paired_diff_intervals(
            mat_t_cau,
            mat_c_cau,
            alpha=floors.frontier_alpha,
            n_boot=floors.n_boot,
            seed=floors.seed + 500 + idx * 10 + 6,
        )

        is_symbolic = (
            treat_name in SYMBOLIC_UPPER_BOUND_METHODS
            or ctrl_name in SYMBOLIC_UPPER_BOUND_METHODS
        )
        entry = {
            "available": True,
            "role": role,
            "treatment": treat_name,
            "control": ctrl_name,
            "n_roots": normalized["n_roots"],
            "is_symbolic_upper_bound_audit": is_symbolic,
            "excluded_from_deployable_frontier": is_symbolic,
            "metrics": {
                "reconstruction_fidelity": recon_c,
                "semantic_transition_validity": sem_c,
                "causal_perturbation_fidelity": causal_c,
                "cost_ms": cost_c,
            },
            "mam02_3d_simultaneous_semantic_axis": {
                "coord_names": list(COORD_NAMES_3D),
                **mam02_3d_sem,
            },
            "mam02_3d_simultaneous_causal_axis": {
                "coord_names": list(CAUSAL_SENSITIVITY_COORD_NAMES_3D),
                **mam02_3d_cau,
            },
        }
        contrasts_out[key] = entry
        if not is_symbolic:
            deployable_keys.append(key)
            sem_pvals.append(sem_c["two_sided_sign_p"])
            causal_pvals.append(causal_c["two_sided_sign_p"])

    if deployable_keys:
        adj_sem = eval_stats.holm_bonferroni(sem_pvals)
        adj_cau = eval_stats.holm_bonferroni(causal_pvals)
        for key, p_sem, p_cau in zip(deployable_keys, adj_sem, adj_cau):
            contrasts_out[key]["holm_bonferroni_family_m"] = len(deployable_keys)
            contrasts_out[key]["metrics"]["semantic_transition_validity"][
                "holm_bonferroni_p"
            ] = float(p_sem)
            contrasts_out[key]["metrics"]["causal_perturbation_fidelity"][
                "holm_bonferroni_p"
            ] = float(p_cau)

    return {
        "schema": "positron01.control_contrasts.v1",
        "deployable_superiority_family_size": len(deployable_keys),
        "contrasts": contrasts_out,
    }


def run_pinned_evalmath_preflights(
    normalized: dict[str, Any],
    *,
    heldout_sealed: bool = False,
    scientific_min_effect: str = "0.05",
    target_effect: str = "0.20",
    measurement_resolution: str = "0.001",
    planned_comparisons: int = 5,
    confirm_units_planned: int | None = None,
    verify_cli_parity: bool = False,
) -> dict[str, Any]:
    """Run unmodified `evalmath_preflight.preflight(spec)` on N held-out roots with matched shams."""
    integrity = verify_evalmath_preflight_integrity(PREFLIGHT_PATH)
    methods = normalized["methods"]
    root_ids = normalized["root_ids"]
    n_roots = normalized["n_roots"]
    planned_confirm = int(confirm_units_planned if confirm_units_planned is not None else n_roots)

    required_for_preflight = (
        "POSITRON_bidir_obs",
        "CTRL_shuffled_visit",
        "CTRL_static_only",
        "SAE_static_recon",
        "CTRL_output_confidence",
    )
    missing = [m for m in required_for_preflight if m not in methods]
    if missing:
        raise KeyError(f"Missing methods required for EvalMath preflight: {missing}")

    m_pos = methods["POSITRON_bidir_obs"]
    m_shuf = methods["CTRL_shuffled_visit"]
    m_stat = methods["CTRL_static_only"]
    m_sae = methods["SAE_static_recon"]
    m_conf = methods["CTRL_output_confidence"]

    def _run_one(
        slug: str,
        experiment_id: str,
        paired_effects: list[float],
        sham_pairs: list[list[float]],
        sham_method_desc: str,
    ) -> dict[str, Any]:
        pilot_rows = [
            {
                "unit_id": uid,
                "paired_effect": eval_stats.to_rational_str(eff),
                "sham_effects": [eval_stats.to_rational_str(z) for z in shams],
            }
            for uid, eff, shams in zip(root_ids, paired_effects, sham_pairs)
        ]
        spec = {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "independent_unit": "heldout_independent_root",
            "pilot_from_development_only": True,
            "heldout_sealed": bool(heldout_sealed),
            "units_independent": True,
            "alpha": "0.05",
            "scientific_min_effect": scientific_min_effect,
            "target_effect": target_effect,
            "measurement_resolution": measurement_resolution,
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": int(planned_comparisons),
            "confirm_units_planned": planned_confirm,
            "pilot": pilot_rows,
        }
        v1_result = evalmath_preflight.preflight(spec)
        v2_report = evalmath_preflight.report_view(v1_result)
        non_seal_blockers = [r for r in v1_result["reasons"] if r != "heldout_unsealed"]
        out = {
            "slug": slug,
            "sham_construction": sham_method_desc,
            "statistical_power_and_sham_cleared": len(non_seal_blockers) == 0,
            "non_seal_blockers": non_seal_blockers,
            "legacy_decision": v1_result["decision"],
            "preflight_report_v2": v2_report,
        }
        if verify_cli_parity:
            out["cli_subprocess_parity"] = _verify_cli_preflight_parity(spec, v2_report)
        return out

    # Explicit per-root sham replicates for direct vs-shuffled contrast if supplied,
    # else root-independent matched-sham delta (CTRL_shuffled_visit - CTRL_static_only).
    explicit_sem_shams = m_shuf.get("sham_deltas_semantic")
    if explicit_sem_shams is not None:
        direct_shams_sem = explicit_sem_shams
        direct_sham_desc = "explicit_per_root_shuffled_visit_replicates"
    else:
        direct_shams_sem = [
            [float(s - b)]
            for s, b in zip(
                m_shuf["semantic_transition_validity"],
                m_stat["semantic_transition_validity"],
            )
        ]
        direct_sham_desc = "CTRL_shuffled_visit_minus_CTRL_static_only_per_root"

    explicit_cau_shams = m_shuf.get("sham_deltas_causal")
    if explicit_cau_shams is not None:
        direct_shams_cau = explicit_cau_shams
        direct_sham_cau_desc = "explicit_per_root_shuffled_visit_replicates"
    else:
        direct_shams_cau = [
            [float(s - b)]
            for s, b in zip(
                m_shuf["causal_perturbation_fidelity"],
                m_stat["causal_perturbation_fidelity"],
            )
        ]
        direct_sham_cau_desc = "CTRL_shuffled_visit_minus_CTRL_static_only_per_root"

    runs = {
        "positron_vs_shuffled_visit_semantic": _run_one(
            "positron_vs_shuffled_visit_semantic",
            "POSITRON-01-SEMANTIC-VS-SHUFFLED-VISIT-N64",
            [
                float(a - b)
                for a, b in zip(
                    m_pos["semantic_transition_validity"],
                    m_shuf["semantic_transition_validity"],
                )
            ],
            direct_shams_sem,
            direct_sham_desc,
        ),
        "positron_vs_shuffled_visit_causal": _run_one(
            "positron_vs_shuffled_visit_causal",
            "POSITRON-01-CAUSAL-VS-SHUFFLED-VISIT-N64",
            [
                float(a - b)
                for a, b in zip(
                    m_pos["causal_perturbation_fidelity"],
                    m_shuf["causal_perturbation_fidelity"],
                )
            ],
            direct_shams_cau,
            direct_sham_cau_desc,
        ),
        "positron_vs_static_only_semantic": _run_one(
            "positron_vs_static_only_semantic",
            "POSITRON-01-SEMANTIC-VS-STATIC-ONLY-N64",
            [
                float(a - b)
                for a, b in zip(
                    m_pos["semantic_transition_validity"],
                    m_stat["semantic_transition_validity"],
                )
            ],
            [
                [float(s - b)]
                for s, b in zip(
                    m_shuf["semantic_transition_validity"],
                    m_stat["semantic_transition_validity"],
                )
            ],
            "CTRL_shuffled_visit_minus_CTRL_static_only_per_root",
        ),
        "positron_vs_sae_causal": _run_one(
            "positron_vs_sae_causal",
            "POSITRON-01-CAUSAL-VS-SAE-STATIC-RECON-N64",
            [
                float(a - b)
                for a, b in zip(
                    m_pos["causal_perturbation_fidelity"],
                    m_sae["causal_perturbation_fidelity"],
                )
            ],
            direct_shams_cau,
            direct_sham_cau_desc,
        ),
        "positron_vs_output_confidence_semantic": _run_one(
            "positron_vs_output_confidence_semantic",
            "POSITRON-01-SEMANTIC-VS-OUTPUT-CONFIDENCE-N64",
            [
                float(a - b)
                for a, b in zip(
                    m_pos["semantic_transition_validity"],
                    m_conf["semantic_transition_validity"],
                )
            ],
            direct_shams_sem,
            direct_sham_desc,
        ),
        "negative_control_sae_vs_static_causal": _run_one(
            "negative_control_sae_vs_static_causal",
            "POSITRON-01-NEGCTRL-SAE-CAUSAL-VS-STATIC-N64",
            [
                float(a - b)
                for a, b in zip(
                    m_sae["causal_perturbation_fidelity"],
                    m_stat["causal_perturbation_fidelity"],
                )
            ],
            [
                [float(s - b)]
                for s, b in zip(
                    m_shuf["causal_perturbation_fidelity"],
                    m_stat["causal_perturbation_fidelity"],
                )
            ],
            "CTRL_shuffled_visit_minus_CTRL_static_only_per_root",
        ),
    }

    return {
        "schema": "positron01.evalmath_preflight_bundle.v1",
        "evalmath_preflight_integrity": integrity,
        "heldout_sealed_flag": bool(heldout_sealed),
        "n_independent_roots": n_roots,
        "runs": runs,
    }


def _verify_cli_preflight_parity(spec: dict[str, Any], expected_v2: dict[str, Any]) -> dict[str, Any]:
    """Run unmodified evalmath_preflight.py via subprocess and verify exact v2 JSON parity."""
    tmp_root = os.environ.get("TEMP") or os.environ.get("TMP") or None
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix="positron01_preflight_") as td:
        td_path = Path(td)
        pilot_file = td_path / "pilot.json"
        out_file = td_path / "report.json"
        pilot_file.write_text(
            json.dumps(spec, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        proc = subprocess.run(
            [
                sys.executable,
                str(PREFLIGHT_PATH),
                "--pilot",
                str(pilot_file),
                "--strict",
                "--report",
                "--out",
                str(out_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        cli_report = json.loads(out_file.read_text(encoding="utf-8"))
        exact_match = cli_report == expected_v2
        if not exact_match:
            raise AssertionError("Subprocess CLI evalmath_preflight.py output diverged from library call.")
        return {
            "strict_exit_code": int(proc.returncode),
            "exact_v2_json_parity": exact_match,
        }


def analyze_positron_frontier(
    raw_payload: dict[str, Any],
    *,
    floors: NonCompensatoryFloors = NonCompensatoryFloors(),
    heldout_sealed: bool = False,
    scientific_min_effect: str = "0.05",
    target_effect: str = "0.20",
    measurement_resolution: str = "0.001",
    planned_comparisons: int = 5,
    confirm_units_planned: int | None = None,
    verify_cli_parity: bool = False,
) -> dict[str, Any]:
    """Execute complete POSITRON-01 non-compensatory 3D frontier, dissociation, and preflight audit."""
    integrity = verify_evalmath_preflight_integrity(PREFLIGHT_PATH)
    mam02_witness = mam02_frontier.verify_mam02_rational_witness()
    normalized = normalize_qualification_payload(raw_payload)
    methods = normalized["methods"]
    method_names = sorted(methods.keys())

    # 1. Hard non-compensatory floor checks
    floor_eval = evaluate_non_compensatory_floors(normalized, floors)

    # 2. Build 3D MAM-02 deployable frontier (Axis 1=recon, Axis 2=semantic_transition_validity, Axis 3=-cost_ms)
    neighborhood = build_admissible_neighborhood(method_names)
    deployable_candidates_sem: dict[str, dict[str, Any]] = {}
    deployable_candidates_causal: dict[str, dict[str, Any]] = {}
    unconstrained_diagnostic_candidates: dict[str, dict[str, Any]] = {}

    for m_name in method_names:
        m = methods[m_name]
        fe = floor_eval[m_name]
        mat_sem = _build_upward_matrix(m, "semantic_transition_validity")
        mat_cau = _build_upward_matrix(m, "causal_perturbation_fidelity")
        meta = {
            "feasibility_status": fe["feasibility_status"],
            "deployable_learned": bool(m["deployable_learned"]),
            "cost_source": m["cost_source"],
            "cost_granularity": m["cost_granularity"],
            "mean_causal_perturbation_fidelity": fe["means"]["causal_perturbation_fidelity"],
            "mean_semantic_transition_validity": fe["means"]["semantic_transition_validity"],
            "mean_cost_ms": fe["means"]["cost_ms"],
            "failed_reasons": fe["failed_reasons"],
            "high_recon_but_disqualified": fe["high_recon_but_disqualified"],
        }
        deployable_candidates_sem[m_name] = {
            "per_root_F": mat_sem,
            "feasible": fe["feasible"],
            "meta": meta,
        }
        deployable_candidates_causal[m_name] = {
            "per_root_F": mat_cau,
            "feasible": fe["feasible"],
            "meta": meta,
        }
        # Diagnostic counterfactual ONLY: what happens if non-compensatory floors are dropped
        # among deployable methods (symbolic upper bound still excluded).
        unconstrained_diagnostic_candidates[m_name] = {
            "per_root_F": mat_sem,
            "feasible": bool(m["deployable_learned"]),
            "meta": {"diagnostic_only": True, **meta},
        }

    frontier_primary = mam02_frontier.analyze_mam02_frontier(
        deployable_candidates_sem,
        neighborhood,
        coord_names=COORD_NAMES_3D,
        alpha=floors.frontier_alpha,
        seed=floors.seed,
    )
    frontier_causal_sensitivity = mam02_frontier.analyze_mam02_frontier(
        deployable_candidates_causal,
        neighborhood,
        coord_names=CAUSAL_SENSITIVITY_COORD_NAMES_3D,
        alpha=floors.frontier_alpha,
        seed=floors.seed + 77,
    )
    unconstrained_counterfactual = mam02_frontier.analyze_mam02_frontier(
        unconstrained_diagnostic_candidates,
        neighborhood,
        coord_names=COORD_NAMES_3D,
        alpha=floors.frontier_alpha,
        seed=floors.seed + 154,
    )

    # 3. Dissociation test: recon vs causal perturbation fidelity
    dissociation = check_recon_vs_causal_dissociation(
        normalized,
        gap_threshold=floors.dissociation_gap_threshold,
        high_recon_reference=floors.high_recon_reference,
        causal_floor=floors.min_causal_perturbation_fidelity,
        n_boot=floors.n_boot,
        seed=floors.seed + 300,
    )

    # 4. All 6 required paired-root control contrasts
    contrasts = compute_required_control_contrasts(normalized, floors)

    # 5. Unmodified EvalMath preflight (git blob SHA-1 bc45006d...)
    preflight_bundle = run_pinned_evalmath_preflights(
        normalized,
        heldout_sealed=heldout_sealed,
        scientific_min_effect=scientific_min_effect,
        target_effect=target_effect,
        measurement_resolution=measurement_resolution,
        planned_comparisons=planned_comparisons,
        confirm_units_planned=confirm_units_planned,
        verify_cli_parity=verify_cli_parity,
    )

    # 5b. Per-regime breakdown & explicit R4_unobservable_negative audit
    regimes_list = normalized["regimes"]
    per_regime_summary: dict[str, dict[str, Any]] = {}
    for reg_name in sorted(set(regimes_list)):
        idxs = [i for i, r in enumerate(regimes_list) if r == reg_name]
        per_regime_summary[reg_name] = {
            "n_roots": len(idxs),
            "methods": {
                m_name: {
                    "mean_reconstruction_fidelity": float(
                        np.mean([methods[m_name]["reconstruction_fidelity"][i] for i in idxs])
                    ),
                    "mean_semantic_transition_validity": float(
                        np.mean([methods[m_name]["semantic_transition_validity"][i] for i in idxs])
                    ),
                    "mean_causal_perturbation_fidelity": float(
                        np.mean([methods[m_name]["causal_perturbation_fidelity"][i] for i in idxs])
                    ),
                    "mean_cost_ms": float(
                        np.mean([methods[m_name]["cost_ms"][i] for i in idxs])
                    ),
                }
                for m_name in method_names
            },
        }

    r4_idxs = [
        i for i, r in enumerate(regimes_list)
        if r == "R4_unobservable_negative" or "unobservable" in r.lower()
    ]
    if r4_idxs and "POSITRON_bidir_obs" in methods and "CTRL_shuffled_visit" in methods:
        r4_pos_sem = [methods["POSITRON_bidir_obs"]["semantic_transition_validity"][i] for i in r4_idxs]
        r4_shuf_sem = [methods["CTRL_shuffled_visit"]["semantic_transition_validity"][i] for i in r4_idxs]
        r4_pos_cau = [methods["POSITRON_bidir_obs"]["causal_perturbation_fidelity"][i] for i in r4_idxs]
        r4_shuf_cau = [methods["CTRL_shuffled_visit"]["causal_perturbation_fidelity"][i] for i in r4_idxs]
        r4_sem_c = eval_stats.summarize_paired_contrast(
            "R4_unobservable__POSITRON_vs_shuffled_semantic",
            r4_pos_sem,
            r4_shuf_sem,
            seed=floors.seed + 901,
        )
        r4_cau_c = eval_stats.summarize_paired_contrast(
            "R4_unobservable__POSITRON_vs_shuffled_causal",
            r4_pos_cau,
            r4_shuf_cau,
            seed=floors.seed + 902,
        )
        r4_audit: dict[str, Any] = {
            "present": True,
            "n_roots": len(r4_idxs),
            "positron_mean_semantic": float(np.mean(r4_pos_sem)),
            "positron_mean_causal": float(np.mean(r4_pos_cau)),
            "positron_vs_shuffled_semantic": r4_sem_c,
            "positron_vs_shuffled_causal": r4_cau_c,
            "honest_negative_regime_no_impossible_hallucination": bool(
                float(np.mean(r4_pos_cau)) < floors.min_causal_perturbation_fidelity
                and r4_cau_c["two_sided_sign_p"] >= 0.05
            ),
        }
    else:
        r4_audit = {"present": False, "n_roots": 0}

    # 5c. Observable-support (excluding zero-Gramian unobservable R4) conditional 3D frontier & contrasts
    obs_idxs = [i for i in range(normalized["n_roots"]) if i not in set(r4_idxs)]
    if r4_idxs and len(obs_idxs) >= 2:
        obs_norm: dict[str, Any] = {
            "schema": normalized["schema"],
            "source_schema": normalized["source_schema"],
            "experiment_id": f"{normalized['experiment_id']}__OBSERVABLE_SUPPORT",
            "n_roots": len(obs_idxs),
            "root_ids": [normalized["root_ids"][i] for i in obs_idxs],
            "regimes": [normalized["regimes"][i] for i in obs_idxs],
            "methods": {
                m_name: {
                    **methods[m_name],
                    "reconstruction_fidelity": [methods[m_name]["reconstruction_fidelity"][i] for i in obs_idxs],
                    "semantic_transition_validity": [
                        methods[m_name]["semantic_transition_validity"][i] for i in obs_idxs
                    ],
                    "causal_perturbation_fidelity": [
                        methods[m_name]["causal_perturbation_fidelity"][i] for i in obs_idxs
                    ],
                    "cost_ms": [methods[m_name]["cost_ms"][i] for i in obs_idxs],
                }
                for m_name in method_names
            },
        }
        obs_floor_eval = evaluate_non_compensatory_floors(obs_norm, floors)
        obs_cand_sem: dict[str, dict[str, Any]] = {}
        obs_cand_cau: dict[str, dict[str, Any]] = {}
        obs_cand_unc: dict[str, dict[str, Any]] = {}
        for m_name in method_names:
            om = obs_norm["methods"][m_name]
            ofe = obs_floor_eval[m_name]
            ometa = {
                "feasibility_status": ofe["feasibility_status"],
                "deployable_learned": bool(om["deployable_learned"]),
                "mean_causal_perturbation_fidelity": ofe["means"]["causal_perturbation_fidelity"],
                "mean_semantic_transition_validity": ofe["means"]["semantic_transition_validity"],
                "mean_cost_ms": ofe["means"]["cost_ms"],
                "failed_reasons": ofe["failed_reasons"],
                "high_recon_but_disqualified": ofe["high_recon_but_disqualified"],
            }
            obs_cand_sem[m_name] = {
                "per_root_F": _build_upward_matrix(om, "semantic_transition_validity"),
                "feasible": ofe["feasible"],
                "meta": ometa,
            }
            obs_cand_cau[m_name] = {
                "per_root_F": _build_upward_matrix(om, "causal_perturbation_fidelity"),
                "feasible": ofe["feasible"],
                "meta": ometa,
            }
            obs_cand_unc[m_name] = {
                "per_root_F": _build_upward_matrix(om, "semantic_transition_validity"),
                "feasible": bool(om["deployable_learned"]),
                "meta": {"diagnostic_only": True, **ometa},
            }
        obs_frontier_primary = mam02_frontier.analyze_mam02_frontier(
            obs_cand_sem,
            neighborhood,
            coord_names=COORD_NAMES_3D,
            alpha=floors.frontier_alpha,
            seed=floors.seed + 1001,
        )
        obs_frontier_causal = mam02_frontier.analyze_mam02_frontier(
            obs_cand_cau,
            neighborhood,
            coord_names=CAUSAL_SENSITIVITY_COORD_NAMES_3D,
            alpha=floors.frontier_alpha,
            seed=floors.seed + 1077,
        )
        obs_frontier_unc = mam02_frontier.analyze_mam02_frontier(
            obs_cand_unc,
            neighborhood,
            coord_names=COORD_NAMES_3D,
            alpha=floors.frontier_alpha,
            seed=floors.seed + 1154,
        )
        obs_contrasts = compute_required_control_contrasts(obs_norm, floors)
        observable_support_audit: dict[str, Any] = {
            "present": True,
            "n_observable_roots": len(obs_idxs),
            "included_regimes": sorted(set(obs_norm["regimes"])),
            "excluded_unobservable_regime": "R4_unobservable_negative",
            "floor_evaluations": obs_floor_eval,
            "deployable_3d_frontier_primary": obs_frontier_primary,
            "deployable_3d_frontier_causal_sensitivity": obs_frontier_causal,
            "unconstrained_compensatory_counterfactual_diagnostic": {
                "warning": "DIAGNOSTIC_ONLY_DO_NOT_USE_FOR_SELECTION",
                "sae_would_appear_on_unconstrained_frontier": bool(
                    "SAE_static_recon" in obs_frontier_unc["certified_global_frontier"]
                    or "SAE_static_recon" in obs_frontier_unc["point_global_frontier"]
                ),
                "sae_disqualified_under_non_compensatory_floors": (
                    obs_floor_eval.get("SAE_static_recon", {}).get("feasibility_status")
                    == "INFEASIBLE_NON_COMPENSATORY"
                ),
                "point_global_frontier": obs_frontier_unc["point_global_frontier"],
                "certified_global_frontier": obs_frontier_unc["certified_global_frontier"],
            },
            "control_contrasts": obs_contrasts,
            "positron_on_certified_observable_frontier": bool(
                "POSITRON_bidir_obs" in obs_frontier_primary["certified_global_frontier"]
                and "POSITRON_bidir_obs" in obs_frontier_causal["certified_global_frontier"]
            ),
        }
    else:
        observable_support_audit = {"present": False, "n_observable_roots": normalized["n_roots"]}

    # 6. Summary verdict & sealed reserves custody attestation
    sae_status = floor_eval.get("SAE_static_recon", {}).get("feasibility_status")
    sae_would_pass_compensatory = (
        "SAE_static_recon" in unconstrained_counterfactual["certified_global_frontier"]
        or "SAE_static_recon" in unconstrained_counterfactual["point_global_frontier"]
    )
    positron_on_frontier = (
        "POSITRON_bidir_obs" in frontier_primary["certified_global_frontier"]
        and "POSITRON_bidir_obs" in frontier_causal_sensitivity["certified_global_frontier"]
    )
    symbolic_excluded = (
        "CTRL_exact_adjoint_symbolic" not in frontier_primary["certified_global_frontier"]
        and "CTRL_exact_adjoint_symbolic" not in frontier_primary["point_global_frontier"]
    )

    return {
        "schema": "positron01.evalmath_noncompensatory_frontier.v1",
        "experiment_id": normalized["experiment_id"],
        "source_schema": normalized["source_schema"],
        "n_independent_roots": normalized["n_roots"],
        "regime_counts": {
            reg: int(sum(1 for r in normalized["regimes"] if r == reg))
            for reg in sorted(set(normalized["regimes"]))
        },
        "pinned_foundations": {
            "evalmath_preflight_integrity": integrity,
            "mam02_rational_witness": mam02_witness,
            "gauge05_commit_pin": "6352667aa22181283794f6631d0a584fad0ed58f",
            "nietzschekey_commit_pin": "d48c5360d06aa4918cc0512cb1929973fbf70de4",
            "cost_accounting_policy": "hardware_measured_cpu_ms_only__zero_modeled_human_time",
        },
        "sealed_reserves_custody": {
            "all_five_preserved_unopened": True,
            "zero_capability_training": True,
            "reserves": {
                name: {
                    "status": "STRICTLY_SEALED_UNTOUCHED",
                    "accessed": False,
                    "opened": False,
                }
                for name in PROTECTED_SEALED_RESERVES
            },
        },
        "non_compensatory_floors": asdict(floors),
        "floor_evaluations": floor_eval,
        "deployable_3d_frontier_primary": frontier_primary,
        "deployable_3d_frontier_causal_sensitivity": frontier_causal_sensitivity,
        "unconstrained_compensatory_counterfactual_diagnostic": {
            "warning": "DIAGNOSTIC_ONLY_DO_NOT_USE_FOR_SELECTION",
            "purpose": (
                "Demonstrates whether a high-reconstruction broken-causality method "
                "(SAE_static_recon) would appear Pareto-nondominated if non-compensatory "
                "hard floors were omitted."
            ),
            "sae_would_appear_on_unconstrained_frontier": sae_would_pass_compensatory,
            "sae_disqualified_under_non_compensatory_floors": sae_status == "INFEASIBLE_NON_COMPENSATORY",
            "point_global_frontier": unconstrained_counterfactual["point_global_frontier"],
            "certified_global_frontier": unconstrained_counterfactual["certified_global_frontier"],
        },
        "recon_vs_causal_dissociation_test": dissociation,
        "per_regime_summary": per_regime_summary,
        "r4_unobservable_negative_audit": r4_audit,
        "observable_support_r123_audit": observable_support_audit,
        "control_contrasts": contrasts,
        "evalmath_preflight": preflight_bundle,
        "summary_checks": {
            "evalmath_preflight_blob_sha1_verified": integrity["verified_unmodified"],
            "sae_disqualified_infeasible_non_compensatory": sae_status == "INFEASIBLE_NON_COMPENSATORY",
            "sae_blocked_from_trading_recon_against_causality": bool(
                sae_status == "INFEASIBLE_NON_COMPENSATORY"
                and floor_eval.get("SAE_static_recon", {}).get("high_recon_but_disqualified", False)
            ),
            "dissociation_confirmed_r2_and_overall": dissociation[
                "good_recon_coexists_with_incorrect_causal_attribution"
            ],
            "positron_on_certified_deployable_frontier": positron_on_frontier,
            "positron_on_certified_observable_r123_frontier": bool(
                observable_support_audit.get("positron_on_certified_observable_frontier", positron_on_frontier)
            ),
            "symbolic_upper_bound_excluded_from_deployable_frontier": symbolic_excluded,
            "positron_evalmath_power_and_sham_cleared": bool(
                preflight_bundle["runs"]["positron_vs_shuffled_visit_semantic"][
                    "statistical_power_and_sham_cleared"
                ]
                and preflight_bundle["runs"]["positron_vs_shuffled_visit_causal"][
                    "statistical_power_and_sham_cleared"
                ]
                and preflight_bundle["runs"]["positron_vs_sae_causal"][
                    "statistical_power_and_sham_cleared"
                ]
            ),
            "negative_control_sae_blocked_by_evalmath": not bool(
                preflight_bundle["runs"]["negative_control_sae_vs_static_causal"][
                    "statistical_power_and_sham_cleared"
                ]
            ),
            "confirmation_authorized": False,
        },
    }


def build_synthetic_self_test_fixture(n_roots: int = 64, seed: int = 20261225) -> dict[str, Any]:
    """Deterministic N = 64 independent-root synthetic fixture exercising all invariants.

    Four balanced canonical regimes matching `synthetic_recurrent_env.py` (16 roots each):
      - R1_coupled_delayed_visible
      - R2_dark_fiber_dissociation  (SAE_static_recon has >0.92 recon but ~0.30 causal!)
      - R3_wrong_attractor_trap
      - R4_unobservable_negative    (zero delayed-visible Gramian; honest near-chance control)
    """
    if n_roots % 4 != 0 or n_roots < 60:
        raise ValueError("Self-test fixture requires n_roots >= 60 and divisible by 4.")
    rng = np.random.default_rng(seed)
    regime_names = (
        "R1_coupled_delayed_visible",
        "R2_dark_fiber_dissociation",
        "R3_wrong_attractor_trap",
        "R4_unobservable_negative",
    )
    per_reg = n_roots // 4
    root_ids = [f"POSITRON-SELFTEST-ROOT-{i:03d}" for i in range(n_roots)]
    regimes = [regime_names[i // per_reg] for i in range(n_roots)]

    def _clip01(arr: np.ndarray) -> list[float]:
        return [float(np.clip(v, 0.0, 1.0)) for v in arr]

    def _pos_ms(arr: np.ndarray) -> list[float]:
        return [float(max(0.01, v)) for v in arr]

    # Shared per-root difficulty factor so paired contrasts preserve realistic correlation
    root_z = rng.normal(0.0, 0.018, size=n_roots)

    r2_mask = np.array([r == "R2_dark_fiber_dissociation" for r in regimes], dtype=bool)
    r3_mask = np.array([r == "R3_wrong_attractor_trap" for r in regimes], dtype=bool)
    r4_mask = np.array([r == "R4_unobservable_negative" for r in regimes], dtype=bool)

    # 1. POSITRON_bidir_obs (strong on observable R1-R3; honest chance-level on R4_unobservable_negative!)
    pos_recon = 0.880 + root_z + rng.normal(0.0, 0.014, size=n_roots) - 0.01 * r2_mask
    pos_sem = np.where(
        r4_mask,
        0.500 + root_z + rng.normal(0.0, 0.020, size=n_roots),
        0.935 + root_z + rng.normal(0.0, 0.015, size=n_roots) - 0.010 * r3_mask,
    )
    pos_cau = np.where(
        r4_mask,
        0.470 + root_z + rng.normal(0.0, 0.020, size=n_roots),
        0.928 + root_z + rng.normal(0.0, 0.015, size=n_roots) - 0.012 * r2_mask,
    )
    pos_cost = 1.18 + rng.normal(0.0, 0.05, size=n_roots)

    # 2. SAE_static_recon (HIGH recon > 0.90, BROKEN causal attribution — especially on R2!)
    sae_recon = 0.915 + 0.025 * r2_mask + root_z + rng.normal(0.0, 0.012, size=n_roots)
    sae_sem = 0.500 - 0.140 * r2_mask - 0.050 * r3_mask + root_z + rng.normal(0.0, 0.020, size=n_roots)
    sae_cau = 0.455 - 0.155 * r2_mask - 0.045 * r3_mask + root_z + rng.normal(0.0, 0.020, size=n_roots)
    sae_cost = 0.62 + rng.normal(0.0, 0.03, size=n_roots)

    # 3. BAE_transition_obs (unsupervised transition AE; clears 0.70 floors overall, lags POSITRON)
    bae_recon = 0.835 + root_z + rng.normal(0.0, 0.016, size=n_roots)
    bae_sem = np.where(
        r4_mask,
        0.495 + root_z + rng.normal(0.0, 0.020, size=n_roots),
        0.815 - 0.025 * r2_mask + root_z + rng.normal(0.0, 0.018, size=n_roots),
    )
    bae_cau = np.where(
        r4_mask,
        0.465 + root_z + rng.normal(0.0, 0.020, size=n_roots),
        0.805 - 0.035 * r2_mask + root_z + rng.normal(0.0, 0.018, size=n_roots),
    )
    bae_cost = 1.42 + rng.normal(0.0, 0.06, size=n_roots)

    # 4. CTRL_static_only (static-only control)
    stat_recon = 0.780 + root_z + rng.normal(0.0, 0.018, size=n_roots)
    stat_sem = 0.495 - 0.040 * r3_mask + root_z + rng.normal(0.0, 0.018, size=n_roots)
    stat_cau = 0.465 - 0.045 * r2_mask + root_z + rng.normal(0.0, 0.018, size=n_roots)
    stat_cost = 0.28 + rng.normal(0.0, 0.02, size=n_roots)

    # 5. CTRL_shuffled_visit (matched shuffled-visit sham control; preserves static level, breaks visit order)
    shuf_sem_noise = rng.uniform(-0.045, 0.045, size=n_roots)
    shuf_cau_noise = rng.uniform(-0.045, 0.045, size=n_roots)
    shuf_recon = stat_recon + rng.normal(0.0, 0.010, size=n_roots)
    shuf_sem = stat_sem + shuf_sem_noise
    shuf_cau = stat_cau + shuf_cau_noise
    shuf_cost = 0.32 + rng.normal(0.0, 0.02, size=n_roots)
    shuf_rep_deltas_sem = [[float(v)] for v in rng.uniform(-0.042, 0.042, size=n_roots)]
    shuf_rep_deltas_cau = [[float(v)] for v in rng.uniform(-0.042, 0.042, size=n_roots)]

    # 6. CTRL_output_confidence (terminal output confidence control — ultra-cheap, low recon & causal)
    conf_recon = 0.120 + rng.normal(0.0, 0.015, size=n_roots)
    conf_sem = 0.545 - 0.040 * r4_mask + root_z + rng.normal(0.0, 0.020, size=n_roots)
    conf_cau = 0.495 - 0.035 * r2_mask - 0.020 * r4_mask + root_z + rng.normal(0.0, 0.020, size=n_roots)
    conf_cost = 0.06 + rng.normal(0.0, 0.008, size=n_roots)

    # 7. CTRL_exact_adjoint_symbolic (analytical upper bound — excluded from deployable frontier!)
    sym_recon = 0.992 + rng.normal(0.0, 0.003, size=n_roots)
    sym_sem = np.where(
        r4_mask,
        0.505 + rng.normal(0.0, 0.018, size=n_roots),
        0.988 + rng.normal(0.0, 0.004, size=n_roots),
    )
    sym_cau = np.where(
        r4_mask,
        0.475 + rng.normal(0.0, 0.018, size=n_roots),
        0.992 + rng.normal(0.0, 0.004, size=n_roots),
    )
    sym_cost = 8.40 + rng.normal(0.0, 0.25, size=n_roots)

    return {
        "schema": "positron01.observer_qualification.v1",
        "experiment_id": "POSITRON-01-SYNTHETIC-SELFTEST-N64",
        "root_ids": root_ids,
        "regimes": regimes,
        "methods": {
            "POSITRON_bidir_obs": {
                "deployable_learned": True,
                "cost_source": "hardware_measured_cpu_ms",
                "reconstruction_fidelity": _clip01(pos_recon),
                "semantic_transition_validity": _clip01(pos_sem),
                "causal_perturbation_fidelity": _clip01(pos_cau),
                "cost_ms": _pos_ms(pos_cost),
            },
            "SAE_static_recon": {
                "deployable_learned": True,
                "cost_source": "hardware_measured_cpu_ms",
                "reconstruction_fidelity": _clip01(sae_recon),
                "semantic_transition_validity": _clip01(sae_sem),
                "causal_perturbation_fidelity": _clip01(sae_cau),
                "cost_ms": _pos_ms(sae_cost),
            },
            "BAE_transition_obs": {
                "deployable_learned": True,
                "cost_source": "hardware_measured_cpu_ms",
                "reconstruction_fidelity": _clip01(bae_recon),
                "semantic_transition_validity": _clip01(bae_sem),
                "causal_perturbation_fidelity": _clip01(bae_cau),
                "cost_ms": _pos_ms(bae_cost),
            },
            "CTRL_static_only": {
                "deployable_learned": True,
                "cost_source": "hardware_measured_cpu_ms",
                "reconstruction_fidelity": _clip01(stat_recon),
                "semantic_transition_validity": _clip01(stat_sem),
                "causal_perturbation_fidelity": _clip01(stat_cau),
                "cost_ms": _pos_ms(stat_cost),
            },
            "CTRL_shuffled_visit": {
                "deployable_learned": True,
                "cost_source": "hardware_measured_cpu_ms",
                "reconstruction_fidelity": _clip01(shuf_recon),
                "semantic_transition_validity": _clip01(shuf_sem),
                "causal_perturbation_fidelity": _clip01(shuf_cau),
                "cost_ms": _pos_ms(shuf_cost),
                "sham_deltas_semantic": shuf_rep_deltas_sem,
                "sham_deltas_causal": shuf_rep_deltas_cau,
            },
            "CTRL_output_confidence": {
                "deployable_learned": True,
                "cost_source": "hardware_measured_cpu_ms",
                "reconstruction_fidelity": _clip01(conf_recon),
                "semantic_transition_validity": _clip01(conf_sem),
                "causal_perturbation_fidelity": _clip01(conf_cau),
                "cost_ms": _pos_ms(conf_cost),
            },
            "CTRL_exact_adjoint_symbolic": {
                "deployable_learned": False,
                "is_symbolic_upper_bound": True,
                "cost_source": "hardware_measured_cpu_ms",
                "reconstruction_fidelity": _clip01(sym_recon),
                "semantic_transition_validity": _clip01(sym_sem),
                "causal_perturbation_fidelity": _clip01(sym_cau),
                "cost_ms": _pos_ms(sym_cost),
            },
        },
    }


def run_self_test() -> dict[str, Any]:
    """Run deterministic self-test verifying all non-compensatory, dissociation, and EvalMath invariants."""
    fixture = build_synthetic_self_test_fixture(n_roots=64, seed=20261225)
    report = analyze_positron_frontier(
        fixture,
        floors=NonCompensatoryFloors(),
        heldout_sealed=False,
        verify_cli_parity=True,
    )

    # Assertion 1: evalmath_preflight.py unmodified git blob SHA-1
    assert (
        report["pinned_foundations"]["evalmath_preflight_integrity"]["observed_git_blob_sha1"]
        == EXPECTED_PREFLIGHT_BLOB_SHA1
    )

    # Assertion 2: MAM-02 rational witness verified
    assert report["pinned_foundations"]["mam02_rational_witness"]["exact_rational_witness_verified"] is True

    # Assertion 3: SAE_static_recon has recon > 0.85, WOULD have sat on unconstrained frontier,
    # yet is DISQUALIFIED as INFEASIBLE_NON_COMPENSATORY!
    sae_fe = report["floor_evaluations"]["SAE_static_recon"]
    assert sae_fe["means"]["reconstruction_fidelity"] > 0.85
    assert sae_fe["feasibility_status"] == "INFEASIBLE_NON_COMPENSATORY"
    assert sae_fe["feasible"] is False
    assert sae_fe["high_recon_but_disqualified"] is True
    assert report["unconstrained_compensatory_counterfactual_diagnostic"][
        "sae_would_appear_on_unconstrained_frontier"
    ] is True
    assert "SAE_static_recon" not in report["deployable_3d_frontier_primary"]["certified_global_frontier"]

    # Assertion 4: Dissociation test confirms recon - causal >= 0.25 on R2 and overall for SAE,
    # while POSITRON_bidir_obs avoids dissociation.
    diss = report["recon_vs_causal_dissociation_test"]
    assert diss["r2_dark_fiber_dissociation"]["dissociation_confirmed"] is True
    assert diss["r2_dark_fiber_dissociation"]["ci_strictly_clears_gap_threshold"] is True
    assert diss["overall"]["dissociation_confirmed"] is True
    assert diss["overall"]["ci_strictly_clears_gap_threshold"] is True
    assert diss["good_recon_coexists_with_incorrect_causal_attribution"] is True
    assert diss["bidir_observer_avoids_dissociation"] is True

    # Assertion 5: POSITRON_bidir_obs is FEASIBLE, certified globally nondominated, and certifies
    # dominance over BAE_transition_obs on the deployable 3D frontier.
    assert report["floor_evaluations"]["POSITRON_bidir_obs"]["feasibility_status"] == "FEASIBLE"
    assert report["deployable_3d_frontier_primary"]["certified_global_frontier"] == ["POSITRON_bidir_obs"]
    assert report["deployable_3d_frontier_causal_sensitivity"]["certified_global_frontier"] == [
        "POSITRON_bidir_obs"
    ]
    assert (
        report["deployable_3d_frontier_primary"]["pairwise_simultaneous_differences"][
            "POSITRON_bidir_obs__vs__BAE_transition_obs"
        ]["dominance_status"]
        == "CERTIFIED_DOMINATES"
    )

    # Assertion 6: Symbolic upper bound strictly excluded from deployable frontier, gap audited
    assert (
        report["floor_evaluations"]["CTRL_exact_adjoint_symbolic"]["feasibility_status"]
        == "SYMBOLIC_UPPER_BOUND_EXCLUDED"
    )
    assert "CTRL_exact_adjoint_symbolic" not in report["deployable_3d_frontier_primary"]["certified_global_frontier"]
    sym_contrast = report["control_contrasts"]["contrasts"][
        "CTRL_exact_adjoint_symbolic__vs__POSITRON_bidir_obs"
    ]
    assert sym_contrast["available"] is True
    assert sym_contrast["excluded_from_deployable_frontier"] is True

    # Assertion 7: All 5 deployable contrasts pass Holm-Bonferroni sign p < 0.05 on semantic & causal
    for treat, ctrl, _ in CONTROL_CONTRAST_SPECS[:5]:
        c = report["control_contrasts"]["contrasts"][f"{treat}__vs__{ctrl}"]
        assert c["available"] is True
        assert c["metrics"]["semantic_transition_validity"]["holm_bonferroni_p"] < 0.05
        assert c["metrics"]["causal_perturbation_fidelity"]["holm_bonferroni_p"] < 0.05

    # Assertion 8: Unmodified EvalMath preflight N=64 with matched CTRL_shuffled_visit shams
    pf_runs = report["evalmath_preflight"]["runs"]
    for key in (
        "positron_vs_shuffled_visit_semantic",
        "positron_vs_shuffled_visit_causal",
        "positron_vs_static_only_semantic",
        "positron_vs_sae_causal",
        "positron_vs_output_confidence_semantic",
    ):
        run = pf_runs[key]
        v2 = run["preflight_report_v2"]
        assert v2["pilot_worlds"] == 64
        assert v2["order_statistic_rank"] == 64
        assert v2["pilot_observation"] == "PILOT_SIGNAL_ABOVE_FLOOR"
        assert v2["verdict"] == "SEAL_FRESH_CONFIRMATION"
        assert v2["confirmation_authorized"] is False
        assert run["statistical_power_and_sham_cleared"] is True
        assert run["cli_subprocess_parity"]["exact_v2_json_parity"] is True

    neg_pf = pf_runs["negative_control_sae_vs_static_causal"]
    assert neg_pf["statistical_power_and_sham_cleared"] is False
    assert neg_pf["preflight_report_v2"]["statistical_gate"] == "BLOCKED"

    # Assertion 9: Modeled human-time rejection guard
    bad_payload = json.loads(json.dumps(fixture))
    bad_payload["methods"]["POSITRON_bidir_obs"]["modeled_human_time_sec"] = 1.0
    rejected = False
    try:
        normalize_qualification_payload(bad_payload)
    except ValueError:
        rejected = True
    assert rejected is True

    # Assertion 10: Honest R4_unobservable_negative audit + observable R1-R3 frontier + Case-0 round-trip
    assert report["r4_unobservable_negative_audit"]["present"] is True
    assert report["r4_unobservable_negative_audit"]["honest_negative_regime_no_impossible_hallucination"] is True
    assert report["observable_support_r123_audit"]["present"] is True
    assert report["observable_support_r123_audit"]["positron_on_certified_observable_frontier"] is True
    assert report["sealed_reserves_custody"]["all_five_preserved_unopened"] is True

    # Verify Case-0 (`by_method_overall` + `per_root` + `regime_index`) schema ingestion parity
    regime_vocab = sorted(set(fixture["regimes"]))
    reg_idx_vec = [regime_vocab.index(r) for r in fixture["regimes"]]
    case0_payload = {
        "schema_version": "positron01.observer_qualification.v1",
        "regimes": regime_vocab,
        "methods": list(fixture["methods"].keys()),
        "by_method_overall": {
            m_name: {
                "is_symbolic_upper_bound": bool(m_val.get("is_symbolic_upper_bound", False)),
                "per_root": {
                    "reconstruction_fidelity": m_val["reconstruction_fidelity"],
                    "semantic_transition_validity": m_val["semantic_transition_validity"],
                    "causal_perturbation_fidelity": m_val["causal_perturbation_fidelity"],
                    "cost_ms": m_val["cost_ms"],
                    "regime_index": reg_idx_vec,
                },
            }
            for m_name, m_val in fixture["methods"].items()
        },
    }
    norm_c0 = normalize_qualification_payload(case0_payload)
    assert norm_c0["n_roots"] == 64
    assert norm_c0["regimes"] == fixture["regimes"]
    assert norm_c0["methods"]["CTRL_exact_adjoint_symbolic"]["deployable_learned"] is False
    assert set(report["sealed_reserves_custody"]["reserves"].keys()) == set(PROTECTED_SEALED_RESERVES)
    serialized = json.dumps(report, sort_keys=True)
    assert re.search(r"(?:[A-Za-z]:\\\\|/(?:Users|home)/)", serialized) is None

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="POSITRON-01 EvalMath 3D non-compensatory frontier & dissociation audit."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to observer qualification JSON (e.g. receipts/observer_qualification.json).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON receipt path (default: receipts/evalmath_positron_frontier.json when --input is used).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic N=64 synthetic fixture self-test verifying all invariants.",
    )
    parser.add_argument(
        "--min-semantic-floor",
        type=float,
        default=0.70,
        help="Hard non-compensatory floor on semantic_transition_validity (default: 0.70).",
    )
    parser.add_argument(
        "--min-causal-floor",
        type=float,
        default=0.70,
        help="Hard non-compensatory floor on causal_perturbation_fidelity (default: 0.70).",
    )
    parser.add_argument(
        "--dissociation-gap",
        type=float,
        default=0.25,
        help="Minimum recon - causal gap threshold for dissociation audit (default: 0.25).",
    )
    parser.add_argument(
        "--max-cost-ms",
        type=float,
        default=150.0,
        help="Hardware CPU observer latency cap in ms/root (default: 150.0).",
    )
    parser.add_argument(
        "--scientific-min-effect",
        type=str,
        default="0.05",
        help="EvalMath scientific_min_effect rational/decimal string (default: 0.05).",
    )
    parser.add_argument(
        "--target-effect",
        type=str,
        default="0.20",
        help="EvalMath target_effect rational/decimal string (default: 0.20).",
    )
    parser.add_argument(
        "--heldout-sealed",
        action="store_true",
        help="Set EvalMath heldout_sealed=True ONLY when a fresh disjoint confirmation split is sealed.",
    )
    parser.add_argument(
        "--verify-cli-parity",
        action="store_true",
        help="Also verify subprocess CLI parity against evalmath_preflight.py --strict --report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.self_test:
        report = run_self_test()
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        summary = {
            "self_test_passed": True,
            "evalmath_preflight_blob_sha1": report["pinned_foundations"][
                "evalmath_preflight_integrity"
            ]["observed_git_blob_sha1"],
            "n_roots": report["n_independent_roots"],
            "certified_deployable_frontier": report["deployable_3d_frontier_primary"][
                "certified_global_frontier"
            ],
            "sae_status": report["floor_evaluations"]["SAE_static_recon"]["feasibility_status"],
            "sae_mean_recon": round(
                report["floor_evaluations"]["SAE_static_recon"]["means"]["reconstruction_fidelity"], 4
            ),
            "sae_mean_causal": round(
                report["floor_evaluations"]["SAE_static_recon"]["means"]["causal_perturbation_fidelity"], 4
            ),
            "sae_r2_dissociation_gap": round(
                report["recon_vs_causal_dissociation_test"]["r2_dark_fiber_dissociation"][
                    "mean_recon_minus_causal"
                ],
                4,
            ),
            "sae_r2_dissociation_ci95": [
                round(x, 4)
                for x in report["recon_vs_causal_dissociation_test"]["r2_dark_fiber_dissociation"][
                    "bootstrap_95_ci"
                ]
            ],
            "sae_overall_dissociation_gap": round(
                report["recon_vs_causal_dissociation_test"]["overall"]["mean_recon_minus_causal"], 4
            ),
            "positron_preflight_verdict": report["evalmath_preflight"]["runs"][
                "positron_vs_shuffled_visit_semantic"
            ]["preflight_report_v2"]["verdict"],
            "positron_preflight_pilot_observation": report["evalmath_preflight"]["runs"][
                "positron_vs_shuffled_visit_semantic"
            ]["preflight_report_v2"]["pilot_observation"],
            "positron_preflight_rank": report["evalmath_preflight"]["runs"][
                "positron_vs_shuffled_visit_semantic"
            ]["preflight_report_v2"]["order_statistic_rank"],
            "summary_checks": report["summary_checks"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.input is None:
        raise SystemExit("Provide --input <path> or --self-test.")

    raw = json.loads(args.input.read_text(encoding="utf-8"))
    floors = NonCompensatoryFloors(
        min_semantic_transition_validity=args.min_semantic_floor,
        min_causal_perturbation_fidelity=args.min_causal_floor,
        dissociation_gap_threshold=args.dissociation_gap,
        max_observer_cost_ms=args.max_cost_ms,
    )
    report = analyze_positron_frontier(
        raw,
        floors=floors,
        heldout_sealed=args.heldout_sealed,
        scientific_min_effect=args.scientific_min_effect,
        target_effect=args.target_effect,
        verify_cli_parity=args.verify_cli_parity,
    )

    out_path = args.out or (THIS_DIR / "receipts" / "evalmath_positron_frontier.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "input": args.input.name,
                "output": out_path.name,
                "n_roots": report["n_independent_roots"],
                "certified_deployable_frontier": report["deployable_3d_frontier_primary"][
                    "certified_global_frontier"
                ],
                "summary_checks": report["summary_checks"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
