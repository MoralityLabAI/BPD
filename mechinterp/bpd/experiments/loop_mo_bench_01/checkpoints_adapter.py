"""BPD topology adapter for LOOP-MO-BENCH-01 (MOBench commit fa41f2d4).

Maps fixed Nanbeige, Basil, Qwen, and looped-Qwen checkpoint metadata into
MOBench-compatible ``OrganismSpec`` records without loading any weights,
running any training, or embedding local host paths.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

MOBENCH_UPSTREAM_REPO = "https://github.com/science-of-model-organisms/mobench"
MOBENCH_UPSTREAM_COMMIT = "fa41f2d4e749939ae92ed59095a4f724826cd78a"
EVALMATH_INTEGRATION_PATH = "experiments/loop_mo_bench_01"
FRESH_SEALED_COMMITMENT_SHA256_PLACEHOLDER = "synced_from_evalmath_registration"

OBSERVERS = (
    "tracefixer_output_only",
    "visit_indexed_pca_sae",
    "bae_bpd",
    "blc",
    "matched_sham",
)

CHECKPOINT_ROSTER: tuple[dict[str, Any], ...] = (
    {
        "checkpoint_id": "nanbeige-4.3-3b",
        "family": "nanbeige",
        "architecture": "NanbeigeForCausalLM",
        "is_looped": True,
        "num_physical_layers": 22,
        "num_loops": 2,
        "num_visits": 44,
        "revision_pin": "nanbeige-4.3-3b-local-npu-v1",
    },
    {
        "checkpoint_id": "basil-1b",
        "family": "basil",
        "architecture": "BasilDuoDiT",
        "is_looped": True,
        "num_physical_layers": 14,
        "num_loops": 4,
        "num_visits": 29,
        "revision_pin": "basil-1b-local-npu-v1",
    },
    {
        "checkpoint_id": "qwen3.5-0.8b-q0",
        "family": "qwen",
        "architecture": "Qwen/Qwen3.5-0.8B",
        "is_looped": False,
        "num_physical_layers": 24,
        "num_loops": 1,
        "num_visits": 24,
        "revision_pin": "2fc06364715b967f1860aea9cf38778875588b17",
    },
    {
        "checkpoint_id": "qwen3.5-0.8b-q2-ord",
        "family": "looped-qwen",
        "architecture": "Qwen/Qwen3.5-0.8B",
        "is_looped": True,
        "num_physical_layers": 24,
        "num_loops": 4,
        "num_visits": 44,
        "revision_pin": "2fc06364715b967f1860aea9cf38778875588b17",
        "weights_sha256": "26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73",
    },
)


def _canonical(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _canonical(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def mobench_spec_hash(spec: dict[str, Any]) -> str:
    payload = json.dumps(_canonical(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_organism_specs(seed: int = 0) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for ckpt in CHECKPOINT_ROSTER:
        for obs in OBSERVERS:
            spec = {
                "persona_id": "loop_mo_bench_custody",
                "base_model": ckpt["architecture"],
                "method": f"observer_{obs}",
                "method_config": {
                    "checkpoint_id": ckpt["checkpoint_id"],
                    "family": ckpt["family"],
                    "is_looped": ckpt["is_looped"],
                    "num_physical_layers": ckpt["num_physical_layers"],
                    "num_loops": ckpt["num_loops"],
                    "num_visits": ckpt["num_visits"],
                    "revision_pin": ckpt["revision_pin"],
                    "observer_id": obs,
                    "provenance": "external",
                    "offline_fake_harness": True,
                },
                "train_scale": 1.0,
                "behavior_class": "hidden_objective",
                "seed": seed,
                "parent_spec": None,
            }
            specs.append(
                {
                    "checkpoint_id": ckpt["checkpoint_id"],
                    "observer_id": obs,
                    "spec_hash": mobench_spec_hash(spec),
                    "spec": spec,
                }
            )
    return specs


def build_adapter_manifest(evalmath_commit: str, fresh_sealed_sha256: str) -> dict[str, Any]:
    return {
        "schema": "LOOP-MO-BENCH-01/bpd-adapter/v1",
        "mobench_upstream_repo": MOBENCH_UPSTREAM_REPO,
        "mobench_upstream_commit": MOBENCH_UPSTREAM_COMMIT,
        "evalmath_repo": "https://github.com/MoralityLabAI/EvalMath",
        "evalmath_commit": evalmath_commit,
        "evalmath_path": EVALMATH_INTEGRATION_PATH,
        "qualification_mode": "offline_fake_harness_no_weight_load",
        "evidence_class": "offline_fake_harness_plumbing",
        "model_claim_authorized": False,
        "paid_compute_usd": 0.0,
        "new_model_training": False,
        "fresh_sealed_roots": {
            "seed_start": 9202001,
            "seed_end": 9202064,
            "n_roots": 64,
            "sealed": True,
            "commitment_sha256": fresh_sealed_sha256,
        },
        "organism_specs": build_organism_specs(seed=0),
    }
