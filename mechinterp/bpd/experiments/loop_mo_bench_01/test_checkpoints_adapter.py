"""Tests for the BPD LOOP-MO-BENCH-01 MOBench topology adapter."""

from __future__ import annotations

import json
from pathlib import Path

from mechinterp.bpd.experiments.loop_mo_bench_01.checkpoints_adapter import (
    CHECKPOINT_ROSTER,
    MOBENCH_UPSTREAM_COMMIT,
    OBSERVERS,
    build_organism_specs,
)

HERE = Path(__file__).resolve().parent


def test_roster_and_visit_counts() -> None:
    by_id = {c["checkpoint_id"]: c for c in CHECKPOINT_ROSTER}
    assert set(by_id.keys()) == {
        "nanbeige-4.3-3b",
        "basil-1b",
        "qwen3.5-0.8b-q0",
        "qwen3.5-0.8b-q2-ord",
    }
    assert by_id["nanbeige-4.3-3b"]["num_visits"] == 44
    assert by_id["basil-1b"]["num_visits"] == 29
    assert by_id["qwen3.5-0.8b-q0"]["is_looped"] is False
    assert by_id["qwen3.5-0.8b-q0"]["num_visits"] == 24
    assert by_id["qwen3.5-0.8b-q2-ord"]["num_visits"] == 44


def test_organism_specs_hash_determinism() -> None:
    specs_a = build_organism_specs(seed=0)
    specs_b = build_organism_specs(seed=0)
    assert len(specs_a) == len(CHECKPOINT_ROSTER) * len(OBSERVERS)
    assert [s["spec_hash"] for s in specs_a] == [s["spec_hash"] for s in specs_b]
    assert len({s["spec_hash"] for s in specs_a}) == len(specs_a)
    assert all(len(s["spec_hash"]) == 16 for s in specs_a)


def test_adapter_manifest_clean_and_sealed() -> None:
    manifest_path = HERE / "receipts" / "adapter_manifest.json"
    assert manifest_path.exists()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["mobench_upstream_commit"] == MOBENCH_UPSTREAM_COMMIT
    assert data["model_claim_authorized"] is False
    assert data["paid_compute_usd"] == 0.0
    assert data["fresh_sealed_roots"]["sealed"] is True
    assert data["fresh_sealed_roots"]["n_roots"] == 64
    raw = manifest_path.read_text(encoding="utf-8")
    assert "C:\\Users\\" not in raw
    assert "D:\\bonsai" not in raw
