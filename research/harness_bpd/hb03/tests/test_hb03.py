"""Focused CPU unit and end-to-end verification tests for HB03."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from research.harness_bpd.hb02.village import generate_partition as generate_hb02_partition
from research.harness_bpd.hb03.checkpoints import (
    generate_hb03_partition,
    generate_hb03_world,
    sealed_confirmation_commitment,
)
from research.harness_bpd.hb03.hb03_a_confirm_seal import build_hb03_a_sealed_confirmation_package
from research.harness_bpd.hb03.runner import run_hb03_campaign

HB03_DIR = Path(__file__).resolve().parent.parent


def test_hb03_a_sealed_confirmation_lock_and_disjointness() -> None:
    """HB03-A freezes exp1b identically, seals 64 >= 39 fresh worlds, and refuses inference instantiation."""
    with pytest.raises(ValueError, match="sealed confirmation worlds cannot be instantiated"):
        generate_hb03_world("hb03_confirm_exp1b", 0)

    coh = sealed_confirmation_commitment(count=64)
    assert coh["count"] == 64
    assert coh["sealed"] is True
    assert coh["confirmation_released"] is False
    assert coh["inference_executed"] is False
    assert coh["scores"] is None
    assert coh["disjoint_from_hb02_train_val_dev"] is True
    assert coh["disjoint_from_hb03_dev_and_season"] is True

    pkg = build_hb03_a_sealed_confirmation_package(ckpt_dir=None)
    assert pkg["status"] == "SEALED_AWAITING_EXPLICIT_CONFIRMATION_RELEASE"
    assert pkg["hb02_preflight_snapshot_preserved_unchanged"]["approx_worlds_for_80pct_power"] == 39
    assert pkg["hb02_preflight_snapshot_preserved_unchanged"]["planned_confirmation_worlds"] == 64
    assert pkg["frozen_protocol"]["secondary_endpoint"]["head"] == "aux_head"
    assert pkg["release_gate"]["confirm_runner_executed"] is False


def test_hb03_world_partitions_strictly_disjoint_from_hb02() -> None:
    """Fresh HB03 dev and season worlds never collide with HB02 train/val/dev worlds."""
    used_seeds = set()
    for part, n in (("train", 256), ("val", 64), ("dev", 64)):
        for w in generate_hb02_partition(part, n):
            used_seeds.add(w.world_seed)
    hb03_dev = generate_hb03_partition("hb03_dev", 64)
    hb03_season = generate_hb03_partition("hb03_season", 48)
    assert not any(w.world_seed in used_seeds for w in hb03_dev)
    assert not any(w.world_seed in used_seeds for w in hb03_season)
    assert len({w.world_seed for w in hb03_dev}.intersection({w.world_seed for w in hb03_season})) == 0


def test_hb03_end_to_end_cpu_smoke_and_invariants(tmp_path: Path) -> None:
    """End-to-end CPU smoke verifies HB03-A..D, frozen weights, matched shams, Beast invariance & HTML viz."""
    out_dir = tmp_path / "hb03_smoke"
    summary = run_hb03_campaign(
        ckpt_dir=None,
        evalmath_planner_path=None,
        dual_ldt_dir=None,
        results_dir=out_dir,
        mode="smoke",
        cpu_threads=2,
    )
    assert summary["new_training_executed"] is False
    assert summary["confirmation_cohort_opened"] is False
    assert summary["weights_verified_frozen_end_to_end"] is True

    # Verify all artifacts exist and contain zero local Windows/home path leakage
    for fname in (
        "hb03_a_exp1b_confirmation_seal.json",
        "hb03_b_preference_transport.json",
        "hb03_c_attractor_geometry.json",
        "hb03_d_village_tournament.json",
        "hb03_summary.json",
        "hb03_interactive_atlas.html",
    ):
        p = out_dir / fname
        assert p.exists(), f"missing artifact {fname}"
        txt = p.read_text(encoding="utf-8")
        assert "C:\\Users" not in txt and "C:/Users" not in txt

    b = json.loads((out_dir / "hb03_b_preference_transport.json").read_text(encoding="utf-8"))
    for exp_key in ("exp1", "exp3", "exp5"):
        arms = b["experiments"][exp_key]["arms"]
        assert "oracle_full_donor" in arms
        assert "deployed_store_bpd_rank4" in arms
        assert "deployed_analytic_store_rank1" in arms
        for ak, aval in arms.items():
            assert aval["delivery_verified"] is True, f"delivery failed on {exp_key}/{ak}"
            assert aval["max_dose_err"] <= 1e-4
            assert aval["max_radius_err"] <= 1e-4

    c = json.loads((out_dir / "hb03_c_attractor_geometry.json").read_text(encoding="utf-8"))
    assert len(c["pass_geometry_and_jacobians"]) == 8
    assert set(c["pass2_forward_transport"]["transports"].keys()) == {"p2_to_p4", "p2_to_p6", "p2_to_p8"}
    assert len(c["adaptive_stopping_benchmark"]["policies"]) >= 8

    d = json.loads((out_dir / "hb03_d_village_tournament.json").read_text(encoding="utf-8"))
    assert d["weights_verified_frozen"] is True
    assert d["beast_authority_invariant_across_arms"] is True
    assert d["beast_zero_critical_and_revoked_fa_all_arms"] is True


def test_hb03_checked_in_receipts_and_sha256sums_integrity() -> None:
    """Verify checked-in HB03 SHA256SUMS.txt, HB02 immutability, and absence of local paths."""
    sums_path = HB03_DIR / "SHA256SUMS.txt"
    if not sums_path.exists():
        pytest.skip("SHA256SUMS.txt not yet locked before full campaign run")

    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 6
    for ln in lines:
        expected_sha, rel = ln.split("  ", 1)
        fp = HB03_DIR / rel
        assert fp.exists(), f"missing hashed file: {rel}"
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch for {rel}"

    # Verify HB03-A checked-in confirmation seal remains strictly unopened
    seal = json.loads((HB03_DIR / "results" / "hb03_a_exp1b_confirmation_seal.json").read_text(encoding="utf-8"))
    assert seal["sealed_confirmation_cohort"]["sealed"] is True
    assert seal["sealed_confirmation_cohort"]["confirmation_released"] is False
    assert seal["sealed_confirmation_cohort"]["inference_executed"] is False
    assert seal["checkpoint_audit_summary"]["all_28_verified"] is True
    assert seal["checkpoint_audit_summary"]["verified_ok"] == 28
