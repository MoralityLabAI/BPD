"""Focused unit & regression tests for Basil FDN-06 causal state transport geometry."""

from __future__ import annotations

import math

import torch

from research.bpd_foundations.basil_gauntlet_01.causal_transport import (
    build_matched_donor_recipient_pairs,
    donor_chord_cap,
    fp64_sphere_steer,
    paired_bootstrap_ci,
    svd_low_rank_replace,
)


def test_fdn06_sphere_steer_preserves_radius_and_chord() -> None:
    torch.manual_seed(42)
    x = torch.randn(1, 32, 128, dtype=torch.float32) * 3.0
    donor = torch.randn(1, 32, 128, dtype=torch.float32) * 5.0
    chord = donor_chord_cap(x, donor, max_angle_rad=math.pi / 2.0)

    steered, cert = fp64_sphere_steer(x, donor, chord, is_point=True)
    assert cert.admitted is True
    assert cert.radius_max_err < 1e-4
    assert cert.chord_max_err < 1e-4

    # Norm-matched random sham must hit the EXACT same per-token chord and radius
    rand_dir = torch.randn_like(x)
    sham, sham_cert = fp64_sphere_steer(x, rand_dir, chord, is_point=False)
    assert sham_cert.admitted is True
    assert abs(sham_cert.mean_delivered_chord - cert.mean_delivered_chord) < 1e-4
    assert float((steered - sham).abs().max().item()) > 1e-2


def test_svd_low_rank_matches_random_subspace_dose() -> None:
    torch.manual_seed(7)
    rec = torch.randn(1, 32, 128, dtype=torch.float32) * 2.0
    don = torch.randn(1, 32, 128, dtype=torch.float32) * 2.0
    svd_out, svd_cert = svd_low_rank_replace(rec, don, rank=8, random_subspace=False)
    rnd_out, rnd_cert = svd_low_rank_replace(rec, don, rank=8, random_subspace=True, seed=99)

    assert svd_cert.admitted is True
    assert rnd_cert.admitted is True
    assert abs(svd_cert.mean_delivered_chord - rnd_cert.mean_delivered_chord) < 1e-4
    assert float((svd_out - rnd_out).abs().max().item()) > 1e-2


def test_matched_donor_recipient_pairs_distinct_targets() -> None:
    pairs = build_matched_donor_recipient_pairs(16)
    assert len(pairs) == 16
    assert len({p.family for p in pairs}) == 4
    for p in pairs:
        assert p.recipient_target != p.donor_target
        assert p.same_target_label == p.recipient_target


def test_paired_bootstrap_ci_bounds() -> None:
    ci = paired_bootstrap_ci([0.2, 0.4, 0.6, 0.8, 1.0])
    assert ci["n"] == 5
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
