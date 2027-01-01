"""Deterministic algebraic, exposure, causality, and hygiene verification suite for BD-BEHOLDER-01."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from bd_beholder_01.astra_pins import (
    ASTRA_COMMIT,
    BPD_PR480_COMMIT,
    BPD_PR482_COMMIT,
    verify_astra_fixed_witness,
)
from bd_beholder_01.evaluation import (
    exact_two_sided_sign_p,
    extract_pair_latent_features,
    extract_seq_latent_invariants,
    holm_bonferroni,
    paired_root_bootstrap_ci,
)
from bd_beholder_01.generator import (
    HELDOUT_FAMILIES,
    HELDOUT_RANKS,
    TRAIN_FAMILIES,
    TRAIN_RANKS,
    TRANSFORMATION_CLASSES,
    generate_root_bundle,
)


def test_preregistration_commit_pins_and_evalmath_blob() -> None:
    prereg = json.loads((EXP_ROOT / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    pins = prereg["commit_pins"]
    assert pins["astra_rsitopology_commit"] == ASTRA_COMMIT == "b2bc6bfff489c2cb32d8029b6f3cef705a17e407"
    assert pins["bpd_pr480_nanbeholder_qual_01"] == BPD_PR480_COMMIT == "024613e37214d545fec556aa512e4931dad4f56f"
    assert pins["bpd_pr482_bae_harden_01"] == BPD_PR482_COMMIT == "4c89d3d3f01c224104c5072cc787a1f1f64b881a"
    assert set(pins["astra_pinned_files"].keys()) == {
        "research/kdv-holonomy-01/fixed/witness.py",
        "research/kdv-holonomy-01/fixed/witness.json",
        "research/kdv-holonomy-01/newton/predictions.json",
        "research/kdv-holonomy-01/resolution/depth.json",
    }

    ep_bytes = (EXP_ROOT / "bd_beholder_01" / "evalmath_preflight.py").read_bytes()
    blob_sha1 = hashlib.sha1(f"blob {len(ep_bytes)}\0".encode() + ep_bytes).hexdigest()
    assert blob_sha1 == "bc45006d675378ab963aae42dd3270939e25e150"


def test_astra_exact_sympy_identities_and_bezout() -> None:
    rec = verify_astra_fixed_witness(L_check=(2, 3))
    assert rec["exact_sympy_identities_zero_residual"] is True
    assert rec["bezout_sylvester_verified"][0]["B_verified"] == 5
    assert rec["bezout_sylvester_verified"][1]["B_verified"] == 6


def test_exact_matrix_pair_invariants_across_all_families_and_ranks() -> None:
    # Verify disjointness of train vs held-out families and ranks
    assert set(TRAIN_FAMILIES).isdisjoint(set(HELDOUT_FAMILIES))
    assert set(TRAIN_RANKS).isdisjoint(set(HELDOUT_RANKS))

    # Test one root from EVERY family (including Astra KP/Sylvester & Jordan) across train & heldout ranks
    test_cases = [
        ("rotational_oscillator", 2, 1001),
        ("hyperbolic_contraction", 4, 1002),
        ("companion_polynomial", 6, 1003),
        ("jordan_nonnormal_transient", 3, 1004),
        ("jordan_nonnormal_transient", 5, 1005),
        ("astra_kp_sylvester_arc", 5, 1006),
        ("astra_kp_sylvester_arc", 7, 1007),
    ]
    for fam, rk, sd in test_cases:
        rb = generate_root_bundle(f"TEST_{fam}_{rk}", fam, rk, "test", sd)
        assert len(rb["pairs"]) == len(TRANSFORMATION_CLASSES)
        by_cls = {p["transformation_type"]: p for p in rb["pairs"]}

        # Same-function / different-chart positives (O(d), GL(d), rectangular intertwiner)
        for pos_cls in ("invertible_gauge_orth", "invertible_gauge_gl", "rectangular_intertwiner"):
            p = by_cls[pos_cls]
            assert p["same_computation"] == 1
            assert p["markov_diff_l2"] < 1e-10
            assert p["cf_effect_preservation_err"] < 1e-10
        assert by_cls["invertible_gauge_gl"]["fro_norm_diff_l2"] > 0.05  # GL(d) breaks Frobenius norm!
        assert by_cls["rectangular_intertwiner"]["intertwiner_defect_frob"] < 1e-10
        assert by_cls["rectangular_intertwiner"]["spectral_diff_l2"] > 0.05  # Ambient junk spectrum differs!

        # Same-spectrum / different-function hard negative
        iso = by_cls["same_spectrum_diff_function"]
        assert iso["same_computation"] == 0 and iso["same_spectrum"] == 1
        assert iso["trace_diff_l2"] < 1e-9
        assert iso["markov_diff_l2"] > 0.01


def test_equi_dim_latent_features_and_stats_helpers() -> None:
    rng = np.random.default_rng(7)
    z_dense_1 = rng.standard_normal((8, 16))
    z_dense_2 = rng.standard_normal((8, 16))
    z_sparse_1 = rng.standard_normal((8, 128))
    z_sparse_2 = rng.standard_normal((8, 128))
    assert extract_seq_latent_invariants(z_dense_1).shape == (18,)
    assert extract_seq_latent_invariants(z_sparse_1).shape == (18,)
    assert extract_pair_latent_features(z_dense_1, z_dense_2).shape == (46,)
    assert extract_pair_latent_features(z_sparse_1, z_sparse_2).shape == (46,)

    w, t, l, p = exact_two_sided_sign_p([1.0] * 16)
    assert (w, t, l) == (16, 0, 0) and p < 1e-4
    lo, hi = paired_root_bootstrap_ci([0.3, 0.4, 0.5, 0.6])
    assert 0.3 <= lo <= hi <= 0.6
    assert holm_bonferroni([0.01, 0.04, 0.5]) == [0.03, 0.08, 0.5]


def test_receipts_matched_exposure_hygiene_and_sha256sums() -> None:
    rec_dir = EXP_ROOT / "receipts"
    exp_aud = json.loads((rec_dir / "exposure_and_capacity_audit.json").read_text(encoding="utf-8"))
    target_toks = exp_aud["matched_total_step_tokens"]
    target_bytes = exp_aud["matched_total_bytes_fp16"]
    for obs in (
        "Beholder_Looped_BAE",
        "BAE_Transition",
        "SAE_Static",
        "Linear_Observer",
        "Beholder_StepShuffled_Sham",
        "Beholder_PairEquiv_Supervised",
        "Linear_Bilinear",
        "SAE_Bilinear",
        "Beholder_Bilinear_BAE",
        "Beholder_Bilinear_StepShuffled_Sham",
    ):
        row = exp_aud["observers"][obs]
        assert row["step_tokens_exposed"] == target_toks, f"{obs} token mismatch"
        assert row["bytes_exposed_fp16"] == target_bytes, f"{obs} byte mismatch"

    g2 = json.loads((rec_dir / "gate2_live_counterfactual_interventions.json").read_text(encoding="utf-8"))
    for sp_name, sp_data in g2["by_split"].items():
        assert sp_data["oracle_retained_splice_max_abs_err"] < 1e-10
        for obs_name, arms in sp_data["observers"].items():
            for arm_k, row in arms.items():
                assert row["max_sham_dose_err"] < 1e-10, f"Dose mismatch in {sp_name}/{obs_name}/{arm_k}"

    # Zero host path or credential leaks
    user_tag = Path.home().name
    for p_file in list(rec_dir.rglob("*.json")) + list(EXP_ROOT.glob("*.md")):
        txt = p_file.read_text(encoding="utf-8")
        for bad in ("C:\\Users\\", "C:/Users/", f"Users\\{user_tag}", f"Users/{user_tag}", "ghp_", "github_pat_"):
            assert bad not in txt, f"Leak ({bad}) in {p_file.name}"

    sums_path = EXP_ROOT / "SHA256SUMS.txt"
    if sums_path.is_file():
        rows = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) >= 20
        for ln in rows:
            expected_hex, rel = ln.split("  ", 1)
            actual_hex = hashlib.sha256((EXP_ROOT / rel).read_bytes()).hexdigest()
            assert actual_hex == expected_hex, f"SHA-256 mismatch on {rel}"
