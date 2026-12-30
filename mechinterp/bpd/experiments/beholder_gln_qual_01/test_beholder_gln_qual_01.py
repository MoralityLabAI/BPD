#!/usr/bin/env python3
"""Pytest verification suite for BEHOLDER-GLN-QUAL-01.

Verifies:
  1. Strict CPU-only & zero-GPU enforcement (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_initialized() == False`).
  2. Strict sealed-reserve blocklist enforcement (`PathAccessLedger` blocks all 13 sealed reserves + non-authorized confirms).
  3. Unmodified `evalmath_preflight.py` exact git blob SHA-1 (`bc45006d675378ab963aae42dd3270939e25e150`).
  4. Mathematical & synthetic unit invariants for BPD #459 (`GLN_PCURV`), TGR #10 (`GLN_NONNORMAL`),
     BPD #460 (`GLN_HNSLOPE`), cross-architecture width parity, and deterministic reproducibility.
  5. End-to-end receipt parity, path-scrub hygiene (zero leaked Windows/home paths), and metric bounds
     across all 5 real archived activation banks, Target Suite 2, EvalMath preflight, and MAM-02 frontiers.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

THIS_DIR = Path(__file__).resolve().parent
HIVE02_DIR = THIS_DIR.parent / "beholder_hive_02"
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import gln_diagnostics as gd
import run_beholder_gln_qual as runner


# ---------------------------------------------------------------------------
# 1. Governance, Zero-GPU & Unmodified EvalMath Anchor
# ---------------------------------------------------------------------------

def test_zero_gpu_and_env_enforcement() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert not torch.cuda.is_initialized()


def test_sealed_reserve_blocklist_enforced() -> None:
    ledger = gd.PathAccessLedger()
    # Every one of the 13 protected sealed reserves MUST raise immediately
    for token in gd.PROTECTED_SEALED_RESERVES_13:
        with pytest.raises(gd.SealedReserveViolationError):
            ledger.check_and_record(Path(f"fake_dir/{token}_activations.npz"))
    assert ledger.sealed_reads == len(gd.PROTECTED_SEALED_RESERVES_13)

    # Non-authorized confirm splits (e.g., Basil/Dory/Huginn confirm) MUST also raise!
    for bad in (
        Path("nietzsche_key_01_work/splits/confirm_seen_72.jsonl"),
        Path("nietzsche_key_01_work/captures/confirm_unseen_72_activations.npz"),
        Path("nk_gdl_02_work/captures/confirm_16_quads.npz"),
        Path("some_dir/fresh_sealed_holdout.npz"),
    ):
        with pytest.raises(gd.SealedReserveViolationError):
            ledger.check_and_record(bad)

    # Allowed dev splits & explicitly published Centipede holdouts MUST succeed
    clean_ledger = gd.PathAccessLedger()
    for ok in (
        Path("centipede/nb43/nb43_full_train_dev_dev.npz"),
        Path("centipede/nb43/nb43_full_confirm_confirm.npz"),
        Path("centipede/inky_ndif/inky_ndif_full_confirm.npz"),
        Path("captures/cal_96_activations.npz"),
        Path("captures/dev_unseen_72_activations.npz"),
    ):
        clean_ledger.check_and_record(ok)
    assert clean_ledger.sealed_reads == 0
    assert len(clean_ledger.allowed_reads) == 5


def test_unmodified_evalmath_preflight_git_blob_sha1() -> None:
    pf = HIVE02_DIR / "evalmath_preflight.py"
    assert pf.exists()
    sha1 = runner._git_blob_sha1(pf)
    assert sha1 == runner.EXPECTED_EVALMATH_GIT_BLOB_SHA1


# ---------------------------------------------------------------------------
# 2. Mathematical Unit Invariants (BPD #459, TGR #10, BPD #460)
# ---------------------------------------------------------------------------

def test_gln_pcurv_mod_p_resonant_collapse_and_unipotent_shear() -> None:
    # Exact unipotent integer shear [[1, 1], [0, 1]] at scale S=64 -> quantized exact
    Phi_shear = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    mod_info = gd._quantize_fixed_point_mod_p(Phi_shear, bits=8, frac_bits=6, primes=(3, 5, 7))
    assert mod_info["dequant_err_fro"] == 0.0
    for p in (3, 5, 7):
        md = mod_info["mod_ops"][p]
        # (I + E01)^p - I == 0 (mod p) identically!
        assert np.all(md["psi_p"] == 0)
        assert md["psi_p_zero_frac"] == 1.0
        # Coprime power 2 does NOT collapse mod odd prime p: (I + E01)^2 - I = 2 E01 != 0 mod p
        assert not np.all(md["psi_2"] == 0)


def test_gln_nonnormal_schur_normal_vs_isospectral_jordan() -> None:
    # Normal matrix (diagonal with eigenvalues 0.6, 0.5, 0.4, 0.3)
    diag = np.array([0.6, 0.5, 0.4, 0.3], dtype=np.float64)
    M_normal = np.diag(diag)
    # Isospectral Jordan core with identical eigenvalues + strong superdiagonal shear eta=1.5
    M_jordan = np.diag(diag) + np.diag([1.5, 1.5, 1.5], k=1)

    s_norm = gd._schur_decompose_real(M_normal)
    s_jord = gd._schur_decompose_real(M_jordan)

    # Exact Schur reconstruction Phi == Q (D + N) Q^T
    assert np.linalg.norm(s_norm["Q"] @ (s_norm["D"] + s_norm["N"]) @ s_norm["Q"].T - M_normal) < 1e-11
    assert np.linalg.norm(s_jord["Q"] @ (s_jord["D"] + s_jord["N"]) @ s_jord["Q"].T - M_jordan) < 1e-11

    # Identical spectral radius
    assert abs(s_norm["rho"] - s_jord["rho"]) < 1e-10
    # Normal core has zero Henrici departure & zero transient overshoot
    assert s_norm["henrici"] < 1e-10
    assert s_norm["n_frob"] < 1e-10
    assert s_norm["max_transient_overshoot"] <= 1.0 + 1e-9
    # Isospectral Jordan core has large Henrici departure & massive transient overshoot!
    assert s_jord["henrici"] > 2.0
    assert s_jord["rel_shear"] > 0.8
    assert s_jord["max_transient_overshoot"] > 5.0


def test_gln_hnslope_degree_loss_bound_concavity_and_gauge_invariance() -> None:
    rng = np.random.default_rng(20261229)

    # 1. Convex intrinsic MDL height superadditivity -> exact projection degree loss bound!
    e1 = rng.uniform(0.1, 20.0, size=100)
    e2 = rng.uniform(0.1, 20.0, size=100)
    ht_tot = gd._intrinsic_mdl_height(e1 + e2)
    ht_img = gd._intrinsic_mdl_height(e1)
    ht_ker = gd._intrinsic_mdl_height(e2)
    assert np.all(ht_tot >= ht_img + ht_ker - 1e-12)
    deg_tot = (e1 + e2) - ht_tot
    deg_img = e1 - ht_img
    deg_ker = e2 - ht_ker
    assert np.all((deg_tot - deg_img) <= deg_ker + 1e-12)

    # 2. HN polygon semistable vanishing vs non-semistable concavity
    equal_e = np.ones((4, 8), dtype=np.float64) * 2.0
    zero_pen = np.zeros((8,), dtype=np.float64)
    st_eq = gd._batch_hn_polygon_stats(equal_e, zero_pen)
    assert np.allclose(st_eq["slope_gap"], 0.0, atol=1e-12)
    assert np.allclose(st_eq["concavity_excess"], 0.0, atol=1e-12)

    skew_e = np.array([[10.0, 4.0, 1.0, 0.5, 0.2, 0.1, 0.1, 0.1]])
    st_sk = gd._batch_hn_polygon_stats(skew_e, zero_pen)
    assert st_sk["mu_max"][0] > st_sk["mu_min"][0]
    assert st_sk["concavity_excess"][0] > 0.0

    # 3. Gauge-invariant Grassmannian `distAt` under random O(k) rotations & column permutations
    k = 10
    A = rng.normal(size=(8, k, 3))
    B = rng.normal(size=(8, k, 3))
    Q_orth, _ = np.linalg.qr(rng.normal(size=(k, k)))
    d_ab = gd._batch_continuous_dist_at(A, B)
    d_ba = gd._batch_continuous_dist_at(B, A)
    d_aa = gd._batch_continuous_dist_at(A, A)
    A_rot = np.einsum("ij,njr->nir", Q_orth, A)[:, :, [2, 0, 1]]
    B_rot = np.einsum("ij,njr->nir", Q_orth, B)[:, :, [1, 2, 0]]
    d_rot = gd._batch_continuous_dist_at(A_rot, B_rot)
    assert np.allclose(d_ab, d_ba, atol=1e-11)
    assert np.allclose(d_aa, 0.0, atol=1e-10)
    assert np.allclose(d_ab, d_rot, atol=1e-9)


def test_cross_architecture_feature_width_parity_and_determinism() -> None:
    rng = np.random.default_rng(77)
    H_a = rng.normal(size=(32, 6, 64)).astype(np.float32)
    H_b = rng.normal(size=(28, 6, 48)).astype(np.float32)
    s_a1 = gd.fit_trajectory_suite(H_a, pass_slices=[slice(0, 3), slice(3, 6)], k_chart=8, d_patch=16, wire_bytes=32, seed=11)
    s_a2 = gd.fit_trajectory_suite(H_a, pass_slices=[slice(0, 3), slice(3, 6)], k_chart=8, d_patch=16, wire_bytes=32, seed=11)
    s_b = gd.fit_trajectory_suite(H_b, pass_slices=[slice(0, 2), slice(2, 4), slice(4, 6)], k_chart=8, d_patch=16, wire_bytes=32, seed=11)

    f_a1 = gd.extract_all_feature_groups(s_a1, H_a[:10])
    f_a2 = gd.extract_all_feature_groups(s_a2, H_a[:10])
    f_b = gd.extract_all_feature_groups(s_b, H_b[:10])

    for g in ("BASE_PCA", "BASE_JACOBIAN", "BASE_BAE_EXISTING", "BASE_ALL", "GLN_PCURV", "GLN_NONNORMAL", "GLN_HNSLOPE", "GLN_TRIO", "BASE_ALL_PLUS_GLN_TRIO"):
        assert np.allclose(f_a1[g], f_a2[g], atol=1e-10), f"Non-deterministic output in {g}"
        assert f_a1[g].shape[1] == f_b[g].shape[1], f"Cross-arch feature width mismatch in {g}"
        assert np.all(np.isfinite(f_a1[g])) and np.all(np.isfinite(f_b[g]))


# ---------------------------------------------------------------------------
# 3. Real Receipt Parity, Hygiene & Internal Consistency
# ---------------------------------------------------------------------------

def test_real_receipts_parity_and_path_scrub_hygiene() -> None:
    rec_path = THIS_DIR / "receipts" / "beholder_gln_qual_01_receipt.json"
    em_path = THIS_DIR / "receipts" / "evalmath_preflight_summary.json"
    assert rec_path.exists(), f"Missing receipt: {rec_path.name}"
    assert em_path.exists(), f"Missing EvalMath summary: {em_path.name}"

    rec_txt = rec_path.read_text(encoding="utf-8")
    em_txt = em_path.read_text(encoding="utf-8")
    runner.assert_hygiene_no_local_paths(rec_txt)
    runner.assert_hygiene_no_local_paths(em_txt)

    rec = json.loads(rec_txt)
    em = json.loads(em_txt)

    # Governance envelope assertions
    env = rec["execution_envelope"]
    assert env["device"] == "cpu"
    assert env["gpu_vram_mib"] == 0.0
    assert env["torch_cuda_initialized"] is False
    assert env["paid_compute_usd"] == 0.0
    assert env["protected_sealed_reserves_reads"] == 0
    assert env["confirmation_authorized"] is False
    assert env["evalmath_preflight_git_blob_sha1"] == runner.EXPECTED_EVALMATH_GIT_BLOB_SHA1

    # All 5 real banks present
    assert set(rec["banks"].keys()) == {"nb43", "inky_ndif", "basil_1b", "dory_1.0_4b", "huginn_0125"}

    # Confirm splits strictly labeled EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT & unauthorized
    for cname in ("nb43", "inky_ndif"):
        ts1 = rec["banks"][cname]["target_suite_1_failure_prediction"]
        for tname, trep in ts1.items():
            assert trep["splits"]["confirm"]["split_role"] == "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT"
            assert trep["splits"]["confirm"]["confirmation_authorized"] is False
            for sp_name, sp_rep in trep["splits"].items():
                for mname, mrep in sp_rep["by_method"].items():
                    assert 0.0 <= mrep["auroc"] <= 1.0, f"Invalid AUROC on {cname}/{tname}/{sp_name}/{mname}"
                    assert 0.0 <= mrep["one_minus_brier"] <= 1.0

    # Target Suite 2 codecs present on nb43 & inky_ndif
    for cname in ("nb43", "inky_ndif"):
        ts2 = rec["banks"][cname]["target_suite_2_codec_compression"]
        assert set(ts2["codecs"].keys()) == {"PCA", "SAE_topk", "BAE_fwd", "BiBAE_Positron"}

    # Cross-arch transfer present
    tr = rec["cross_architecture_transfer_nb43_to_inky"]
    assert "terminal_failure" in tr["targets"]
    assert set(tr["targets"]["terminal_failure"].keys()) == {
        "zero_shot_raw",
        "zero_shot_unsupervised_norm",
        "platt_calibrated",
    }

    # EvalMath summary parity between standalone JSON and main receipt
    assert em == rec["target_suite_3"]["evalmath_preflight_summary"]
    assert em["evalmath_preflight_unmodified"] is True
    assert em["n_contrasts"] >= 6

    # MAM-02 3D Pareto frontier parity with exact cohort AUROC & 1 - Brier
    mam = rec["target_suite_3"]["mam02_3d_pareto_frontiers_nb43"]
    for tname in ("terminal_failure", "premature_convergence"):
        for sp_name in ("dev", "confirm"):
            fr = mam[tname][sp_name]
            assert fr["coord_names"] == ["auroc", "one_minus_brier", "neg_cpu_ms_per_root"]
            for m, cinfo in fr["candidates"].items():
                assert abs(cinfo["mean_F"]["auroc"] - cinfo["meta"]["cohort_auroc"]) < 1e-4
                assert cinfo["mean_F"]["neg_cpu_ms_per_root"] < 0.0
