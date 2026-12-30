#!/usr/bin/env python3
"""Pytest verification suite for BEHOLDER-GLN-PRUNED-02.

Verifies:
  1. Strict CPU-only & zero-GPU enforcement (`CUDA_VISIBLE_DEVICES=""`, `not torch.cuda.is_initialized()`).
  2. Strict sealed-reserve blocklist enforcement (`PathAccessLedger` blocks all 13 sealed reserves + confirms).
  3. Unmodified `evalmath_preflight.py` exact git blob SHA-1 (`bc45006d675378ab963aae42dd3270939e25e150`).
  4. Mathematical & engineering invariants of `GLN_PRUNED_24` (fixed width 24 across V=3..6 and
     architectures, O(k) gauge invariance of vectorized `distAt`, exact parity with `#461` `distAt`,
     dimensionless scale invariance on centered linear trajectories, determinism, and `< 5 ms/root` speed).
  5. Neural `BeholderGLNPrunedFusedObserver` strict zero-leakage into masked-patch/next-state heads
     and masked trajectories, plus `< 2%` parameter overhead.
  6. `OODCalibratedAbstentionGate` strict `T_cal >= 1.0`, exact ID preservation below `tau_95`, and
     fail-closed OOD detection + temperature damping above `tau_95`.
  7. End-to-end real receipt parity, path-scrub hygiene, latency speedup (`< 5 ms/root`), all 5 banks,
     tabular & neural transfer, Basil OOD ECE audit, MAM-02 frontiers, and EvalMath summary parity.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

THIS_DIR = Path(__file__).resolve().parent
HIVE02_DIR = THIS_DIR.parent / "beholder_hive_02"
QUAL01_DIR = THIS_DIR.parent / "beholder_gln_qual_01"
for _p in (str(THIS_DIR), str(QUAL01_DIR), str(HIVE02_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gln_diagnostics as gd  # noqa: E402
import pruned_gln_channel as pgc  # noqa: E402
import run_beholder_gln_pruned_02 as runner  # noqa: E402
from beholder_arch import BeholderLoopedObserver, count_parameters  # noqa: E402
from train_real_small_observer import make_beholder_cfg  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Governance, Zero-GPU & Unmodified EvalMath Anchor
# ---------------------------------------------------------------------------

def test_zero_gpu_and_env_enforcement() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert not torch.cuda.is_initialized()


def test_sealed_reserve_blocklist_enforced() -> None:
    ledger = gd.PathAccessLedger()
    for token in gd.PROTECTED_SEALED_RESERVES_13:
        with pytest.raises(gd.SealedReserveViolationError):
            ledger.check_and_record(Path(f"fake_dir/{token}_activations.npz"))
    assert ledger.sealed_reads == len(gd.PROTECTED_SEALED_RESERVES_13)

    for bad in (
        Path("nietzsche_key_01_work/splits/confirm_seen_72.jsonl"),
        Path("nietzsche_key_01_work/captures/confirm_unseen_72_activations.npz"),
        Path("nk_gdl_02_work/captures/confirm_16_quads.npz"),
        Path("some_dir/fresh_sealed_holdout.npz"),
    ):
        with pytest.raises(gd.SealedReserveViolationError):
            ledger.check_and_record(bad)


def test_unmodified_evalmath_preflight_git_blob_sha1() -> None:
    pf = HIVE02_DIR / "evalmath_preflight.py"
    assert pf.exists()
    sha1 = runner._git_blob_sha1(pf)
    assert sha1 == runner.EXPECTED_EVALMATH_GIT_BLOB_SHA1


# ---------------------------------------------------------------------------
# 2. Mathematical & Latency Invariants of GLN_PRUNED_24
# ---------------------------------------------------------------------------

def test_vectorized_dist_at_exact_parity_and_gauge_invariance() -> None:
    rng = np.random.default_rng(202602)
    A = rng.normal(size=(12, 16, 3))
    B = rng.normal(size=(12, 16, 3))
    d_ref = gd._batch_continuous_dist_at(A, B)
    d_fast = pgc.batch_continuous_dist_at_fast(A, B, normalize=False)
    assert np.allclose(d_ref, d_fast, atol=1e-10)

    d_norm = pgc.batch_continuous_dist_at_fast(A, B, normalize=True)
    assert np.all((d_norm >= -1e-12) & (d_norm <= 1.0 + 1e-12))

    Q_orth, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    A_rot = np.einsum("ij,njr->nir", Q_orth, A)[:, :, [2, 0, 1]]
    B_rot = np.einsum("ij,njr->nir", Q_orth, B)[:, :, [1, 2, 0]]
    d_rot = pgc.batch_continuous_dist_at_fast(A_rot, B_rot, normalize=True)
    assert np.allclose(d_norm, d_rot, atol=1e-9)


def test_pruned_gln_24_fixed_width_determinism_and_wire_speed() -> None:
    rng = np.random.default_rng(202603)
    configs = [
        (6, 32, [slice(0, 3), slice(3, 6)]),
        (6, 32, [slice(0, 2), slice(2, 4), slice(4, 6)]),
        (5, 32, [slice(0, 3), slice(3, 5)]),
        (4, 32, [slice(0, 2), slice(2, 4)]),
        (3, 32, [slice(0, 3)]),
        (6, 16, [slice(0, 3), slice(3, 6)]),
    ]
    for v_cnt, dp, p_sl in configs:
        Z = rng.normal(size=(40, v_cnt, dp)).astype(np.float16).astype(np.float32)
        ws1 = pgc.fit_pruned_gln_wire_suite(Z, pass_slices=p_sl, k_chart=min(16, dp // 2))
        ws2 = pgc.fit_pruned_gln_wire_suite(Z, pass_slices=p_sl, k_chart=min(16, dp // 2))
        f1 = pgc.extract_pruned_gln_24(ws1, Z[:12])
        f2 = pgc.extract_pruned_gln_24(ws2, Z[:12])
        assert f1.shape == (12, 24), f"Expected (12, 24) for V={v_cnt}, dp={dp}, got {f1.shape}"
        assert np.all(np.isfinite(f1))
        assert np.allclose(f1, f2, atol=1e-10)

    # Dual-clock extension: exact 28 features
    Z6 = rng.normal(size=(40, 6, 32)).astype(np.float16).astype(np.float32)
    DC6 = rng.normal(size=(40, 6, 6, 32)).astype(np.float16).astype(np.float32)
    ws_dc = pgc.fit_pruned_gln_wire_suite(Z6, pass_slices=[slice(0, 3), slice(3, 6)], k_chart=16, dual_clock_wire_tr=DC6)
    f_dc = pgc.extract_pruned_gln_24(ws_dc, Z6[:8], dual_clock_wire=DC6[:8])
    assert f_dc.shape == (8, 28)
    assert np.all(np.isfinite(f_dc))

    # Latency check on 4-play single-root 64 B wire quad (< 5 ms/root target!)
    ws_fast = pgc.fit_pruned_gln_wire_suite(Z6, pass_slices=[slice(0, 3), slice(3, 6)], k_chart=16)
    _ = pgc.extract_pruned_gln_24(ws_fast, Z6[:4])
    t0 = time.perf_counter()
    for _ in range(30):
        _ = pgc.extract_pruned_gln_24(ws_fast, Z6[:4])
    ms_per_root = ((time.perf_counter() - t0) * 1000.0) / 30.0
    assert ms_per_root < 5.0, f"Wire-patch GLN_PRUNED_24 exceeded 5 ms/root: {ms_per_root:.3f} ms"


def test_pruned_gln_24_dimensionless_scale_invariance() -> None:
    """Scaling centered zero-bias linear wire trajectories by any c > 0 preserves all 24 features."""
    rng = np.random.default_rng(202604)
    Z = rng.normal(size=(48, 6, 32)).astype(np.float64)
    Z -= Z.mean(axis=0, keepdims=True)
    ws = pgc.fit_pruned_gln_wire_suite(Z, pass_slices=[slice(0, 3), slice(3, 6)], k_chart=16)
    # Zero out tiny finite-sample affine intercepts to isolate pure linear scale invariance
    ws.wire_mu[:] = 0.0
    for b in ws.b_steps:
        b[:] = 0.0
    ws.b_steps_arr[:] = 0.0
    ws.b_tied[:] = 0.0
    if ws.b_pass is not None:
        ws.b_pass[:] = 0.0

    X_eval = rng.normal(size=(8, 6, 32)).astype(np.float64) * 2.0
    f_1x = pgc.extract_pruned_gln_24(ws, X_eval)
    f_7x = pgc.extract_pruned_gln_24(ws, X_eval * 7.5)
    assert np.allclose(f_1x, f_7x, atol=2e-3), f"Max scale drift: {np.max(np.abs(f_1x - f_7x)):.6f}"


# ---------------------------------------------------------------------------
# 3. Neural Beholder Fusion Zero-Leakage & OOD Abstention Gate Unit Tests
# ---------------------------------------------------------------------------

def test_neural_beholder_fusion_zero_masked_leakage_and_param_budget() -> None:
    cfg = make_beholder_cfg(use_pass_calibration=True)
    m_base = BeholderLoopedObserver(cfg)
    m_fus = pgc.BeholderGLNPrunedFusedObserver(cfg, d_gln=24, d_gln_hid=32)
    m_fus.eval()

    p_base = count_parameters(m_base)
    p_fus = count_parameters(m_fus)
    rel_extra = (p_fus - p_base) / float(p_base)
    assert 0.0 < rel_extra < 0.02, f"Expected tiny (<2%) fusion gate overhead, got {rel_extra:.4%}"

    torch.manual_seed(42)
    patches = torch.randn(4, 6, 32)
    pi = torch.tensor([[0, 0, 0, 1, 1, 1]] * 4, dtype=torch.long)
    di = torch.zeros((4, 6), dtype=torch.long)
    vi = torch.arange(6).unsqueeze(0).expand(4, 6)
    g1 = torch.randn(4, 24)
    g2 = torch.randn(4, 24) * 5.0

    # Masked-visit pass: ANY masked sample MUST be strictly invariant to gln_feats!
    mf = torch.zeros((4, 6), dtype=torch.bool)
    mf[:, 5] = True
    with torch.no_grad():
        o1 = m_fus(patches, pi, di, vi, mask_flags=mf, gln_feats=g1)
        o2 = m_fus(patches, pi, di, vi, mask_flags=mf, gln_feats=g2)
        assert torch.equal(o1["masked_patch_pred"], o2["masked_patch_pred"])
        assert torch.equal(o1["next_state_delta_pred"], o2["next_state_delta_pred"])
        assert torch.equal(o1["blc_logits"], o2["blc_logits"])
        assert torch.equal(o1["confidence_logit"], o2["confidence_logit"])

        # Unmasked pass: masked_patch_pred & next_state_delta_pred STILL strictly invariant to gln_feats,
        # while blc_logits responds cleanly to gln_feats!
        u1 = m_fus(patches, pi, di, vi, mask_flags=None, gln_feats=g1)
        u2 = m_fus(patches, pi, di, vi, mask_flags=None, gln_feats=g2)
        assert torch.equal(u1["masked_patch_pred"], u2["masked_patch_pred"])
        assert torch.equal(u1["next_state_delta_pred"], u2["next_state_delta_pred"])
        assert not torch.allclose(u1["blc_logits"], u2["blc_logits"])


def test_ood_calibrated_abstention_gate_invariants() -> None:
    rng = np.random.default_rng(202605)
    n_id = 96
    X_id = rng.normal(size=(n_id, 24))
    Z_id = rng.normal(size=(n_id, 6, 32))
    y_id = (X_id[:, 0] + 0.5 * rng.normal(size=n_id) > 0.0).astype(np.int64)
    oof_l = X_id[:, 0] * 1.5
    grp = np.arange(n_id)

    gate = pgc.fit_ood_calibrated_abstention_gate(oof_l, y_id, X_id, Z_id, grp, X_gln24_id=X_id)
    assert gate.temp_cal >= 1.0

    # ID test sample near center: d_ood <= tau_95 -> exact ID preservation (p_damped == p_temp), no abstain
    X_id_te = rng.normal(scale=0.5, size=(16, 24))
    Z_id_te = rng.normal(scale=0.9, size=(16, 6, 32))
    l_id_te = np.full(16, 2.5)
    r_id = gate.predict_calibrated(l_id_te, X_id_te, Z_id_te, X_gln24=X_id_te)
    below = ~r_id["abstain_mask"]
    assert below.sum() >= 12
    assert np.allclose(r_id["p_damped"][below], r_id["p_temp"][below], atol=1e-12)

    # Strong OOD shift: must trigger fail-closed abstention AND damp extreme overconfident logits!
    X_ood = rng.normal(loc=5.0, scale=1.0, size=(16, 24))
    Z_ood = rng.normal(scale=4.0, size=(16, 6, 32))
    l_ood = np.full(16, 12.0)  # raw sigmoid ~ 0.999994
    r_ood = gate.predict_calibrated(l_ood, X_ood, Z_ood, X_gln24=X_ood)
    assert np.all(r_ood["abstain_mask"])
    assert np.all(r_ood["t_eff"] > gate.temp_cal * 2.0)
    assert float(np.mean(r_ood["p_damped"])) < float(np.mean(r_ood["p_raw"])) - 0.05


# ---------------------------------------------------------------------------
# 4. End-to-End Real Receipt Parity, Path-Scrub Hygiene & Verification
# ---------------------------------------------------------------------------

def test_real_receipts_parity_hygiene_and_speedup() -> None:
    rec_path = THIS_DIR / "receipts" / "beholder_gln_pruned_02_receipt.json"
    em_path = THIS_DIR / "receipts" / "evalmath_preflight_summary.json"
    assert rec_path.exists(), f"Missing receipt: {rec_path.name}"
    assert em_path.exists(), f"Missing EvalMath summary: {em_path.name}"

    rec_txt = rec_path.read_text(encoding="utf-8")
    em_txt = em_path.read_text(encoding="utf-8")
    runner.assert_hygiene_no_local_paths(rec_txt)
    runner.assert_hygiene_no_local_paths(em_txt)

    rec = json.loads(rec_txt)
    em = json.loads(em_txt)

    # Governance assertions
    env = rec["execution_envelope"]
    assert env["device"] == "cpu"
    assert env["gpu_vram_mib"] == 0.0
    assert env["torch_cuda_initialized"] is False
    assert env["paid_compute_usd"] == 0.0
    assert env["protected_sealed_reserves_reads"] == 0
    assert env["confirmation_authorized"] is False
    assert env["evalmath_preflight_git_blob_sha1"] == runner.EXPECTED_EVALMATH_GIT_BLOB_SHA1

    # Pruned channel spec
    assert rec["pruned_channel_spec"]["n_features"] == 24
    assert len(rec["pruned_channel_spec"]["feature_names"]) == 24

    # All 5 real banks present
    assert set(rec["banks_head_to_head"].keys()) == {"nb43", "inky_ndif", "basil_1b", "dory_1.0_4b", "huginn_0125"}
    for cname in ("nb43", "inky_ndif"):
        assert rec["banks_head_to_head"][cname]["feature_dims"]["GLN_PRUNED_24"] == 24
        for trep in rec["banks_head_to_head"][cname]["targets"].values():
            assert trep["splits"]["confirm"]["split_role"] == "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT"
            assert trep["splits"]["confirm"]["confirmation_authorized"] is False

    # Zero-overhead wire-patch latency goal (< 5 ms/root on wire reuse AND substantial speedup vs 154d!)
    lat_cf = rec["latency_and_pareto_nb43"]["confirm_latency"]["summary_ms_per_root"]
    assert lat_cf["wire_reuse_only"]["GLN_PRUNED_24"] < 5.0
    assert lat_cf["wire_reuse_only"]["PCA_RIDGE_PLUS_GLN_PRUNED_24"] < 5.0
    assert lat_cf["speedup_461_154d_over_pruned24_wire_only"] > 10.0

    # Neural fusion + transfer present
    nf = rec["neural_beholder_fusion_and_transfer"]
    assert set(nf["cohorts"].keys()) == {"nb43", "inky"}
    assert "Transfer_Beholder_GLN24_pass_calibrated" in nf["cross_architecture_transfer_nb43_to_inky"]["splits"]["holdout"]["by_method"]

    # Basil OOD ECE & G1/G5 abstention audit present
    basil_ood = rec["banks_head_to_head"]["basil_1b"]["ood_calibration_and_abstention_audit"]
    assert "prefill_only" in basil_ood and "dual_clock" in basil_ood
    assert "GLN_PRUNED_24" in basil_ood["prefill_only"]["by_method"]
    assert "GLN_HNSLOPE_461" in basil_ood["prefill_only"]["by_method"]

    # EvalMath summary parity
    assert em == rec["evalmath_preflight_summary"]
    assert em["evalmath_preflight_unmodified"] is True
    assert em["n_contrasts"] == 8

    # MAM-02 frontier parity
    for sp in ("dev", "confirm"):
        fr = rec["latency_and_pareto_nb43"]["mam02_3d_frontiers_wire_reuse"]["terminal_failure"][sp]
        assert fr["coord_names"] == ["auroc", "one_minus_brier", "neg_cpu_ms_per_root"]
        for cinfo in fr["candidates"].values():
            assert abs(cinfo["mean_F"]["auroc"] - cinfo["meta"]["cohort_auroc"]) < 1e-4
            assert cinfo["mean_F"]["neg_cpu_ms_per_root"] < 0.0
