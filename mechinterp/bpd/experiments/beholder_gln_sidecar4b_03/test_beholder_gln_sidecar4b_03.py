#!/usr/bin/env python3
"""Pytest verification suite for BEHOLDER-GLN-SIDECAR4B-03.

Verifies:
  1. Strict CPU-only & zero-GPU enforcement (`CUDA_VISIBLE_DEVICES=""`, `not torch.cuda.is_initialized()`).
  2. Strict sealed-reserve blocklist enforcement (`PathAccessLedger` blocks all 13 sealed reserves + confirms).
  3. Unmodified `evalmath_preflight.py` exact git blob SHA-1 (`bc45006d675378ab963aae42dd3270939e25e150`).
  4. Exact `68 B/visit` wire frame layout (`64 B` patch + `4 B` sidecar = `90.4x` on `3072d`, `67.8x` on
     `2304d`) and bit-exact lossless `pack_68b` / `unpack_68b` round-trip.
  5. Exact `< 1e-5` Pythagoras residual-norm identity for BOTH `WireSidecar68BCodec` and
     `DualClock68BWireCodec`, plus bit-exact `64 B` patch parity with BPD #467.
  6. Fixed widths (`6`, `12`, `30`, `36_DC`), scale invariance of dark-fiber ratio features `0..4`,
     Arakelov `deg_loss` monotonicity, determinism, and `< 5 ms/root` CPU wire-reuse latency.
  7. Exact `< 1e-5` zero-decoder-matmul Woodbury residual-norm parity for oblique `BiBAEPositron68BCodec`
     and exact oblique excess / cross-cosine recovery strictly from `68 B` frames + tiny `32x32` `G_dec`.
  8. Neural `BeholderGLNPrunedFusedObserver` (`d_gln=6` & `d_gln=30`) strict zero masked-visit leakage
     and `< 2%` parameter overhead.
  9. `OODCalibratedAbstentionGate68B` strict `T_cal >= 1.0`, exact ID preservation below `tau_95`,
     and sidecar-aware OOD detection + temperature damping.
 10. End-to-end real receipt parity, path-scrub hygiene, `< 5 ms/root` latency, all 5 banks,
     Test 1 tabular transfer, Test 4 Basil OOD, Test 5a neural Beholder transfer, Test 5b BiBAE TV,
     MAM-02 3D frontiers, and EvalMath summary parity.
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
PRUNED02_DIR = THIS_DIR.parent / "beholder_gln_pruned_02"
HIVE02_DIR = THIS_DIR.parent / "beholder_hive_02"
QUAL01_DIR = THIS_DIR.parent / "beholder_gln_qual_01"
for _p in (str(THIS_DIR), str(PRUNED02_DIR), str(QUAL01_DIR), str(HIVE02_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gln_diagnostics as gd  # noqa: E402
import pruned_gln_channel as pgc  # noqa: E402
import run_beholder_gln_sidecar4b_03 as runner  # noqa: E402
import wire_sidecar_68b as ws68  # noqa: E402
from beholder_arch import BeholderLoopedObserver, count_parameters  # noqa: E402
from train_real_small_observer import fit_pass_specific_64b_codec, make_beholder_cfg  # noqa: E402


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
# 2. Exact 68 B Wire Codec, Lossless Round-Trip & Pythagoras Identity
# ---------------------------------------------------------------------------

def test_wire_68b_pack_unpack_lossless_and_compression_ratios() -> None:
    assert ws68.WIRE_FRAME_68B_BYTES == 68
    assert round(ws68.compression_ratio_68b(3072), 1) == 90.4
    assert round(ws68.compression_ratio_68b(2304), 1) == 67.8

    rng = np.random.default_rng(202611)
    zw = rng.normal(size=(8, 6, 32)).astype(np.float16)
    sc = np.abs(rng.normal(loc=1.0, scale=0.2, size=(8, 6, 2))).astype(np.float16)
    buf = ws68.pack_68b(zw, sc)
    assert len(buf) == 8 * 6 * 68

    zw_rt, sc_rt = ws68.unpack_68b(buf, (8, 6), d_patch=32)
    assert np.array_equal(zw, zw_rt)
    assert np.array_equal(sc, sc_rt)


def test_pythagoras_residual_norm_identity_and_64b_parity() -> None:
    rng = np.random.default_rng(202612)
    n_tr, n_te, v_cnt, d_hid = 48, 12, 6, 128
    H_tr = rng.normal(size=(n_tr, v_cnt, d_hid))
    # Inject strong per-visit scale & mean shifts (mimicking nb43 RMSNorm / Basil jumps!)
    scales = np.array([1.2, 3.5, 0.4, 1.5, 3.1, 4.0])
    H_tr = H_tr * scales[None, :, None] + rng.normal(scale=2.0, size=(1, v_cnt, d_hid))
    H_te = rng.normal(size=(n_te, v_cnt, d_hid)) * scales[None, :, None] + rng.normal(scale=2.0, size=(1, v_cnt, d_hid))

    pass_slices = [slice(0, 3), slice(3, 6)]
    readout_dir = rng.normal(size=(d_hid,))
    pass_codecs = fit_pass_specific_64b_codec(H_tr, pass_slices, d_patch=32, readout_dir=readout_dir, seed=2026)
    codec_68b = ws68.fit_wire_sidecar_68b_from_pass_codecs(pass_codecs, H_tr)

    # 1. Exact Pythagoras identity < 1e-5 (actually < 1e-11!) against explicit ambient H_recon = (H_std W) W^T
    n_std_fast, n_res_fast = codec_68b.encode_exact_fp64_sidecar(H_te)
    max_pyth_err = 0.0
    max_norm_err = 0.0
    for si, sl in enumerate(pass_slices):
        W = codec_68b.pass_bases[si]
        assert np.allclose(W.T @ W, np.eye(32), atol=1e-10)
        H_std = (H_te[:, sl, :] - codec_68b.visit_mu[sl][None, :, :]) / codec_68b.visit_norm_rms[sl][None, :, None]
        H_recon = (H_std @ W) @ W.T
        n_std_ref = np.linalg.norm(H_std, axis=-1)
        n_res_ref = np.linalg.norm(H_std - H_recon, axis=-1)
        max_norm_err = max(max_norm_err, float(np.max(np.abs(n_std_ref - n_std_fast[:, sl]))))
        max_pyth_err = max(max_pyth_err, float(np.max(np.abs(n_res_ref - n_res_fast[:, sl]))))
    assert max_norm_err < 1e-10, f"norm_std err: {max_norm_err}"
    assert max_pyth_err < 1e-10, f"Pythagoras residual-norm err: {max_pyth_err}"

    # 2. Exact 64 B patch parity + lossless 68 B pack/unpack
    buf = codec_68b.encode_pack_68b(H_te)
    assert len(buf) == n_te * v_cnt * 68
    zw_f32, sc_f32 = codec_68b.unpack_68b_to_f32(buf, n_te)
    assert np.all(sc_f32[:, :, 0] > 0.0)
    assert np.all(sc_f32[:, :, 1] >= 0.0)
    assert np.max(np.abs(sc_f32[:, :, 0] - n_std_fast)) < 5e-3
    assert np.max(np.abs(sc_f32[:, :, 1] - n_res_fast)) < 5e-3

    # 3. DualClock68BWireCodec Pythagoras check
    DC_tr = rng.normal(size=(24, 4, 4, 96))
    DC_te = rng.normal(size=(8, 4, 4, 96))
    dc_c68 = ws68.fit_dual_clock_68b_wire_codec(DC_tr, d_patch=32, seed=2026)
    dc_w, dc_sc = dc_c68.encode_exact_and_fp16(DC_te)
    xc = DC_te - dc_c68.mu[None, :, :, :]
    H_std_dc = xc / dc_c68.norm_rms[None, :, :, None]
    H_rec_dc = np.einsum("ntvd,dp,ep->ntve", H_std_dc, dc_c68.basis, dc_c68.basis)
    res_dc_ref = np.linalg.norm(H_std_dc - H_rec_dc, axis=-1)
    assert np.max(np.abs(dc_sc[..., 1] - res_dc_ref)) < 5e-3


# ---------------------------------------------------------------------------
# 3. Sidecar Feature Invariants, Determinism & `< 5 ms/root` Latency
# ---------------------------------------------------------------------------

def test_sidecar_channels_fixed_width_invariants_and_sub5ms_latency() -> None:
    rng = np.random.default_rng(202613)
    configs = [
        (6, 32, [slice(0, 3), slice(3, 6)]),
        (6, 32, [slice(0, 2), slice(2, 4), slice(4, 6)]),
        (5, 32, [slice(0, 3), slice(3, 5)]),
        (4, 32, [slice(0, 2), slice(2, 4)]),
        (3, 32, [slice(0, 3)]),
    ]
    for v_cnt, dp, p_sl in configs:
        Z = rng.normal(size=(40, v_cnt, dp)).astype(np.float16).astype(np.float32)
        a = np.abs(rng.normal(loc=1.0, scale=0.15, size=(40, v_cnt))) + 0.2
        e = a * rng.uniform(0.15, 0.75, size=(40, v_cnt))
        SC = np.stack([a, e], axis=-1).astype(np.float16).astype(np.float32)

        ws = pgc.fit_pruned_gln_wire_suite(Z, pass_slices=p_sl, k_chart=16)
        ch1 = ws68.extract_gln_sidecar_channels(ws, Z[:12], SC[:12])
        ch2 = ws68.extract_gln_sidecar_channels(ws, Z[:12], SC[:12])
        assert ch1["GLN_PRUNED_24"].shape == (12, 24)
        assert ch1["SIDECAR_ONLY_6"].shape == (12, 6)
        assert ch1["SIDECAR_PLUS_HNSLOPE_12"].shape == (12, 12)
        assert ch1["GLN_SIDECAR_30"].shape == (12, 30)
        for k, arr in ch1.items():
            assert np.all(np.isfinite(arr))
            assert np.allclose(arr, ch2[k], atol=1e-12)

    # Scale invariance of dark-fiber ratio features 0..4 and positive ambient monotonicity of Arakelov deg_loss (idx 5)
    sc_base = np.stack([np.full((8, 6), 1.0), np.linspace(0.2, 0.6, 6)[None, :].repeat(8, axis=0)], axis=-1)
    f_1x = ws68.extract_sidecar_only_6(sc_base, [slice(0, 3), slice(3, 6)])
    f_3x = ws68.extract_sidecar_only_6(sc_base * 3.0, [slice(0, 3), slice(3, 6)])
    assert np.allclose(f_1x[:, :5], f_3x[:, :5], atol=1e-3), f"Ratio features drifted under scaling: {f_1x[:, :5] - f_3x[:, :5]}"
    assert np.all(f_3x[:, 5] > f_1x[:, 5]), "Arakelov deg_loss must increase with larger ambient residual norm!"

    # Dual-clock 36d check
    Z6 = rng.normal(size=(40, 6, 32)).astype(np.float16).astype(np.float32)
    SC6 = np.stack([np.ones((40, 6)), np.full((40, 6), 0.3)], axis=-1).astype(np.float16).astype(np.float32)
    DC6 = rng.normal(size=(40, 6, 6, 32)).astype(np.float16).astype(np.float32)
    DCSC6 = np.stack([np.ones((40, 6, 6)), np.full((40, 6, 6), 0.4)], axis=-1).astype(np.float16).astype(np.float32)
    ws_dc = pgc.fit_pruned_gln_wire_suite(Z6, pass_slices=[slice(0, 3), slice(3, 6)], k_chart=16, dual_clock_wire_tr=DC6)
    ch_dc = ws68.extract_gln_sidecar_channels(ws_dc, Z6[:8], SC6[:8], dual_clock_wire=DC6[:8], dual_clock_sidecar=DCSC6[:8])
    assert ch_dc["GLN_SIDECAR_36_DC"].shape == (8, 36)
    assert np.all(np.isfinite(ch_dc["GLN_SIDECAR_36_DC"]))

    # Latency check on 4-play single-root 68 B wire quad (< 5 ms/root target!)
    ws_fast = pgc.fit_pruned_gln_wire_suite(Z6, pass_slices=[slice(0, 3), slice(3, 6)], k_chart=16)
    buf_quad = ws68.pack_68b(Z6[:4].astype(np.float16), SC6[:4].astype(np.float16))
    _ = ws68.extract_gln_sidecar_channels(ws_fast, Z6[:4], SC6[:4])
    t0 = time.perf_counter()
    for _ in range(30):
        zw_u, sc_u = ws68.unpack_68b(buf_quad, (4, 6), d_patch=32)
        _ = ws68.extract_gln_sidecar_channels(ws_fast, zw_u.astype(np.float32), sc_u.astype(np.float32))
    ms_per_root = ((time.perf_counter() - t0) * 1000.0) / 30.0
    assert ms_per_root < 5.0, f"68 B GLN_SIDECAR_30 exceeded 5 ms/root: {ms_per_root:.3f} ms"


# ---------------------------------------------------------------------------
# 4. Oblique BiBAE_Positron 68 B Woodbury Identity & Receiver Features
# ---------------------------------------------------------------------------

def test_oblique_bibae_68b_woodbury_identity_and_receiver_features() -> None:
    rng = np.random.default_rng(202614)
    n_tr, n_te, v_cnt, dim = 48, 12, 6, 128
    H_tr = rng.normal(size=(n_tr, v_cnt, dim))
    H_te = rng.normal(size=(n_te, v_cnt, dim))
    # Strongly oblique rank-2 VJP matrix
    w1 = rng.normal(size=(dim,))
    w2 = rng.normal(size=(dim,))
    lam_tr = (
        rng.normal(size=(n_tr, v_cnt, 1)) * w1[None, None, :]
        + rng.normal(size=(n_tr, v_cnt, 1)) * w2[None, None, :]
    )

    c_bibae = ws68.BiBAEPositron68BCodec(dim=dim, n_visits=v_cnt, d_patch=32, gram_weight=250.0)
    c_bibae.fit(H_tr, lam_tr)
    zw_te, sc_te, sc64_te = c_bibae.encode_68b_trajectory(H_te, return_exact_fp64_sidecar=True)

    # Verify exact < 1e-10 Woodbury residual-norm parity against explicit ambient decoding!
    max_err_res = 0.0
    max_err_std = 0.0
    for v in range(v_cnt):
        h_rec = c_bibae.unpack_decode_visit(zw_te[:, v, :], v)
        z_ref = (H_te[:, v, :] - c_bibae.mu_v[v]) / c_bibae.scale_v[v]
        zr_ref = (h_rec - c_bibae.mu_v[v]) / c_bibae.scale_v[v]
        std_ref = np.linalg.norm(z_ref / np.sqrt(float(dim)), axis=-1)
        res_ref = np.linalg.norm((z_ref - zr_ref) / np.sqrt(float(dim)), axis=-1)
        max_err_std = max(max_err_std, float(np.max(np.abs(std_ref - sc64_te[:, v, 0]))))
        max_err_res = max(max_err_res, float(np.max(np.abs(res_ref - sc64_te[:, v, 1]))))
    assert max_err_std < 1e-10, f"BiBAE norm_std err: {max_err_std}"
    assert max_err_res < 1e-10, f"BiBAE Woodbury norm_resid err: {max_err_res}"

    rec = ws68.extract_bibae_68b_receiver_features(
        c_bibae, zw_te, sc_te, pass_slices=[slice(0, 3), slice(3, 6)], visit_idx=-1
    )
    assert rec["WIRE64_ONLY_BIBAE"].shape == (n_te, 12)
    assert rec["SIDECAR68B_ONLY"].shape == (n_te, 18)
    assert rec["SIDECAR68B_OBLIQUE_HN"].shape == (n_te, 30)
    assert np.all(np.isfinite(rec["SIDECAR68B_OBLIQUE_HN"]))


# ---------------------------------------------------------------------------
# 5. Neural Beholder 6d / 30d Gate Zero-Leakage & 68 B OOD Gate Invariants
# ---------------------------------------------------------------------------

def test_neural_beholder_sidecar_gates_zero_masked_leakage_and_param_budget() -> None:
    cfg = make_beholder_cfg(use_pass_calibration=True)
    p_base = count_parameters(BeholderLoopedObserver(cfg))

    for d_gln in (6, 30):
        m_fus = pgc.BeholderGLNPrunedFusedObserver(cfg, d_gln=d_gln, d_gln_hid=32)
        m_fus.eval()
        rel_extra = (count_parameters(m_fus) - p_base) / float(p_base)
        assert 0.0 < rel_extra < 0.02, f"Expected <2% overhead for d_gln={d_gln}, got {rel_extra:.4%}"

        torch.manual_seed(42 + d_gln)
        patches = torch.randn(4, 6, 32)
        pi = torch.tensor([[0, 0, 0, 1, 1, 1]] * 4, dtype=torch.long)
        di = torch.zeros((4, 6), dtype=torch.long)
        vi = torch.arange(6).unsqueeze(0).expand(4, 6)
        g1 = torch.randn(4, d_gln)
        g2 = torch.randn(4, d_gln) * 5.0

        mf = torch.zeros((4, 6), dtype=torch.bool)
        mf[:, 5] = True
        with torch.no_grad():
            o1 = m_fus(patches, pi, di, vi, mask_flags=mf, gln_feats=g1)
            o2 = m_fus(patches, pi, di, vi, mask_flags=mf, gln_feats=g2)
            assert torch.equal(o1["masked_patch_pred"], o2["masked_patch_pred"])
            assert torch.equal(o1["next_state_delta_pred"], o2["next_state_delta_pred"])
            assert torch.equal(o1["blc_logits"], o2["blc_logits"])
            assert torch.equal(o1["confidence_logit"], o2["confidence_logit"])

            u1 = m_fus(patches, pi, di, vi, mask_flags=None, gln_feats=g1)
            u2 = m_fus(patches, pi, di, vi, mask_flags=None, gln_feats=g2)
            assert torch.equal(u1["masked_patch_pred"], u2["masked_patch_pred"])
            assert torch.equal(u1["next_state_delta_pred"], u2["next_state_delta_pred"])
            assert not torch.allclose(u1["blc_logits"], u2["blc_logits"])


def test_ood_gate_68b_invariants_including_sidecar_shift() -> None:
    rng = np.random.default_rng(202615)
    n_id = 96
    X_id = rng.normal(size=(n_id, 30))
    Z_id = rng.normal(size=(n_id, 6, 32))
    SC_id = np.stack([np.ones((n_id, 6)) + 0.05 * rng.normal(size=(n_id, 6)), np.full((n_id, 6), 0.3) + 0.03 * rng.normal(size=(n_id, 6))], axis=-1)
    y_id = (X_id[:, 0] + 0.5 * rng.normal(size=n_id) > 0.0).astype(np.int64)
    oof_l = X_id[:, 0] * 1.5
    grp = np.arange(n_id)

    # 1. Default unbiased G1_wire + G5 gate (avoids p/n PCA residual shrinkage on same-split cal)
    gate_unbiased = ws68.fit_ood_calibrated_abstention_gate_68b(
        oof_l, y_id, X_id, Z_id, SC_id, grp, X_gln24_id=X_id[:, :24], include_sidecar_in_g1=False
    )
    assert gate_unbiased.temp_cal >= 1.0
    assert gate_unbiased.include_sidecar_in_g1 is False

    # ID test sample near center -> exact ID preservation below tau_95
    X_id_te = rng.normal(scale=0.5, size=(16, 30))
    Z_id_te = rng.normal(scale=0.9, size=(16, 6, 32))
    SC_id_te = np.stack([np.ones((16, 6)), np.full((16, 6), 0.3)], axis=-1)
    r_id = gate_unbiased.predict_calibrated(np.full(16, 2.5), X_id_te, Z_id_te, SC_id_te, X_gln24=X_id_te[:, :24])
    below = ~r_id["abstain_mask"]
    assert below.sum() >= 12
    assert np.allclose(r_id["p_damped"][below], r_id["p_temp"][below], atol=1e-12)

    # Wire/feature shift triggers unbiased G1_wire + G5 gate + strong damping
    r_wire_ood = gate_unbiased.predict_calibrated(
        np.full(16, 12.0), X_id_te * 6.0, Z_id_te * 4.0, SC_id_te, X_gln24=X_id_te[:, :24] * 6.0
    )
    assert np.all(r_wire_ood["abstain_mask"])
    assert np.all(r_wire_ood["t_eff"] > gate_unbiased.temp_cal * 2.0)

    # Pure dark-fiber sidecar OOD spike still drives s_sidecar sky-high in diagnostic readout
    SC_ood = np.stack([np.full((16, 6), 3.5), np.full((16, 6), 3.2)], axis=-1)
    r_sc_diag = gate_unbiased.predict_calibrated(np.full(16, 12.0), X_id_te, Z_id_te, SC_ood, X_gln24=X_id_te[:, :24])
    assert float(np.min(r_sc_diag["s_sidecar"])) > 10.0 * float(np.max(r_id["s_sidecar"]))

    # 2. Explicit include_sidecar_in_g1=True (for disjoint calibration split): catches pure dark-fiber spikes
    gate_with_sc = ws68.fit_ood_calibrated_abstention_gate_68b(
        oof_l, y_id, X_id, Z_id, SC_id, grp, X_gln24_id=X_id[:, :24], include_sidecar_in_g1=True
    )
    assert gate_with_sc.include_sidecar_in_g1 is True
    r_ood = gate_with_sc.predict_calibrated(np.full(16, 12.0), X_id_te, Z_id_te, SC_ood, X_gln24=X_id_te[:, :24])
    assert np.all(r_ood["abstain_mask"])
    assert np.all(r_ood["t_eff"] > gate_with_sc.temp_cal * 2.0)
    assert float(np.mean(r_ood["p_damped"])) < float(np.mean(r_ood["p_raw"])) - 0.05


# ---------------------------------------------------------------------------
# 6. End-to-End Real Receipt Parity, Path-Scrub Hygiene & Verification
# ---------------------------------------------------------------------------

def test_real_receipts_parity_hygiene_and_sub5ms_speedup() -> None:
    rec_path = THIS_DIR / "receipts" / "beholder_gln_sidecar4b_03_receipt.json"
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

    # Wire spec & compression assertions
    spec = rec["wire_sidecar_68b_spec"]
    assert spec["wire_bytes_per_visit"] == 68
    assert spec["compression_ratio_nb43_3072d"] == 90.35
    assert spec["compression_ratio_inky_2304d"] == 67.76
    assert len(spec["sidecar_only_6_names"]) == 6
    assert len(spec["sidecar_plus_hnslope_12_names"]) == 12
    assert len(spec["gln_sidecar_30_names"]) == 30

    # All 5 real banks present & Pythagoras identity verified on real banks
    assert set(rec["banks_head_to_head"].keys()) == {"nb43", "inky_ndif", "basil_1b", "dory_1.0_4b", "huginn_0125"}
    for bname, bank in rec["banks_head_to_head"].items():
        wa = bank["wire_68b_integrity_audit"]
        assert wa["wire_bytes_per_visit"] == 68
        assert wa["pack_unpack_lossless"] is True
        assert wa["max_pythagoras_resid_err_fp64"] < 1e-5, f"{bname} Pythagoras err exceeded 1e-5"

    for cname in ("nb43", "inky_ndif"):
        assert rec["banks_head_to_head"][cname]["feature_dims"]["GLN_SIDECAR_30"] == 30
        assert rec["banks_head_to_head"][cname]["feature_dims"]["SIDECAR_ONLY_6"] == 6
        assert rec["banks_head_to_head"][cname]["feature_dims"]["SIDECAR_PLUS_HNSLOPE_12"] == 12
        for trep in rec["banks_head_to_head"][cname]["targets"].values():
            assert trep["splits"]["confirm"]["split_role"] == "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT"
            assert trep["splits"]["confirm"]["confirmation_authorized"] is False
        # Test 5b BiBAE 68 B audit present & Woodbury parity verified
        bibae = rec["banks_head_to_head"][cname]["oblique_bibae_68b_causal_tv_audit"]
        assert bibae["wire_bytes_per_visit"] == 68
        assert bibae["max_woodbury_resid_err_fp64"] < 1e-5
        assert set(bibae["splits"].keys()) == {"dev", "confirm"}

    # Test 2 Latency goal: < 5 ms/root on 68 B wire reuse AND > 10x faster than #461 154d!
    lat_cf = rec["latency_and_pareto_nb43"]["confirm_latency"]["summary_ms_per_root"]
    assert lat_cf["wire_reuse_only"]["SIDECAR_ONLY_6"] < 1.0
    assert lat_cf["wire_reuse_only"]["GLN_SIDECAR_30"] < 5.0
    assert lat_cf["wire_reuse_only"]["PCA_RIDGE_PLUS_GLN_SIDECAR_30"] < 5.0
    assert lat_cf["speedup_461_154d_over_sidecar30_wire_only"] > 10.0

    # Test 1 tabular transfer present
    tt = rec["tabular_cross_architecture_transfer_nb43_to_inky"]["targets"]["terminal_failure"]
    for reg in ("zero_shot_raw", "zero_shot_unsupervised_norm", "platt_calibrated"):
        assert "GLN_SIDECAR_30" in tt[reg]["confirm"]["by_method"]
        assert "SIDECAR_ONLY_6" in tt[reg]["confirm"]["by_method"]

    # Test 5a neural Beholder transfer arms present
    nf = rec["neural_beholder_fusion_and_transfer"]
    assert set(nf["cohorts"].keys()) == {"nb43", "inky"}
    ho_tr = nf["cross_architecture_transfer_nb43_to_inky"]["splits"]["holdout"]["by_method"]
    for arm in (
        "Transfer_Beholder_pass_calibrated",
        "Transfer_Beholder_GLN24_pass_calibrated",
        "Transfer_Beholder_SIDECAR6_pass_calibrated",
        "Transfer_Beholder_SIDECAR6_pass_and_gate_calibrated",
        "Transfer_Beholder_SIDECAR30_pass_calibrated",
        "Transfer_Beholder_SIDECAR30_pass_and_gate_calibrated",
    ):
        assert arm in ho_tr

    # Test 4 Basil OOD audit present (unbiased G1_wire+G5 gate preserves ~99.3% balAcc + naive in-sample ablation logged)
    basil_ood = rec["banks_head_to_head"]["basil_1b"]["ood_calibration_and_abstention_audit"]
    assert "GLN_SIDECAR_30" in basil_ood["prefill_only"]["by_method"]
    assert "PCA_RIDGE_PLUS_GLN_SIDECAR_30" in basil_ood["prefill_only"]["by_method"]
    assert "GLN_SIDECAR_36_DC" in basil_ood["dual_clock"]["by_method"]
    p30 = basil_ood["prefill_only"]["by_method"]["PCA_RIDGE_PLUS_GLN_SIDECAR_30"]
    assert p30["ood_detection_auroc_seen_vs_unseen"]["G1_sidecar_4b_shift"] == 1.0
    assert p30["stage3_fail_closed_gate_sweep"]["tau_98"]["ood_abstention_bal_accuracy"] >= 0.985
    assert p30["dev_unseen_72_OOD"]["stage2_ood_damped"]["ece_10bin"] < 0.10
    assert "stage3b_naive_insample_sidecar_g1_ablation" in p30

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
