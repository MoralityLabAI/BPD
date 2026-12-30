#!/usr/bin/env python3
"""Pytest verification suite for NTH-NEST-WIRE20-01 (`Wire-20` 20 B & `Wire-2.0` 72 B).

Strictly CPU-only, zero local absolute paths, verifying:
  1. CPU-only execution envelope & zero CUDA initialization
  2. Sealed-reserve blocklist across all 13 reserves + unauthorized confirm/sealed paths
  3. Bit-exact 20 B (`WIRE-20`) & 72 B (`WIRE-2.0`) pack/unpack lossless round-trips & Pythagoras identity
  4. Exact GL(r) x R^r affine invariance (`<= 1e-11`) of contragredient witness `W_aff`
  5. Hierarchical N-th degree nesting clock (`nest_phase`) fp16 round-trip & monotonicity
  6. Shared-chart `Q_shared` orthonormality, pass-orthogonal complement, & causal prefix isolation
  7. Disjoint K-fold OOF `p/n` shrinkage cure (synthetic + real `Basil` / `Dory` receipt proof)
  8. `TGR-OMEGA-20` minimax variable wire allocator & Beholder-Hive `50B` economics
  9. Sub-5 ms/root single-thread CPU receiver speed for `WIRE-20`
 10. Real-bank receipt completeness, dual MAM-02 certified dominance, & unmodified EvalMath preflight
 11. Zero local path leaks across all `.py`, `.md`, and `.json` files in `wire20/`
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

torch.set_num_threads(1)

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import wire20_codec as wc  # noqa: E402
import wire20_eval as we  # noqa: E402

RECEIPT_PATH = THIS_DIR / "receipts" / "wire20_real_banks_receipt.json"


def _make_synthetic_bank(n: int = 80, v: int = 6, d: int = 96, seed: int = 20261230):
    rng = np.random.default_rng(seed)
    roots = np.repeat(np.arange(n // 4), 4)
    y = (np.arange(n) % 2).astype(np.int64)
    H = rng.standard_normal((n, v, d)).astype(np.float32) * 0.5
    sig = rng.standard_normal((v, d)).astype(np.float32) * 0.45
    H[y == 1] += sig[None, :, :]
    for vi in range(1, v):
        H[:, vi, :] += 0.6 * H[:, vi - 1, :]
    return H, y, roots


def test_cpu_only_and_zero_cuda_initialization() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert not torch.cuda.is_initialized()
    assert RECEIPT_PATH.is_file(), "Real-bank receipt missing"
    r = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    env = r["execution_envelope"]
    assert env["device"] == "cpu"
    assert env["gpu_vram_mib"] == 0.0
    assert env["torch_cuda_initialized"] is False
    assert env["paid_compute_usd"] == 0.0
    assert env["confirmation_authorized"] is False
    assert env["centipede_confirm_label"] == "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT"


def test_sealed_reserve_blocklist_all_13_and_unauthorized_confirm() -> None:
    assert len(we.PROTECTED_SEALED_RESERVES_13) == 13
    ledger = we.PathAccessLedger()
    for token in we.PROTECTED_SEALED_RESERVES_13:
        with pytest.raises(we.SealedReserveViolationError):
            ledger.check_and_record(Path("archive") / f"{token}.npz")
    for bad_name in ("confirm_seen_72.npz", "custom_sealed_eval.npz", "sealed_holdout.json"):
        with pytest.raises(we.SealedReserveViolationError):
            ledger.check_and_record(Path("archive") / bad_name)

    # Explicitly published Centipede holdouts are allowed (with confirmation_authorized=False)
    clean_ledger = we.PathAccessLedger()
    clean_ledger.check_and_record(Path("nb43") / "nb43_full_confirm_confirm.npz")
    clean_ledger.check_and_record(Path("inky_ndif") / "inky_ndif_full_confirm.npz")
    assert clean_ledger.sealed_reads == 0

    r = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert r["execution_envelope"]["protected_sealed_reserves_count"] == 13
    assert r["execution_envelope"]["protected_sealed_reserves_reads"] == 0


def test_wire20_20b_and_wire20_v2_72b_lossless_pack_unpack() -> None:
    H, y, roots = _make_synthetic_bank(n=80, v=6, d=96)
    pass_slices = [slice(0, 3), slice(3, 6)]

    c20 = wc.fit_wire20_codec(H[:60], y[:60], pass_slices, k_shared=12, groups=roots[:60])
    a20 = wc.verify_wire20_roundtrip_and_pythagoras(c20, H[60:])
    assert a20["wire_bytes_per_visit"] == 20
    assert a20["pack_unpack_lossless"] is True
    assert a20["max_pythagoras_resid_err_fp64"] < 1e-10
    buf20 = c20.encode_pack(H[60:])
    assert len(buf20) == 20 * 6 * 20
    f20 = c20.unpack_to_f32(buf20, 20)
    assert f20.shape == (20, 6, 10)
    assert wc.extract_wire20_features(f20, pass_slices, include_w_aff=True).shape == (20, 25)
    assert wc.extract_wire20_features(f20, pass_slices, include_w_aff=False).shape == (20, 20)

    cv2 = wc.fit_wire20_v2_codec(H[:60], y[:60], pass_slices, groups=roots[:60])
    av2 = wc.verify_wire20_v2_roundtrip_and_pythagoras(cv2, H[60:])
    assert av2["wire_bytes_per_visit"] == 72
    assert av2["pack_unpack_lossless"] is True
    assert av2["max_pythagoras_resid_err_fp64"] < 1e-10
    bufv2 = cv2.encode_pack(H[60:])
    assert len(bufv2) == 20 * 6 * 72

    # Exact compression ratios
    assert round(wc.compression_ratio(3072, wc.WIRE20_BYTES), 2) == 307.2
    assert round(wc.compression_ratio(2304, wc.WIRE20_BYTES), 2) == 230.4
    assert round(wc.WIRE11_BYTES / wc.WIRE20_BYTES, 2) == 3.4


def test_w_aff_exact_gl_affine_invariance() -> None:
    res = wc.verify_w_aff_gl_invariance(n_trials=50, r_chart=12, cond_target=10.0, seed=20261230)
    assert res["pass"] is True
    assert res["max_abs_diff_fp64"] <= 1e-11

    r = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    nb_gl = r["test1_nb43_and_frontiers"]["nb43_bank"]["w_aff_gl_invariance_audit"]
    assert nb_gl["pass"] is True
    assert nb_gl["max_abs_diff_fp64"] <= 1e-11


def test_nth_degree_nesting_clock_roundtrip() -> None:
    for radices in ((6,), (2, 3), (3, 2), (6, 2, 3), (2, 3, 2, 4)):
        prev = -1.0
        # Walk all lexicographic coordinates up to 4 levels
        total = int(np.prod(radices))
        for flat_i in range(total):
            rem = flat_i
            coords = []
            for rad in reversed(radices):
                coords.append(rem % rad)
                rem //= rad
            coords_t = tuple(reversed(coords))
            ph = wc.encode_nest_phase(coords_t, radices)
            assert 0.0 < ph < 1.0
            assert ph > prev, f"Non-monotone nesting phase at {coords_t} for {radices}"
            prev = ph
            ph16 = float(np.float16(ph))
            assert wc.decode_nest_phase(ph16, radices) == coords_t


def test_shared_chart_orthonormality_and_causal_prefix_isolation() -> None:
    H, y, roots = _make_synthetic_bank(n=80, v=6, d=96)
    pass_slices = [slice(0, 3), slice(3, 6)]
    bc = wc.fit_shared_and_residual_bases(H[:60], pass_slices, k_shared=16, k_orth=16)
    assert bc["max_orthonorm_err"] < 1e-12
    Qs = bc["Q_shared"]
    for Qo in bc["pass_orth_bases"]:
        assert float(np.max(np.abs(Qs.T @ Qo))) < 1e-12

    # Causal prefix isolation: perturbing visits 3..5 MUST NOT alter v0..v2 prefix wire frames!
    H_pert = H[60:].copy()
    H_pert[:, 3:, :] += 50.0
    c_pref = wc.fit_wire20_codec(H[:60, :3, :], y[:60], [slice(0, 3)], k_shared=12, groups=roots[:60])
    b_orig = c_pref.encode_pack(H[60:, :3, :])
    b_pert = c_pref.encode_pack(H_pert[:, :3, :])
    assert b_orig == b_pert


def test_disjoint_oof_cures_pn_shrinkage_synthetic_and_real() -> None:
    # Synthetic small-N (N=48, D=128) proof: disjoint OOF dark-fiber matches held-out ID better than in-sample
    H, y, roots = _make_synthetic_bank(n=96, v=4, d=128)
    pass_slices = [slice(0, 2), slice(2, 4)]
    c20, oof_f, diag = wc.cross_fit_wire20_train_oof(H[:48], y[:48], roots[:48], pass_slices, k_shared=8, n_folds=4)
    ev_f, _, _ = c20.encode_exact_and_fp16(H[48:])
    r_ev = float(np.mean(ev_f[:, :, 1] / (ev_f[:, :, 0] + 1e-6)))
    err_oof = abs(r_ev - diag["mean_dark_frac_disjoint_oof"])
    err_ins = abs(r_ev - diag["mean_dark_frac_insample"])
    assert err_oof < err_ins, f"Disjoint OOF should beat in-sample residual bias: {err_oof} vs {err_ins}"

    # Real Basil-1B receipt proof: disjoint-OOF WIRE-20 & WIRE-2.0 cure naive 32d PCA gate collapse!
    r = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    pf_gate = r["test4_basil_1b_ood_and_abstention"]["ood_calibration_and_abstention_audit"]["prefill_only"]["by_method"]
    naive_id = pf_gate["WIRE_1_1_NAIVE_INSAMPLE_SC"]["fail_closed_gate_sweep"]["tau_95"]["id_retention_dev_seen"]
    w20_id = pf_gate["WIRE_20"]["fail_closed_gate_sweep"]["tau_95"]["id_retention_dev_seen"]
    v2_id = pf_gate["WIRE_2_0"]["fail_closed_gate_sweep"]["tau_95"]["id_retention_dev_seen"]
    assert naive_id < 0.55, f"Expected naive in-sample 32d shrinkage collapse (<0.55), got {naive_id}"
    assert w20_id >= 0.95, f"Expected disjoint-OOF WIRE-20 ID retention >= 0.95, got {w20_id}"
    assert v2_id >= 0.95, f"Expected disjoint-OOF WIRE-2.0 ID retention >= 0.95, got {v2_id}"


def test_omega20_minimax_allocator_and_hive_economics() -> None:
    weights = [0.9, 0.5, 1.3, 1.4, 0.5, 1.4]
    for budget in (120, 240, 408):
        alloc = wc.allocate_wire_budget_omega20(budget, weights)
        bpv = alloc["bytes_per_visit_omega20"]
        assert sum(bpv) == budget
        assert all(b % 2 == 0 for b in bpv)
        # Wall visits (v2, v3, v5) receive strictly more bytes than smooth interior visits (v1, v4)
        assert min(bpv[2], bpv[3], bpv[5]) > max(bpv[1], bpv[4])
        assert alloc["minimax_distortion_reduction_pct"] > 15.0

    H, y, roots = _make_synthetic_bank(n=64, v=6, d=64)
    om = wc.fit_omega20_variable_codec(H[:48], y[:48], [slice(0, 3), slice(3, 6)], total_trajectory_bytes=120, groups=roots[:48])
    buf = om.encode_pack(H[48:])
    assert len(buf) == 16 * 120
    feats = om.unpack_to_features(buf, 16)
    assert feats.shape[0] == 16 and np.isfinite(feats).all()

    econ = wc.compute_beholder_hive_economics()
    w20_row = [p for p in econ["protocols"] if p["bytes_per_visit_patch"] == 20][0]
    assert w20_row["scales"]["50B"]["tb_decimal"] == 1.0
    assert w20_row["scales"]["50B"]["fits_single_2tb_nvme"] is True
    assert w20_row["compression_vs_nb43_3072d_fp16"] == 307.2


def test_wire20_sub_5ms_cpu_receiver_speed() -> None:
    H, y, roots = _make_synthetic_bank(n=64, v=6, d=128)
    pass_slices = [slice(0, 3), slice(3, 6)]
    c20 = wc.fit_wire20_codec(H[:48], y[:48], pass_slices, k_shared=16, groups=roots[:48])
    buf = c20.encode_pack(H[48:52])  # 1 root = 4 plays
    _ = wc.extract_wire20_features(c20.unpack_to_f32(buf, 4), pass_slices, include_w_aff=True)
    t0 = time.perf_counter()
    for _ in range(50):
        f = c20.unpack_to_f32(buf, 4)
        _ = wc.extract_wire20_features(f, pass_slices, include_w_aff=True)
    ms_per_root = ((time.perf_counter() - t0) * 1000.0) / 50.0
    assert ms_per_root < 5.0, f"WIRE-20 receiver latency {ms_per_root:.3f} ms/root >= 5 ms"

    r = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert r["test1_nb43_and_frontiers"]["latency_dev"]["wire_reuse_ms_per_root"]["WIRE_20"] < 5.0
    assert r["test1_nb43_and_frontiers"]["latency_confirm"]["wire_reuse_ms_per_root"]["WIRE_20"] < 5.0


def test_real_receipt_completeness_and_evalmath_verdicts() -> None:
    r = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert r["execution_envelope"]["allowed_input_files_read_count"] == 16
    assert set(r["test3_tiny_n_banks"].keys()) == {"inky_ndif", "dory_1.0_4b", "huginn_0125"}

    # Dual MAM-02 frontiers: WIRE_20 & WIRE_2_0 on certified global frontier on 6/6 target x splits
    for fk in ("mam02_latency_3d_frontier", "mam02_byte_aware_3d_frontier"):
        for tn in ("terminal_failure", "premature_convergence", "margin_regression"):
            for sp in ("dev", "confirm"):
                fr = r["test1_nb43_and_frontiers"][fk][tn][sp]
                assert "WIRE_20" in fr["certified_global_frontier"]
                assert "WIRE_2_0" in fr["certified_global_frontier"]
                assert "WIRE_20" in fr["candidates"]["WIRE_1_1"]["certified_dominated_by"]
                assert "WIRE_20" in fr["candidates"]["WIRE_1_0"]["certified_dominated_by"]

    # Unmodified EvalMath preflight audit
    em = r["test6_evalmath_preflight"]
    assert em["evalmath_preflight_git_blob_sha1"] == "9c9b8bf2cd042c86cde34dfa2032adbeecbcd33d"
    assert em["n_contrasts"] == 7
    assert em["all_confirmation_authorized_false"] is True
    for cv in em["contrasts"].values():
        assert cv["strict_exit_code"] in (0, 2)
        assert cv["confirmation_authorized"] is False


def test_zero_local_path_leaks_across_all_deliverables() -> None:
    checked = 0
    for ext in ("*.py", "*.md", "*.json"):
        for fp in THIS_DIR.rglob(ext):
            if "__pycache__" in fp.parts:
                continue
            we.assert_hygiene_no_local_paths(fp.read_text(encoding="utf-8"))
            checked += 1
    assert checked >= 5
    assert not torch.cuda.is_initialized()
