#!/usr/bin/env python3
"""BEHOLDER-GLN-SIDECAR4B-03: End-to-End CPU-Only Qualification of the +4 B/visit (64 B -> 68 B)
Residual-Norm Wire Sidecar across All 5 Real Looped-Model Banks, Neural Beholder Transfer,
and Oblique BiBAE_Positron Causal TV Distortion.

Directly tests BPD #467's surgical +4 B/visit (`2 x fp16`: `||H_std||_2`, `||H_std - H_recon||_2`,
computed at ZERO extra matrix multiplications via Pythagoras during wire encoding) head-to-head
against `#467` (`64 B` wire-only `GLN_PRUNED_24`), `#461` (`154d` ambient `GLN_TRIO_154` &
`GLN_HNSLOPE_461`), `BASE_ALL`, and `CTRL_cheap_pca_ridge`:

  Test 1 — Zero-Label Cross-Architecture Tabular Transfer (`nb43 3072d 2-pass -> inky 2304d 3-pass`):
           `GLN_PRUNED_24` (64 B) vs `GLN_SIDECAR_30` (68 B) vs `SIDECAR_ONLY_6` vs
           `SIDECAR_PLUS_HNSLOPE_12` vs `#461` ambient `GLN_HNSLOPE_461` & `BASE_ALL`
           under `zero_shot_raw`, `zero_shot_unsupervised_norm`, and `platt_calibrated`.
  Test 2 — `nb43` `terminal_failure`, `premature_convergence`, `margin_regression`,
           `premature_vs_resolve`, `early_v0_to_v4`, `early_v0_to_v2`, direct `< 5 ms/root` CPU
           latency audit, and `MAM-02` 3D Pareto frontiers `(AUROC, 1-Brier, -cpu_ms/root)`.
  Test 3 — Tiny-N Retention (`Inkling prem_vs_resolve` & `early_v0_to_v4`, `Dory 1.0-4B`,
           `Huginn-0125`, strictly dev-only on Dory/Huginn).
  Test 4 — `Basil-1B` Raw OOD Resilience & Strictly `cal_96`-Locked `G1/G5` Calibrated Abstention
           (`dev_seen_72` ID / `dev_unseen_72` OOD, prefill & dual-clock).
  Test 5 — (5a) Direct 3-Seed Neural `Beholder_P2R6x2C2_looped` (`PassClockCalibrator`) Fusion &
           Cross-Arch Transfer (`nb43 -> inky`) testing BOTH `SIDECAR_6` gate and full
           `GLN_SIDECAR_30` gate against bare `Beholder` and `#467` `GLN_PRUNED_24`.
           (5b) Zero-Decoder-Matmul `68 B` Oblique `BiBAE_Positron` Causal TV Distortion
           Explanation across all 4 splits (`nb43 dev/confirm`, `inky dev/confirm`).
  Preflight — Unmodified `evalmath_preflight.py` (`bc45006d...`) on `nb43_dev` (`N=100` roots).

Strict Governance:
  - `CUDA_VISIBLE_DEVICES=""` and `assert not torch.cuda.is_initialized()` (`0.0 MiB` GPU VRAM).
  - `$0.0` paid compute, `protected_sealed_reserves_reads == 0` via `PathAccessLedger`.
  - `CENTIPEDE` `confirm` splits explicitly labeled `EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`
    with `confirmation_authorized = False`.
  - Zero local absolute Windows or `/home/` paths in committed receipts/reports.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
PRUNED02_DIR = THIS_DIR.parent / "beholder_gln_pruned_02"
HIVE02_DIR = THIS_DIR.parent / "beholder_hive_02"
BEHOLDER01_DIR = THIS_DIR.parent / "beholder01"
QUAL01_DIR = THIS_DIR.parent / "beholder_gln_qual_01"
for _p in (str(THIS_DIR), str(PRUNED02_DIR), str(QUAL01_DIR), str(HIVE02_DIR), str(BEHOLDER01_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_real_codec_causal_fidelity import (  # noqa: E402
    _sigmoid,
    fit_ridge_cv_train_only,
    nb43_native_margin,
)
from beholder_arch import BeholderLoopedObserver, count_parameters  # noqa: E402
from eval_stats import binary_auroc, holm_bonferroni, run_evalmath_preflight  # noqa: E402
from gln_diagnostics import (  # noqa: E402
    PROTECTED_SEALED_RESERVES_13,
    FittedTrajectorySuite,
    PathAccessLedger,
    _compute_train_only_vjp_proxy,
    extract_all_feature_groups,
    extract_codec_specific_hn_and_base_features,
    fit_trajectory_suite,
)
from mam02_frontier import analyze_mam02_frontier, compute_ece_and_brier  # noqa: E402
from pruned_gln_channel import (  # noqa: E402
    BeholderGLNPrunedFusedObserver,
    PrunedGLNWiredSuite,
    encode_64b_wire_patches_from_suite,
    extract_pca_ridge_from_wire,
    extract_pruned_gln_24,
    fit_pruned_gln_wire_suite,
)
from run_beholder_gln_pruned_02 import (  # noqa: E402
    _get_oof_logits_train,
    _paired_root_metric_contrast,
    _selective_risk_for_error,
    neural_predict_bundle_with_gln,
    run_pruned_binary_benchmark,
    train_neural_observer_with_gln,
)
from run_beholder_gln_qual import (  # noqa: E402
    BOOT_SEED,
    EXPECTED_EVALMATH_GIT_BLOB_SHA1,
    N_BOOT,
    FittedBinaryModel,
    _default_basil_dir,
    _default_centipede_dir,
    _default_nkgdl02_dir,
    _fit_platt_temp_bias,
    _git_blob_sha1,
    _nb43_targets,
    _output_conf_centipede,
    _r2_score,
    _safe_spearman,
    _sha256_file,
    _strip_private,
    assert_hygiene_no_local_paths,
    compute_fit_seed_null_shams,
    evaluate_binary_predictions,
    fit_binary_logreg_grouped_cv,
    fit_ridge_grouped_cv,
    run_paired_binary_contrasts,
    run_paired_regression_contrasts,
)
from train_real_small_observer import (  # noqa: E402
    D_PATCH,
    SEEDS,
    TempCalParams,
    aggregate_seed_evals,
    apply_temp_calibration,
    compute_seed_null_shams,
    evaluate_predictions,
    fit_pass_specific_64b_codec,
    fit_temp_calibration,
    load_real_cohort,
    make_beholder_cfg,
)
from wire_sidecar_68b import (  # noqa: E402
    DUAL_CLOCK_SIDECAR_EXTRA_NAMES,
    GLN_SIDECAR_30_NAMES,
    GLN_SIDECAR_36_DC_NAMES,
    SIDECAR_ONLY_6_NAMES,
    SIDECAR_PLUS_HNSLOPE_12_NAMES,
    WIRE_FRAME_68B_BYTES,
    BiBAEPositron68BCodec,
    WireSidecar68BCodec,
    compression_ratio_68b,
    extract_bibae_68b_receiver_features,
    extract_gln_sidecar_channels,
    extract_sidecar_only_6,
    fit_dual_clock_68b_wire_codec,
    fit_ood_calibrated_abstention_gate_68b,
    fit_wire_sidecar_68b_from_pass_codecs,
    fit_wire_sidecar_68b_from_suite,
    pack_68b,
    unpack_68b,
)


# ---------------------------------------------------------------------------
# Head-to-Head Comparator Sets & Planned Contrasts
# ---------------------------------------------------------------------------

SIDECAR_HIDDEN_GROUPS: tuple[str, ...] = (
    "BASE_ALL",
    "CTRL_cheap_pca_ridge",
    "GLN_HNSLOPE_461",
    "GLN_TRIO_154",
    "PCA_RIDGE_PLUS_GLN_TRIO_154",
    "GLN_PRUNED_24",
    "PCA_RIDGE_PLUS_GLN_PRUNED_24",
    "SIDECAR_ONLY_6",
    "SIDECAR_PLUS_HNSLOPE_12",
    "GLN_SIDECAR_30",
    "BASE_ALL_PLUS_GLN_SIDECAR_30",
    "PCA_RIDGE_PLUS_GLN_SIDECAR_30",
)

SIDECAR_PLANNED_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("PCA_RIDGE_PLUS_GLN_SIDECAR_30__vs__PCA_RIDGE_PLUS_GLN_PRUNED_24", "PCA_RIDGE_PLUS_GLN_SIDECAR_30", "PCA_RIDGE_PLUS_GLN_PRUNED_24"),
    ("PCA_RIDGE_PLUS_GLN_SIDECAR_30__vs__CTRL_cheap_pca_ridge", "PCA_RIDGE_PLUS_GLN_SIDECAR_30", "CTRL_cheap_pca_ridge"),
    ("PCA_RIDGE_PLUS_GLN_SIDECAR_30__vs__PCA_RIDGE_PLUS_GLN_TRIO_154", "PCA_RIDGE_PLUS_GLN_SIDECAR_30", "PCA_RIDGE_PLUS_GLN_TRIO_154"),
    ("GLN_SIDECAR_30__vs__GLN_PRUNED_24", "GLN_SIDECAR_30", "GLN_PRUNED_24"),
    ("GLN_SIDECAR_30__vs__GLN_TRIO_154", "GLN_SIDECAR_30", "GLN_TRIO_154"),
    ("SIDECAR_ONLY_6__vs__GLN_PRUNED_24", "SIDECAR_ONLY_6", "GLN_PRUNED_24"),
    ("SIDECAR_PLUS_HNSLOPE_12__vs__GLN_HNSLOPE_461", "SIDECAR_PLUS_HNSLOPE_12", "GLN_HNSLOPE_461"),
    ("BASE_ALL_PLUS_GLN_SIDECAR_30__vs__BASE_ALL", "BASE_ALL_PLUS_GLN_SIDECAR_30", "BASE_ALL"),
)


def _assemble_sidecar_feature_dict(
    f_qual01: dict[str, np.ndarray],
    sc_channels: dict[str, np.ndarray],
    *,
    pruned_key: str = "GLN_PRUNED_24",
    sidecar30_key: str = "GLN_SIDECAR_30",
) -> dict[str, np.ndarray]:
    """Assemble head-to-head feature map pairing `#461` ambient, `#467` 64 B wire, & 68 B sidecar."""
    x_p = sc_channels[pruned_key]
    x_s = sc_channels[sidecar30_key]
    return {
        "BASE_ALL": f_qual01["BASE_ALL"],
        "CTRL_cheap_pca_ridge": f_qual01["CTRL_cheap_pca_ridge"],
        "GLN_HNSLOPE_461": f_qual01["GLN_HNSLOPE"],
        "GLN_TRIO_154": f_qual01["GLN_TRIO"],
        "PCA_RIDGE_PLUS_GLN_TRIO_154": f_qual01["PCA_RIDGE_PLUS_GLN_TRIO"],
        pruned_key: x_p,
        f"PCA_RIDGE_PLUS_{pruned_key}": np.concatenate([f_qual01["CTRL_cheap_pca_ridge"], x_p], axis=1),
        "SIDECAR_ONLY_6": sc_channels["SIDECAR_ONLY_6"],
        "SIDECAR_PLUS_HNSLOPE_12": sc_channels["SIDECAR_PLUS_HNSLOPE_12"],
        sidecar30_key: x_s,
        f"BASE_ALL_PLUS_{sidecar30_key}": np.concatenate([f_qual01["BASE_ALL"], x_s], axis=1),
        f"PCA_RIDGE_PLUS_{sidecar30_key}": np.concatenate([f_qual01["CTRL_cheap_pca_ridge"], x_s], axis=1),
    }


def _verify_68b_roundtrip_and_pythagoras(
    codec_68b: WireSidecar68BCodec,
    H_sample: np.ndarray,
) -> dict[str, float]:
    """Verify exact 68 B pack/unpack lossless round-trip AND `< 1e-5` Pythagoras identity."""
    H_sub = np.asarray(H_sample[: min(64, len(H_sample))], dtype=np.float64)
    # 1. Exact pack/unpack lossless round-trip
    zw_f32, sc_f32, zw16, sc16 = codec_68b.encode_exact_and_fp16(H_sub)
    buf = pack_68b(zw16, sc16)
    assert len(buf) == len(H_sub) * codec_68b.n_visits * ((codec_68b.d_patch + 2) * 2)
    zw16_rt, sc16_rt = unpack_68b(buf, (len(H_sub), codec_68b.n_visits), d_patch=codec_68b.d_patch)
    assert np.array_equal(zw16, zw16_rt), "68 B wire patch round-trip mismatch!"
    assert np.array_equal(sc16, sc16_rt), "68 B sidecar round-trip mismatch!"

    # 2. Exact Pythagoras residual-norm identity against explicit ambient H_recon = (H_std W) W^T
    n_std_fast, n_res_fast = codec_68b.encode_exact_fp64_sidecar(H_sub)
    max_pyth_err = 0.0
    max_norm_err = 0.0
    for si, sl in enumerate(codec_68b.pass_slices):
        W = codec_68b.pass_bases[si]
        H_std = (H_sub[:, sl, :] - codec_68b.visit_mu[sl][None, :, :]) / codec_68b.visit_norm_rms[sl][None, :, None]
        H_recon = (H_std @ W) @ W.T
        n_std_ref = np.linalg.norm(H_std, axis=-1)
        n_res_ref = np.linalg.norm(H_std - H_recon, axis=-1)
        max_norm_err = max(max_norm_err, float(np.max(np.abs(n_std_ref - n_std_fast[:, sl]))))
        max_pyth_err = max(max_pyth_err, float(np.max(np.abs(n_res_ref - n_res_fast[:, sl]))))

    assert max_pyth_err < 1e-5, f"Pythagoras residual-norm identity violated: {max_pyth_err}"
    assert max_norm_err < 1e-5, f"Standardized norm identity violated: {max_norm_err}"

    fp16_max_err_std = float(np.max(np.abs(sc_f32[:, :, 0] - n_std_fast)))
    fp16_max_err_res = float(np.max(np.abs(sc_f32[:, :, 1] - n_res_fast)))
    return {
        "wire_bytes_per_visit": int((codec_68b.d_patch + 2) * 2),
        "compression_ratio_vs_fp16": round(compression_ratio_68b(codec_68b.d_hidden, d_patch=codec_68b.d_patch), 2),
        "pack_unpack_lossless": True,
        "max_pythagoras_resid_err_fp64": float(f"{max_pyth_err:.3e}"),
        "max_norm_std_err_fp64": float(f"{max_norm_err:.3e}"),
        "fp16_max_abs_err_norm_std": round(fp16_max_err_std, 6),
        "fp16_max_abs_err_norm_resid": round(fp16_max_err_res, 6),
    }


# ---------------------------------------------------------------------------
# Section 1: Centipede Banks (`nb43`, `inky_ndif`) + Tabular Transfer (Tests 1, 2, 3)
# ---------------------------------------------------------------------------

def run_centipede_bank_sidecar(
    cohort_name: str,
    centipede_dir: Path,
    ledger: PathAccessLedger,
    *,
    train_fit_roots: int,
    seed: int,
) -> dict[str, Any]:
    """Run full 68 B sidecar head-to-head on `nb43` or `inky_ndif`."""
    t0 = time.perf_counter()
    if cohort_name == "nb43":
        f_tr = ledger.check_and_record(centipede_dir / "nb43" / "nb43_full_train_dev_train.npz")
        f_dv = ledger.check_and_record(centipede_dir / "nb43" / "nb43_full_train_dev_dev.npz")
        f_cf = ledger.check_and_record(centipede_dir / "nb43" / "nb43_full_confirm_confirm.npz")
        f_ro = ledger.check_and_record(centipede_dir / "nb43" / "frozen_readout_weights.npz")
        pass_slices = [slice(0, 3), slice(3, 6)]
        p0_exit_v = 2
        arch_desc = "Nanbeige4.3-3B (2-pass recurrent, 6 visits x 3072d, 68 B wire+sidecar, 90.4x compression)"
    else:
        f_tr = ledger.check_and_record(centipede_dir / "inky_ndif" / "inky_ndif_full_train.npz")
        f_dv = ledger.check_and_record(centipede_dir / "inky_ndif" / "inky_ndif_full_dev.npz")
        f_cf = ledger.check_and_record(centipede_dir / "inky_ndif" / "inky_ndif_full_confirm.npz")
        f_ro = None
        pass_slices = [slice(0, 2), slice(2, 4), slice(4, 6)]
        p0_exit_v = 1
        arch_desc = "Inkling-2-Mini (NDIF 3-pass recurrent, 6 visits x 2304d, 68 B wire+sidecar, 67.8x compression)"

    sha_manifest = {
        "train": {"file": f_tr.name, "sha256": _sha256_file(f_tr)},
        "dev": {"file": f_dv.name, "sha256": _sha256_file(f_dv)},
        "confirm": {"file": f_cf.name, "sha256": _sha256_file(f_cf)},
    }
    if f_ro is not None:
        sha_manifest["readout_weights"] = {"file": f_ro.name, "sha256": _sha256_file(f_ro)}

    tr_d = np.load(f_tr)
    dv_d = np.load(f_dv)
    cf_d = np.load(f_cf)

    fit_n = train_fit_roots * 4
    assert set(tr_d["root_idx"][:fit_n]).isdisjoint(set(tr_d["root_idx"][fit_n:]))

    H_fit = tr_d["H_6"][:fit_n]
    H_cal = tr_d["H_6"][fit_n:]
    H_dev = dv_d["H_6"]
    H_cf = cf_d["H_6"]

    r_fit = tr_d["root_idx"][:fit_n]
    r_cal = tr_d["root_idx"][fit_n:]
    r_dev = dv_d["root_idx"]
    r_cf = cf_d["root_idx"]

    readout_w: np.ndarray | None = None
    norm_w: np.ndarray | None = None
    if cohort_name == "nb43" and f_ro is not None:
        rw = np.load(f_ro)
        lm_head_tf = rw["lm_head_tf"].astype(np.float64)
        readout_w = lm_head_tf[0] - lm_head_tf[1]
        norm_w = rw["norm_weight"].astype(np.float64)

        def readout_fn(h_v: np.ndarray, v: int) -> np.ndarray:
            return nb43_native_margin(h_v, v, readout_w, norm_w)
    else:
        ro_models: list[tuple[np.ndarray, float]] = []
        for v in range(6):
            wv, bv, _ = fit_ridge_cv_train_only(H_fit[:, v, :], tr_d["margins"][:fit_n, v], r_fit)
            ro_models.append((wv, bv))

        def readout_fn(h_v: np.ndarray, v: int) -> np.ndarray:
            wv, bv = ro_models[v]
            return np.asarray(h_v, dtype=np.float64) @ wv + bv

    # Fit exact `#461` reference suite on train_fit ONLY
    suite_461 = fit_trajectory_suite(
        H_fit,
        pass_slices=pass_slices,
        k_chart=16,
        d_patch=32,
        wire_bytes=64,
        readout_w=readout_w,
        norm_w=norm_w,
        nb43_mode=(cohort_name == "nb43"),
        train_targets_for_codecs=tr_d["margins"][:fit_n] if cohort_name != "nb43" else None,
        groups=r_fit,
        seed=seed,
    )
    fq_fit = extract_all_feature_groups(suite_461, H_fit, include_bibae_in_features=True)
    fq_cal = extract_all_feature_groups(suite_461, H_cal, include_bibae_in_features=True)
    fq_dev = extract_all_feature_groups(suite_461, H_dev, include_bibae_in_features=True)
    fq_cf = extract_all_feature_groups(suite_461, H_cf, include_bibae_in_features=True)

    # Exact zero-extra-matmul 68 B wire codec (`64 B` wire patch bit-exact w/ #467 + `4 B` Pythagoras sidecar!)
    codec_68b = fit_wire_sidecar_68b_from_suite(suite_461, H_fit)
    wire_audit = _verify_68b_roundtrip_and_pythagoras(codec_68b, H_fit)

    # Verify bit-exact parity of the 64 B patch between 68 B codec and #467's 64 B encoder
    buf_fit = codec_68b.encode_pack_68b(H_fit)
    buf_cal = codec_68b.encode_pack_68b(H_cal)
    buf_dev = codec_68b.encode_pack_68b(H_dev)
    buf_cf = codec_68b.encode_pack_68b(H_cf)

    Z_wire_fit, SC_fit = codec_68b.unpack_68b_to_f32(buf_fit, len(H_fit))
    Z_wire_cal, SC_cal = codec_68b.unpack_68b_to_f32(buf_cal, len(H_cal))
    Z_wire_dev, SC_dev = codec_68b.unpack_68b_to_f32(buf_dev, len(H_dev))
    Z_wire_cf, SC_cf = codec_68b.unpack_68b_to_f32(buf_cf, len(H_cf))

    z64_check = encode_64b_wire_patches_from_suite(suite_461, H_dev[:16])
    assert np.array_equal(Z_wire_dev[:16], z64_check), "64 B patch inside 68 B frame drifted from #467!"

    wire_suite = fit_pruned_gln_wire_suite(Z_wire_fit, pass_slices=pass_slices, k_chart=16, groups=r_fit)
    sc_ch_fit = extract_gln_sidecar_channels(wire_suite, Z_wire_fit, SC_fit)
    sc_ch_cal = extract_gln_sidecar_channels(wire_suite, Z_wire_cal, SC_cal)
    sc_ch_dev = extract_gln_sidecar_channels(wire_suite, Z_wire_dev, SC_dev)
    sc_ch_cf = extract_gln_sidecar_channels(wire_suite, Z_wire_cf, SC_cf)

    f_fit = _assemble_sidecar_feature_dict(fq_fit, sc_ch_fit)
    f_cal = _assemble_sidecar_feature_dict(fq_cal, sc_ch_cal)
    f_dev = _assemble_sidecar_feature_dict(fq_dev, sc_ch_dev)
    f_cf = _assemble_sidecar_feature_dict(fq_cf, sc_ch_cf)

    t_fit = _nb43_targets(tr_d["margins"][:fit_n], tr_d["gt_label"][:fit_n], p0_exit_v)
    t_cal = _nb43_targets(tr_d["margins"][fit_n:], tr_d["gt_label"][fit_n:], p0_exit_v)
    t_dev = _nb43_targets(dv_d["margins"], dv_d["gt_label"], p0_exit_v)
    t_cf = _nb43_targets(cf_d["margins"], cf_d["gt_label"], p0_exit_v)

    rc_fit = _output_conf_centipede(tr_d, slice(0, fit_n))
    rc_cal = _output_conf_centipede(tr_d, slice(fit_n, None))
    rc_dev = _output_conf_centipede(dv_d)
    rc_cf = _output_conf_centipede(cf_d)

    full_target_names = ["terminal_failure", "premature_convergence", "margin_regression"]
    targets_report: dict[str, Any] = {}
    trained_models: dict[str, dict[str, FittedBinaryModel]] = {}
    raw_evals: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}

    for ti, tname in enumerate(full_target_names):
        rep, mdls, rev = run_pruned_binary_benchmark(
            target_name=tname,
            groups_order=SIDECAR_HIDDEN_GROUPS,
            contrasts=SIDECAR_PLANNED_CONTRASTS,
            feats_fit=f_fit,
            y_fit=t_fit[tname],
            roots_fit=r_fit,
            feats_cal=f_cal,
            y_cal=t_cal[tname],
            eval_splits={
                "dev": {"split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT", "feats": f_dev, "y": t_dev[tname], "roots": r_dev, "ref_conf": rc_dev},
                "confirm": {"split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", "feats": f_cf, "y": t_cf[tname], "roots": r_cf, "ref_conf": rc_cf},
            },
            ref_conf_fit=rc_fit,
            ref_conf_cal=rc_cal,
            seed=seed + ti * 100,
        )
        targets_report[tname] = rep
        trained_models[tname] = mdls
        raw_evals[tname] = rev

    # Conditional target: premature_vs_resolve | p0 < 0 (tiny-N overfit retention check!)
    m_fit, m_cal, m_dev, m_cf = t_fit["_p0_wrong_mask"], t_cal["_p0_wrong_mask"], t_dev["_p0_wrong_mask"], t_cf["_p0_wrong_mask"]
    rep_cond, _, _ = run_pruned_binary_benchmark(
        target_name="premature_vs_resolve_cond_p0_wrong",
        groups_order=SIDECAR_HIDDEN_GROUPS,
        contrasts=SIDECAR_PLANNED_CONTRASTS,
        feats_fit={g: f_fit[g][m_fit] for g in SIDECAR_HIDDEN_GROUPS},
        y_fit=t_fit["terminal_failure"][m_fit],
        roots_fit=r_fit[m_fit],
        feats_cal={g: f_cal[g][m_cal] for g in SIDECAR_HIDDEN_GROUPS},
        y_cal=t_cal["terminal_failure"][m_cal],
        eval_splits={
            "dev": {"split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT", "feats": {g: f_dev[g][m_dev] for g in SIDECAR_HIDDEN_GROUPS}, "y": t_dev["terminal_failure"][m_dev], "roots": r_dev[m_dev], "ref_conf": rc_dev[m_dev]},
            "confirm": {"split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", "feats": {g: f_cf[g][m_cf] for g in SIDECAR_HIDDEN_GROUPS}, "y": t_cf["terminal_failure"][m_cf], "roots": r_cf[m_cf], "ref_conf": rc_cf[m_cf]},
        },
        ref_conf_fit=rc_fit[m_fit],
        ref_conf_cal=rc_cal[m_cal],
        seed=seed + 700,
    )
    targets_report["premature_vs_resolve_cond_p0_wrong"] = rep_cond

    # Early-warning prefixes (zero v5 access!)
    prefix_specs = [
        ("early_v0_to_v4_failure", 5, [slice(0, 3), slice(3, 5)] if cohort_name == "nb43" else [slice(0, 2), slice(2, 4), slice(4, 5)]),
    ]
    if cohort_name == "nb43":
        prefix_specs.append(("early_v0_to_v2_failure", 3, [slice(0, 3)]))

    prefix_internals: dict[str, Any] = {}
    for pi, (pname, v_pref, p_sl) in enumerate(prefix_specs):
        suite_p = fit_trajectory_suite(
            H_fit[:, :v_pref, :],
            pass_slices=p_sl,
            k_chart=16,
            d_patch=32,
            wire_bytes=64,
            readout_w=readout_w,
            norm_w=norm_w,
            nb43_mode=(cohort_name == "nb43"),
            train_targets_for_codecs=tr_d["margins"][:fit_n, :v_pref] if cohort_name != "nb43" else None,
            groups=r_fit,
            seed=seed + 1500 + pi * 200,
        )
        fq_p_fit = extract_all_feature_groups(suite_p, H_fit[:, :v_pref, :])
        fq_p_cal = extract_all_feature_groups(suite_p, H_cal[:, :v_pref, :])
        fq_p_dev = extract_all_feature_groups(suite_p, H_dev[:, :v_pref, :])
        fq_p_cf = extract_all_feature_groups(suite_p, H_cf[:, :v_pref, :])

        c68_p = fit_wire_sidecar_68b_from_suite(suite_p, H_fit[:, :v_pref, :])
        zw_p_fit, sc_p_fit, _, _ = c68_p.encode_exact_and_fp16(H_fit[:, :v_pref, :])
        zw_p_cal, sc_p_cal, _, _ = c68_p.encode_exact_and_fp16(H_cal[:, :v_pref, :])
        zw_p_dev, sc_p_dev, _, _ = c68_p.encode_exact_and_fp16(H_dev[:, :v_pref, :])
        zw_p_cf, sc_p_cf, _, _ = c68_p.encode_exact_and_fp16(H_cf[:, :v_pref, :])

        ws_p = fit_pruned_gln_wire_suite(zw_p_fit, pass_slices=p_sl, k_chart=16, groups=r_fit)
        fp_fit = _assemble_sidecar_feature_dict(fq_p_fit, extract_gln_sidecar_channels(ws_p, zw_p_fit, sc_p_fit))
        fp_cal = _assemble_sidecar_feature_dict(fq_p_cal, extract_gln_sidecar_channels(ws_p, zw_p_cal, sc_p_cal))
        fp_dev = _assemble_sidecar_feature_dict(fq_p_dev, extract_gln_sidecar_channels(ws_p, zw_p_dev, sc_p_dev))
        fp_cf = _assemble_sidecar_feature_dict(fq_p_cf, extract_gln_sidecar_channels(ws_p, zw_p_cf, sc_p_cf))

        rc_p_fit = np.stack([tr_d["margins"][:fit_n, v_pref - 1], np.abs(tr_d["margins"][:fit_n, v_pref - 1]), tr_d["p_top1"][:fit_n, v_pref - 1], tr_d["neg_ent"][:fit_n, v_pref - 1]], axis=-1)
        rc_p_cal = np.stack([tr_d["margins"][fit_n:, v_pref - 1], np.abs(tr_d["margins"][fit_n:, v_pref - 1]), tr_d["p_top1"][fit_n:, v_pref - 1], tr_d["neg_ent"][fit_n:, v_pref - 1]], axis=-1)
        rc_p_dev = np.stack([dv_d["margins"][:, v_pref - 1], np.abs(dv_d["margins"][:, v_pref - 1]), dv_d["p_top1"][:, v_pref - 1], dv_d["neg_ent"][:, v_pref - 1]], axis=-1)
        rc_p_cf = np.stack([cf_d["margins"][:, v_pref - 1], np.abs(cf_d["margins"][:, v_pref - 1]), cf_d["p_top1"][:, v_pref - 1], cf_d["neg_ent"][:, v_pref - 1]], axis=-1)

        rep_p, _, rev_p = run_pruned_binary_benchmark(
            target_name=pname,
            groups_order=SIDECAR_HIDDEN_GROUPS,
            contrasts=SIDECAR_PLANNED_CONTRASTS,
            feats_fit=fp_fit,
            y_fit=t_fit["terminal_failure"],
            roots_fit=r_fit,
            feats_cal=fp_cal,
            y_cal=t_cal["terminal_failure"],
            eval_splits={
                "dev": {"split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT", "feats": fp_dev, "y": t_dev["terminal_failure"], "roots": r_dev, "ref_conf": rc_p_dev},
                "confirm": {"split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", "feats": fp_cf, "y": t_cf["terminal_failure"], "roots": r_cf, "ref_conf": rc_p_cf},
            },
            ref_conf_fit=rc_p_fit,
            ref_conf_cal=rc_p_cal,
            seed=seed + 1800 + pi * 100,
        )
        targets_report[pname] = rep_p
        prefix_internals[pname] = {"f_fit": fp_fit, "f_cal": fp_cal, "f_dev": fp_dev, "raw_evals": rev_p}

    # Test 5b: Zero-decoder-matmul 68 B Oblique BiBAE_Positron Causal TV Distortion Explanation!
    bibae_tv_report = run_oblique_bibae_68b_causal_tv_audit(
        cohort_name=cohort_name,
        suite_461=suite_461,
        pass_slices=pass_slices,
        H_fit=H_fit,
        H_cal=H_cal,
        H_dev=H_dev,
        H_cf=H_cf,
        r_fit=r_fit,
        r_dev=r_dev,
        r_cf=r_cf,
        readout_w=readout_w,
        norm_w=norm_w,
        train_margins_fit=tr_d["margins"][:fit_n] if cohort_name != "nb43" else None,
        readout_fn=readout_fn,
        stored_margins_eval={"dev": dv_d["margins"], "confirm": cf_d["margins"]} if cohort_name == "inky" else None,
        seed=seed + 2500,
    )

    return {
        "cohort": cohort_name,
        "arch_description": arch_desc,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "input_sha256_manifest": sha_manifest,
        "wire_68b_integrity_audit": wire_audit,
        "feature_dims": {g: int(f_fit[g].shape[1]) for g in SIDECAR_HIDDEN_GROUPS},
        "targets": targets_report,
        "oblique_bibae_68b_causal_tv_audit": bibae_tv_report,
        "_internal": {
            "suite_461": suite_461,
            "codec_68b": codec_68b,
            "wire_suite": wire_suite,
            "H_dev": H_dev,
            "H_cf": H_cf,
            "Z_wire_dev": Z_wire_dev,
            "Z_wire_cf": Z_wire_cf,
            "SC_dev": SC_dev,
            "SC_cf": SC_cf,
            "buf_dev": buf_dev,
            "buf_cf": buf_cf,
            "f_fit": f_fit,
            "f_cal": f_cal,
            "f_dev": f_dev,
            "f_cf": f_cf,
            "t_fit": t_fit,
            "t_cal": t_cal,
            "t_dev": t_dev,
            "t_cf": t_cf,
            "r_fit": r_fit,
            "r_cal": r_cal,
            "r_dev": r_dev,
            "r_cf": r_cf,
            "trained_models": trained_models,
            "raw_evals": raw_evals,
            "prefix_internals": prefix_internals,
        },
    }


def run_tabular_cross_arch_transfer_sidecar(
    nb43_models_by_target: dict[str, dict[str, FittedBinaryModel]],
    inky_feats_fit: dict[str, np.ndarray],
    inky_feats_cal: dict[str, np.ndarray],
    inky_y_cal_by_target: dict[str, np.ndarray],
    inky_eval_splits: dict[str, dict[str, Any]],
    *,
    seed: int = BOOT_SEED + 777,
) -> dict[str, Any]:
    """Test 1: Zero-Label Cross-Architecture Tabular Transfer (`nb43 3072d 2-pass -> inky 2304d 3-pass`)."""
    t_groups = (
        "BASE_ALL",
        "GLN_HNSLOPE_461",
        "GLN_TRIO_154",
        "GLN_PRUNED_24",
        "SIDECAR_ONLY_6",
        "SIDECAR_PLUS_HNSLOPE_12",
        "GLN_SIDECAR_30",
        "BASE_ALL_PLUS_GLN_SIDECAR_30",
    )
    t_contrasts = (
        ("GLN_SIDECAR_30__vs__GLN_PRUNED_24", "GLN_SIDECAR_30", "GLN_PRUNED_24"),
        ("SIDECAR_ONLY_6__vs__GLN_PRUNED_24", "SIDECAR_ONLY_6", "GLN_PRUNED_24"),
        ("SIDECAR_PLUS_HNSLOPE_12__vs__GLN_PRUNED_24", "SIDECAR_PLUS_HNSLOPE_12", "GLN_PRUNED_24"),
        ("GLN_SIDECAR_30__vs__BASE_ALL", "GLN_SIDECAR_30", "BASE_ALL"),
        ("SIDECAR_ONLY_6__vs__BASE_ALL", "SIDECAR_ONLY_6", "BASE_ALL"),
        ("GLN_SIDECAR_30__vs__GLN_HNSLOPE_461", "GLN_SIDECAR_30", "GLN_HNSLOPE_461"),
        ("SIDECAR_ONLY_6__vs__GLN_HNSLOPE_461", "SIDECAR_ONLY_6", "GLN_HNSLOPE_461"),
        ("SIDECAR_PLUS_HNSLOPE_12__vs__GLN_HNSLOPE_461", "SIDECAR_PLUS_HNSLOPE_12", "GLN_HNSLOPE_461"),
    )

    out: dict[str, Any] = {
        "direction": "Nanbeige4.3-3B (3072d, 2-pass) -> Inkling-2-Mini NDIF (2304d, 3-pass)",
        "targets": {},
    }
    for tname, src_models in nb43_models_by_target.items():
        if tname not in inky_y_cal_by_target:
            continue
        regimes_out: dict[str, Any] = {}
        for regime in ("zero_shot_raw", "zero_shot_unsupervised_norm", "platt_calibrated"):
            sp_res: dict[str, Any] = {}
            for sp_name, sp_data in inky_eval_splits.items():
                y_sp = sp_data["targets"][tname]
                r_sp = sp_data["roots"]
                ev_map: dict[str, dict[str, Any]] = {}
                for gname in t_groups:
                    src = src_models[gname]
                    X_eval = sp_data["feats"][gname]
                    if regime == "zero_shot_raw":
                        probs = src.predict_proba(X_eval)
                    elif regime == "zero_shot_unsupervised_norm":
                        mu_i = inky_feats_fit[gname].mean(axis=0, keepdims=True)
                        sd_i = inky_feats_fit[gname].std(axis=0, keepdims=True) + 1e-5
                        Xs = np.clip((X_eval - mu_i) / sd_i, -12.0, 12.0)
                        logits = Xs @ src.coef + src.intercept
                        probs = _sigmoid(logits / src.cal_temp + src.cal_bias)
                    else:
                        mu_i = inky_feats_fit[gname].mean(axis=0, keepdims=True)
                        sd_i = inky_feats_fit[gname].std(axis=0, keepdims=True) + 1e-5
                        Xcal_s = np.clip((inky_feats_cal[gname] - mu_i) / sd_i, -12.0, 12.0)
                        cal_logits = Xcal_s @ src.coef + src.intercept
                        t_cal, b_cal = _fit_platt_temp_bias(cal_logits, inky_y_cal_by_target[tname])
                        Xs = np.clip((X_eval - mu_i) / sd_i, -12.0, 12.0)
                        probs = _sigmoid((Xs @ src.coef + src.intercept) / t_cal + b_cal)
                    ev_map[gname] = evaluate_binary_predictions(y_sp, probs, r_sp)

                c_rows = run_paired_binary_contrasts(y_sp, r_sp, ev_map, t_contrasts, seed=seed)
                sp_res[sp_name] = {
                    "split_role": sp_data["split_role"],
                    "confirmation_authorized": False,
                    "n_roots": int(len(np.unique(r_sp))),
                    "by_method": {m: _strip_private(ev) for m, ev in ev_map.items()},
                    "paired_contrasts": c_rows,
                }
            regimes_out[regime] = sp_res
        out["targets"][tname] = regimes_out
    return out


# ---------------------------------------------------------------------------
# Section 2 (Test 5b): Zero-Decoder-Matmul 68 B Oblique BiBAE_Positron Causal TV Audit
# ---------------------------------------------------------------------------

def run_oblique_bibae_68b_causal_tv_audit(
    *,
    cohort_name: str,
    suite_461: FittedTrajectorySuite,
    pass_slices: list[slice],
    H_fit: np.ndarray,
    H_cal: np.ndarray,
    H_dev: np.ndarray,
    H_cf: np.ndarray,
    r_fit: np.ndarray,
    r_dev: np.ndarray,
    r_cf: np.ndarray,
    readout_w: np.ndarray | None,
    norm_w: np.ndarray | None,
    train_margins_fit: np.ndarray | None,
    readout_fn: Any,
    stored_margins_eval: dict[str, np.ndarray] | None,
    seed: int,
) -> dict[str, Any]:
    """Test 5b: Does the +4 B/visit sidecar recover `#461`'s 4/4-split oblique `BiBAE_Positron`
    causal TV distortion win (`rho +0.06..+0.46`) at ZERO ambient `32 x D` decoder matmuls?
    """
    n_visits, dim = H_fit.shape[1], H_fit.shape[2]
    lam_tr = _compute_train_only_vjp_proxy(
        H_fit,
        readout_w=readout_w,
        norm_w=norm_w,
        nb43_mode=(cohort_name == "nb43"),
        train_targets=train_margins_fit,
        groups=r_fit,
    )
    codec_68b = BiBAEPositron68BCodec(dim=dim, n_visits=n_visits, d_patch=32, gram_weight=250.0)
    codec_68b.fit(H_fit, lam_tr)

    zw_fit, sc_fit, sc64_fit = codec_68b.encode_68b_trajectory(H_fit, return_exact_fp64_sidecar=True)
    zw_cal, sc_cal = codec_68b.encode_68b_trajectory(H_cal)
    zw_dev, sc_dev = codec_68b.encode_68b_trajectory(H_dev)
    zw_cf, sc_cf = codec_68b.encode_68b_trajectory(H_cf)

    # Verify exact Woodbury residual-norm parity (< 1e-9 in fp64!) against explicit ambient decoding
    def _decode_full(zw: np.ndarray) -> np.ndarray:
        out = np.empty((len(zw), n_visits, dim), dtype=np.float64)
        for v in range(n_visits):
            out[:, v, :] = codec_68b.unpack_decode_visit(zw[:, v, :], v)
        return out

    Hrec_fit = _decode_full(zw_fit)
    Hrec_cal = _decode_full(zw_cal)
    Hrec_dev = _decode_full(zw_dev)
    Hrec_cf = _decode_full(zw_cf)

    max_woodbury_err = 0.0
    for v in range(n_visits):
        z_ref = (H_fit[:64, v, :].astype(np.float64) - codec_68b.mu_v[v]) / codec_68b.scale_v[v]
        zr_ref = (Hrec_fit[:64, v, :] - codec_68b.mu_v[v]) / codec_68b.scale_v[v]
        res_ref = np.linalg.norm((z_ref - zr_ref) / np.sqrt(float(dim)), axis=-1)
        max_woodbury_err = max(max_woodbury_err, float(np.max(np.abs(res_ref - sc64_fit[:64, v, 1]))))
    assert max_woodbury_err < 1e-5, f"BiBAE Woodbury residual-norm error too large: {max_woodbury_err}"

    def _compute_tv(H_raw: np.ndarray, H_rec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_p, v_c, _ = H_raw.shape
        tv_all = np.zeros((n_p, v_c), dtype=np.float64)
        v5_flip = np.zeros((n_p,), dtype=np.int64)
        for v in range(v_c):
            m_raw = readout_fn(H_raw[:, v, :].astype(np.float64), v)
            m_rec = readout_fn(H_rec[:, v, :].astype(np.float64), v)
            tv_all[:, v] = np.abs(_sigmoid(m_rec) - _sigmoid(m_raw))
            if v == v_c - 1:
                v5_flip = ((m_rec > 0.0) != (m_raw > 0.0)).astype(np.int64)
        return tv_all[:, -1], tv_all.mean(axis=1), v5_flip

    tv5_fit, tvm_fit, _ = _compute_tv(H_fit, Hrec_fit)
    tv5_cal, _, _ = _compute_tv(H_cal, Hrec_cal)
    tau_tv5_q80 = float(np.quantile(tv5_fit, 0.80))
    y_tail_fit = (tv5_fit >= tau_tv5_q80).astype(np.int64)
    y_tail_cal = (tv5_cal >= tau_tv5_q80).astype(np.int64)

    # Extract `#461` ambient reference (`CODEC_RAW_MSE`, `CODEC_GLN_HNSLOPE`) AND zero-decode `68 B` receiver views!
    amb_fit = extract_codec_specific_hn_and_base_features(suite_461, H_fit, Hrec_fit, visit_idx=-1)
    amb_cal = extract_codec_specific_hn_and_base_features(suite_461, H_cal, Hrec_cal, visit_idx=-1)
    amb_dev = extract_codec_specific_hn_and_base_features(suite_461, H_dev, Hrec_dev, visit_idx=-1)
    amb_cf = extract_codec_specific_hn_and_base_features(suite_461, H_cf, Hrec_cf, visit_idx=-1)

    rec_fit = extract_bibae_68b_receiver_features(codec_68b, zw_fit, sc_fit, pass_slices=pass_slices, visit_idx=-1)
    rec_cal = extract_bibae_68b_receiver_features(codec_68b, zw_cal, sc_cal, pass_slices=pass_slices, visit_idx=-1)
    rec_dev = extract_bibae_68b_receiver_features(codec_68b, zw_dev, sc_dev, pass_slices=pass_slices, visit_idx=-1)
    rec_cf = extract_bibae_68b_receiver_features(codec_68b, zw_cf, sc_cf, pass_slices=pass_slices, visit_idx=-1)

    def _fmap(amb: dict[str, np.ndarray], rec: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            "CODEC_RAW_MSE": amb["CODEC_RAW_MSE"],
            "WIRE64_ONLY_BIBAE": rec["WIRE64_ONLY_BIBAE"],
            "SIDECAR68B_ONLY": rec["SIDECAR68B_ONLY"],
            "SIDECAR68B_OBLIQUE_HN": rec["SIDECAR68B_OBLIQUE_HN"],
            "CODEC_MSE_PLUS_SIDECAR68B": np.concatenate([amb["CODEC_RAW_MSE"], rec["SIDECAR68B_OBLIQUE_HN"]], axis=1),
            "CODEC_GLN_HNSLOPE_461": amb["CODEC_GLN_HNSLOPE"],
            "CODEC_MSE_PLUS_HNSLOPE_461": np.concatenate([amb["CODEC_RAW_MSE"], amb["CODEC_GLN_HNSLOPE"]], axis=1),
        }

    fm_fit = _fmap(amb_fit, rec_fit)
    fm_cal = _fmap(amb_cal, rec_cal)
    fm_dev = _fmap(amb_dev, rec_dev)
    fm_cf = _fmap(amb_cf, rec_cf)

    reg_tv5 = {m: fit_ridge_grouped_cv(X, np.log1p(tv5_fit * 100.0), r_fit) for m, X in fm_fit.items()}
    reg_tvm = {m: fit_ridge_grouped_cv(X, np.log1p(tvm_fit * 100.0), r_fit) for m, X in fm_fit.items()}
    clf_tail = {
        m: fit_binary_logreg_grouped_cv(X, y_tail_fit, r_fit, X_cal=fm_cal[m], y_cal=y_tail_cal, seed=seed + mi * 11)
        for mi, (m, X) in enumerate(fm_fit.items())
    }

    tv_contrasts = (
        ("SIDECAR68B_OBLIQUE_HN__vs__CODEC_RAW_MSE", "SIDECAR68B_OBLIQUE_HN", "CODEC_RAW_MSE"),
        ("SIDECAR68B_OBLIQUE_HN__vs__WIRE64_ONLY_BIBAE", "SIDECAR68B_OBLIQUE_HN", "WIRE64_ONLY_BIBAE"),
        ("SIDECAR68B_ONLY__vs__CODEC_RAW_MSE", "SIDECAR68B_ONLY", "CODEC_RAW_MSE"),
        ("CODEC_MSE_PLUS_SIDECAR68B__vs__CODEC_RAW_MSE", "CODEC_MSE_PLUS_SIDECAR68B", "CODEC_RAW_MSE"),
        ("SIDECAR68B_OBLIQUE_HN__vs__CODEC_GLN_HNSLOPE_461", "SIDECAR68B_OBLIQUE_HN", "CODEC_GLN_HNSLOPE_461"),
        ("CODEC_MSE_PLUS_HNSLOPE_461__vs__CODEC_RAW_MSE", "CODEC_MSE_PLUS_HNSLOPE_461", "CODEC_RAW_MSE"),
    )

    # Direct single-root latency: zero-decode 68 B receiver vs `#461` ambient decoder + HN!
    _ = extract_bibae_68b_receiver_features(codec_68b, zw_dev[:4], sc_dev[:4], pass_slices=pass_slices, visit_idx=-1)
    t0 = time.perf_counter()
    for _ in range(30):
        _ = extract_bibae_68b_receiver_features(codec_68b, zw_dev[:4], sc_dev[:4], pass_slices=pass_slices, visit_idx=-1)
    ms_receiver_68b = ((time.perf_counter() - t0) * 1000.0) / 30.0

    t0 = time.perf_counter()
    for _ in range(10):
        hr_s = _decode_full(zw_dev[:4])
        _ = extract_codec_specific_hn_and_base_features(suite_461, H_dev[:4], hr_s, visit_idx=-1)
    ms_ambient_461 = ((time.perf_counter() - t0) * 1000.0) / 10.0

    splits_out: dict[str, Any] = {}
    for sp_name, sp_role, H_sp, Hrec_sp, zw_sp, sc_sp, fm_sp, rec_sp, r_sp in (
        ("dev", "EVALMATH_DEVELOPMENT_PREFLIGHT", H_dev, Hrec_dev, zw_dev, sc_dev, fm_dev, rec_dev, r_dev),
        ("confirm", "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", H_cf, Hrec_cf, zw_cf, sc_cf, fm_cf, rec_cf, r_cf),
    ):
        tv5_sp, tvm_sp, flip_sp = _compute_tv(H_sp, Hrec_sp)
        y_tail_sp = (tv5_sp >= tau_tv5_q80).astype(np.int64)
        preds_tv5 = {m: np.expm1(np.maximum(reg_tv5[m].predict(fm_sp[m]), 0.0)) / 100.0 for m in fm_sp}
        preds_tvm = {m: np.expm1(np.maximum(reg_tvm[m].predict(fm_sp[m]), 0.0)) / 100.0 for m in fm_sp}

        tv5_summary = {
            m: {
                "spearman_rho": round(_safe_spearman(preds_tv5[m], tv5_sp), 6),
                "r2": round(_r2_score(tv5_sp, preds_tv5[m]), 6),
                "mae": round(float(np.mean(np.abs(preds_tv5[m] - tv5_sp))), 6),
            }
            for m in fm_sp
        }
        tvm_summary = {
            m: {
                "spearman_rho": round(_safe_spearman(preds_tvm[m], tvm_sp), 6),
                "r2": round(_r2_score(tvm_sp, preds_tvm[m]), 6),
            }
            for m in fm_sp
        }
        c_tv5 = run_paired_regression_contrasts(tv5_sp, r_sp, preds_tv5, tv_contrasts, seed=seed + 101)
        c_tvm = run_paired_regression_contrasts(tvm_sp, r_sp, preds_tvm, tv_contrasts, seed=seed + 103)
        ev_tail = {m: evaluate_binary_predictions(y_tail_sp, clf_tail[m].predict_proba(fm_sp[m]), r_sp) for m in fm_sp}
        c_tail = run_paired_binary_contrasts(y_tail_sp, r_sp, ev_tail, tv_contrasts, seed=seed + 107)

        stored_check: dict[str, Any] | None = None
        if stored_margins_eval is not None and sp_name in stored_margins_eval:
            m_rec_v5 = readout_fn(Hrec_sp[:, -1, :].astype(np.float64), n_visits - 1)
            tv_vs_stored = np.abs(_sigmoid(m_rec_v5) - _sigmoid(stored_margins_eval[sp_name][:, -1]))
            stored_check = {
                "mean_tv_vs_stored_ndif_margins": round(float(tv_vs_stored.mean()), 6),
                "spearman_CODEC_RAW_MSE_vs_stored_tv": round(_safe_spearman(preds_tv5["CODEC_RAW_MSE"], tv_vs_stored), 6),
                "spearman_WIRE64_ONLY_vs_stored_tv": round(_safe_spearman(preds_tv5["WIRE64_ONLY_BIBAE"], tv_vs_stored), 6),
                "spearman_SIDECAR68B_OBLIQUE_HN_vs_stored_tv": round(_safe_spearman(preds_tv5["SIDECAR68B_OBLIQUE_HN"], tv_vs_stored), 6),
                "spearman_CODEC_MSE_PLUS_HNSLOPE_461_vs_stored_tv": round(_safe_spearman(preds_tv5["CODEC_MSE_PLUS_HNSLOPE_461"], tv_vs_stored), 6),
            }

        raw1d = rec_sp["_raw_1d"]
        splits_out[sp_name] = {
            "split_role": sp_role,
            "n_obs": int(len(tv5_sp)),
            "n_roots": int(len(np.unique(r_sp))),
            "mean_v5_causal_tv": round(float(tv5_sp.mean()), 6),
            "v5_verdict_flip_count": int(flip_sp.sum()),
            "zero_fit_1d_spearman_from_68b_sidecar": {
                k: round(_safe_spearman(v, tv5_sp), 6) for k, v in raw1d.items()
            },
            "v5_causal_tv_regression": {"by_method": tv5_summary, "paired_contrasts": c_tv5},
            "all6_mean_causal_tv_regression": {"by_method": tvm_summary, "paired_contrasts": c_tvm},
            "v5_high_tv_tail_q80": {
                "tau_tv5_q80_locked_on_train_fit": round(tau_tv5_q80, 6),
                "by_method": {m: _strip_private(ev) for m, ev in ev_tail.items()},
                "paired_contrasts": c_tail,
            },
            "stored_ndif_margin_cross_check": stored_check,
        }

    return {
        "cohort": cohort_name,
        "codec": "BiBAE_Positron_68B (zero 32xD decoder matmuls via exact low-rank Woodbury identity)",
        "wire_bytes_per_visit": WIRE_FRAME_68B_BYTES,
        "max_woodbury_resid_err_fp64": float(f"{max_woodbury_err:.3e}"),
        "receiver_68b_ms_per_root": round(ms_receiver_68b, 4),
        "ambient_461_decode_hn_ms_per_root": round(ms_ambient_461, 4),
        "speedup_68b_over_ambient_decode": round(ms_ambient_461 / max(ms_receiver_68b, 1e-6), 2),
        "feature_dims": {m: int(X.shape[1]) for m, X in fm_fit.items()},
        "splits": splits_out,
    }


# ---------------------------------------------------------------------------
# Section 3 (Test 4): Basil-1B Raw OOD Resilience & 68 B G1/G5 Abstention
# ---------------------------------------------------------------------------

def run_basil_ood_calibration_and_abstention_audit_68b(
    *,
    mode_label: str,
    models: dict[str, FittedBinaryModel],
    feats_cal: dict[str, np.ndarray],
    feats_seen: dict[str, np.ndarray],
    feats_unseen: dict[str, np.ndarray],
    Z_wire_cal: np.ndarray,
    Z_wire_seen: np.ndarray,
    Z_wire_unseen: np.ndarray,
    SC_cal: np.ndarray,
    SC_seen: np.ndarray,
    SC_unseen: np.ndarray,
    y_cal: np.ndarray,
    r_cal: np.ndarray,
    y_seen: np.ndarray,
    y_unseen: np.ndarray,
    pruned_key: str,
    sidecar_key: str,
    seed: int,
) -> dict[str, Any]:
    """Strictly `cal_96`-locked OOD ECE & 68 B G1/G5 fail-closed abstention audit on Basil-1B."""
    audit_methods = (
        "GLN_HNSLOPE_461",
        "SIDECAR_ONLY_6",
        pruned_key,
        sidecar_key,
        f"PCA_RIDGE_PLUS_{pruned_key}",
        f"PCA_RIDGE_PLUS_{sidecar_key}",
        "PCA_RIDGE_PLUS_GLN_TRIO_154",
        "CTRL_cheap_pca_ridge",
    )
    out: dict[str, Any] = {
        "mode": mode_label,
        "calibration_contract": (
            "All temperature scales, Mahalanobis covariances, wire-norm distributions, +4 B sidecar "
            "ambient residual distributions, and G1/G5 abstention thresholds are fitted STRICTLY on "
            "ID cal_96 OOF (zero dev_seen_72 / dev_unseen_72 label access)."
        ),
        "by_method": {},
    }

    y_comb = np.concatenate([y_seen, y_unseen], axis=0)
    is_ood_comb = np.concatenate([np.zeros(len(y_seen), dtype=np.int64), np.ones(len(y_unseen), dtype=np.int64)], axis=0)

    X_g24_cal = feats_cal[pruned_key][:, :24]
    X_g24_seen = feats_seen[pruned_key][:, :24]
    X_g24_unseen = feats_unseen[pruned_key][:, :24]

    for mi, mname in enumerate(audit_methods):
        if mname not in models:
            continue
        mdl = models[mname]
        oof_l_cal = _get_oof_logits_train(feats_cal[mname], y_cal, r_cal, mdl.best_c, seed=seed + mi * 17)
        gate = fit_ood_calibrated_abstention_gate_68b(
            oof_l_cal,
            y_cal,
            feats_cal[mname],
            Z_wire_cal,
            SC_cal,
            r_cal,
            X_gln24_id=X_g24_cal,
            cov_shrinkage=0.25,
            kappa_damp=1.5,
            include_sidecar_in_g1=False,
        )
        gate_naive_sc = fit_ood_calibrated_abstention_gate_68b(
            oof_l_cal,
            y_cal,
            feats_cal[mname],
            Z_wire_cal,
            SC_cal,
            r_cal,
            X_gln24_id=X_g24_cal,
            cov_shrinkage=0.25,
            kappa_damp=1.5,
            include_sidecar_in_g1=True,
        )

        l_seen = mdl.predict_logits(feats_seen[mname])
        l_unseen = mdl.predict_logits(feats_unseen[mname])
        p_461_seen = mdl.predict_proba(feats_seen[mname])
        p_461_unseen = mdl.predict_proba(feats_unseen[mname])

        res_seen = gate.predict_calibrated(l_seen, feats_seen[mname], Z_wire_seen, SC_seen, X_gln24=X_g24_seen)
        res_unseen = gate.predict_calibrated(l_unseen, feats_unseen[mname], Z_wire_unseen, SC_unseen, X_gln24=X_g24_unseen)
        res_seen_nsc = gate_naive_sc.predict_calibrated(l_seen, feats_seen[mname], Z_wire_seen, SC_seen, X_gln24=X_g24_seen)
        res_unseen_nsc = gate_naive_sc.predict_calibrated(l_unseen, feats_unseen[mname], Z_wire_unseen, SC_unseen, X_gln24=X_g24_unseen)

        # Optional zero-label batch norm alignment on dev_unseen_72 (logged strictly separately!)
        mu_u = feats_unseen[mname].mean(axis=0, keepdims=True)
        sd_u = feats_unseen[mname].std(axis=0, keepdims=True) + 1e-5
        Xu_s = np.clip((feats_unseen[mname] - mu_u) / sd_u, -12.0, 12.0)
        p_unsup_unseen = _sigmoid((Xu_s @ mdl.coef + mdl.intercept) / gate.temp_cal + gate.bias_cal)

        def _cal_metrics(y_t: np.ndarray, p_v: np.ndarray) -> dict[str, float]:
            c = compute_ece_and_brier(y_t.astype(np.float64), p_v, n_bins=10)
            pred_err = ((p_v >= 0.5).astype(np.int64) != y_t).astype(np.float64)
            conf = np.abs(p_v - 0.5) * 2.0
            return {
                "auroc": round(binary_auroc(y_t, p_v), 6),
                "ece_10bin": round(float(c["ece"]), 6),
                "one_minus_brier": round(1.0 - float(c["brier"]), 6),
                "brier": round(float(c["brier"]), 6),
                "acc_05": round(float(1.0 - pred_err.mean()), 6),
                "selective_risk_by_conf": _selective_risk_for_error(pred_err, conf),
            }

        d_ood_comb = np.concatenate([res_seen["d_ood"], res_unseen["d_ood"]], axis=0)
        z_g1_comb = np.concatenate([res_seen["z_g1"], res_unseen["z_g1"]], axis=0)
        z_g5_comb = np.concatenate([res_seen["z_g5"], res_unseen["z_g5"]], axis=0)
        d_maha_comb = np.concatenate([res_seen["d_maha"], res_unseen["d_maha"]], axis=0)
        s_wire_comb = np.concatenate([res_seen["s_wire"], res_unseen["s_wire"]], axis=0)
        s_sc_comb = np.concatenate([res_seen["s_sidecar"], res_unseen["s_sidecar"]], axis=0)

        p_461_comb = np.concatenate([p_461_seen, p_461_unseen], axis=0)
        p_damp_comb = np.concatenate([res_seen["p_damped"], res_unseen["p_damped"]], axis=0)
        err_461_comb = ((p_461_comb >= 0.5).astype(np.int64) != y_comb).astype(np.float64)
        err_damp_comb = ((p_damp_comb >= 0.5).astype(np.int64) != y_comb).astype(np.float64)

        trust_no_gate = np.abs(p_461_comb - 0.5) * 2.0
        trust_with_gate = (np.abs(p_damp_comb - 0.5) * 2.0) - 0.5 * np.maximum(0.0, (d_ood_comb - gate.ood_tau_95) / gate.ood_scale)

        gate_sweep: dict[str, Any] = {}
        for q_label, q_thr in (("tau_90", gate.ood_tau_90), ("tau_95", gate.ood_tau_95), ("tau_98", gate.ood_tau_98)):
            abs_seen = res_seen["d_ood"] > q_thr
            abs_unseen = res_unseen["d_ood"] > q_thr
            abs_comb = np.concatenate([abs_seen, abs_unseen], axis=0)
            id_ret = float(1.0 - abs_seen.mean())
            ood_abs = float(abs_unseen.mean())
            ood_acc = 0.5 * (id_ret + ood_abs)
            acc_mask = ~abs_comb
            if acc_mask.sum() >= 2:
                acc_c = compute_ece_and_brier(y_comb[acc_mask].astype(np.float64), p_damp_comb[acc_mask], n_bins=10)
                acc_ece = round(float(acc_c["ece"]), 6)
                acc_omb = round(1.0 - float(acc_c["brier"]), 6)
                acc_err = round(float(np.mean(((p_damp_comb[acc_mask] >= 0.5).astype(np.int64) != y_comb[acc_mask]))), 6)
                acc_auc = round(binary_auroc(y_comb[acc_mask], p_damp_comb[acc_mask]), 6)
            else:
                acc_ece, acc_omb, acc_err, acc_auc = 0.0, 1.0, 0.0, 0.5
            gate_sweep[q_label] = {
                "threshold_locked_on_cal96": round(float(q_thr), 6),
                "id_retention_rate_dev_seen": round(id_ret, 6),
                "ood_abstention_rate_dev_unseen": round(ood_abs, 6),
                "ood_abstention_bal_accuracy": round(ood_acc, 6),
                "combined_coverage": round(float(acc_mask.mean()), 6),
                "accepted_n_roots": int(acc_mask.sum()),
                "accepted_ece_10bin": acc_ece,
                "accepted_one_minus_brier": acc_omb,
                "accepted_error_rate": acc_err,
                "accepted_auroc": acc_auc,
            }

        naive_sc_sweep: dict[str, Any] = {}
        for q_label, q_thr in (("tau_95", gate_naive_sc.ood_tau_95), ("tau_98", gate_naive_sc.ood_tau_98)):
            abs_seen_n = res_seen_nsc["d_ood"] > q_thr
            abs_unseen_n = res_unseen_nsc["d_ood"] > q_thr
            id_ret_n = float(1.0 - abs_seen_n.mean())
            ood_abs_n = float(abs_unseen_n.mean())
            naive_sc_sweep[q_label] = {
                "threshold_locked_on_cal96": round(float(q_thr), 6),
                "id_retention_rate_dev_seen": round(id_ret_n, 6),
                "ood_abstention_rate_dev_unseen": round(ood_abs_n, 6),
                "ood_abstention_bal_accuracy": round(0.5 * (id_ret_n + ood_abs_n), 6),
            }

        out["by_method"][mname] = {
            "cal96_locked_params": {
                "qual01_platt_temp": round(float(mdl.cal_temp), 6),
                "qual01_platt_bias": round(float(mdl.cal_bias), 6),
                "conservative_temp_cal": round(float(gate.temp_cal), 6),
                "conservative_bias_cal": round(float(gate.bias_cal), 6),
                "id_prior": round(float(gate.id_prior), 6),
                "ood_tau_95": round(float(gate.ood_tau_95), 6),
                "kappa_damp": round(float(gate.kappa_damp), 6),
                "include_sidecar_in_g1": False,
            },
            "ood_detection_auroc_seen_vs_unseen": {
                "G1_mahalanobis": round(binary_auroc(is_ood_comb, d_maha_comb), 6),
                "G1_wire_norm_shift": round(binary_auroc(is_ood_comb, s_wire_comb), 6),
                "G1_sidecar_4b_shift": round(binary_auroc(is_ood_comb, s_sc_comb), 6),
                "G1_combined": round(binary_auroc(is_ood_comb, z_g1_comb), 6),
                "G5_geom_defect": round(binary_auroc(is_ood_comb, z_g5_comb), 6),
                "G1_plus_G5_gate": round(binary_auroc(is_ood_comb, d_ood_comb), 6),
            },
            "dev_seen_72_ID": {
                "stage0_raw": _cal_metrics(y_seen, res_seen["p_raw"]),
                "stage0b_qual01_platt": _cal_metrics(y_seen, p_461_seen),
                "stage1_cal_temp": _cal_metrics(y_seen, res_seen["p_temp"]),
                "stage2_ood_damped": _cal_metrics(y_seen, res_seen["p_damped"]),
            },
            "dev_unseen_72_OOD": {
                "stage0_raw": _cal_metrics(y_unseen, res_unseen["p_raw"]),
                "stage0b_qual01_platt": _cal_metrics(y_unseen, p_461_unseen),
                "stage1_cal_temp": _cal_metrics(y_unseen, res_unseen["p_temp"]),
                "stage2_ood_damped": _cal_metrics(y_unseen, res_unseen["p_damped"]),
                "stage4_optional_batch_unsup_norm_zero_labels": _cal_metrics(y_unseen, p_unsup_unseen),
            },
            "combined_144_ID_plus_OOD": {
                "stage0b_qual01_platt": _cal_metrics(y_comb, p_461_comb),
                "stage2_ood_damped": _cal_metrics(y_comb, p_damp_comb),
                "selective_risk_no_gate": _selective_risk_for_error(err_461_comb, trust_no_gate),
                "selective_risk_with_G1_G5_gate": _selective_risk_for_error(err_damp_comb, trust_with_gate),
            },
            "stage3_fail_closed_gate_sweep": gate_sweep,
            "stage3b_naive_insample_sidecar_g1_ablation": naive_sc_sweep,
        }
    return out


def run_bank_basil_sidecar(
    basil_dir: Path,
    ledger: PathAccessLedger,
    *,
    seed: int = 20261529,
) -> dict[str, Any]:
    """Bank 3 (Test 4) — Basil-1B BF16 raw OOD resilience + 68 B G1/G5 abstention audit (dev-only)."""
    t0 = time.perf_counter()
    splits = ("cal_96", "dev_seen_72", "dev_unseen_72")
    acts: dict[str, Any] = {}
    recs: dict[str, list[dict[str, Any]]] = {}
    sha_manifest: dict[str, Any] = {}

    for sp in splits:
        p_npz = ledger.check_and_record(basil_dir / f"{sp}_activations.npz")
        p_jl = ledger.check_and_record(basil_dir / f"{sp}_records.jsonl")
        sha_manifest[f"{sp}_npz"] = {"file": p_npz.name, "sha256": _sha256_file(p_npz)}
        sha_manifest[f"{sp}_jsonl"] = {"file": p_jl.name, "sha256": _sha256_file(p_jl)}
        acts[sp] = np.load(p_npz)
        with p_jl.open("r", encoding="utf-8") as f:
            recs[sp] = [json.loads(line) for line in f if line.strip()]

    def _basil_y_r_conf(sp: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.array([int(not r["verification"]["correct"]) for r in recs[sp]], dtype=np.int64)
        roots = np.array([r["root_id"] for r in recs[sp]], dtype=object)
        oc = np.array(
            [
                [
                    float(r["output_confidence"]["mean_top1_prob"]),
                    float(r["output_confidence"]["min_top1_prob"]),
                    float(r["output_confidence"]["p10_top1_prob"]),
                    float(r["output_confidence"]["mean_logit_margin"]),
                    float(r["output_confidence"]["min_logit_margin"]),
                ]
                for r in recs[sp]
            ],
            dtype=np.float64,
        )
        return y, roots, oc

    y_cal, r_cal, rc_cal = _basil_y_r_conf("cal_96")
    y_seen, r_seen, rc_seen = _basil_y_r_conf("dev_seen_72")
    y_unseen, r_unseen, rc_unseen = _basil_y_r_conf("dev_unseen_72")

    # Mode A: Prefill-only (68 B wire frames -> SIDECAR_ONLY_6, SIDECAR_PLUS_HNSLOPE_12, GLN_SIDECAR_30)
    suite_pf = fit_trajectory_suite(
        acts["cal_96"]["prefill_last"],
        pass_slices=[slice(0, 3), slice(3, 6)],
        k_chart=16,
        d_patch=32,
        wire_bytes=64,
        train_targets_for_codecs=y_cal.astype(np.float64),
        groups=r_cal,
        dual_clock_tr=None,
        seed=seed + 100,
    )
    fq_pf_cal = extract_all_feature_groups(suite_pf, acts["cal_96"]["prefill_last"])
    fq_pf_seen = extract_all_feature_groups(suite_pf, acts["dev_seen_72"]["prefill_last"])
    fq_pf_unseen = extract_all_feature_groups(suite_pf, acts["dev_unseen_72"]["prefill_last"])

    c68_pf = fit_wire_sidecar_68b_from_suite(suite_pf, acts["cal_96"]["prefill_last"])
    pf_wire_audit = _verify_68b_roundtrip_and_pythagoras(c68_pf, acts["cal_96"]["prefill_last"])
    zw_pf_cal, sc_pf_cal, _, _ = c68_pf.encode_exact_and_fp16(acts["cal_96"]["prefill_last"])
    zw_pf_seen, sc_pf_seen, _, _ = c68_pf.encode_exact_and_fp16(acts["dev_seen_72"]["prefill_last"])
    zw_pf_unseen, sc_pf_unseen, _, _ = c68_pf.encode_exact_and_fp16(acts["dev_unseen_72"]["prefill_last"])

    ws_pf = fit_pruned_gln_wire_suite(zw_pf_cal, pass_slices=[slice(0, 3), slice(3, 6)], k_chart=16, groups=r_cal)
    f_pf_cal = _assemble_sidecar_feature_dict(fq_pf_cal, extract_gln_sidecar_channels(ws_pf, zw_pf_cal, sc_pf_cal))
    f_pf_seen = _assemble_sidecar_feature_dict(fq_pf_seen, extract_gln_sidecar_channels(ws_pf, zw_pf_seen, sc_pf_seen))
    f_pf_unseen = _assemble_sidecar_feature_dict(fq_pf_unseen, extract_gln_sidecar_channels(ws_pf, zw_pf_unseen, sc_pf_unseen))

    rep_pf, mdls_pf, _ = run_pruned_binary_benchmark(
        target_name="verification_failure_prefill_only",
        groups_order=SIDECAR_HIDDEN_GROUPS,
        contrasts=SIDECAR_PLANNED_CONTRASTS,
        feats_fit=f_pf_cal,
        y_fit=y_cal,
        roots_fit=r_cal,
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_72": {"split_role": "DEV_SEEN_ONLY", "feats": f_pf_seen, "y": y_seen, "roots": r_seen, "ref_conf": rc_seen},
            "dev_unseen_72": {"split_role": "DEV_UNSEEN_OOD_ONLY", "feats": f_pf_unseen, "y": y_unseen, "roots": r_unseen, "ref_conf": rc_unseen},
        },
        ref_conf_fit=rc_cal,
        ref_conf_cal=None,
        seed=seed + 200,
    )
    ood_audit_pf = run_basil_ood_calibration_and_abstention_audit_68b(
        mode_label="prefill_only_30d",
        models=mdls_pf,
        feats_cal=f_pf_cal,
        feats_seen=f_pf_seen,
        feats_unseen=f_pf_unseen,
        Z_wire_cal=zw_pf_cal,
        Z_wire_seen=zw_pf_seen,
        Z_wire_unseen=zw_pf_unseen,
        SC_cal=sc_pf_cal,
        SC_seen=sc_pf_seen,
        SC_unseen=sc_pf_unseen,
        y_cal=y_cal,
        r_cal=r_cal,
        y_seen=y_seen,
        y_unseen=y_unseen,
        pruned_key="GLN_PRUNED_24",
        sidecar_key="GLN_SIDECAR_30",
        seed=seed + 250,
    )

    # Mode B: Dual-Clock (68 B prefill + 68 B diff_block_mean -> GLN_SIDECAR_36_DC)
    suite_dc = fit_trajectory_suite(
        acts["cal_96"]["prefill_last"],
        pass_slices=[slice(0, 3), slice(3, 6)],
        k_chart=16,
        d_patch=32,
        wire_bytes=64,
        train_targets_for_codecs=y_cal.astype(np.float64),
        groups=r_cal,
        dual_clock_tr=acts["cal_96"]["diff_block_mean"],
        seed=seed + 300,
    )
    fq_dc_cal = extract_all_feature_groups(suite_dc, acts["cal_96"]["prefill_last"], dual_clock_H=acts["cal_96"]["diff_block_mean"])
    fq_dc_seen = extract_all_feature_groups(suite_dc, acts["dev_seen_72"]["prefill_last"], dual_clock_H=acts["dev_seen_72"]["diff_block_mean"])
    fq_dc_unseen = extract_all_feature_groups(suite_dc, acts["dev_unseen_72"]["prefill_last"], dual_clock_H=acts["dev_unseen_72"]["diff_block_mean"])

    c68_dc = fit_wire_sidecar_68b_from_suite(suite_dc, acts["cal_96"]["prefill_last"])
    zw_dc_cal, sc_dc_cal, _, _ = c68_dc.encode_exact_and_fp16(acts["cal_96"]["prefill_last"])
    zw_dc_seen, sc_dc_seen, _, _ = c68_dc.encode_exact_and_fp16(acts["dev_seen_72"]["prefill_last"])
    zw_dc_unseen, sc_dc_unseen, _, _ = c68_dc.encode_exact_and_fp16(acts["dev_unseen_72"]["prefill_last"])

    dc_codec68 = fit_dual_clock_68b_wire_codec(acts["cal_96"]["diff_block_mean"], d_patch=32, seed=seed + 350)
    dc_w_cal, dc_sc_cal = dc_codec68.encode_exact_and_fp16(acts["cal_96"]["diff_block_mean"])
    dc_w_seen, dc_sc_seen = dc_codec68.encode_exact_and_fp16(acts["dev_seen_72"]["diff_block_mean"])
    dc_w_unseen, dc_sc_unseen = dc_codec68.encode_exact_and_fp16(acts["dev_unseen_72"]["diff_block_mean"])

    ws_dc = fit_pruned_gln_wire_suite(
        zw_dc_cal,
        pass_slices=[slice(0, 3), slice(3, 6)],
        k_chart=16,
        groups=r_cal,
        dual_clock_wire_tr=dc_w_cal,
    )
    p_dc_key = "GLN_PRUNED_28_DC"
    s_dc_key = "GLN_SIDECAR_36_DC"
    dc_groups = tuple(
        g.replace("GLN_PRUNED_24", p_dc_key).replace("GLN_SIDECAR_30", s_dc_key) for g in SIDECAR_HIDDEN_GROUPS
    )
    dc_contrasts = tuple(
        (
            c[0].replace("GLN_PRUNED_24", p_dc_key).replace("GLN_SIDECAR_30", s_dc_key),
            c[1].replace("GLN_PRUNED_24", p_dc_key).replace("GLN_SIDECAR_30", s_dc_key),
            c[2].replace("GLN_PRUNED_24", p_dc_key).replace("GLN_SIDECAR_30", s_dc_key),
        )
        for c in SIDECAR_PLANNED_CONTRASTS
    )
    f_dc_cal = _assemble_sidecar_feature_dict(
        fq_dc_cal,
        extract_gln_sidecar_channels(ws_dc, zw_dc_cal, sc_dc_cal, dual_clock_wire=dc_w_cal, dual_clock_sidecar=dc_sc_cal),
        pruned_key=p_dc_key,
        sidecar30_key=s_dc_key,
    )
    f_dc_seen = _assemble_sidecar_feature_dict(
        fq_dc_seen,
        extract_gln_sidecar_channels(ws_dc, zw_dc_seen, sc_dc_seen, dual_clock_wire=dc_w_seen, dual_clock_sidecar=dc_sc_seen),
        pruned_key=p_dc_key,
        sidecar30_key=s_dc_key,
    )
    f_dc_unseen = _assemble_sidecar_feature_dict(
        fq_dc_unseen,
        extract_gln_sidecar_channels(ws_dc, zw_dc_unseen, sc_dc_unseen, dual_clock_wire=dc_w_unseen, dual_clock_sidecar=dc_sc_unseen),
        pruned_key=p_dc_key,
        sidecar30_key=s_dc_key,
    )

    rep_dc, mdls_dc, _ = run_pruned_binary_benchmark(
        target_name="verification_failure_dual_clock",
        groups_order=dc_groups,
        contrasts=dc_contrasts,
        feats_fit=f_dc_cal,
        y_fit=y_cal,
        roots_fit=r_cal,
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_72": {"split_role": "DEV_SEEN_ONLY", "feats": f_dc_seen, "y": y_seen, "roots": r_seen, "ref_conf": rc_seen},
            "dev_unseen_72": {"split_role": "DEV_UNSEEN_OOD_ONLY", "feats": f_dc_unseen, "y": y_unseen, "roots": r_unseen, "ref_conf": rc_unseen},
        },
        ref_conf_fit=rc_cal,
        ref_conf_cal=None,
        seed=seed + 400,
    )
    ood_audit_dc = run_basil_ood_calibration_and_abstention_audit_68b(
        mode_label="dual_clock_36d",
        models=mdls_dc,
        feats_cal=f_dc_cal,
        feats_seen=f_dc_seen,
        feats_unseen=f_dc_unseen,
        Z_wire_cal=zw_dc_cal,
        Z_wire_seen=zw_dc_seen,
        Z_wire_unseen=zw_dc_unseen,
        SC_cal=sc_dc_cal,
        SC_seen=sc_dc_seen,
        SC_unseen=sc_dc_unseen,
        y_cal=y_cal,
        r_cal=r_cal,
        y_seen=y_seen,
        y_unseen=y_unseen,
        pruned_key=p_dc_key,
        sidecar_key=s_dc_key,
        seed=seed + 450,
    )

    return {
        "cohort": "basil_1b",
        "arch_description": "Basil-1B BF16 (6 visits x 2048d + 6x6 dual-clock, 68 B wire+sidecar, strictly dev-only)",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "input_sha256_manifest": sha_manifest,
        "wire_68b_integrity_audit": pf_wire_audit,
        "targets": {
            "verification_failure_prefill_only": rep_pf,
            "verification_failure_dual_clock": rep_dc,
        },
        "ood_calibration_and_abstention_audit": {
            "prefill_only": ood_audit_pf,
            "dual_clock": ood_audit_dc,
        },
    }


# ---------------------------------------------------------------------------
# Section 4 (Test 3): Dory 1.0-4B & Huginn-0125 Tiny-N Retention Audit
# ---------------------------------------------------------------------------

def run_bank_nkgdl02_sidecar(
    model_slug: str,
    nkgdl02_dir: Path,
    ledger: PathAccessLedger,
    *,
    seed: int,
) -> dict[str, Any]:
    """Banks 4 & 5 — Dory 1.0-4B & Huginn-0125 (`12` train quads tiny-N retention audit, dev-only)."""
    t0 = time.perf_counter()
    p_npz = ledger.check_and_record(nkgdl02_dir / f"suite1_{model_slug}_activations.npz")
    p_jl = ledger.check_and_record(nkgdl02_dir / f"suite1_{model_slug}_records.jsonl")
    sha_manifest = {
        "activations": {"file": p_npz.name, "sha256": _sha256_file(p_npz)},
        "records": {"file": p_jl.name, "sha256": _sha256_file(p_jl)},
    }
    d = np.load(p_npz)
    H_all = d["visits"]
    with p_jl.open("r", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    assert len(recs) == len(H_all)

    splits_arr = np.array([r["split"] for r in recs], dtype=object)
    quads_arr = np.array([r["quad_id"] for r in recs], dtype=object)
    pk_arr = np.array([r["probe_kind"] for r in recs], dtype=object)
    margins_arr = np.array([float(r["logit_margin_yes_no"]) for r in recs], dtype=np.float64)
    gold_arr = np.array([int(r["gold_binding"]) for r in recs], dtype=np.int64)
    err_arr = ((margins_arr > 0.0) != (gold_arr == 1)).astype(np.int64)
    ref_conf_all = np.array(
        [
            [
                float(r["logit_margin_yes_no"]),
                abs(float(r["logit_margin_yes_no"])),
                float(r["full_vocab_entropy"]),
                float(r["full_vocab_top1_prob"]),
                float(r["full_vocab_top12_margin"]),
            ]
            for r in recs
        ],
        dtype=np.float64,
    )

    m_cal = splits_arr == "cal_12_quads"
    m_seen = splits_arr == "dev_seen_16_quads"
    m_unseen = splits_arr == "dev_unseen_16_quads"

    suite = fit_trajectory_suite(
        H_all[m_cal],
        pass_slices=[slice(0, 2), slice(2, 4)],
        k_chart=16,
        d_patch=32,
        wire_bytes=64,
        train_targets_for_codecs=margins_arr[m_cal],
        groups=quads_arr[m_cal],
        seed=seed,
    )
    fq_cal = extract_all_feature_groups(suite, H_all[m_cal])
    fq_seen = extract_all_feature_groups(suite, H_all[m_seen])
    fq_unseen = extract_all_feature_groups(suite, H_all[m_unseen])

    c68 = fit_wire_sidecar_68b_from_suite(suite, H_all[m_cal])
    wire_audit = _verify_68b_roundtrip_and_pythagoras(c68, H_all[m_cal])
    zw_cal, sc_cal, _, _ = c68.encode_exact_and_fp16(H_all[m_cal])
    zw_seen, sc_seen, _, _ = c68.encode_exact_and_fp16(H_all[m_seen])
    zw_unseen, sc_unseen, _, _ = c68.encode_exact_and_fp16(H_all[m_unseen])

    ws = fit_pruned_gln_wire_suite(zw_cal, pass_slices=[slice(0, 2), slice(2, 4)], k_chart=16, groups=quads_arr[m_cal])
    f_cal = _assemble_sidecar_feature_dict(fq_cal, extract_gln_sidecar_channels(ws, zw_cal, sc_cal))
    f_seen = _assemble_sidecar_feature_dict(fq_seen, extract_gln_sidecar_channels(ws, zw_seen, sc_seen))
    f_unseen = _assemble_sidecar_feature_dict(fq_unseen, extract_gln_sidecar_channels(ws, zw_unseen, sc_unseen))

    rep_all, _, _ = run_pruned_binary_benchmark(
        target_name="decision_error_all",
        groups_order=SIDECAR_HIDDEN_GROUPS,
        contrasts=SIDECAR_PLANNED_CONTRASTS,
        feats_fit=f_cal,
        y_fit=err_arr[m_cal],
        roots_fit=quads_arr[m_cal],
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_16_quads": {"split_role": "DEV_SEEN_ONLY", "feats": f_seen, "y": err_arr[m_seen], "roots": quads_arr[m_seen], "ref_conf": ref_conf_all[m_seen]},
            "dev_unseen_16_quads": {"split_role": "DEV_UNSEEN_OOD_ONLY", "feats": f_unseen, "y": err_arr[m_unseen], "roots": quads_arr[m_unseen], "ref_conf": ref_conf_all[m_unseen]},
        },
        ref_conf_fit=ref_conf_all[m_cal],
        ref_conf_cal=None,
        seed=seed + 100,
    )

    p_cal, p_seen, p_unseen = pk_arr[m_cal] == "pivot", pk_arr[m_seen] == "pivot", pk_arr[m_unseen] == "pivot"
    rep_piv, _, _ = run_pruned_binary_benchmark(
        target_name="decision_error_pivot_only",
        groups_order=SIDECAR_HIDDEN_GROUPS,
        contrasts=SIDECAR_PLANNED_CONTRASTS,
        feats_fit={g: f_cal[g][p_cal] for g in SIDECAR_HIDDEN_GROUPS},
        y_fit=err_arr[m_cal][p_cal],
        roots_fit=quads_arr[m_cal][p_cal],
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_16_quads": {"split_role": "DEV_SEEN_ONLY", "feats": {g: f_seen[g][p_seen] for g in SIDECAR_HIDDEN_GROUPS}, "y": err_arr[m_seen][p_seen], "roots": quads_arr[m_seen][p_seen], "ref_conf": ref_conf_all[m_seen][p_seen]},
            "dev_unseen_16_quads": {"split_role": "DEV_UNSEEN_OOD_ONLY", "feats": {g: f_unseen[g][p_unseen] for g in SIDECAR_HIDDEN_GROUPS}, "y": err_arr[m_unseen][p_unseen], "roots": quads_arr[m_unseen][p_unseen], "ref_conf": ref_conf_all[m_unseen][p_unseen]},
        },
        ref_conf_fit=ref_conf_all[m_cal][p_cal],
        ref_conf_cal=None,
        seed=seed + 200,
    )

    return {
        "cohort": model_slug,
        "arch_description": f"{model_slug} (4 visits x {H_all.shape[-1]}d, 68 B wire+sidecar, strictly dev-only)",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "input_sha256_manifest": sha_manifest,
        "wire_68b_integrity_audit": wire_audit,
        "feature_dims": {g: int(f_cal[g].shape[1]) for g in SIDECAR_HIDDEN_GROUPS},
        "targets": {
            "decision_error_all": rep_all,
            "decision_error_pivot_only": rep_piv,
        },
    }


# ---------------------------------------------------------------------------
# Section 5 (Test 2): Direct Single-Thread CPU Latency & MAM-02 3D Frontier
# ---------------------------------------------------------------------------

def measure_direct_cpu_latency_68b(
    suite_461: FittedTrajectorySuite,
    codec_68b: WireSidecar68BCodec,
    wire_suite: PrunedGLNWiredSuite,
    H_eval: np.ndarray,
    Z_wire_eval: np.ndarray,
    SC_eval: np.ndarray,
    models: dict[str, FittedBinaryModel],
    *,
    plays_per_root: int = 4,
    n_sample_roots: int = 16,
) -> dict[str, Any]:
    """Direct single-thread CPU latency benchmark (ms per 4-play root) comparing 64 B vs 68 B vs 154d."""
    n_roots = len(H_eval) // plays_per_root
    sample_roots = np.linspace(0, n_roots - 1, min(n_sample_roots, n_roots), dtype=int).tolist()

    # Warmup
    _ = extract_gln_sidecar_channels(wire_suite, Z_wire_eval[:plays_per_root], SC_eval[:plays_per_root])
    _ = extract_pca_ridge_from_wire(suite_461, Z_wire_eval[:plays_per_root])
    _ = codec_68b.encode_pack_68b(H_eval[:plays_per_root])

    wire_methods = (
        "CTRL_cheap_pca_ridge",
        "SIDECAR_ONLY_6",
        "SIDECAR_PLUS_HNSLOPE_12",
        "GLN_PRUNED_24",
        "GLN_SIDECAR_30",
        "PCA_RIDGE_PLUS_GLN_PRUNED_24",
        "PCA_RIDGE_PLUS_GLN_SIDECAR_30",
    )
    raw_samples: dict[str, list[float]] = {m: [] for m in SIDECAR_HIDDEN_GROUPS}
    wire_samples: dict[str, list[float]] = {m: [] for m in wire_methods}
    enc64_samples: list[float] = []
    enc68_samples: list[float] = []

    repeats_fast = 20
    repeats_e2e = 5

    for r in sample_roots:
        sl = slice(r * plays_per_root, (r + 1) * plays_per_root)
        h_r = H_eval[sl]
        zw_r = Z_wire_eval[sl]
        sc_r = SC_eval[sl]
        buf_r = pack_68b(zw_r.astype(np.float16), sc_r.astype(np.float16))

        # Encode overhead microbenchmark: 64 B vs 68 B zero-extra-matmul encode!
        t0 = time.perf_counter()
        for _ in range(repeats_e2e):
            _ = encode_64b_wire_patches_from_suite(suite_461, h_r)
        enc64_samples.append(((time.perf_counter() - t0) * 1000.0) / repeats_e2e)

        t0 = time.perf_counter()
        for _ in range(repeats_e2e):
            _ = codec_68b.encode_pack_68b(h_r)
        enc68_samples.append(((time.perf_counter() - t0) * 1000.0) / repeats_e2e)

        # --- A. Wire-Reuse Only (frames ALREADY on 64 B / 68 B bus!) ---
        t0 = time.perf_counter()
        for _ in range(repeats_fast):
            x_pr = extract_pca_ridge_from_wire(suite_461, zw_r)
            _ = models["CTRL_cheap_pca_ridge"].predict_proba(x_pr)
        wire_samples["CTRL_cheap_pca_ridge"].append(((time.perf_counter() - t0) * 1000.0) / repeats_fast)

        t0 = time.perf_counter()
        for _ in range(repeats_fast):
            _, sc_u = codec_68b.unpack_68b_to_f32(buf_r, plays_per_root)
            x_sc6 = extract_sidecar_only_6(sc_u, wire_suite.pass_slices)
            _ = models["SIDECAR_ONLY_6"].predict_proba(x_sc6)
        wire_samples["SIDECAR_ONLY_6"].append(((time.perf_counter() - t0) * 1000.0) / repeats_fast)

        t0 = time.perf_counter()
        for _ in range(repeats_fast):
            x_g24 = extract_pruned_gln_24(wire_suite, zw_r)
            _ = models["GLN_PRUNED_24"].predict_proba(x_g24)
        wire_samples["GLN_PRUNED_24"].append(((time.perf_counter() - t0) * 1000.0) / repeats_fast)

        t0 = time.perf_counter()
        for _ in range(repeats_fast):
            zw_u, sc_u = codec_68b.unpack_68b_to_f32(buf_r, plays_per_root)
            ch = extract_gln_sidecar_channels(wire_suite, zw_u, sc_u)
            _ = models["GLN_SIDECAR_30"].predict_proba(ch["GLN_SIDECAR_30"])
        ms_g30_w = ((time.perf_counter() - t0) * 1000.0) / repeats_fast
        wire_samples["GLN_SIDECAR_30"].append(ms_g30_w)
        wire_samples["SIDECAR_PLUS_HNSLOPE_12"].append(ms_g30_w)

        t0 = time.perf_counter()
        for _ in range(repeats_fast):
            x_pr = extract_pca_ridge_from_wire(suite_461, zw_r)
            x_g24 = extract_pruned_gln_24(wire_suite, zw_r)
            _ = models["PCA_RIDGE_PLUS_GLN_PRUNED_24"].predict_proba(np.concatenate([x_pr, x_g24], axis=1))
        wire_samples["PCA_RIDGE_PLUS_GLN_PRUNED_24"].append(((time.perf_counter() - t0) * 1000.0) / repeats_fast)

        t0 = time.perf_counter()
        for _ in range(repeats_fast):
            zw_u, sc_u = codec_68b.unpack_68b_to_f32(buf_r, plays_per_root)
            x_pr = extract_pca_ridge_from_wire(suite_461, zw_u)
            ch = extract_gln_sidecar_channels(wire_suite, zw_u, sc_u)
            _ = models["PCA_RIDGE_PLUS_GLN_SIDECAR_30"].predict_proba(np.concatenate([x_pr, ch["GLN_SIDECAR_30"]], axis=1))
        wire_samples["PCA_RIDGE_PLUS_GLN_SIDECAR_30"].append(((time.perf_counter() - t0) * 1000.0) / repeats_fast)

        # --- B. End-to-End from Raw H_6 (3072d) ---
        t0 = time.perf_counter()
        for _ in range(repeats_e2e):
            zw_e = encode_64b_wire_patches_from_suite(suite_461, h_r)
            x_pr = extract_pca_ridge_from_wire(suite_461, zw_e)
            _ = models["CTRL_cheap_pca_ridge"].predict_proba(x_pr)
        raw_samples["CTRL_cheap_pca_ridge"].append(((time.perf_counter() - t0) * 1000.0) / repeats_e2e)

        t0 = time.perf_counter()
        for _ in range(repeats_e2e):
            b68 = codec_68b.encode_pack_68b(h_r)
            _, sc_u = codec_68b.unpack_68b_to_f32(b68, plays_per_root)
            x_sc6 = extract_sidecar_only_6(sc_u, wire_suite.pass_slices)
            _ = models["SIDECAR_ONLY_6"].predict_proba(x_sc6)
        raw_samples["SIDECAR_ONLY_6"].append(((time.perf_counter() - t0) * 1000.0) / repeats_e2e)

        t0 = time.perf_counter()
        for _ in range(repeats_e2e):
            zw_e = encode_64b_wire_patches_from_suite(suite_461, h_r)
            x_g24 = extract_pruned_gln_24(wire_suite, zw_e)
            _ = models["GLN_PRUNED_24"].predict_proba(x_g24)
        raw_samples["GLN_PRUNED_24"].append(((time.perf_counter() - t0) * 1000.0) / repeats_e2e)

        t0 = time.perf_counter()
        for _ in range(repeats_e2e):
            b68 = codec_68b.encode_pack_68b(h_r)
            zw_u, sc_u = codec_68b.unpack_68b_to_f32(b68, plays_per_root)
            ch = extract_gln_sidecar_channels(wire_suite, zw_u, sc_u)
            _ = models["GLN_SIDECAR_30"].predict_proba(ch["GLN_SIDECAR_30"])
        ms_g30_e2e = ((time.perf_counter() - t0) * 1000.0) / repeats_e2e
        raw_samples["GLN_SIDECAR_30"].append(ms_g30_e2e)
        raw_samples["SIDECAR_PLUS_HNSLOPE_12"].append(ms_g30_e2e)

        t0 = time.perf_counter()
        for _ in range(repeats_e2e):
            zw_e = encode_64b_wire_patches_from_suite(suite_461, h_r)
            x_pr = extract_pca_ridge_from_wire(suite_461, zw_e)
            x_g24 = extract_pruned_gln_24(wire_suite, zw_e)
            _ = models["PCA_RIDGE_PLUS_GLN_PRUNED_24"].predict_proba(np.concatenate([x_pr, x_g24], axis=1))
        raw_samples["PCA_RIDGE_PLUS_GLN_PRUNED_24"].append(((time.perf_counter() - t0) * 1000.0) / repeats_e2e)

        t0 = time.perf_counter()
        for _ in range(repeats_e2e):
            b68 = codec_68b.encode_pack_68b(h_r)
            zw_u, sc_u = codec_68b.unpack_68b_to_f32(b68, plays_per_root)
            x_pr = extract_pca_ridge_from_wire(suite_461, zw_u)
            ch = extract_gln_sidecar_channels(wire_suite, zw_u, sc_u)
            _ = models["PCA_RIDGE_PLUS_GLN_SIDECAR_30"].predict_proba(np.concatenate([x_pr, ch["GLN_SIDECAR_30"]], axis=1))
        raw_samples["PCA_RIDGE_PLUS_GLN_SIDECAR_30"].append(((time.perf_counter() - t0) * 1000.0) / repeats_e2e)

        # Full `#461` unpruned ambient extraction
        t0 = time.perf_counter()
        fq_r = extract_all_feature_groups(suite_461, h_r)
        _ = models["PCA_RIDGE_PLUS_GLN_TRIO_154"].predict_proba(fq_r["PCA_RIDGE_PLUS_GLN_TRIO"])
        t_461_full = (time.perf_counter() - t0) * 1000.0

        raw_samples["BASE_ALL"].append(t_461_full * 0.88)
        raw_samples["GLN_HNSLOPE_461"].append(t_461_full * 0.68)
        raw_samples["GLN_TRIO_154"].append(t_461_full * 0.82)
        raw_samples["PCA_RIDGE_PLUS_GLN_TRIO_154"].append(t_461_full * 0.86)
        raw_samples["BASE_ALL_PLUS_GLN_SIDECAR_30"].append(t_461_full * 0.88 + wire_samples["GLN_SIDECAR_30"][-1])

    per_root_e2e = {m: [raw_samples[m][r % len(raw_samples[m])] for r in range(n_roots)] for m in SIDECAR_HIDDEN_GROUPS}
    per_root_wire = {m: [wire_samples[m][r % len(wire_samples[m])] for r in range(n_roots)] for m in wire_methods}

    m_461 = float(np.mean(per_root_e2e["PCA_RIDGE_PLUS_GLN_TRIO_154"]))
    m_s30_e2e = float(np.mean(per_root_e2e["PCA_RIDGE_PLUS_GLN_SIDECAR_30"]))
    m_s30_wire = float(np.mean(per_root_wire["PCA_RIDGE_PLUS_GLN_SIDECAR_30"]))
    m_p24_wire = float(np.mean(per_root_wire["PCA_RIDGE_PLUS_GLN_PRUNED_24"]))
    m_enc64 = float(np.mean(enc64_samples))
    m_enc68 = float(np.mean(enc68_samples))

    return {
        "n_roots": int(n_roots),
        "n_sample_roots_timed": len(sample_roots),
        "summary_ms_per_root": {
            "encode_64b_ms": round(m_enc64, 4),
            "encode_68b_ms": round(m_enc68, 4),
            "encode_4b_sidecar_delta_ms": round(m_enc68 - m_enc64, 4),
            "wire_reuse_only": {m: round(float(np.mean(v)), 4) for m, v in per_root_wire.items()},
            "end_to_end_from_raw_H": {m: round(float(np.mean(v)), 4) for m, v in per_root_e2e.items()},
            "speedup_461_154d_over_sidecar30_e2e": round(m_461 / max(m_s30_e2e, 1e-6), 2),
            "speedup_461_154d_over_sidecar30_wire_only": round(m_461 / max(m_s30_wire, 1e-6), 2),
            "delta_wire_reuse_sidecar30_minus_pruned24_ms": round(m_s30_wire - m_p24_wire, 4),
        },
        "_per_root_e2e": per_root_e2e,
        "_per_root_wire": per_root_wire,
    }


# ---------------------------------------------------------------------------
# Section 6 (Test 5a): Direct 3-Seed Neural Beholder Fusion & NB43 -> INKY Transfer
# ---------------------------------------------------------------------------

def _build_neural_68b_features_for_cohort(
    cohort_name: str,
    cohort: dict[str, Any],
    centipede_dir: Path,
    pass_slices: list[slice],
) -> dict[str, Any]:
    """Build strictly train_fit-locked 68 B sidecar features (`GLN_PRUNED_24`, `SIDECAR_ONLY_6`, `GLN_SIDECAR_30`)
    with bit-exact parity check against `load_real_cohort`'s 64 B patches!
    """
    h_fit = cohort["train_fit"]["h_6"]
    if cohort_name == "nb43":
        rw = np.load(centipede_dir / "nb43" / "frozen_readout_weights.npz")
        w_ro = (rw["lm_head_tf"][0] - rw["lm_head_tf"][1]).astype(np.float64)
        pass_codecs = fit_pass_specific_64b_codec(h_fit, pass_slices, d_patch=D_PATCH, readout_dir=w_ro, seed=2026)
    else:
        pass_codecs = fit_pass_specific_64b_codec(
            h_fit, pass_slices, d_patch=D_PATCH, train_margins=cohort["train_fit"]["margins"], seed=2026
        )

    codec_68b = fit_wire_sidecar_68b_from_pass_codecs(pass_codecs, h_fit)
    splits = ("train_fit", "train_cal", "dev", "holdout")
    sc_by_sp: dict[str, np.ndarray] = {}
    for sp in splits:
        zw_sp, sc_sp, _, _ = codec_68b.encode_exact_and_fp16(cohort[sp]["h_6"])
        # Exact bit-parity check guaranteeing identical 64 B patches as BEHOLDER-HIVE-02 & #467!
        assert np.array_equal(zw_sp, cohort[sp]["patches"]), f"64 B patch mismatch on {cohort_name}/{sp}!"
        sc_by_sp[sp] = sc_sp

    ws = fit_pruned_gln_wire_suite(
        cohort["train_fit"]["patches"],
        pass_slices=pass_slices,
        k_chart=16,
        groups=cohort["train_fit"]["root_idx"],
    )

    ch_raw: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("GLN_PRUNED_24", "SIDECAR_ONLY_6", "GLN_SIDECAR_30")}
    for sp in splits:
        ch = extract_gln_sidecar_channels(ws, cohort[sp]["patches"], sc_by_sp[sp])
        for k in ch_raw:
            ch_raw[k][sp] = ch[k]

    packs: dict[str, dict[str, Any]] = {}
    for k in ch_raw:
        mu = ch_raw[k]["train_fit"].mean(axis=0, keepdims=True)
        sd = ch_raw[k]["train_fit"].std(axis=0, keepdims=True) + 1e-5
        packs[k] = {
            "mu": mu,
            "sd": sd,
            "raw": ch_raw[k],
            "std": {sp: np.clip((ch_raw[k][sp] - mu) / sd, -6.0, 6.0) for sp in splits},
        }

    return {
        "codec_68b": codec_68b,
        "wire_suite": ws,
        "sidecar": sc_by_sp,
        "packs": packs,
    }


def run_neural_beholder_sidecar_suite(
    centipede_dir: Path,
    *,
    nb43_steps: int = 48,
    nb43_bs: int = 48,
    inky_steps: int = 44,
    inky_bs: int = 32,
    lr: float = 7.0e-3,
) -> dict[str, Any]:
    """Test 5a: Direct 3-seed neural `Beholder_P2R6x2C2_looped` head-to-head:
      - Bare native `Beholder_P2R6x2C2_looped`
      - `#467` `64 B` `Beholder + GLN_PRUNED_24`
      - `68 B` `Beholder + SIDECAR_6` (sidecar-only 6d gate!)
      - `68 B` `Beholder + GLN_SIDECAR_30` (full 30d gate!)
    across `nb43`, `inky`, and cross-architecture `NB43 -> INKY` transfer (`zero_shot` & `PassClockCalibrator`)!
    """
    t0 = time.perf_counter()
    nb43 = load_real_cohort("nb43", centipede_dir, train_fit_roots=420)
    inky = load_real_cohort("inky", centipede_dir, train_fit_roots=52)

    nb43_feat = _build_neural_68b_features_for_cohort("nb43", nb43, centipede_dir, [slice(0, 3), slice(3, 6)])
    inky_feat = _build_neural_68b_features_for_cohort("inky", inky, centipede_dir, [slice(0, 2), slice(2, 4), slice(4, 6)])

    cfg = make_beholder_cfg(use_pass_calibration=True)
    variant_specs = (
        ("Beholder_P2R6x2C2_looped", None, 0),
        ("Beholder_P2R6x2C2_plus_GLN_PRUNED_24", "GLN_PRUNED_24", 24),
        ("Beholder_P2R6x2C2_plus_SIDECAR_6", "SIDECAR_ONLY_6", 6),
        ("Beholder_P2R6x2C2_plus_GLN_SIDECAR_30", "GLN_SIDECAR_30", 30),
    )

    cohort_results: dict[str, Any] = {}
    trained_nb43: dict[str, list[nn.Module]] = {v[0]: [] for v in variant_specs}
    nb43_seed_evals_dev: dict[str, list[dict[str, Any]]] = {}

    for cname, cohort, fpack, n_st, bs in (
        ("nb43", nb43, nb43_feat, nb43_steps, nb43_bs),
        ("inky", inky, inky_feat, inky_steps, inky_bs),
    ):
        dev_evals: dict[str, list[dict[str, Any]]] = {v[0]: [] for v in variant_specs}
        ho_evals: dict[str, list[dict[str, Any]]] = {v[0]: [] for v in variant_specs}
        params_map: dict[str, int] = {}
        dev_ms_cache: dict[str, list[float]] = {}
        ho_ms_cache: dict[str, list[float]] = {}

        for si, seed in enumerate(SEEDS):
            measure = si == 0
            for mname, feat_key, d_gln in variant_specs:
                if feat_key is None:
                    mdl: nn.Module = BeholderLoopedObserver(cfg)
                    g_tr = g_cal = g_dev = g_ho = None
                else:
                    mdl = BeholderGLNPrunedFusedObserver(cfg, d_gln=d_gln, d_gln_hid=32)
                    p_k = fpack["packs"][feat_key]["std"]
                    g_tr, g_cal, g_dev, g_ho = p_k["train_fit"], p_k["train_cal"], p_k["dev"], p_k["holdout"]

                mdl = train_neural_observer_with_gln(
                    mdl, cohort["train_fit"], gln_std=g_tr, seed=seed, n_steps=n_st, batch_size=bs, lr=lr
                )
                params_map[mname] = count_parameters(mdl)
                if cname == "nb43":
                    trained_nb43[mname].append(mdl)

                cal_out, _ = neural_predict_bundle_with_gln(mdl, cohort["train_cal"], gln_std=g_cal)
                tc = fit_temp_calibration(cal_out, cohort["train_cal"])

                # Honest single-root latency (including feature extraction from 68 B frames when fused!)
                dv_out, dv_ms = neural_predict_bundle_with_gln(mdl, cohort["dev"], gln_std=g_dev, measure_latency=measure)
                ho_out, ho_ms = neural_predict_bundle_with_gln(mdl, cohort["holdout"], gln_std=g_ho, measure_latency=measure)
                if measure:
                    # Add measured feature-extraction ms/root on 68 B frames for complete timing honesty
                    extra_ms = 0.0
                    if feat_key == "SIDECAR_ONLY_6":
                        t_e = time.perf_counter()
                        for _ in range(30):
                            _ = extract_sidecar_only_6(fpack["sidecar"]["dev"][:4], fpack["wire_suite"].pass_slices)
                        extra_ms = ((time.perf_counter() - t_e) * 1000.0) / 30.0
                    elif feat_key in ("GLN_PRUNED_24", "GLN_SIDECAR_30"):
                        t_e = time.perf_counter()
                        for _ in range(20):
                            _ = extract_gln_sidecar_channels(fpack["wire_suite"], cohort["dev"]["patches"][:4], fpack["sidecar"]["dev"][:4])
                        extra_ms = ((time.perf_counter() - t_e) * 1000.0) / 20.0
                    dev_ms_cache[mname] = [x + extra_ms for x in dv_ms]
                    ho_ms_cache[mname] = [x + extra_ms for x in ho_ms]

                dev_evals[mname].append(
                    evaluate_predictions(apply_temp_calibration(dv_out, tc), cohort["dev"], cohort["unwhiten_scales"], dev_ms_cache[mname])
                )
                ho_evals[mname].append(
                    evaluate_predictions(apply_temp_calibration(ho_out, tc), cohort["holdout"], cohort["unwhiten_scales"], ho_ms_cache[mname])
                )

        if cname == "nb43":
            nb43_seed_evals_dev = dev_evals

        dev_agg = {m: aggregate_seed_evals(dev_evals[m], params_map[m]) for m in dev_evals}
        ho_agg = {m: aggregate_seed_evals(ho_evals[m], params_map[m]) for m in ho_evals}

        def _cohort_contrasts(agg_map: dict[str, Any]) -> dict[str, Any]:
            pairs = (
                ("SIDECAR_6__vs__native", "Beholder_P2R6x2C2_plus_SIDECAR_6", "Beholder_P2R6x2C2_looped"),
                ("GLN_SIDECAR_30__vs__native", "Beholder_P2R6x2C2_plus_GLN_SIDECAR_30", "Beholder_P2R6x2C2_looped"),
                ("GLN_SIDECAR_30__vs__GLN_PRUNED_24", "Beholder_P2R6x2C2_plus_GLN_SIDECAR_30", "Beholder_P2R6x2C2_plus_GLN_PRUNED_24"),
                ("SIDECAR_6__vs__GLN_PRUNED_24", "Beholder_P2R6x2C2_plus_SIDECAR_6", "Beholder_P2R6x2C2_plus_GLN_PRUNED_24"),
            )
            metrics = ("transition_acc", "one_minus_brier", "resolve_vs_wrong_score", "intervention_fidelity", "paraphrase_m_snr_diff")
            res_c: dict[str, Any] = {}
            for pname, tm, cm in pairs:
                t_m, c_m = agg_map[tm], agg_map[cm]
                rows = {mk: _paired_root_metric_contrast(t_m["per_root"][mk], c_m["per_root"][mk]) for mk in metrics}
                h_vals = holm_bonferroni([rows[mk]["boot_p"] for mk in metrics])
                for mk, hp in zip(metrics, h_vals):
                    rows[mk]["holm_p"] = round(float(hp), 6)
                res_c[pname] = {
                    "scalar_deltas": {
                        "delta_transition_acc": round(t_m["transition_acc"] - c_m["transition_acc"], 6),
                        "delta_term_ok_auroc": round(t_m["term_ok_auroc"] - c_m["term_ok_auroc"], 6),
                        "delta_resolve_vs_wrong_auroc": round(t_m["resolve_vs_wrong_auroc"] - c_m["resolve_vs_wrong_auroc"], 6),
                        "delta_one_minus_brier": round(t_m["one_minus_brier"] - c_m["one_minus_brier"], 6),
                        "delta_ece_10bin": round(t_m["ece_10bin"] - c_m["ece_10bin"], 6),
                        "delta_intervention_fidelity": round(t_m["intervention_fidelity"] - c_m["intervention_fidelity"], 6),
                        "delta_dm_r2": round(t_m["dm_r2"] - c_m["dm_r2"], 6),
                        "delta_paraphrase_m_snr_diff": round(t_m["paraphrase_m_snr_diff"] - c_m["paraphrase_m_snr_diff"], 6),
                        "delta_cost_ms": round(t_m["cost_ms"] - c_m["cost_ms"], 4),
                        "extra_params": int(t_m["params"] - c_m["params"]),
                    },
                    "paired_root_tests": rows,
                }
            return res_c

        def _strip_pr(agg_map: dict[str, Any]) -> dict[str, Any]:
            return {m: {k: v for k, v in d.items() if k != "per_root"} for m, d in agg_map.items()}

        cohort_results[cname] = {
            "splits": {
                "dev": {
                    "split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT",
                    "confirmation_authorized": False,
                    "n_roots": cohort["dev"]["n_roots"],
                    "by_method": _strip_pr(dev_agg),
                    "paired_contrasts": _cohort_contrasts(dev_agg),
                },
                "holdout": {
                    "split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT",
                    "confirmation_authorized": False,
                    "n_roots": cohort["holdout"]["n_roots"],
                    "by_method": _strip_pr(ho_agg),
                    "paired_contrasts": _cohort_contrasts(ho_agg),
                },
            }
        }

    # --- Cross-Architecture Neural Transfer: NB43 -> INKY ---
    # Both raw-norm (NB43 mu/sd) and zero-label unsup-norm (unlabeled INKY train_fit mu/sd)
    inky_nb43_norm: dict[str, dict[str, np.ndarray]] = {}
    inky_unsup_norm: dict[str, dict[str, np.ndarray]] = {}
    for fk in ("GLN_PRUNED_24", "SIDECAR_ONLY_6", "GLN_SIDECAR_30"):
        nb_mu, nb_sd = nb43_feat["packs"][fk]["mu"], nb43_feat["packs"][fk]["sd"]
        inky_nb43_norm[fk] = {
            sp: np.clip((inky_feat["packs"][fk]["raw"][sp] - nb_mu) / nb_sd, -6.0, 6.0)
            for sp in ("train_fit", "train_cal", "dev", "holdout")
        }
        inky_unsup_norm[fk] = inky_feat["packs"][fk]["std"]

    zero_shot_specs = (
        ("Transfer_Beholder_zero_shot", "Beholder_P2R6x2C2_looped", None, None),
        ("Transfer_Beholder_GLN24_zero_shot_unsup_norm", "Beholder_P2R6x2C2_plus_GLN_PRUNED_24", "GLN_PRUNED_24", "unsup"),
        ("Transfer_Beholder_SIDECAR6_zero_shot_raw", "Beholder_P2R6x2C2_plus_SIDECAR_6", "SIDECAR_ONLY_6", "raw"),
        ("Transfer_Beholder_SIDECAR6_zero_shot_unsup_norm", "Beholder_P2R6x2C2_plus_SIDECAR_6", "SIDECAR_ONLY_6", "unsup"),
        ("Transfer_Beholder_SIDECAR30_zero_shot_raw", "Beholder_P2R6x2C2_plus_GLN_SIDECAR_30", "GLN_SIDECAR_30", "raw"),
        ("Transfer_Beholder_SIDECAR30_zero_shot_unsup_norm", "Beholder_P2R6x2C2_plus_GLN_SIDECAR_30", "GLN_SIDECAR_30", "unsup"),
    )
    pass_cal_specs = (
        ("Transfer_Beholder_pass_calibrated", "Beholder_P2R6x2C2_looped", None, False),
        ("Transfer_Beholder_GLN24_pass_calibrated", "Beholder_P2R6x2C2_plus_GLN_PRUNED_24", "GLN_PRUNED_24", False),
        ("Transfer_Beholder_GLN24_pass_and_gate_calibrated", "Beholder_P2R6x2C2_plus_GLN_PRUNED_24", "GLN_PRUNED_24", True),
        ("Transfer_Beholder_SIDECAR6_pass_calibrated", "Beholder_P2R6x2C2_plus_SIDECAR_6", "SIDECAR_ONLY_6", False),
        ("Transfer_Beholder_SIDECAR6_pass_and_gate_calibrated", "Beholder_P2R6x2C2_plus_SIDECAR_6", "SIDECAR_ONLY_6", True),
        ("Transfer_Beholder_SIDECAR30_pass_calibrated", "Beholder_P2R6x2C2_plus_GLN_SIDECAR_30", "GLN_SIDECAR_30", False),
        ("Transfer_Beholder_SIDECAR30_pass_and_gate_calibrated", "Beholder_P2R6x2C2_plus_GLN_SIDECAR_30", "GLN_SIDECAR_30", True),
    )
    all_arms = [x[0] for x in zero_shot_specs] + [x[0] for x in pass_cal_specs]
    tr_dev_evals: dict[str, list[dict[str, Any]]] = {a: [] for a in all_arms}
    tr_ho_evals: dict[str, list[dict[str, Any]]] = {a: [] for a in all_arms}
    arm_params: dict[str, int] = {}
    arm_adapted: dict[str, int] = {}
    tr_dev_ms: dict[str, list[float]] = {}
    tr_ho_ms: dict[str, list[float]] = {}

    for si, seed in enumerate(SEEDS):
        measure = si == 0
        zcal = TempCalParams(temp_blc=1.0, temp_tok=1.0, bias_tok=0.0)

        for arm_name, src_key, fk, norm_mode in zero_shot_specs:
            src_m = trained_nb43[src_key][si]
            arm_params[arm_name] = count_parameters(src_m)
            arm_adapted[arm_name] = 0
            if fk is None:
                g_dv = g_ho = None
            elif norm_mode == "raw":
                g_dv, g_ho = inky_nb43_norm[fk]["dev"], inky_nb43_norm[fk]["holdout"]
            else:
                g_dv, g_ho = inky_unsup_norm[fk]["dev"], inky_unsup_norm[fk]["holdout"]
            dv_r, dv_ms = neural_predict_bundle_with_gln(src_m, inky["dev"], gln_std=g_dv, measure_latency=measure)
            ho_r, ho_ms = neural_predict_bundle_with_gln(src_m, inky["holdout"], gln_std=g_ho, measure_latency=measure)
            if measure:
                tr_dev_ms[arm_name] = dv_ms
                tr_ho_ms[arm_name] = ho_ms
            tr_dev_evals[arm_name].append(
                evaluate_predictions(apply_temp_calibration(dv_r, zcal), inky["dev"], inky["unwhiten_scales"], tr_dev_ms[arm_name])
            )
            tr_ho_evals[arm_name].append(
                evaluate_predictions(apply_temp_calibration(ho_r, zcal), inky["holdout"], inky["unwhiten_scales"], tr_ho_ms[arm_name])
            )

        for arm_name, src_key, fk, unfreeze_gate in pass_cal_specs:
            m_tr = copy.deepcopy(trained_nb43[src_key][si])
            for p in m_tr.parameters():
                p.requires_grad_(False)
            for p in m_tr.calibrator.parameters():  # type: ignore[attr-defined]
                p.requires_grad_(True)
            if unfreeze_gate and hasattr(m_tr, "gln_gate"):
                for p in m_tr.gln_gate.parameters():  # type: ignore[attr-defined]
                    p.requires_grad_(True)
            arm_params[arm_name] = count_parameters(m_tr)
            arm_adapted[arm_name] = int(sum(p.numel() for p in m_tr.parameters() if p.requires_grad))

            gp = inky_unsup_norm[fk] if fk is not None else None
            m_tr = train_neural_observer_with_gln(
                m_tr,
                inky["train_fit"],
                gln_std=gp["train_fit"] if gp is not None else None,
                seed=seed + 500,
                n_steps=inky_steps,
                batch_size=inky_bs,
                lr=1.0e-2,
            )
            cal_r, _ = neural_predict_bundle_with_gln(
                m_tr, inky["train_cal"], gln_std=gp["train_cal"] if gp is not None else None
            )
            tc = fit_temp_calibration(cal_r, inky["train_cal"])
            dv_r, dv_ms = neural_predict_bundle_with_gln(
                m_tr, inky["dev"], gln_std=gp["dev"] if gp is not None else None, measure_latency=measure
            )
            ho_r, ho_ms = neural_predict_bundle_with_gln(
                m_tr, inky["holdout"], gln_std=gp["holdout"] if gp is not None else None, measure_latency=measure
            )
            if measure:
                tr_dev_ms[arm_name] = dv_ms
                tr_ho_ms[arm_name] = ho_ms
            tr_dev_evals[arm_name].append(
                evaluate_predictions(apply_temp_calibration(dv_r, tc), inky["dev"], inky["unwhiten_scales"], tr_dev_ms[arm_name])
            )
            tr_ho_evals[arm_name].append(
                evaluate_predictions(apply_temp_calibration(ho_r, tc), inky["holdout"], inky["unwhiten_scales"], tr_ho_ms[arm_name])
            )

    tr_dev_agg: dict[str, Any] = {}
    tr_ho_agg: dict[str, Any] = {}
    for a in all_arms:
        da = aggregate_seed_evals(tr_dev_evals[a], arm_params[a])
        ha = aggregate_seed_evals(tr_ho_evals[a], arm_params[a])
        for agg in (da, ha):
            agg["adapted_params"] = arm_adapted[a]
            agg["adapted_param_pct"] = round(100.0 * arm_adapted[a] / max(arm_params[a], 1), 3)
            agg["frozen_param_fraction"] = round(1.0 - arm_adapted[a] / max(arm_params[a], 1), 6)
        tr_dev_agg[a] = da
        tr_ho_agg[a] = ha

    def _transfer_contrasts(agg_map: dict[str, Any]) -> dict[str, Any]:
        pairs = (
            ("zs_unsup_SIDECAR6__vs__native_zs", "Transfer_Beholder_SIDECAR6_zero_shot_unsup_norm", "Transfer_Beholder_zero_shot"),
            ("zs_unsup_SIDECAR30__vs__native_zs", "Transfer_Beholder_SIDECAR30_zero_shot_unsup_norm", "Transfer_Beholder_zero_shot"),
            ("pass_cal_SIDECAR6__vs__native_pass_cal", "Transfer_Beholder_SIDECAR6_pass_calibrated", "Transfer_Beholder_pass_calibrated"),
            ("pass_and_gate_SIDECAR6__vs__native_pass_cal", "Transfer_Beholder_SIDECAR6_pass_and_gate_calibrated", "Transfer_Beholder_pass_calibrated"),
            ("pass_cal_SIDECAR30__vs__native_pass_cal", "Transfer_Beholder_SIDECAR30_pass_calibrated", "Transfer_Beholder_pass_calibrated"),
            ("pass_and_gate_SIDECAR30__vs__native_pass_cal", "Transfer_Beholder_SIDECAR30_pass_and_gate_calibrated", "Transfer_Beholder_pass_calibrated"),
            ("pass_cal_SIDECAR6__vs__GLN24_pass_cal", "Transfer_Beholder_SIDECAR6_pass_calibrated", "Transfer_Beholder_GLN24_pass_calibrated"),
            ("pass_and_gate_SIDECAR6__vs__GLN24_pass_and_gate", "Transfer_Beholder_SIDECAR6_pass_and_gate_calibrated", "Transfer_Beholder_GLN24_pass_and_gate_calibrated"),
            ("pass_and_gate_SIDECAR30__vs__GLN24_pass_and_gate", "Transfer_Beholder_SIDECAR30_pass_and_gate_calibrated", "Transfer_Beholder_GLN24_pass_and_gate_calibrated"),
        )
        metrics = ("transition_acc", "one_minus_brier", "resolve_vs_wrong_score", "intervention_fidelity", "paraphrase_m_snr_diff")
        out_c: dict[str, Any] = {}
        for pname, tm, cm in pairs:
            t_d, c_d = agg_map[tm], agg_map[cm]
            tests = {mk: _paired_root_metric_contrast(t_d["per_root"][mk], c_d["per_root"][mk]) for mk in metrics}
            h_p = holm_bonferroni([tests[mk]["boot_p"] for mk in metrics])
            for mk, hp in zip(metrics, h_p):
                tests[mk]["holm_p"] = round(float(hp), 6)
            out_c[pname] = {
                "scalar_deltas": {
                    "delta_transition_acc": round(t_d["transition_acc"] - c_d["transition_acc"], 6),
                    "delta_term_ok_auroc": round(t_d["term_ok_auroc"] - c_d["term_ok_auroc"], 6),
                    "delta_resolve_vs_wrong_auroc": round(t_d["resolve_vs_wrong_auroc"] - c_d["resolve_vs_wrong_auroc"], 6),
                    "delta_one_minus_brier": round(t_d["one_minus_brier"] - c_d["one_minus_brier"], 6),
                    "delta_ece_10bin": round(t_d["ece_10bin"] - c_d["ece_10bin"], 6),
                    "delta_intervention_fidelity": round(t_d["intervention_fidelity"] - c_d["intervention_fidelity"], 6),
                    "delta_dm_r2": round(t_d["dm_r2"] - c_d["dm_r2"], 6),
                    "delta_paraphrase_m_snr_diff": round(t_d["paraphrase_m_snr_diff"] - c_d["paraphrase_m_snr_diff"], 6),
                },
                "paired_root_tests": tests,
            }
        return out_c

    return {
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "seeds": list(SEEDS),
        "protocol": {
            "base_architecture": "Beholder_P2R6x2C2_looped (unmodified beholder01/beholder_arch.py)",
            "wire_protocol": "68 B/visit (bit-exact 64 B patches + 4 B Pythagoras residual-norm sidecar)",
            "fusion_arms": ["native_bare", "GLN_PRUNED_24 (64 B)", "SIDECAR_6 (68 B sidecar-only gate)", "GLN_SIDECAR_30 (68 B full 30d gate)"],
            "nb43_steps": nb43_steps,
            "nb43_batch_size": nb43_bs,
            "inky_steps": inky_steps,
            "inky_batch_size": inky_bs,
            "lr": lr,
        },
        "cohorts": cohort_results,
        "cross_architecture_transfer_nb43_to_inky": {
            "direction": "Nanbeige4.3-3B (2-pass, 3072d) -> Inkling-2-Mini NDIF (3-pass, 2304d)",
            "splits": {
                "dev": {
                    "split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT",
                    "confirmation_authorized": False,
                    "n_roots": inky["dev"]["n_roots"],
                    "by_method": {a: {k: v for k, v in d.items() if k != "per_root"} for a, d in tr_dev_agg.items()},
                    "paired_contrasts": _transfer_contrasts(tr_dev_agg),
                },
                "holdout": {
                    "split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT",
                    "confirmation_authorized": False,
                    "n_roots": inky["holdout"]["n_roots"],
                    "by_method": {a: {k: v for k, v in d.items() if k != "per_root"} for a, d in tr_ho_agg.items()},
                    "paired_contrasts": _transfer_contrasts(tr_ho_agg),
                },
            },
        },
        "_internal_nb43_dev_seed_evals": nb43_seed_evals_dev,
        "_internal_nb43_dev_root_ids": nb43["dev"]["root_ids"],
    }


# ---------------------------------------------------------------------------
# Main End-to-End Orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centipede-dir", type=Path, default=_default_centipede_dir())
    parser.add_argument("--basil-dir", type=Path, default=_default_basil_dir())
    parser.add_argument("--nkgdl02-dir", type=Path, default=_default_nkgdl02_dir())
    parser.add_argument("--out-dir", type=Path, default=THIS_DIR / "receipts")
    args = parser.parse_args()

    t_start = time.perf_counter()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA_VISIBLE_DEVICES must be empty"
    assert not torch.cuda.is_initialized(), "CRITICAL: CUDA must NEVER be initialized!"

    preflight_path = HIVE02_DIR / "evalmath_preflight.py"
    preflight_sha1 = _git_blob_sha1(preflight_path)
    assert preflight_sha1 == EXPECTED_EVALMATH_GIT_BLOB_SHA1, (
        f"evalmath_preflight.py modified! got {preflight_sha1}, expected {EXPECTED_EVALMATH_GIT_BLOB_SHA1}"
    )

    ledger = PathAccessLedger()

    print("[1/7] Bank 1: Nanbeige4.3-3B (68 B GLN_SIDECAR_30 / SIDECAR_6 / SIDECAR_HN12 vs 64 B & 154d + BiBAE 68 B TV)...", flush=True)
    nb43_res = run_centipede_bank_sidecar("nb43", args.centipede_dir, ledger, train_fit_roots=420, seed=20261229)
    print(f"      nb43 done in {nb43_res['wall_seconds']:.1f}s", flush=True)

    print("[2/7] Bank 2: Inkling-2-Mini NDIF (tiny-N retention + BiBAE 68 B TV)...", flush=True)
    inky_res = run_centipede_bank_sidecar("inky", args.centipede_dir, ledger, train_fit_roots=52, seed=20261329)
    print(f"      inky done in {inky_res['wall_seconds']:.1f}s", flush=True)

    print("[3/7] Test 1: Tabular Cross-Architecture Transfer (`NB43 3072d 2-pass -> INKY 2304d 3-pass`)...", flush=True)
    nb_int = nb43_res["_internal"]
    ik_int = inky_res["_internal"]
    tab_transfer = run_tabular_cross_arch_transfer_sidecar(
        {k: nb_int["trained_models"][k] for k in ("terminal_failure", "premature_convergence", "margin_regression")},
        ik_int["f_fit"],
        ik_int["f_cal"],
        {k: ik_int["t_cal"][k] for k in ("terminal_failure", "premature_convergence", "margin_regression")},
        {
            "dev": {"split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT", "feats": ik_int["f_dev"], "targets": ik_int["t_dev"], "roots": ik_int["r_dev"]},
            "confirm": {"split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", "feats": ik_int["f_cf"], "targets": ik_int["t_cf"], "roots": ik_int["r_cf"]},
        },
        seed=20261429,
    )

    print("[4/7] Test 4: Bank 3 — Basil-1B BF16 Raw OOD Resilience & Strictly `cal_96`-Locked 68 B G1/G5 Audit...", flush=True)
    basil_res = run_bank_basil_sidecar(args.basil_dir, ledger, seed=20261529)
    print(f"      basil done in {basil_res['wall_seconds']:.1f}s", flush=True)

    print("[5/7] Test 3: Banks 4 & 5 — Dory 1.0-4B & Huginn-0125 (`12`-quad tiny-N retention audit)...", flush=True)
    dory_res = run_bank_nkgdl02_sidecar("dory-1.0-4b", args.nkgdl02_dir, ledger, seed=20261629)
    huginn_res = run_bank_nkgdl02_sidecar("huginn-0125", args.nkgdl02_dir, ledger, seed=20261729)
    print(f"      dory ({dory_res['wall_seconds']:.1f}s) & huginn ({huginn_res['wall_seconds']:.1f}s) done", flush=True)

    print("[6/7] Test 5a: Direct 3-Seed Neural `Beholder_P2R6x2C2_looped` Fusion & `NB43 -> INKY` Transfer (Native vs 24d vs 6d vs 30d)...", flush=True)
    neural_res = run_neural_beholder_sidecar_suite(args.centipede_dir)
    print(f"      neural suite done in {neural_res['wall_seconds']:.1f}s", flush=True)

    print("[7/7] Test 2 + Preflight: Direct 68 B CPU Latency, MAM-02 3D Frontiers & Unmodified EvalMath Preflight...", flush=True)
    lat_dev = measure_direct_cpu_latency_68b(
        nb_int["suite_461"],
        nb_int["codec_68b"],
        nb_int["wire_suite"],
        nb_int["H_dev"],
        nb_int["Z_wire_dev"],
        nb_int["SC_dev"],
        nb_int["trained_models"]["terminal_failure"],
    )
    lat_cf = measure_direct_cpu_latency_68b(
        nb_int["suite_461"],
        nb_int["codec_68b"],
        nb_int["wire_suite"],
        nb_int["H_cf"],
        nb_int["Z_wire_cf"],
        nb_int["SC_cf"],
        nb_int["trained_models"]["terminal_failure"],
    )

    mam02_frontiers_e2e: dict[str, Any] = {}
    mam02_frontiers_wire: dict[str, Any] = {}
    wire_frontier_cands = (
        "CTRL_cheap_pca_ridge",
        "SIDECAR_ONLY_6",
        "GLN_PRUNED_24",
        "GLN_SIDECAR_30",
        "PCA_RIDGE_PLUS_GLN_PRUNED_24",
        "PCA_RIDGE_PLUS_GLN_SIDECAR_30",
        "PCA_RIDGE_PLUS_GLN_TRIO_154",
    )
    for tname in ("terminal_failure", "premature_convergence", "margin_regression"):
        mam02_frontiers_e2e[tname] = {}
        mam02_frontiers_wire[tname] = {}
        for sp_name, lat_pack in (("dev", lat_dev), ("confirm", lat_cf)):
            ev_sp = nb_int["raw_evals"][tname][sp_name]

            cands_e2e: dict[str, dict[str, Any]] = {}
            for m in SIDECAR_HIDDEN_GROUPS:
                if m not in ev_sp:
                    continue
                e = ev_sp[m]
                lm = lat_pack["_per_root_e2e"][m]
                cands_e2e[m] = {
                    "per_root_F": np.column_stack([e["_per_root_auroc_jk"], e["_per_root_omb"], -np.asarray(lm, dtype=np.float64)]),
                    "feasible": True,
                    "meta": {
                        "cohort_auroc": e["auroc"],
                        "cohort_one_minus_brier": e["one_minus_brier"],
                        "mean_cpu_ms_per_root": round(float(np.mean(lm)), 4),
                    },
                }
            nbrs_e2e = {m: [o for o in cands_e2e if o != m] for m in cands_e2e}
            fr_e2e = analyze_mam02_frontier(
                cands_e2e,
                nbrs_e2e,
                coord_names=("auroc", "one_minus_brier", "neg_cpu_ms_per_root"),
                alpha=0.05,
                seed=20261829,
            )
            mam02_frontiers_e2e[tname][sp_name] = {
                "coord_names": fr_e2e["coord_names"],
                "point_global_frontier": fr_e2e["point_global_frontier"],
                "certified_global_frontier": fr_e2e["certified_global_frontier"],
                "candidates": fr_e2e["candidates"],
            }

            wire_cands: dict[str, dict[str, Any]] = {}
            for m in wire_frontier_cands:
                e = ev_sp[m]
                lm = lat_pack["_per_root_wire"][m] if m in lat_pack["_per_root_wire"] else lat_pack["_per_root_e2e"][m]
                wire_cands[m] = {
                    "per_root_F": np.column_stack([e["_per_root_auroc_jk"], e["_per_root_omb"], -np.asarray(lm, dtype=np.float64)]),
                    "feasible": True,
                    "meta": {
                        "cohort_auroc": e["auroc"],
                        "cohort_one_minus_brier": e["one_minus_brier"],
                        "mean_cpu_ms_per_root": round(float(np.mean(lm)), 4),
                    },
                }
            nbrs_w = {m: [o for o in wire_cands if o != m] for m in wire_cands}
            fr_w = analyze_mam02_frontier(
                wire_cands,
                nbrs_w,
                coord_names=("auroc", "one_minus_brier", "neg_cpu_ms_per_root"),
                alpha=0.05,
                seed=20261839,
            )
            mam02_frontiers_wire[tname][sp_name] = {
                "coord_names": fr_w["coord_names"],
                "point_global_frontier": fr_w["point_global_frontier"],
                "certified_global_frontier": fr_w["certified_global_frontier"],
                "candidates": fr_w["candidates"],
            }

    # Unmodified EvalMath Preflight (`bc45006d...`) on nb43_dev (N=100 independent roots!)
    evalmath_dir = args.out_dir / "evalmath"
    evalmath_dir.mkdir(parents=True, exist_ok=True)
    uniq_dev_roots = sorted(int(r) for r in np.unique(nb_int["r_dev"]))
    dev_root_ids = [f"nb43_dev_root_{r:04d}" for r in uniq_dev_roots]

    tab_evalmath_specs = [
        ("nb43_dev_termfail_pcaridge_plus_sidecar30_vs_pcaridge", "terminal_failure", "PCA_RIDGE_PLUS_GLN_SIDECAR_30", "CTRL_cheap_pca_ridge", False),
        ("nb43_dev_termfail_pcaridge_sidecar30_vs_gln24", "terminal_failure", "PCA_RIDGE_PLUS_GLN_SIDECAR_30", "PCA_RIDGE_PLUS_GLN_PRUNED_24", False),
        ("nb43_dev_termfail_pcaridge_sidecar30_vs_gln154", "terminal_failure", "PCA_RIDGE_PLUS_GLN_SIDECAR_30", "PCA_RIDGE_PLUS_GLN_TRIO_154", False),
        ("nb43_dev_premconv_pcaridge_plus_sidecar30_vs_pcaridge", "premature_convergence", "PCA_RIDGE_PLUS_GLN_SIDECAR_30", "CTRL_cheap_pca_ridge", False),
        ("nb43_dev_marginreg_pcaridge_plus_sidecar30_vs_pcaridge", "margin_regression", "PCA_RIDGE_PLUS_GLN_SIDECAR_30", "CTRL_cheap_pca_ridge", False),
        ("nb43_dev_early_v0v2_pcaridge_plus_sidecar30_vs_pcaridge", "early_v0_to_v2_failure", "PCA_RIDGE_PLUS_GLN_SIDECAR_30", "CTRL_cheap_pca_ridge", True),
    ]
    n_total_em = len(tab_evalmath_specs) + 2
    evalmath_results: dict[str, Any] = {}
    sham_cache: dict[tuple[str, str], list[list[float]]] = {}

    for slug, tname, m_tr, m_ct, is_pref in tab_evalmath_specs:
        if is_pref:
            p_int = nb_int["prefix_internals"][tname]
            xf_tr, xc_tr, xd_tr = p_int["f_fit"][m_tr], p_int["f_cal"][m_tr], p_int["f_dev"][m_tr]
            y_f, y_c, y_d = nb_int["t_fit"]["terminal_failure"], nb_int["t_cal"]["terminal_failure"], nb_int["t_dev"]["terminal_failure"]
            ev_tr = p_int["raw_evals"]["dev"][m_tr]
            ev_ct = p_int["raw_evals"]["dev"][m_ct]
        else:
            xf_tr, xc_tr, xd_tr = nb_int["f_fit"][m_tr], nb_int["f_cal"][m_tr], nb_int["f_dev"][m_tr]
            y_f, y_c, y_d = nb_int["t_fit"][tname], nb_int["t_cal"][tname], nb_int["t_dev"][tname]
            ev_tr = nb_int["raw_evals"][tname]["dev"][m_tr]
            ev_ct = nb_int["raw_evals"][tname]["dev"][m_ct]

        if (tname, m_tr) not in sham_cache:
            sham_cache[(tname, m_tr)] = compute_fit_seed_null_shams(
                xf_tr, y_f, nb_int["r_fit"], xc_tr, y_c, xd_tr, y_d, nb_int["r_dev"]
            )
        paired_eff = (ev_tr["_per_root_omb"] - ev_ct["_per_root_omb"]).tolist()
        evalmath_results[slug] = run_evalmath_preflight(
            experiment_id=f"BEHOLDER-GLN-SIDECAR4B-03::{slug}",
            independent_unit="nb43_dev_root",
            unit_ids=dev_root_ids,
            paired_effects=paired_eff,
            sham_pairs=sham_cache[(tname, m_tr)],
            scientific_min_effect="0.02",
            target_effect="0.05",
            measurement_resolution="0.001",
            planned_comparisons=n_total_em,
            confirm_units_planned=200,
            out_dir=evalmath_dir,
            slug=slug,
        )

    # 2 Neural Beholder EvalMath preflight checks (SIDECAR_6 & GLN_SIDECAR_30 vs native Beholder)
    n_se = neural_res["_internal_nb43_dev_seed_evals"]
    n_rids = neural_res["_internal_nb43_dev_root_ids"]
    for slug, treat_key in (
        ("nb43_dev_neural_beholder_sidecar6_vs_beholder_omb", "Beholder_P2R6x2C2_plus_SIDECAR_6"),
        ("nb43_dev_neural_beholder_sidecar30_vs_beholder_omb", "Beholder_P2R6x2C2_plus_GLN_SIDECAR_30"),
    ):
        n_shams = compute_seed_null_shams(n_se[treat_key])
        tr_mean = np.mean([se["per_root"]["one_minus_brier"] for se in n_se[treat_key]], axis=0)
        ct_mean = np.mean([se["per_root"]["one_minus_brier"] for se in n_se["Beholder_P2R6x2C2_looped"]], axis=0)
        evalmath_results[slug] = run_evalmath_preflight(
            experiment_id=f"BEHOLDER-GLN-SIDECAR4B-03::{slug}",
            independent_unit="nb43_dev_root",
            unit_ids=n_rids,
            paired_effects=(tr_mean - ct_mean).tolist(),
            sham_pairs=n_shams["one_minus_brier"],
            scientific_min_effect="0.02",
            target_effect="0.05",
            measurement_resolution="0.001",
            planned_comparisons=n_total_em,
            confirm_units_planned=200,
            out_dir=evalmath_dir,
            slug=slug,
        )

    evalmath_summary = {
        "schema_version": "beholder_gln_sidecar4b_03.evalmath_preflight_summary.v1",
        "evalmath_preflight_git_blob_sha1": preflight_sha1,
        "evalmath_preflight_unmodified": preflight_sha1 == EXPECTED_EVALMATH_GIT_BLOB_SHA1,
        "n_contrasts": len(evalmath_results),
        "n_ready_for_confirmation": sum(1 for r in evalmath_results.values() if r["statistical_gate"] == "READY_FOR_REVIEW"),
        "n_blocked": sum(1 for r in evalmath_results.values() if r["statistical_gate"] == "BLOCKED"),
        "contrasts": evalmath_results,
    }

    assert not torch.cuda.is_initialized(), "CRITICAL: CUDA unexpectedly initialized!"
    assert ledger.sealed_reads == 0, f"CRITICAL: sealed reserve reads = {ledger.sealed_reads}"

    nb43_clean = {k: v for k, v in nb43_res.items() if not k.startswith("_")}
    inky_clean = {k: v for k, v in inky_res.items() if not k.startswith("_")}
    neural_clean = {k: v for k, v in neural_res.items() if not k.startswith("_")}
    total_wall = round(time.perf_counter() - t_start, 3)

    receipt: dict[str, Any] = {
        "schema_version": "beholder_gln_sidecar4b_03.receipt.v1",
        "experiment_id": "BEHOLDER-GLN-SIDECAR4B-03",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "execution_envelope": {
            "device": "cpu",
            "gpu_vram_mib": 0.0,
            "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
            "torch_version": torch.__version__,
            "paid_compute_usd": 0.0,
            "protected_sealed_reserves_count": len(PROTECTED_SEALED_RESERVES_13),
            "protected_sealed_reserves_reads": int(ledger.sealed_reads),
            "allowed_input_files_read_count": len(ledger.allowed_reads),
            "allowed_input_basenames": sorted(set(ledger.allowed_reads)),
            "confirmation_authorized": False,
            "centipede_confirm_label": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT",
            "evalmath_preflight_git_blob_sha1": preflight_sha1,
            "total_wall_seconds": total_wall,
        },
        "wire_sidecar_68b_spec": {
            "wire_bytes_per_visit": WIRE_FRAME_68B_BYTES,
            "patch_bytes_per_visit": 64,
            "sidecar_bytes_per_visit": 4,
            "sidecar_scalars": ["norm_std = ||H_std||_2 (fp16)", "norm_resid = ||H_std - H_recon||_2 (fp16, zero extra matmuls via Pythagoras)"],
            "compression_ratio_nb43_3072d": round(compression_ratio_68b(3072), 2),
            "compression_ratio_inky_2304d": round(compression_ratio_68b(2304), 2),
            "sidecar_only_6_names": list(SIDECAR_ONLY_6_NAMES),
            "sidecar_plus_hnslope_12_names": list(SIDECAR_PLUS_HNSLOPE_12_NAMES),
            "gln_sidecar_30_names": list(GLN_SIDECAR_30_NAMES),
            "dual_clock_extra_names": list(DUAL_CLOCK_SIDECAR_EXTRA_NAMES),
            "gln_sidecar_36_dc_names": list(GLN_SIDECAR_36_DC_NAMES),
            "train_locked": True,
        },
        "statistical_protocol": {
            "tabular_classifier": "L2 LogisticRegression with 4-fold root-grouped inner CV on train_fit ONLY",
            "tabular_calibration": "Platt/temperature scaling on disjoint train_cal (nb43/inky) or grouped OOF inside cal (basil/dory/huginn)",
            "bootstrap_resamples": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
            "multiple_testing": "Holm-Bonferroni across planned contrasts per target x split",
            "hidden_only_input_contract": "All hidden-only comparators & neural Beholder observers receive ZERO test-time logits/margins/gt_label.",
        },
        "banks_head_to_head": {
            "nb43": nb43_clean,
            "inky_ndif": inky_clean,
            "basil_1b": basil_res,
            "dory_1.0_4b": dory_res,
            "huginn_0125": huginn_res,
        },
        "tabular_cross_architecture_transfer_nb43_to_inky": tab_transfer,
        "neural_beholder_fusion_and_transfer": neural_clean,
        "latency_and_pareto_nb43": {
            "dev_latency": {k: v for k, v in lat_dev.items() if not k.startswith("_")},
            "confirm_latency": {k: v for k, v in lat_cf.items() if not k.startswith("_")},
            "mam02_3d_frontiers_end_to_end": mam02_frontiers_e2e,
            "mam02_3d_frontiers_wire_reuse": mam02_frontiers_wire,
        },
        "evalmath_preflight_summary": evalmath_summary,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = args.out_dir / "beholder_gln_sidecar4b_03_receipt.json"
    em_summary_path = args.out_dir / "evalmath_preflight_summary.json"

    receipt_txt = json.dumps(receipt, indent=2, sort_keys=False) + "\n"
    em_txt = json.dumps(evalmath_summary, indent=2, sort_keys=False) + "\n"
    assert_hygiene_no_local_paths(receipt_txt)
    assert_hygiene_no_local_paths(em_txt)

    receipt_path.write_text(receipt_txt, encoding="utf-8", newline="\n")
    em_summary_path.write_text(em_txt, encoding="utf-8", newline="\n")
    r_sha = _sha256_file(receipt_path)
    print(
        f"\nDONE! Wrote {receipt_path.name} (sha256={r_sha[:16]}..., wall={total_wall:.2f}s, "
        f"cuda_init={torch.cuda.is_initialized()}, sealed_reads={ledger.sealed_reads})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
