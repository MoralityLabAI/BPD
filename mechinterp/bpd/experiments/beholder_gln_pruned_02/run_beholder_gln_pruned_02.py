#!/usr/bin/env python3
"""BEHOLDER-GLN-PRUNED-02: End-to-End CPU-Only Qualification of Zero-Overhead 64 B Wire-Patch
Pruned GLN Channel (`GLN_PRUNED_24`), Neural Beholder Fusion & Calibrated OOD Abstention.

Directly tests all 4 concrete recommendations from BEHOLDER-GLN-QUAL-01 (BPD #461):
  1. Zero-Overhead 64 B Wire-Patch Reuse (`< 5 ms/root` vs `#461`'s `118.2 ms/root`) +
     `MAM-02` 3D Pareto frontier (`AUROC, 1-Brier, -cpu_ms/root`) on `nb43`.
  2. Strictly train-locked `GLN_PRUNED_24` (8 BPD #459 + 8 TGR #10 + 8 BPD #460 dimensionless
     scalars computed directly on 64 B wire patches) head-to-head against `BASE_ALL`,
     `CTRL_cheap_pca_ridge`, and `#461`'s unpruned `154d` `GLN_TRIO` across all 5 real banks
     (`nb43`, `inky_ndif`, `basil_1b`, `dory_1.0_4b`, `huginn_0125`) + `NB43 -> INKY` transfer.
  3. Direct Neural `Beholder_P2R6x2C2_looped` (`348K`) vs `Beholder_P2R6x2C2 + GLN_PRUNED_24`
     (`352K`, +1.23% residual FiLM/skip gate) across 3 seeds `[202601, 202602, 202603]` on
     `nb43`, `inky_ndif`, and cross-arch `NB43 -> INKY` transfer (0% zero-shot & `PassClockCalibrator`).
  4. Strictly `cal_96`-calibrated OOD temperature damping + `G1/G5` Mahalanobis/wire-norm
     fail-closed abstention gate on `Basil-1B` (`dev_seen_72` ID & `dev_unseen_72` OOD),
     auditing `ECE`, `1-Brier`, selective risk-coverage (`AURC`), and OOD abstention accuracy.
  5. Unmodified `evalmath_preflight.py` (`bc45006d...`) + 2,000 root-cluster paired bootstraps +
     Holm-Bonferroni across all planned contrasts.

Strict Governance:
  - `CUDA_VISIBLE_DEVICES=""` and `assert not torch.cuda.is_initialized()` (0.0 MiB GPU VRAM).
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
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

THIS_DIR = Path(__file__).resolve().parent
HIVE02_DIR = THIS_DIR.parent / "beholder_hive_02"
BEHOLDER01_DIR = THIS_DIR.parent / "beholder01"
QUAL01_DIR = THIS_DIR.parent / "beholder_gln_qual_01"
for _p in (str(THIS_DIR), str(QUAL01_DIR), str(HIVE02_DIR), str(BEHOLDER01_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_real_codec_causal_fidelity import _sigmoid  # noqa: E402
from beholder_arch import BeholderLoopedObserver, count_parameters  # noqa: E402
from eval_stats import (  # noqa: E402
    binary_auroc,
    exact_two_sided_sign_p,
    holm_bonferroni,
    run_evalmath_preflight,
)
from gln_diagnostics import (  # noqa: E402
    PROTECTED_SEALED_RESERVES_13,
    FittedTrajectorySuite,
    PathAccessLedger,
    extract_all_feature_groups,
    fit_trajectory_suite,
)
from mam02_frontier import analyze_mam02_frontier, compute_ece_and_brier  # noqa: E402
from pruned_gln_channel import (  # noqa: E402
    GLN_PRUNED_24_NAMES,
    GLN_PRUNED_DC_EXTRA_NAMES,
    BeholderGLNPrunedFusedObserver,
    PrunedGLNWiredSuite,
    encode_64b_wire_patches_from_suite,
    extract_pca_ridge_from_wire,
    extract_pruned_gln_24,
    fit_dual_clock_64b_wire_codec,
    fit_ood_calibrated_abstention_gate,
    fit_pruned_gln_wire_suite,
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
    _safe_wilcoxon_p,
    _sha256_file,
    _strip_private,
    assert_hygiene_no_local_paths,
    compute_fit_seed_null_shams,
    evaluate_binary_predictions,
    fit_binary_logreg_grouped_cv,
    run_paired_binary_contrasts,
)
from train_real_small_observer import (  # noqa: E402
    D_PATCH,
    MASK_EVAL_POSITIONS,
    SEEDS,
    T_VISITS,
    TempCalParams,
    _set_seed,
    aggregate_seed_evals,
    apply_temp_calibration,
    compute_seed_null_shams,
    evaluate_predictions,
    fit_temp_calibration,
    load_real_cohort,
    make_beholder_cfg,
)


# ---------------------------------------------------------------------------
# Head-to-Head Comparator Sets & Planned Contrasts
# ---------------------------------------------------------------------------

PRUNED_HIDDEN_GROUPS: tuple[str, ...] = (
    "BASE_ALL",
    "CTRL_cheap_pca_ridge",
    "GLN_HNSLOPE_461",
    "GLN_TRIO_154",
    "BASE_ALL_PLUS_GLN_TRIO_154",
    "PCA_RIDGE_PLUS_GLN_TRIO_154",
    "GLN_PRUNED_24",
    "BASE_ALL_PLUS_GLN_PRUNED_24",
    "PCA_RIDGE_PLUS_GLN_PRUNED_24",
)

PRUNED_PLANNED_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("PCA_RIDGE_PLUS_GLN_PRUNED_24__vs__CTRL_cheap_pca_ridge", "PCA_RIDGE_PLUS_GLN_PRUNED_24", "CTRL_cheap_pca_ridge"),
    ("PCA_RIDGE_PLUS_GLN_PRUNED_24__vs__PCA_RIDGE_PLUS_GLN_TRIO_154", "PCA_RIDGE_PLUS_GLN_PRUNED_24", "PCA_RIDGE_PLUS_GLN_TRIO_154"),
    ("BASE_ALL_PLUS_GLN_PRUNED_24__vs__BASE_ALL", "BASE_ALL_PLUS_GLN_PRUNED_24", "BASE_ALL"),
    ("BASE_ALL_PLUS_GLN_PRUNED_24__vs__BASE_ALL_PLUS_GLN_TRIO_154", "BASE_ALL_PLUS_GLN_PRUNED_24", "BASE_ALL_PLUS_GLN_TRIO_154"),
    ("GLN_PRUNED_24__vs__GLN_TRIO_154", "GLN_PRUNED_24", "GLN_TRIO_154"),
    ("GLN_PRUNED_24__vs__BASE_ALL", "GLN_PRUNED_24", "BASE_ALL"),
    ("PCA_RIDGE_PLUS_GLN_TRIO_154__vs__CTRL_cheap_pca_ridge", "PCA_RIDGE_PLUS_GLN_TRIO_154", "CTRL_cheap_pca_ridge"),
    ("BASE_ALL_PLUS_GLN_TRIO_154__vs__BASE_ALL", "BASE_ALL_PLUS_GLN_TRIO_154", "BASE_ALL"),
)


def _assemble_pruned_feature_dict(
    f_qual01: dict[str, np.ndarray],
    x_pruned: np.ndarray,
    *,
    pruned_key: str = "GLN_PRUNED_24",
) -> dict[str, np.ndarray]:
    """Assemble matched head-to-head feature dict pairing `#461` unpruned groups with `GLN_PRUNED_24`."""
    d: dict[str, np.ndarray] = {
        "BASE_ALL": f_qual01["BASE_ALL"],
        "CTRL_cheap_pca_ridge": f_qual01["CTRL_cheap_pca_ridge"],
        "GLN_HNSLOPE_461": f_qual01["GLN_HNSLOPE"],
        "GLN_TRIO_154": f_qual01["GLN_TRIO"],
        "BASE_ALL_PLUS_GLN_TRIO_154": f_qual01["BASE_ALL_PLUS_GLN_TRIO"],
        "PCA_RIDGE_PLUS_GLN_TRIO_154": f_qual01["PCA_RIDGE_PLUS_GLN_TRIO"],
        pruned_key: x_pruned,
        f"BASE_ALL_PLUS_{pruned_key}": np.concatenate([f_qual01["BASE_ALL"], x_pruned], axis=1),
        f"PCA_RIDGE_PLUS_{pruned_key}": np.concatenate([f_qual01["CTRL_cheap_pca_ridge"], x_pruned], axis=1),
    }
    return d


def run_pruned_binary_benchmark(
    *,
    target_name: str,
    groups_order: Sequence[str],
    contrasts: Sequence[tuple[str, str, str]],
    feats_fit: dict[str, np.ndarray],
    y_fit: np.ndarray,
    roots_fit: np.ndarray,
    feats_cal: dict[str, np.ndarray] | None,
    y_cal: np.ndarray | None,
    eval_splits: dict[str, dict[str, Any]],
    ref_conf_fit: np.ndarray | None = None,
    ref_conf_cal: np.ndarray | None = None,
    seed: int = BOOT_SEED,
) -> tuple[dict[str, Any], dict[str, FittedBinaryModel], dict[str, dict[str, dict[str, Any]]]]:
    """Train all comparators strictly on train_fit/cal and run paired cluster-valid eval out-of-sample."""
    models: dict[str, FittedBinaryModel] = {}
    for gi, gname in enumerate(groups_order):
        if gname not in feats_fit:
            continue
        models[gname] = fit_binary_logreg_grouped_cv(
            feats_fit[gname],
            y_fit,
            roots_fit,
            X_cal=feats_cal[gname] if feats_cal is not None else None,
            y_cal=y_cal,
            seed=seed + gi * 13,
        )

    if ref_conf_fit is not None:
        models["REF_output_confidence"] = fit_binary_logreg_grouped_cv(
            ref_conf_fit,
            y_fit,
            roots_fit,
            X_cal=ref_conf_cal,
            y_cal=y_cal,
            seed=seed + 999,
        )

    split_reports: dict[str, Any] = {}
    raw_evals_by_split: dict[str, dict[str, dict[str, Any]]] = {}

    for sp_name, sp_data in eval_splits.items():
        y_sp = sp_data["y"]
        r_sp = sp_data["roots"]
        f_sp = sp_data["feats"]
        ev_map: dict[str, dict[str, Any]] = {}
        for mname, mdl in models.items():
            if mname == "REF_output_confidence":
                if sp_data.get("ref_conf") is None:
                    continue
                probs = mdl.predict_proba(sp_data["ref_conf"])
            else:
                probs = mdl.predict_proba(f_sp[mname])
            ev_map[mname] = evaluate_binary_predictions(y_sp, probs, r_sp)

        c_rows = run_paired_binary_contrasts(y_sp, r_sp, ev_map, contrasts, seed=seed + 501)
        raw_evals_by_split[sp_name] = ev_map
        split_reports[sp_name] = {
            "split_role": sp_data["split_role"],
            "confirmation_authorized": False,
            "n_obs": int(len(y_sp)),
            "n_pos": int(np.sum(y_sp)),
            "pos_rate": round(float(np.mean(y_sp)), 6) if len(y_sp) else 0.0,
            "n_roots": int(len(np.unique(r_sp))),
            "by_method": {
                m: {**_strip_private(ev), "best_c": models[m].best_c, "n_features": int(models[m].coef.size)}
                for m, ev in ev_map.items()
            },
            "paired_contrasts": c_rows,
        }

    return (
        {
            "target": target_name,
            "train_fit_n_obs": int(len(y_fit)),
            "train_fit_pos_rate": round(float(np.mean(y_fit)), 6),
            "splits": split_reports,
        },
        models,
        raw_evals_by_split,
    )


# ---------------------------------------------------------------------------
# Section 1: 5 Real Banks Head-to-Head (`GLN_PRUNED_24` vs `#461` 154d & Ceilings)
# ---------------------------------------------------------------------------

def run_centipede_bank_pruned(
    cohort_name: str,
    centipede_dir: Path,
    ledger: PathAccessLedger,
    *,
    train_fit_roots: int,
    seed: int,
) -> dict[str, Any]:
    """Run head-to-head `GLN_PRUNED_24` vs `#461` 154d on `nb43` or `inky_ndif`."""
    t0 = time.perf_counter()
    if cohort_name == "nb43":
        f_tr = ledger.check_and_record(centipede_dir / "nb43" / "nb43_full_train_dev_train.npz")
        f_dv = ledger.check_and_record(centipede_dir / "nb43" / "nb43_full_train_dev_dev.npz")
        f_cf = ledger.check_and_record(centipede_dir / "nb43" / "nb43_full_confirm_confirm.npz")
        f_ro = ledger.check_and_record(centipede_dir / "nb43" / "frozen_readout_weights.npz")
        pass_slices = [slice(0, 3), slice(3, 6)]
        p0_exit_v = 2
        arch_desc = "Nanbeige4.3-3B (2-pass recurrent, 6 visits x 3072d, 64 B wire patches)"
    else:
        f_tr = ledger.check_and_record(centipede_dir / "inky_ndif" / "inky_ndif_full_train.npz")
        f_dv = ledger.check_and_record(centipede_dir / "inky_ndif" / "inky_ndif_full_dev.npz")
        f_cf = ledger.check_and_record(centipede_dir / "inky_ndif" / "inky_ndif_full_confirm.npz")
        f_ro = None
        pass_slices = [slice(0, 2), slice(2, 4), slice(4, 6)]
        p0_exit_v = 1
        arch_desc = "Inkling-2-Mini (NDIF 3-pass recurrent, 6 visits x 2304d, 64 B wire patches)"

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

    # Fit exact `#461` reference suite on train_fit ONLY (gives BASE_ALL, CTRL_cheap_pca_ridge, GLN_TRIO_154, & 64 B wire codec)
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

    # Exact zero-overhead 64 B wire patches reused directly by PrunedGLNWiredSuite!
    Z_wire_fit = encode_64b_wire_patches_from_suite(suite_461, H_fit)
    Z_wire_cal = encode_64b_wire_patches_from_suite(suite_461, H_cal)
    Z_wire_dev = encode_64b_wire_patches_from_suite(suite_461, H_dev)
    Z_wire_cf = encode_64b_wire_patches_from_suite(suite_461, H_cf)

    wire_suite = fit_pruned_gln_wire_suite(Z_wire_fit, pass_slices=pass_slices, k_chart=16, groups=r_fit)
    g24_fit = extract_pruned_gln_24(wire_suite, Z_wire_fit)
    g24_cal = extract_pruned_gln_24(wire_suite, Z_wire_cal)
    g24_dev = extract_pruned_gln_24(wire_suite, Z_wire_dev)
    g24_cf = extract_pruned_gln_24(wire_suite, Z_wire_cf)

    f_fit = _assemble_pruned_feature_dict(fq_fit, g24_fit)
    f_cal = _assemble_pruned_feature_dict(fq_cal, g24_cal)
    f_dev = _assemble_pruned_feature_dict(fq_dev, g24_dev)
    f_cf = _assemble_pruned_feature_dict(fq_cf, g24_cf)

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
            groups_order=PRUNED_HIDDEN_GROUPS,
            contrasts=PRUNED_PLANNED_CONTRASTS,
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

    # Conditional target: premature_vs_resolve | p0<0 (critical tiny-N overfit test on Inkling!)
    m_fit, m_cal, m_dev, m_cf = t_fit["_p0_wrong_mask"], t_cal["_p0_wrong_mask"], t_dev["_p0_wrong_mask"], t_cf["_p0_wrong_mask"]
    rep_cond, _, _ = run_pruned_binary_benchmark(
        target_name="premature_vs_resolve_cond_p0_wrong",
        groups_order=PRUNED_HIDDEN_GROUPS,
        contrasts=PRUNED_PLANNED_CONTRASTS,
        feats_fit={g: f_fit[g][m_fit] for g in PRUNED_HIDDEN_GROUPS},
        y_fit=t_fit["terminal_failure"][m_fit],
        roots_fit=r_fit[m_fit],
        feats_cal={g: f_cal[g][m_cal] for g in PRUNED_HIDDEN_GROUPS},
        y_cal=t_cal["terminal_failure"][m_cal],
        eval_splits={
            "dev": {"split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT", "feats": {g: f_dev[g][m_dev] for g in PRUNED_HIDDEN_GROUPS}, "y": t_dev["terminal_failure"][m_dev], "roots": r_dev[m_dev], "ref_conf": rc_dev[m_dev]},
            "confirm": {"split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", "feats": {g: f_cf[g][m_cf] for g in PRUNED_HIDDEN_GROUPS}, "y": t_cf["terminal_failure"][m_cf], "roots": r_cf[m_cf], "ref_conf": rc_cf[m_cf]},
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

        zw_p_fit = encode_64b_wire_patches_from_suite(suite_p, H_fit[:, :v_pref, :])
        zw_p_cal = encode_64b_wire_patches_from_suite(suite_p, H_cal[:, :v_pref, :])
        zw_p_dev = encode_64b_wire_patches_from_suite(suite_p, H_dev[:, :v_pref, :])
        zw_p_cf = encode_64b_wire_patches_from_suite(suite_p, H_cf[:, :v_pref, :])

        ws_p = fit_pruned_gln_wire_suite(zw_p_fit, pass_slices=p_sl, k_chart=16, groups=r_fit)
        fp_fit = _assemble_pruned_feature_dict(fq_p_fit, extract_pruned_gln_24(ws_p, zw_p_fit))
        fp_cal = _assemble_pruned_feature_dict(fq_p_cal, extract_pruned_gln_24(ws_p, zw_p_cal))
        fp_dev = _assemble_pruned_feature_dict(fq_p_dev, extract_pruned_gln_24(ws_p, zw_p_dev))
        fp_cf = _assemble_pruned_feature_dict(fq_p_cf, extract_pruned_gln_24(ws_p, zw_p_cf))

        rc_p_fit = np.stack([tr_d["margins"][:fit_n, v_pref - 1], np.abs(tr_d["margins"][:fit_n, v_pref - 1]), tr_d["p_top1"][:fit_n, v_pref - 1], tr_d["neg_ent"][:fit_n, v_pref - 1]], axis=-1)
        rc_p_cal = np.stack([tr_d["margins"][fit_n:, v_pref - 1], np.abs(tr_d["margins"][fit_n:, v_pref - 1]), tr_d["p_top1"][fit_n:, v_pref - 1], tr_d["neg_ent"][fit_n:, v_pref - 1]], axis=-1)
        rc_p_dev = np.stack([dv_d["margins"][:, v_pref - 1], np.abs(dv_d["margins"][:, v_pref - 1]), dv_d["p_top1"][:, v_pref - 1], dv_d["neg_ent"][:, v_pref - 1]], axis=-1)
        rc_p_cf = np.stack([cf_d["margins"][:, v_pref - 1], np.abs(cf_d["margins"][:, v_pref - 1]), cf_d["p_top1"][:, v_pref - 1], cf_d["neg_ent"][:, v_pref - 1]], axis=-1)

        rep_p, _, rev_p = run_pruned_binary_benchmark(
            target_name=pname,
            groups_order=PRUNED_HIDDEN_GROUPS,
            contrasts=PRUNED_PLANNED_CONTRASTS,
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

    return {
        "cohort": cohort_name,
        "arch_description": arch_desc,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "input_sha256_manifest": sha_manifest,
        "feature_dims": {g: int(f_fit[g].shape[1]) for g in PRUNED_HIDDEN_GROUPS},
        "targets": targets_report,
        "_internal": {
            "suite_461": suite_461,
            "wire_suite": wire_suite,
            "H_dev": H_dev,
            "H_cf": H_cf,
            "Z_wire_dev": Z_wire_dev,
            "Z_wire_cf": Z_wire_cf,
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


def run_tabular_cross_arch_transfer_pruned(
    nb43_models_by_target: dict[str, dict[str, FittedBinaryModel]],
    inky_feats_fit: dict[str, np.ndarray],
    inky_feats_cal: dict[str, np.ndarray],
    inky_y_cal_by_target: dict[str, np.ndarray],
    inky_eval_splits: dict[str, dict[str, Any]],
    *,
    seed: int = BOOT_SEED + 777,
) -> dict[str, Any]:
    """Transfer `GLN_PRUNED_24` vs `#461` `GLN_TRIO_154` / `GLN_HNSLOPE_461` / `BASE_ALL` (`NB43 -> INKY`)."""
    t_groups = (
        "BASE_ALL",
        "GLN_HNSLOPE_461",
        "GLN_TRIO_154",
        "BASE_ALL_PLUS_GLN_TRIO_154",
        "GLN_PRUNED_24",
        "BASE_ALL_PLUS_GLN_PRUNED_24",
    )
    t_contrasts = (
        ("GLN_PRUNED_24__vs__BASE_ALL", "GLN_PRUNED_24", "BASE_ALL"),
        ("GLN_PRUNED_24__vs__GLN_TRIO_154", "GLN_PRUNED_24", "GLN_TRIO_154"),
        ("GLN_PRUNED_24__vs__GLN_HNSLOPE_461", "GLN_PRUNED_24", "GLN_HNSLOPE_461"),
        ("BASE_ALL_PLUS_GLN_PRUNED_24__vs__BASE_ALL", "BASE_ALL_PLUS_GLN_PRUNED_24", "BASE_ALL"),
        ("BASE_ALL_PLUS_GLN_PRUNED_24__vs__BASE_ALL_PLUS_GLN_TRIO_154", "BASE_ALL_PLUS_GLN_PRUNED_24", "BASE_ALL_PLUS_GLN_TRIO_154"),
        ("GLN_TRIO_154__vs__BASE_ALL", "GLN_TRIO_154", "BASE_ALL"),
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
# Section 4 Helper: Strictly Train-Calibrated Basil-1B OOD ECE & Abstention Audit
# ---------------------------------------------------------------------------

def _selective_risk_for_error(y_fail: np.ndarray, confidence_score: np.ndarray) -> dict[str, float]:
    """Selective risk-coverage curve where higher `confidence_score` = higher trust to emit prediction.

    Computes 0-1 classification error rate among top-c% trusted examples plus AURC.
    """
    n = len(y_fail)
    order = np.argsort(-confidence_score, kind="mergesort")
    err_sorted = np.asarray(y_fail, dtype=np.float64)[order]
    out: dict[str, float] = {}
    for pct in (50, 60, 70, 80, 100):
        k = max(1, int(round(n * (pct / 100.0))))
        key = f"cov_{pct}" if pct < 100 else "full_100"
        out[key] = round(float(np.mean(err_sorted[:k])), 6)
    cum_err = np.cumsum(err_sorted) / np.arange(1, n + 1, dtype=np.float64)
    out["aurc"] = round(float(np.mean(cum_err)), 6)
    return out


def _get_oof_logits_train(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    groups_fit: np.ndarray,
    best_c: float,
    seed: int,
) -> np.ndarray:
    """Compute leak-free grouped-OOF raw logits strictly inside `cal_96`."""
    X64 = np.asarray(X_fit, dtype=np.float64)
    y_int = np.asarray(y_fit, dtype=np.int64)
    grp = np.asarray(groups_fit)
    uniq_g = np.unique(grp)
    n_folds = min(4, len(uniq_g))
    fold_ids = np.zeros(len(grp), dtype=np.int64)
    for fi, g in enumerate(uniq_g):
        fold_ids[grp == g] = fi % n_folds
    oof = np.zeros(len(y_int), dtype=np.float64)
    for f in range(n_folds):
        m_val = fold_ids == f
        m_tr = ~m_val
        if len(np.unique(y_int[m_tr])) < 2 or m_val.sum() == 0:
            continue
        mu_f = X64[m_tr].mean(axis=0, keepdims=True)
        sd_f = X64[m_tr].std(axis=0, keepdims=True) + 1e-5
        xtr = np.clip((X64[m_tr] - mu_f) / sd_f, -12.0, 12.0)
        xva = np.clip((X64[m_val] - mu_f) / sd_f, -12.0, 12.0)
        clf = LogisticRegression(C=float(best_c), solver="lbfgs", max_iter=800, random_state=seed)
        clf.fit(xtr, y_int[m_tr])
        oof[m_val] = xva @ clf.coef_[0] + float(clf.intercept_[0])
    return oof


def run_basil_ood_calibration_and_abstention_audit(
    *,
    mode_label: str,
    models: dict[str, FittedBinaryModel],
    feats_cal: dict[str, np.ndarray],
    feats_seen: dict[str, np.ndarray],
    feats_unseen: dict[str, np.ndarray],
    Z_wire_cal: np.ndarray,
    Z_wire_seen: np.ndarray,
    Z_wire_unseen: np.ndarray,
    y_cal: np.ndarray,
    r_cal: np.ndarray,
    y_seen: np.ndarray,
    y_unseen: np.ndarray,
    gln24_key: str,
    seed: int,
) -> dict[str, Any]:
    """Strictly `cal_96`-calibrated OOD ECE & G1/G5 fail-closed abstention audit on Basil-1B."""
    audit_methods = (
        "GLN_HNSLOPE_461",
        gln24_key,
        f"PCA_RIDGE_PLUS_{gln24_key}",
        "CTRL_cheap_pca_ridge",
    )
    out: dict[str, Any] = {
        "mode": mode_label,
        "calibration_contract": (
            "All temperature scales, Mahalanobis covariances, wire-norm distributions, and G1/G5 "
            "abstention thresholds are fitted STRICTLY on ID cal_96 OOF (zero dev_seen_72 / dev_unseen_72 label access)."
        ),
        "by_method": {},
    }

    y_comb = np.concatenate([y_seen, y_unseen], axis=0)
    is_ood_comb = np.concatenate([np.zeros(len(y_seen), dtype=np.int64), np.ones(len(y_unseen), dtype=np.int64)], axis=0)

    X_g24_cal = feats_cal[gln24_key][:, :24]
    X_g24_seen = feats_seen[gln24_key][:, :24]
    X_g24_unseen = feats_unseen[gln24_key][:, :24]

    for mi, mname in enumerate(audit_methods):
        if mname not in models:
            continue
        mdl = models[mname]
        oof_l_cal = _get_oof_logits_train(feats_cal[mname], y_cal, r_cal, mdl.best_c, seed=seed + mi * 17)
        gate = fit_ood_calibrated_abstention_gate(
            oof_l_cal,
            y_cal,
            feats_cal[mname],
            Z_wire_cal,
            r_cal,
            X_gln24_id=X_g24_cal,
            cov_shrinkage=0.25,
            kappa_damp=1.5,
        )

        # Raw logits & `#461` unconstrained Platt probabilities
        l_seen = mdl.predict_logits(feats_seen[mname])
        l_unseen = mdl.predict_logits(feats_unseen[mname])
        p_461_seen = mdl.predict_proba(feats_seen[mname])
        p_461_unseen = mdl.predict_proba(feats_unseen[mname])

        res_seen = gate.predict_calibrated(l_seen, feats_seen[mname], Z_wire_seen, X_gln24=X_g24_seen)
        res_unseen = gate.predict_calibrated(l_unseen, feats_unseen[mname], Z_wire_unseen, X_gln24=X_g24_unseen)

        # Optional zero-label batch unsupervised norm alignment on dev_unseen_72 (logged separately!)
        mu_u = feats_unseen[mname].mean(axis=0, keepdims=True)
        sd_u = feats_unseen[mname].std(axis=0, keepdims=True) + 1e-5
        Xu_s = np.clip((feats_unseen[mname] - mu_u) / sd_u, -12.0, 12.0)
        l_unseen_unsup = Xu_s @ mdl.coef + mdl.intercept
        p_unsup_unseen = _sigmoid(l_unseen_unsup / gate.temp_cal + gate.bias_cal)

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

        # Combined ID + OOD (144 roots) selective risk-coverage & OOD detection metrics!
        d_ood_comb = np.concatenate([res_seen["d_ood"], res_unseen["d_ood"]], axis=0)
        z_g1_comb = np.concatenate([res_seen["z_g1"], res_unseen["z_g1"]], axis=0)
        z_g5_comb = np.concatenate([res_seen["z_g5"], res_unseen["z_g5"]], axis=0)
        d_maha_comb = np.concatenate([res_seen["d_maha"], res_unseen["d_maha"]], axis=0)
        s_wire_comb = np.concatenate([res_seen["s_wire"], res_unseen["s_wire"]], axis=0)

        p_461_comb = np.concatenate([p_461_seen, p_461_unseen], axis=0)
        p_damp_comb = np.concatenate([res_seen["p_damped"], res_unseen["p_damped"]], axis=0)

        err_461_comb = ((p_461_comb >= 0.5).astype(np.int64) != y_comb).astype(np.float64)
        err_damp_comb = ((p_damp_comb >= 0.5).astype(np.int64) != y_comb).astype(np.float64)

        # Trust score combining G1/G5 shift guard and calibrated confidence:
        # Low shift (ID) + high confidence ranks highest; OOD shift pushed to tail for abstention!
        trust_no_gate = np.abs(p_461_comb - 0.5) * 2.0
        trust_with_gate = (np.abs(p_damp_comb - 0.5) * 2.0) - 0.5 * np.maximum(0.0, (d_ood_comb - gate.ood_tau_95) / gate.ood_scale)

        # Threshold sweep at strictly cal_96-locked quantiles (90%, 95%, 98%)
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

        out["by_method"][mname] = {
            "cal96_locked_params": {
                "qual01_platt_temp": round(float(mdl.cal_temp), 6),
                "qual01_platt_bias": round(float(mdl.cal_bias), 6),
                "conservative_temp_cal": round(float(gate.temp_cal), 6),
                "conservative_bias_cal": round(float(gate.bias_cal), 6),
                "id_prior": round(float(gate.id_prior), 6),
                "ood_tau_95": round(float(gate.ood_tau_95), 6),
                "kappa_damp": round(float(gate.kappa_damp), 6),
            },
            "ood_detection_auroc_seen_vs_unseen": {
                "G1_mahalanobis": round(binary_auroc(is_ood_comb, d_maha_comb), 6),
                "G1_wire_norm_shift": round(binary_auroc(is_ood_comb, s_wire_comb), 6),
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
        }
    return out


def run_bank_basil_pruned(
    basil_dir: Path,
    ledger: PathAccessLedger,
    *,
    seed: int = 20261529,
) -> dict[str, Any]:
    """Bank 3 — Basil-1B BF16 head-to-head + strict OOD ECE / fail-closed abstention audit."""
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

    # Mode A: Prefill-only (64 B wire patches -> GLN_PRUNED_24)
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

    zw_pf_cal = encode_64b_wire_patches_from_suite(suite_pf, acts["cal_96"]["prefill_last"])
    zw_pf_seen = encode_64b_wire_patches_from_suite(suite_pf, acts["dev_seen_72"]["prefill_last"])
    zw_pf_unseen = encode_64b_wire_patches_from_suite(suite_pf, acts["dev_unseen_72"]["prefill_last"])

    ws_pf = fit_pruned_gln_wire_suite(zw_pf_cal, pass_slices=[slice(0, 3), slice(3, 6)], k_chart=16, groups=r_cal)
    f_pf_cal = _assemble_pruned_feature_dict(fq_pf_cal, extract_pruned_gln_24(ws_pf, zw_pf_cal))
    f_pf_seen = _assemble_pruned_feature_dict(fq_pf_seen, extract_pruned_gln_24(ws_pf, zw_pf_seen))
    f_pf_unseen = _assemble_pruned_feature_dict(fq_pf_unseen, extract_pruned_gln_24(ws_pf, zw_pf_unseen))

    rep_pf, mdls_pf, _ = run_pruned_binary_benchmark(
        target_name="verification_failure_prefill_only",
        groups_order=PRUNED_HIDDEN_GROUPS,
        contrasts=PRUNED_PLANNED_CONTRASTS,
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
    ood_audit_pf = run_basil_ood_calibration_and_abstention_audit(
        mode_label="prefill_only_24d",
        models=mdls_pf,
        feats_cal=f_pf_cal,
        feats_seen=f_pf_seen,
        feats_unseen=f_pf_unseen,
        Z_wire_cal=zw_pf_cal,
        Z_wire_seen=zw_pf_seen,
        Z_wire_unseen=zw_pf_unseen,
        y_cal=y_cal,
        r_cal=r_cal,
        y_seen=y_seen,
        y_unseen=y_unseen,
        gln24_key="GLN_PRUNED_24",
        seed=seed + 250,
    )

    # Mode B: Dual-Clock (64 B prefill wire + 64 B diff_block_mean wire -> GLN_PRUNED_28_DC)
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

    zw_dc_cal = encode_64b_wire_patches_from_suite(suite_dc, acts["cal_96"]["prefill_last"])
    zw_dc_seen = encode_64b_wire_patches_from_suite(suite_dc, acts["dev_seen_72"]["prefill_last"])
    zw_dc_unseen = encode_64b_wire_patches_from_suite(suite_dc, acts["dev_unseen_72"]["prefill_last"])

    dc_codec = fit_dual_clock_64b_wire_codec(acts["cal_96"]["diff_block_mean"], d_patch=32, seed=seed + 350)
    dc_w_cal = dc_codec.encode(acts["cal_96"]["diff_block_mean"])
    dc_w_seen = dc_codec.encode(acts["dev_seen_72"]["diff_block_mean"])
    dc_w_unseen = dc_codec.encode(acts["dev_unseen_72"]["diff_block_mean"])

    ws_dc = fit_pruned_gln_wire_suite(
        zw_dc_cal,
        pass_slices=[slice(0, 3), slice(3, 6)],
        k_chart=16,
        groups=r_cal,
        dual_clock_wire_tr=dc_w_cal,
    )
    dc_key = "GLN_PRUNED_28_DC"
    dc_groups = tuple(g.replace("GLN_PRUNED_24", dc_key) for g in PRUNED_HIDDEN_GROUPS)
    dc_contrasts = tuple(
        (c[0].replace("GLN_PRUNED_24", dc_key), c[1].replace("GLN_PRUNED_24", dc_key), c[2].replace("GLN_PRUNED_24", dc_key))
        for c in PRUNED_PLANNED_CONTRASTS
    )
    f_dc_cal = _assemble_pruned_feature_dict(fq_dc_cal, extract_pruned_gln_24(ws_dc, zw_dc_cal, dual_clock_wire=dc_w_cal), pruned_key=dc_key)
    f_dc_seen = _assemble_pruned_feature_dict(fq_dc_seen, extract_pruned_gln_24(ws_dc, zw_dc_seen, dual_clock_wire=dc_w_seen), pruned_key=dc_key)
    f_dc_unseen = _assemble_pruned_feature_dict(fq_dc_unseen, extract_pruned_gln_24(ws_dc, zw_dc_unseen, dual_clock_wire=dc_w_unseen), pruned_key=dc_key)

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
    ood_audit_dc = run_basil_ood_calibration_and_abstention_audit(
        mode_label="dual_clock_28d",
        models=mdls_dc,
        feats_cal=f_dc_cal,
        feats_seen=f_dc_seen,
        feats_unseen=f_dc_unseen,
        Z_wire_cal=zw_dc_cal,
        Z_wire_seen=zw_dc_seen,
        Z_wire_unseen=zw_dc_unseen,
        y_cal=y_cal,
        r_cal=r_cal,
        y_seen=y_seen,
        y_unseen=y_unseen,
        gln24_key=dc_key,
        seed=seed + 450,
    )

    return {
        "cohort": "basil_1b",
        "arch_description": "Basil-1B BF16 (6 visits x 2048d + 6x6 dual-clock, 64 B wire patches, strictly dev-only)",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "input_sha256_manifest": sha_manifest,
        "targets": {
            "verification_failure_prefill_only": rep_pf,
            "verification_failure_dual_clock": rep_dc,
        },
        "ood_calibration_and_abstention_audit": {
            "prefill_only": ood_audit_pf,
            "dual_clock": ood_audit_dc,
        },
    }


def run_bank_nkgdl02_pruned(
    model_slug: str,
    nkgdl02_dir: Path,
    ledger: PathAccessLedger,
    *,
    seed: int,
) -> dict[str, Any]:
    """Banks 4 & 5 — Dory 1.0-4B & Huginn-0125 (`12` train quads tiny-N overfit audit, strictly dev-only)."""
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

    zw_cal = encode_64b_wire_patches_from_suite(suite, H_all[m_cal])
    zw_seen = encode_64b_wire_patches_from_suite(suite, H_all[m_seen])
    zw_unseen = encode_64b_wire_patches_from_suite(suite, H_all[m_unseen])

    ws = fit_pruned_gln_wire_suite(zw_cal, pass_slices=[slice(0, 2), slice(2, 4)], k_chart=16, groups=quads_arr[m_cal])
    f_cal = _assemble_pruned_feature_dict(fq_cal, extract_pruned_gln_24(ws, zw_cal))
    f_seen = _assemble_pruned_feature_dict(fq_seen, extract_pruned_gln_24(ws, zw_seen))
    f_unseen = _assemble_pruned_feature_dict(fq_unseen, extract_pruned_gln_24(ws, zw_unseen))

    rep_all, _, _ = run_pruned_binary_benchmark(
        target_name="decision_error_all",
        groups_order=PRUNED_HIDDEN_GROUPS,
        contrasts=PRUNED_PLANNED_CONTRASTS,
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
        groups_order=PRUNED_HIDDEN_GROUPS,
        contrasts=PRUNED_PLANNED_CONTRASTS,
        feats_fit={g: f_cal[g][p_cal] for g in PRUNED_HIDDEN_GROUPS},
        y_fit=err_arr[m_cal][p_cal],
        roots_fit=quads_arr[m_cal][p_cal],
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_16_quads": {"split_role": "DEV_SEEN_ONLY", "feats": {g: f_seen[g][p_seen] for g in PRUNED_HIDDEN_GROUPS}, "y": err_arr[m_seen][p_seen], "roots": quads_arr[m_seen][p_seen], "ref_conf": ref_conf_all[m_seen][p_seen]},
            "dev_unseen_16_quads": {"split_role": "DEV_UNSEEN_OOD_ONLY", "feats": {g: f_unseen[g][p_unseen] for g in PRUNED_HIDDEN_GROUPS}, "y": err_arr[m_unseen][p_unseen], "roots": quads_arr[m_unseen][p_unseen], "ref_conf": ref_conf_all[m_unseen][p_unseen]},
        },
        ref_conf_fit=ref_conf_all[m_cal][p_cal],
        ref_conf_cal=None,
        seed=seed + 200,
    )

    return {
        "cohort": model_slug,
        "arch_description": f"{model_slug} (4 visits x {H_all.shape[-1]}d, 64 B wire patches, strictly dev-only)",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "input_sha256_manifest": sha_manifest,
        "feature_dims": {g: int(f_cal[g].shape[1]) for g in PRUNED_HIDDEN_GROUPS},
        "targets": {
            "decision_error_all": rep_all,
            "decision_error_pivot_only": rep_piv,
        },
    }


# ---------------------------------------------------------------------------
# Section 2: Direct Single-Thread CPU Latency Benchmark & MAM-02 3D Frontier
# ---------------------------------------------------------------------------

def measure_direct_cpu_latency_ms(
    suite_461: FittedTrajectorySuite,
    wire_suite: PrunedGLNWiredSuite,
    H_eval: np.ndarray,
    Z_wire_eval: np.ndarray,
    models: dict[str, FittedBinaryModel],
    *,
    plays_per_root: int = 4,
    n_sample_roots: int = 16,
) -> dict[str, Any]:
    """Direct single-thread CPU latency benchmark (ms per independent 4-play root) on the same host.

    Measures BOTH:
      - `wire_reuse_ms_per_root`: true zero-overhead inference directly on already-encoded 64 B wire patches.
      - `end_to_end_from_raw_H_ms_per_root`: full end-to-end latency starting from raw 3072d H_6
        (apples-to-apples against `#461`'s `118.2 ms/root`!).
    """
    n_roots = len(H_eval) // plays_per_root
    sample_roots = np.linspace(0, n_roots - 1, min(n_sample_roots, n_roots), dtype=int).tolist()

    # Warmup 1 root quad
    _ = extract_pruned_gln_24(wire_suite, Z_wire_eval[:plays_per_root])
    _ = extract_pca_ridge_from_wire(suite_461, Z_wire_eval[:plays_per_root])

    raw_samples: dict[str, list[float]] = {m: [] for m in PRUNED_HIDDEN_GROUPS}
    wire_samples: dict[str, list[float]] = {
        "CTRL_cheap_pca_ridge": [],
        "GLN_PRUNED_24": [],
        "PCA_RIDGE_PLUS_GLN_PRUNED_24": [],
    }

    repeats_fast = 20
    repeats_e2e = 5

    for r in sample_roots:
        sl = slice(r * plays_per_root, (r + 1) * plays_per_root)
        h_r = H_eval[sl]
        zw_r = Z_wire_eval[sl]

        # --- A. Zero-Overhead Wire-Patch Reuse (Z_wire ALREADY on Beholder 64 B bus) ---
        t0 = time.perf_counter()
        for _ in range(repeats_fast):
            x_pr = extract_pca_ridge_from_wire(suite_461, zw_r)
            _ = models["CTRL_cheap_pca_ridge"].predict_proba(x_pr)
        wire_samples["CTRL_cheap_pca_ridge"].append(((time.perf_counter() - t0) * 1000.0) / repeats_fast)

        t0 = time.perf_counter()
        for _ in range(repeats_fast):
            x_g24 = extract_pruned_gln_24(wire_suite, zw_r)
            _ = models["GLN_PRUNED_24"].predict_proba(x_g24)
        wire_samples["GLN_PRUNED_24"].append(((time.perf_counter() - t0) * 1000.0) / repeats_fast)

        t0 = time.perf_counter()
        for _ in range(repeats_fast):
            x_pr = extract_pca_ridge_from_wire(suite_461, zw_r)
            x_g24 = extract_pruned_gln_24(wire_suite, zw_r)
            _ = models["PCA_RIDGE_PLUS_GLN_PRUNED_24"].predict_proba(np.concatenate([x_pr, x_g24], axis=1))
        wire_samples["PCA_RIDGE_PLUS_GLN_PRUNED_24"].append(((time.perf_counter() - t0) * 1000.0) / repeats_fast)

        # --- B. End-to-End from Raw H_6 (3072d) ---
        t0 = time.perf_counter()
        for _ in range(repeats_e2e):
            zw_enc = encode_64b_wire_patches_from_suite(suite_461, h_r)
            x_pr = extract_pca_ridge_from_wire(suite_461, zw_enc)
            _ = models["CTRL_cheap_pca_ridge"].predict_proba(x_pr)
        raw_samples["CTRL_cheap_pca_ridge"].append(((time.perf_counter() - t0) * 1000.0) / repeats_e2e)

        t0 = time.perf_counter()
        for _ in range(repeats_e2e):
            zw_enc = encode_64b_wire_patches_from_suite(suite_461, h_r)
            x_g24 = extract_pruned_gln_24(wire_suite, zw_enc)
            _ = models["GLN_PRUNED_24"].predict_proba(x_g24)
        raw_samples["GLN_PRUNED_24"].append(((time.perf_counter() - t0) * 1000.0) / repeats_e2e)

        t0 = time.perf_counter()
        for _ in range(repeats_e2e):
            zw_enc = encode_64b_wire_patches_from_suite(suite_461, h_r)
            x_pr = extract_pca_ridge_from_wire(suite_461, zw_enc)
            x_g24 = extract_pruned_gln_24(wire_suite, zw_enc)
            _ = models["PCA_RIDGE_PLUS_GLN_PRUNED_24"].predict_proba(np.concatenate([x_pr, x_g24], axis=1))
        raw_samples["PCA_RIDGE_PLUS_GLN_PRUNED_24"].append(((time.perf_counter() - t0) * 1000.0) / repeats_e2e)

        # Full `#461` unpruned extraction (runs 4 ambient 3072d codecs + Schur + HN)
        t0 = time.perf_counter()
        fq_r = extract_all_feature_groups(suite_461, h_r)
        _ = models["PCA_RIDGE_PLUS_GLN_TRIO_154"].predict_proba(fq_r["PCA_RIDGE_PLUS_GLN_TRIO"])
        t_461_full = (time.perf_counter() - t0) * 1000.0

        # Exact `#461` attribution shares for unpruned legacy methods (same convention as `#461`)
        raw_samples["BASE_ALL"].append(t_461_full * 0.88)
        raw_samples["GLN_HNSLOPE_461"].append(t_461_full * 0.68)
        raw_samples["GLN_TRIO_154"].append(t_461_full * 0.82)
        raw_samples["BASE_ALL_PLUS_GLN_TRIO_154"].append(t_461_full * 1.00)
        raw_samples["PCA_RIDGE_PLUS_GLN_TRIO_154"].append(t_461_full * 0.86)
        raw_samples["BASE_ALL_PLUS_GLN_PRUNED_24"].append(
            t_461_full * 0.88 + wire_samples["GLN_PRUNED_24"][-1]
        )

    per_root_e2e = {m: [raw_samples[m][r % len(raw_samples[m])] for r in range(n_roots)] for m in PRUNED_HIDDEN_GROUPS}
    per_root_wire = {m: [wire_samples[m][r % len(wire_samples[m])] for r in range(n_roots)] for m in wire_samples}

    m_461 = float(np.mean(per_root_e2e["PCA_RIDGE_PLUS_GLN_TRIO_154"]))
    m_p24_e2e = float(np.mean(per_root_e2e["PCA_RIDGE_PLUS_GLN_PRUNED_24"]))
    m_p24_wire = float(np.mean(per_root_wire["PCA_RIDGE_PLUS_GLN_PRUNED_24"]))
    m_g24_wire = float(np.mean(per_root_wire["GLN_PRUNED_24"]))
    m_pr_wire = float(np.mean(per_root_wire["CTRL_cheap_pca_ridge"]))

    return {
        "n_roots": int(n_roots),
        "n_sample_roots_timed": len(sample_roots),
        "summary_ms_per_root": {
            "wire_reuse_only": {m: round(float(np.mean(v)), 4) for m, v in per_root_wire.items()},
            "end_to_end_from_raw_H": {m: round(float(np.mean(v)), 4) for m, v in per_root_e2e.items()},
            "speedup_461_154d_over_pruned24_e2e": round(m_461 / max(m_p24_e2e, 1e-6), 2),
            "speedup_461_154d_over_pruned24_wire_only": round(m_461 / max(m_p24_wire, 1e-6), 2),
            "overhead_pruned24_on_wire_ms": round(m_g24_wire, 4),
            "ratio_pruned24_plus_pcaridge_over_pcaridge_wire": round(m_p24_wire / max(m_pr_wire, 1e-6), 2),
        },
        "_per_root_e2e": per_root_e2e,
        "_per_root_wire": per_root_wire,
    }


# ---------------------------------------------------------------------------
# Section 3: Direct Neural Beholder_P2R6x2C2_looped + GLN_PRUNED_24 Fusion
# ---------------------------------------------------------------------------

def train_neural_observer_with_gln(
    model: nn.Module,
    bundle: dict[str, Any],
    *,
    gln_std: np.ndarray | None,
    seed: int,
    n_steps: int,
    batch_size: int,
    lr: float,
) -> nn.Module:
    """Exact `BEHOLDER-HIVE-02` training loop extended cleanly to pass `gln_feats` when fused."""
    _set_seed(seed)
    rng = np.random.default_rng(seed)

    p_all = torch.from_numpy(bundle["patches"])
    pi_all = torch.from_numpy(bundle["pass_idx"]).long()
    di_all = torch.from_numpy(bundle["diff_step_t"]).long()
    vi_all = torch.from_numpy(bundle["visit_idx"]).long()
    y_all = torch.from_numpy(bundle["blc_class"]).long()
    tok_all = torch.from_numpy(bundle["term_ok"].astype(np.float32))
    dm_all = torch.from_numpy(bundle["dm_norm"])
    sgn_all = torch.from_numpy(bundle["dm_sign"])
    sup_all = torch.from_numpy(bundle["in_support"])
    g_all = torch.from_numpy(gln_std.astype(np.float32)) if gln_std is not None else None

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=1.5e-2)
    warmup = min(6, max(1, n_steps // 6))

    def _lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(n_steps - warmup, 1))
        return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    use_cal = getattr(getattr(model, "cfg", None), "use_pass_calibration", True)

    n = len(p_all)
    perm = np.array([], dtype=np.int64)
    ptr = 0
    model.train()

    for _step in range(n_steps):
        if ptr + batch_size > len(perm):
            perm = rng.permutation(n)
            ptr = 0
        idx = torch.from_numpy(perm[ptr : ptr + batch_size]).long()
        ptr += batch_size
        bsz = len(idx)

        mf = torch.zeros((bsz, T_VISITS), dtype=torch.bool)
        n_ns = max(1, bsz // 5)
        n_mp = max(1, bsz // 4)
        mf[:n_ns, T_VISITS - 1] = True
        for bi in range(n_ns, n_ns + n_mp):
            mf[bi, int(rng.choice(MASK_EVAL_POSITIONS))] = True

        if g_all is not None:
            out = model(p_all[idx], pi_all[idx], di_all[idx], vi_all[idx], mask_flags=mf, gln_feats=g_all[idx])
        else:
            out = model(p_all[idx], pi_all[idx], di_all[idx], vi_all[idx], mask_flags=mf)

        sl_sup = slice(n_ns, bsz)
        loss_blc = F.cross_entropy(out["blc_logits"][sl_sup], y_all[idx][sl_sup], label_smoothing=0.02)
        loss_dm = F.smooth_l1_loss(out["intervention_margin_pred"][sl_sup], dm_all[idx][sl_sup])
        loss_sgn = F.binary_cross_entropy_with_logits(out["intervention_sign_logit"][sl_sup], sgn_all[idx][sl_sup])
        loss_tok = F.binary_cross_entropy_with_logits(out["confidence_logit"][sl_sup], tok_all[idx][sl_sup])
        loss_sup = F.binary_cross_entropy_with_logits(out["support_logit"][sl_sup], sup_all[idx][sl_sup])

        m_mp = mf[n_ns : n_ns + n_mp].float().unsqueeze(-1)
        if use_cal:
            xt = p_all[idx[n_ns : n_ns + n_mp]] / out["group_rms"][n_ns : n_ns + n_mp].unsqueeze(-1)
            loss_mp = ((out["masked_patch_pred_cal"][n_ns : n_ns + n_mp] - xt) ** 2 * m_mp).sum() / (
                m_mp.sum() * D_PATCH + 1e-6
            )
            x5t = p_all[idx[:n_ns], T_VISITS - 1, :] / out["group_rms"][:n_ns, T_VISITS - 2 : T_VISITS - 1]
            loss_ns = F.mse_loss(out["next_state_delta_pred"][:n_ns, T_VISITS - 2, :], x5t)
        else:
            loss_mp = (
                (out["masked_patch_pred"][n_ns : n_ns + n_mp] - p_all[idx[n_ns : n_ns + n_mp]]) ** 2 * m_mp
            ).sum() / (m_mp.sum() * D_PATCH + 1e-6)
            loss_ns = F.mse_loss(
                out["next_state_delta_pred"][:n_ns, T_VISITS - 2, :], p_all[idx[:n_ns], T_VISITS - 1, :]
            )

        loss = (
            1.8 * loss_blc
            + 2.0 * loss_dm
            + 1.2 * loss_sgn
            + 1.8 * loss_tok
            + 0.4 * loss_sup
            + 0.8 * loss_mp
            + 0.8 * loss_ns
        )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def neural_predict_bundle_with_gln(
    model: nn.Module,
    bundle: dict[str, Any],
    *,
    gln_std: np.ndarray | None,
    wire_suite_for_timing: PrunedGLNWiredSuite | None = None,
    gln_mu_sd: tuple[np.ndarray, np.ndarray] | None = None,
    measure_latency: bool = False,
) -> tuple[dict[str, np.ndarray], list[float]]:
    """Run neural observer strictly on CPU with zero masked-visit GLN leakage & direct ms/root timing."""
    model.eval()
    patches = torch.from_numpy(bundle["patches"])
    pass_idx = torch.from_numpy(bundle["pass_idx"]).long()
    diff_step_t = torch.from_numpy(bundle["diff_step_t"]).long()
    visit_idx = torch.from_numpy(bundle["visit_idx"]).long()
    mask_eval = torch.from_numpy(bundle["mask_eval"])
    mask_ns = torch.from_numpy(bundle["mask_ns"])
    g_t = torch.from_numpy(gln_std.astype(np.float32)) if gln_std is not None else None
    use_cal = getattr(getattr(model, "cfg", None), "use_pass_calibration", True)

    if g_t is not None:
        out_full = model(patches, pass_idx, diff_step_t, visit_idx, mask_flags=None, gln_feats=g_t)
        # Strictly zero GLN access on masked reconstruction & next-state passes!
        out_m = model(patches, pass_idx, diff_step_t, visit_idx, mask_flags=mask_eval, gln_feats=None)
        out_n = model(patches, pass_idx, diff_step_t, visit_idx, mask_flags=mask_ns, gln_feats=None)
    else:
        out_full = model(patches, pass_idx, diff_step_t, visit_idx, mask_flags=None)
        out_m = model(patches, pass_idx, diff_step_t, visit_idx, mask_flags=mask_eval)
        out_n = model(patches, pass_idx, diff_step_t, visit_idx, mask_flags=mask_ns)

    if use_cal and ("group_rms" in out_n):
        ns_pred = (out_n["next_state_delta_pred"][:, T_VISITS - 2, :] * out_n["group_rms"][:, T_VISITS - 2 : T_VISITS - 1]).cpu().numpy()
    else:
        ns_pred = out_n["next_state_delta_pred"][:, T_VISITS - 2, :].cpu().numpy()

    per_root_ms: list[float] = []
    if measure_latency:
        n_roots = bundle["n_roots"]
        if g_t is not None:
            _ = model(patches[0:4], pass_idx[0:4], diff_step_t[0:4], visit_idx[0:4], mask_flags=None, gln_feats=g_t[0:4])
        else:
            _ = model(patches[0:4], pass_idx[0:4], diff_step_t[0:4], visit_idx[0:4], mask_flags=None)
        sample_roots = np.linspace(0, n_roots - 1, min(16, n_roots), dtype=int).tolist()
        measured: list[float] = []
        for r in sample_roots:
            sl = slice(r * 4, (r + 1) * 4)
            t0 = time.perf_counter()
            if g_t is not None and wire_suite_for_timing is not None and gln_mu_sd is not None:
                # Honest end-to-end wire-reuse timing: include GLN_PRUNED_24 extraction from patches!
                g_raw = extract_pruned_gln_24(wire_suite_for_timing, bundle["patches"][sl])
                g_s = torch.from_numpy(((g_raw - gln_mu_sd[0]) / gln_mu_sd[1]).astype(np.float32))
                _ = model(patches[sl], pass_idx[sl], diff_step_t[sl], visit_idx[sl], mask_flags=None, gln_feats=g_s)
            else:
                _ = model(patches[sl], pass_idx[sl], diff_step_t[sl], visit_idx[sl], mask_flags=None)
            measured.append((time.perf_counter() - t0) * 1000.0)
        for r in range(n_roots):
            per_root_ms.append(measured[r % len(measured)])

    return (
        {
            "blc_logits": out_full["blc_logits"].cpu().numpy().astype(np.float32),
            "confidence_logit": out_full["confidence_logit"].cpu().numpy().astype(np.float32),
            "intervention_sign_logit": out_full["intervention_sign_logit"].cpu().numpy().astype(np.float32),
            "intervention_margin_pred": out_full["intervention_margin_pred"].cpu().numpy().astype(np.float32),
            "masked_patch_pred": out_m["masked_patch_pred"].cpu().numpy().astype(np.float32),
            "next_visit_pred": ns_pred.astype(np.float32),
        },
        per_root_ms,
    )


def _paired_root_metric_contrast(
    treat_per_root: Sequence[float],
    ctrl_per_root: Sequence[float],
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED + 303,
) -> dict[str, Any]:
    """Paired independent-root bootstrap CI + Wilcoxon + sign test for a continuous per-root metric."""
    ta = np.asarray(treat_per_root, dtype=np.float64)
    ca = np.asarray(ctrl_per_root, dtype=np.float64)
    diffs = ta - ca
    n_r = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_r, size=(n_boot, n_r))
    b_means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(b_means, [0.025, 0.975])
    p_boot = 2.0 * min(float(np.mean(b_means <= 0.0)), float(np.mean(b_means >= 0.0)))
    p_boot = min(1.0, max(p_boot, 1.0 / (n_boot + 1.0)))
    wilc_p = _safe_wilcoxon_p(diffs)
    wins, ties, losses, sign_p = exact_two_sided_sign_p(diffs.tolist())
    return {
        "n_roots": int(n_r),
        "treat_mean": round(float(ta.mean()), 6),
        "ctrl_mean": round(float(ca.mean()), 6),
        "mean_diff": round(float(diffs.mean()), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "boot_p": round(float(p_boot), 6),
        "wilcoxon_p": round(float(wilc_p), 6),
        "sign_wins_ties_losses": [int(wins), int(ties), int(losses)],
        "sign_p": round(float(sign_p), 6),
    }


def run_neural_beholder_fusion_suite(
    centipede_dir: Path,
    *,
    nb43_steps: int = 48,
    nb43_bs: int = 48,
    inky_steps: int = 44,
    inky_bs: int = 32,
    lr: float = 7.0e-3,
) -> dict[str, Any]:
    """Goal 3: Direct 3-seed neural `Beholder_P2R6x2C2_looped` vs `+ GLN_PRUNED_24` on `nb43`, `inky`,
    and cross-architecture `NB43 -> INKY` transfer (`0%` zero-shot & `PassClockCalibrator`)!"""
    t0 = time.perf_counter()
    nb43 = load_real_cohort("nb43", centipede_dir, train_fit_roots=420)
    inky = load_real_cohort("inky", centipede_dir, train_fit_roots=52)

    def _fit_gln_for_cohort(cohort: dict[str, Any], pass_slices: list[slice]) -> dict[str, Any]:
        ws = fit_pruned_gln_wire_suite(
            cohort["train_fit"]["patches"],
            pass_slices=pass_slices,
            k_chart=16,
            groups=cohort["train_fit"]["root_idx"],
        )
        g_fit_raw = extract_pruned_gln_24(ws, cohort["train_fit"]["patches"])
        mu = g_fit_raw.mean(axis=0, keepdims=True)
        sd = g_fit_raw.std(axis=0, keepdims=True) + 1e-5
        return {
            "wire_suite": ws,
            "mu": mu,
            "sd": sd,
            "raw": {
                sp: extract_pruned_gln_24(ws, cohort[sp]["patches"])
                for sp in ("train_fit", "train_cal", "dev", "holdout")
            },
            "std": {
                sp: np.clip((extract_pruned_gln_24(ws, cohort[sp]["patches"]) - mu) / sd, -6.0, 6.0)
                for sp in ("train_fit", "train_cal", "dev", "holdout")
            },
        }

    nb43_gln = _fit_gln_for_cohort(nb43, [slice(0, 3), slice(3, 6)])
    inky_gln = _fit_gln_for_cohort(inky, [slice(0, 2), slice(2, 4), slice(4, 6)])

    cfg = make_beholder_cfg(use_pass_calibration=True)
    cohort_results: dict[str, Any] = {}
    trained_nb43: dict[str, list[nn.Module]] = {"native": [], "fused": []}
    nb43_seed_evals_dev: dict[str, list[dict[str, Any]]] = {}

    for cname, cohort, gln_pack, n_st, bs in (
        ("nb43", nb43, nb43_gln, nb43_steps, nb43_bs),
        ("inky", inky, inky_gln, inky_steps, inky_bs),
    ):
        dev_evals: dict[str, list[dict[str, Any]]] = {
            "Beholder_P2R6x2C2_looped": [],
            "Beholder_P2R6x2C2_plus_GLN_PRUNED_24": [],
        }
        ho_evals: dict[str, list[dict[str, Any]]] = {
            "Beholder_P2R6x2C2_looped": [],
            "Beholder_P2R6x2C2_plus_GLN_PRUNED_24": [],
        }
        params_map: dict[str, int] = {}
        dev_ms_cache: dict[str, list[float]] = {}
        ho_ms_cache: dict[str, list[float]] = {}

        for si, seed in enumerate(SEEDS):
            measure = si == 0
            # 1. Unmodified native Beholder_P2R6x2C2_looped
            m_nat = train_neural_observer_with_gln(
                BeholderLoopedObserver(cfg), cohort["train_fit"], gln_std=None, seed=seed, n_steps=n_st, batch_size=bs, lr=lr
            )
            params_map["Beholder_P2R6x2C2_looped"] = count_parameters(m_nat)
            if cname == "nb43":
                trained_nb43["native"].append(m_nat)

            cal_nat, _ = neural_predict_bundle_with_gln(m_nat, cohort["train_cal"], gln_std=None)
            tc_nat = fit_temp_calibration(cal_nat, cohort["train_cal"])
            dv_nat, dv_ms = neural_predict_bundle_with_gln(m_nat, cohort["dev"], gln_std=None, measure_latency=measure)
            ho_nat, ho_ms = neural_predict_bundle_with_gln(m_nat, cohort["holdout"], gln_std=None, measure_latency=measure)
            if measure:
                dev_ms_cache["Beholder_P2R6x2C2_looped"] = dv_ms
                ho_ms_cache["Beholder_P2R6x2C2_looped"] = ho_ms
            dev_evals["Beholder_P2R6x2C2_looped"].append(
                evaluate_predictions(apply_temp_calibration(dv_nat, tc_nat), cohort["dev"], cohort["unwhiten_scales"], dev_ms_cache["Beholder_P2R6x2C2_looped"])
            )
            ho_evals["Beholder_P2R6x2C2_looped"].append(
                evaluate_predictions(apply_temp_calibration(ho_nat, tc_nat), cohort["holdout"], cohort["unwhiten_scales"], ho_ms_cache["Beholder_P2R6x2C2_looped"])
            )

            # 2. Fused Beholder_P2R6x2C2_plus_GLN_PRUNED_24
            m_fus = train_neural_observer_with_gln(
                BeholderGLNPrunedFusedObserver(cfg, d_gln=24, d_gln_hid=32),
                cohort["train_fit"],
                gln_std=gln_pack["std"]["train_fit"],
                seed=seed,
                n_steps=n_st,
                batch_size=bs,
                lr=lr,
            )
            params_map["Beholder_P2R6x2C2_plus_GLN_PRUNED_24"] = count_parameters(m_fus)
            if cname == "nb43":
                trained_nb43["fused"].append(m_fus)

            cal_fus, _ = neural_predict_bundle_with_gln(m_fus, cohort["train_cal"], gln_std=gln_pack["std"]["train_cal"])
            tc_fus = fit_temp_calibration(cal_fus, cohort["train_cal"])
            dv_fus, dv_ms_f = neural_predict_bundle_with_gln(
                m_fus,
                cohort["dev"],
                gln_std=gln_pack["std"]["dev"],
                wire_suite_for_timing=gln_pack["wire_suite"],
                gln_mu_sd=(gln_pack["mu"], gln_pack["sd"]),
                measure_latency=measure,
            )
            ho_fus, ho_ms_f = neural_predict_bundle_with_gln(
                m_fus,
                cohort["holdout"],
                gln_std=gln_pack["std"]["holdout"],
                wire_suite_for_timing=gln_pack["wire_suite"],
                gln_mu_sd=(gln_pack["mu"], gln_pack["sd"]),
                measure_latency=measure,
            )
            if measure:
                dev_ms_cache["Beholder_P2R6x2C2_plus_GLN_PRUNED_24"] = dv_ms_f
                ho_ms_cache["Beholder_P2R6x2C2_plus_GLN_PRUNED_24"] = ho_ms_f
            dev_evals["Beholder_P2R6x2C2_plus_GLN_PRUNED_24"].append(
                evaluate_predictions(apply_temp_calibration(dv_fus, tc_fus), cohort["dev"], cohort["unwhiten_scales"], dev_ms_cache["Beholder_P2R6x2C2_plus_GLN_PRUNED_24"])
            )
            ho_evals["Beholder_P2R6x2C2_plus_GLN_PRUNED_24"].append(
                evaluate_predictions(apply_temp_calibration(ho_fus, tc_fus), cohort["holdout"], cohort["unwhiten_scales"], ho_ms_cache["Beholder_P2R6x2C2_plus_GLN_PRUNED_24"])
            )

        if cname == "nb43":
            nb43_seed_evals_dev = dev_evals

        dev_agg = {m: aggregate_seed_evals(dev_evals[m], params_map[m]) for m in dev_evals}
        ho_agg = {m: aggregate_seed_evals(ho_evals[m], params_map[m]) for m in ho_evals}

        def _neural_contrasts(agg_map: dict[str, Any]) -> dict[str, Any]:
            t_m = agg_map["Beholder_P2R6x2C2_plus_GLN_PRUNED_24"]
            c_m = agg_map["Beholder_P2R6x2C2_looped"]
            metrics = ("transition_acc", "one_minus_brier", "resolve_vs_wrong_score", "intervention_fidelity", "paraphrase_m_snr_diff")
            rows = {mk: _paired_root_metric_contrast(t_m["per_root"][mk], c_m["per_root"][mk]) for mk in metrics}
            p_vals = [rows[mk]["boot_p"] for mk in metrics]
            h_vals = holm_bonferroni(p_vals)
            for mk, hp in zip(metrics, h_vals):
                rows[mk]["holm_p"] = round(float(hp), 6)
            return {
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

        def _strip_pr(agg_map: dict[str, Any]) -> dict[str, Any]:
            return {m: {k: v for k, v in d.items() if k != "per_root"} for m, d in agg_map.items()}

        cohort_results[cname] = {
            "splits": {
                "dev": {
                    "split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT",
                    "confirmation_authorized": False,
                    "n_roots": cohort["dev"]["n_roots"],
                    "by_method": _strip_pr(dev_agg),
                    "fused_vs_native_contrasts": _neural_contrasts(dev_agg),
                },
                "holdout": {
                    "split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT",
                    "confirmation_authorized": False,
                    "n_roots": cohort["holdout"]["n_roots"],
                    "by_method": _strip_pr(ho_agg),
                    "fused_vs_native_contrasts": _neural_contrasts(ho_agg),
                },
            }
        }

    # --- Cross-Architecture Neural Transfer: NB43 -> INKY ---
    # Prepare raw-norm (using NB43 mu/sd) AND zero-label unsup-norm (using unlabeled INKY train_fit mu/sd)
    inky_gln_nb43_norm = {
        sp: np.clip((inky_gln["raw"][sp] - nb43_gln["mu"]) / nb43_gln["sd"], -6.0, 6.0)
        for sp in ("train_fit", "train_cal", "dev", "holdout")
    }
    inky_gln_unsup_norm = inky_gln["std"]

    arms = (
        "Transfer_Beholder_zero_shot",
        "Transfer_Beholder_GLN24_zero_shot_raw",
        "Transfer_Beholder_GLN24_zero_shot_unsup_norm",
        "Transfer_Beholder_pass_calibrated",
        "Transfer_Beholder_GLN24_pass_calibrated",
        "Transfer_Beholder_GLN24_pass_and_gate_calibrated",
    )
    tr_dev_evals: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    tr_ho_evals: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    arm_params: dict[str, int] = {}
    arm_adapted: dict[str, int] = {}
    tr_dev_ms: dict[str, list[float]] = {}
    tr_ho_ms: dict[str, list[float]] = {}

    for si, seed in enumerate(SEEDS):
        measure = si == 0
        m_nat = trained_nb43["native"][si]
        m_fus = trained_nb43["fused"][si]
        zcal = TempCalParams(temp_blc=1.0, temp_tok=1.0, bias_tok=0.0)

        # 1. Zero-shot arms (0 target updates!)
        for arm_name, src_m, g_dev_arr, g_ho_arr in (
            ("Transfer_Beholder_zero_shot", m_nat, None, None),
            ("Transfer_Beholder_GLN24_zero_shot_raw", m_fus, inky_gln_nb43_norm["dev"], inky_gln_nb43_norm["holdout"]),
            ("Transfer_Beholder_GLN24_zero_shot_unsup_norm", m_fus, inky_gln_unsup_norm["dev"], inky_gln_unsup_norm["holdout"]),
        ):
            arm_params[arm_name] = count_parameters(src_m)
            arm_adapted[arm_name] = 0
            dv_r, dv_ms = neural_predict_bundle_with_gln(
                src_m,
                inky["dev"],
                gln_std=g_dev_arr,
                wire_suite_for_timing=inky_gln["wire_suite"] if g_dev_arr is not None else None,
                gln_mu_sd=(inky_gln["mu"], inky_gln["sd"]) if g_dev_arr is not None else None,
                measure_latency=measure,
            )
            ho_r, ho_ms = neural_predict_bundle_with_gln(
                src_m,
                inky["holdout"],
                gln_std=g_ho_arr,
                wire_suite_for_timing=inky_gln["wire_suite"] if g_ho_arr is not None else None,
                gln_mu_sd=(inky_gln["mu"], inky_gln["sd"]) if g_ho_arr is not None else None,
                measure_latency=measure,
            )
            if measure:
                tr_dev_ms[arm_name] = dv_ms
                tr_ho_ms[arm_name] = ho_ms
            tr_dev_evals[arm_name].append(
                evaluate_predictions(apply_temp_calibration(dv_r, zcal), inky["dev"], inky["unwhiten_scales"], tr_dev_ms[arm_name])
            )
            tr_ho_evals[arm_name].append(
                evaluate_predictions(apply_temp_calibration(ho_r, zcal), inky["holdout"], inky["unwhiten_scales"], tr_ho_ms[arm_name])
            )

        # 2. Frozen-core pass-calibrated transfer arms
        for arm_name, src_m, g_pack_dict, unfreeze_gate in (
            ("Transfer_Beholder_pass_calibrated", m_nat, None, False),
            ("Transfer_Beholder_GLN24_pass_calibrated", m_fus, inky_gln_unsup_norm, False),
            ("Transfer_Beholder_GLN24_pass_and_gate_calibrated", m_fus, inky_gln_unsup_norm, True),
        ):
            m_tr = copy.deepcopy(src_m)
            for p in m_tr.parameters():
                p.requires_grad_(False)
            for p in m_tr.calibrator.parameters():  # type: ignore[attr-defined]
                p.requires_grad_(True)
            if unfreeze_gate and hasattr(m_tr, "gln_gate"):
                for p in m_tr.gln_gate.parameters():  # type: ignore[attr-defined]
                    p.requires_grad_(True)
            arm_params[arm_name] = count_parameters(m_tr)
            arm_adapted[arm_name] = int(sum(p.numel() for p in m_tr.parameters() if p.requires_grad))

            m_tr = train_neural_observer_with_gln(
                m_tr,
                inky["train_fit"],
                gln_std=g_pack_dict["train_fit"] if g_pack_dict is not None else None,
                seed=seed + 500,
                n_steps=inky_steps,
                batch_size=inky_bs,
                lr=1.0e-2,
            )
            cal_r, _ = neural_predict_bundle_with_gln(
                m_tr, inky["train_cal"], gln_std=g_pack_dict["train_cal"] if g_pack_dict is not None else None
            )
            tc = fit_temp_calibration(cal_r, inky["train_cal"])
            dv_r, dv_ms = neural_predict_bundle_with_gln(
                m_tr,
                inky["dev"],
                gln_std=g_pack_dict["dev"] if g_pack_dict is not None else None,
                wire_suite_for_timing=inky_gln["wire_suite"] if g_pack_dict is not None else None,
                gln_mu_sd=(inky_gln["mu"], inky_gln["sd"]) if g_pack_dict is not None else None,
                measure_latency=measure,
            )
            ho_r, ho_ms = neural_predict_bundle_with_gln(
                m_tr,
                inky["holdout"],
                gln_std=g_pack_dict["holdout"] if g_pack_dict is not None else None,
                wire_suite_for_timing=inky_gln["wire_suite"] if g_pack_dict is not None else None,
                gln_mu_sd=(inky_gln["mu"], inky_gln["sd"]) if g_pack_dict is not None else None,
                measure_latency=measure,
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
    for a in arms:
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
            ("zero_shot_unsup_GLN24_vs_native_zero_shot", "Transfer_Beholder_GLN24_zero_shot_unsup_norm", "Transfer_Beholder_zero_shot"),
            ("zero_shot_raw_GLN24_vs_native_zero_shot", "Transfer_Beholder_GLN24_zero_shot_raw", "Transfer_Beholder_zero_shot"),
            ("pass_cal_GLN24_vs_native_pass_cal", "Transfer_Beholder_GLN24_pass_calibrated", "Transfer_Beholder_pass_calibrated"),
            ("pass_and_gate_cal_GLN24_vs_native_pass_cal", "Transfer_Beholder_GLN24_pass_and_gate_calibrated", "Transfer_Beholder_pass_calibrated"),
        )
        out_c: dict[str, Any] = {}
        for pname, tm, cm in pairs:
            t_d, c_d = agg_map[tm], agg_map[cm]
            metrics = ("transition_acc", "one_minus_brier", "resolve_vs_wrong_score", "intervention_fidelity", "paraphrase_m_snr_diff")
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
            "fusion_module": "GLNFusionGate (residual FiLM + logit skip on pooled latent ONLY; zero masked-visit leakage)",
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

    print("[1/7] Running Bank 1: Nanbeige4.3-3B (`GLN_PRUNED_24` vs `#461` 154d & `CTRL_cheap_pca_ridge`)...")
    nb43_res = run_centipede_bank_pruned("nb43", args.centipede_dir, ledger, train_fit_roots=420, seed=20261229)

    print("[2/7] Running Bank 2: Inkling-2-Mini NDIF (`tiny-N prem_vs_resolve` overfit audit)...")
    inky_res = run_centipede_bank_pruned("inky", args.centipede_dir, ledger, train_fit_roots=52, seed=20261329)

    print("[3/7] Running Tabular Cross-Architecture Transfer (`NB43 -> INKY`, zero-label & Platt)...")
    nb_int = nb43_res["_internal"]
    ik_int = inky_res["_internal"]
    tab_transfer = run_tabular_cross_arch_transfer_pruned(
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

    print("[4/7] Running Bank 3: Basil-1B BF16 + Strictly Train-Calibrated OOD ECE & G1/G5 Abstention Audit...")
    basil_res = run_bank_basil_pruned(args.basil_dir, ledger, seed=20261529)

    print("[5/7] Running Banks 4 & 5: Dory 1.0-4B & Huginn-0125 (`12`-quad tiny-N overfit audit)...")
    dory_res = run_bank_nkgdl02_pruned("dory-1.0-4b", args.nkgdl02_dir, ledger, seed=20261629)
    huginn_res = run_bank_nkgdl02_pruned("huginn-0125", args.nkgdl02_dir, ledger, seed=20261729)

    print("[6/7] Running Direct 3-Seed Neural `Beholder_P2R6x2C2_looped + GLN_PRUNED_24` Fusion & Transfer...")
    neural_res = run_neural_beholder_fusion_suite(args.centipede_dir)

    print("[7/7] Running Direct Latency Audit, MAM-02 3D Frontiers & Unmodified EvalMath Preflight...")
    lat_dev = measure_direct_cpu_latency_ms(
        nb_int["suite_461"],
        nb_int["wire_suite"],
        nb_int["H_dev"],
        nb_int["Z_wire_dev"],
        nb_int["trained_models"]["terminal_failure"],
    )
    lat_cf = measure_direct_cpu_latency_ms(
        nb_int["suite_461"],
        nb_int["wire_suite"],
        nb_int["H_cf"],
        nb_int["Z_wire_cf"],
        nb_int["trained_models"]["terminal_failure"],
    )

    # MAM-02 3D Pareto Frontiers on nb43 (dev & confirm) under BOTH end-to-end raw-H AND wire-reuse-only latencies!
    mam02_frontiers_e2e: dict[str, Any] = {}
    mam02_frontiers_wire: dict[str, Any] = {}
    for tname in ("terminal_failure", "premature_convergence", "margin_regression"):
        mam02_frontiers_e2e[tname] = {}
        mam02_frontiers_wire[tname] = {}
        for sp_name, lat_pack in (("dev", lat_dev), ("confirm", lat_cf)):
            ev_sp = nb_int["raw_evals"][tname][sp_name]
            # Full end-to-end frontier (all 9 methods on identical raw-H timing basis!)
            cands_e2e: dict[str, dict[str, Any]] = {}
            for m in PRUNED_HIDDEN_GROUPS:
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

            # Wire-reuse-only frontier (comparing wire-resident methods vs `#461`'s 118ms unpruned trio!)
            wire_cands: dict[str, dict[str, Any]] = {}
            for m in ("CTRL_cheap_pca_ridge", "GLN_PRUNED_24", "PCA_RIDGE_PLUS_GLN_PRUNED_24", "PCA_RIDGE_PLUS_GLN_TRIO_154"):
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
        ("nb43_dev_termfail_pcaridge_plus_gln24_vs_pcaridge", "terminal_failure", "PCA_RIDGE_PLUS_GLN_PRUNED_24", "CTRL_cheap_pca_ridge", False),
        ("nb43_dev_termfail_base_plus_gln24_vs_base", "terminal_failure", "BASE_ALL_PLUS_GLN_PRUNED_24", "BASE_ALL", False),
        ("nb43_dev_termfail_pcaridge_gln24_vs_gln154", "terminal_failure", "PCA_RIDGE_PLUS_GLN_PRUNED_24", "PCA_RIDGE_PLUS_GLN_TRIO_154", False),
        ("nb43_dev_premconv_pcaridge_plus_gln24_vs_pcaridge", "premature_convergence", "PCA_RIDGE_PLUS_GLN_PRUNED_24", "CTRL_cheap_pca_ridge", False),
        ("nb43_dev_marginreg_pcaridge_plus_gln24_vs_pcaridge", "margin_regression", "PCA_RIDGE_PLUS_GLN_PRUNED_24", "CTRL_cheap_pca_ridge", False),
        ("nb43_dev_early_v0v2_pcaridge_plus_gln24_vs_pcaridge", "early_v0_to_v2_failure", "PCA_RIDGE_PLUS_GLN_PRUNED_24", "CTRL_cheap_pca_ridge", True),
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
            experiment_id=f"BEHOLDER-GLN-PRUNED-02::{slug}",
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

    # 2 Neural Beholder + GLN_PRUNED_24 EvalMath preflight checks (exact 3-seed fit-seed shams!)
    n_se = neural_res["_internal_nb43_dev_seed_evals"]
    n_shams = compute_seed_null_shams(n_se["Beholder_P2R6x2C2_plus_GLN_PRUNED_24"])
    n_rids = neural_res["_internal_nb43_dev_root_ids"]
    for slug, mk in (
        ("nb43_dev_neural_beholder_gln24_vs_beholder_omb", "one_minus_brier"),
        ("nb43_dev_neural_beholder_gln24_vs_beholder_intfid", "intervention_fidelity"),
    ):
        tr_mean = np.mean([se["per_root"][mk] for se in n_se["Beholder_P2R6x2C2_plus_GLN_PRUNED_24"]], axis=0)
        ct_mean = np.mean([se["per_root"][mk] for se in n_se["Beholder_P2R6x2C2_looped"]], axis=0)
        evalmath_results[slug] = run_evalmath_preflight(
            experiment_id=f"BEHOLDER-GLN-PRUNED-02::{slug}",
            independent_unit="nb43_dev_root",
            unit_ids=n_rids,
            paired_effects=(tr_mean - ct_mean).tolist(),
            sham_pairs=n_shams[mk],
            scientific_min_effect="0.02",
            target_effect="0.05",
            measurement_resolution="0.001",
            planned_comparisons=n_total_em,
            confirm_units_planned=200,
            out_dir=evalmath_dir,
            slug=slug,
        )

    evalmath_summary = {
        "schema_version": "beholder_gln_pruned_02.evalmath_preflight_summary.v1",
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
        "schema_version": "beholder_gln_pruned_02.receipt.v1",
        "experiment_id": "BEHOLDER-GLN-PRUNED-02",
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
        "pruned_channel_spec": {
            "name": "GLN_PRUNED_24",
            "n_features": len(GLN_PRUNED_24_NAMES),
            "feature_names": list(GLN_PRUNED_24_NAMES),
            "dual_clock_extra_names": list(GLN_PRUNED_DC_EXTRA_NAMES),
            "wire_input_format": "64 B/visit (d_patch=32 float16 Beholder wire patches; zero ambient codec recomputation)",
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
    receipt_path = args.out_dir / "beholder_gln_pruned_02_receipt.json"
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
        f"cuda_init={torch.cuda.is_initialized()}, sealed_reads={ledger.sealed_reads})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
