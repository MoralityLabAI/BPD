#!/usr/bin/env python3
"""BEHOLDER-HIVE-02 Pillar B: Real-Activation Small Looped Observer Head-to-Head Qualification.

Strictly CPU-only (`0 MiB` GPU VRAM, `torch.cuda.is_initialized() == False`), zero paid compute,
and zero reads on any of the 13 protected sealed reserves.

Reads ONLY the SHA-256 verified cached Centipede NPZs for two real looped LLMs:
  1. Nanbeige4.3-3B (`nb43`, 2-pass recurrent, 3072d, 6 visits):
       - `train`:   500 independent roots (2,000 plays = 420 train_fit + 80 train_cal roots)
       - `dev`:     100 independent roots (400 plays; primary EvalMath development preflight, N>=59)
       - `confirm`: 200 independent roots (800 plays; explicitly labeled
                    `EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`, `confirmation_authorized = false`)
  2. Inkling-2-Mini (`inky_ndif`, 3-pass recurrent, 2304d, 6 visits):
       - `train`:   64 independent roots (256 plays = 52 train_fit + 12 train_cal roots)
       - `dev`:     32 independent roots (128 plays)
       - `confirm`: 48 independent roots (192 plays; explicitly labeled
                    `EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`, `confirmation_authorized = false`)
  3. Cross-Architecture Transfer (`Nanbeige4.3-3B` -> `Inkling-2-Mini`):
       - Zero-shot transfer (0 target-architecture parameter updates)
       - Frozen-core pass-calibrated transfer (98.5% weights frozen from Nanbeige4.3-3B;
         only `PassClockCalibrator` adapted on Inkling-2-Mini `train_fit`)

Strict split hygiene:
  - 64 B (`d_patch = 32` float16) pass-specific readout-augmented SVD compression fitted
    STRICTLY on `train_fit`.
  - Externally verified BLC `tau_margin` and `dm_scale` locked STRICTLY on `train_fit`.
  - All 11 comparators trained STRICTLY on `train_fit` across 3 seeds `[202601, 202602, 202603]`.
  - Temperature calibration fitted STRICTLY on disjoint `train_cal` (zero leakage into `dev`
    or `confirm`).
  - Reuses `../beholder01/beholder_arch.py` unmodified.

Banks every honest win, parity, and negative finding verbatim.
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
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.utils.extmath import randomized_svd

THIS_DIR = Path(__file__).resolve().parent
BEHOLDER01_DIR = THIS_DIR.parent / "beholder01"
for _p in (str(THIS_DIR), str(BEHOLDER01_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from beholder_arch import (  # noqa: E402
    BLC_CLASSES,
    BLC_CLASS_TO_IDX,
    BeholderConfig,
    BeholderLoopedObserver,
    NonLoopedFlopMatchedObserver,
    NonLoopedParamMatchedObserver,
    count_parameters,
    verify_coda_independence,
)
from eval_stats import binary_auroc  # noqa: E402
from mam02_frontier import compute_ece_and_brier  # noqa: E402


SEEDS: tuple[int, ...] = (202601, 202602, 202603)
D_PATCH = 32  # 32 x float16 = exact 64 B BEHOLDER-HIVE-01 patch budget
T_VISITS = 6
MASK_EVAL_POSITIONS: tuple[int, int] = (1, 4)

METHODS: tuple[str, ...] = (
    "Beholder_P2R6x2C2_looped",
    "Beholder_P2R6x2C2_no_pass_cal",
    "CTRL_non_looped_param_matched",
    "CTRL_non_looped_flop_matched",
    "CTRL_cheap_spectral_hidden",
    "CTRL_cheap_spectral_with_margins",
    "CTRL_cheap_pca_ridge",
    "CTRL_sae_static",
    "CTRL_bae_fwd_only",
    "CTRL_shuffled_visit",
    "CTRL_output_confidence",
)

PROTECTED_SEALED_RESERVES_13: tuple[str, ...] = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
    "gimme_confirm_sealed_64001_64128",
    "bae02_eval_holdout_930001_930064",
    "basil_bae01_sealed_confirm_144",
    "positron02_conf_fresh_sealed_64",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "bae05_nanbeige_confirm_sealed",
    "bae_corpus_01_confirm_sealed_256",
)


def _resolve_default_cache_dir() -> Path:
    env_p = os.environ.get("BEHOLDER_HIVE_02_CACHE")
    if env_p:
        return Path(env_p) / "centipede"
    # Relative to scratch/BPD-beholder01/mechinterp/bpd/experiments/beholder_hive_02/
    return THIS_DIR.parents[4] / "beholder_hive_02_cache" / "centipede"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_hygiene_no_local_paths(payload_text: str) -> None:
    forbidden = [
        r"(?<![A-Za-z0-9_])[A-Za-z]:\\",
        r"(?<![A-Za-z0-9_])[A-Za-z]:/",
        r"Users[/\\]patri",
        r"(^|[\s\"'])/home/",
    ]
    for pat in forbidden:
        m = re.search(pat, payload_text)
        assert m is None, f"Hygiene violation: forbidden local path pattern {pat!r} matched {m.group(0)!r}"


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Strict Train-Only Pass-Specific 64 B Codec & Verified Target Builder
# ---------------------------------------------------------------------------


@dataclass
class PassCodecLayer:
    visit_slice: slice
    mean: np.ndarray        # (D_hidden,)
    basis: np.ndarray       # (D_hidden, d_patch), orthonormal columns
    comp_sd: np.ndarray     # (d_patch,)
    rel_scale: float        # authentic cross-pass RMS ratio
    explained_var: float    # fraction of centered train_fit variance captured


def fit_pass_specific_64b_codec(
    h_train_fit: np.ndarray,
    pass_slices: list[slice],
    *,
    d_patch: int = D_PATCH,
    readout_dir: np.ndarray | None = None,
    train_margins: np.ndarray | None = None,
    seed: int = 2026,
) -> list[PassCodecLayer]:
    """Fit pass-specific 64 B (d_patch=32 fp16) readout-augmented SVD strictly on train_fit."""
    codecs: list[PassCodecLayer] = []
    pass0_rms = float(np.sqrt(np.mean(h_train_fit[:, pass_slices[0], :].astype(np.float64) ** 2) + 1e-8))

    for si, sl in enumerate(pass_slices):
        x = h_train_fit[:, sl, :].reshape(-1, h_train_fit.shape[-1]).astype(np.float64)
        p_rms = float(np.sqrt(np.mean(x**2) + 1e-8))
        rel_scale = p_rms / max(pass0_rms, 1e-6)
        mu = x.mean(axis=0)
        xc = x - mu
        tot_var = float(np.sum(xc**2)) + 1e-12

        if readout_dir is not None:
            w0 = readout_dir.astype(np.float64).copy()
            w0 /= float(np.linalg.norm(w0)) + 1e-12
        elif train_margins is not None:
            ym = train_margins[:, sl].reshape(-1).astype(np.float64)
            ym_c = ym - ym.mean()
            k_r = min(64, xc.shape[0] - 1, xc.shape[1] - 1)
            u_r, s_r, vt_r = randomized_svd(xc, n_components=k_r, n_iter=3, random_state=seed + si)
            coef_z = (s_r / (s_r**2 + 10.0)) * (u_r.T @ ym_c)
            w0 = vt_r.T @ coef_z
            w0 /= float(np.linalg.norm(w0)) + 1e-12
        else:
            w0 = None

        if w0 is not None:
            xc_orth = xc - (xc @ w0)[:, None] * w0[None, :]
            _, _, vt = randomized_svd(xc_orth, n_components=d_patch - 1, n_iter=4, random_state=seed + si)
            b_mat = np.vstack([w0[None, :], vt])
            q_mat = np.zeros_like(b_mat)
            for i in range(d_patch):
                v = b_mat[i].copy()
                for j in range(i):
                    v -= float(np.dot(v, q_mat[j])) * q_mat[j]
                q_mat[i] = v / (float(np.linalg.norm(v)) + 1e-12)
            w_basis = q_mat.T
        else:
            _, _, vt = randomized_svd(xc, n_components=d_patch, n_iter=4, random_state=seed + si)
            w_basis = vt.T

        z_raw = xc @ w_basis
        ev = float(np.sum(z_raw**2) / tot_var)
        comp_sd = z_raw.std(axis=0) + 1e-5
        codecs.append(
            PassCodecLayer(
                visit_slice=sl,
                mean=mu,
                basis=w_basis,
                comp_sd=comp_sd,
                rel_scale=rel_scale,
                explained_var=ev,
            )
        )
    return codecs


def encode_64b_patches(h_6: np.ndarray, codecs: list[PassCodecLayer]) -> np.ndarray:
    """Project real hidden activations into exact 64 B (32 x float16) compressed patches."""
    n, t, _ = h_6.shape
    dp = codecs[0].basis.shape[1]
    z = np.zeros((n, t, dp), dtype=np.float32)
    for c in codecs:
        proj = ((h_6[:, c.visit_slice, :].astype(np.float64) - c.mean) @ c.basis) / c.comp_sd[None, None, :]
        proj = proj * c.rel_scale
        # Exact float16 wire quantization (32 * 2 B = 64 B per visit)
        z[:, c.visit_slice, :] = proj.astype(np.float16).astype(np.float32)
    return z


def unwhiten_scales(codecs: list[PassCodecLayer], t_visits: int = T_VISITS) -> np.ndarray:
    """Return (T, d_patch) scaling factors mapping whitened patch coords to ambient SVD scale."""
    dp = codecs[0].basis.shape[1]
    s = np.ones((t_visits, dp), dtype=np.float64)
    for c in codecs:
        s[c.visit_slice, :] = c.comp_sd[None, :] / max(c.rel_scale, 1e-6)
    return s


def verify_quad_invariants(npz_data: Any, *, has_flip_rewrite_flags: bool) -> None:
    """Verify exact 4-play counterfactual quad pairing (0=orig, 1=flip, 2=rewrite, 3=flip_rewrite)."""
    ridx = npz_data["root_idx"]
    vidx = npz_data["variant_idx"]
    gt = npz_data["gt_label"]
    n = len(ridx)
    assert n % 4 == 0, f"Expected 4-play quads, got N={n}"
    partner = np.arange(n) ^ 1
    assert np.all(ridx == ridx[partner]), "Flip partner must share identical root_idx"
    assert np.all(gt != gt[partner]), "Flip partner must invert gt_label"
    assert np.all(vidx.reshape(-1, 4) == np.array([0, 1, 2, 3])), "Expected variant order [0, 1, 2, 3]"
    if has_flip_rewrite_flags:
        is_f = npz_data["is_flip"]
        is_r = npz_data["is_rewrite"]
        assert np.all(is_f != is_f[partner]), "Flip partner must invert is_flip"
        assert np.all(is_r == is_r[partner]), "Flip partner must preserve is_rewrite"


def make_blc_labels(
    margins: np.ndarray,
    gt_label: np.ndarray,
    p0_exit_v: int,
    p1_exit_v: int,
    tau_margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build externally verified 5-class BLC transition labels and terminal correctness indicator."""
    s = np.where(gt_label[:, None] == 1, margins, -margins).astype(np.float64)
    y = np.full(len(gt_label), BLC_CLASS_TO_IDX["UNKNOWN"], dtype=np.int64)
    p0_ok = s[:, p0_exit_v] > tau_margin
    p0_bad = s[:, p0_exit_v] < -tau_margin
    p1_ok = s[:, p1_exit_v] > tau_margin
    p1_bad = s[:, p1_exit_v] < -tau_margin
    y[p0_bad & p1_ok] = BLC_CLASS_TO_IDX["RESOLVE"]
    y[p0_ok & p1_ok] = BLC_CLASS_TO_IDX["PRESERVE_VALID"]
    y[p0_bad & p1_bad] = BLC_CLASS_TO_IDX["REINFORCE_WRONG"]
    y[p0_ok & p1_bad] = BLC_CLASS_TO_IDX["REGRESS"]
    term_ok = (s[:, p1_exit_v] > 0.0).astype(np.int64)
    return y, term_ok


def build_split_bundle(
    name: str,
    h_6: np.ndarray,
    patches: np.ndarray,
    margins: np.ndarray,
    neg_ent: np.ndarray,
    p_top1: np.ndarray,
    top12_margin: np.ndarray,
    gt_label: np.ndarray,
    root_idx: np.ndarray,
    pass_idx_vec: list[int],
    p0_exit_v: int,
    p1_exit_v: int,
    tau_margin: float,
    dm_scale: float,
) -> dict[str, Any]:
    n = len(gt_label)
    y_blc, term_ok = make_blc_labels(margins, gt_label, p0_exit_v, p1_exit_v, tau_margin)
    partner = np.arange(n) ^ 1
    dm_raw = (margins[partner, p1_exit_v] - margins[:, p1_exit_v]).astype(np.float64)
    dm_norm = (dm_raw / dm_scale).astype(np.float32)
    dm_sign = (dm_raw >= 0.0).astype(np.float32)
    in_support = (y_blc != BLC_CLASS_TO_IDX["UNKNOWN"]).astype(np.float32)

    pi = np.broadcast_to(np.asarray(pass_idx_vec, dtype=np.int64)[None, :], (n, T_VISITS)).copy()
    di = np.zeros((n, T_VISITS), dtype=np.int64)
    vi = np.broadcast_to(np.arange(T_VISITS, dtype=np.int64)[None, :], (n, T_VISITS)).copy()

    mask_eval = np.zeros((n, T_VISITS), dtype=bool)
    for mp in MASK_EVAL_POSITIONS:
        mask_eval[:, mp] = True
    mask_ns = np.zeros((n, T_VISITS), dtype=bool)
    mask_ns[:, T_VISITS - 1] = True

    uniq_roots = sorted(int(r) for r in np.unique(root_idx))
    root_ids = [f"{name}_root_{r:04d}" for r in uniq_roots]
    return {
        "split_name": name,
        "n_plays": int(n),
        "n_roots": int(len(uniq_roots)),
        "root_ids": root_ids,
        "root_idx": root_idx.astype(np.int64),
        "h_6": h_6,  # float16 native activations (used ONLY by CTRL_cheap_spectral_* on raw H_6)
        "patches": patches.astype(np.float32),  # exact 64 B fp16-quantized patches
        "pass_idx": pi,
        "diff_step_t": di,
        "visit_idx": vi,
        "mask_eval": mask_eval,
        "mask_ns": mask_ns,
        "margins": margins.astype(np.float64),
        "neg_ent": neg_ent.astype(np.float64),
        "p_top1": p_top1.astype(np.float64),
        "top12_margin": top12_margin.astype(np.float64),
        "gt_label": gt_label.astype(np.int64),
        "blc_class": y_blc,
        "term_ok": term_ok,
        "dm_raw": dm_raw,
        "dm_norm": dm_norm,
        "dm_sign": dm_sign,
        "in_support": in_support,
        "dm_scale": float(dm_scale),
        "p0_exit_v": int(p0_exit_v),
        "p1_exit_v": int(p1_exit_v),
        "class_counts": {BLC_CLASSES[c]: int((y_blc == c).sum()) for c in range(len(BLC_CLASSES))},
    }


def load_real_cohort(
    cohort_name: str,
    cache_dir: Path,
    *,
    train_fit_roots: int,
) -> dict[str, Any]:
    """Load real verified Centipede NPZs, split train strictly into train_fit + train_cal, fit 64B codec."""
    if cohort_name == "nb43":
        files = {
            "train": cache_dir / "nb43" / "nb43_full_train_dev_train.npz",
            "dev": cache_dir / "nb43" / "nb43_full_train_dev_dev.npz",
            "confirm": cache_dir / "nb43" / "nb43_full_confirm_confirm.npz",
            "readout": cache_dir / "nb43" / "frozen_readout_weights.npz",
        }
        pass_slices = [slice(0, 3), slice(3, 6)]
        pass_idx_vec = [0, 0, 0, 1, 1, 1]
        p0_exit_v, p1_exit_v = 2, 5
        has_flags = True
        arch_desc = "Nanbeige4.3-3B (2-pass recurrent, 3072d, 6 visits)"
    elif cohort_name == "inky":
        files = {
            "train": cache_dir / "inky_ndif" / "inky_ndif_full_train.npz",
            "dev": cache_dir / "inky_ndif" / "inky_ndif_full_dev.npz",
            "confirm": cache_dir / "inky_ndif" / "inky_ndif_full_confirm.npz",
        }
        pass_slices = [slice(0, 2), slice(2, 4), slice(4, 6)]
        pass_idx_vec = [0, 0, 1, 1, 2, 2]
        p0_exit_v, p1_exit_v = 1, 5
        has_flags = False
        arch_desc = "Inkling-2-Mini NDIF (3-pass recurrent, 2304d, 6 visits)"
    else:
        raise ValueError(f"Unknown cohort: {cohort_name}")

    sha256_manifest = {
        k: {"relative_file": str(p.relative_to(cache_dir)).replace("\\", "/"), "sha256": _sha256_file(p)}
        for k, p in files.items()
    }

    tr_npz = np.load(files["train"])
    dv_npz = np.load(files["dev"])
    cf_npz = np.load(files["confirm"])
    verify_quad_invariants(tr_npz, has_flip_rewrite_flags=has_flags)
    verify_quad_invariants(dv_npz, has_flip_rewrite_flags=has_flags)
    verify_quad_invariants(cf_npz, has_flip_rewrite_flags=has_flags)

    # Disjoint root split inside train: [0 : train_fit_roots) for fit, [train_fit_roots : end) for cal
    fit_n = train_fit_roots * 4
    total_tr = len(tr_npz["gt_label"])
    assert 0 < fit_n < total_tr, f"Invalid train_fit_roots={train_fit_roots} for N={total_tr}"
    assert set(tr_npz["root_idx"][:fit_n]).isdisjoint(set(tr_npz["root_idx"][fit_n:]))

    # Fit 64 B pass-specific codec strictly on train_fit
    if cohort_name == "nb43":
        rw = np.load(files["readout"])
        w_ro = (rw["lm_head_tf"][0] - rw["lm_head_tf"][1]).astype(np.float64)
        codecs = fit_pass_specific_64b_codec(
            tr_npz["H_6"][:fit_n], pass_slices, d_patch=D_PATCH, readout_dir=w_ro, seed=2026
        )
    else:
        codecs = fit_pass_specific_64b_codec(
            tr_npz["H_6"][:fit_n],
            pass_slices,
            d_patch=D_PATCH,
            train_margins=tr_npz["margins"][:fit_n],
            seed=2026,
        )

    # Lock tau_margin and dm_scale strictly on train_fit
    s_fit = np.where(
        tr_npz["gt_label"][:fit_n, None] == 1,
        tr_npz["margins"][:fit_n],
        -tr_npz["margins"][:fit_n],
    ).astype(np.float64)
    tau_margin = float(np.quantile(np.minimum(np.abs(s_fit[:, p0_exit_v]), np.abs(s_fit[:, p1_exit_v])), 0.10))
    p_fit = np.arange(fit_n) ^ 1
    dm_fit = (tr_npz["margins"][:fit_n][p_fit, p1_exit_v] - tr_npz["margins"][:fit_n, p1_exit_v]).astype(np.float64)
    dm_scale = float(np.std(dm_fit)) + 1e-6

    z_tr_fit = encode_64b_patches(tr_npz["H_6"][:fit_n], codecs)
    z_tr_cal = encode_64b_patches(tr_npz["H_6"][fit_n:], codecs)
    z_dev = encode_64b_patches(dv_npz["H_6"], codecs)
    z_cf = encode_64b_patches(cf_npz["H_6"], codecs)
    uw = unwhiten_scales(codecs, T_VISITS)

    b_fit = build_split_bundle(
        f"{cohort_name}_train_fit",
        tr_npz["H_6"][:fit_n],
        z_tr_fit,
        tr_npz["margins"][:fit_n],
        tr_npz["neg_ent"][:fit_n],
        tr_npz["p_top1"][:fit_n],
        tr_npz["top12_margin"][:fit_n],
        tr_npz["gt_label"][:fit_n],
        tr_npz["root_idx"][:fit_n],
        pass_idx_vec,
        p0_exit_v,
        p1_exit_v,
        tau_margin,
        dm_scale,
    )
    b_cal = build_split_bundle(
        f"{cohort_name}_train_cal",
        tr_npz["H_6"][fit_n:],
        z_tr_cal,
        tr_npz["margins"][fit_n:],
        tr_npz["neg_ent"][fit_n:],
        tr_npz["p_top1"][fit_n:],
        tr_npz["top12_margin"][fit_n:],
        tr_npz["gt_label"][fit_n:],
        tr_npz["root_idx"][fit_n:],
        pass_idx_vec,
        p0_exit_v,
        p1_exit_v,
        tau_margin,
        dm_scale,
    )
    b_dev = build_split_bundle(
        f"{cohort_name}_dev",
        dv_npz["H_6"],
        z_dev,
        dv_npz["margins"],
        dv_npz["neg_ent"],
        dv_npz["p_top1"],
        dv_npz["top12_margin"],
        dv_npz["gt_label"],
        dv_npz["root_idx"],
        pass_idx_vec,
        p0_exit_v,
        p1_exit_v,
        tau_margin,
        dm_scale,
    )
    b_cf = build_split_bundle(
        f"{cohort_name}_holdout",
        cf_npz["H_6"],
        z_cf,
        cf_npz["margins"],
        cf_npz["neg_ent"],
        cf_npz["p_top1"],
        cf_npz["top12_margin"],
        cf_npz["gt_label"],
        cf_npz["root_idx"],
        pass_idx_vec,
        p0_exit_v,
        p1_exit_v,
        tau_margin,
        dm_scale,
    )

    hidden_dim = int(tr_npz["H_6"].shape[-1])
    codec_meta = {
        "d_hidden": hidden_dim,
        "d_patch": D_PATCH,
        "wire_bytes_per_visit": D_PATCH * 2,
        "wire_bytes_per_window": D_PATCH * 2 * T_VISITS,
        "compression_ratio": round(float((hidden_dim * 2) / (D_PATCH * 2)), 2),
        "fit_split": "train_fit_only",
        "readout_axis_source": (
            "frozen_base_lm_head_tf_diff" if cohort_name == "nb43" else "train_fit_only_ridge_margin_dir"
        ),
        "per_pass_explained_variance": [round(float(c.explained_var), 6) for c in codecs],
        "per_pass_rel_rms_scale": [round(float(c.rel_scale), 6) for c in codecs],
        "mean_explained_variance": round(float(np.mean([c.explained_var for c in codecs])), 6),
    }

    return {
        "cohort_name": cohort_name,
        "arch_description": arch_desc,
        "pass_idx_vec": pass_idx_vec,
        "p0_exit_v": p0_exit_v,
        "p1_exit_v": p1_exit_v,
        "tau_margin_locked_on_train_fit": tau_margin,
        "dm_scale_locked_on_train_fit": dm_scale,
        "unwhiten_scales": uw,
        "codec_meta": codec_meta,
        "npz_sha256_manifest": sha256_manifest,
        "train_fit": b_fit,
        "train_cal": b_cal,
        "dev": b_dev,
        "holdout": b_cf,
    }


# ---------------------------------------------------------------------------
# Baseline Neural Models: CTRL_sae_static & CTRL_bae_fwd_only
# ---------------------------------------------------------------------------


class StaticSAEBaseline(nn.Module):
    """Static single-visit TopK-16 Sparse Autoencoder + linear pooled probes."""

    def __init__(self, d_patch: int = D_PATCH, d_sae: int = 128, num_classes: int = 5) -> None:
        super().__init__()
        self.enc = nn.Linear(d_patch, d_sae)
        self.dec = nn.Linear(d_sae, d_patch)
        self.head_blc = nn.Linear(2 * d_sae, num_classes)
        self.head_int = nn.Linear(2 * d_sae, 4)

    def forward(
        self,
        patches: torch.Tensor,
        pass_idx: torch.Tensor,
        diff_step_t: torch.Tensor,
        visit_idx: torch.Tensor,
        mask_flags: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = patches.shape
        if mask_flags is None:
            mask_flags = torch.zeros((bsz, seq_len), dtype=torch.bool, device=patches.device)
        obs = (~mask_flags).float().unsqueeze(-1)
        x_vis = patches * obs
        win_rms = torch.sqrt(
            (x_vis.pow(2).sum(dim=(1, 2), keepdim=True))
            / (obs.sum(dim=(1, 2), keepdim=True) * patches.shape[-1] + 1e-6)
            + 1e-6
        )
        x_std = x_vis / win_rms

        z = F.relu(self.enc(x_std))
        topk_vals, topk_idx = torch.topk(z, k=16, dim=-1)
        z_sparse = torch.zeros_like(z).scatter_(-1, topk_idx, topk_vals)
        recon_cal = self.dec(z_sparse)

        mean_z = (z_sparse * obs).sum(dim=1) / obs.sum(dim=1).clamp(min=1.0)
        last_z = z_sparse[:, -1, :]
        feat = torch.cat([mean_z, last_z], dim=-1)

        mean_patch_cal = self.dec(mean_z).unsqueeze(1).expand_as(recon_cal)
        masked_pred_cal = torch.where(mask_flags.unsqueeze(-1), mean_patch_cal, recon_cal)
        next_delta_pred = mean_patch_cal
        blc_logits = self.head_blc(feat)
        int_raw = self.head_int(feat)
        return {
            "masked_patch_pred": masked_pred_cal * win_rms,
            "masked_patch_pred_cal": masked_pred_cal,
            "recon_cal": recon_cal,
            "x_std": x_std,
            "z_sparse": z_sparse,
            "next_state_delta_pred": next_delta_pred,
            "blc_logits": blc_logits,
            "intervention_margin_pred": int_raw[:, 0],
            "intervention_sign_logit": int_raw[:, 1],
            "confidence_logit": int_raw[:, 2],
            "support_logit": int_raw[:, 3],
            "group_rms": win_rms.squeeze(-1).expand(bsz, seq_len),
        }


class ForwardOnlyBAEBaseline(nn.Module):
    """Forward-only (strictly causal unidirectional) 2-layer GRU trajectory encoder."""

    def __init__(self, d_patch: int = D_PATCH, d_hid: int = 64, num_classes: int = 5) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_patch + 2, d_hid)
        self.gru = nn.GRU(d_hid, d_hid, num_layers=2, batch_first=True, bidirectional=False)
        self.head_masked = nn.Linear(d_hid, d_patch)
        self.head_next = nn.Linear(d_hid, d_patch)
        self.head_blc = nn.Sequential(nn.Linear(2 * d_hid, d_hid), nn.SiLU(), nn.Linear(d_hid, num_classes))
        self.head_int = nn.Sequential(nn.Linear(2 * d_hid, d_hid), nn.SiLU(), nn.Linear(d_hid, 4))

    def forward(
        self,
        patches: torch.Tensor,
        pass_idx: torch.Tensor,
        diff_step_t: torch.Tensor,
        visit_idx: torch.Tensor,
        mask_flags: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = patches.shape
        if mask_flags is None:
            mask_flags = torch.zeros((bsz, seq_len), dtype=torch.bool, device=patches.device)
        obs = (~mask_flags).float()
        x_vis = patches * obs.unsqueeze(-1)
        tok_rms = torch.sqrt(x_vis.pow(2).mean(dim=-1) + 1e-6)
        same_cell = pass_idx.unsqueeze(2) == pass_idx.unsqueeze(1)
        cell_vis = same_cell.float() * obs.unsqueeze(1)
        win_rms = (tok_rms * obs).sum(dim=-1, keepdim=True) / obs.sum(dim=-1, keepdim=True).clamp(min=1.0)
        group_rms = torch.where(
            cell_vis.sum(dim=-1) > 0.5,
            (cell_vis * tok_rms.unsqueeze(1)).sum(dim=-1) / cell_vis.sum(dim=-1).clamp(min=1.0),
            win_rms.expand_as(tok_rms),
        ).clamp(min=1e-4)
        x_norm = x_vis / group_rms.unsqueeze(-1)

        inp = torch.cat(
            [x_norm, (pass_idx.float() / 4.0).unsqueeze(-1), (visit_idx.float() / 6.0).unsqueeze(-1)],
            dim=-1,
        )
        h_in = F.silu(self.in_proj(inp))
        h_seq, _ = self.gru(h_in)
        h_prev = F.pad(h_seq[:, :-1, :], (0, 0, 1, 0))
        masked_cal = self.head_masked(h_prev)
        next_delta = self.head_next(h_seq)
        pooled = torch.cat([h_seq.mean(dim=1), h_seq[:, -1, :]], dim=-1)
        blc_logits = self.head_blc(pooled)
        int_raw = self.head_int(pooled)
        return {
            "masked_patch_pred": masked_cal * group_rms.unsqueeze(-1),
            "masked_patch_pred_cal": masked_cal,
            "next_state_delta_pred": next_delta,
            "blc_logits": blc_logits,
            "intervention_margin_pred": int_raw[:, 0],
            "intervention_sign_logit": int_raw[:, 1],
            "confidence_logit": int_raw[:, 2],
            "support_logit": int_raw[:, 3],
            "group_rms": group_rms,
            "x_norm": x_norm,
        }


# ---------------------------------------------------------------------------
# Cheap Statistical Controls (Pure NumPy Fast Inference — arXiv:2612.32780)
# ---------------------------------------------------------------------------


def _solve_ridge(x: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    x_mean = x.mean(axis=0, keepdims=True)
    y_mean = y.mean(axis=0, keepdims=True)
    xc = x - x_mean
    yc = y - y_mean
    d = xc.shape[1]
    w = np.linalg.solve(xc.T @ xc + alpha * np.eye(d), xc.T @ yc)
    b = y_mean - x_mean @ w
    return w, b


def _fit_logreg_multiclass(x: np.ndarray, y: np.ndarray, *, c_reg: float, seed: int, num_classes: int = 5) -> tuple[np.ndarray, np.ndarray]:
    clf = LogisticRegression(C=c_reg, max_iter=600, random_state=seed)
    clf.fit(x, y)
    d = x.shape[1]
    w = np.zeros((num_classes, d), dtype=np.float64)
    b = np.full((num_classes,), -12.0, dtype=np.float64)
    for ci, cls_id in enumerate(clf.classes_):
        w[int(cls_id)] = clf.coef_[ci]
        b[int(cls_id)] = clf.intercept_[ci]
    return w, b


def _fit_logreg_binary(x: np.ndarray, y: np.ndarray, *, c_reg: float, seed: int) -> tuple[np.ndarray, float]:
    uniq = np.unique(y)
    d = x.shape[1]
    if len(uniq) < 2:
        return np.zeros((d,), dtype=np.float64), float(8.0 if uniq[0] == 1 else -8.0)
    clf = LogisticRegression(C=c_reg, max_iter=600, random_state=seed)
    clf.fit(x, y)
    return clf.coef_[0].astype(np.float64), float(clf.intercept_[0])


def _extract_spectral_hidden_features(h_6: np.ndarray) -> np.ndarray:
    """Permutation-invariant spectral/norm/kurtosis/cosine stats strictly from hidden states (0 logit access)."""
    x = h_6.astype(np.float64)
    rms = np.sqrt(np.mean(x**2, axis=-1) + 1e-8)  # (N, 6)
    u = x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)
    cos_adj = np.sum(u[:, 1:] * u[:, :-1], axis=-1)  # (N, 5)
    cos_cross = np.sum(u[:, :3] * u[:, 3:], axis=-1)  # (N, 3)
    delta = x[:, 1:] - x[:, :-1]
    d_rms = np.sqrt(np.mean(delta**2, axis=-1) + 1e-8)  # (N, 5)
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True) + 1e-6
    kurt = np.clip(np.mean(((x - mu) / sd) ** 4, axis=-1) - 3.0, -5.0, 30.0)  # (N, 6)
    xn = x / (rms.mean(axis=-1, keepdims=True)[:, :, None] + 1e-8)
    g_mat = np.einsum("ntd,nsd->nts", xn, xn)
    eig = np.maximum(np.linalg.eigvalsh(g_mat)[:, ::-1], 0.0)
    ev = eig / (eig.sum(axis=-1, keepdims=True) + 1e-8)  # (N, 6)
    spec_ent = -np.sum(ev * np.log(ev + 1e-12), axis=-1, keepdims=True)  # (N, 1)
    part_ratio = 1.0 / (np.sum(ev**2, axis=-1, keepdims=True) + 1e-8)  # (N, 1)
    norm_ratio = np.clip(rms[:, -1:] / (rms[:, :1] + 1e-6), 0.0, 12.0)  # (N, 1)
    return np.concatenate([rms, cos_adj, cos_cross, d_rms, kurt, ev, spec_ent, part_ratio, norm_ratio], axis=-1)


class CheapTabularObserver:
    """Unified fast NumPy cheap baseline for spectral_hidden, spectral_with_margins, and output_confidence."""

    def __init__(self, mode: str, ridge_alpha: float = 10.0, c_reg: float = 0.5) -> None:
        self.mode = mode  # "spectral_hidden" | "spectral_with_margins" | "output_confidence"
        self.ridge_alpha = ridge_alpha
        self.c_reg = c_reg
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.w_blc_: np.ndarray | None = None
        self.b_blc_: np.ndarray | None = None
        self.w_tok_: np.ndarray | None = None
        self.b_tok_: float = 0.0
        self.w_sgn_: np.ndarray | None = None
        self.b_sgn_: float = 0.0
        self.w_dm_: np.ndarray | None = None
        self.b_dm_: np.ndarray | None = None
        self.patch_mean_: np.ndarray | None = None
        self.params: int = 0

    def _featurize_arrays(
        self,
        h_6: np.ndarray,
        margins: np.ndarray,
        neg_ent: np.ndarray,
        p_top1: np.ndarray,
        top12_margin: np.ndarray,
    ) -> np.ndarray:
        if self.mode == "spectral_hidden":
            return _extract_spectral_hidden_features(h_6)
        if self.mode == "spectral_with_margins":
            sh = _extract_spectral_hidden_features(h_6)
            mg = np.concatenate([margins, np.abs(margins), neg_ent, p_top1, top12_margin], axis=-1)
            return np.concatenate([sh, mg], axis=-1)
        if self.mode == "output_confidence":
            m5 = margins[:, -1]
            return np.stack(
                [m5, np.abs(m5), p_top1[:, -1], neg_ent[:, -1], top12_margin[:, -1], p_top1[:, -1] ** 2],
                axis=-1,
            )
        raise ValueError(f"Unknown mode: {self.mode}")

    def fit(self, bundle: dict[str, Any], seed: int) -> None:
        f = self._featurize_arrays(
            bundle["h_6"], bundle["margins"], bundle["neg_ent"], bundle["p_top1"], bundle["top12_margin"]
        )
        self.mu_ = f.mean(axis=0, keepdims=True)
        self.sd_ = f.std(axis=0, keepdims=True) + 1e-5
        z = (f - self.mu_) / self.sd_
        self.w_blc_, self.b_blc_ = _fit_logreg_multiclass(z, bundle["blc_class"], c_reg=self.c_reg, seed=seed)
        self.w_tok_, self.b_tok_ = _fit_logreg_binary(z, bundle["term_ok"], c_reg=self.c_reg, seed=seed)
        self.w_sgn_, self.b_sgn_ = _fit_logreg_binary(z, bundle["dm_sign"].astype(np.int64), c_reg=self.c_reg, seed=seed)
        self.w_dm_, self.b_dm_ = _solve_ridge(z, bundle["dm_norm"][:, None], alpha=self.ridge_alpha)
        self.patch_mean_ = bundle["patches"].mean(axis=0, keepdims=True).astype(np.float32)  # (1, 6, 32)
        self.params = int(
            self.mu_.size
            + self.sd_.size
            + self.w_blc_.size
            + self.b_blc_.size
            + self.w_tok_.size
            + 1
            + self.w_sgn_.size
            + 1
            + self.w_dm_.size
            + self.b_dm_.size
        )

    def predict_arrays(
        self,
        h_6: np.ndarray,
        patches: np.ndarray,
        margins: np.ndarray,
        neg_ent: np.ndarray,
        p_top1: np.ndarray,
        top12_margin: np.ndarray,
    ) -> dict[str, np.ndarray]:
        assert self.mu_ is not None and self.sd_ is not None
        assert self.w_blc_ is not None and self.b_blc_ is not None
        assert self.w_tok_ is not None and self.w_sgn_ is not None
        assert self.w_dm_ is not None and self.b_dm_ is not None and self.patch_mean_ is not None

        f = self._featurize_arrays(h_6, margins, neg_ent, p_top1, top12_margin)
        z = (f - self.mu_) / self.sd_
        blc_logits = (z @ self.w_blc_.T + self.b_blc_[None, :]).astype(np.float32)
        tok_logit = (z @ self.w_tok_ + self.b_tok_).astype(np.float32)
        sgn_logit = (z @ self.w_sgn_ + self.b_sgn_).astype(np.float32)
        dm_pred = (z @ self.w_dm_ + self.b_dm_).reshape(-1).astype(np.float32)

        # Scalar statistical controls lack coordinate decoders -> train mean patch baseline
        mp_pred = np.broadcast_to(self.patch_mean_, patches.shape).copy()
        ns_pred = np.broadcast_to(self.patch_mean_[:, -1, :], (patches.shape[0], patches.shape[2])).copy()
        return {
            "blc_logits": blc_logits,
            "confidence_logit": tok_logit,
            "intervention_sign_logit": sgn_logit,
            "intervention_margin_pred": dm_pred,
            "masked_patch_pred": mp_pred,
            "next_visit_pred": ns_pred,
        }

    def predict_bundle(self, bundle: dict[str, Any], *, measure_latency: bool = False) -> tuple[dict[str, np.ndarray], list[float]]:
        pred = self.predict_arrays(
            bundle["h_6"], bundle["patches"], bundle["margins"], bundle["neg_ent"], bundle["p_top1"], bundle["top12_margin"]
        )
        if not measure_latency:
            return pred, []
        n_roots = bundle["n_roots"]
        # Measure single-root (4-play quad) CPU latency on 16 stratified roots (consistent with neural timing!)
        sample_roots = np.linspace(0, n_roots - 1, min(16, n_roots), dtype=int).tolist()
        measured: list[float] = []
        repeats = 5 if self.mode != "output_confidence" else 40
        for r in sample_roots:
            sl = slice(r * 4, (r + 1) * 4)
            h_r = bundle["h_6"][sl]
            p_r = bundle["patches"][sl]
            m_r = bundle["margins"][sl]
            ne_r = bundle["neg_ent"][sl]
            pt_r = bundle["p_top1"][sl]
            t12_r = bundle["top12_margin"][sl]
            t0 = time.perf_counter()
            for _ in range(repeats):
                _ = self.predict_arrays(h_r, p_r, m_r, ne_r, pt_r, t12_r)
            measured.append(((time.perf_counter() - t0) * 1000.0) / repeats)
        per_root_ms = [measured[r % len(measured)] for r in range(n_roots)]
        return pred, per_root_ms


class CheapPCARidgeBaseline:
    """Cheap PCA + Ridge/Logistic linear baseline strictly on 64 B compressed trajectory (0 logit access)."""

    def __init__(self, n_components: int = 16, ridge_alpha: float = 20.0, c_reg: float = 0.3) -> None:
        self.n_components = n_components
        self.ridge_alpha = ridge_alpha
        self.c_reg = c_reg
        self.mean_: np.ndarray | None = None
        self.comp_: np.ndarray | None = None
        self.f_mu_: np.ndarray | None = None
        self.f_sd_: np.ndarray | None = None
        self.w_blc_: np.ndarray | None = None
        self.b_blc_: np.ndarray | None = None
        self.w_tok_: np.ndarray | None = None
        self.b_tok_: float = 0.0
        self.w_sgn_: np.ndarray | None = None
        self.b_sgn_: float = 0.0
        self.w_dm_: np.ndarray | None = None
        self.b_dm_: np.ndarray | None = None
        self.w_ns_: np.ndarray | None = None
        self.b_ns_: np.ndarray | None = None
        self.w_mp_: np.ndarray | None = None
        self.b_mp_: np.ndarray | None = None
        self.params: int = 0

    def _featurize(self, patches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.mean_ is not None and self.comp_ is not None
        x = patches.astype(np.float64)
        z = (x - self.mean_[None, None, :]) @ self.comp_.T  # (N, 6, K)
        feats = np.concatenate(
            [z.reshape(len(x), -1), z[:, -1, :] - z[:, 2, :], z[:, 2, :] - z[:, 0, :]], axis=-1
        )
        return feats, z

    def fit(self, bundle: dict[str, Any], seed: int) -> None:
        x = bundle["patches"].astype(np.float64)
        flat = x.reshape(-1, x.shape[-1])
        self.mean_ = flat.mean(axis=0)
        _, _, vt = np.linalg.svd(flat - self.mean_, full_matrices=False)
        self.comp_ = vt[: self.n_components]

        feats, z = self._featurize(x)
        self.f_mu_ = feats.mean(axis=0, keepdims=True)
        self.f_sd_ = feats.std(axis=0, keepdims=True) + 1e-5
        fs = (feats - self.f_mu_) / self.f_sd_

        self.w_blc_, self.b_blc_ = _fit_logreg_multiclass(fs, bundle["blc_class"], c_reg=self.c_reg, seed=seed)
        self.w_tok_, self.b_tok_ = _fit_logreg_binary(fs, bundle["term_ok"], c_reg=self.c_reg, seed=seed)
        self.w_sgn_, self.b_sgn_ = _fit_logreg_binary(fs, bundle["dm_sign"].astype(np.int64), c_reg=self.c_reg, seed=seed)
        self.w_dm_, self.b_dm_ = _solve_ridge(fs, bundle["dm_norm"][:, None], alpha=self.ridge_alpha)

        # Leak-free next-visit predictor: v0..v4 PCA features -> v5 patch
        x_pref = z[:, :5, :].reshape(len(x), -1)
        self.w_ns_, self.b_ns_ = _solve_ridge(x_pref, x[:, 5, :], alpha=self.ridge_alpha)

        # Leak-free masked-visit predictor: visible visits {0,2,3,5} PCA features -> masked visits {1,4}
        vis_idx = [v for v in range(T_VISITS) if v not in MASK_EVAL_POSITIONS]
        x_vis = z[:, vis_idx, :].reshape(len(x), -1)
        y_mp = x[:, list(MASK_EVAL_POSITIONS), :].reshape(len(x), -1)
        self.w_mp_, self.b_mp_ = _solve_ridge(x_vis, y_mp, alpha=self.ridge_alpha)

        self.params = int(
            self.mean_.size
            + self.comp_.size
            + self.f_mu_.size
            + self.f_sd_.size
            + self.w_blc_.size
            + self.b_blc_.size
            + self.w_tok_.size
            + 1
            + self.w_sgn_.size
            + 1
            + self.w_dm_.size
            + self.b_dm_.size
            + self.w_ns_.size
            + self.b_ns_.size
            + self.w_mp_.size
            + self.b_mp_.size
        )

    def predict_arrays(self, patches: np.ndarray) -> dict[str, np.ndarray]:
        assert self.mean_ is not None and self.comp_ is not None
        assert self.f_mu_ is not None and self.f_sd_ is not None
        assert self.w_blc_ is not None and self.b_blc_ is not None
        assert self.w_tok_ is not None and self.w_sgn_ is not None
        assert self.w_dm_ is not None and self.b_dm_ is not None
        assert self.w_ns_ is not None and self.b_ns_ is not None
        assert self.w_mp_ is not None and self.b_mp_ is not None

        x = patches.astype(np.float64)
        feats, z = self._featurize(x)
        fs = (feats - self.f_mu_) / self.f_sd_

        blc_logits = (fs @ self.w_blc_.T + self.b_blc_[None, :]).astype(np.float32)
        tok_logit = (fs @ self.w_tok_ + self.b_tok_).astype(np.float32)
        sgn_logit = (fs @ self.w_sgn_ + self.b_sgn_).astype(np.float32)
        dm_pred = (fs @ self.w_dm_ + self.b_dm_).reshape(-1).astype(np.float32)

        # Leak-free masked interior visits (1, 4) from visible visits {0, 2, 3, 5}
        vis_idx = [v for v in range(T_VISITS) if v not in MASK_EVAL_POSITIONS]
        x_vis = z[:, vis_idx, :].reshape(len(x), -1)
        mp_hat = (x_vis @ self.w_mp_ + self.b_mp_).reshape(len(x), len(MASK_EVAL_POSITIONS), -1)
        mp_pred = x.copy()
        for mi, mp in enumerate(MASK_EVAL_POSITIONS):
            mp_pred[:, mp, :] = mp_hat[:, mi, :]

        x_pref = z[:, :5, :].reshape(len(x), -1)
        ns_pred = (x_pref @ self.w_ns_ + self.b_ns_).astype(np.float32)
        return {
            "blc_logits": blc_logits,
            "confidence_logit": tok_logit,
            "intervention_sign_logit": sgn_logit,
            "intervention_margin_pred": dm_pred,
            "masked_patch_pred": mp_pred.astype(np.float32),
            "next_visit_pred": ns_pred,
        }

    def predict_bundle(self, bundle: dict[str, Any], *, measure_latency: bool = False) -> tuple[dict[str, np.ndarray], list[float]]:
        pred = self.predict_arrays(bundle["patches"])
        if not measure_latency:
            return pred, []
        n_roots = bundle["n_roots"]
        sample_roots = np.linspace(0, n_roots - 1, min(16, n_roots), dtype=int).tolist()
        measured: list[float] = []
        repeats = 20
        for r in sample_roots:
            p_r = bundle["patches"][r * 4 : (r + 1) * 4]
            t0 = time.perf_counter()
            for _ in range(repeats):
                _ = self.predict_arrays(p_r)
            measured.append(((time.perf_counter() - t0) * 1000.0) / repeats)
        per_root_ms = [measured[r % len(measured)] for r in range(n_roots)]
        return pred, per_root_ms


# ---------------------------------------------------------------------------
# Neural Training, Leak-Free train_cal Temperature Scaling & Evaluation
# ---------------------------------------------------------------------------


def train_neural_observer(
    model: nn.Module,
    bundle: dict[str, Any],
    *,
    seed: int,
    n_steps: int,
    batch_size: int,
    lr: float,
    is_sae: bool = False,
) -> nn.Module:
    """Train neural observer strictly on train_fit with mixed-mask single-pass updates."""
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
        if is_sae:
            for bi in range(bsz):
                mf[bi, int(rng.choice(MASK_EVAL_POSITIONS))] = True
            out = model(p_all[idx], pi_all[idx], di_all[idx], vi_all[idx], mask_flags=mf)
            vis_m = (~mf).float().unsqueeze(-1)
            loss_recon = ((out["recon_cal"] - out["x_std"]) ** 2 * vis_m).sum() / (vis_m.sum() * D_PATCH + 1e-6)
            loss_l1 = 1e-3 * out["z_sparse"].abs().mean()
            loss_blc = F.cross_entropy(out["blc_logits"], y_all[idx], label_smoothing=0.02)
            loss_dm = F.smooth_l1_loss(out["intervention_margin_pred"], dm_all[idx])
            loss_sgn = F.binary_cross_entropy_with_logits(out["intervention_sign_logit"], sgn_all[idx])
            loss_tok = F.binary_cross_entropy_with_logits(out["confidence_logit"], tok_all[idx])
            loss = loss_recon + loss_l1 + 1.5 * loss_blc + 1.5 * loss_dm + 1.0 * loss_sgn + 1.5 * loss_tok
        else:
            n_ns = max(1, bsz // 5)
            n_mp = max(1, bsz // 4)
            mf[:n_ns, T_VISITS - 1] = True
            for bi in range(n_ns, n_ns + n_mp):
                mf[bi, int(rng.choice(MASK_EVAL_POSITIONS))] = True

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
def neural_predict_bundle(
    model: nn.Module,
    bundle: dict[str, Any],
    *,
    shuffle_visits: bool = False,
    shuffle_seed: int = 999,
    measure_latency: bool = False,
) -> tuple[dict[str, np.ndarray], list[float]]:
    """Run neural observer strictly on CPU: full pass (BLC/int/term_ok), masked pass (MP), prefix pass (NS)."""
    model.eval()
    patches = torch.from_numpy(bundle["patches"])
    pass_idx = torch.from_numpy(bundle["pass_idx"]).long()
    diff_step_t = torch.from_numpy(bundle["diff_step_t"]).long()
    visit_idx = torch.from_numpy(bundle["visit_idx"]).long()
    mask_eval = torch.from_numpy(bundle["mask_eval"])
    mask_ns = torch.from_numpy(bundle["mask_ns"])
    n = patches.shape[0]
    use_cal = getattr(getattr(model, "cfg", None), "use_pass_calibration", True)

    if shuffle_visits:
        rng = np.random.default_rng(shuffle_seed)
        patches = patches.clone()
        pass_idx = pass_idx.clone()
        mask_eval = mask_eval.clone()
        for i in range(n):
            perm = torch.from_numpy(rng.permutation(T_VISITS)).long()
            patches[i] = patches[i, perm]
            pass_idx[i] = pass_idx[i, perm]
            mask_eval[i] = mask_eval[i, perm]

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
        # Warmup 1 root quad, then measure genuine single-root (4-play quad) CPU latency on 16 stratified roots
        _ = model(patches[0:4], pass_idx[0:4], diff_step_t[0:4], visit_idx[0:4], mask_flags=None)
        sample_roots = np.linspace(0, n_roots - 1, min(16, n_roots), dtype=int).tolist()
        measured: list[float] = []
        for r in sample_roots:
            sl = slice(r * 4, (r + 1) * 4)
            t0 = time.perf_counter()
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


@dataclass
class TempCalParams:
    temp_blc: float
    temp_tok: float
    bias_tok: float


def fit_temp_calibration(cal_pred: dict[str, np.ndarray], cal_bundle: dict[str, Any]) -> TempCalParams:
    """Fit leak-free BLC and terminal-correctness temperature scaling strictly on train_cal."""
    logits = cal_pred["blc_logits"].astype(np.float64)
    y_blc = cal_bundle["blc_class"]
    best_t_blc = 1.0
    best_nll = float("inf")
    for temp in np.linspace(0.4, 3.0, 53):
        sc = logits / temp
        sc -= sc.max(axis=-1, keepdims=True)
        ex = np.exp(sc)
        p = ex / ex.sum(axis=-1, keepdims=True)
        nll = -float(np.mean(np.log(np.clip(p[np.arange(len(y_blc)), y_blc], 1e-8, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t_blc = float(temp)

    tok_l = cal_pred["confidence_logit"].astype(np.float64)
    y_tok = cal_bundle["term_ok"].astype(np.float64)
    best_t_tok, best_b_tok = 1.0, 0.0
    best_bce = float("inf")
    for temp in np.linspace(0.4, 3.0, 27):
        for bias in np.linspace(-0.8, 0.8, 17):
            p = 1.0 / (1.0 + np.exp(-np.clip(tok_l / temp + bias, -20.0, 20.0)))
            bce = -float(np.mean(y_tok * np.log(np.clip(p, 1e-8, 1.0)) + (1.0 - y_tok) * np.log(np.clip(1.0 - p, 1e-8, 1.0))))
            if bce < best_bce:
                best_bce = bce
                best_t_tok = float(temp)
                best_b_tok = float(bias)
    return TempCalParams(temp_blc=best_t_blc, temp_tok=best_t_tok, bias_tok=best_b_tok)


def apply_temp_calibration(pred: dict[str, np.ndarray], cal: TempCalParams) -> dict[str, np.ndarray]:
    blc_l = pred["blc_logits"].astype(np.float64) / cal.temp_blc
    blc_l -= blc_l.max(axis=-1, keepdims=True)
    ex = np.exp(blc_l)
    blc_probs = ex / ex.sum(axis=-1, keepdims=True)

    p_tok = 1.0 / (1.0 + np.exp(-np.clip(pred["confidence_logit"].astype(np.float64) / cal.temp_tok + cal.bias_tok, -20.0, 20.0)))
    p_sgn = 1.0 / (1.0 + np.exp(-np.clip(pred["intervention_sign_logit"].astype(np.float64), -20.0, 20.0)))
    return {
        **pred,
        "blc_probs": blc_probs,
        "p_term_ok": p_tok,
        "p_dm_pos": p_sgn,
    }


# ---------------------------------------------------------------------------
# Exact Per-Root & Cohort Metrics Suite
# ---------------------------------------------------------------------------


def _r2_clipped(y_true: np.ndarray, y_pred: np.ndarray, ref_mean: np.ndarray | None = None) -> float:
    """Clipped R^2 computed strictly against example-level variance (per slot/channel mean)."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    mu = np.mean(y_true, axis=0, keepdims=True) if ref_mean is None else ref_mean
    ss_tot = float(np.sum((y_true - mu) ** 2))
    if ss_tot < 1e-10:
        return 0.0
    return float(np.clip(1.0 - ss_res / ss_tot, -1.0, 1.0))


def _macro_f1_present(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    classes = sorted(int(c) for c in np.unique(y_true))
    f1s: list[float] = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp) / denom if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def _selective_risk_table(term_ok: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Compute base-model error rate (1 - accuracy) among top-c% most confident plays + AURC."""
    n = len(term_ok)
    order = np.argsort(-scores, kind="mergesort")
    ok_sorted = term_ok[order].astype(np.float64)
    err_sorted = 1.0 - ok_sorted
    out: dict[str, float] = {}
    for pct in (50, 60, 70, 80, 100):
        k = max(1, int(round(n * (pct / 100.0))))
        key = f"cov_{pct}" if pct < 100 else "full_100"
        out[key] = float(np.mean(err_sorted[:k]))
    # Area under risk-coverage curve (AURC)
    cum_err = np.cumsum(err_sorted) / np.arange(1, n + 1, dtype=np.float64)
    out["aurc"] = float(np.mean(cum_err))
    return out


def evaluate_predictions(
    cal_pred: dict[str, np.ndarray],
    bundle: dict[str, Any],
    unwhiten: np.ndarray,
    per_root_ms: list[float],
) -> dict[str, Any]:
    """Compute all 7 metric families strictly per independent root + cohort summaries."""
    n_plays = bundle["n_plays"]
    n_roots = bundle["n_roots"]
    y_blc = bundle["blc_class"]
    term_ok = bundle["term_ok"]
    dm_true = bundle["dm_raw"]
    dm_scale = bundle["dm_scale"]
    patches_true = bundle["patches"].astype(np.float64)

    probs = cal_pred["blc_probs"]
    pred_cls = np.argmax(probs, axis=-1)
    p_ok = cal_pred["p_term_ok"]
    p_sgn = cal_pred["p_dm_pos"]
    dm_pred = cal_pred["intervention_margin_pred"].astype(np.float64) * dm_scale

    # Play-level correctness, Brier, intervention fidelity, and upward-oriented stable-wrong separation
    play_t_acc = (pred_cls == y_blc).astype(np.float64)
    play_brier = (p_ok - term_ok.astype(np.float64)) ** 2
    y_oh = np.zeros_like(probs)
    y_oh[np.arange(n_plays), y_blc] = 1.0
    play_blc_brier = 0.5 * np.sum((probs - y_oh) ** 2, axis=-1)

    play_rvw_upward = np.where(term_ok == 1, p_ok, 1.0 - p_ok)
    sign_ok = ((dm_pred >= 0.0) == (dm_true >= 0.0)).astype(np.float64)
    mag_fid = np.maximum(0.0, 1.0 - np.abs(dm_pred - dm_true) / (np.abs(dm_true) + 0.5 * dm_scale))
    play_int_fid = 0.5 * sign_ok + 0.5 * mag_fid

    # Aggregate strictly per independent root (4-play quad -> 1 independent root scalar!)
    per_root_t_acc = play_t_acc.reshape(n_roots, 4).mean(axis=1)
    per_root_brier = play_brier.reshape(n_roots, 4).mean(axis=1)
    per_root_omb = 1.0 - per_root_brier
    per_root_rvw_score = play_rvw_upward.reshape(n_roots, 4).mean(axis=1)
    per_root_int_fid = play_int_fid.reshape(n_roots, 4).mean(axis=1)

    # Counterfactual Paraphrase Specificity (M_SNR) on real 4-play quads [0=orig, 1=flip, 2=rewrite, 3=flip_rewrite]
    ps_q = p_sgn.reshape(n_roots, 4)
    flip_sens = 0.5 * (np.abs(ps_q[:, 1] - ps_q[:, 0]) + np.abs(ps_q[:, 3] - ps_q[:, 2]))
    rew_drift = 0.5 * (np.abs(ps_q[:, 2] - ps_q[:, 0]) + np.abs(ps_q[:, 3] - ps_q[:, 1]))
    per_root_msnr_diff = flip_sens - rew_drift
    per_root_msnr_ratio = flip_sens / (rew_drift + 0.05)

    # Root-level counterfactual margin shift cosine + ambient hidden-space MP_R2 & NS_R2
    dm_t_q = dm_true.reshape(n_roots, 4)
    dm_p_q = dm_pred.reshape(n_roots, 4)
    per_root_dm_cos = np.zeros(n_roots, dtype=np.float64)
    per_root_mp_r2 = np.zeros(n_roots, dtype=np.float64)
    per_root_ns_r2 = np.zeros(n_roots, dtype=np.float64)

    mp_idx = list(MASK_EVAL_POSITIONS)
    yt_mp_all = patches_true[:, mp_idx, :] * unwhiten[None, mp_idx, :]
    yp_mp_all = cal_pred["masked_patch_pred"][:, mp_idx, :].astype(np.float64) * unwhiten[None, mp_idx, :]
    yt_ns_all = patches_true[:, T_VISITS - 1, :] * unwhiten[None, T_VISITS - 1, :]
    yp_ns_all = cal_pred["next_visit_pred"].astype(np.float64) * unwhiten[None, T_VISITS - 1, :]
    mu_mp = np.mean(yt_mp_all, axis=0, keepdims=True)
    mu_ns = np.mean(yt_ns_all, axis=0, keepdims=True)

    for r in range(n_roots):
        a, b = dm_t_q[r], dm_p_q[r]
        per_root_dm_cos[r] = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        sl = slice(r * 4, (r + 1) * 4)
        per_root_mp_r2[r] = _r2_clipped(yt_mp_all[sl], yp_mp_all[sl], ref_mean=mu_mp)
        per_root_ns_r2[r] = _r2_clipped(yt_ns_all[sl], yp_ns_all[sl], ref_mean=mu_ns)

    # Cohort-level summary statistics
    rvw_mask = (y_blc == BLC_CLASS_TO_IDX["RESOLVE"]) | (y_blc == BLC_CLASS_TO_IDX["REINFORCE_WRONG"])
    rvw_y = (y_blc[rvw_mask] == BLC_CLASS_TO_IDX["RESOLVE"]).astype(np.int64)
    pr = probs[rvw_mask, BLC_CLASS_TO_IDX["RESOLVE"]]
    pw = probs[rvw_mask, BLC_CLASS_TO_IDX["REINFORCE_WRONG"]]
    rvw_auroc = binary_auroc(rvw_y, pr / (pr + pw + 1e-8))

    pv_rw_mask = (y_blc == BLC_CLASS_TO_IDX["PRESERVE_VALID"]) | (y_blc == BLC_CLASS_TO_IDX["REINFORCE_WRONG"])
    pv_rw_y = (y_blc[pv_rw_mask] == BLC_CLASS_TO_IDX["PRESERVE_VALID"]).astype(np.int64)
    pv_rw_auroc = binary_auroc(pv_rw_y, p_ok[pv_rw_mask])

    term_ok_auroc = binary_auroc(term_ok, p_ok)
    term_ok_acc = float(np.mean((p_ok >= 0.5).astype(np.int64) == term_ok))
    ece_tok = compute_ece_and_brier(term_ok.astype(np.float64), p_ok, n_bins=10)
    ece_blc = compute_ece_and_brier(play_t_acc, np.max(probs, axis=-1), n_bins=10)
    sel_risk = _selective_risk_table(term_ok, p_ok)

    dm_r2_cohort = _r2_clipped(dm_true, dm_pred)
    dm_cos_cohort = float(np.dot(dm_true, dm_pred) / (np.linalg.norm(dm_true) * np.linalg.norm(dm_pred) + 1e-12))
    dm_mae = float(np.mean(np.abs(dm_true - dm_pred)))
    mp_r2_cohort = _r2_clipped(yt_mp_all, yp_mp_all)
    ns_r2_cohort = _r2_clipped(yt_ns_all, yp_ns_all)

    return {
        "transition_acc": float(np.mean(per_root_t_acc)),
        "transition_acc_orig_only": float(np.mean(play_t_acc.reshape(n_roots, 4)[:, 0])),
        "transition_macro_f1": float(_macro_f1_present(y_blc, pred_cls)),
        "resolve_vs_wrong_auroc": float(rvw_auroc),
        "preserve_valid_vs_wrong_auroc": float(pv_rw_auroc),
        "term_ok_auroc": float(term_ok_auroc),
        "term_ok_acc": float(term_ok_acc),
        "resolve_vs_wrong_score": float(np.mean(per_root_rvw_score)),
        "brier_score": float(np.mean(per_root_brier)),
        "one_minus_brier": float(np.mean(per_root_omb)),
        "ece_10bin": float(ece_tok["ece"]),
        "blc_brier_score": float(np.mean(play_blc_brier)),
        "blc_ece_10bin": float(ece_blc["ece"]),
        "selective_risk": sel_risk,
        "paraphrase_m_snr_diff": float(np.mean(per_root_msnr_diff)),
        "paraphrase_flip_sens": float(np.mean(flip_sens)),
        "paraphrase_rew_drift": float(np.mean(rew_drift)),
        "paraphrase_m_snr_ratio": float(np.mean(per_root_msnr_ratio)),
        "intervention_fidelity": float(np.mean(per_root_int_fid)),
        "dm_r2": float(dm_r2_cohort),
        "dm_cosine": float(dm_cos_cohort),
        "dm_sign_acc": float(np.mean(sign_ok)),
        "dm_mae": float(dm_mae),
        "masked_patch_r2": float(mp_r2_cohort),
        "next_state_r2": float(ns_r2_cohort),
        "cost_ms": float(np.mean(per_root_ms)),
        "per_root": {
            "transition_acc": per_root_t_acc,
            "resolve_vs_wrong_score": per_root_rvw_score,
            "brier_score": per_root_brier,
            "one_minus_brier": per_root_omb,
            "intervention_fidelity": per_root_int_fid,
            "dm_cosine_root": per_root_dm_cos,
            "paraphrase_m_snr_diff": per_root_msnr_diff,
            "masked_patch_r2": per_root_mp_r2,
            "next_state_r2": per_root_ns_r2,
            "cost_ms": np.asarray(per_root_ms, dtype=np.float64),
        },
        "sample_head_outputs_root0": {
            "blc_probs": [float(x) for x in probs[0].tolist()],
            "intervention_margin_pred": float(dm_pred[0]),
            "intervention_sign_prob": float(p_sgn[0]),
            "support_prob": float(1.0 - probs[0, BLC_CLASS_TO_IDX["UNKNOWN"]]),
            "masked_patch_r2": float(per_root_mp_r2[0]),
            "next_state_r2": float(per_root_ns_r2[0]),
        },
    }


def aggregate_seed_evals(seed_evals: list[dict[str, Any]], params: int) -> dict[str, Any]:
    """Average metrics & per-root vectors over the 3 independent training seeds."""
    scalar_keys = (
        "transition_acc",
        "transition_acc_orig_only",
        "transition_macro_f1",
        "resolve_vs_wrong_auroc",
        "preserve_valid_vs_wrong_auroc",
        "term_ok_auroc",
        "term_ok_acc",
        "resolve_vs_wrong_score",
        "brier_score",
        "one_minus_brier",
        "ece_10bin",
        "blc_brier_score",
        "blc_ece_10bin",
        "paraphrase_m_snr_diff",
        "paraphrase_flip_sens",
        "paraphrase_rew_drift",
        "paraphrase_m_snr_ratio",
        "intervention_fidelity",
        "dm_r2",
        "dm_cosine",
        "dm_sign_acc",
        "dm_mae",
        "masked_patch_r2",
        "next_state_r2",
        "cost_ms",
    )
    out: dict[str, Any] = {"params": int(params)}
    for k in scalar_keys:
        vals = [float(se[k]) for se in seed_evals]
        out[k] = round(float(np.mean(vals)), 6)
        out[f"{k}_seed_std"] = round(float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0, 6)

    sel_keys = ("cov_50", "cov_60", "cov_70", "cov_80", "full_100", "aurc")
    out["selective_risk"] = {
        sk: round(float(np.mean([se["selective_risk"][sk] for se in seed_evals])), 6) for sk in sel_keys
    }

    per_root_keys = tuple(seed_evals[0]["per_root"].keys())
    out["per_root"] = {
        pk: [round(float(v), 6) for v in np.mean([se["per_root"][pk] for se in seed_evals], axis=0).tolist()]
        for pk in per_root_keys
    }
    out["per_seed_summaries"] = [
        {
            "seed": int(SEEDS[si]),
            "transition_acc": round(float(se["transition_acc"]), 6),
            "resolve_vs_wrong_auroc": round(float(se["resolve_vs_wrong_auroc"]), 6),
            "term_ok_auroc": round(float(se["term_ok_auroc"]), 6),
            "one_minus_brier": round(float(se["one_minus_brier"]), 6),
            "intervention_fidelity": round(float(se["intervention_fidelity"]), 6),
            "dm_r2": round(float(se["dm_r2"]), 6),
            "paraphrase_m_snr_diff": round(float(se["paraphrase_m_snr_diff"]), 6),
        }
        for si, se in enumerate(seed_evals)
    ]
    return out


def compute_seed_null_shams(seed_evals: list[dict[str, Any]]) -> dict[str, list[list[float]]]:
    """Build honest non-fabricated independent-root null shams from fit-seed differences (s1-s0, s2-s0)."""
    metrics = ("intervention_fidelity", "transition_acc", "one_minus_brier", "resolve_vs_wrong_score")
    n_roots = len(seed_evals[0]["per_root"]["transition_acc"])
    shams: dict[str, list[list[float]]] = {}
    for mk in metrics:
        v0 = seed_evals[0]["per_root"][mk]
        v1 = seed_evals[1]["per_root"][mk]
        v2 = seed_evals[2]["per_root"][mk]
        shams[mk] = [[round(float(v1[r] - v0[r]), 6), round(float(v2[r] - v0[r]), 6)] for r in range(n_roots)]
    return shams


# ---------------------------------------------------------------------------
# Anti-Theta Raw-Latent Permutation & Midpoint Interpolation Audits (Real Data)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_real_anti_theta_audits(
    model_s0: BeholderLoopedObserver,
    model_s1: BeholderLoopedObserver,
    eval_bundle: dict[str, Any],
    methods_summary: dict[str, Any],
) -> dict[str, Any]:
    """Run arXiv:2612.32780 permutation, midpoint interpolation barrier, and cost-ratio audits on REAL activations."""
    model_s0.eval()
    model_s1.eval()
    # Evaluate on one play per independent root (orig play, index 0::4) so all units are strictly independent!
    idx = np.arange(0, eval_bundle["n_plays"], 4)
    p_t = torch.from_numpy(eval_bundle["patches"][idx])
    pi_t = torch.from_numpy(eval_bundle["pass_idx"][idx]).long()
    di_t = torch.from_numpy(eval_bundle["diff_step_t"][idx]).long()
    vi_t = torch.from_numpy(eval_bundle["visit_idx"][idx]).long()
    y_true = eval_bundle["blc_class"][idx]

    out0 = model_s0(p_t, pi_t, di_t, vi_t, mask_flags=None, return_intermediates=True)
    out1 = model_s1(p_t, pi_t, di_t, vi_t, mask_flags=None, return_intermediates=True)
    h0 = out0["core_out_hidden"].cpu().numpy().astype(np.float64)
    h1 = out1["core_out_hidden"].cpu().numpy().astype(np.float64)
    n, _, d = h0.shape

    rng = np.random.default_rng(261232780)
    perm = rng.permutation(d)
    h0_perm = h0[:, :, perm]

    def _cos_flat(a: np.ndarray, b: np.ndarray) -> float:
        af, bf = a.reshape(-1), b.reshape(-1)
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    def _spec_fp(h: np.ndarray) -> np.ndarray:
        sv = np.linalg.svd(h, compute_uv=False)
        sv = sv / (np.linalg.norm(sv) + 1e-12)
        gr = h @ h.T
        gr = gr / (np.linalg.norm(gr) + 1e-12)
        return np.concatenate([sv, gr.reshape(-1)])

    raw_cos, raw_l2, spec_cos, spec_l2, xseed_raw, xseed_spec = [], [], [], [], [], []
    for i in range(n):
        raw_cos.append(_cos_flat(h0[i], h0_perm[i]))
        raw_l2.append(float(np.linalg.norm(h0[i] - h0_perm[i]) / (np.linalg.norm(h0[i]) + 1e-12)))
        fp0, fpp, fp1 = _spec_fp(h0[i]), _spec_fp(h0_perm[i]), _spec_fp(h1[i])
        spec_cos.append(_cos_flat(fp0, fpp))
        spec_l2.append(float(np.linalg.norm(fp0 - fpp) / (np.linalg.norm(fp0) + 1e-12)))
        xseed_raw.append(_cos_flat(h0[i], h1[i]))
        xseed_spec.append(_cos_flat(fp0, fp1))

    perm_audit = {
        "n_independent_roots_audited": int(n),
        "raw_latent_perm_cosine_mean": round(float(np.mean(raw_cos)), 6),
        "raw_latent_perm_rel_l2_mean": round(float(np.mean(raw_l2)), 6),
        "spectral_fingerprint_perm_cosine_mean": round(float(np.mean(spec_cos)), 6),
        "spectral_fingerprint_perm_rel_l2_mean": round(float(np.mean(spec_l2)), 12),
        "cross_seed_raw_latent_cosine_mean": round(float(np.mean(xseed_raw)), 6),
        "cross_seed_spectral_fingerprint_cosine_mean": round(float(np.mean(xseed_spec)), 6),
        "raw_latents_fail_permutation_canonicalization": bool(np.mean(raw_cos) < 0.5),
        "spectral_fingerprint_exact_invariance_verified": bool(np.mean(spec_l2) < 1e-6),
    }

    # Linear latent-interpolation midpoint barrier vs direct state interpolation on real roots
    same_pairs: list[tuple[int, int]] = []
    cross_pairs: list[tuple[int, int]] = []
    for a in range(n):
        for b in range(a + 1, n):
            if y_true[a] == y_true[b] and len(same_pairs) < 24:
                same_pairs.append((a, b))
            elif y_true[a] != y_true[b] and len(cross_pairs) < 24:
                cross_pairs.append((a, b))
        if len(same_pairs) >= 24 and len(cross_pairs) >= 24:
            break

    def _eval_pairs(pairs: list[tuple[int, int]], same_class: bool) -> dict[str, Any]:
        if not pairs:
            return {"n_pairs": 0}
        ia = torch.tensor([a for a, _ in pairs], dtype=torch.long)
        ib = torch.tensor([b for _, b in pairs], dtype=torch.long)
        pa = torch.softmax(out0["blc_logits"][ia], dim=-1)
        pb = torch.softmax(out0["blc_logits"][ib], dim=-1)
        ent_a = -(pa.clamp(min=1e-8) * torch.log(pa.clamp(min=1e-8))).sum(dim=-1)
        ent_b = -(pb.clamp(min=1e-8) * torch.log(pb.clamp(min=1e-8))).sum(dim=-1)
        ent_end = 0.5 * (ent_a + ent_b)
        conf_end = 0.5 * (pa.max(dim=-1).values + pb.max(dim=-1).values)

        h_mid = 0.5 * (out0["core_out_hidden"][ia] + out0["core_out_hidden"][ib])
        g_mid = 0.5 * (out0["group_rms"][ia] + out0["group_rms"][ib])
        out_lat = model_s0.forward_from_hidden(h_mid, group_rms=g_mid)
        p_lat = torch.softmax(out_lat["blc_logits"], dim=-1)

        p_mid = 0.5 * (p_t[ia] + p_t[ib])
        out_st = model_s0(p_mid, pi_t[ia], di_t[ia], vi_t[ia], mask_flags=None)
        p_st = torch.softmax(out_st["blc_logits"], dim=-1)

        ent_lat = -(p_lat.clamp(min=1e-8) * torch.log(p_lat.clamp(min=1e-8))).sum(dim=-1)
        ent_st = -(p_st.clamp(min=1e-8) * torch.log(p_st.clamp(min=1e-8))).sum(dim=-1)
        res: dict[str, Any] = {
            "n_pairs": len(pairs),
            "latent_interp_entropy_barrier_mean": round(float((ent_lat - ent_end).mean().item()), 6),
            "state_interp_entropy_barrier_mean": round(float((ent_st - ent_end).mean().item()), 6),
            "latent_interp_confidence_drop_mean": round(float((conf_end - p_lat.max(dim=-1).values).mean().item()), 6),
            "state_interp_confidence_drop_mean": round(float((conf_end - p_st.max(dim=-1).values).mean().item()), 6),
            "latent_vs_state_prob_l2_divergence": round(float(torch.linalg.norm(p_lat - p_st, dim=-1).mean().item()), 6),
        }
        if same_class:
            cls_t = torch.tensor([int(y_true[a]) for a, _ in pairs], dtype=torch.long)
            ce_end = 0.5 * (
                F.cross_entropy(out0["blc_logits"][ia], cls_t, reduction="none")
                + F.cross_entropy(out0["blc_logits"][ib], cls_t, reduction="none")
            )
            ce_lat = F.cross_entropy(out_lat["blc_logits"], cls_t, reduction="none")
            ce_st = F.cross_entropy(out_st["blc_logits"], cls_t, reduction="none")
            res["latent_interp_same_class_ce_barrier_mean"] = round(float((ce_lat - ce_end).mean().item()), 6)
            res["state_interp_same_class_ce_barrier_mean"] = round(float((ce_st - ce_end).mean().item()), 6)
        return res

    same_r = _eval_pairs(same_pairs, same_class=True)
    cross_r = _eval_pairs(cross_pairs, same_class=False)
    interp_audit = {
        "same_class_pairs": same_r,
        "cross_class_pairs": cross_r,
        "same_class_latent_barrier_detected": bool(same_r.get("latent_interp_same_class_ce_barrier_mean", 0.0) > 0.02),
        "cross_class_latent_barrier_detected": bool(cross_r.get("latent_interp_entropy_barrier_mean", 0.0) > 0.05),
    }

    beh = methods_summary["Beholder_P2R6x2C2_looped"]
    sh = methods_summary["CTRL_cheap_spectral_hidden"]
    sm = methods_summary["CTRL_cheap_spectral_with_margins"]
    pca = methods_summary["CTRL_cheap_pca_ridge"]
    cost_audit = {
        "beholder_cost_ms": beh["cost_ms"],
        "spectral_hidden_cost_ms": sh["cost_ms"],
        "spectral_with_margins_cost_ms": sm["cost_ms"],
        "pca_ridge_cost_ms": pca["cost_ms"],
        "beholder_over_spectral_hidden_cost_ratio": round(float(beh["cost_ms"] / max(sh["cost_ms"], 1e-6)), 3),
        "beholder_over_spectral_margins_cost_ratio": round(float(beh["cost_ms"] / max(sm["cost_ms"], 1e-6)), 3),
        "beholder_over_pca_ridge_cost_ratio": round(float(beh["cost_ms"] / max(pca["cost_ms"], 1e-6)), 3),
        "beholder_over_spectral_hidden_param_ratio": round(float(beh["params"] / max(sh["params"], 1)), 3),
        "beholder_over_spectral_margins_param_ratio": round(float(beh["params"] / max(sm["params"], 1)), 3),
        "beholder_over_pca_ridge_param_ratio": round(float(beh["params"] / max(pca["params"], 1)), 3),
    }
    return {
        "reference": "arXiv:2612.32780 anti-Theta raw-latent permutation, interpolation & cost audits on REAL activations",
        "permutation_invariance_audit": perm_audit,
        "midpoint_interpolation_barrier_audit": interp_audit,
        "cost_ratio_audit": cost_audit,
    }


# ---------------------------------------------------------------------------
# Cohort Tournament Runner & Cross-Architecture Transfer Runner
# ---------------------------------------------------------------------------


def make_beholder_cfg(*, use_pass_calibration: bool = True) -> BeholderConfig:
    return BeholderConfig(
        name="Beholder-Real-350K",
        d_patch=D_PATCH,
        d_model=48,
        n_heads=4,
        d_ff=160,
        n_prelude=2,
        n_core=6,
        n_loops=2,
        n_coda=2,
        max_passes=8,
        max_diff_steps=16,
        max_visits=32,
        num_blc_classes=len(BLC_CLASSES),
        use_pass_calibration=use_pass_calibration,
        dropout=0.0,
    )


def run_cohort_tournament(
    cohort: dict[str, Any],
    *,
    n_steps: int,
    batch_size: int,
    lr: float = 7.0e-3,
) -> dict[str, Any]:
    """Train all 11 comparators on train_fit across 3 seeds, calibrate on train_cal, eval on dev & holdout."""
    t_cohort = time.perf_counter()
    b_fit = cohort["train_fit"]
    b_cal = cohort["train_cal"]
    b_dev = cohort["dev"]
    b_ho = cohort["holdout"]
    uw = cohort["unwhiten_scales"]

    cfg_loop = make_beholder_cfg(use_pass_calibration=True)
    cfg_nocal = make_beholder_cfg(use_pass_calibration=False)

    dev_evals: dict[str, list[dict[str, Any]]] = {m: [] for m in METHODS}
    ho_evals: dict[str, list[dict[str, Any]]] = {m: [] for m in METHODS}
    method_params: dict[str, int] = {}
    cached_dev_ms: dict[str, list[float]] = {}
    cached_ho_ms: dict[str, list[float]] = {}

    trained_models: dict[str, list[nn.Module]] = {
        "Beholder_P2R6x2C2_looped": [],
        "Beholder_P2R6x2C2_no_pass_cal": [],
        "CTRL_non_looped_param_matched": [],
    }

    for si, seed in enumerate(SEEDS):
        measure = si == 0

        # ---- Neural Observers ----
        neural_specs: list[tuple[str, nn.Module, bool, float, int]] = [
            ("Beholder_P2R6x2C2_looped", BeholderLoopedObserver(cfg_loop), False, lr, n_steps),
            ("Beholder_P2R6x2C2_no_pass_cal", BeholderLoopedObserver(cfg_nocal), False, lr, n_steps),
            ("CTRL_non_looped_param_matched", NonLoopedParamMatchedObserver(cfg_loop), False, lr, n_steps),
            ("CTRL_non_looped_flop_matched", NonLoopedFlopMatchedObserver(cfg_loop), False, lr, n_steps),
            ("CTRL_sae_static", StaticSAEBaseline(D_PATCH, 128, len(BLC_CLASSES)), True, 8.0e-3, n_steps),
            ("CTRL_bae_fwd_only", ForwardOnlyBAEBaseline(D_PATCH, 64, len(BLC_CLASSES)), False, 7.0e-3, n_steps),
        ]

        for m_name, model, is_sae, m_lr, m_steps in neural_specs:
            model = train_neural_observer(
                model, b_fit, seed=seed, n_steps=m_steps, batch_size=batch_size, lr=m_lr, is_sae=is_sae
            )
            method_params[m_name] = count_parameters(model)
            if m_name in trained_models:
                trained_models[m_name].append(model)

            cal_raw, _ = neural_predict_bundle(model, b_cal, measure_latency=False)
            tcal = fit_temp_calibration(cal_raw, b_cal)

            dev_raw, dev_ms = neural_predict_bundle(model, b_dev, measure_latency=measure)
            ho_raw, ho_ms = neural_predict_bundle(model, b_ho, measure_latency=measure)
            if measure:
                cached_dev_ms[m_name] = dev_ms
                cached_ho_ms[m_name] = ho_ms

            dev_evals[m_name].append(evaluate_predictions(apply_temp_calibration(dev_raw, tcal), b_dev, uw, cached_dev_ms[m_name]))
            ho_evals[m_name].append(evaluate_predictions(apply_temp_calibration(ho_raw, tcal), b_ho, uw, cached_ho_ms[m_name]))

            if m_name == "Beholder_P2R6x2C2_looped":
                # CTRL_shuffled_visit: visit-order permutation sham on the trained looped observer!
                sh_name = "CTRL_shuffled_visit"
                method_params[sh_name] = method_params[m_name]
                cal_sh, _ = neural_predict_bundle(model, b_cal, shuffle_visits=True, shuffle_seed=seed + 77)
                tcal_sh = fit_temp_calibration(cal_sh, b_cal)
                dev_sh, _ = neural_predict_bundle(model, b_dev, shuffle_visits=True, shuffle_seed=seed + 177)
                ho_sh, _ = neural_predict_bundle(model, b_ho, shuffle_visits=True, shuffle_seed=seed + 277)
                dev_evals[sh_name].append(evaluate_predictions(apply_temp_calibration(dev_sh, tcal_sh), b_dev, uw, cached_dev_ms[m_name]))
                ho_evals[sh_name].append(evaluate_predictions(apply_temp_calibration(ho_sh, tcal_sh), b_ho, uw, cached_ho_ms[m_name]))

        # ---- Cheap Statistical Controls ----
        cheap_specs: list[tuple[str, Any]] = [
            ("CTRL_cheap_spectral_hidden", CheapTabularObserver("spectral_hidden", ridge_alpha=10.0, c_reg=0.5)),
            ("CTRL_cheap_spectral_with_margins", CheapTabularObserver("spectral_with_margins", ridge_alpha=10.0, c_reg=0.5)),
            ("CTRL_cheap_pca_ridge", CheapPCARidgeBaseline(n_components=16, ridge_alpha=20.0, c_reg=0.3)),
            ("CTRL_output_confidence", CheapTabularObserver("output_confidence", ridge_alpha=5.0, c_reg=1.0)),
        ]
        for m_name, obj in cheap_specs:
            obj.fit(b_fit, seed=seed)
            method_params[m_name] = int(obj.params)
            cal_raw, _ = obj.predict_bundle(b_cal, measure_latency=False)
            tcal = fit_temp_calibration(cal_raw, b_cal)
            dev_raw, dev_ms = obj.predict_bundle(b_dev, measure_latency=measure)
            ho_raw, ho_ms = obj.predict_bundle(b_ho, measure_latency=measure)
            if measure:
                cached_dev_ms[m_name] = dev_ms
                cached_ho_ms[m_name] = ho_ms
            dev_evals[m_name].append(evaluate_predictions(apply_temp_calibration(dev_raw, tcal), b_dev, uw, cached_dev_ms[m_name]))
            ho_evals[m_name].append(evaluate_predictions(apply_temp_calibration(ho_raw, tcal), b_ho, uw, cached_ho_ms[m_name]))

    dev_methods = {m: aggregate_seed_evals(dev_evals[m], method_params[m]) for m in METHODS}
    ho_methods = {m: aggregate_seed_evals(ho_evals[m], method_params[m]) for m in METHODS}

    # Evidence-bound coda independence audit on real root 0
    coda_audit = verify_coda_independence(
        dev_evals["Beholder_P2R6x2C2_looped"][0]["sample_head_outputs_root0"],
        {
            "shard_id": f"centipede_{cohort['cohort_name']}_dev",
            "root_id": b_dev["root_ids"][0],
            "arch_regime": cohort["arch_description"],
            "visit_ids": list(range(T_VISITS)),
            "span_id": "v0..v5",
        },
    )
    assert coda_audit["coda_independence_verified"] is True

    # Anti-Theta raw-latent permutation & interpolation audits on REAL activations
    anti_theta_dev = run_real_anti_theta_audits(
        trained_models["Beholder_P2R6x2C2_looped"][0],  # type: ignore[arg-type]
        trained_models["Beholder_P2R6x2C2_looped"][1],  # type: ignore[arg-type]
        b_dev,
        dev_methods,
    )

    param_match_rel = abs(
        method_params["Beholder_P2R6x2C2_looped"] - method_params["CTRL_non_looped_param_matched"]
    ) / float(method_params["Beholder_P2R6x2C2_looped"])
    assert param_match_rel <= 0.02, f"Param-matched control exceeded 2% tolerance: {param_match_rel:.4%}"

    return {
        "cohort_name": cohort["cohort_name"],
        "arch_description": cohort["arch_description"],
        "wall_seconds": round(time.perf_counter() - t_cohort, 3),
        "param_match_rel_diff_looped_vs_p2u6c2": round(float(param_match_rel), 6),
        "tau_margin_locked_on_train_fit": round(float(cohort["tau_margin_locked_on_train_fit"]), 6),
        "dm_scale_locked_on_train_fit": round(float(cohort["dm_scale_locked_on_train_fit"]), 6),
        "codec_meta": cohort["codec_meta"],
        "npz_sha256_manifest": cohort["npz_sha256_manifest"],
        "split_class_counts": {
            "train_fit": b_fit["class_counts"],
            "train_cal": b_cal["class_counts"],
            "dev": b_dev["class_counts"],
            "holdout": b_ho["class_counts"],
        },
        "splits": {
            "dev": {
                "split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT",
                "confirmation_authorized": False,
                "n_roots": b_dev["n_roots"],
                "n_plays": b_dev["n_plays"],
                "root_ids": b_dev["root_ids"],
                "sham_effects_fit_seed_null": compute_seed_null_shams(dev_evals["Beholder_P2R6x2C2_looped"]),
                "by_method": dev_methods,
            },
            "holdout": {
                "split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT",
                "confirmation_authorized": False,
                "n_roots": b_ho["n_roots"],
                "n_plays": b_ho["n_plays"],
                "root_ids": b_ho["root_ids"],
                "sham_effects_fit_seed_null": compute_seed_null_shams(ho_evals["Beholder_P2R6x2C2_looped"]),
                "by_method": ho_methods,
            },
        },
        "coda_independence_audit": coda_audit,
        "anti_theta_real_audits_dev": anti_theta_dev,
        "_trained_models": trained_models,
    }


def run_cross_arch_transfer(
    nb43_trained: dict[str, list[nn.Module]],
    inky_cohort: dict[str, Any],
    *,
    n_steps_cal: int = 44,
    batch_size_cal: int = 32,
) -> dict[str, Any]:
    """Evaluate Nanbeige4.3-3B -> Inkling-2-Mini cross-architecture transfer (zero-shot & pass-calibrated)."""
    t0 = time.perf_counter()
    b_fit = inky_cohort["train_fit"]
    b_cal = inky_cohort["train_cal"]
    b_dev = inky_cohort["dev"]
    b_ho = inky_cohort["holdout"]
    uw = inky_cohort["unwhiten_scales"]

    arms = (
        "Transfer_Beholder_zero_shot",
        "Transfer_Beholder_no_pass_cal_zero_shot",
        "Transfer_Beholder_pass_calibrated",
        "Transfer_NonLoopedParam_pass_calibrated",
    )
    dev_evals: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    ho_evals: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    arm_params: dict[str, int] = {}
    arm_adapted_params: dict[str, int] = {}
    cached_dev_ms: dict[str, list[float]] = {}
    cached_ho_ms: dict[str, list[float]] = {}

    for si, seed in enumerate(SEEDS):
        measure = si == 0
        m_beh = nb43_trained["Beholder_P2R6x2C2_looped"][si]
        m_nocal = nb43_trained["Beholder_P2R6x2C2_no_pass_cal"][si]
        m_nl = nb43_trained["CTRL_non_looped_param_matched"][si]

        # 1. Zero-shot Beholder (0 target-architecture weight updates!)
        for arm_name, src_model in (
            ("Transfer_Beholder_zero_shot", m_beh),
            ("Transfer_Beholder_no_pass_cal_zero_shot", m_nocal),
        ):
            arm_params[arm_name] = count_parameters(src_model)
            arm_adapted_params[arm_name] = 0
            # Pure zero-shot: temperature=1.0, bias=0.0 (zero target-architecture calibration!)
            zcal = TempCalParams(temp_blc=1.0, temp_tok=1.0, bias_tok=0.0)
            dev_raw, dev_ms = neural_predict_bundle(src_model, b_dev, measure_latency=measure)
            ho_raw, ho_ms = neural_predict_bundle(src_model, b_ho, measure_latency=measure)
            if measure:
                cached_dev_ms[arm_name] = dev_ms
                cached_ho_ms[arm_name] = ho_ms
            dev_evals[arm_name].append(evaluate_predictions(apply_temp_calibration(dev_raw, zcal), b_dev, uw, cached_dev_ms[arm_name]))
            ho_evals[arm_name].append(evaluate_predictions(apply_temp_calibration(ho_raw, zcal), b_ho, uw, cached_ho_ms[arm_name]))

        # 2. Pass-calibrated frozen-core transfer (freeze prelude + core + coda + heads; adapt ONLY calibrator!)
        for arm_name, src_model in (
            ("Transfer_Beholder_pass_calibrated", m_beh),
            ("Transfer_NonLoopedParam_pass_calibrated", m_nl),
        ):
            m_tr = copy.deepcopy(src_model)
            for p in m_tr.parameters():
                p.requires_grad_(False)
            for p in m_tr.calibrator.parameters():  # type: ignore[attr-defined]
                p.requires_grad_(True)
            total_p = count_parameters(m_tr)
            adapt_p = int(sum(p.numel() for p in m_tr.parameters() if p.requires_grad))
            arm_params[arm_name] = total_p
            arm_adapted_params[arm_name] = adapt_p

            m_tr = train_neural_observer(
                m_tr, b_fit, seed=seed + 500, n_steps=n_steps_cal, batch_size=batch_size_cal, lr=1.0e-2, is_sae=False
            )
            cal_raw, _ = neural_predict_bundle(m_tr, b_cal, measure_latency=False)
            tcal = fit_temp_calibration(cal_raw, b_cal)
            dev_raw, dev_ms = neural_predict_bundle(m_tr, b_dev, measure_latency=measure)
            ho_raw, ho_ms = neural_predict_bundle(m_tr, b_ho, measure_latency=measure)
            if measure:
                cached_dev_ms[arm_name] = dev_ms
                cached_ho_ms[arm_name] = ho_ms
            dev_evals[arm_name].append(evaluate_predictions(apply_temp_calibration(dev_raw, tcal), b_dev, uw, cached_dev_ms[arm_name]))
            ho_evals[arm_name].append(evaluate_predictions(apply_temp_calibration(ho_raw, tcal), b_ho, uw, cached_ho_ms[arm_name]))

    dev_out = {}
    ho_out = {}
    for a in arms:
        d_agg = aggregate_seed_evals(dev_evals[a], arm_params[a])
        h_agg = aggregate_seed_evals(ho_evals[a], arm_params[a])
        d_agg["adapted_params"] = arm_adapted_params[a]
        d_agg["frozen_param_fraction"] = round(1.0 - arm_adapted_params[a] / max(arm_params[a], 1), 6)
        h_agg["adapted_params"] = arm_adapted_params[a]
        h_agg["frozen_param_fraction"] = round(1.0 - arm_adapted_params[a] / max(arm_params[a], 1), 6)
        dev_out[a] = d_agg
        ho_out[a] = h_agg

    return {
        "transfer_direction": "Nanbeige4.3-3B (2-pass, 3072d) -> Inkling-2-Mini NDIF (3-pass, 2304d)",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "splits": {
            "dev": {
                "split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT",
                "confirmation_authorized": False,
                "n_roots": b_dev["n_roots"],
                "root_ids": b_dev["root_ids"],
                "by_method": dev_out,
            },
            "holdout": {
                "split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT",
                "confirmation_authorized": False,
                "n_roots": b_ho["n_roots"],
                "root_ids": b_ho["root_ids"],
                "by_method": ho_out,
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=_resolve_default_cache_dir())
    parser.add_argument("--out", type=Path, default=THIS_DIR / "receipts" / "real_observer_head_to_head.json")
    parser.add_argument("--nb43-steps", type=int, default=48)
    parser.add_argument("--nb43-bs", type=int, default=48)
    parser.add_argument("--inky-steps", type=int, default=44)
    parser.add_argument("--inky-bs", type=int, default=32)
    args = parser.parse_args()

    t_start = time.perf_counter()
    assert not torch.cuda.is_initialized(), "CRITICAL: CUDA must NEVER be initialized!"

    nb43 = load_real_cohort("nb43", args.cache_dir, train_fit_roots=420)
    inky = load_real_cohort("inky", args.cache_dir, train_fit_roots=52)

    nb43_res = run_cohort_tournament(nb43, n_steps=args.nb43_steps, batch_size=args.nb43_bs, lr=7.0e-3)
    inky_res = run_cohort_tournament(inky, n_steps=args.inky_steps, batch_size=args.inky_bs, lr=7.0e-3)

    transfer_res = run_cross_arch_transfer(
        nb43_res["_trained_models"],
        inky,
        n_steps_cal=args.inky_steps,
        batch_size_cal=args.inky_bs,
    )

    # Strip live torch modules before JSON serialization
    nb43_clean = {k: v for k, v in nb43_res.items() if not k.startswith("_")}
    inky_clean = {k: v for k, v in inky_res.items() if not k.startswith("_")}

    assert not torch.cuda.is_initialized(), "CRITICAL: CUDA unexpectedly initialized!"
    total_wall = round(time.perf_counter() - t_start, 3)

    receipt: dict[str, Any] = {
        "schema_version": "beholder_hive_02.real_observer_head_to_head.v1",
        "experiment_id": "BEHOLDER-HIVE-02-PILLAR-B",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "execution_envelope": {
            "device": "cpu",
            "gpu_vram_mib": 0,
            "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
            "torch_version": torch.__version__,
            "paid_compute_usd": 0.0,
            "protected_sealed_reserves_count": len(PROTECTED_SEALED_RESERVES_13),
            "protected_sealed_reserves_reads": 0,
            "confirmation_authorized": False,
            "total_wall_seconds": total_wall,
        },
        "training_protocol": {
            "seeds": list(SEEDS),
            "d_patch": D_PATCH,
            "wire_bytes_per_visit": D_PATCH * 2,
            "t_visits": T_VISITS,
            "mask_eval_positions": list(MASK_EVAL_POSITIONS),
            "nb43_train_steps": int(args.nb43_steps),
            "nb43_batch_size": int(args.nb43_bs),
            "inky_train_steps": int(args.inky_steps),
            "inky_batch_size": int(args.inky_bs),
            "split_hygiene": (
                "Pass-specific 64B codec, tau_margin, dm_scale, and all model weights fitted STRICTLY "
                "on train_fit; temperature calibration fitted STRICTLY on disjoint train_cal; dev and "
                "confirm (EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT) evaluated strictly out-of-sample."
            ),
            "input_fairness_contract": (
                "All neural observers + CTRL_cheap_pca_ridge + CTRL_cheap_spectral_hidden receive ZERO "
                "gt_label and ZERO test-time logit/margin/entropy access; CTRL_cheap_spectral_with_margins "
                "additionally receives all 6 native visit margins/entropy/p_top1/top12_margin as the "
                "toughest arXiv:2612.32780 full-information cheap ceiling."
            ),
        },
        "methods": list(METHODS),
        "cohorts": {
            "nb43": nb43_clean,
            "inky": inky_clean,
        },
        "cross_architecture_transfer_nb43_to_inky": transfer_res,
    }

    serialized = json.dumps(receipt, indent=2, sort_keys=False) + "\n"
    _assert_hygiene_no_local_paths(serialized)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(serialized, encoding="utf-8", newline="\n")
    out_sha = hashlib.sha256(args.out.read_bytes()).hexdigest()

    # Concise high-signal console summary
    print(f"Wrote {args.out.name} (sha256={out_sha[:16]}..., wall={total_wall:.2f}s, cuda_init={torch.cuda.is_initialized()})")
    for cname in ("nb43", "inky"):
        for sp in ("dev", "holdout"):
            bm = receipt["cohorts"][cname]["splits"][sp]["by_method"]
            print(f"\n=== {cname.upper()} {sp.upper()} (N_roots={receipt['cohorts'][cname]['splits'][sp]['n_roots']}) ===")
            for m in METHODS:
                r = bm[m]
                print(
                    f"  {m:34s} | acc={r['transition_acc']:.4f} f1={r['transition_macro_f1']:.4f} "
                    f"rvw={r['resolve_vs_wrong_auroc']:.4f} ok_auc={r['term_ok_auroc']:.4f} "
                    f"1-Br={r['one_minus_brier']:.4f} int={r['intervention_fidelity']:.4f} "
                    f"dmR2={r['dm_r2']:.4f} mSNR={r['paraphrase_m_snr_diff']:+.4f} "
                    f"mpR2={r['masked_patch_r2']:.3f} nsR2={r['next_state_r2']:.3f} ms={r['cost_ms']:.2f}"
                )
    print("\n=== CROSS-ARCH TRANSFER: NB43 -> INKY ===")
    for sp in ("dev", "holdout"):
        bm = transfer_res["splits"][sp]["by_method"]
        print(f"  -- {sp.upper()} --")
        for m, r in bm.items():
            print(
                f"  {m:40s} | acc={r['transition_acc']:.4f} rvw={r['resolve_vs_wrong_auroc']:.4f} "
                f"ok_auc={r['term_ok_auroc']:.4f} 1-Br={r['one_minus_brier']:.4f} "
                f"int={r['intervention_fidelity']:.4f} dmR2={r['dm_r2']:.4f} mSNR={r['paraphrase_m_snr_diff']:+.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
