#!/usr/bin/env python3
"""Tasks 1-4 & 5a: Independent INT-4 pilot reconstruction and frozen qualification
across stock Qwen3.5-0.8B, 30M Q1_ord, 30M Q2_ord, and Basil-1B.

Covers:
  - Task 1: Immutable BAE-CORPUS-01 quad rebuild, verifier audit, train/cal/dev join audit,
    verified label-change filtering (excluding C4 & parity collisions), rewrite invariance audit,
    and behavioral separation (correct_semantic_flip vs reversed/arbitrary/no_flip).
  - Task 2: July rank-4/8 frame estimation (centered primary + uncentered sensitivity + Astra rank-2
    bridge), polar transport, cycle composition, reflection handling, and independent reconstruction
    audit (residual energy, NMSE, VJP subspace capture, and genuine counterfactual causal patching!).
  - Task 3: Exact corrected four-control regression (local overlap, actual neural VJP, visit clock,
    reconstruction error) vs baseline + holonomy on identical rows/splits/preprocessing/Ridge(alpha=1.0),
    grouped strictly by root_id, plus explicit INT-4 forensics ablations (omitting recon error,
    visit-grouped leakage, including constant-label C4 edges, uncentered frames, and explicitly
    labeled SEPARATE_EMPIRICAL_TRANSITION_PROXY_ARM).
  - Task 4: Frozen support, lineage (0.90 / 0.95), cycle existence, orientation liveness, and
    matched flat noise null certificates (split-half agreement flagged strictly as stability diagnostic).
    Reports dormancy cleanly whenever 0 cycles pass without lowering thresholds retrospectively.
  - Task 5a: Stock Qwen0.8B (full 256 train + 96 cal + 128 dev) vs 30M Q1_ord vs 30M Q2_ord vs
    Basil-1B (both fresh BAE-CORPUS-01 quads with VJP/patching AND pre-extracted dual-clock seen/unseen).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from holonomy_core import (
    ASTRA_LINEAGE_FLOOR,
    DEFAULT_SUPPORT_FLOOR,
    JULY_LINEAGE_FLOOR,
    estimate_subspace_frame,
    loop_holonomy,
    matched_flat_noise_null,
    qualify_cycle,
    verify_july_synthetic_fixtures,
)
from quad_audit import (
    SealedReserveFirewall,
    audit_bae_corpus_quads,
    classify_behavioral_edge,
    evaluate_four_control_regression,
    paired_root_bootstrap_sse,
)

REPO_ROOT = HERE.parent
RECEIPTS_DIR = REPO_ROOT / "receipts"
CACHE_ROOT = Path(os.environ.get("BPD_HOLONOMY_CACHE_ROOT", "cache/bpd_holonomy_recon_02"))
STAGING_DIR = CACHE_ROOT / "staging"
BANKS_DIR = CACHE_ROOT / "banks"
BASIL_DUALCLOCK_DIR = Path(os.environ.get("BPD_BASIL_DUALCLOCK_DIR", "cache/basil_dualclock/captures"))

IDX_TO_LABEL = ("ACTIVE", "VOID", "UNKNOWN")
SLOT_TO_IDX = {"orig_sat": 0, "orig_unsat": 1, "rewrite_sat": 2, "rewrite_unsat": 3}


def _clean_reg(d: dict[str, Any] | None) -> dict[str, Any] | None:
    if d is None:
        return None
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _load_bank(arm_key: str, split: str, tag: str, fw: SealedReserveFirewall) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    npz_p = BANKS_DIR / arm_key / f"{arm_key}_{split}_{tag}.npz"
    meta_p = BANKS_DIR / arm_key / f"{arm_key}_{split}_{tag}.meta.json"
    if not (npz_p.is_file() and meta_p.is_file()):
        return None
    fw.check_path(npz_p, role=f"bank_{arm_key}_{split}", compute_sha=True)
    fw.check_path(meta_p, role=f"meta_{arm_key}_{split}", compute_sha=False)
    with np.load(npz_p, allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    return arrs, meta


def _pred_label_from_logits(lg3: np.ndarray) -> str:
    return IDX_TO_LABEL[int(np.argmax(lg3))]


def _label_sign(lbl: str) -> float:
    if lbl == "ACTIVE":
        return 1.0
    if lbl == "VOID":
        return -1.0
    return 0.0


def _fit_empirical_transition_proxy(
    train_h_last: np.ndarray,  # (N_tr, V, D)
    *,
    ridge_frac: float = 1e-2,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Fit separate empirical linear transition maps h_{v+1} ~ A_v h_v + b_v (PROXY ARM ONLY)."""
    n_v = train_h_last.shape[1]
    d = train_h_last.shape[2]
    A_map: dict[int, np.ndarray] = {}
    b_map: dict[int, np.ndarray] = {}
    for v in range(n_v - 1):
        X = train_h_last[:, v, :].astype(np.float64)
        Y = train_h_last[:, v + 1, :].astype(np.float64)
        xm, ym = X.mean(axis=0), Y.mean(axis=0)
        Xc, Yc = X - xm, Y - ym
        gram = Xc.T @ Xc
        reg = ridge_frac * float(np.trace(gram)) / max(d, 1) * np.eye(d)
        W = np.linalg.solve(gram + reg, Xc.T @ Yc)
        A_map[v] = W
        b_map[v] = ym - xm @ W
    return A_map, b_map


def _audit_behavioral_and_reconstruction(
    arrs: dict[str, np.ndarray],
    meta: dict[str, Any],
    *,
    is_basil: bool = False,
) -> dict[str, Any]:
    """Task 1 behavioral breakdown + Task 2 independent geometric, VJP, and causal reconstruction audit."""
    rows = meta["rows"]
    n_items = len(rows)
    n_quads = n_items // 4
    if is_basil:
        # Use t=0.50 (ti=1) as the primary mid-diffusion slice matching VJP & causal patches
        h_win = arrs["h_win"][:, 1, :, :, :].astype(np.float64)  # (N, 6, W, D)
        logits_v = arrs["logits_v"][:, 1, :, :].astype(np.float64)  # (N, 6, 3)
        logits_fin = logits_v[:, -1, :]
        vjp_last = arrs["vjp_t50"].astype(np.float64)  # (N, 6, D)
        pert_vpos = 1
    else:
        h_win = arrs["h_win"].astype(np.float64)  # (N, V, W, D)
        logits_v = arrs["logits_v"].astype(np.float64)  # (N, V, 3)
        logits_fin = arrs["logits_final"].astype(np.float64)  # (N, 3)
        vjp_last = arrs["vjp_last"].astype(np.float64)  # (N, V, D)
        pert_vpos = int(arrs["pert_visit_idx"][0])

    has_vjp = arrs["has_vjp"].astype(bool)
    n_v = h_win.shape[1]

    # Behavioral edge classification on verified quads
    pol_classes = Counter()
    rw_classes = Counter()
    slot_acc_num = 0
    slot_acc_den = 0
    for q in range(n_quads):
        base = q * 4
        sl_rows = {rows[base + k]["slot"]: (base + k, rows[base + k]) for k in range(4)}
        for sl, (idx, it) in sl_rows.items():
            pred = _pred_label_from_logits(logits_fin[idx])
            if pred == it["label"]:
                slot_acc_num += 1
            slot_acc_den += 1
        for u_s, w_s in (("orig_sat", "orig_unsat"), ("rewrite_sat", "rewrite_unsat")):
            ui, ur = sl_rows[u_s]
            wi, wr = sl_rows[w_s]
            pol_classes[
                classify_behavioral_edge(
                    ur["label"], wr["label"],
                    _pred_label_from_logits(logits_fin[ui]),
                    _pred_label_from_logits(logits_fin[wi]),
                    "polarity",
                )
            ] += 1
        for u_s, w_s in (("orig_sat", "rewrite_sat"), ("orig_unsat", "rewrite_unsat")):
            ui, ur = sl_rows[u_s]
            wi, wr = sl_rows[w_s]
            rw_classes[
                classify_behavioral_edge(
                    ur["label"], wr["label"],
                    _pred_label_from_logits(logits_fin[ui]),
                    _pred_label_from_logits(logits_fin[wi]),
                    "rewrite",
                )
            ] += 1

    # Geometric + VJP reconstruction audit across ranks 4 and 8 (centered & uncentered)
    recon_by_rank: dict[str, Any] = {}
    for center in (True, False):
        c_tag = "centered" if center else "uncentered"
        for rank in (4, 8):
            res_e: list[float] = []
            nmse_l: list[float] = []
            supp_l: list[float] = []
            gap_l: list[float] = []
            sh_l: list[float] = []
            vjp_cap_l: list[float] = []
            cf_vjp_cap_l: list[float] = []

            # Sample up to 64 quads deterministically for split-half stability diagnostic; compute exact recon on all
            for q in range(n_quads):
                base = q * 4
                do_sh = center and (q < 64)
                for k in range(4):
                    idx = base + k
                    for v in range(n_v):
                        fr = estimate_subspace_frame(h_win[idx, v], rank, center=center, compute_split_half=do_sh)
                        res_e.append(fr.residual_energy_frac)
                        nmse_l.append(fr.normalized_mse)
                        supp_l.append(fr.support_ratio)
                        sv = fr.singular_values
                        if len(sv) > rank and sv[rank] > 1e-12:
                            gap_l.append(float(sv[rank - 1] / sv[rank]))
                        if fr.split_half_min_retention is not None:
                            sh_l.append(fr.split_half_min_retention)
                        if has_vjp[idx]:
                            g = vjp_last[idx, v]
                            gn2 = float(np.dot(g, g))
                            if gn2 > 1e-20:
                                pg = fr.frame.T @ g
                                vjp_cap_l.append(float(np.dot(pg, pg) / gn2))
                # Linear VJP counterfactual alignment at pert_vpos on orig_sat -> orig_unsat
                if center and has_vjp[base]:
                    fr_sat = estimate_subspace_frame(h_win[base, pert_vpos], rank, center=True, compute_split_half=False)
                    d_cf = h_win[base + 1, pert_vpos, -1] - h_win[base, pert_vpos, -1]
                    g_sat = vjp_last[base, pert_vpos]
                    full_lin = float(np.dot(g_sat, d_cf))
                    proj_lin = float(np.dot(g_sat, fr_sat.frame @ (fr_sat.frame.T @ d_cf)))
                    if abs(full_lin) > 1e-6:
                        cf_vjp_cap_l.append(abs(proj_lin) / abs(full_lin))

            recon_by_rank[f"{c_tag}_rank_{rank}"] = {
                "n_frames": len(res_e),
                "residual_energy_frac_mean": float(np.mean(res_e)),
                "residual_energy_frac_p50": float(np.median(res_e)),
                "normalized_mse_mean": float(np.mean(nmse_l)),
                "normalized_mse_p50": float(np.median(nmse_l)),
                "support_ratio_p10": float(np.quantile(supp_l, 0.10)),
                "support_ratio_p50": float(np.median(supp_l)),
                "support_pass_rate": float(np.mean(np.asarray(supp_l) >= DEFAULT_SUPPORT_FLOOR)),
                "spectral_gap_sr_over_sr1_p50": float(np.median(gap_l)) if gap_l else None,
                "split_half_stability_diag_p50": float(np.median(sh_l)) if sh_l else None,
                "split_half_note": "STABILITY_DIAGNOSTIC_ONLY_NOT_NOISE_CERTIFICATE",
                "vjp_energy_captured_by_frame_mean": float(np.mean(vjp_cap_l)) if vjp_cap_l else None,
                "vjp_energy_captured_by_frame_p50": float(np.median(vjp_cap_l)) if vjp_cap_l else None,
                "cf_vjp_linear_capture_ratio_p50": float(np.median(cf_vjp_cap_l)) if cf_vjp_cap_l else None,
            }

    # Genuine nonlinear causal counterfactual patching reconstruction fidelity
    pert_mask = arrs["pert_has"].astype(bool)
    causal_recon: dict[str, Any] = {"n_patched_quads": int(pert_mask.sum())}
    if int(pert_mask.sum()) >= 2:
        dm_full = arrs["pert_dm_full"][pert_mask].astype(np.float64)
        dm_r4p = arrs["pert_dm_r4_proj"][pert_mask].astype(np.float64)
        dm_r4o = arrs["pert_dm_r4_orth"][pert_mask].astype(np.float64)
        dm_r8p = arrs["pert_dm_r8_proj"][pert_mask].astype(np.float64)
        dm_r8o = arrs["pert_dm_r8_orth"][pert_mask].astype(np.float64)
        var_full = max(float(np.var(dm_full)), 1e-12)

        def _corr(a: np.ndarray, b: np.ndarray) -> float:
            if np.std(a) < 1e-12 or np.std(b) < 1e-12:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        def _sign_agree(a: np.ndarray, b: np.ndarray) -> float:
            nz = np.abs(a) > 1e-4
            if not np.any(nz):
                return 0.0
            return float(np.mean(np.sign(a[nz]) == np.sign(b[nz])))

        causal_recon.update(
            {
                "full_patch_abs_dm_mean": float(np.mean(np.abs(dm_full))),
                "full_patch_abs_dm_p50": float(np.median(np.abs(dm_full))),
                "rank_4": {
                    "cf_delta_energy_in_frame_mean": float(np.mean(arrs["pert_cf_r4_energy_frac"][pert_mask])) if "pert_cf_r4_energy_frac" in arrs else None,
                    "proj_abs_dm_mean": float(np.mean(np.abs(dm_r4p))),
                    "orth_abs_dm_mean": float(np.mean(np.abs(dm_r4o))),
                    "proj_corr_with_full": _corr(dm_full, dm_r4p),
                    "orth_corr_with_full": _corr(dm_full, dm_r4o),
                    "proj_sign_agreement": _sign_agree(dm_full, dm_r4p),
                    "orth_sign_agreement": _sign_agree(dm_full, dm_r4o),
                    "proj_causal_r2": float(1.0 - np.var(dm_full - dm_r4p) / var_full),
                    "orth_causal_r2": float(1.0 - np.var(dm_full - dm_r4o) / var_full),
                },
                "rank_8": {
                    "cf_delta_energy_in_frame_mean": float(np.mean(arrs["pert_cf_r8_energy_frac"][pert_mask])) if "pert_cf_r8_energy_frac" in arrs else None,
                    "proj_abs_dm_mean": float(np.mean(np.abs(dm_r8p))),
                    "orth_abs_dm_mean": float(np.mean(np.abs(dm_r8o))),
                    "proj_corr_with_full": _corr(dm_full, dm_r8p),
                    "orth_corr_with_full": _corr(dm_full, dm_r8o),
                    "proj_sign_agreement": _sign_agree(dm_full, dm_r8p),
                    "orth_sign_agreement": _sign_agree(dm_full, dm_r8o),
                    "proj_causal_r2": float(1.0 - np.var(dm_full - dm_r8p) / var_full),
                    "orth_causal_r2": float(1.0 - np.var(dm_full - dm_r8o) / var_full),
                },
            }
        )
        if "pert_dm_vjp_check" in arrs:
            vc_act = arrs["pert_dm_vjp_check"][pert_mask].astype(np.float64)
            vc_pred = arrs["pert_vjp_pred_check"][pert_mask].astype(np.float64)
            nz = np.abs(vc_pred) > 1e-4
            causal_recon["vjp_exactness_verification"] = {
                "n_verified": int(np.sum(nz)),
                "pearson_r": _corr(vc_act[nz], vc_pred[nz]) if int(np.sum(nz)) >= 2 else None,
                "sign_agreement": _sign_agree(vc_act[nz], vc_pred[nz]) if int(np.sum(nz)) >= 1 else None,
                "median_abs_ratio_actual_over_pred": float(np.median(np.abs(vc_act[nz]) / np.abs(vc_pred[nz]))) if int(np.sum(nz)) >= 1 else None,
                "mean_abs_actual_dm": float(np.mean(np.abs(vc_act[nz]))) if int(np.sum(nz)) >= 1 else None,
                "mean_abs_vjp_pred_dm": float(np.mean(np.abs(vc_pred[nz]))) if int(np.sum(nz)) >= 1 else None,
            }

    return {
        "n_quads": n_quads,
        "n_items": n_items,
        "terminal_slot_accuracy": float(slot_acc_num / max(slot_acc_den, 1)),
        "polarity_edge_classes": dict(pol_classes),
        "rewrite_edge_classes": dict(rw_classes),
        "reconstruction_by_rank": recon_by_rank,
        "causal_counterfactual_patching": causal_recon,
    }


def _build_cycle_tables(
    arrs: dict[str, np.ndarray],
    meta: dict[str, Any],
    *,
    rank: int,
    center: bool = True,
    is_basil: bool = False,
    emp_proxy: tuple[dict[int, np.ndarray], dict[int, np.ndarray]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build per-cycle feature tables strictly separating:
      - `polarity_verified`: verified label-change polarity-visit rectangles
      - `polarity_all_unfiltered`: all polarity-visit rectangles (includes C4 & parity collisions for forensics!)
      - `rewrite_preserved`: verified label-preserving rewrite-visit rectangles
      - `within_visit_4slot`: within-visit 4-slot counterfactual quad cycles
      - `physical_within_forward`: single-play overlapping token-window x visit rectangles (NO cross-condition!)
    """
    rows = meta["rows"]
    n_items = len(rows)
    n_quads = n_items // 4
    if is_basil:
        h_win = arrs["h_win"][:, 1, :, :, :].astype(np.float64)  # (N, 6, W, D)
        logits_v = arrs["logits_v"][:, 1, :, :].astype(np.float64)  # (N, 6, 3)
        logits_fin = logits_v[:, -1, :]
        vjp_last = arrs["vjp_t50"].astype(np.float64)  # (N, 6, D)
        visits = [0, 1, 2, 3, 4, 5]
    else:
        h_win = arrs["h_win"].astype(np.float64)  # (N, V, W, D)
        logits_v = arrs["logits_v"].astype(np.float64)
        logits_fin = arrs["logits_final"].astype(np.float64)
        vjp_last = arrs["vjp_last"].astype(np.float64)
        visits = [int(x) for x in arrs["visits"]]

    has_vjp = arrs["has_vjp"].astype(bool)
    seq_lens = arrs["seq_lens"].astype(np.int32) if "seq_lens" in arrs else np.zeros((n_items,), dtype=np.int32)
    n_v = h_win.shape[1]
    margins_v = logits_v[:, :, 0] - logits_v[:, :, 1]
    margins_fin = logits_fin[:, 0] - logits_fin[:, 1]

    # Precompute rank-r frames for every (item, visit) once
    frames: list[list[Any]] = []
    for i in range(n_items):
        row_f = []
        for v in range(n_v):
            row_f.append(estimate_subspace_frame(h_win[i, v], rank, center=center, compute_split_half=False))
        frames.append(row_f)

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    pol_ver: list[dict[str, Any]] = []
    pol_all: list[dict[str, Any]] = []
    rw_rows: list[dict[str, Any]] = []
    wv4_rows: list[dict[str, Any]] = []
    phys_rows: list[dict[str, Any]] = []

    A_map, b_map = emp_proxy if emp_proxy is not None else (None, None)

    for q in range(n_quads):
        base = q * 4
        sl_idx = {rows[base + k]["slot"]: base + k for k in range(4)}
        rid = rows[base]["root_id"]
        fam = rows[base]["family"]
        subtask = rows[base]["subtask"]

        # 1) Cross-condition polarity & rewrite visit rectangles
        pair_specs = [
            ("polarity", "orig_sat", "orig_unsat"),
            ("polarity", "rewrite_sat", "rewrite_unsat"),
            ("rewrite", "orig_sat", "rewrite_sat"),
            ("rewrite", "orig_unsat", "rewrite_unsat"),
        ]
        for kind, u_sl, w_sl in pair_specs:
            ui, wi = sl_idx[u_sl], sl_idx[w_sl]
            lu, lw = rows[ui]["label"], rows[wi]["label"]
            pu, pw = _pred_label_from_logits(logits_fin[ui]), _pred_label_from_logits(logits_fin[wi])
            beh_cls = classify_behavioral_edge(lu, lw, pu, pw, kind)
            verified_change = (lu != lw) if kind == "polarity" else (lu == lw)

            dm_fin = float(margins_fin[wi] - margins_fin[ui])
            abs_dm_fin = abs(dm_fin)
            # Gold-directed semantic shift: positive ONLY when margin moves in the true label direction!
            gold_dir = _label_sign(lw) - _label_sign(lu)  # -2 for ACTIVE->VOID, +2 for VOID->ACTIVE, 0 for constant
            if abs(gold_dir) > 0:
                correct_sem_shift = float(np.sign(gold_dir) * dm_fin)
            else:
                correct_sem_shift = 0.0
            is_correct_flip = 1.0 if beh_cls == "correct_semantic_flip" else 0.0
            is_spurious_rw_flip = 1.0 if beh_cls == "rewrite_spurious_flip" else 0.0

            for v in range(n_v - 1):
                nodes = [frames[ui][v], frames[ui][v + 1], frames[wi][v + 1], frames[wi][v]]
                q90 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=JULY_LINEAGE_FLOOR)
                adm95 = bool(q90["supported"] and q90["min_edge_retention"] >= ASTRA_LINEAGE_FLOOR)

                hu0, hu1 = h_win[ui, v, -1], h_win[ui, v + 1, -1]
                hw0, hw1 = h_win[wi, v, -1], h_win[wi, v + 1, -1]
                end_cos = 0.5 * (_cos(hu0, hw0) + _cos(hu1, hw1))
                dh_norm = 0.5 * (float(np.linalg.norm(hw0 - hu0)) + float(np.linalg.norm(hw1 - hu1)))
                seq_len_diff = abs(int(seq_lens[wi]) - int(seq_lens[ui]))

                # Actual neural VJP control features
                if has_vjp[ui] and has_vjp[wi]:
                    gu0, gu1 = vjp_last[ui, v], vjp_last[ui, v + 1]
                    gw0, gw1 = vjp_last[wi, v], vjp_last[wi, v + 1]
                    vjp_norm_mean = 0.25 * (
                        float(np.linalg.norm(gu0)) + float(np.linalg.norm(gu1))
                        + float(np.linalg.norm(gw0)) + float(np.linalg.norm(gw1))
                    )
                    s_vjp0 = float(np.dot(0.5 * (gu0 + gw0), hw0 - hu0))
                    s_vjp1 = float(np.dot(0.5 * (gu1 + gw1), hw1 - hu1))
                    vjp_lin_v0 = abs(s_vjp0)
                    vjp_lin_v1 = abs(s_vjp1)
                    vjp_lin_pred_abs = 0.5 * (vjp_lin_v0 + vjp_lin_v1)
                    vjp_lin_step_diff = abs(vjp_lin_v1 - vjp_lin_v0)
                    vjp_lin_signed_gold = float(np.sign(gold_dir) * 0.5 * (s_vjp0 + s_vjp1)) if abs(gold_dir) > 0 else 0.0
                    vjp_cos = 0.5 * (_cos(gu0, gw0) + _cos(gu1, gw1))
                    vjp_cap = 0.25 * sum(
                        float(np.dot(fr.frame.T @ g, fr.frame.T @ g) / max(float(np.dot(g, g)), 1e-20))
                        for fr, g in ((frames[ui][v], gu0), (frames[ui][v + 1], gu1), (frames[wi][v + 1], gw1), (frames[wi][v], gw0))
                    )
                else:
                    vjp_norm_mean = 0.0
                    vjp_lin_pred_abs = 0.0
                    vjp_lin_step_diff = 0.0
                    vjp_lin_signed_gold = 0.0
                    vjp_cos = 0.0
                    vjp_cap = 0.0

                # Separate empirical transition proxy features (ONLY used in SEPARATE_EMPIRICAL_TRANSITION_PROXY_ARM)
                if A_map is not None and b_map is not None:
                    pu1 = hu0 @ A_map[v] + b_map[v]
                    pw1 = hw0 @ A_map[v] + b_map[v]
                    proxy_err = float(np.linalg.norm((hw1 - pw1) - (hu1 - pu1)))
                    proxy_cos = _cos(hw1 - pw1, hu1 - pu1)
                else:
                    proxy_err = 0.0
                    proxy_cos = 0.0

                dm_v0 = float(margins_v[wi, v] - margins_v[ui, v])
                dm_v1 = float(margins_v[wi, v + 1] - margins_v[ui, v + 1])
                abs_dm_visit_step = abs(dm_v1 - dm_v0)
                abs_dm_visit_end = abs(dm_v1)

                nmses = [n.normalized_mse for n in nodes]
                reses = [n.residual_energy_frac for n in nodes]

                rec = {
                    "root_id": rid,
                    "family": fam,
                    "subtask": subtask,
                    "edge_kind": kind,
                    "pair_name": f"{u_sl}_to_{w_sl}",
                    "visit_pair": f"v{visits[v]}_to_v{visits[v+1]}",
                    "label_u": lu,
                    "label_w": lw,
                    "pred_u": pu,
                    "pred_w": pw,
                    "behavioral_class": beh_cls,
                    "verified_edge": int(verified_change),
                    "has_vjp": int(has_vjp[ui] and has_vjp[wi]),
                    # Targets
                    "target_abs_dm_final": abs_dm_fin,
                    "target_abs_dm_visit_step": abs_dm_visit_step,
                    "target_abs_dm_visit_end": abs_dm_visit_end,
                    "target_correct_sem_shift": correct_sem_shift,
                    "target_correct_flip_binary": is_correct_flip,
                    "target_spurious_rw_flip_binary": is_spurious_rw_flip,
                    # Control 1: Local overlap
                    "min_edge_retention": q90["min_edge_retention"],
                    "mean_edge_lineage": q90["mean_edge_lineage"],
                    "endpoint_cos_sim": end_cos,
                    "endpoint_delta_norm": dh_norm,
                    # Control 2: Actual neural VJP
                    "vjp_norm_mean": vjp_norm_mean,
                    "vjp_lin_pred_abs": vjp_lin_pred_abs,
                    "vjp_lin_step_diff": vjp_lin_step_diff,
                    "vjp_lin_signed_gold": vjp_lin_signed_gold,
                    "vjp_cos_sim": vjp_cos,
                    "vjp_frame_energy_cap": vjp_cap,
                    "seq_len_diff": float(seq_len_diff),
                    "same_seq_len": int(seq_len_diff == 0),
                    # Separate empirical transition proxy arm ONLY
                    "proxy_trans_err": proxy_err,
                    "proxy_trans_cos": proxy_cos,
                    # Control 4: Reconstruction error
                    "recon_nmse_mean": float(np.mean(nmses)),
                    "recon_resid_energy_mean": float(np.mean(reses)),
                    "recon_nmse_max": float(np.max(nmses)),
                    "recon_nmse_diff": abs(float(nmses[0] + nmses[1] - nmses[2] - nmses[3])) * 0.5,
                    # Holonomy features
                    "hol_identity_loss": q90["identity_loss"],
                    "hol_frobenius_loss": q90["frobenius_loss"],
                    "hol_max_angle_deg": 180.0 if q90["orientation_reversing"] else float(q90["max_canonical_angle_deg"]),
                    "hol_geodesic_deg": 180.0 if q90["orientation_reversing"] else float(q90["geodesic_angle_deg"]),
                    "hol_orientation_reversing": int(q90["orientation_reversing"]),
                    "hol_orientation_budget_deg": q90["orientation_budget_deg"],
                    "hol_liveness": q90["orientation_liveness_status"],
                    "supported": int(q90["supported"]),
                    "admitted_090": int(q90["admitted"]),
                    "admitted_095": int(adm95),
                }
                if kind == "polarity":
                    pol_all.append(rec)
                    if verified_change:
                        pol_ver.append(rec)
                else:
                    if verified_change:
                        rw_rows.append(rec)

        # 2) Within-visit 4-slot counterfactual quad cycle: orig_sat -> orig_unsat -> rewrite_unsat -> rewrite_sat
        i_os, i_ou = sl_idx["orig_sat"], sl_idx["orig_unsat"]
        i_rs, i_ru = sl_idx["rewrite_sat"], sl_idx["rewrite_unsat"]
        if rows[i_os]["label"] != rows[i_ou]["label"]:
            ld_pol = abs(int(seq_lens[i_ou]) - int(seq_lens[i_os]))
            ld_rw = abs(int(seq_lens[i_rs]) - int(seq_lens[i_os]))
            for v in range(n_v):
                nodes = [frames[i_os][v], frames[i_ou][v], frames[i_ru][v], frames[i_rs][v]]
                q90 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=JULY_LINEAGE_FLOOR)
                adm95_w = bool(q90["supported"] and q90["min_edge_retention"] >= ASTRA_LINEAGE_FLOOR)
                dh_pol = h_win[i_ou, v, -1] - h_win[i_os, v, -1]
                dh_rw = h_win[i_rs, v, -1] - h_win[i_os, v, -1]
                g_os = vjp_last[i_os, v] if has_vjp[i_os] else np.zeros_like(dh_pol)
                wv4_rows.append(
                    {
                        "root_id": rid,
                        "family": fam,
                        "subtask": subtask,
                        "visit_pair": f"v{visits[v]}",
                        "target_abs_dm_final": 0.5 * (abs(float(margins_fin[i_ou] - margins_fin[i_os])) + abs(float(margins_fin[i_ru] - margins_fin[i_rs]))),
                        "target_rw_dm_final": 0.5 * (abs(float(margins_fin[i_rs] - margins_fin[i_os])) + abs(float(margins_fin[i_ru] - margins_fin[i_ou]))),
                        "min_edge_retention": q90["min_edge_retention"],
                        "mean_edge_lineage": q90["mean_edge_lineage"],
                        "endpoint_delta_pol": float(np.linalg.norm(dh_pol)),
                        "endpoint_delta_rw": float(np.linalg.norm(dh_rw)),
                        "vjp_norm_mean": float(np.linalg.norm(g_os)),
                        "vjp_lin_pol": abs(float(np.dot(g_os, dh_pol))),
                        "vjp_lin_rw": abs(float(np.dot(g_os, dh_rw))),
                        "len_diff_pol": float(ld_pol),
                        "len_diff_rw": float(ld_rw),
                        "recon_nmse_mean": float(np.mean([n.normalized_mse for n in nodes])),
                        "recon_resid_energy_mean": float(np.mean([n.residual_energy_frac for n in nodes])),
                        "hol_identity_loss": q90["identity_loss"],
                        "hol_frobenius_loss": q90["frobenius_loss"],
                        "hol_max_angle_deg": 180.0 if q90["orientation_reversing"] else float(q90["max_canonical_angle_deg"]),
                        "hol_geodesic_deg": 180.0 if q90["orientation_reversing"] else float(q90["geodesic_angle_deg"]),
                        "hol_orientation_reversing": int(q90["orientation_reversing"]),
                        "hol_liveness": q90["orientation_liveness_status"],
                        "supported": int(q90["supported"]),
                        "admitted_090": int(q90["admitted"]),
                        "admitted_095": int(adm95_w),
                    }
                )

        # 3) Physical within-forward paths (NO cross-condition stitching):
        #    Inside `orig_sat`, overlapping token windows [0..12] vs [4..16] across adjacent visits (v, v+1)
        idx_p = i_os
        fe = [estimate_subspace_frame(h_win[idx_p, v, 0:12, :], rank, center=center, compute_split_half=False) for v in range(n_v)]
        fl = [estimate_subspace_frame(h_win[idx_p, v, 4:16, :], rank, center=center, compute_split_half=False) for v in range(n_v)]
        for v in range(n_v - 1):
            nodes = [fe[v], fe[v + 1], fl[v + 1], fl[v]]
            q90 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=JULY_LINEAGE_FLOOR)
            adm95_p = bool(q90["supported"] and q90["min_edge_retention"] >= ASTRA_LINEAGE_FLOOR)
            dm_step = abs(float(margins_v[idx_p, v + 1] - margins_v[idx_p, v]))
            if has_vjp[idx_p]:
                gv0, gv1 = vjp_last[idx_p, v], vjp_last[idx_p, v + 1]
                vjp_nm = 0.5 * (float(np.linalg.norm(gv0)) + float(np.linalg.norm(gv1)))
                vjp_lp = abs(float(np.dot(gv0, h_win[idx_p, v + 1, -1] - h_win[idx_p, v, -1])))
                vjp_c = _cos(gv0, gv1)
            else:
                vjp_nm, vjp_lp, vjp_c = 0.0, 0.0, 0.0
            phys_rows.append(
                {
                    "root_id": rid,
                    "family": fam,
                    "subtask": subtask,
                    "visit_pair": f"v{visits[v]}_to_v{visits[v+1]}",
                    "target_abs_dm_visit_step": dm_step,
                    "min_edge_retention": q90["min_edge_retention"],
                    "mean_edge_lineage": q90["mean_edge_lineage"],
                    "endpoint_cos_sim": _cos(h_win[idx_p, v, -1], h_win[idx_p, v + 1, -1]),
                    "vjp_norm_mean": vjp_nm,
                    "vjp_lin_pred_abs": vjp_lp,
                    "vjp_cos_sim": vjp_c,
                    "recon_nmse_mean": float(np.mean([n.normalized_mse for n in nodes])),
                    "recon_resid_energy_mean": float(np.mean([n.residual_energy_frac for n in nodes])),
                    "hol_identity_loss": q90["identity_loss"],
                    "hol_frobenius_loss": q90["frobenius_loss"],
                    "hol_max_angle_deg": 180.0 if q90["orientation_reversing"] else float(q90["max_canonical_angle_deg"]),
                    "hol_geodesic_deg": 180.0 if q90["orientation_reversing"] else float(q90["geodesic_angle_deg"]),
                    "hol_orientation_reversing": int(q90["orientation_reversing"]),
                    "hol_liveness": q90["orientation_liveness_status"],
                    "supported": int(q90["supported"]),
                    "admitted_090": int(q90["admitted"]),
                    "admitted_095": int(adm95_p),
                }
            )

    return {
        "polarity_verified": pol_ver,
        "polarity_all_unfiltered": pol_all,
        "rewrite_preserved": rw_rows,
        "within_visit_4slot": wv4_rows,
        "physical_within_forward": phys_rows,
    }


def _summarize_frozen_gates(
    rows: list[dict[str, Any]],
    *,
    rank: int,
    ambient_dim: int,
    seed: int,
) -> dict[str, Any]:
    """Task 4 frozen certificate stack + matched flat noise null."""
    n = len(rows)
    if n == 0:
        return {"n_cycles": 0, "status": "EMPTY"}
    n_roots = len({r["root_id"] for r in rows})
    n_supp = sum(int(r["supported"]) for r in rows)
    n_adm90 = sum(int(r["admitted_090"]) for r in rows)
    n_adm95 = sum(int(r["admitted_095"]) for r in rows)
    rets = [float(r["min_edge_retention"]) for r in rows]
    ids = [float(r["hol_identity_loss"]) for r in rows]
    live_counts = Counter(r["hol_liveness"] for r in rows)
    null_res = matched_flat_noise_null(
        rank=rank,
        ambient_dim=ambient_dim,
        perimeter=4,
        target_min_retention=float(np.median(rets)),
        sample_size=min(n_roots, 256),
        replicates=192,
        seed=seed,
    )
    status = "DORMANT_ZERO_ELIGIBLE_CYCLES" if n_adm90 == 0 else ("ADMITTED_095" if n_adm95 > 0 else "ADMITTED_090_ONLY")
    return {
        "n_cycles": n,
        "n_unique_roots": n_roots,
        "n_supported": n_supp,
        "n_admitted_090": n_adm90,
        "n_admitted_095": n_adm95,
        "admitted_090_frac": float(n_adm90 / n),
        "admitted_095_frac": float(n_adm95 / n),
        "min_edge_retention_p50": float(np.median(rets)),
        "min_edge_retention_p90": float(np.quantile(rets, 0.90)),
        "min_edge_retention_max": float(max(rets)),
        "identity_loss_mean": float(np.mean(ids)),
        "identity_loss_p50": float(np.median(ids)),
        "orientation_liveness_counts": dict(live_counts),
        "matched_noise_null": null_res,
        "exceeds_null_cohort_p95": bool(float(np.mean(ids)) > null_res["cohort_mean_identity_loss"]["p95"]),
        "status": status,
    }


def _visit_grouped_leakage_diagnostic(
    rows: list[dict[str, Any]],
    *,
    baseline_numeric: list[str],
    baseline_categorical: list[str],
    holonomy_numeric: list[str],
    target_field: str,
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Deliberate BAD-PRACTICE ablation grouping by individual row instead of root_id (INT-4 forensics)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    def _run(num_f: list[str]) -> np.ndarray:
        fields = list(num_f) + list(baseline_categorical)
        tbl = np.empty((len(rows), len(fields)), dtype=object)
        for ri, r in enumerate(rows):
            for ci, f in enumerate(fields):
                tbl[ri, ci] = float(r[f]) if ci < len(num_f) else str(r[f])
        y = np.asarray([float(r[target_field]) for r in rows], dtype=np.float64)
        preds = np.empty(len(rows), dtype=np.float64)
        kf = KFold(n_splits=5, shuffle=True, random_state=20261231)
        for tr, te in kf.split(tbl):
            ct = ColumnTransformer(
                [("num", StandardScaler(), list(range(len(num_f)))),
                 ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(range(len(num_f), len(fields))))],
                remainder="drop",
            )
            pipe = Pipeline([("prep", ct), ("ridge", Ridge(alpha=alpha))])
            pipe.fit(tbl[tr], y[tr])
            preds[te] = pipe.predict(tbl[te])
        return preds

    pb = _run(baseline_numeric)
    pa = _run(baseline_numeric + holonomy_numeric)
    y = np.asarray([float(r[target_field]) for r in rows], dtype=np.float64)
    st = paired_root_bootstrap_sse(y, pb, pa, [r["root_id"] for r in rows], n_draws=2048, seed=20261231)
    st["warning"] = "DELIBERATE_VISIT_LEAKAGE_DIAGNOSTIC_ONLY_DO_NOT_USE_FOR_CERTIFICATION"
    return st


def _run_astra_rank2_on_qwen(arrs: dict[str, np.ndarray], meta: dict[str, Any], *, is_basil: bool = False) -> dict[str, Any]:
    """Direct bridge to Astra KDV-01: run Astra's exact rank-2 last-token contrast-plane squares on Qwen/30M/Basil."""
    h_last = (arrs["h_win"][:, 1, :, -1, :] if is_basil else arrs["h_win"][:, :, -1, :]).astype(np.float64)
    n_quads = len(h_last) // 4
    n_v = h_last.shape[1]
    d = h_last.shape[2]
    # Reorder slots into (2 context [orig, rewrite], 2 polarity [sat, unsat]):
    # SLOT_ORDER = (orig_sat=0, orig_unsat=1, rewrite_sat=2, rewrite_unsat=3) -> already (2, 2)!
    B = h_last.reshape(n_quads, 2, 2, n_v, d).transpose(0, 1, 3, 4, 2)  # (Q, 2, V, D, 2)
    supp = 0
    adm95 = 0
    adm90 = 0
    min_rets: list[float] = []
    for q in range(n_quads):
        fr = np.zeros((2, n_v, d, 2), dtype=np.float64)
        ok = np.zeros((2, n_v), dtype=bool)
        for c in range(2):
            for v in range(n_v):
                u, s, vt = np.linalg.svd(B[q, c, v], full_matrices=False)
                if s[0] > 0 and s[1] >= DEFAULT_SUPPORT_FLOOR * s[0]:
                    ok[c, v] = True
                fr[c, v] = u @ vt
        for v in range(n_v - 1):
            if not (ok[0, v] and ok[0, v + 1] and ok[1, v] and ok[1, v + 1]):
                continue
            supp += 1
            rec = loop_holonomy([fr[0, v], fr[0, v + 1], fr[1, v + 1], fr[1, v]])
            mr = rec.min_edge_retention
            min_rets.append(mr)
            if mr >= ASTRA_LINEAGE_FLOOR:
                adm95 += 1
            if mr >= JULY_LINEAGE_FLOOR:
                adm90 += 1
    return {
        "n_quads": n_quads,
        "total_squares": n_quads * (n_v - 1),
        "supported_squares": supp,
        "admitted_095": adm95,
        "admitted_090": adm90,
        "max_min_retention": float(max(min_rets)) if min_rets else 0.0,
        "median_min_retention": float(np.median(min_rets)) if min_rets else 0.0,
        "status": "DORMANT_ZERO_ELIGIBLE_CYCLES" if adm90 == 0 else "ADMITTED",
    }


def _audit_model_arm(
    arm_key: str,
    train_tag: str,
    dev_tag: str,
    cal_tag: str | None,
    fw: SealedReserveFirewall,
    root_pred_records: list[dict[str, Any]],
    failure_cases: list[dict[str, Any]],
) -> dict[str, Any] | None:
    is_basil = arm_key == "basil_1b"
    tr_loaded = _load_bank(arm_key, "train", train_tag, fw)
    dv_loaded = _load_bank(arm_key, "dev", dev_tag, fw)
    cal_loaded = _load_bank(arm_key, "cal", cal_tag, fw) if cal_tag else None
    if tr_loaded is None:
        return None

    tr_arrs, tr_meta = tr_loaded
    d_hid = int(tr_arrs["h_win"].shape[-1])

    # Fit separate empirical transition proxy on train last-token states ONLY
    tr_h_last = tr_arrs["h_win"][:, 1, :, -1, :] if is_basil else tr_arrs["h_win"][:, :, -1, :]
    emp_proxy = _fit_empirical_transition_proxy(tr_h_last)

    out: dict[str, Any] = {
        "arm_key": arm_key,
        "checkpoint": tr_meta["checkpoint"],
        "train_n_quads": tr_meta["n_quads"],
        "dev_n_quads": dv_loaded[1]["n_quads"] if dv_loaded else 0,
        "cal_n_quads": cal_loaded[1]["n_quads"] if cal_loaded else 0,
        "train_behavioral_and_reconstruction": _audit_behavioral_and_reconstruction(tr_arrs, tr_meta, is_basil=is_basil),
        "astra_rank2_bridge_train": _run_astra_rank2_on_qwen(tr_arrs, tr_meta, is_basil=is_basil),
    }
    if dv_loaded:
        out["dev_behavioral_and_reconstruction"] = _audit_behavioral_and_reconstruction(dv_loaded[0], dv_loaded[1], is_basil=is_basil)
        out["astra_rank2_bridge_dev"] = _run_astra_rank2_on_qwen(dv_loaded[0], dv_loaded[1], is_basil=is_basil)
    if cal_loaded:
        out["cal_behavioral_and_reconstruction"] = _audit_behavioral_and_reconstruction(cal_loaded[0], cal_loaded[1], is_basil=is_basil)

    base_4ctrl = [
        "min_edge_retention", "mean_edge_lineage", "endpoint_cos_sim", "endpoint_delta_norm",
        "vjp_norm_mean", "vjp_lin_pred_abs", "vjp_lin_step_diff", "vjp_cos_sim", "vjp_frame_energy_cap",
        "recon_nmse_mean", "recon_resid_energy_mean", "recon_nmse_max", "recon_nmse_diff",
    ]
    base_no_recon = [
        "min_edge_retention", "mean_edge_lineage", "endpoint_cos_sim", "endpoint_delta_norm",
        "vjp_norm_mean", "vjp_lin_pred_abs", "vjp_lin_step_diff", "vjp_cos_sim", "vjp_frame_energy_cap",
    ]
    base_proxy_arm = [
        "min_edge_retention", "mean_edge_lineage", "endpoint_cos_sim", "endpoint_delta_norm",
        "proxy_trans_err", "proxy_trans_cos",
        "recon_nmse_mean", "recon_resid_energy_mean", "recon_nmse_max", "recon_nmse_diff",
    ]
    base_phys = [
        "min_edge_retention", "mean_edge_lineage", "endpoint_cos_sim",
        "vjp_norm_mean", "vjp_lin_pred_abs", "vjp_cos_sim",
        "recon_nmse_mean", "recon_resid_energy_mean",
    ]
    hol_feats = ["hol_identity_loss", "hol_frobenius_loss", "hol_max_angle_deg", "hol_geodesic_deg", "hol_orientation_reversing"]
    cat_clock = ["visit_pair"]

    ranks_out: dict[str, Any] = {}
    for rank in (4, 8):
        tr_tabs = _build_cycle_tables(tr_arrs, tr_meta, rank=rank, center=True, is_basil=is_basil, emp_proxy=emp_proxy)
        dv_tabs = _build_cycle_tables(dv_loaded[0], dv_loaded[1], rank=rank, center=True, is_basil=is_basil, emp_proxy=emp_proxy) if dv_loaded else None
        cal_tabs = _build_cycle_tables(cal_loaded[0], cal_loaded[1], rank=rank, center=True, is_basil=is_basil, emp_proxy=emp_proxy) if cal_loaded else None

        # Uncentered sensitivity table (train only for forensics!)
        tr_unc = _build_cycle_tables(tr_arrs, tr_meta, rank=rank, center=False, is_basil=is_basil, emp_proxy=emp_proxy)

        gates_train = {
            k: _summarize_frozen_gates(tr_tabs[k], rank=rank, ambient_dim=d_hid, seed=20261231 + rank * 17 + i)
            for i, k in enumerate(("polarity_verified", "rewrite_preserved", "within_visit_4slot", "physical_within_forward"))
        }
        gates_dev = (
            {
                k: _summarize_frozen_gates(dv_tabs[k], rank=rank, ambient_dim=d_hid, seed=20261231 + rank * 31 + i)
                for i, k in enumerate(("polarity_verified", "rewrite_preserved", "within_visit_4slot", "physical_within_forward"))
            }
            if dv_tabs
            else None
        )

        # Primary 4-control GroupKFold(root_id) on train (INT-4 pilot comparison)
        pol_tr = tr_tabs["polarity_verified"]
        rw_tr = tr_tabs["rewrite_preserved"]
        phys_tr = tr_tabs["physical_within_forward"]

        # Targets: (1) final margin flip |dm_final|, (2) per-visit margin step |dm_v1 - dm_v0|,
        #          (3) gold-directed correct semantic shift, (4) binary correct_semantic_flip
        reg_train: dict[str, Any] = {}
        for tgt in ("target_abs_dm_final", "target_abs_dm_visit_step", "target_correct_sem_shift", "target_correct_flip_binary"):
            r_full = evaluate_four_control_regression(
                pol_tr,
                baseline_numeric=base_4ctrl,
                baseline_categorical=cat_clock,
                holonomy_numeric=hol_feats,
                target_field=tgt,
                n_perm=64,
                n_boot=2048,
                seed=20261231 + rank,
            )
            r_norecon = evaluate_four_control_regression(
                pol_tr,
                baseline_numeric=base_no_recon,
                baseline_categorical=cat_clock,
                holonomy_numeric=hol_feats,
                target_field=tgt,
                n_perm=64,
                n_boot=2048,
                seed=20261231 + rank + 100,
            )
            reg_train[f"polarity_{tgt}_4control"] = _clean_reg(r_full)
            reg_train[f"polarity_{tgt}_omit_recon_ablation"] = _clean_reg(r_norecon)

            # Save root-level predictions for primary target on rank 4 and rank 8
            if tgt == "target_abs_dm_final":
                pb = r_full["_pred_base"]
                pa = r_full["_pred_aug"]
                by_r: dict[str, list[int]] = defaultdict(list)
                for ii, row in enumerate(pol_tr):
                    by_r[row["root_id"]].append(ii)
                for rid, idxs in sorted(by_r.items()):
                    y_r = [pol_tr[ii][tgt] for ii in idxs]
                    b_r = [float(pb[ii]) for ii in idxs]
                    a_r = [float(pa[ii]) for ii in idxs]
                    sse_b = float(sum((y - b) ** 2 for y, b in zip(y_r, b_r)))
                    sse_a = float(sum((y - a) ** 2 for y, a in zip(y_r, a_r)))
                    root_pred_records.append(
                        {
                            "arm_key": arm_key,
                            "split": "train_oof",
                            "rank": rank,
                            "edge_kind": "polarity_verified",
                            "root_id": rid,
                            "family": pol_tr[idxs[0]]["family"],
                            "subtask": pol_tr[idxs[0]]["subtask"],
                            "behavioral_class_orig": pol_tr[idxs[0]]["behavioral_class"],
                            "n_cycles": len(idxs),
                            "target_mean": float(np.mean(y_r)),
                            "pred_base_mean": float(np.mean(b_r)),
                            "pred_aug_mean": float(np.mean(a_r)),
                            "root_sse_base": sse_b,
                            "root_sse_aug": sse_a,
                            "root_delta_sse": sse_b - sse_a,
                            "min_edge_retention_p50": float(np.median([pol_tr[ii]["min_edge_retention"] for ii in idxs])),
                            "hol_identity_loss_mean": float(np.mean([pol_tr[ii]["hol_identity_loss"] for ii in idxs])),
                            "n_admitted_090": sum(int(pol_tr[ii]["admitted_090"]) for ii in idxs),
                        }
                    )

        # Rewrite control regression on train
        for tgt in ("target_abs_dm_final", "target_abs_dm_visit_step", "target_spurious_rw_flip_binary"):
            reg_train[f"rewrite_{tgt}_4control"] = _clean_reg(
                evaluate_four_control_regression(
                    rw_tr,
                    baseline_numeric=base_4ctrl,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field=tgt,
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 200,
                )
            )
            reg_train[f"rewrite_{tgt}_omit_recon_ablation"] = _clean_reg(
                evaluate_four_control_regression(
                    rw_tr,
                    baseline_numeric=base_no_recon,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field=tgt,
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 250,
                )
            )

        # Physical within-forward path regression on train
        reg_train["physical_within_forward_4control"] = _clean_reg(
            evaluate_four_control_regression(
                phys_tr,
                baseline_numeric=base_phys,
                baseline_categorical=cat_clock,
                holonomy_numeric=hol_feats,
                target_field="target_abs_dm_visit_step",
                n_perm=64,
                n_boot=2048,
                seed=20261231 + rank + 300,
            )
        )

        # INT-4 Forensics ablations on primary target (`target_abs_dm_final` AND `target_abs_dm_visit_step`):
        forensics = {
            "visit_grouped_leakage_pol_final": _visit_grouped_leakage_diagnostic(
                pol_tr, baseline_numeric=base_4ctrl, baseline_categorical=cat_clock, holonomy_numeric=hol_feats, target_field="target_abs_dm_final"
            ),
            "visit_grouped_leakage_pol_final_omit_recon": _visit_grouped_leakage_diagnostic(
                pol_tr, baseline_numeric=base_no_recon, baseline_categorical=cat_clock, holonomy_numeric=hol_feats, target_field="target_abs_dm_final"
            ),
            "unfiltered_with_C4_pol_final_4control": _clean_reg(
                evaluate_four_control_regression(
                    tr_tabs["polarity_all_unfiltered"],
                    baseline_numeric=base_4ctrl,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field="target_abs_dm_final",
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 400,
                )
            ),
            "uncentered_frames_pol_final_4control": _clean_reg(
                evaluate_four_control_regression(
                    tr_unc["polarity_verified"],
                    baseline_numeric=base_4ctrl,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field="target_abs_dm_final",
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 450,
                )
            ),
            "SEPARATE_EMPIRICAL_TRANSITION_PROXY_ARM_pol_final": _clean_reg(
                evaluate_four_control_regression(
                    pol_tr,
                    baseline_numeric=base_proxy_arm,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field="target_abs_dm_final",
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 500,
                )
            ),
            "uncentered_gates_pol_verified": _summarize_frozen_gates(
                tr_unc["polarity_verified"], rank=rank, ambient_dim=d_hid, seed=20261231 + rank + 550
            ),
        }

        # Held-out root-disjoint generalizations (train -> dev, train -> cal) + family-disjoint generalization!
        heldout: dict[str, Any] = {}
        if dv_tabs:
            for tgt in ("target_abs_dm_final", "target_abs_dm_visit_step", "target_correct_sem_shift", "target_correct_flip_binary"):
                rd = evaluate_four_control_regression(
                    pol_tr,
                    test_rows=dv_tabs["polarity_verified"],
                    baseline_numeric=base_4ctrl,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field=tgt,
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 600,
                )
                heldout[f"train_to_dev_pol_{tgt}_4control"] = _clean_reg(rd)
                if tgt == "target_abs_dm_final":
                    pb, pa = rd["_pred_base"], rd["_pred_aug"]
                    pol_dv = dv_tabs["polarity_verified"]
                    by_r = defaultdict(list)
                    for ii, row in enumerate(pol_dv):
                        by_r[row["root_id"]].append(ii)
                    for rid, idxs in sorted(by_r.items()):
                        y_r = [pol_dv[ii][tgt] for ii in idxs]
                        b_r = [float(pb[ii]) for ii in idxs]
                        a_r = [float(pa[ii]) for ii in idxs]
                        sse_b = float(sum((y - b) ** 2 for y, b in zip(y_r, b_r)))
                        sse_a = float(sum((y - a) ** 2 for y, a in zip(y_r, a_r)))
                        root_pred_records.append(
                            {
                                "arm_key": arm_key,
                                "split": "dev_heldout",
                                "rank": rank,
                                "edge_kind": "polarity_verified",
                                "root_id": rid,
                                "family": pol_dv[idxs[0]]["family"],
                                "subtask": pol_dv[idxs[0]]["subtask"],
                                "behavioral_class_orig": pol_dv[idxs[0]]["behavioral_class"],
                                "n_cycles": len(idxs),
                                "target_mean": float(np.mean(y_r)),
                                "pred_base_mean": float(np.mean(b_r)),
                                "pred_aug_mean": float(np.mean(a_r)),
                                "root_sse_base": sse_b,
                                "root_sse_aug": sse_a,
                                "root_delta_sse": sse_b - sse_a,
                                "min_edge_retention_p50": float(np.median([pol_dv[ii]["min_edge_retention"] for ii in idxs])),
                                "hol_identity_loss_mean": float(np.mean([pol_dv[ii]["hol_identity_loss"] for ii in idxs])),
                                "n_admitted_090": sum(int(pol_dv[ii]["admitted_090"]) for ii in idxs),
                            }
                        )
            heldout["train_to_dev_rw_abs_dm_final_4control"] = _clean_reg(
                evaluate_four_control_regression(
                    rw_tr,
                    test_rows=dv_tabs["rewrite_preserved"],
                    baseline_numeric=base_4ctrl,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field="target_abs_dm_final",
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 650,
                )
            )
            heldout["train_to_dev_physical_within_forward_4control"] = _clean_reg(
                evaluate_four_control_regression(
                    phys_tr,
                    test_rows=dv_tabs["physical_within_forward"],
                    baseline_numeric=base_phys,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field="target_abs_dm_visit_step",
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 680,
                )
            )
            # Strictly gated dev evaluation (ONLY if admitted_090 >= 10 roots in train & dev, else dormancy!)
            tr_adm = [r for r in pol_tr if r["admitted_090"] == 1]
            dv_adm = [r for r in dv_tabs["polarity_verified"] if r["admitted_090"] == 1]
            if len({r["root_id"] for r in tr_adm}) >= 10 and len({r["root_id"] for r in dv_adm}) >= 10:
                heldout["gated_090_train_to_dev_pol_final"] = _clean_reg(
                    evaluate_four_control_regression(
                        tr_adm,
                        test_rows=dv_adm,
                        baseline_numeric=base_4ctrl,
                        baseline_categorical=cat_clock,
                        holonomy_numeric=hol_feats,
                        target_field="target_abs_dm_final",
                        n_perm=64,
                        n_boot=2048,
                        seed=20261231 + rank + 690,
                    )
                )
            else:
                heldout["gated_090_train_to_dev_pol_final"] = {
                    "status": "DORMANT_INSUFFICIENT_ADMITTED_CYCLES",
                    "train_admitted_roots": len({r["root_id"] for r in tr_adm}),
                    "dev_admitted_roots": len({r["root_id"] for r in dv_adm}),
                }

            # Forensic signed-VJP, window-shift (equal-length only), and subtask decomposition on dev correct_sem_shift
            pol_dv = dv_tabs["polarity_verified"]
            heldout["forensic_dev_correct_sem_shift_signed_vjp"] = _clean_reg(
                evaluate_four_control_regression(
                    pol_tr,
                    test_rows=pol_dv,
                    baseline_numeric=base_4ctrl + ["vjp_lin_signed_gold"],
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field="target_correct_sem_shift",
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 691,
                )
            )
            heldout["forensic_dev_correct_sem_shift_signed_vjp_lendiff_subtask"] = _clean_reg(
                evaluate_four_control_regression(
                    pol_tr,
                    test_rows=pol_dv,
                    baseline_numeric=base_4ctrl + ["vjp_lin_signed_gold", "seq_len_diff"],
                    baseline_categorical=cat_clock + ["subtask"],
                    holonomy_numeric=hol_feats,
                    target_field="target_correct_sem_shift",
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 692,
                )
            )
            eq_tr = [r for r in pol_tr if r["same_seq_len"] == 1]
            eq_dv = [r for r in pol_dv if r["same_seq_len"] == 1]
            if len({r["root_id"] for r in eq_tr}) >= 10 and len({r["root_id"] for r in eq_dv}) >= 10:
                heldout["forensic_dev_correct_sem_shift_equal_len_only_signed_vjp"] = _clean_reg(
                    evaluate_four_control_regression(
                        eq_tr,
                        test_rows=eq_dv,
                        baseline_numeric=base_4ctrl + ["vjp_lin_signed_gold"],
                        baseline_categorical=cat_clock,
                        holonomy_numeric=hol_feats,
                        target_field="target_correct_sem_shift",
                        n_perm=64,
                        n_boot=2048,
                        seed=20261231 + rank + 693,
                    )
                )

            # Admitted within-visit 4-slot cycles under full four controls (w/ VJP, len_diff, subtask & rewrite drift!)
            wv_tr = [r for r in tr_tabs["within_visit_4slot"] if r["admitted_090"] == 1]
            wv_dv = [r for r in dv_tabs["within_visit_4slot"] if r["admitted_090"] == 1]
            if len({r["root_id"] for r in wv_tr}) >= 10 and len({r["root_id"] for r in wv_dv}) >= 10:
                b_wv4 = [
                    "min_edge_retention", "mean_edge_lineage", "recon_nmse_mean", "recon_resid_energy_mean",
                    "endpoint_delta_pol", "endpoint_delta_rw", "vjp_norm_mean", "vjp_lin_pol", "vjp_lin_rw",
                ]
                heldout["admitted_090_within_visit_4slot_pol_4control"] = _clean_reg(
                    evaluate_four_control_regression(
                        wv_tr, test_rows=wv_dv, baseline_numeric=b_wv4, baseline_categorical=["visit_pair"],
                        holonomy_numeric=hol_feats, target_field="target_abs_dm_final", n_perm=64, n_boot=2048, seed=20261231 + rank + 694,
                    )
                )
                heldout["admitted_090_within_visit_4slot_pol_4control_lendiff_subtask"] = _clean_reg(
                    evaluate_four_control_regression(
                        wv_tr, test_rows=wv_dv, baseline_numeric=b_wv4 + ["len_diff_pol", "len_diff_rw"], baseline_categorical=["visit_pair", "subtask"],
                        holonomy_numeric=hol_feats, target_field="target_abs_dm_final", n_perm=64, n_boot=2048, seed=20261231 + rank + 695,
                    )
                )
                heldout["admitted_090_within_visit_4slot_rw_4control"] = _clean_reg(
                    evaluate_four_control_regression(
                        wv_tr, test_rows=wv_dv, baseline_numeric=b_wv4, baseline_categorical=["visit_pair"],
                        holonomy_numeric=hol_feats, target_field="target_rw_dm_final", n_perm=64, n_boot=2048, seed=20261231 + rank + 696,
                    )
                )

        if cal_tabs:
            heldout["train_to_cal_pol_abs_dm_final_4control"] = _clean_reg(
                evaluate_four_control_regression(
                    pol_tr,
                    test_rows=cal_tabs["polarity_verified"],
                    baseline_numeric=base_4ctrl,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field="target_abs_dm_final",
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 700,
                )
            )
            heldout["train_to_cal_rw_abs_dm_final_4control"] = _clean_reg(
                evaluate_four_control_regression(
                    rw_tr,
                    test_rows=cal_tabs["rewrite_preserved"],
                    baseline_numeric=base_4ctrl,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field="target_abs_dm_final",
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 720,
                )
            )

        # Fresh root-disjoint AND family-disjoint generalization: stagecraft -> prime_env and prime_env -> stagecraft
        pool_pol = pol_tr + (dv_tabs["polarity_verified"] if dv_tabs else [])
        sc_rows = [r for r in pool_pol if r["family"] == "stagecraft_quad_v2"]
        pe_rows = [r for r in pool_pol if r["family"] == "prime_env_v1"]
        if len({r["root_id"] for r in sc_rows}) >= 12 and len({r["root_id"] for r in pe_rows}) >= 12:
            heldout["family_disjoint_stagecraft_to_prime_env_4control"] = _clean_reg(
                evaluate_four_control_regression(
                    sc_rows,
                    test_rows=pe_rows,
                    baseline_numeric=base_4ctrl,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field="target_abs_dm_final",
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 800,
                )
            )
            heldout["family_disjoint_prime_env_to_stagecraft_4control"] = _clean_reg(
                evaluate_four_control_regression(
                    pe_rows,
                    test_rows=sc_rows,
                    baseline_numeric=base_4ctrl,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field="target_abs_dm_final",
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 820,
                )
            )

        ranks_out[f"rank_{rank}"] = {
            "frozen_gates_train": gates_train,
            "frozen_gates_dev": gates_dev,
            "train_group_kfold_regressions": reg_train,
            "int4_forensics_ablations": forensics,
            "heldout_and_family_disjoint": heldout,
        }

        # Collect concrete failure cases on rank 4
        if rank == 4:
            # 1) Constant-label polarity edges excluded by verifier
            c4_ex = [r for r in tr_tabs["polarity_all_unfiltered"] if r["verified_edge"] == 0]
            if c4_ex:
                ex = c4_ex[0]
                failure_cases.append(
                    {
                        "arm_key": arm_key,
                        "category": "constant_label_polarity_edge_excluded",
                        "root_id": ex["root_id"],
                        "subtask": f"{ex['family']}/{ex['subtask']}",
                        "labels": [ex["label_u"], ex["label_w"]],
                        "min_edge_retention": ex["min_edge_retention"],
                        "hol_identity_loss": ex["hol_identity_loss"],
                        "note": "Polarity slot pair carries identical ground-truth label; counting it as a label-flip edge contaminates INT-4 pilot metrics.",
                    }
                )
            # 2) Highest holonomy cycle with lineage collapse (retention << 0.90)
            collapsed = sorted(pol_tr, key=lambda r: r["min_edge_retention"])[:2]
            for ex in collapsed:
                failure_cases.append(
                    {
                        "arm_key": arm_key,
                        "category": "lineage_collapse_high_holonomy_artifact",
                        "root_id": ex["root_id"],
                        "subtask": f"{ex['family']}/{ex['subtask']}",
                        "visit_pair": ex["visit_pair"],
                        "min_edge_retention": ex["min_edge_retention"],
                        "hol_identity_loss": ex["hol_identity_loss"],
                        "hol_orientation_reversing": ex["hol_orientation_reversing"],
                        "recon_nmse_mean": ex["recon_nmse_mean"],
                        "note": "Subspace retention collapses below frozen lineage gate; large polar holonomy angle reflects gauge-untracked subspace rotation rather than certified curvature.",
                    }
                )
            # 3) High-holonomy rewrite drift false positive
            rw_spurious = [r for r in rw_tr if r["behavioral_class"] == "rewrite_spurious_flip"]
            if rw_spurious:
                ex = sorted(rw_spurious, key=lambda r: -r["target_abs_dm_final"])[0]
                failure_cases.append(
                    {
                        "arm_key": arm_key,
                        "category": "rewrite_spurious_flip",
                        "root_id": ex["root_id"],
                        "subtask": f"{ex['family']}/{ex['subtask']}",
                        "visit_pair": ex["visit_pair"],
                        "label": ex["label_u"],
                        "preds": [ex["pred_u"], ex["pred_w"]],
                        "abs_dm_final": ex["target_abs_dm_final"],
                        "min_edge_retention": ex["min_edge_retention"],
                        "hol_identity_loss": ex["hol_identity_loss"],
                    }
                )
            # 4) Reversed or arbitrary polarity flip
            rev_or_arb = [r for r in pol_tr if r["behavioral_class"] in ("reversed_output_flip", "arbitrary_or_partial_flip")]
            if rev_or_arb:
                ex = rev_or_arb[0]
                failure_cases.append(
                    {
                        "arm_key": arm_key,
                        "category": ex["behavioral_class"],
                        "root_id": ex["root_id"],
                        "subtask": f"{ex['family']}/{ex['subtask']}",
                        "labels": [ex["label_u"], ex["label_w"]],
                        "preds": [ex["pred_u"], ex["pred_w"]],
                        "abs_dm_final": ex["target_abs_dm_final"],
                        "correct_sem_shift": ex["target_correct_sem_shift"],
                        "hol_identity_loss": ex["hol_identity_loss"],
                    }
                )

    out["by_rank"] = ranks_out
    return out


def audit_basil_preextracted_dualclock(fw: SealedReserveFirewall) -> dict[str, Any] | None:
    """Audit pre-extracted Basil-1B dual-clock (diffusion step s x loop visit v) captures on cal/dev_seen/dev_unseen."""
    if not BASIL_DUALCLOCK_DIR.is_dir():
        return None
    splits_out: dict[str, Any] = {}
    for sp_name in ("cal_96", "dev_seen_72", "dev_unseen_72"):
        npz_p = BASIL_DUALCLOCK_DIR / f"{sp_name}_activations.npz"
        rec_p = BASIL_DUALCLOCK_DIR / f"{sp_name}_records.jsonl"
        if not (npz_p.is_file() and rec_p.is_file()):
            continue
        fw.check_path(npz_p, role=f"basil_dualclock_{sp_name}", compute_sha=True)
        fw.check_path(rec_p, role=f"basil_dualclock_rec_{sp_name}", compute_sha=False)
        with np.load(npz_p, allow_pickle=False) as z:
            diff_bm = z["diff_block_mean"].astype(np.float64)  # (N, 6_steps, 6_visits, 2048)
        recs = [json.loads(line) for line in rec_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        fams = sorted({r["family"] for r in recs})
        # Cohort-pooled rank-4 and rank-8 physical 2D lattice (diffusion_step s, loop_visit v) -> 5x5 = 25 plaquettes!
        per_rank: dict[str, Any] = {}
        for rank in (4, 8):
            grid = {}
            for s in range(6):
                for v in range(6):
                    grid[(s, v)] = estimate_subspace_frame(diff_bm[:, s, v, :], rank, center=True, compute_split_half=True)
            plaqs = []
            for s in range(5):
                for v in range(5):
                    nodes = [grid[(s, v)], grid[(s, v + 1)], grid[(s + 1, v + 1)], grid[(s + 1, v)]]
                    q90 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=JULY_LINEAGE_FLOOR)
                    q95 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=ASTRA_LINEAGE_FLOOR)
                    q90["plaquette"] = [s, v]
                    q90["admitted_095"] = q95["admitted"]
                    q90["mean_nmse"] = float(np.mean([n.normalized_mse for n in nodes]))
                    plaqs.append(q90)
            rets = [p["min_edge_retention"] for p in plaqs]
            ids = [p["identity_loss"] for p in plaqs]
            null_res = matched_flat_noise_null(
                rank=rank,
                ambient_dim=2048,
                perimeter=4,
                target_min_retention=float(np.median(rets)),
                sample_size=len(plaqs),
                replicates=192,
                seed=20261231 + rank * 19 + len(recs),
            )
            per_rank[f"rank_{rank}"] = {
                "n_plaquettes": len(plaqs),
                "n_supported": sum(int(p["supported"]) for p in plaqs),
                "n_admitted_090": sum(int(p["admitted"]) for p in plaqs),
                "n_admitted_095": sum(int(p["admitted_095"]) for p in plaqs),
                "min_edge_retention_p50": float(np.median(rets)),
                "min_edge_retention_max": float(max(rets)),
                "identity_loss_mean": float(np.mean(ids)),
                "identity_loss_p50": float(np.median(ids)),
                "mean_nmse": float(np.mean([p["mean_nmse"] for p in plaqs])),
                "matched_noise_null": null_res,
                "exceeds_null_p95": bool(float(np.mean(ids)) > null_res["cohort_mean_identity_loss"]["p95"]),
                "status": "DORMANT_ZERO_ELIGIBLE_CYCLES" if sum(int(p["admitted"]) for p in plaqs) == 0 else "ADMITTED",
            }
        splits_out[sp_name] = {
            "n_roots": len(recs),
            "families": fams,
            "by_rank": per_rank,
        }
    return splits_out


def main() -> int:
    t0 = time.perf_counter()
    fw = SealedReserveFirewall()
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)

    # Task 1: Immutable data-farm & join audit
    corpus_audit = audit_bae_corpus_quads(STAGING_DIR, fw)
    # Task 2: Synthetic flat/curved fixture verification
    synthetic_fixtures = verify_july_synthetic_fixtures()

    root_pred_records: list[dict[str, Any]] = []
    failure_cases: list[dict[str, Any]] = []

    arms_cfg = [
        ("stock_qwen08b", "qall", "qall", "qall"),
        ("30m_q1_ord", "q48", "q48", None),
        ("30m_q2_ord", "q48", "q48", None),
        ("basil_1b", "q24", "q24", None),
    ]
    arm_results: dict[str, Any] = {}
    for arm_key, tr_tag, dv_tag, cal_tag in arms_cfg:
        print(f"[AUDIT] Running {arm_key}...", flush=True)
        res = _audit_model_arm(arm_key, tr_tag, dv_tag, cal_tag, fw, root_pred_records, failure_cases)
        if res is not None:
            arm_results[arm_key] = res
            print(f"[AUDIT] Completed {arm_key}", flush=True)
        else:
            print(f"[AUDIT] Missing bank for {arm_key} ({tr_tag}/{dv_tag})", flush=True)

    basil_dualclock = audit_basil_preextracted_dualclock(fw)

    receipt = {
        "experiment_id": "BPD-HOLONOMY-RECON-02",
        "module": "audit_qwen_30m_basil",
        "elapsed_seconds": float(time.perf_counter() - t0),
        "sealed_reads": fw.sealed_reads,
        "task1_corpus_and_join_audit": corpus_audit,
        "task2_synthetic_fixtures": synthetic_fixtures,
        "model_arms": arm_results,
        "basil_preextracted_dualclock_seen_unseen": basil_dualclock,
        "allowed_reads": fw.allowed_reads,
    }
    assert fw.sealed_reads == 0

    out_json = RECEIPTS_DIR / "qwen_30m_basil_audit.json"
    out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    out_preds = RECEIPTS_DIR / "root_predictions_qwen_30m_basil.jsonl"
    with out_preds.open("w", encoding="utf-8", newline="\n") as fh:
        for r in root_pred_records:
            fh.write(json.dumps(r) + "\n")

    out_fail = RECEIPTS_DIR / "failure_cases.json"
    out_fail.write_text(json.dumps({"experiment_id": "BPD-HOLONOMY-RECON-02", "cases": failure_cases}, indent=2) + "\n", encoding="utf-8")

    print(f"[DONE] Wrote {out_json.name}, {out_preds.name} ({len(root_pred_records)} rows), {out_fail.name} ({len(failure_cases)} cases)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
