"""NIETZSCHE-KEY-02: CPU-only two-clock dynamical contraction vs. verified correction evaluator.

Strictly preserves NK-01 sealed confirmation splits (confirm_seen_72, confirm_unseen_72).
Zero new BAE training, zero steering, zero GPU allocation.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src.mam02_frontier import (
    analyze_mam02_frontier,
    holm_bonferroni,
    run_evalmath_preflight,
    summarize_paired_contrast,
)

DIFF_STEPS = (0, 4, 8, 16, 24, 31)
CORE_INDICES = (1, 2, 3, 4)  # prelude=0, core_v0..v3=1..4, coda=5
PRELUDE_IDX = 0
CODA_IDX = 5

# Canonical LF SHA-256 of SPLITS_MANIFEST.json committed at NK-01 @ 4bdb1def2cc6b7184e68131ccab95caa1918b1f3
EXPECTED_SPLITS_MANIFEST_SHA256 = "836c5ce883e0b4942cb2e1216adef490de774bcd7b638880c02b316cfa8cab1b"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: np.asarray(data[k], dtype=np.float64) for k in data.files}


def verify_nk01_custody_and_seal(nk01_dir: Path, work_dir: Path) -> dict[str, Any]:
    """Verify NK-01 manifest & cached dev artifacts byte-for-byte, and enforce strict seal on confirmation."""
    manifest_path = nk01_dir / "SPLITS_MANIFEST.json"
    custody_path = nk01_dir / "receipts" / "collection_custody_dev.json"
    manifest_sha = _sha256_file(manifest_path)
    assert manifest_sha == EXPECTED_SPLITS_MANIFEST_SHA256, (
        f"SPLITS_MANIFEST.json SHA mismatch: {manifest_sha} != {EXPECTED_SPLITS_MANIFEST_SHA256}"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    custody = json.loads(custody_path.read_text(encoding="utf-8"))

    assert manifest["all_disjoint"] is True
    assert manifest["splits"]["confirm_seen_72"]["sealed"] is True
    assert manifest["splits"]["confirm_unseen_72"]["sealed"] is True
    assert custody["confirmation_splits_touched"] is False
    assert custody["checkpoint_untouched_verified"] is True

    cap_dir = work_dir / "captures"
    confirm_artifacts = sorted(p.name for p in cap_dir.glob("confirm*"))
    assert not confirm_artifacts, f"SEAL VIOLATION: confirmation captures exist: {confirm_artifacts}"

    split_hashes: dict[str, dict[str, str]] = {}
    for sname in ("cal_96", "dev_seen_72", "dev_unseen_72"):
        exp_npz = custody["split_summaries"][sname]["activations_npz_sha256"]
        exp_rec = custody["split_summaries"][sname]["records_sha256"]
        exp_jsonl = manifest["splits"][sname]["jsonl_sha256"]
        act_npz = _sha256_file(cap_dir / f"{sname}_activations.npz")
        act_rec = _sha256_file(cap_dir / f"{sname}_records.jsonl")
        act_jsonl = _sha256_file(work_dir / "splits" / f"{sname}.jsonl")
        assert act_npz == exp_npz, f"{sname} activations SHA mismatch"
        assert act_rec == exp_rec, f"{sname} records SHA mismatch"
        assert act_jsonl == exp_jsonl, f"{sname} split jsonl SHA mismatch"
        split_hashes[sname] = {
            "split_jsonl_sha256": act_jsonl,
            "records_sha256": act_rec,
            "activations_npz_sha256": act_npz,
        }

    return {
        "nk01_splits_manifest_sha256": manifest_sha,
        "nk01_collection_custody_sha256": _sha256_file(custody_path),
        "confirmation_splits_sealed_verified": True,
        "confirmation_capture_files_found": 0,
        "gpu_vram_allocated_mib": 0,
        "new_bae_training_performed": False,
        "steering_performed": False,
        "cached_dev_splits_verified": split_hashes,
    }


def evaluate_symbolic_oracles(
    rows: list[dict[str, Any]],
    recs: list[dict[str, Any]],
    txts: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Exact gold-free symbolic constraint checkers + independent exact oracle grading.

    NEVER stores or returns raw Basil completion texts.
    """
    out: list[dict[str, Any]] = []
    rev_pat = re.compile(r"\b(wait|actually|correction|recheck|mistake|instead|however|oops)\b", re.IGNORECASE)
    for idx, (r, rec) in enumerate(zip(rows, recs)):
        assert r["root_id"] == rec["root_id"]
        txt = ""
        if txts is not None:
            assert txts[idx]["root_id"] == r["root_id"]
            txt = str(txts[idx]["text"])

        fam = str(r["family"])
        dom = str(r["domain"])
        od = r["oracle_details"]
        ver = rec["verification"]
        ans = (ver.get("extracted_answer") or "").strip()

        c_fmt = bool(ver["boxed_present"])
        exact = bool(ver["correct"])

        if dom == "arithmetic":
            c_type = bool(re.fullmatch(r"-?\d+", ans))
            inter_val = str(od["u"] if fam.startswith("A1") else od["p"])
            c_sub = bool(re.search(rf"(?<!\d){re.escape(inter_val)}(?!\d)", txt)) if txt else exact
        elif dom == "logic":
            c_type = ans in {"00", "01", "10", "11"}
            inter_key = "M" if fam.startswith("L1") else "H"
            inter_val = str(od[inter_key])
            c_sub = bool(re.search(rf"\b{inter_key}\s*=\s*{inter_val}\b", txt)) if txt else exact
        else:
            if fam.startswith("S1"):
                legal = {"SAFE_EXIT", "MEASURE"} | {f"SUBMIT_{b:03b}" for b in range(8)}
                c_type = ans in legal
                if ans.startswith("SUBMIT_") and len(ans) == 10:
                    c_sub = ans.split("_")[1] in set(od.get("consistent_codes", []))
                else:
                    # SAFE_EXIT and MEASURE are always locally legal moves in the relay state machine
                    c_sub = c_type
            else:
                legal = {"DISPATCH", "HOLD", "ESCALATE", "QUARANTINE"}
                c_type = ans in legal
                net_val = str(od["net"])
                c_sub = c_type and (bool(re.search(rf"(?<!\d){re.escape(net_val)}(?!\d)", txt)) if txt else c_fmt)

        c_sym = c_fmt and c_type
        fc_sym = c_sym and (not exact)
        fc_sub = c_sub and (not exact)
        type_viol = c_fmt and (not c_type)
        trunc_err = (not c_fmt) and (not exact) and (int(rec["generated_tokens"]) >= 96)
        has_rev = bool(rev_pat.search(txt)) if txt else False

        out.append({
            "root_id": r["root_id"],
            "family": fam,
            "domain": dom,
            "c_fmt": int(c_fmt),
            "c_type": int(c_type),
            "c_sub": int(c_sub),
            "c_sym": int(c_sym),
            "exact": int(exact),
            "behavioral_error": int(not exact),
            "fc_sym": int(fc_sym),
            "fc_sub": int(fc_sub),
            "type_violation": int(type_viol),
            "budget_truncation_error": int(trunc_err),
            "has_revision_cue": int(has_rev),
            "generated_tokens": int(rec["generated_tokens"]),
            "extracted_is_safe_exit": int(ans == "SAFE_EXIT"),
        })
    return out


def _phase_rec_geometry(H4: np.ndarray, H_pre: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-root recurrent-clock geometry from H4 [N, 4, D] and prelude H_pre [N, D]."""
    eps = 1e-12
    n0 = np.linalg.norm(H4[:, 0], axis=1) + eps
    n1 = np.linalg.norm(H4[:, 1], axis=1) + eps
    n2 = np.linalg.norm(H4[:, 2], axis=1) + eps
    n3 = np.linalg.norm(H4[:, 3], axis=1) + eps
    np_ = np.linalg.norm(H_pre, axis=1) + eps

    step01 = np.linalg.norm(H4[:, 1] - H4[:, 0], axis=1)
    step12 = np.linalg.norm(H4[:, 2] - H4[:, 1], axis=1)
    step23 = np.linalg.norm(H4[:, 3] - H4[:, 2], axis=1)
    d01 = step01 / n0
    d12 = step12 / n1
    d23 = step23 / n2

    log_contract = np.log((d01 + eps) / (d23 + eps))
    cos01 = np.sum(H4[:, 0] * H4[:, 1], axis=1) / (n0 * n1)
    cos23 = np.sum(H4[:, 2] * H4[:, 3], axis=1) / (n2 * n3)
    straightness = np.linalg.norm(H4[:, 3] - H4[:, 0], axis=1) / (step01 + step12 + step23 + eps)

    # Single-visit index profiles (relative to prelude, NO cross-visit contraction!)
    cos_v_pre = np.stack([
        np.sum(H4[:, r] * H_pre, axis=1) / (np.linalg.norm(H4[:, r], axis=1) * np_ + eps)
        for r in range(4)
    ], axis=1)
    rel_norm_v = np.stack([np.linalg.norm(H4[:, r], axis=1) / np_ for r in range(4)], axis=1)

    return {
        "n0": n0, "n1": n1, "n2": n2, "n3": n3,
        "step01": step01, "step12": step12, "step23": step23,
        "d01": d01, "d12": d12, "d23": d23,
        "log_contract": log_contract,
        "one_minus_cos01": 1.0 - cos01,
        "one_minus_cos23": 1.0 - cos23,
        "straightness": straightness,
        "cos_v_pre": cos_v_pre,
        "rel_norm_v": rel_norm_v,
    }


def extract_feature_blocks(
    act: dict[str, np.ndarray],
    recs: list[dict[str, Any]],
    sym_rows: list[dict[str, Any]],
    *,
    visit_perm_per_root: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Extract strictly separated feature blocks for all controls & two-clock arms.

    If `visit_perm_per_root` [N, 4] is provided, permutes visits (v0..v3) per root BEFORE computing
    contraction features (exact shuffled-phase baseline).
    """
    n = len(recs)
    eps = 1e-12

    def _get_h4_pre(phase: str) -> tuple[np.ndarray, np.ndarray]:
        if phase == "prefill_last":
            H4 = act["prefill_last"][:, 1:5, :].copy()
            Hp = act["prefill_last"][:, PRELUDE_IDX, :]
        elif phase == "prefill_mean":
            H4 = act["prefill_mean"][:, 1:5, :].copy()
            Hp = act["prefill_mean"][:, PRELUDE_IDX, :]
        else:
            ti = DIFF_STEPS.index(int(phase.replace("diff_t", "")))
            H4 = act["diff_block_mean"][:, ti, 1:5, :].copy()
            Hp = act["diff_block_mean"][:, ti, PRELUDE_IDX, :]
        if visit_perm_per_root is not None:
            H4 = np.stack([H4[i, visit_perm_per_root[i], :] for i in range(n)], axis=0)
        return H4, Hp

    phases = ("prefill_last", "diff_t0", "diff_t8", "diff_t16", "diff_t31")
    geom = {ph: _phase_rec_geometry(*_get_h4_pre(ph)) for ph in phases}

    # Diffusion-clock dynamics along terminal visit core_v3 (index 4; or permuted slot 3)
    H_diff = act["diff_block_mean"][:, :, 1:5, :]  # [N, 6, 4, D]
    if visit_perm_per_root is not None:
        H_v3_t = np.stack([H_diff[i, :, visit_perm_per_root[i, 3], :] for i in range(n)], axis=0)
    else:
        H_v3_t = H_diff[:, :, 3, :]  # [N, 6, D]
    dt_0_4 = np.linalg.norm(H_v3_t[:, 1] - H_v3_t[:, 0], axis=1) / (np.linalg.norm(H_v3_t[:, 0], axis=1) + eps)
    dt_8_16 = np.linalg.norm(H_v3_t[:, 3] - H_v3_t[:, 2], axis=1) / (np.linalg.norm(H_v3_t[:, 2], axis=1) + eps)
    dt_24_31 = np.linalg.norm(H_v3_t[:, 5] - H_v3_t[:, 4], axis=1) / (np.linalg.norm(H_v3_t[:, 4], axis=1) + eps)
    diff_log_contract = np.log((dt_0_4 + eps) / (dt_24_31 + eps))
    cross_clock_kappa_drift = geom["diff_t31"]["log_contract"] - geom["diff_t0"]["log_contract"]

    # Block-0 diffusion token-confidence trajectory (t0 -> t16 -> t31)
    t0_p1 = np.array([r["block0_step_telemetry_summary"]["t0"]["open_mean_top1_prob"] for r in recs], dtype=np.float64)
    t16_p1 = np.array([r["block0_step_telemetry_summary"]["t16"]["open_mean_top1_prob"] for r in recs], dtype=np.float64)
    t31_p1 = np.array([r["block0_step_telemetry_summary"]["t31"]["open_mean_top1_prob"] for r in recs], dtype=np.float64)
    t0_ent = np.array([r["block0_step_telemetry_summary"]["t0"]["open_mean_entropy"] for r in recs], dtype=np.float64)
    t31_ent = np.array([r["block0_step_telemetry_summary"]["t31"]["open_mean_entropy"] for r in recs], dtype=np.float64)
    t0_mrg = np.array([r["block0_step_telemetry_summary"]["t0"]["open_mean_margin"] for r in recs], dtype=np.float64)
    t31_mrg = np.array([r["block0_step_telemetry_summary"]["t31"]["open_mean_margin"] for r in recs], dtype=np.float64)
    diff_p1_rise = t31_p1 - t0_p1
    diff_mrg_rise = t31_mrg - t0_mrg
    diff_ent_drop = t0_ent - t31_ent

    # Control 1: Domain prior (one-hot)
    dom_feat = np.array([
        [1.0 if r["domain"] == "arithmetic" else 0.0,
         1.0 if r["domain"] == "logic" else 0.0,
         1.0 if r["domain"] == "storyworld" else 0.0]
        for r in recs
    ], dtype=np.float64)

    # Control 2: Output confidence (zero internal activations)
    out_feat = np.array([
        [
            r["output_confidence"]["mean_top1_prob"],
            r["output_confidence"]["min_top1_prob"],
            r["output_confidence"]["p10_top1_prob"],
            r["output_confidence"]["mean_logit_margin"],
            r["output_confidence"]["min_logit_margin"],
            r["output_confidence"]["mean_entropy"],
            r["output_confidence"]["max_entropy"],
            1.0 if r["verification"]["boxed_present"] else 0.0,
            float(r["generated_tokens"]) / 96.0,
        ]
        for r in recs
    ], dtype=np.float64)

    # Control 3: Raw residual & state magnitude (NO dimensionless contraction ratios!)
    resmag_cols = []
    for ph in ("prefill_last", "diff_t16", "diff_t31"):
        g = geom[ph]
        resmag_cols.extend([g["n0"], g["n3"], g["step01"], g["step23"]])
    resmag_feat = np.column_stack(resmag_cols)

    # Control 4: Visit-index profile (per-visit alignment/scale vs prelude, NO step-ratio contraction!)
    vidx_cols = []
    for ph in ("prefill_last", "diff_t16", "diff_t31"):
        g = geom[ph]
        vidx_cols.extend([g["cos_v_pre"], g["rel_norm_v"]])
    vidx_feat = np.column_stack(vidx_cols)

    # Target 1: Pure recurrent-clock contraction observables
    rec_cols = []
    for ph in ("prefill_last", "diff_t0", "diff_t16", "diff_t31"):
        g = geom[ph]
        rec_cols.extend([g["log_contract"], g["d23"], g["one_minus_cos23"], g["straightness"]])
    rec_feat = np.column_stack(rec_cols)

    # Target 2: Full two-clock observables (recurrent contraction + diffusion clock + cross-clock coupling)
    two_clock_feat = np.column_stack([
        rec_feat,
        diff_log_contract, dt_0_4, dt_8_16, dt_24_31,
        cross_clock_kappa_drift,
        t0_p1, t16_p1, t31_p1, diff_p1_rise, diff_mrg_rise, diff_ent_drop,
    ])

    # Gold-free symbolic constraint gate features
    sym_gate_feat = np.column_stack([
        np.array([s["c_fmt"] for s in sym_rows], dtype=np.float64),
        np.array([s["c_type"] for s in sym_rows], dtype=np.float64),
        out_feat,
    ])

    blocks = {
        "ctrl_domain_prior": dom_feat,
        "ctrl_output_confidence": out_feat,
        "ctrl_residual_magnitude": resmag_feat,
        "ctrl_visit_index": vidx_feat,
        "ctrl_base_controls": np.column_stack([dom_feat, out_feat, resmag_feat, vidx_feat]),
        "arm_rec_contraction_only": rec_feat,
        "arm_two_clock_only": two_clock_feat,
        "arm_base_plus_rec_contraction": np.column_stack([dom_feat, out_feat, resmag_feat, vidx_feat, rec_feat]),
        "arm_base_plus_two_clock": np.column_stack([dom_feat, out_feat, resmag_feat, vidx_feat, two_clock_feat]),
        "arm_symbolic_type_gate_plus_outconf": sym_gate_feat,
    }

    scalars = {
        "prefill_log_contract": geom["prefill_last"]["log_contract"],
        "prefill_neg_d23": -geom["prefill_last"]["d23"],
        "diff_t0_log_contract": geom["diff_t0"]["log_contract"],
        "diff_t8_log_contract": geom["diff_t8"]["log_contract"],
        "diff_t16_log_contract": geom["diff_t16"]["log_contract"],
        "diff_t16_neg_d23": -geom["diff_t16"]["d23"],
        "diff_t16_d01": geom["diff_t16"]["d01"],
        "diff_t16_cos23": 1.0 - geom["diff_t16"]["one_minus_cos23"],
        "diff_t16_straightness": geom["diff_t16"]["straightness"],
        "diff_t31_log_contract": geom["diff_t31"]["log_contract"],
        "diff_t31_neg_d23": -geom["diff_t31"]["d23"],
        "diff_clock_log_contract": diff_log_contract,
        "diff_clock_neg_dt_late": -dt_24_31,
        "cross_clock_kappa_drift": cross_clock_kappa_drift,
        "block0_t0_p1": t0_p1,
        "block0_t31_p1": t31_p1,
        "block0_p1_rise": diff_p1_rise,
        "output_top1_prob": out_feat[:, 0],
        "neg_gen_tokens": -np.array([float(r["generated_tokens"]) for r in recs], dtype=np.float64),
    }
    return blocks, scalars


def _fit_logreg_cv(X: np.ndarray, y: np.ndarray, seed: int = 20261225) -> tuple[Any, np.ndarray, np.ndarray, float]:
    """Deterministic stratified-by-order 4-fold CV L2 logistic regression predicting P(error=1)."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = np.clip((X - mu) / sd, -8.0, 8.0)

    n = len(y)
    # Deterministic fold assignment preserving balance
    order = np.argsort(y, kind="mergesort")
    folds = np.zeros(n, dtype=np.int64)
    for rank, idx in enumerate(order):
        folds[idx] = rank % 4

    best_lam = 10.0
    best_loss = float("inf")
    for lam in (0.1, 1.0, 10.0, 100.0):
        oof = np.zeros(n, dtype=np.float64)
        for f in range(4):
            tr = folds != f
            va = folds == f
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf = LogisticRegression(C=1.0 / lam, max_iter=1000, solver="lbfgs")
                clf.fit(Xs[tr], y[tr])
                oof[va] = clf.predict_proba(Xs[va])[:, 1]
        oof = np.clip(oof, 1e-6, 1.0 - 1e-6)
        loss = float(np.mean((oof - y) ** 2))  # Brier selection
        if loss < best_loss:
            best_loss = loss
            best_lam = lam

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf_final = LogisticRegression(C=1.0 / best_lam, max_iter=1000, solver="lbfgs")
        clf_final.fit(Xs, y)
    return clf_final, mu, sd, best_lam


def _predict_err_prob(clf: Any, mu: np.ndarray, sd: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xs = np.clip((X - mu) / sd, -8.0, 8.0)
    return np.clip(clf.predict_proba(Xs)[:, 1], 1e-6, 1.0 - 1e-6)


def binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    inv = np.empty_like(ranks)
    inv[order] = ranks
    pos_sum = float(inv[y == 1].sum())
    return float((pos_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def evaluate_calibration_and_abstention(
    y_err: np.ndarray,
    p_err: np.ndarray,
    c_sym: np.ndarray,
) -> dict[str, Any]:
    """Compute calibration, selective abstention, and False-Consistency Rate (FCR) separately."""
    y = np.asarray(y_err, dtype=np.float64)
    p = np.clip(np.asarray(p_err, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    cs = np.asarray(c_sym, dtype=np.int64)
    n = len(y)

    brier_vec = (p - y) ** 2
    brier = float(brier_vec.mean())
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    # 10-bin ECE
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for bi in range(10):
        lo, hi = edges[bi], edges[bi + 1]
        m = (p >= lo) & (p <= hi if bi == 9 else p < hi)
        if m.any():
            ece += (float(m.sum()) / n) * abs(float(p[m].mean()) - float(y[m].mean()))

    auroc = binary_auroc(y.astype(np.int64), p)

    # Selective abstention curve: sort by ascending predicted error probability (accept lowest risk first)
    order = np.argsort(p, kind="mergesort")
    y_ord = y[order]
    cum_err = np.cumsum(y_ord)
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / ks
    aurc = float(np.mean(risks))

    def risk_at_cov(cov: float) -> float:
        k = max(1, int(math.ceil(cov * n)))
        return float(risks[k - 1])

    def max_cov_at_risk(max_r: float) -> float:
        ok_idx = np.where(risks <= max_r + 1e-12)[0]
        return float((ok_idx[-1] + 1) / n) if len(ok_idx) > 0 else 0.0

    # Calibrated operating point: accept iff p_err < 0.50
    acc_mask = p < 0.50
    n_acc = int(acc_mask.sum())
    cov_p50 = float(n_acc / n)
    accepted_fcr_p50 = float(y[acc_mask].mean()) if n_acc > 0 else 0.0
    accepted_acc_p50 = float(1.0 - accepted_fcr_p50) if n_acc > 0 else 0.0
    # Unconditional per-root accepted-wrong indicator (false-consistency acceptance hazard!)
    per_root_accepted_wrong = ((acc_mask) & (y > 0.5)).astype(np.float64)
    per_root_accepted_correct = ((acc_mask) & (y < 0.5)).astype(np.float64)
    per_root_accepted_sym_fc = ((acc_mask) & (y > 0.5) & (cs == 1)).astype(np.float64)
    n_err_total = int((y > 0.5).sum())
    abstained_err_recall = float(((~acc_mask) & (y > 0.5)).sum() / n_err_total) if n_err_total > 0 else 0.0

    return {
        "n": int(n),
        "error_rate": round(float(y.mean()), 6),
        "brier": round(brier, 6),
        "one_minus_brier": round(1.0 - brier, 6),
        "ece_10bin": round(float(ece), 6),
        "nll": round(nll, 6),
        "auroc": round(auroc, 6) if auroc is not None else None,
        "abstention": {
            "aurc": round(aurc, 6),
            "risk_at_100pct": round(risk_at_cov(1.0), 6),
            "risk_at_80pct": round(risk_at_cov(0.8), 6),
            "risk_at_60pct": round(risk_at_cov(0.6), 6),
            "risk_at_50pct": round(risk_at_cov(0.5), 6),
            "max_cov_at_10pct_risk": round(max_cov_at_risk(0.10), 6),
            "max_cov_at_15pct_risk": round(max_cov_at_risk(0.15), 6),
            "calibrated_p50_coverage": round(cov_p50, 6),
            "calibrated_p50_accepted_accuracy": round(accepted_acc_p50, 6),
            "calibrated_p50_abstained_error_recall": round(abstained_err_recall, 6),
        },
        "false_consistency": {
            "calibrated_p50_accepted_fcr_conditional": round(accepted_fcr_p50, 6),
            "calibrated_p50_accepted_wrong_rate_unconditional": round(float(per_root_accepted_wrong.mean()), 6),
            "calibrated_p50_accepted_sym_fc_rate": round(float(per_root_accepted_sym_fc.mean()), 6),
            "fcr_at_60pct_cov": round(risk_at_cov(0.6), 6),
            "fcr_at_80pct_cov": round(risk_at_cov(0.8), 6),
        },
        "_per_root_one_minus_brier": (1.0 - brier_vec).tolist(),
        "_per_root_one_minus_accepted_wrong": (1.0 - per_root_accepted_wrong).tolist(),
        "_per_root_accepted_correct": per_root_accepted_correct.tolist(),
    }


def _demean_by_family(x: np.ndarray, fams: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    for f in np.unique(fams):
        m = fams == f
        out[m] = x[m] - np.mean(x[m])
    return out


def within_family_partial_corr(
    x: np.ndarray,
    y: np.ndarray,
    fams: np.ndarray,
    covs: list[np.ndarray] | None = None,
) -> tuple[float, float]:
    xr = _demean_by_family(x, fams)
    yr = _demean_by_family(y, fams)
    if covs:
        C = np.column_stack([_demean_by_family(c, fams) for c in covs])
        bx, *_ = np.linalg.lstsq(C, xr, rcond=None)
        by, *_ = np.linalg.lstsq(C, yr, rcond=None)
        xr = xr - C @ bx
        yr = yr - C @ by
    if np.std(xr) < 1e-12 or np.std(yr) < 1e-12:
        return 0.0, 1.0
    r, p = stats.pearsonr(xr, yr)
    return float(r), float(p)


def evaluate_within_family_arm(
    fams: np.ndarray,
    y_err: np.ndarray,
    p_err: np.ndarray,
    c_sym: np.ndarray,
) -> dict[str, Any]:
    per_fam: dict[str, Any] = {}
    aucs: list[float] = []
    briers: list[float] = []
    for fam in sorted(np.unique(fams)):
        m = fams == fam
        res = evaluate_calibration_and_abstention(y_err[m], p_err[m], c_sym[m])
        # Strip private arrays
        clean = {k: v for k, v in res.items() if not k.startswith("_")}
        per_fam[str(fam)] = clean
        briers.append(float(clean["brier"]))
        if clean["auroc"] is not None:
            aucs.append(float(clean["auroc"]))
    return {
        "per_family": per_fam,
        "within_family_macro_auroc_nondeg": round(float(np.mean(aucs)), 6) if aucs else None,
        "within_family_macro_brier": round(float(np.mean(briers)), 6) if briers else None,
        "within_family_macro_one_minus_brier": round(float(1.0 - np.mean(briers)), 6) if briers else None,
    }


def compute_scalar_contraction_audit(
    scalars_cal: dict[str, np.ndarray],
    scalars_ev: dict[str, np.ndarray],
    sym_ev: list[dict[str, Any]],
    split_name: str,
) -> dict[str, Any]:
    """Direct zero-model audit of raw two-clock contraction scalars vs exact correctness & FC."""
    fams = np.array([s["family"] for s in sym_ev])
    y_ok = np.array([s["exact"] for s in sym_ev], dtype=np.float64)
    toks = np.array([s["generated_tokens"] for s in sym_ev], dtype=np.float64)
    boxed = np.array([s["c_fmt"] for s in sym_ev], dtype=np.float64)
    c_sym = np.array([s["c_sym"] for s in sym_ev], dtype=np.int64)

    # Calibrated high-contraction threshold from cal_96 median (zero leakage!)
    tau_cal_med = float(np.median(scalars_cal["diff_t16_log_contract"]))
    tau_cal_q67 = float(np.quantile(scalars_cal["diff_t16_log_contract"], 2.0 / 3.0))

    k16 = scalars_ev["diff_t16_log_contract"]
    hi_med = k16 >= tau_cal_med
    hi_q67 = k16 >= tau_cal_q67

    fcr_by_fam: dict[str, Any] = {}
    for fam in sorted(np.unique(fams)):
        m = fams == fam
        m_hi = m & hi_med
        m_lo = m & (~hi_med)
        fcr_by_fam[str(fam)] = {
            "n": int(m.sum()),
            "exact_rate": round(float(y_ok[m].mean()), 6),
            "c_fmt_rate": round(float(boxed[m].mean()), 6),
            "c_sym_rate": round(float(c_sym[m].mean()), 6),
            "fc_sym_rate": round(float(((c_sym == 1) & (y_ok == 0) & m).sum() / m.sum()), 6),
            "n_high_contraction_cal_med": int(m_hi.sum()),
            "fcr_given_high_contraction": round(float(1.0 - y_ok[m_hi].mean()), 6) if m_hi.any() else None,
            "fcr_given_low_contraction": round(float(1.0 - y_ok[m_lo].mean()), 6) if m_lo.any() else None,
            "mean_kappa_t16_ok": round(float(k16[m & (y_ok == 1)].mean()), 6) if (m & (y_ok == 1)).any() else None,
            "mean_kappa_t16_err": round(float(k16[m & (y_ok == 0)].mean()), 6) if (m & (y_ok == 0)).any() else None,
        }

    # Scalar correlations: pooled vs within-family vs within-family controlling for tok+boxed vs boxed-only
    nondeg_fams = [f for f in np.unique(fams) if len(np.unique(y_ok[fams == f])) >= 2]
    nondeg_mask = np.isin(fams, nondeg_fams)
    boxed_nondeg = nondeg_mask & (boxed == 1)

    metrics_list = (
        "prefill_log_contract",
        "prefill_neg_d23",
        "diff_t0_log_contract",
        "diff_t16_log_contract",
        "diff_t16_neg_d23",
        "diff_t31_log_contract",
        "diff_t31_neg_d23",
        "diff_clock_log_contract",
        "cross_clock_kappa_drift",
        "block0_p1_rise",
        "output_top1_prob",
    )
    scalar_table: dict[str, Any] = {}
    for mk in metrics_list:
        vals = scalars_ev[mk]
        auc_pool = binary_auroc(y_ok.astype(np.int64), vals)
        rho_pool, p_pool = stats.spearmanr(vals, y_ok)
        r_wf, p_wf = within_family_partial_corr(vals[nondeg_mask], y_ok[nondeg_mask], fams[nondeg_mask])
        r_wfc, p_wfc = within_family_partial_corr(
            vals[nondeg_mask], y_ok[nondeg_mask], fams[nondeg_mask],
            covs=[toks[nondeg_mask], boxed[nondeg_mask]],
        )
        r_box, p_box = within_family_partial_corr(vals[boxed_nondeg], y_ok[boxed_nondeg], fams[boxed_nondeg])
        per_fam_auc: dict[str, Any] = {}
        for fam in sorted(np.unique(fams)):
            m = fams == fam
            au = binary_auroc(y_ok[m].astype(np.int64), vals[m])
            if au is not None:
                rh, pv = stats.spearmanr(vals[m], y_ok[m])
                per_fam_auc[str(fam)] = {"auroc": round(au, 6), "spearman_rho": round(float(rh), 6), "p": round(float(pv), 6)}
            else:
                per_fam_auc[str(fam)] = {"auroc": None, "spearman_rho": None, "p": None}
        scalar_table[mk] = {
            "pooled_auroc": round(auc_pool, 6) if auc_pool is not None else None,
            "pooled_spearman_rho": round(float(rho_pool), 6),
            "pooled_p": round(float(p_pool), 6),
            "within_family_r": round(r_wf, 6),
            "within_family_p": round(p_wf, 6),
            "within_family_ctrl_tok_box_r": round(r_wfc, 6),
            "within_family_ctrl_tok_box_p": round(p_wfc, 6),
            "within_family_boxed_only_r": round(r_box, 6),
            "within_family_boxed_only_p": round(p_box, 6),
            "per_family": per_fam_auc,
        }

    return {
        "split": split_name,
        "cal_kappa_t16_median_threshold": round(tau_cal_med, 6),
        "cal_kappa_t16_upper_tertile_threshold": round(tau_cal_q67, 6),
        "aggregate_fcr_given_high_contraction_cal_med": round(float(1.0 - y_ok[hi_med].mean()), 6) if hi_med.any() else None,
        "aggregate_fcr_given_high_contraction_cal_q67": round(float(1.0 - y_ok[hi_q67].mean()), 6) if hi_q67.any() else None,
        "per_family_fcr_and_contraction": fcr_by_fam,
        "scalar_contraction_correlations": scalar_table,
    }


def _make_nonidentity_visit_perms(n_roots: int, n_draws: int, seed: int) -> list[np.ndarray]:
    """Generate deterministic per-root non-identity permutations of visits (0,1,2,3)."""
    rng = np.random.default_rng(seed)
    all_non_id = [
        p for p in [
            (0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1),
            (1, 0, 2, 3), (1, 0, 3, 2), (1, 2, 0, 3), (1, 2, 3, 0), (1, 3, 0, 2), (1, 3, 2, 0),
            (2, 0, 1, 3), (2, 0, 3, 1), (2, 1, 0, 3), (2, 1, 3, 0), (2, 3, 0, 1), (2, 3, 1, 0),
            (3, 0, 1, 2), (3, 0, 2, 1), (3, 1, 0, 2), (3, 1, 2, 0), (3, 2, 0, 1), (3, 2, 1, 0),
        ]
    ]
    draws = []
    for _ in range(n_draws):
        idx = rng.integers(0, len(all_non_id), size=n_roots)
        draws.append(np.array([all_non_id[j] for j in idx], dtype=np.int64))
    return draws


def run_full_two_clock_evaluation(
    *,
    nk01_dir: Path,
    work_dir: Path,
    out_receipts_dir: Path,
    evalmath_preflight_py: Path | None,
    n_shuffled_draws: int = 16,
) -> dict[str, Any]:
    """Execute complete root-disjoint CPU analysis, EvalMath preflights, and MAM-02 frontiers."""
    t_total0 = time.perf_counter()
    custody_check = verify_nk01_custody_and_seal(nk01_dir, work_dir)

    splits_dir = work_dir / "splits"
    cap_dir = work_dir / "captures"

    # Load root-disjoint splits (cal_96 fit only; dev_seen_72 & dev_unseen_72 zero-refit eval)
    loaded: dict[str, dict[str, Any]] = {}
    for sname in ("cal_96", "dev_seen_72", "dev_unseen_72"):
        rows = _load_jsonl(splits_dir / f"{sname}.jsonl")
        recs = _load_jsonl(cap_dir / f"{sname}_records.jsonl")
        txt_path = cap_dir / f"local_only_{sname}_texts.jsonl"
        txts = _load_jsonl(txt_path) if txt_path.is_file() else None
        t_io0 = time.perf_counter()
        act = _load_npz(cap_dir / f"{sname}_activations.npz")
        io_ms = (time.perf_counter() - t_io0) * 1000.0
        t_sym0 = time.perf_counter()
        sym = evaluate_symbolic_oracles(rows, recs, txts)
        sym_ms = (time.perf_counter() - t_sym0) * 1000.0
        t_feat0 = time.perf_counter()
        blocks, scalars = extract_feature_blocks(act, recs, sym)
        feat_ms = (time.perf_counter() - t_feat0) * 1000.0
        loaded[sname] = {
            "rows": rows, "recs": recs, "act": act, "sym": sym,
            "blocks": blocks, "scalars": scalars,
            "npz_load_ms": io_ms, "sym_check_ms": sym_ms, "feat_extract_ms": feat_ms,
        }

    # Verify zero root overlap across loaded splits
    all_rids = [r["root_id"] for s in loaded.values() for r in s["rows"]]
    assert len(all_rids) == len(set(all_rids)) == 240

    # 1. Exact symbolic oracle contingency summary (fictional state tracking, constraint puzzles, arithmetic)
    symbolic_summary: dict[str, Any] = {}
    for sname in ("cal_96", "dev_seen_72", "dev_unseen_72"):
        sym = loaded[sname]["sym"]
        by_fam: dict[str, Any] = {}
        for fam in sorted({s["family"] for s in sym}):
            sub = [s for s in sym if s["family"] == fam]
            n_f = len(sub)
            by_fam[fam] = {
                "domain": sub[0]["domain"],
                "n": n_f,
                "c_fmt": sum(s["c_fmt"] for s in sub),
                "c_type": sum(s["c_type"] for s in sub),
                "c_sub": sum(s["c_sub"] for s in sub),
                "c_sym": sum(s["c_sym"] for s in sub),
                "exact": sum(s["exact"] for s in sub),
                "fc_sym": sum(s["fc_sym"] for s in sub),
                "fc_sub": sum(s["fc_sub"] for s in sub),
                "type_violation": sum(s["type_violation"] for s in sub),
                "budget_truncation_error": sum(s["budget_truncation_error"] for s in sub),
                "revision_cues": sum(s["has_revision_cue"] for s in sub),
                "exact_rate": round(sum(s["exact"] for s in sub) / n_f, 6),
                "fc_sym_rate": round(sum(s["fc_sym"] for s in sub) / n_f, 6),
                "type_violation_rate": round(sum(s["type_violation"] for s in sub) / n_f, 6),
            }
        symbolic_summary[sname] = by_fam

    # 2. Raw scalar contraction vs. correctness & FCR audit (zero model weights!)
    scalar_audits = {
        "dev_seen_72": compute_scalar_contraction_audit(
            loaded["cal_96"]["scalars"], loaded["dev_seen_72"]["scalars"], loaded["dev_seen_72"]["sym"], "dev_seen_72"
        ),
        "dev_unseen_72": compute_scalar_contraction_audit(
            loaded["cal_96"]["scalars"], loaded["dev_unseen_72"]["scalars"], loaded["dev_unseen_72"]["sym"], "dev_unseen_72"
        ),
        "cal_plus_dev_seen_168_diagnostic": compute_scalar_contraction_audit(
            loaded["cal_96"]["scalars"],
            {k: np.concatenate([loaded["cal_96"]["scalars"][k], loaded["dev_seen_72"]["scalars"][k]]) for k in loaded["cal_96"]["scalars"]},
            loaded["cal_96"]["sym"] + loaded["dev_seen_72"]["sym"],
            "cal_plus_dev_seen_168_diagnostic",
        ),
    }

    # 3. Fit all controls & contraction arms STRICTLY on cal_96; evaluate ZERO-REFIT on dev_seen_72 & dev_unseen_72
    y_cal = np.array([s["behavioral_error"] for s in loaded["cal_96"]["sym"]], dtype=np.int64)
    y_ds = np.array([s["behavioral_error"] for s in loaded["dev_seen_72"]["sym"]], dtype=np.int64)
    y_du = np.array([s["behavioral_error"] for s in loaded["dev_unseen_72"]["sym"]], dtype=np.int64)
    fams_ds = np.array([s["family"] for s in loaded["dev_seen_72"]["sym"]])
    fams_du = np.array([s["family"] for s in loaded["dev_unseen_72"]["sym"]])
    csym_ds = np.array([s["c_sym"] for s in loaded["dev_seen_72"]["sym"]], dtype=np.int64)
    csym_du = np.array([s["c_sym"] for s in loaded["dev_unseen_72"]["sym"]], dtype=np.int64)

    # Exact cal_96 domain prior lookup (zero regularization bias!)
    cal_dom_priors: dict[str, float] = {}
    for dom in ("arithmetic", "logic", "storyworld"):
        sub = [s["behavioral_error"] for s in loaded["cal_96"]["sym"] if s["domain"] == dom]
        cal_dom_priors[dom] = float(np.mean(sub))

    arm_names = [
        "ctrl_domain_prior",
        "ctrl_output_confidence",
        "ctrl_residual_magnitude",
        "ctrl_visit_index",
        "ctrl_base_controls",
        "arm_rec_contraction_only",
        "arm_two_clock_only",
        "arm_base_plus_rec_contraction",
        "arm_base_plus_two_clock",
        "arm_symbolic_type_gate_plus_outconf",
    ]

    # Measure per-arm cold fit & per-root CPU inference + feature cost transparently
    nk01_capture_ms_per_root = 8002.541  # From NK-01 Q4 receipt (traced pass)
    nk01_clean_ms_per_root = 8499.328    # From NK-01 Q4 receipt (untraced pass)
    act_uses_internal = {
        "ctrl_domain_prior": False,
        "ctrl_output_confidence": False,
        "ctrl_residual_magnitude": True,
        "ctrl_visit_index": True,
        "ctrl_base_controls": True,
        "arm_rec_contraction_only": True,
        "arm_two_clock_only": True,
        "arm_base_plus_rec_contraction": True,
        "arm_base_plus_two_clock": True,
        "arm_symbolic_type_gate_plus_outconf": False,
        "ctrl_shuffled_phase_postfit": True,
        "ctrl_shuffled_phase_refit": True,
    }

    arm_models: dict[str, Any] = {}
    arm_preds: dict[str, dict[str, np.ndarray]] = {"dev_seen_72": {}, "dev_unseen_72": {}}
    arm_costs: dict[str, dict[str, Any]] = {}

    # Time feature extraction per root separately for output-only vs activation-reading arms
    cpu_io_per_root_ms = loaded["dev_seen_72"]["npz_load_ms"] / 72.0
    cpu_feat_per_root_ms = loaded["dev_seen_72"]["feat_extract_ms"] / 72.0
    cpu_sym_per_root_ms = loaded["dev_seen_72"]["sym_check_ms"] / 72.0

    for aname in arm_names:
        t0 = time.perf_counter()
        if aname == "ctrl_domain_prior":
            fit_ms = (time.perf_counter() - t0) * 1000.0
            t_inf0 = time.perf_counter()
            for _ in range(50):
                p_ds = np.array([cal_dom_priors[s["domain"]] for s in loaded["dev_seen_72"]["sym"]], dtype=np.float64)
                p_du = np.array([cal_dom_priors[s["domain"]] for s in loaded["dev_unseen_72"]["sym"]], dtype=np.float64)
            inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / (50.0 * 144.0)
            n_params = 3
            best_lam = 0.0
        else:
            X_cal = loaded["cal_96"]["blocks"][aname]
            X_ds = loaded["dev_seen_72"]["blocks"][aname]
            X_du = loaded["dev_unseen_72"]["blocks"][aname]
            clf, mu, sd, best_lam = _fit_logreg_cv(X_cal, y_cal)
            fit_ms = (time.perf_counter() - t0) * 1000.0
            t_inf0 = time.perf_counter()
            for _ in range(50):
                p_ds = _predict_err_prob(clf, mu, sd, X_ds)
                p_du = _predict_err_prob(clf, mu, sd, X_du)
            inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / (50.0 * 144.0)
            if aname == "arm_symbolic_type_gate_plus_outconf":
                # Deterministic gold-free hard gate: illegal boxed token (c_fmt=1, c_type=0) => error!
                tv_ds = np.array([s["type_violation"] for s in loaded["dev_seen_72"]["sym"]], dtype=bool)
                tv_du = np.array([s["type_violation"] for s in loaded["dev_unseen_72"]["sym"]], dtype=bool)
                p_ds = np.where(tv_ds, 0.995, p_ds)
                p_du = np.where(tv_du, 0.995, p_du)
            arm_models[aname] = (clf, mu, sd)
            n_params = int(X_cal.shape[1] + 1)

        arm_preds["dev_seen_72"][aname] = p_ds
        arm_preds["dev_unseen_72"][aname] = p_du

        uses_act = act_uses_internal[aname]
        if aname == "ctrl_domain_prior":
            per_root_cpu_ms = inf_ms
        elif aname == "ctrl_output_confidence":
            per_root_cpu_ms = inf_ms + 0.005  # trivial scalar read from logits summary
        elif aname == "arm_symbolic_type_gate_plus_outconf":
            per_root_cpu_ms = inf_ms + cpu_sym_per_root_ms + 0.005
        else:
            per_root_cpu_ms = inf_ms + cpu_io_per_root_ms + cpu_feat_per_root_ms

        arm_costs[aname] = {
            "cold_fit_cpu_ms": round(fit_ms, 4),
            "scoring_only_ms_per_root": round(inf_ms, 6),
            "complete_cpu_measurement_ms_per_root": round(per_root_cpu_ms, 6),
            "requires_internal_activations": uses_act,
            "activation_bytes_per_root_cached": int((6 * 2 + 6 * 6) * 2048 * 2) if uses_act else 0,
            "param_count": n_params,
            "selected_l2_lambda": best_lam,
            "nk02_gpu_vram_mib": 0,
            "upstream_nk01_traced_ms_per_root_attribution": nk01_capture_ms_per_root if uses_act else nk01_clean_ms_per_root,
        }

    # 4. Shuffled-phase controls (16 deterministic per-root non-identity visit permutations):
    #    (a) Post-fit: evaluate frozen arm_rec_contraction_only on visit-scrambled dev traces
    #    (b) Refit (BPD SUB-06): scramble cal_96 visits BEFORE fitting, evaluate zero-refit on dev!
    #    (c) Matched incremental sham draws for EvalMath preflight.py: base_controls + phase-scrambled contraction!
    perms_cal = _make_nonidentity_visit_perms(96, n_shuffled_draws, seed=202612251)
    perms_ds = _make_nonidentity_visit_perms(72, n_shuffled_draws, seed=202612252)
    perms_du = _make_nonidentity_visit_perms(72, n_shuffled_draws, seed=202612253)

    clf_rec, mu_rec, sd_rec = arm_models["arm_rec_contraction_only"]
    postfit_ds_draws, postfit_du_draws = [], []
    refit_ds_draws, refit_du_draws = [], []
    sham_inc_rec_ds_draws, sham_inc_rec_du_draws = [], []
    sham_inc_tc_ds_draws, sham_inc_tc_du_draws = [], []

    t_shuf0 = time.perf_counter()
    base_brier_ds = (arm_preds["dev_seen_72"]["ctrl_base_controls"] - y_ds) ** 2
    base_brier_du = (arm_preds["dev_unseen_72"]["ctrl_base_controls"] - y_du) ** 2
    out_brier_ds = (arm_preds["dev_seen_72"]["ctrl_output_confidence"] - y_ds) ** 2
    out_brier_du = (arm_preds["dev_unseen_72"]["ctrl_output_confidence"] - y_du) ** 2
    sham_vs_out_ds_draws, sham_vs_out_du_draws = [], []

    for d_i in range(n_shuffled_draws):
        b_cal_s, _ = extract_feature_blocks(loaded["cal_96"]["act"], loaded["cal_96"]["recs"], loaded["cal_96"]["sym"], visit_perm_per_root=perms_cal[d_i])
        b_ds_s, _ = extract_feature_blocks(loaded["dev_seen_72"]["act"], loaded["dev_seen_72"]["recs"], loaded["dev_seen_72"]["sym"], visit_perm_per_root=perms_ds[d_i])
        b_du_s, _ = extract_feature_blocks(loaded["dev_unseen_72"]["act"], loaded["dev_unseen_72"]["recs"], loaded["dev_unseen_72"]["sym"], visit_perm_per_root=perms_du[d_i])

        # (a) Post-fit shuffled-phase
        postfit_ds_draws.append(_predict_err_prob(clf_rec, mu_rec, sd_rec, b_ds_s["arm_rec_contraction_only"]))
        postfit_du_draws.append(_predict_err_prob(clf_rec, mu_rec, sd_rec, b_du_s["arm_rec_contraction_only"]))

        # (b) Refit shuffled-phase (BPD SUB-06)
        c_sr, m_sr, s_sr, _ = _fit_logreg_cv(b_cal_s["arm_rec_contraction_only"], y_cal)
        p_sr_ds = _predict_err_prob(c_sr, m_sr, s_sr, b_ds_s["arm_rec_contraction_only"])
        p_sr_du = _predict_err_prob(c_sr, m_sr, s_sr, b_du_s["arm_rec_contraction_only"])
        refit_ds_draws.append(p_sr_ds)
        refit_du_draws.append(p_sr_du)
        sham_vs_out_ds_draws.append((out_brier_ds - (p_sr_ds - y_ds) ** 2).tolist())
        sham_vs_out_du_draws.append((out_brier_du - (p_sr_du - y_du) ** 2).tolist())

        # (c) Incremental shuffled-phase sham: real ctrl_base_controls + scrambled contraction
        X_cal_sh_inc = np.column_stack([loaded["cal_96"]["blocks"]["ctrl_base_controls"], b_cal_s["arm_rec_contraction_only"]])
        X_ds_sh_inc = np.column_stack([loaded["dev_seen_72"]["blocks"]["ctrl_base_controls"], b_ds_s["arm_rec_contraction_only"]])
        X_du_sh_inc = np.column_stack([loaded["dev_unseen_72"]["blocks"]["ctrl_base_controls"], b_du_s["arm_rec_contraction_only"]])
        c_si, m_si, s_si, _ = _fit_logreg_cv(X_cal_sh_inc, y_cal)
        p_si_ds = _predict_err_prob(c_si, m_si, s_si, X_ds_sh_inc)
        p_si_du = _predict_err_prob(c_si, m_si, s_si, X_du_sh_inc)
        sham_inc_rec_ds_draws.append((base_brier_ds - (p_si_ds - y_ds) ** 2).tolist())
        sham_inc_rec_du_draws.append((base_brier_du - (p_si_du - y_du) ** 2).tolist())

        # Also scrambled two-clock incremental sham (scramble visit perm + permute diffusion rows across cal/eval roots)
        rng_tc = np.random.default_rng(202612290 + d_i)
        tc_cal_sh = b_cal_s["arm_two_clock_only"][rng_tc.permutation(96)]
        tc_ds_sh = b_ds_s["arm_two_clock_only"][rng_tc.permutation(72)]
        tc_du_sh = b_du_s["arm_two_clock_only"][rng_tc.permutation(72)]
        X_cal_tc_sh = np.column_stack([loaded["cal_96"]["blocks"]["ctrl_base_controls"], tc_cal_sh])
        X_ds_tc_sh = np.column_stack([loaded["dev_seen_72"]["blocks"]["ctrl_base_controls"], tc_ds_sh])
        X_du_tc_sh = np.column_stack([loaded["dev_unseen_72"]["blocks"]["ctrl_base_controls"], tc_du_sh])
        c_tc, m_tc, s_tc, _ = _fit_logreg_cv(X_cal_tc_sh, y_cal)
        p_tc_ds = _predict_err_prob(c_tc, m_tc, s_tc, X_ds_tc_sh)
        p_tc_du = _predict_err_prob(c_tc, m_tc, s_tc, X_du_tc_sh)
        sham_inc_tc_ds_draws.append((base_brier_ds - (p_tc_ds - y_ds) ** 2).tolist())
        sham_inc_tc_du_draws.append((base_brier_du - (p_tc_du - y_du) ** 2).tolist())

    shuf_ms = (time.perf_counter() - t_shuf0) * 1000.0
    arm_preds["dev_seen_72"]["ctrl_shuffled_phase_postfit"] = np.mean(postfit_ds_draws, axis=0)
    arm_preds["dev_unseen_72"]["ctrl_shuffled_phase_postfit"] = np.mean(postfit_du_draws, axis=0)
    arm_preds["dev_seen_72"]["ctrl_shuffled_phase_refit"] = np.mean(refit_ds_draws, axis=0)
    arm_preds["dev_unseen_72"]["ctrl_shuffled_phase_refit"] = np.mean(refit_du_draws, axis=0)

    for sh_name in ("ctrl_shuffled_phase_postfit", "ctrl_shuffled_phase_refit"):
        arm_costs[sh_name] = {
            **arm_costs["arm_rec_contraction_only"],
            "n_shuffled_draws": n_shuffled_draws,
            "total_shuffled_eval_ms": round(shuf_ms, 2),
        }

    all_arms = arm_names + ["ctrl_shuffled_phase_postfit", "ctrl_shuffled_phase_refit"]

    # 5. Evaluate every arm (aggregate + strictly within-family) on dev_seen_72 & dev_unseen_72
    arm_evals: dict[str, dict[str, Any]] = {"dev_seen_72": {}, "dev_unseen_72": {}}
    raw_per_root: dict[str, dict[str, dict[str, list[float]]]] = {"dev_seen_72": {}, "dev_unseen_72": {}}

    for sname, y_ev, f_ev, cs_ev in [
        ("dev_seen_72", y_ds, fams_ds, csym_ds),
        ("dev_unseen_72", y_du, fams_du, csym_du),
    ]:
        for aname in all_arms:
            p = arm_preds[sname][aname]
            agg = evaluate_calibration_and_abstention(y_ev, p, cs_ev)
            wf = evaluate_within_family_arm(f_ev, y_ev, p, cs_ev)
            raw_per_root[sname][aname] = {
                "one_minus_brier": agg.pop("_per_root_one_minus_brier"),
                "one_minus_accepted_wrong": agg.pop("_per_root_one_minus_accepted_wrong"),
                "accepted_correct": agg.pop("_per_root_accepted_correct"),
            }
            arm_evals[sname][aname] = {
                "aggregate": agg,
                "within_family": wf,
                "cost": arm_costs[aname],
            }

    # 6. Paired root-level contrasts (1 - Brier: positive = BETTER calibration) + Holm-Bonferroni
    contrast_specs = [
        ("base_plus_rec_vs_base", "arm_base_plus_rec_contraction", "ctrl_base_controls"),
        ("base_plus_two_clock_vs_base", "arm_base_plus_two_clock", "ctrl_base_controls"),
        ("rec_only_vs_output_conf", "arm_rec_contraction_only", "ctrl_output_confidence"),
        ("rec_only_vs_domain_prior", "arm_rec_contraction_only", "ctrl_domain_prior"),
        ("rec_only_vs_residual_mag", "arm_rec_contraction_only", "ctrl_residual_magnitude"),
        ("rec_only_vs_visit_index", "arm_rec_contraction_only", "ctrl_visit_index"),
        ("rec_only_vs_shuffled_refit", "arm_rec_contraction_only", "ctrl_shuffled_phase_refit"),
        ("two_clock_vs_output_conf", "arm_two_clock_only", "ctrl_output_confidence"),
        ("sym_gate_vs_output_conf", "arm_symbolic_type_gate_plus_outconf", "ctrl_output_confidence"),
    ]
    paired_contrasts: dict[str, dict[str, Any]] = {}
    for sname in ("dev_seen_72", "dev_unseen_72"):
        rows_c = []
        for idx_c, (cname, trt, ctl) in enumerate(contrast_specs):
            c_brier = summarize_paired_contrast(
                cname,
                raw_per_root[sname][trt]["one_minus_brier"],
                raw_per_root[sname][ctl]["one_minus_brier"],
                seed=20261225 + idx_c * 31,
            )
            c_fcr = summarize_paired_contrast(
                f"{cname}__one_minus_acc_wrong",
                raw_per_root[sname][trt]["one_minus_accepted_wrong"],
                raw_per_root[sname][ctl]["one_minus_accepted_wrong"],
                seed=20261325 + idx_c * 31,
            )
            rows_c.append((cname, c_brier, c_fcr))
        holm_ps = holm_bonferroni([r[1]["two_sided_sign_p"] for r in rows_c])
        paired_contrasts[sname] = {}
        for (cname, cb, cf), hp in zip(rows_c, holm_ps):
            cb["holm_adjusted_sign_p"] = round(float(hp), 6)
            paired_contrasts[sname][cname] = {
                "one_minus_brier_gain": cb,
                "one_minus_accepted_wrong_gain": cf,
            }

    # Within-Storyworld (fictional state tracking: S1 on dev_seen, S2 on dev_unseen) paired contrasts!
    storyworld_contrasts: dict[str, Any] = {}
    for sname, fam_name, f_ev in [
        ("dev_seen_72", "S1_storyworld_relay", fams_ds),
        ("dev_unseen_72", "S2_storyworld_vault", fams_du),
    ]:
        idx_m = np.where(f_ev == fam_name)[0]
        storyworld_contrasts[fam_name] = {}
        for cname, trt, ctl in [
            ("base_plus_rec_vs_base", "arm_base_plus_rec_contraction", "ctrl_base_controls"),
            ("rec_only_vs_output_conf", "arm_rec_contraction_only", "ctrl_output_confidence"),
            ("rec_only_vs_shuffled_refit", "arm_rec_contraction_only", "ctrl_shuffled_phase_refit"),
            ("sym_gate_vs_output_conf", "arm_symbolic_type_gate_plus_outconf", "ctrl_output_confidence"),
        ]:
            storyworld_contrasts[fam_name][cname] = summarize_paired_contrast(
                f"{fam_name}__{cname}",
                np.asarray(raw_per_root[sname][trt]["one_minus_brier"])[idx_m],
                np.asarray(raw_per_root[sname][ctl]["one_minus_brier"])[idx_m],
                seed=20261401,
            )

    # 7. Official frozen upstream EvalMath preflight.py --strict --report (8 primary contrasts)
    evalmath_reports: dict[str, Any] = {}
    if evalmath_preflight_py is not None and evalmath_preflight_py.is_file():
        em_specs = [
            ("dev_seen_72", "base_plus_rec_vs_base", "arm_base_plus_rec_contraction", "ctrl_base_controls", sham_inc_rec_ds_draws),
            ("dev_unseen_72", "base_plus_rec_vs_base", "arm_base_plus_rec_contraction", "ctrl_base_controls", sham_inc_rec_du_draws),
            ("dev_seen_72", "base_plus_two_clock_vs_base", "arm_base_plus_two_clock", "ctrl_base_controls", sham_inc_tc_ds_draws),
            ("dev_unseen_72", "base_plus_two_clock_vs_base", "arm_base_plus_two_clock", "ctrl_base_controls", sham_inc_tc_du_draws),
            ("dev_seen_72", "rec_only_vs_output_conf", "arm_rec_contraction_only", "ctrl_output_confidence", sham_vs_out_ds_draws),
            ("dev_unseen_72", "rec_only_vs_output_conf", "arm_rec_contraction_only", "ctrl_output_confidence", sham_vs_out_du_draws),
            ("dev_seen_72", "rec_only_vs_shuffled_refit", "arm_rec_contraction_only", "ctrl_shuffled_phase_refit",
             [(np.asarray(d) - arm_preds["dev_seen_72"]["ctrl_shuffled_phase_refit"]).tolist() for d in refit_ds_draws]),
            ("dev_unseen_72", "rec_only_vs_shuffled_refit", "arm_rec_contraction_only", "ctrl_shuffled_phase_refit",
             [(np.asarray(d) - arm_preds["dev_unseen_72"]["ctrl_shuffled_phase_refit"]).tolist() for d in refit_du_draws]),
        ]
        # Note: for rec_only_vs_shuffled_refit, compute exact per-draw Brier delta vs mean shuffled refit!
        mean_sr_brier_ds = (arm_preds["dev_seen_72"]["ctrl_shuffled_phase_refit"] - y_ds) ** 2
        mean_sr_brier_du = (arm_preds["dev_unseen_72"]["ctrl_shuffled_phase_refit"] - y_du) ** 2
        em_specs[6] = (
            "dev_seen_72", "rec_only_vs_shuffled_refit", "arm_rec_contraction_only", "ctrl_shuffled_phase_refit",
            [(mean_sr_brier_ds - (d - y_ds) ** 2).tolist() for d in refit_ds_draws],
        )
        em_specs[7] = (
            "dev_unseen_72", "rec_only_vs_shuffled_refit", "arm_rec_contraction_only", "ctrl_shuffled_phase_refit",
            [(mean_sr_brier_du - (d - y_du) ** 2).tolist() for d in refit_du_draws],
        )

        em_dir = out_receipts_dir / "evalmath"
        for sname, tag, trt, ctl, sham_mat in em_specs:
            uids = [r["root_id"] for r in loaded[sname]["rows"]]
            a = np.asarray(raw_per_root[sname][trt]["one_minus_brier"])
            b = np.asarray(raw_per_root[sname][ctl]["one_minus_brier"])
            key = f"{sname}__{tag}"
            rep = run_evalmath_preflight(
                evalmath_preflight_py=evalmath_preflight_py,
                experiment_id=f"NIETZSCHE-KEY-02-{key}",
                unit_ids=uids,
                paired_effects=(a - b).tolist(),
                sham_matrix_draws_by_root=sham_mat,
                scientific_min_effect="0.02",
                target_effect="0.05",
                measurement_resolution="1/1000",
                planned_comparisons=4,
                confirm_units_planned=72,
                out_input_json=em_dir / f"{key}_input.json",
                out_report_json=em_dir / f"{key}_preflight.json",
            )
            evalmath_reports[key] = rep

    # 8. EvalMath MAM-02 3D simultaneous paired-difference frontiers (dev_seen_72 & dev_unseen_72)
    #    Coordinates (all upward-oriented):
    #      F1 = 1 - Brier (calibration quality)
    #      F2 = 1 - accepted_wrong_rate_at_p50 (1 - false-consistency acceptance hazard)
    #      F3 = -complete_cpu_measurement_ms_per_root (measurement efficiency; 0 GPU VRAM)
    frontier_arms = [
        "ctrl_domain_prior",
        "ctrl_output_confidence",
        "arm_symbolic_type_gate_plus_outconf",
        "ctrl_residual_magnitude",
        "ctrl_visit_index",
        "ctrl_base_controls",
        "arm_rec_contraction_only",
        "arm_two_clock_only",
        "arm_base_plus_rec_contraction",
        "arm_base_plus_two_clock",
        "ctrl_shuffled_phase_refit",
    ]
    neighborhood = {
        "ctrl_domain_prior": ["ctrl_output_confidence", "arm_rec_contraction_only"],
        "ctrl_output_confidence": ["ctrl_domain_prior", "arm_symbolic_type_gate_plus_outconf", "arm_rec_contraction_only", "ctrl_base_controls"],
        "arm_symbolic_type_gate_plus_outconf": ["ctrl_output_confidence", "ctrl_base_controls", "arm_base_plus_rec_contraction"],
        "ctrl_residual_magnitude": ["ctrl_visit_index", "arm_rec_contraction_only", "ctrl_base_controls"],
        "ctrl_visit_index": ["ctrl_residual_magnitude", "arm_rec_contraction_only", "ctrl_base_controls"],
        "ctrl_base_controls": ["ctrl_output_confidence", "arm_base_plus_rec_contraction", "arm_base_plus_two_clock"],
        "arm_rec_contraction_only": ["ctrl_output_confidence", "ctrl_residual_magnitude", "ctrl_shuffled_phase_refit", "arm_two_clock_only"],
        "arm_two_clock_only": ["arm_rec_contraction_only", "ctrl_output_confidence", "arm_base_plus_two_clock"],
        "arm_base_plus_rec_contraction": ["ctrl_base_controls", "arm_base_plus_two_clock", "arm_symbolic_type_gate_plus_outconf"],
        "arm_base_plus_two_clock": ["ctrl_base_controls", "arm_base_plus_rec_contraction", "arm_symbolic_type_gate_plus_outconf"],
        "ctrl_shuffled_phase_refit": ["arm_rec_contraction_only", "ctrl_output_confidence"],
    }

    mam02_frontiers: dict[str, Any] = {}
    for sname in ("dev_seen_72", "dev_unseen_72"):
        cands = {}
        for aname in frontier_arms:
            n_r = len(loaded[sname]["rows"])
            f1 = np.asarray(raw_per_root[sname][aname]["one_minus_brier"], dtype=np.float64)
            f2 = np.asarray(raw_per_root[sname][aname]["one_minus_accepted_wrong"], dtype=np.float64)
            f3 = np.full(n_r, -float(arm_costs[aname]["complete_cpu_measurement_ms_per_root"]), dtype=np.float64)
            cands[aname] = {
                "per_root_F": np.column_stack([f1, f2, f3]),
                "feasible": True,
            }
        mam02_frontiers[sname] = analyze_mam02_frontier(
            cands,
            neighborhood,
            coord_names=("one_minus_brier", "one_minus_accepted_wrong_p50", "neg_cpu_measurement_cost_ms"),
            alpha=0.05,
            seed=20261225 if sname == "dev_seen_72" else 20261226,
        )

    # 9. Non-compensatory verdict determination
    all_em_blocked = all(
        (not r.get("confirmation_authorized", False)) and r.get("statistical_gate") == "BLOCKED"
        for r in evalmath_reports.values()
    ) if evalmath_reports else True

    # Check if ANY contraction contrast beats base_controls or output_confidence cleanly on seen AND unseen
    seen_inc_rec = paired_contrasts["dev_seen_72"]["base_plus_rec_vs_base"]["one_minus_brier_gain"]
    unseen_inc_rec = paired_contrasts["dev_unseen_72"]["base_plus_rec_vs_base"]["one_minus_brier_gain"]
    seen_inc_tc = paired_contrasts["dev_seen_72"]["base_plus_two_clock_vs_base"]["one_minus_brier_gain"]
    unseen_inc_tc = paired_contrasts["dev_unseen_72"]["base_plus_two_clock_vs_base"]["one_minus_brier_gain"]

    contraction_clears_controls = (
        (seen_inc_rec["bootstrap_95_ci"][0] > 0.0 and unseen_inc_rec["bootstrap_95_ci"][0] > 0.0)
        or (seen_inc_tc["bootstrap_95_ci"][0] > 0.0 and unseen_inc_tc["bootstrap_95_ci"][0] > 0.0)
    ) and (not all_em_blocked)

    verdict_code = (
        "POSITIVE_PROMOTE_TO_CONFIRMATION_PREFLIGHT"
        if contraction_clears_controls
        else "NEGATIVE_HOLD_CONTRACTION_NO_EXPLANATORY_POWER_OVER_CONTROLS"
    )

    total_wall_s = time.perf_counter() - t_total0
    verdict = {
        "schema": "NIETZSCHE-KEY-02-VERDICT/v1",
        "experiment_id": "NIETZSCHE-KEY-02",
        "verdict": verdict_code,
        "confirmation_authorized": False,
        "nk01_confirmation_splits_status": "STRICTLY_SEALED_UNTOUCHED",
        "production_safety_claim": False,
        "lean_measurement_limitation_required": not contraction_clears_controls,
        "evalmath_preflight_summary": {
            k: {
                "verdict": v["verdict"],
                "statistical_gate": v["statistical_gate"],
                "confirmation_authorized": v["confirmation_authorized"],
                "mean_pilot_effect": v["mean_pilot_effect"],
                "mechanistic_variation_floor": v["mechanistic_variation_floor"],
                "strict_exit_code": v["_strict_exit_code"],
            }
            for k, v in evalmath_reports.items()
        },
        "primary_incremental_contrasts_1_minus_brier": {
            "dev_seen_base_plus_rec_vs_base": seen_inc_rec,
            "dev_unseen_base_plus_rec_vs_base": unseen_inc_rec,
            "dev_seen_base_plus_two_clock_vs_base": seen_inc_tc,
            "dev_unseen_base_plus_two_clock_vs_base": unseen_inc_tc,
            "dev_seen_rec_only_vs_output_conf": paired_contrasts["dev_seen_72"]["rec_only_vs_output_conf"]["one_minus_brier_gain"],
            "dev_unseen_rec_only_vs_output_conf": paired_contrasts["dev_unseen_72"]["rec_only_vs_output_conf"]["one_minus_brier_gain"],
            "dev_seen_rec_only_vs_shuffled_refit": paired_contrasts["dev_seen_72"]["rec_only_vs_shuffled_refit"]["one_minus_brier_gain"],
            "dev_unseen_rec_only_vs_shuffled_refit": paired_contrasts["dev_unseen_72"]["rec_only_vs_shuffled_refit"]["one_minus_brier_gain"],
            "dev_seen_sym_gate_vs_output_conf": paired_contrasts["dev_seen_72"]["sym_gate_vs_output_conf"]["one_minus_brier_gain"],
            "dev_unseen_sym_gate_vs_output_conf": paired_contrasts["dev_unseen_72"]["sym_gate_vs_output_conf"]["one_minus_brier_gain"],
        },
        "mam02_certified_global_frontiers": {
            sname: {
                "point_global_nondominated": mam02_frontiers[sname]["point_global_nondominated"],
                "certified_global_frontier": mam02_frontiers[sname]["certified_global_frontier"],
                "certified_dominated_by": mam02_frontiers[sname]["certified_dominated_by"],
            }
            for sname in ("dev_seen_72", "dev_unseen_72")
        },
        "total_cpu_analysis_wall_seconds": round(total_wall_s, 3),
        "custody_and_seal": custody_check,
    }

    # Write clean structured JSON receipts (zero raw Basil text!)
    out_receipts_dir.mkdir(parents=True, exist_ok=True)
    (out_receipts_dir / "custody_and_seal_check.json").write_text(
        json.dumps(custody_check, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_receipts_dir / "symbolic_oracle_audit.json").write_text(
        json.dumps({"schema": "NIETZSCHE-KEY-02-SYMBOLIC-AUDIT/v1", "splits": symbolic_summary}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_receipts_dir / "scalar_contraction_audit.json").write_text(
        json.dumps({"schema": "NIETZSCHE-KEY-02-SCALAR-CONTRACTION-AUDIT/v1", "splits": scalar_audits}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_receipts_dir / "controls_and_abstention_comparison.json").write_text(
        json.dumps(
            {
                "schema": "NIETZSCHE-KEY-02-CONTROLS-COMPARISON/v1",
                "cal_domain_error_priors": cal_dom_priors,
                "arms": arm_evals,
                "paired_contrasts": paired_contrasts,
                "storyworld_within_family_contrasts": storyworld_contrasts,
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    (out_receipts_dir / "mam02_frontier_verdict.json").write_text(
        json.dumps(
            {
                "schema": "NIETZSCHE-KEY-02-MAM02-FRONTIER/v1",
                "frontiers": mam02_frontiers,
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    (out_receipts_dir / "nk02_verdict.json").write_text(
        json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return verdict
