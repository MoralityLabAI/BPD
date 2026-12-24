"""Fail-closed GAUGE-03 observer and GAUGE-WHIR-02 statement-contract reference checker.

Implements:
1. Decision & observability tri-state certification combining finite-sample calibration CIs,
   multi-visit nonlinear enclosures, and supported-subspace membership checks;
2. Explicit comparison of the four metric strategies (exact supported-subspace restriction,
   calibrated UNKNOWN strict, covariant regularization control, rejected ad hoc Euclidean ridge);
3. Reference fail-closed checker for all 15 mandatory GAUGE-WHIR-02 statement-contract vectors.
"""

from __future__ import annotations

import json
import math
from typing import Any
import blake3
import numpy as np
from scipy.linalg import eigh

from learned_metric_core import symmetrize


ALLOWED_METRIC_SOURCES = {
    "TASK_COVARIANCE_CONTRAVARIANT",
    "REACHABILITY_CONTRAVARIANT",
    "COVARIANT_BLEND_SIGMA_CTRL",
    "INPUT_ANCHORED",
}

PROHIBITED_METRIC_SOURCES = {
    "AD_HOC_EUCLIDEAN_RIDGE",
    "MOORE_PENROSE_PSEUDOINVERSE",
    "CIRCULAR_READOUT_OR_GRAMIAN_DERIVED",
    "EVAL_SPLIT_LEAKED_COVARIANCE",
}


def canonical_blake3(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return blake3.blake3(b"BPD-PKNT-GAUGE-03/GAUGE-WHIR-02/V1:" + payload).hexdigest()


def decide_intrinsic_observability_strategy(
    strategy: str,
    obs_ci: dict[str, Any],
    nl_enc: dict[str, float],
    cond_full: float,
    supported_rank: int,
    state_dim: int,
    leakage_rel: float,
    obs_threshold: float,
    cond_strict_max: float = 1e4,
    leakage_tol: float = 0.15,
) -> dict[str, Any]:
    """Tri-state observer verdict for one of the four GAUGE-03 metric strategies.

    Returns dict with `verdict` in {CERTIFIED_OBSERVABLE, UNKNOWN_*, REJECT_*},
    `certified_gain_ci`, and diagnostic fields.
    """
    if strategy == "ad_hoc_euclidean_ridge_rejected":
        return {
            "strategy": strategy,
            "verdict": "REJECT_AD_HOC_EUCLIDEAN_RIDGE",
            "reason": "Ad hoc Euclidean ridge Sigma + eps*I violates GL_d contravariant transport (FC-1).",
            "certified_gain_ci": [0.0, float("inf")],
        }

    if obs_ci.get("degenerate_visible", False):
        return {
            "strategy": strategy,
            "verdict": "UNKNOWN_DEGENERATE_VISIBLE_COVARIANCE",
            "reason": "C Sigma C^T is singular on calibration set; Schur dark fiber undefined.",
            "certified_gain_ci": [0.0, float("inf")],
        }

    lam_lo_boot = obs_ci["boot_ci95"][0]
    lam_hi_boot = obs_ci["boot_ci95"][1]
    lam_lo_comb = obs_ci["combined_lam_ci"][0]
    lam_hi_comb = obs_ci["combined_lam_ci"][1]
    rem_ratio = nl_enc["R_k_over_rho"]

    if strategy == "calibrated_unknown_strict":
        # Strict full-space policy: requires full rank, bounded condition number,
        # bounded leakage, and full Weyl+bootstrap+nonlinear lower bound clearing obs_threshold.
        g_lo = max(0.0, math.sqrt(max(0.0, lam_lo_comb)) - rem_ratio)
        g_hi = math.sqrt(max(0.0, lam_hi_comb)) + rem_ratio
        if supported_rank < state_dim or cond_full > cond_strict_max:
            return {
                "strategy": strategy,
                "verdict": "UNKNOWN_ILL_CONDITIONED_OR_RANK_DEFICIENT",
                "reason": f"supported_rank={supported_rank}/{state_dim}, cond_full={cond_full:.2e} > {cond_strict_max:.1e}",
                "certified_gain_ci": [g_lo, g_hi],
            }
        if leakage_rel > leakage_tol:
            return {
                "strategy": strategy,
                "verdict": "UNKNOWN_UNSUPPORTED_SUBSPACE",
                "reason": f"leakage_rel={leakage_rel:.4f} > {leakage_tol}",
                "certified_gain_ci": [g_lo, g_hi],
            }
        if g_lo <= obs_threshold:
            return {
                "strategy": strategy,
                "verdict": "UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS",
                "reason": f"strict lower gain {g_lo:.4f} <= threshold {obs_threshold:.4f} (rem={rem_ratio:.4f})",
                "certified_gain_ci": [g_lo, g_hi],
            }
        return {
            "strategy": strategy,
            "verdict": "CERTIFIED_OBSERVABLE",
            "reason": "Full-space SPD metric, finite-sample Weyl+bootstrap CI, and nonlinear enclosure all clear threshold.",
            "certified_gain_ci": [g_lo, g_hi],
        }

    if strategy in ("supported_subspace_exact", "covariant_regularization_control"):
        # Supported-subspace / covariant-regularization policy: uses bootstrap CI + declared bias + nonlinear enclosure,
        # and refuses to certify if test displacement escapes supported subspace!
        bias = obs_ci.get("reg_bias_bound", 0.0)
        g_lo = max(0.0, math.sqrt(max(0.0, lam_lo_boot - bias)) - rem_ratio)
        g_hi = math.sqrt(max(0.0, lam_hi_boot + bias)) + rem_ratio
        if leakage_rel > leakage_tol:
            return {
                "strategy": strategy,
                "verdict": "UNKNOWN_UNSUPPORTED_SUBSPACE",
                "reason": f"Test displacement leaks outside calibrated supported subspace (leakage={leakage_rel:.4f}).",
                "certified_gain_ci": [g_lo, g_hi],
            }
        if g_lo <= obs_threshold:
            return {
                "strategy": strategy,
                "verdict": "UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS",
                "reason": f"supported lower gain {g_lo:.4f} <= threshold {obs_threshold:.4f} (rem={rem_ratio:.4f})",
                "certified_gain_ci": [g_lo, g_hi],
            }
        return {
            "strategy": strategy,
            "verdict": "CERTIFIED_OBSERVABLE",
            "reason": f"{strategy} cleared calibration bootstrap CI + nonlinear enclosure on supported subspace.",
            "certified_gain_ci": [g_lo, g_hi],
        }

    raise ValueError(f"Unknown metric strategy: {strategy}")


def certify_decision_margin(
    observed_margin: float,
    cal_margin_err: float,
    nl_readout_err: float,
    maha_radius: float,
    maha_cal_envelope: float,
    leakage_rel: float,
    leakage_tol: float = 0.15,
    maha_scale_limit: float = 1.25,
) -> dict[str, Any]:
    """Fail-closed decision-margin certification combining calibration CI, nonlinear error, and support envelope."""
    margin_lo = float(observed_margin - cal_margin_err - nl_readout_err)
    margin_hi = float(observed_margin + cal_margin_err + nl_readout_err)
    if leakage_rel > leakage_tol:
        return {
            "verdict": "UNKNOWN_UNSUPPORTED_SUBSPACE",
            "margin_ci": [margin_lo, margin_hi],
            "maha_ratio": float(maha_radius / max(maha_cal_envelope, 1e-12)),
        }
    if maha_radius > maha_scale_limit * max(maha_cal_envelope, 1e-12):
        return {
            "verdict": "UNKNOWN_OUT_OF_CALIBRATION_TUBE",
            "margin_ci": [margin_lo, margin_hi],
            "maha_ratio": float(maha_radius / max(maha_cal_envelope, 1e-12)),
        }
    if margin_lo <= 0.0:
        return {
            "verdict": "UNKNOWN_MARGIN_UNRESOLVED",
            "margin_ci": [margin_lo, margin_hi],
            "maha_ratio": float(maha_radius / max(maha_cal_envelope, 1e-12)),
        }
    return {
        "verdict": "CERTIFIED_DECISION",
        "margin_ci": [margin_lo, margin_hi],
        "maha_ratio": float(maha_radius / max(maha_cal_envelope, 1e-12)),
    }


def verify_gauge_whir_02_statement(bundle: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed CPU reference checker for GAUGE-WHIR-02 statement-contract/v1 test vectors.

    Covers all 15 mandatory negative/unknown vectors and valid supported-subspace / covariant-blend statements.
    """
    required_top = ("statement", "witness")
    if not isinstance(bundle, dict) or any(k not in bundle for k in required_top):
        return {"verdict": "REJECT_INCOMPLETE_EVIDENCE", "reason": "Missing statement or witness"}

    stmt = bundle["statement"]
    wit = bundle["witness"]

    if stmt.get("schema_version") != "gauge-whir-02/statement-contract/v1":
        return {"verdict": "REJECT_INCOMPLETE_EVIDENCE", "reason": "Invalid schema_version"}
    if stmt.get("zero_knowledge") is not False:
        return {"verdict": "REJECT_INCOMPLETE_EVIDENCE", "reason": "zero_knowledge must be false"}

    # Check scalar-only mature receipt without calibration metric tensor (Cohort C rule)
    if wit.get("has_calibration_metric_tensor") is False:
        return {
            "verdict": "UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR",
            "reason": "Scalar-only receipt lacks calibration covariance tensor.",
        }

    # Check BLAKE3 digest integrity
    expected_digest = stmt.get("witness_digest_blake3")
    if not expected_digest or canonical_blake3(wit) != expected_digest:
        return {"verdict": "REJECT_COMMITMENT_MISMATCH", "reason": "BLAKE3 witness digest mismatch"}

    # Check readout-blind calibration split provenance
    cal = stmt.get("calibration_provenance", {})
    src = cal.get("metric_source_enum")
    if src == "CIRCULAR_READOUT_OR_GRAMIAN_DERIVED":
        return {"verdict": "REJECT_CIRCULAR_METRIC", "reason": "Circular readout/Gramian metric prohibited"}
    if src == "AD_HOC_EUCLIDEAN_RIDGE":
        return {"verdict": "REJECT_AD_HOC_EUCLIDEAN_RIDGE", "reason": "Ad hoc Euclidean ridge prohibited (FC-1)"}
    if src == "MOORE_PENROSE_PSEUDOINVERSE":
        return {"verdict": "REJECT_MOORE_PENROSE_PSEUDOINVERSE", "reason": "Moore-Penrose pseudoinverse breaks GL_d covariance (FC-5)"}
    if src not in ALLOWED_METRIC_SOURCES:
        return {"verdict": "REJECT_INCOMPLETE_EVIDENCE", "reason": f"Disallowed metric_source_enum: {src}"}
    if not cal.get("readout_blind_attested", False):
        return {"verdict": "REJECT_READOUT_LEAKED_CALIBRATION", "reason": "Calibration split not attested readout-blind"}
    if cal.get("calibration_split_blake3") == cal.get("eval_split_blake3"):
        return {"verdict": "REJECT_READOUT_LEAKED_CALIBRATION", "reason": "Calibration split equals eval split"}

    # Check tied visit consistency
    visit_gauges = wit.get("visit_gauges", [])
    if len(visit_gauges) >= 2:
        g0 = np.asarray(visit_gauges[0], dtype=np.float64)
        for gt in visit_gauges[1:]:
            if np.max(np.abs(np.asarray(gt, dtype=np.float64) - g0)) > 1e-9:
                return {"verdict": "REJECT_DIAGONAL_CONSISTENCY", "reason": "Inconsistent tied visit gauge"}

    # Check G * G_inv = I
    try:
        G = np.asarray(wit["G"], dtype=np.float64)
        G_inv = np.asarray(wit["G_inv"], dtype=np.float64)
        Sigma1 = np.asarray(wit["Sigma1"], dtype=np.float64)
        Sigma2 = np.asarray(wit["Sigma2"], dtype=np.float64)
        O1 = np.asarray(wit["O1"], dtype=np.float64)
        O2 = np.asarray(wit["O2"], dtype=np.float64)
    except KeyError as exc:
        return {"verdict": "REJECT_INCOMPLETE_EVIDENCE", "reason": f"Missing witness tensor {exc}"}

    d = G.shape[0]
    if np.max(np.abs(G @ G_inv - np.eye(d))) > 1e-9:
        return {"verdict": "REJECT_INCONSISTENT_METRIC_TRANSPORT", "reason": "G * G_inv != I"}

    # Check PSD factor / non-indefiniteness of Sigma1
    eigs_s1 = eigh(symmetrize(Sigma1), eigvals_only=True)
    if float(np.min(eigs_s1)) < -1e-9:
        return {"verdict": "REJECT_INDEFINITE_METRIC", "reason": f"Negative eigenvalue {np.min(eigs_s1):.3e} in Sigma1"}

    # Check contravariant metric transport Sigma2 == G Sigma1 G^T
    if np.max(np.abs(G @ Sigma1 @ G.T - Sigma2)) > 1e-8:
        return {"verdict": "REJECT_INCONSISTENT_METRIC_TRANSPORT", "reason": "Sigma2 != G Sigma1 G^T"}

    # Check covariant readout transport O2 == O1 G_inv
    if np.max(np.abs(O1 @ G_inv - O2)) > 1e-8:
        return {"verdict": "REJECT_INCONSISTENT_METRIC_TRANSPORT", "reason": "O2 != O1 G^{-1}"}

    # Check degenerate metric unbounded vs singular pencil when caller supplies covariant M1 (legacy dual check)
    if "M1" in wit:
        M1 = symmetrize(np.asarray(wit["M1"], dtype=np.float64))
        m_eigs, m_vecs = eigh(M1)
        null_vecs = m_vecs[:, np.abs(m_eigs) <= 1e-10]
        if null_vecs.shape[1] > 0:
            W1 = O1.T @ O1
            null_obs = float(np.max(np.abs(null_vecs.T @ W1 @ null_vecs)))
            if null_obs > 1e-10:
                return {"verdict": "REJECT_DEGENERATE_METRIC_UNBOUNDED", "reason": "ker(M1) not subset of ker(W1)"}
            return {"verdict": "UNKNOWN_NON_IDENTIFIABLE_SUBSPACE", "reason": "Singular pencil ker(M1) subseteq ker(W1)"}

    # Check uncertainty envelope & tri-state fail-closed UNKNOWN rules
    unc = stmt.get("uncertainty_envelope", {})
    leakage = float(unc.get("unsupported_leakage", 0.0))
    leak_tol = float(unc.get("leakage_tol", 0.15))
    if leakage > leak_tol:
        return {"verdict": "UNKNOWN_UNSUPPORTED_SUBSPACE", "reason": f"leakage {leakage} > tol {leak_tol}"}

    # Output-space observability check
    S_out = symmetrize(O1 @ Sigma1 @ O1.T)
    lam_top = float(np.max(np.maximum(eigh(S_out, eigvals_only=True), 0.0)))
    cal_r = float(unc.get("cal_ci_radius", 0.0))
    nl_r = float(unc.get("nonlinear_rem_over_rho", 0.0))
    obs_th = float(unc.get("obs_threshold", 0.0))
    g_lo = max(0.0, math.sqrt(max(0.0, lam_top - cal_r)) - nl_r)
    if g_lo <= obs_th:
        return {"verdict": "UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS", "reason": f"g_lo {g_lo} <= obs_threshold {obs_th}"}

    margin = float(unc.get("decision_margin", 1.0))
    err_tot = float(unc.get("readout_err_total", 0.0))
    if margin - err_tot <= 0.0:
        return {"verdict": "UNKNOWN_MARGIN_UNRESOLVED", "reason": f"margin {margin} <= err_total {err_tot}"}

    return {
        "verdict": "ACCEPT_GAUGE_WHIR_02_INTRINSIC",
        "lam_out_top": lam_top,
        "certified_gain_lower": g_lo,
        "certified_margin_lower": margin - err_tot,
    }
