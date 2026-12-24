"""Independent fail-closed CPU verifier for intrinsic recurrent observability (`BPD-PKNT-GAUGE-02`).

Checks independently of any alignment search:
1. Domain-separated BLAKE3 commitments (circuits, metrics, Gramians, witness).
2. Legal symmetry membership (`G * G_inv = I`, valid permutations/scales, tied diagonal consistency).
3. Metric non-circularity (rejects readout/Gramian-derived circular metrics!).
4. Exact rational symmetry and Sylvester LDL^T strict positive-definiteness of M_1, M_2:
   - Indefinite -> REJECT_INDEFINITE_METRIC
   - Rank-deficient with ker(M) not subset of ker(W) -> REJECT_DEGENERATE_METRIC_UNBOUNDED
   - Rank-deficient with ker(M) subset of ker(W) (singular pencil) -> UNKNOWN_NON_IDENTIFIABLE_SUBSPACE
5. Consistent contragredient metric transport G^T M_2 G = M_1 (catches untransported Euclidean metrics
   and Failed Conjecture FC-1 naive Euclidean ridges!).
6. Consistent Gramian transport G^T W_2 G = W_1 and full + dark-fiber generalized eigenvalue invariance.
7. Bounded local nonlinear + quantization remainder enclosures on the M-ellipsoid, emitting explicit
   UNKNOWN_DOMAIN_EXITED / UNKNOWN_ENCLOSURE_AMBIGUOUS / UNKNOWN_MARGIN_UNRESOLVED when evidence is insufficient.
"""

from __future__ import annotations

from fractions import Fraction
import math
import time
from typing import Any

import numpy as np

from intrinsic_math import (
    DOMAIN_CIRCUIT,
    DOMAIN_GRAMIAN,
    DOMAIN_METRIC,
    DOMAIN_WITNESS,
    Q,
    apply_tied_gauge,
    blake3_hex,
    compute_exact_linear_gramian,
    compute_intrinsic_regularity_and_enclosure,
    exact_classify_symmetric_form,
    eye_q,
    generalized_spectrum,
    mat_det_and_inv,
    mat_linf_diff,
    mat_mul,
    mat_q,
    mat_shape,
    mat_T,
    mat_vec,
    ordinary_euclidean_spectrum,
    parse_circuit,
    q_to_json,
    restrict_pencil_to_dark_fiber,
    rollout_and_local_gramian_float,
    vec_dot,
    vec_q,
    vec_sub,
)

CERT_SCHEMA = "bpd-pknt-gauge-02-intrinsic/v1"
ALLOWED_METRIC_SOURCES = ("input_anchored", "task_covariance", "controllability")


def _is_valid_perm(perm: Any, m: int) -> bool:
    return (
        isinstance(perm, list)
        and len(perm) == m
        and all(isinstance(x, int) and not isinstance(x, bool) for x in perm)
        and sorted(perm) == list(range(m))
    )


def _res(
    verdict: str,
    commit_info: dict[str, bool],
    semantic: dict[str, Any],
    reasons: list[str],
    metrics: dict[str, Any],
    t0: float,
) -> dict[str, Any]:
    return {
        "verdict": verdict,
        "accepted": verdict in ("ACCEPT_INTRINSIC_EXACT", "ACCEPT_INTRINSIC_NONLINEAR"),
        "unknown": verdict.startswith("UNKNOWN_"),
        "rejected": verdict.startswith("REJECT_"),
        "commitment_integrity": commit_info,
        "semantic_checks": semantic,
        "reasons": reasons,
        "metrics": metrics,
        "verify_latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


def _check_commitments(cert: dict[str, Any]) -> tuple[dict[str, bool], list[str]]:
    comm = cert.get("commitments")
    if not isinstance(comm, dict):
        return {"all_ok": False}, ["missing commitments block"]
    pairs = [
        ("circuit_1", "circuit_1_blake3", DOMAIN_CIRCUIT),
        ("circuit_2", "circuit_2_blake3", DOMAIN_CIRCUIT),
        ("metric_1", "metric_1_blake3", DOMAIN_METRIC),
        ("metric_2", "metric_2_blake3", DOMAIN_METRIC),
        ("gramian_1", "gramian_1_blake3", DOMAIN_GRAMIAN),
        ("gramian_2", "gramian_2_blake3", DOMAIN_GRAMIAN),
        ("witness", "witness_blake3", DOMAIN_WITNESS),
    ]
    info: dict[str, bool] = {}
    reasons: list[str] = []
    for field, key, dom in pairs:
        exp = comm.get(key)
        val = cert.get(field)
        if not isinstance(exp, str) or val is None:
            info[f"{field}_ok"] = False
            reasons.append(f"missing {field} or {key}")
            continue
        ok = blake3_hex(dom, val) == exp
        info[f"{field}_ok"] = ok
        if not ok:
            reasons.append(f"{field} BLAKE3 commitment mismatch")
    info["all_ok"] = all(info.values())
    return info, reasons


def verify_intrinsic_certificate(cert: Any) -> dict[str, Any]:
    """Top-level fail-closed verifier for intrinsic recurrent observability certificates."""
    t0 = time.perf_counter()
    if not isinstance(cert, dict) or cert.get("schema_version") != CERT_SCHEMA:
        return _res("REJECT_INCOMPLETE_EVIDENCE", {"all_ok": False}, {"schema_ok": False}, ["invalid or missing schema_version"], {}, t0)

    comm_info, comm_reasons = _check_commitments(cert)
    mode = cert.get("mode")
    if mode not in ("linear_exact", "nonlinear_enclosure"):
        return _res("REJECT_INCOMPLETE_EVIDENCE", comm_info, {"schema_ok": False}, comm_reasons + ["mode must be 'linear_exact' or 'nonlinear_enclosure'"], {}, t0)

    # 1. Metric provenance / non-circularity gate
    metric_source = cert.get("metric_source")
    if not isinstance(metric_source, str) or not metric_source.strip():
        return _res("REJECT_INCOMPLETE_EVIDENCE", comm_info, {"schema_ok": False}, comm_reasons + ["missing metric_source"], {}, t0)
    if metric_source not in ALLOWED_METRIC_SOURCES:
        return _res(
            "REJECT_CIRCULAR_METRIC",
            comm_info,
            {"schema_ok": True, "metric_noncircular_ok": False},
            comm_reasons + [f"prohibited or circular metric_source '{metric_source}' (allowed: {list(ALLOWED_METRIC_SOURCES)})"],
            {},
            t0,
        )

    # 2. Parse circuits, metrics, Gramians, and witness
    try:
        c1 = parse_circuit(cert["circuit_1"])
        c2 = parse_circuit(cert["circuit_2"])
        M1 = mat_q(cert["metric_1"])
        M2 = mat_q(cert["metric_2"])
        W1 = mat_q(cert["gramian_1"])
        W2 = mat_q(cert["gramian_2"])
        wit = cert["witness"]
        if not isinstance(wit, dict):
            raise ValueError("witness must be dict")
        G = mat_q(wit["G"])
        G_inv = mat_q(wit["G_inv"])
        visit_gauges = wit["visit_block_gauges"]
    except Exception as exc:
        return _res("REJECT_INCOMPLETE_EVIDENCE", comm_info, {"schema_ok": False}, comm_reasons + [f"incomplete or malformed payload: {exc}"], {}, t0)

    d = c1["state_dim"]
    m = c1["hidden_dim"]
    T = len(c1["schedule"])
    if (
        c2["state_dim"] != d or c2["hidden_dim"] != m or c2["input_dim"] != c1["input_dim"]
        or c2["activation"] != c1["activation"] or c2["schedule"] != c1["schedule"]
        or mat_shape(M1) != (d, d) or mat_shape(M2) != (d, d)
        or mat_shape(W1) != (d, d) or mat_shape(W2) != (d, d)
        or mat_shape(G) != (d, d) or mat_shape(G_inv) != (d, d)
        or not isinstance(visit_gauges, list) or len(visit_gauges) != T
    ):
        return _res("REJECT_INCOMPLETE_EVIDENCE", comm_info, {"schema_ok": False}, comm_reasons + ["dimension or horizon mismatch"], {}, t0)

    # 3. Legal symmetry membership + tied diagonal consistency
    det_G, _ = mat_det_and_inv(G)
    if det_G == 0 or mat_mul(G, G_inv) != eye_q(d) or mat_mul(G_inv, G) != eye_q(d):
        return _res("REJECT_INVALID_SYMMETRY", comm_info, {"schema_ok": True, "symmetry_ok": False}, comm_reasons + ["G singular or G_inv does not invert G"], {}, t0)

    first_seen: dict[str, tuple[list[int], list[Fraction]]] = {}
    for t_idx, vg in enumerate(visit_gauges):
        try:
            bid = vg["block_id"]
            perm = vg["perm"]
            scales = vec_q(vg["scales"])
        except Exception as exc:
            return _res("REJECT_INCOMPLETE_EVIDENCE", comm_info, {"schema_ok": False}, comm_reasons + [f"visit {t_idx} gauge malformed: {exc}"], {}, t0)
        if bid != c1["schedule"][t_idx] or not _is_valid_perm(perm, m) or len(scales) != m:
            return _res("REJECT_INVALID_SYMMETRY", comm_info, {"schema_ok": True, "symmetry_ok": False}, comm_reasons + [f"visit {t_idx} illegal block_id/perm/scales"], {}, t0)
        if any(s not in (Fraction(1), Fraction(-1)) for s in scales):
            return _res("REJECT_INVALID_SYMMETRY", comm_info, {"schema_ok": True, "symmetry_ok": False}, comm_reasons + [f"visit {t_idx} scales must be +/-1 for {c1['activation']}"], {}, t0)
        if bid not in first_seen:
            first_seen[bid] = (perm, scales)
        elif first_seen[bid] != (perm, scales):
            return _res("REJECT_DIAGONAL_CONSISTENCY", comm_info, {"schema_ok": True, "symmetry_ok": True, "diagonal_ok": False}, comm_reasons + [f"tied block '{bid}' inconsistent across visits"], {}, t0)

    # Verify exact circuit parameter transport c2 == g . c1
    c1_tr = apply_tied_gauge(c1, G, first_seen)
    param_diffs = [mat_linf_diff(c1_tr["E_in"], c2["E_in"]), max(abs(a - b) for a, b in zip(c1_tr["r"], c2["r"], strict=True)), abs(c1_tr["rb"] - c2["rb"])]
    for bid in first_seen:
        b1, b2 = c1_tr["blocks"][bid], c2["blocks"][bid]
        param_diffs.extend([
            mat_linf_diff(b1["W_in"], b2["W_in"]),
            max(abs(a - b) for a, b in zip(b1["b_in"], b2["b_in"], strict=True)),
            mat_linf_diff(b1["W_out"], b2["W_out"]),
            max(abs(a - b) for a, b in zip(b1["b_out"], b2["b_out"], strict=True)),
            mat_linf_diff(b1["B_inp"], b2["B_inp"]),
            abs(b1["alpha_res"] - b2["alpha_res"]),
        ])
    if max(param_diffs) != 0:
        return _res("REJECT_RECONSTRUCTION_MISMATCH", comm_info, {"schema_ok": True, "symmetry_ok": True, "diagonal_ok": True, "circuit_transport_ok": False}, comm_reasons + [f"circuit parameter transport mismatch: max_diff={q_to_json(max(param_diffs))}"], {}, t0)

    # 4. Exact rational metric SPD / rank-deficiency classification on M1 (and symmetry on M2)
    cls_M1 = exact_classify_symmetric_form(M1)
    cls_M2 = exact_classify_symmetric_form(M2)
    if cls_M1["status"] == "NOT_SYMMETRIC" or cls_M2["status"] == "NOT_SYMMETRIC":
        return _res("REJECT_INDEFINITE_METRIC", comm_info, {"schema_ok": True, "metric_spd_ok": False}, comm_reasons + ["metric matrix is not symmetric"], {}, t0)
    if cls_M1["status"] == "INDEFINITE" or cls_M2["status"] == "INDEFINITE":
        return _res("REJECT_INDEFINITE_METRIC", comm_info, {"schema_ok": True, "metric_spd_ok": False}, comm_reasons + ["metric matrix is indefinite (has negative eigenvalue)"], {}, t0)

    if cls_M1["status"] == "PSD_DEGENERATE":
        # Check ker(M1) vs ker(W1): unbounded gain vs singular non-identifiable pencil!
        ker_M1 = cls_M1["kernel_basis"]
        unbounded = any(vec_dot(v, mat_vec(W1, v)) > 0 for v in ker_M1)
        if unbounded:
            return _res(
                "REJECT_DEGENERATE_METRIC_UNBOUNDED",
                comm_info,
                {"schema_ok": True, "metric_noncircular_ok": True, "metric_spd_ok": False},
                comm_reasons + [f"degenerate PSD metric M1 (rank {cls_M1['rank']}/{d}) has nonzero observability on ker(M1) -> infinite Rayleigh quotient"],
                {"metric_1_rank": cls_M1["rank"], "state_dim": d},
                t0,
            )
        return _res(
            "UNKNOWN_NON_IDENTIFIABLE_SUBSPACE",
            comm_info,
            {"schema_ok": True, "metric_noncircular_ok": True, "metric_spd_ok": False, "singular_pencil": True},
            [f"singular matrix pencil (W1, M1): dim(ker M1 cap ker W1) = {len(ker_M1)} > 0 without declared quotient restriction"],
            {"metric_1_rank": cls_M1["rank"], "unidentifiable_dim": len(ker_M1), "state_dim": d},
            t0,
        )

    # 5. Consistent metric transport: G^T M2 G == M1 (exact rational check!)
    M1_from_M2 = mat_mul(mat_T(G), mat_mul(M2, G))
    metric_transport_diff = mat_linf_diff(M1_from_M2, M1)
    if metric_transport_diff != 0:
        return _res(
            "REJECT_INCONSISTENT_METRIC_TRANSPORT",
            comm_info,
            {"schema_ok": True, "metric_noncircular_ok": True, "metric_spd_ok": True, "metric_transport_ok": False},
            comm_reasons + [f"inconsistent metric transport: ||G^T M2 G - M1||_inf = {q_to_json(metric_transport_diff)} != 0"],
            {"metric_transport_diff": q_to_json(metric_transport_diff), "metric_transport_diff_float": float(metric_transport_diff)},
            t0,
        )

    # 6. Verify Gramian transport: G^T W2 G == W1 (exact in linear_exact, within eig_tol in nonlinear_enclosure)
    W1_from_W2 = mat_mul(mat_T(G), mat_mul(W2, G))
    gramian_transport_diff = mat_linf_diff(W1_from_W2, W1)
    gram_tol = Fraction(0) if mode == "linear_exact" else Q(cert.get("gramian_tol", "1/1000000"))

    if mode == "linear_exact":
        # Independently recompute exact rational linear observability Gramian for c1 & c2!
        W1_exact = compute_exact_linear_gramian(c1, delayed_start=1)
        W2_exact = compute_exact_linear_gramian(c2, delayed_start=1)
        if mat_linf_diff(W1, W1_exact) != 0 or mat_linf_diff(W2, W2_exact) != 0:
            return _res(
                "REJECT_GRAMIAN_MISMATCH",
                comm_info,
                {"schema_ok": True, "metric_transport_ok": True, "gramian_ok": False},
                comm_reasons + ["supplied Gramians do not match exact linear observability Gramians of circuits"],
                {},
                t0,
            )

    if gramian_transport_diff > gram_tol:
        return _res(
            "REJECT_GRAMIAN_MISMATCH",
            comm_info,
            {"schema_ok": True, "metric_transport_ok": True, "gramian_ok": False},
            comm_reasons + [f"Gramian transport mismatch: ||G^T W2 G - W1||_inf = {float(gramian_transport_diff):.3e}"],
            {},
            t0,
        )

    # 7. Compute intrinsic generalized spectra (full + dark fiber K = ker r^T) AND Euclidean baseline contrast
    full_1 = generalized_spectrum(W1, M1)
    full_2 = generalized_spectrum(W2, M2)
    dark_1 = restrict_pencil_to_dark_fiber(W1, M1, c1["r"])
    dark_2 = restrict_pencil_to_dark_fiber(W2, M2, c2["r"])
    eucl_full_1 = ordinary_euclidean_spectrum(W1)
    eucl_full_2 = ordinary_euclidean_spectrum(W2)

    full_eig_diff = max(abs(a - b) for a, b in zip(full_1["eigenvalues"], full_2["eigenvalues"], strict=True))
    eucl_full_diff = max(abs(a - b) for a, b in zip(eucl_full_1, eucl_full_2, strict=True))
    dark_eig_diff = 0.0
    dark_eucl_diff = 0.0
    dark_lam_max_1 = 0.0
    if dark_1["dark_dim"] > 0 and dark_2["dark_dim"] == dark_1["dark_dim"]:
        dark_eig_diff = max(abs(a - b) for a, b in zip(dark_1["generalized"]["eigenvalues"], dark_2["generalized"]["eigenvalues"], strict=True))
        dark_eucl_diff = max(abs(a - b) for a, b in zip(dark_1["euclidean_eigs"], dark_2["euclidean_eigs"], strict=True))
        dark_lam_max_1 = max(0.0, dark_1["generalized"]["eigenvalues"][0])

    metrics: dict[str, Any] = {
        "metric_source": metric_source,
        "metric_1_ldlt_min_pivot": q_to_json(min(cls_M1["D"])),
        "intrinsic_full_eigs_c1": full_1["eigenvalues"],
        "intrinsic_full_eigs_c2": full_2["eigenvalues"],
        "intrinsic_full_eig_max_diff": full_eig_diff,
        "intrinsic_exact_trace_c1": full_1["exact_trace"],
        "intrinsic_exact_trace_c2": full_2["exact_trace"],
        "euclidean_full_eigs_c1": eucl_full_1,
        "euclidean_full_eigs_c2": eucl_full_2,
        "euclidean_full_eig_max_diff": eucl_full_diff,
        "dark_dim": dark_1["dark_dim"],
        "intrinsic_dark_eigs_c1": dark_1["generalized"]["eigenvalues"] if dark_1["dark_dim"] > 0 else [],
        "intrinsic_dark_eigs_c2": dark_2["generalized"]["eigenvalues"] if dark_2["dark_dim"] > 0 else [],
        "intrinsic_dark_eig_max_diff": dark_eig_diff,
        "euclidean_dark_eigs_c1": dark_1["euclidean_eigs"],
        "euclidean_dark_eigs_c2": dark_2["euclidean_eigs"],
        "euclidean_dark_eig_max_diff": dark_eucl_diff,
    }

    if not comm_info["all_ok"]:
        return _res("REJECT_COMMITMENT_MISMATCH", comm_info, {"schema_ok": True, "metric_transport_ok": True, "gramian_ok": True}, comm_reasons, metrics, t0)

    if mode == "linear_exact":
        # Exact rational trace & det must match identically; float generalized eigs within 1e-9
        if full_1["exact_trace"] != full_2["exact_trace"] or full_1["exact_det"] != full_2["exact_det"] or full_eig_diff > 1e-9:
            return _res("REJECT_GRAMIAN_MISMATCH", comm_info, {"schema_ok": True, "spectral_invariance_ok": False}, ["generalized spectrum discrepancy exceeds exact tolerance"], metrics, t0)
        return _res(
            "ACCEPT_INTRINSIC_EXACT",
            comm_info,
            {"schema_ok": True, "metric_noncircular_ok": True, "metric_spd_ok": True, "metric_transport_ok": True, "gramian_ok": True, "spectral_invariance_ok": True},
            [],
            metrics,
            t0,
        )

    # 8. Nonlinear local enclosure & margin certification mode
    nl = cert.get("nonlinear_bounds")
    if not isinstance(nl, dict):
        return _res("REJECT_INCOMPLETE_EVIDENCE", comm_info, {"schema_ok": False}, ["nonlinear_enclosure mode requires nonlinear_bounds"], metrics, t0)
    try:
        nominal_u = vec_q(nl["nominal_input"])
        rho = float(Q(nl["ellipsoid_radius"]))
        domain_tube_radius = float(Q(nl["domain_tube_radius"]))
        eps_quant = float(Q(nl["eps_quant"]))
        eps_q_quant = float(Q(nl["eps_q_quant"]))
        obs_threshold = float(Q(nl["obs_threshold"]))
        decision_margin = float(Q(nl["decision_margin"]))
        eig_tol = float(Q(nl.get("eig_tol", "1/1000000")))
    except Exception as exc:
        return _res("REJECT_INCOMPLETE_EVIDENCE", comm_info, {"schema_ok": False}, [f"incomplete nonlinear_bounds: {exc}"], metrics, t0)

    if rho <= 0.0 or domain_tube_radius <= 0.0 or eps_quant < 0.0 or eps_q_quant < 0.0 or obs_threshold < 0.0 or decision_margin < 0.0:
        return _res("REJECT_INCOMPLETE_EVIDENCE", comm_info, {"schema_ok": False}, ["invalid non-positive/negative nonlinear bound"], metrics, t0)

    # Independently evaluate nominal rollout and gauge-invariant M-enclosures on BOTH c1 and c2
    roll1 = rollout_and_local_gramian_float(c1, nominal_u, delayed_start=1, cut_visit=0)
    roll2 = rollout_and_local_gramian_float(c2, nominal_u, delayed_start=1, cut_visit=0)
    encl1 = compute_intrinsic_regularity_and_enclosure(c1, M1, roll1["states"][0], rho, eps_quant, eps_q_quant, T, domain_tube_radius)
    encl2 = compute_intrinsic_regularity_and_enclosure(c2, M2, roll2["states"][0], rho, eps_quant, eps_q_quant, T, domain_tube_radius)

    g_lin = math.sqrt(max(0.0, dark_lam_max_1))
    rem_over_rho = max(encl1["R_k_over_rho"], encl2["R_k_over_rho"])
    lower_gain = max(0.0, g_lin - rem_over_rho - eig_tol)
    upper_gain = g_lin + rem_over_rho + eig_tol
    max_readout_err = max(encl1["max_readout_err"], encl2["max_readout_err"])

    metrics["nonlinear_enclosure"] = {
        "L_M_c1": encl1["L_M"],
        "L_M_c2": encl2["L_M"],
        "L_M_gauge_diff": abs(encl1["L_M"] - encl2["L_M"]),
        "H_M_c1": encl1["H_M"],
        "H_M_c2": encl2["H_M"],
        "H_M_gauge_diff": abs(encl1["H_M"] - encl2["H_M"]),
        "R_k_c1": encl1["R_k"],
        "R_k_c2": encl2["R_k"],
        "R_k_gauge_diff": abs(encl1["R_k"] - encl2["R_k"]),
        "g_lin_dark": g_lin,
        "certified_gain_lower": lower_gain,
        "certified_gain_upper": upper_gain,
        "obs_threshold": obs_threshold,
        "max_readout_err": max_readout_err,
        "decision_margin": decision_margin,
        "domain_exited": encl1["domain_exited"] or encl2["domain_exited"],
    }

    if encl1["domain_exited"] or encl2["domain_exited"]:
        return _res(
            "UNKNOWN_DOMAIN_EXITED",
            comm_info,
            {"schema_ok": True, "metric_transport_ok": True, "domain_contained": False},
            [f"propagated perturbation radius {max(encl1['max_s_M'], encl2['max_s_M']):.6g} exceeded certified tube {domain_tube_radius:.6g}"],
            metrics,
            t0,
        )

    if max_readout_err >= decision_margin:
        return _res(
            "UNKNOWN_MARGIN_UNRESOLVED",
            comm_info,
            {"schema_ok": True, "metric_transport_ok": True, "domain_contained": True, "margin_cleared": False},
            [f"propagated nonlinear+quantization readout error {max_readout_err:.6g} >= decision margin {decision_margin:.6g}"],
            metrics,
            t0,
        )

    if lower_gain <= obs_threshold:
        return _res(
            "UNKNOWN_ENCLOSURE_AMBIGUOUS",
            comm_info,
            {"schema_ok": True, "metric_transport_ok": True, "domain_contained": True, "margin_cleared": True, "enclosure_clears_threshold": False},
            [f"certified nonlinear gain lower bound {lower_gain:.6g} <= threshold {obs_threshold:.6g} (upper {upper_gain:.6g})"],
            metrics,
            t0,
        )

    return _res(
        "ACCEPT_INTRINSIC_NONLINEAR",
        comm_info,
        {"schema_ok": True, "metric_noncircular_ok": True, "metric_spd_ok": True, "metric_transport_ok": True, "gramian_ok": True, "domain_contained": True, "margin_cleared": True, "enclosure_clears_threshold": True},
        [],
        metrics,
        t0,
    )
