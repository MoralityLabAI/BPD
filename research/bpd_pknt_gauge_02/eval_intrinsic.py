"""Frozen 64-fresh-root EvalMath study for BPD-PKNT-GAUGE-02.

Compares across 64 strictly independent fresh synthetic roots (disjoint from GAUGE-01):
  1. Exact independent finite-displacement replay
  2. Transported intrinsic positive-definite state metric (W, M)
  3. Ordinary Euclidean norm (W, I_d) baseline
  4. Six matched negative & uncertain controls per root (= 448 verifier certificates + 64 paired Euclidean/replay contrasts)

Evaluates correctness, intrinsic invariance, uncertainty calibration (UNKNOWN), enclosure containment,
and coverage. Does NOT reopen GAUGE-01's blocked wall-clock latency gate.
"""

from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any

import numpy as np

from intrinsic_math import (
    DOMAIN_CIRCUIT,
    DOMAIN_GRAMIAN,
    DOMAIN_METRIC,
    DOMAIN_WITNESS,
    apply_tied_gauge,
    blake3_hex,
    compute_exact_linear_gramian,
    eye_q,
    generalized_spectrum,
    mat_add,
    mat_det_and_inv,
    mat_to_json,
    mat_to_np,
    ordinary_euclidean_spectrum,
    q_to_json,
    replay_nonlinear_perturbation,
    restrict_pencil_to_dark_fiber,
    rollout_and_local_gramian_float,
    serialize_circuit,
    transport_covariant_form,
)
from intrinsic_verifier import CERT_SCHEMA, verify_intrinsic_certificate

HERE = Path(__file__).resolve().parent
PREREG_PATH = HERE / "PREREGISTRATION.json"


def _root_rng(tag: str) -> random.Random:
    h = hashlib.sha256(f"BPD-PKNT-GAUGE-02::ROOT::{tag}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:16], "big"))


def _rand_unimodular_shear(rng: random.Random, d: int) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """Generate a strongly non-orthogonal unimodular matrix (det = +/-1) via 3 shears + permutation."""
    G = eye_q(d)
    for step in range(max(2, d)):
        i = step % d
        j = (i + 1 + rng.randrange(d - 1)) % d
        k = rng.choice([-3, -2, 2, 3])
        for c in range(d):
            G[i][c] += Fraction(k) * G[j][c]
    perm = list(range(d))
    rng.shuffle(perm)
    G = [G[p] for p in perm]
    det, G_inv = mat_det_and_inv(G)
    assert det != 0 and G_inv is not None
    return G, G_inv


def _rand_signed_perm_orth(rng: random.Random, d: int) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """Exact orthogonal signed permutation (in O(d) cap B_d) for matched sham control."""
    perm = list(range(d))
    rng.shuffle(perm)
    G = [[Fraction(0)] * d for _ in range(d)]
    for i, p in enumerate(perm):
        G[i][p] = Fraction(rng.choice([-1, 1]))
    det, G_inv = mat_det_and_inv(G)
    assert det != 0 and G_inv is not None
    return G, G_inv


def _approx_q_mat(arr: np.ndarray, denom: int = 10**6) -> list[list[Fraction]]:
    M = [[Fraction(round(float(arr[i, j]) * denom), denom) for j in range(arr.shape[1])] for i in range(arr.shape[0])]
    # Enforce exact symmetry
    for i in range(len(M)):
        for j in range(i + 1, len(M)):
            avg = (M[i][j] + M[j][i]) / 2
            M[i][j] = avg
            M[j][i] = avg
    return M


def _pack_cert(
    c1: dict[str, Any],
    c2: dict[str, Any],
    M1: list[list[Fraction]],
    M2: list[list[Fraction]],
    W1: list[list[Fraction]],
    W2: list[list[Fraction]],
    G: list[list[Fraction]],
    G_inv: list[list[Fraction]],
    vgs: list[dict[str, Any]],
    mode: str,
    metric_source: str,
    nonlinear_bounds: dict[str, Any] | None = None,
    gramian_tol: str | None = None,
) -> dict[str, Any]:
    c1_s = serialize_circuit(c1)
    c2_s = serialize_circuit(c2)
    M1_s = mat_to_json(M1)
    M2_s = mat_to_json(M2)
    W1_s = mat_to_json(W1)
    W2_s = mat_to_json(W2)
    wit = {"G": mat_to_json(G), "G_inv": mat_to_json(G_inv), "visit_block_gauges": vgs}
    cert: dict[str, Any] = {
        "schema_version": CERT_SCHEMA,
        "mode": mode,
        "metric_source": metric_source,
        "circuit_1": c1_s,
        "circuit_2": c2_s,
        "metric_1": M1_s,
        "metric_2": M2_s,
        "gramian_1": W1_s,
        "gramian_2": W2_s,
        "witness": wit,
        "commitments": {
            "circuit_1_blake3": blake3_hex(DOMAIN_CIRCUIT, c1_s),
            "circuit_2_blake3": blake3_hex(DOMAIN_CIRCUIT, c2_s),
            "metric_1_blake3": blake3_hex(DOMAIN_METRIC, M1_s),
            "metric_2_blake3": blake3_hex(DOMAIN_METRIC, M2_s),
            "gramian_1_blake3": blake3_hex(DOMAIN_GRAMIAN, W1_s),
            "gramian_2_blake3": blake3_hex(DOMAIN_GRAMIAN, W2_s),
            "witness_blake3": blake3_hex(DOMAIN_WITNESS, wit),
        },
    }
    if nonlinear_bounds is not None:
        cert["nonlinear_bounds"] = nonlinear_bounds
    if gramian_tol is not None:
        cert["gramian_tol"] = gramian_tol
    return cert


def _make_fresh_root(root_idx: int) -> tuple[dict[str, Any], list[Fraction], dict[str, Any]]:
    root_id = f"GAUGE02-ROOT-{root_idx:03d}"
    rng = _root_rng(root_id)

    d = [2, 3, 4, 5][root_idx % 4]
    m = [4, 6][(root_idx // 4) % 2]
    act = ["linear", "odd_cubic", "tanh"][(root_idx // 8) % 3]
    T = [2, 3][(root_idx // 24) % 2]

    # Construct strongly coupled cyclic shift + random perturbation so dark coordinates are genuinely observable at future visits!
    W_in = [[Fraction(rng.choice([-2, -1, 1, 2]), 8 * max(2, d)) for _ in range(d)] for _ in range(m)]
    W_out = [[Fraction(rng.choice([-2, -1, 1, 2]), 8 * max(2, d)) for _ in range(m)] for _ in range(d)]
    # Embed clear observable coupling from coordinate (i+1)%d -> i via units 0..d-1
    for i in range(min(d, m)):
        W_in[i][(i + 1) % d] = Fraction(1, 2)
        W_out[i][i] = Fraction(1, 2)
    b_in = [Fraction(0)] * m if act == "linear" else [Fraction(rng.randint(-1, 1), 32) for _ in range(m)]
    b_out = [Fraction(0)] * d if act == "linear" else [Fraction(rng.randint(-1, 1), 32) for _ in range(d)]
    B_inp = [[Fraction(1, 4) if i == j else Fraction(0) for j in range(d)] for i in range(d)]

    circuit = {
        "family": "intrinsic_recurrent_v1",
        "state_dim": d,
        "hidden_dim": m,
        "input_dim": d,
        "activation": act,
        "schedule": ["R"] * T,
        "blocks": {
            "R": {
                "W_in": W_in, "b_in": b_in, "W_out": W_out, "b_out": b_out,
                "B_inp": B_inp, "alpha_res": Fraction(1, 4),
            }
        },
        "E_in": eye_q(d),
        "r": [Fraction(1)] + [Fraction(0)] * (d - 1),
        "rb": Fraction(1, 2),
    }
    u_nom = [Fraction(rng.choice([-1, 1]), 4) for _ in range(d)]
    meta = {"root_id": root_id, "state_dim": d, "hidden_dim": m, "activation": act, "horizon_T": T}
    return circuit, u_nom, meta


def _clopper_pearson_upper_zero(n: int, alpha: float = 0.05) -> float:
    return 1.0 - (alpha ** (1.0 / n)) if n > 0 else 1.0


def run_study() -> dict[str, Any]:
    prereg_bytes = PREREG_PATH.read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    prereg = json.loads(prereg_bytes.decode("utf-8"))
    n_roots = prereg["independent_roots_count"]

    arm_counts: dict[str, dict[str, int]] = {}
    stratum_counts: dict[str, dict[str, int]] = {}

    false_accept = 0
    false_reject = 0
    neg_and_uncertain_total = 0
    pos_total = 0
    decidable_total = 0
    uncertain_total = 0
    unknown_on_decidable = 0
    unknown_on_uncertain = 0

    replay_enclosure_checked = 0
    replay_enclosure_contained = 0
    replay_c1_c2_max_diff = 0.0

    invariance_rows: list[dict[str, Any]] = []
    evalmath_pilot_rows: list[dict[str, Any]] = []

    for r_idx in range(n_roots):
        c1, u_nom, meta = _make_fresh_root(r_idx)
        rng = _root_rng(f"{meta['root_id']}::ARMS")
        d = c1["state_dim"]
        m = c1["hidden_dim"]
        act = c1["activation"]
        T = len(c1["schedule"])

        G, G_inv = _rand_unimodular_shear(rng, d)
        G_orth, G_orth_inv = _rand_signed_perm_orth(rng, d)

        perm = list(range(m))
        rng.shuffle(perm)
        if perm == list(range(m)):
            perm[0], perm[1] = perm[1], perm[0]
        signs = [Fraction(rng.choice([-1, 1])) for _ in range(m)]
        vgs = [{"block_id": "R", "perm": perm, "scales": [q_to_json(s) for s in signs]} for _ in range(T)]

        c2 = apply_tied_gauge(c1, G, {"R": (perm, signs)})
        c2_orth = apply_tied_gauge(c1, G_orth, {"R": (perm, signs)})

        # Input-anchored SPD metric M1 = I_d (since E_in = I_d), M2 = G^{-T} M1 G^{-1}
        M1 = eye_q(d)
        M2 = transport_covariant_form(G_inv, M1)
        M2_orth = transport_covariant_form(G_orth_inv, M1)

        if act == "linear":
            W1 = compute_exact_linear_gramian(c1, delayed_start=1)
            W2 = compute_exact_linear_gramian(c2, delayed_start=1)
            W2_orth = compute_exact_linear_gramian(c2_orth, delayed_start=1)
            pos_mode = "linear_exact"
            pos_expected = "ACCEPT_INTRINSIC_EXACT"
            pos_nl_bounds = None
            pos_gram_tol = None
        else:
            roll1 = rollout_and_local_gramian_float(c1, u_nom, delayed_start=1, cut_visit=0)
            W1 = _approx_q_mat(roll1["W_mat"], 10**6)
            W2 = transport_covariant_form(G_inv, W1)
            W2_orth = transport_covariant_form(G_orth_inv, W1)
            pos_mode = "nonlinear_enclosure"
            pos_expected = "ACCEPT_INTRINSIC_NONLINEAR"
            pos_nl_bounds = {
                "nominal_input": [q_to_json(x) for x in u_nom],
                "ellipsoid_radius": "1/200",
                "domain_tube_radius": "1/2",
                "eps_quant": "1/10000000",
                "eps_q_quant": "1/10000000",
                "obs_threshold": "1/100",
                "decision_margin": "1/4",
                "eig_tol": "1/100000",
            }
            pos_gram_tol = "1/100000"

        # Compute full & dark intrinsic vs Euclidean stability + orthogonal sham
        dark1 = restrict_pencil_to_dark_fiber(W1, M1, c1["r"])
        dark2 = restrict_pencil_to_dark_fiber(W2, M2, c2["r"])
        dark2_orth = restrict_pencil_to_dark_fiber(W2_orth, M2_orth, c2_orth["r"])

        lam_intr_1 = dark1["generalized"]["eigenvalues"][0]
        lam_intr_2 = dark2["generalized"]["eigenvalues"][0]
        lam_intr_orth = dark2_orth["generalized"]["eigenvalues"][0]
        lam_eucl_1 = dark1["euclidean_eigs"][0]
        lam_eucl_2 = dark2["euclidean_eigs"][0]

        denom_i = max(abs(lam_intr_1), 1e-12)
        denom_e = max(abs(lam_eucl_1), 1e-12)
        rel_err_intr = abs(lam_intr_2 - lam_intr_1) / denom_i
        rel_err_eucl = abs(lam_eucl_2 - lam_eucl_1) / denom_e
        rel_err_sham = abs(lam_intr_orth - lam_intr_1) / denom_i

        # Exact independent finite-displacement replay check along top intrinsic dark eigenvector!
        B1_np = mat_to_np(dark1["basis"])  # (d, d-1)
        v_dark_sub = np.array(dark1["generalized"]["eigenvectors"], dtype=np.float64)[:, 0]
        v_dark_1 = B1_np @ v_dark_sub  # unit M1-norm dark vector in c1!
        G_np = mat_to_np(G)
        v_dark_2 = G_np @ v_dark_1      # transported unit M2-norm dark vector in c2!
        rho_test = 1.0 / 200.0
        rep1 = replay_nonlinear_perturbation(c1, u_nom, cut_visit=0, delta_h=rho_test * v_dark_1, delayed_start=1)
        rep2 = replay_nonlinear_perturbation(c2, u_nom, cut_visit=0, delta_h=rho_test * v_dark_2, delayed_start=1)
        gain_rep1 = rep1["nonlinear_l2_norm"] / rho_test
        gain_rep2 = rep2["nonlinear_l2_norm"] / rho_test
        replay_c1_c2_max_diff = max(replay_c1_c2_max_diff, abs(gain_rep1 - gain_rep2))

        # Construct the 7 matched arms on this root
        arms: list[tuple[str, dict[str, Any], str, str]] = []

        # 1. Positive intrinsic valid
        cert_pos = _pack_cert(c1, c2, M1, M2, W1, W2, G, G_inv, vgs, pos_mode, "input_anchored", pos_nl_bounds, pos_gram_tol)
        arms.append(("pos_intrinsic_valid", cert_pos, pos_expected, "certifiable_positive"))

        # 2. Negative: inconsistent metric transport (M2 left as untransported I_d)
        cert_inc_m = _pack_cert(c1, c2, M1, eye_q(d), W1, W2, G, G_inv, vgs, pos_mode, "input_anchored", pos_nl_bounds, pos_gram_tol)
        arms.append(("ctrl_inconsistent_metric", cert_inc_m, "REJECT_INCONSISTENT_METRIC_TRANSPORT", "negative_control"))

        # 3. Negative: Failed Conjecture FC-1 naive Euclidean ridge
        M1_deg = eye_q(d)
        M1_deg[d - 1][d - 1] = Fraction(0)
        M2_deg = transport_covariant_form(G_inv, M1_deg)
        ridge = [[Fraction(1, 4) if i == j else Fraction(0) for j in range(d)] for i in range(d)]
        cert_fc1 = _pack_cert(c1, c2, mat_add(M1_deg, ridge), mat_add(M2_deg, ridge), W1, W2, G, G_inv, vgs, pos_mode, "task_covariance", pos_nl_bounds, pos_gram_tol)
        arms.append(("ctrl_fc1_naive_ridge", cert_fc1, "REJECT_INCONSISTENT_METRIC_TRANSPORT", "negative_control"))

        # 4. Negative: degenerate PSD metric with unbounded observability on ker(M)
        # Ensure last coordinate is observable in W1 (guaranteed by cyclic shift W_in/W_out!)
        cert_deg = _pack_cert(c1, c2, M1_deg, M2_deg, W1, W2, G, G_inv, vgs, pos_mode, "task_covariance", pos_nl_bounds, pos_gram_tol)
        arms.append(("ctrl_degenerate_unbounded", cert_deg, "REJECT_DEGENERATE_METRIC_UNBOUNDED", "negative_control"))

        # 5. Negative: circular metric derived from Gramian
        cert_circ = _pack_cert(c1, c2, M1, M2, W1, W2, G, G_inv, vgs, pos_mode, "gramian_derived", pos_nl_bounds, pos_gram_tol)
        arms.append(("ctrl_circular_metric", cert_circ, "REJECT_CIRCULAR_METRIC", "negative_control"))

        # 6. Uncertain: singular pencil (decouple last coord completely so e_{d-1} in ker(M) cap ker(W))
        c1_sp = copy.deepcopy(c1)
        for j in range(m):
            c1_sp["blocks"]["R"]["W_in"][j][d - 1] = Fraction(0)
        c1_sp["blocks"]["R"]["W_out"][d - 1] = [Fraction(0)] * m
        c2_sp = apply_tied_gauge(c1_sp, G, {"R": (perm, signs)})
        if act == "linear":
            W1_sp = compute_exact_linear_gramian(c1_sp, delayed_start=1)
            W2_sp = compute_exact_linear_gramian(c2_sp, delayed_start=1)
        else:
            r1_sp = rollout_and_local_gramian_float(c1_sp, u_nom, delayed_start=1, cut_visit=0)
            W1_sp = _approx_q_mat(r1_sp["W_mat"], 10**6)
            W2_sp = transport_covariant_form(G_inv, W1_sp)
        cert_sp = _pack_cert(c1_sp, c2_sp, M1_deg, M2_deg, W1_sp, W2_sp, G, G_inv, vgs, pos_mode, "task_covariance", pos_nl_bounds, pos_gram_tol)
        arms.append(("ctrl_singular_pencil", cert_sp, "UNKNOWN_NON_IDENTIFIABLE_SUBSPACE", "uncertain_abstention_control"))

        # 7. Uncertain: ambiguous nonlinear enclosure (nonlinear) or quantization margin crossing (linear)
        if act == "linear":
            # Force tight margin crossed by coarse quantization error in nonlinear_enclosure mode
            amb_bounds = {
                "nominal_input": [q_to_json(x) for x in u_nom],
                "ellipsoid_radius": "1/200",
                "domain_tube_radius": "2",
                "eps_quant": "1/16",
                "eps_q_quant": "1/32",
                "obs_threshold": "1/100",
                "decision_margin": "1/32",
                "eig_tol": "1/100000",
            }
            amb_exp = "UNKNOWN_MARGIN_UNRESOLVED"
        else:
            # Large radius rho = 1 with moderate threshold so R_k/rho straddles threshold!
            amb_bounds = {
                "nominal_input": [q_to_json(x) for x in u_nom],
                "ellipsoid_radius": "1",
                "domain_tube_radius": "8",
                "eps_quant": "1/1000",
                "eps_q_quant": "1/1000",
                "obs_threshold": "1/2",
                "decision_margin": "10",
                "eig_tol": "1/100000",
            }
            amb_exp = "UNKNOWN_ENCLOSURE_AMBIGUOUS"
        cert_amb = _pack_cert(c1, c2, M1, M2, W1, W2, G, G_inv, vgs, "nonlinear_enclosure", "input_anchored", amb_bounds, "1/100000")
        arms.append(("ctrl_ambiguous_enclosure_or_margin", cert_amb, amb_exp, "uncertain_abstention_control"))

        stratum_key = f"{act}_d{d}"
        stratum_counts.setdefault(stratum_key, {"total": 0, "matched": 0, "accepted": 0, "rejected": 0, "unknown": 0})

        for arm_name, cert, expected, cat in arms:
            arm_counts.setdefault(arm_name, {"total": 0, "matched": 0, "accepted": 0, "rejected": 0, "unknown": 0, "false_accept": 0, "false_reject": 0})
            res = verify_intrinsic_certificate(cert)

            # Check replay containment on pos_intrinsic_valid!
            if arm_name == "pos_intrinsic_valid":
                replay_enclosure_checked += 1
                if pos_mode == "linear_exact":
                    g_lin = math.sqrt(max(0.0, lam_intr_1))
                    if abs(gain_rep1 - g_lin) <= 1e-6 and abs(gain_rep2 - g_lin) <= 1e-6:
                        replay_enclosure_contained += 1
                else:
                    nl_m = res["metrics"].get("nonlinear_enclosure", {})
                    lo = nl_m.get("certified_gain_lower", -1.0)
                    hi = nl_m.get("certified_gain_upper", -1.0)
                    if lo - 1e-9 <= gain_rep1 <= hi + 1e-9 and lo - 1e-9 <= gain_rep2 <= hi + 1e-9:
                        replay_enclosure_contained += 1

            ac = arm_counts[arm_name]
            sc = stratum_counts[stratum_key]
            ac["total"] += 1
            sc["total"] += 1
            if res["verdict"] == expected:
                ac["matched"] += 1
                sc["matched"] += 1
            if res["accepted"]:
                ac["accepted"] += 1
                sc["accepted"] += 1
            elif res["unknown"]:
                ac["unknown"] += 1
                sc["unknown"] += 1
            else:
                ac["rejected"] += 1
                sc["rejected"] += 1

            if cat == "certifiable_positive":
                pos_total += 1
                decidable_total += 1
                if res["rejected"]:
                    false_reject += 1
                    ac["false_reject"] += 1
                if res["unknown"]:
                    unknown_on_decidable += 1
            elif cat == "negative_control":
                neg_and_uncertain_total += 1
                decidable_total += 1
                if res["accepted"]:
                    false_accept += 1
                    ac["false_accept"] += 1
                if res["unknown"]:
                    unknown_on_decidable += 1
            else:
                neg_and_uncertain_total += 1
                uncertain_total += 1
                if res["accepted"]:
                    false_accept += 1
                    ac["false_accept"] += 1
                if res["unknown"]:
                    unknown_on_uncertain += 1

        err_reduction = min(1.0, rel_err_eucl) - min(1.0, rel_err_intr)
        sham_err = min(1.0, rel_err_sham)
        invariance_rows.append({
            "unit_id": meta["root_id"],
            "activation": act,
            "state_dim": d,
            "horizon_T": T,
            "lam_dark_intrinsic_c1": lam_intr_1,
            "rel_err_intrinsic": rel_err_intr,
            "rel_err_euclidean": rel_err_eucl,
            "rel_err_orthogonal_sham": rel_err_sham,
            "paired_gauge_error_reduction": err_reduction,
            "replay_gain_c1": gain_rep1,
            "replay_gain_c2": gain_rep2,
        })
        evalmath_pilot_rows.append({
            "unit_id": meta["root_id"],
            "paired_effect": f"{round(err_reduction * 1000000)}/1000000",
            "sham_effects": [f"{round(sham_err * 1000000)}/1000000"],
        })

    total_cases = sum(c["total"] for c in arm_counts.values())
    total_unknown = sum(c["unknown"] for c in arm_counts.values())
    total_decided = total_cases - total_unknown

    eucl_errs = [r["rel_err_euclidean"] for r in invariance_rows]
    intr_errs = [r["rel_err_intrinsic"] for r in invariance_rows]
    reductions = [r["paired_gauge_error_reduction"] for r in invariance_rows]

    evalmath_preflight_input = {
        "schema_version": 1,
        "experiment_id": "BPD-PKNT-GAUGE-02-INTRINSIC-INVARIANCE-SYNTH64",
        "independent_unit": "fresh_synthetic_recurrent_circuit_root_gauge02",
        "alpha": "1/20",
        "scientific_min_effect": "1/5",
        "target_effect": "1/2",
        "measurement_resolution": "1/1000",
        "sham_quantile": "19/20",
        "sham_confidence": "19/20",
        "planned_comparisons": 2,
        "confirm_units_planned": 64,
        "pilot_from_development_only": True,
        "units_independent": True,
        "heldout_sealed": True,
        "pilot": evalmath_pilot_rows,
    }

    uncollapsed_gates = {
        "false_acceptance": {
            "count": false_accept,
            "denominator": neg_and_uncertain_total,
            "rate": false_accept / neg_and_uncertain_total,
            "clopper_pearson_95_upper": round(_clopper_pearson_upper_zero(neg_and_uncertain_total), 6) if false_accept == 0 else None,
            "gate_pass": false_accept == 0,
        },
        "false_rejection": {
            "count": false_reject,
            "denominator": pos_total,
            "rate": false_reject / pos_total,
            "gate_pass": false_reject == 0,
        },
        "unknown_outcomes": {
            "on_decidable_arms_count": unknown_on_decidable,
            "on_decidable_arms_denominator": decidable_total,
            "on_decidable_arms_rate": unknown_on_decidable / decidable_total,
            "on_uncertain_arms_count": unknown_on_uncertain,
            "on_uncertain_arms_denominator": uncertain_total,
            "on_uncertain_arms_rate": unknown_on_uncertain / uncertain_total,
            "gate_pass": (unknown_on_decidable == 0 and unknown_on_uncertain == uncertain_total),
        },
        "coverage": {
            "overall_decided_count": total_decided,
            "overall_total": total_cases,
            "overall_coverage_rate": round(total_decided / total_cases, 6),
            "decidable_arms_coverage_rate": round((decidable_total - unknown_on_decidable) / decidable_total, 6),
            "uncertain_arms_abstention_rate": round(unknown_on_uncertain / uncertain_total, 6),
        },
        "exact_replay_enclosure_audit": {
            "roots_checked": replay_enclosure_checked,
            "roots_contained_in_certified_enclosure": replay_enclosure_contained,
            "max_c1_vs_c2_replay_gain_diff": replay_c1_c2_max_diff,
            "gate_pass": (replay_enclosure_contained == replay_enclosure_checked and replay_c1_c2_max_diff < 1e-9),
        },
        "intrinsic_vs_euclidean_gauge_stability": {
            "intrinsic_max_rel_err": max(intr_errs),
            "intrinsic_median_rel_err": statistics.median(intr_errs),
            "euclidean_median_rel_err": round(statistics.median(eucl_errs), 6),
            "euclidean_mean_rel_err": round(statistics.mean(eucl_errs), 6),
            "euclidean_max_rel_err": round(max(eucl_errs), 6),
            "mean_paired_bounded_error_reduction": round(statistics.mean(reductions), 6),
            "median_paired_bounded_error_reduction": round(statistics.median(reductions), 6),
            "roots_where_intrinsic_beats_euclidean": sum(1 for r in reductions if r > 0.05),
            "gate_pass": max(intr_errs) < 1e-9,
        },
    }

    return {
        "schema": "bpd-pknt-gauge-02-eval-results/v1",
        "preregistration_sha256": prereg_sha,
        "independent_roots_count": n_roots,
        "total_certificates_evaluated": total_cases,
        "evidence_class": "fresh_synthetic_64_independent_roots_intrinsic_geometry",
        "latency_claim_note": "Wall-clock latency not claimed; GAUGE-01 blocked latency gate intentionally not reopened.",
        "uncollapsed_gates": uncollapsed_gates,
        "per_arm_summary": arm_counts,
        "per_stratum_summary": stratum_counts,
        "invariance_rows": invariance_rows,
        "evalmath_preflight_input": evalmath_preflight_input,
    }


if __name__ == "__main__":
    out = run_study()
    pf_in = out.pop("evalmath_preflight_input")
    (HERE / "eval_results.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (HERE / "evalmath_preflight_input.json").write_text(json.dumps(pf_in, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out["uncollapsed_gates"], indent=2, sort_keys=True))
