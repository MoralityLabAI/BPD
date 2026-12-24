"""14 fresh public positive, negative, and UNKNOWN fixtures for BPD-PKNT-GAUGE-02.

Includes exact matches for all mandatory negative test vectors in `whir_interface_spec.json`,
including Failed Conjecture FC-1 (naive Euclidean ridge), degenerate PSD metrics (both
unbounded and singular-pencil non-identifiable), circular Gramian-derived metrics,
inconsistent metric transport, and nonlinear enclosure / margin UNKNOWN abstentions.
"""

from __future__ import annotations

import copy
from fractions import Fraction
import json
from pathlib import Path
from typing import Any

from intrinsic_math import (
    DOMAIN_CIRCUIT,
    DOMAIN_GRAMIAN,
    DOMAIN_METRIC,
    DOMAIN_WITNESS,
    apply_tied_gauge,
    blake3_hex,
    compute_exact_linear_gramian,
    eye_q,
    mat_add,
    mat_det_and_inv,
    mat_mul,
    mat_T,
    mat_to_json,
    q_to_json,
    rollout_and_local_gramian_float,
    serialize_circuit,
    transport_covariant_form,
)
from intrinsic_verifier import CERT_SCHEMA, verify_intrinsic_certificate


def _make_base_3d_circuit(activation: str = "linear") -> dict[str, Any]:
    """3D state, 4-unit hidden, 3-visit tied circuit where dark fiber K = ker(r^T) is 2D."""
    blk = {
        "W_in": [
            [Fraction(1, 4), Fraction(1, 2), Fraction(0)],
            [Fraction(0), Fraction(1, 4), Fraction(1, 2)],
            [Fraction(1, 8), Fraction(-1, 4), Fraction(1, 4)],
            [Fraction(-1, 8), Fraction(1, 8), Fraction(1, 2)],
        ],
        "b_in": [Fraction(0), Fraction(0), Fraction(0), Fraction(0)] if activation == "linear" else [Fraction(1, 16), Fraction(-1, 16), Fraction(1, 32), Fraction(-1, 32)],
        "W_out": [
            [Fraction(1, 2), Fraction(1, 4), Fraction(0), Fraction(1, 8)],
            [Fraction(0), Fraction(1, 2), Fraction(1, 4), Fraction(-1, 8)],
            [Fraction(1, 8), Fraction(0), Fraction(1, 4), Fraction(1, 4)],
        ],
        "b_out": [Fraction(0), Fraction(0), Fraction(0)] if activation == "linear" else [Fraction(1, 32), Fraction(-1, 32), Fraction(1, 64)],
        "B_inp": [[Fraction(1, 4) if i == j else Fraction(0) for j in range(3)] for i in range(3)],
        "alpha_res": Fraction(1, 4),
    }
    return {
        "family": "intrinsic_recurrent_v1",
        "state_dim": 3,
        "hidden_dim": 4,
        "input_dim": 3,
        "activation": activation,
        "schedule": ["R", "R", "R"],
        "blocks": {"R": blk},
        "E_in": eye_q(3),
        "r": [Fraction(1), Fraction(0), Fraction(0)],  # dark fiber = span{e2, e3}
        "rb": Fraction(1, 2),
    }


def _approx_q_mat(arr: Any, denom: int = 10**6) -> list[list[Fraction]]:
    return [[Fraction(round(float(v) * denom), denom) for v in row] for row in arr]


def _pack_intrinsic_cert(
    c1: dict[str, Any],
    c2: dict[str, Any],
    M1: list[list[Fraction]],
    M2: list[list[Fraction]],
    W1: list[list[Fraction]],
    W2: list[list[Fraction]],
    G: list[list[Fraction]],
    G_inv: list[list[Fraction]],
    visit_gauges: list[dict[str, Any]],
    mode: str = "linear_exact",
    metric_source: str = "input_anchored",
    nonlinear_bounds: dict[str, Any] | None = None,
    gramian_tol: str | None = None,
) -> dict[str, Any]:
    c1_s = serialize_circuit(c1)
    c2_s = serialize_circuit(c2)
    M1_s = mat_to_json(M1)
    M2_s = mat_to_json(M2)
    W1_s = mat_to_json(W1)
    W2_s = mat_to_json(W2)
    wit = {
        "G": mat_to_json(G),
        "G_inv": mat_to_json(G_inv),
        "visit_block_gauges": visit_gauges,
    }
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


def build_all_fixtures() -> dict[str, dict[str, Any]]:
    fixtures: dict[str, dict[str, Any]] = {}

    # Non-orthogonal unimodular 3D shear G (det = 1, severe distortion of Euclidean norms!)
    G3 = [
        [Fraction(1), Fraction(2), Fraction(-1)],
        [Fraction(0), Fraction(1), Fraction(2)],
        [Fraction(0), Fraction(0), Fraction(1)],
    ]
    _, G3_inv = mat_det_and_inv(G3)
    assert G3_inv is not None
    perm4 = [2, 0, 3, 1]
    signs4 = [Fraction(-1), Fraction(1), Fraction(-1), Fraction(1)]
    vgs = [{"block_id": "R", "perm": perm4, "scales": [q_to_json(s) for s in signs4]} for _ in range(3)]

    # Base exact linear 3D pair
    c1_lin = _make_base_3d_circuit("linear")
    c2_lin = apply_tied_gauge(c1_lin, G3, {"R": (perm4, signs4)})
    M1_in = eye_q(3)  # E_in = I_3 => M_in = (E_in E_in^T)^{-1} = I_3
    M2_in = transport_covariant_form(G3_inv, M1_in)  # = (G3 G3^T)^{-1} = G3^{-T} G3^{-1}
    W1_lin = compute_exact_linear_gramian(c1_lin, delayed_start=1)
    W2_lin = compute_exact_linear_gramian(c2_lin, delayed_start=1)

    # 1. POSITIVE: Linear exact with input-anchored metric under GL_3 shear
    fixtures["pos_linear_input_anchored_shear"] = {
        "expected_verdict": "ACCEPT_INTRINSIC_EXACT",
        "description": "3D linear tied recurrence under non-orthogonal GL_3 shear with input-anchored M_in; generalized spectrum invariant while Euclidean spectrum shifts dramatically.",
        "certificate": _pack_intrinsic_cert(c1_lin, c2_lin, M1_in, M2_in, W1_lin, W2_lin, G3, G3_inv, vgs, mode="linear_exact", metric_source="input_anchored"),
    }

    # 2. POSITIVE: Bounded local nonlinear odd_cubic recurrence on M-ellipsoid clearing threshold & margin
    c1_nl = _make_base_3d_circuit("odd_cubic")
    c2_nl = apply_tied_gauge(c1_nl, G3, {"R": (perm4, signs4)})
    u_nom = [Fraction(1, 4), Fraction(-1, 4), Fraction(1, 8)]
    r1_nl = rollout_and_local_gramian_float(c1_nl, u_nom, delayed_start=1, cut_visit=0)
    # Build exact rational Gramian on c1 (quantized to 1e-6) and exact transported W2 = G^{-T} W1 G^{-1}
    W1_nl = _approx_q_mat(r1_nl["W_mat"], 10**6)
    W2_nl = transport_covariant_form(G3_inv, W1_nl)
    fixtures["pos_nonlinear_bounded_contractive"] = {
        "expected_verdict": "ACCEPT_INTRINSIC_NONLINEAR",
        "description": "Bounded local nonlinear odd_cubic recurrence on gauge-covariant M-ellipsoid (rho=1/100) clearing observability threshold and decision margin.",
        "certificate": _pack_intrinsic_cert(
            c1_nl, c2_nl, M1_in, M2_in, W1_nl, W2_nl, G3, G3_inv, vgs,
            mode="nonlinear_enclosure",
            metric_source="input_anchored",
            gramian_tol="1/100000",
            nonlinear_bounds={
                "nominal_input": ["1/4", "-1/4", "1/8"],
                "ellipsoid_radius": "1/100",
                "domain_tube_radius": "1/2",
                "eps_quant": "1/10000000",
                "eps_q_quant": "1/10000000",
                "obs_threshold": "1/20",
                "decision_margin": "1/4",
                "eig_tol": "1/100000",
            },
        ),
    }

    # 3. POSITIVE: Nonlinear tanh recurrence with task-covariance metric (non-identity M1)
    c1_th = _make_base_3d_circuit("tanh")
    c2_th = apply_tied_gauge(c1_th, G3, {"R": (perm4, signs4)})
    M1_cov = [
        [Fraction(2), Fraction(1, 2), Fraction(0)],
        [Fraction(1, 2), Fraction(3), Fraction(1, 4)],
        [Fraction(0), Fraction(1, 4), Fraction(2)],
    ]
    M2_cov = transport_covariant_form(G3_inv, M1_cov)
    r1_th = rollout_and_local_gramian_float(c1_th, u_nom, delayed_start=1, cut_visit=0)
    W1_th = _approx_q_mat(r1_th["W_mat"], 10**6)
    W2_th = transport_covariant_form(G3_inv, W1_th)
    fixtures["pos_nonlinear_tanh_task_cov_metric"] = {
        "expected_verdict": "ACCEPT_INTRINSIC_NONLINEAR",
        "description": "Bounded local nonlinear tanh recurrence with non-identity task-covariance precision metric M_cov transported under GL_3 shear.",
        "certificate": _pack_intrinsic_cert(
            c1_th, c2_th, M1_cov, M2_cov, W1_th, W2_th, G3, G3_inv, vgs,
            mode="nonlinear_enclosure",
            metric_source="task_covariance",
            gramian_tol="1/100000",
            nonlinear_bounds={
                "nominal_input": ["1/4", "-1/4", "1/8"],
                "ellipsoid_radius": "1/200",
                "domain_tube_radius": "1/2",
                "eps_quant": "1/10000000",
                "eps_q_quant": "1/10000000",
                "obs_threshold": "1/20",
                "decision_margin": "1/4",
                "eig_tol": "1/100000",
            },
        ),
    }

    # 4. NEGATIVE: Inconsistent metric transport (M2 left as untransported I_3!)
    fixtures["neg_inconsistent_metric_transport"] = {
        "expected_verdict": "REJECT_INCONSISTENT_METRIC_TRANSPORT",
        "description": "W transported consistently by GL_3 shear, but M2 left untransported as I_3 (violates G^T M2 G = M1).",
        "certificate": _pack_intrinsic_cert(c1_lin, c2_lin, M1_in, eye_q(3), W1_lin, W2_lin, G3, G3_inv, vgs, mode="linear_exact", metric_source="input_anchored"),
    }

    # 5. NEGATIVE: Wrong metric gauge (M2 transported by a mismatched shear G_wrong != G3)
    G_wrong = [[Fraction(1), Fraction(1), Fraction(0)], [Fraction(0), Fraction(1), Fraction(0)], [Fraction(0), Fraction(0), Fraction(1)]]
    _, G_wrong_inv = mat_det_and_inv(G_wrong)
    assert G_wrong_inv is not None
    M2_wrong = transport_covariant_form(G_wrong_inv, M1_in)
    fixtures["neg_wrong_metric_gauge"] = {
        "expected_verdict": "REJECT_INCONSISTENT_METRIC_TRANSPORT",
        "description": "M2 transported using a mismatched matrix G_wrong != G.",
        "certificate": _pack_intrinsic_cert(c1_lin, c2_lin, M1_in, M2_wrong, W1_lin, W2_lin, G3, G3_inv, vgs, mode="linear_exact", metric_source="input_anchored"),
    }

    # 6. NEGATIVE: Degenerate PSD metric with nonzero observability on ker(M) -> unbounded Rayleigh quotient!
    M1_deg = [
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0)],  # e3 in ker(M1), but W1(e3, e3) > 0!
    ]
    M2_deg = transport_covariant_form(G3_inv, M1_deg)
    fixtures["neg_degenerate_metric_unbounded"] = {
        "expected_verdict": "REJECT_DEGENERATE_METRIC_UNBOUNDED",
        "description": "Rank-deficient PSD metric M1 (rank 2/3) where ker(M1) is observable in W1 -> infinite generalized eigenvalue.",
        "certificate": _pack_intrinsic_cert(c1_lin, c2_lin, M1_deg, M2_deg, W1_lin, W2_lin, G3, G3_inv, vgs, mode="linear_exact", metric_source="task_covariance"),
    }

    # 7. NEGATIVE: Circular metric derived from Gramian/readout!
    fixtures["neg_circular_metric_from_gramian"] = {
        "expected_verdict": "REJECT_CIRCULAR_METRIC",
        "description": "Circularly defines metric M from the observability Gramian/readout itself -> rejected by non-circularity gate.",
        "certificate": _pack_intrinsic_cert(c1_lin, c2_lin, M1_in, M2_in, W1_lin, W2_lin, G3, G3_inv, vgs, mode="linear_exact", metric_source="gramian_derived"),
    }

    # 8. NEGATIVE: Failed Conjecture FC-1 — Naive Euclidean ridge M + (1/4) I added independently in both coordinates
    ridge = [[Fraction(1, 4) if i == j else Fraction(0) for j in range(3)] for i in range(3)]
    M1_fc1 = mat_add(M1_deg, ridge)  # SPD via Euclidean ridge in coords 1
    M2_fc1 = mat_add(M2_deg, ridge)  # SPD via Euclidean ridge in coords 2 -> breaks G^T M2 G = M1!
    fixtures["neg_fc1_naive_euclidean_ridge"] = {
        "expected_verdict": "REJECT_INCONSISTENT_METRIC_TRANSPORT",
        "description": "Failed Conjecture FC-1: adding Euclidean ridge (1/4) I_3 independently in both coordinates breaks GL_3 transport covariance.",
        "certificate": _pack_intrinsic_cert(c1_lin, c2_lin, M1_fc1, M2_fc1, W1_lin, W2_lin, G3, G3_inv, vgs, mode="linear_exact", metric_source="task_covariance"),
    }

    # 9. NEGATIVE: Inconsistent visit assignments on tied block
    inc_vgs = copy.deepcopy(vgs)
    inc_vgs[1]["perm"] = [0, 1, 2, 3]
    fixtures["neg_inconsistent_visit_gauge"] = {
        "expected_verdict": "REJECT_DIAGONAL_CONSISTENCY",
        "description": "Visit 1 assigns different permutation than Visits 0 and 2 on a tied block.",
        "certificate": _pack_intrinsic_cert(c1_lin, c2_lin, M1_in, M2_in, W1_lin, W2_lin, G3, G3_inv, inc_vgs, mode="linear_exact", metric_source="input_anchored"),
    }

    # 10. NEGATIVE: Incomplete evidence (missing G_inv -> fail-closed default reject)
    cert_inc = copy.deepcopy(fixtures["pos_linear_input_anchored_shear"]["certificate"])
    del cert_inc["witness"]["G_inv"]
    cert_inc["commitments"]["witness_blake3"] = blake3_hex(DOMAIN_WITNESS, cert_inc["witness"])
    fixtures["neg_incomplete_evidence"] = {
        "expected_verdict": "REJECT_INCOMPLETE_EVIDENCE",
        "description": "Omits required G_inv inverse state gauge matrix -> rejected by default.",
        "certificate": cert_inc,
    }

    # 11. NEGATIVE: Tampered BLAKE3 metric commitment over valid math
    cert_tamp = copy.deepcopy(fixtures["pos_linear_input_anchored_shear"]["certificate"])
    cert_tamp["commitments"]["metric_2_blake3"] = "0" * 64
    fixtures["neg_tampered_commitment"] = {
        "expected_verdict": "REJECT_COMMITMENT_MISMATCH",
        "description": "Mathematically valid intrinsic witness paired with tampered metric_2 BLAKE3 digest.",
        "certificate": cert_tamp,
    }

    # 12. UNKNOWN: Singular matrix pencil / non-identifiable subspace (ker M subset ker W, dim > 0)
    # Construct 3D linear circuit where coordinate 3 is completely decoupled from readout r and from coords 1,2
    c1_sp = copy.deepcopy(c1_lin)
    for j in range(4):
        c1_sp["blocks"]["R"]["W_in"][j][2] = Fraction(0)
    c1_sp["blocks"]["R"]["W_out"][2] = [Fraction(0)] * 4
    c2_sp = apply_tied_gauge(c1_sp, G3, {"R": (perm4, signs4)})
    W1_sp = compute_exact_linear_gramian(c1_sp, delayed_start=1)
    W2_sp = compute_exact_linear_gramian(c2_sp, delayed_start=1)
    fixtures["unknown_singular_pencil_nonidentifiable"] = {
        "expected_verdict": "UNKNOWN_NON_IDENTIFIABLE_SUBSPACE",
        "description": "Singular pencil: e3 lies in ker(M1) cap ker(W1), so intrinsic observability on that subspace is non-identifiable -> abstains cleanly.",
        "certificate": _pack_intrinsic_cert(c1_sp, c2_sp, M1_deg, M2_deg, W1_sp, W2_sp, G3, G3_inv, vgs, mode="linear_exact", metric_source="task_covariance"),
    }

    # 13. UNKNOWN: Nonlinear enclosure too wide (large rho = 1 makes R_k/rho exceed linear dark gain -> FC-2!)
    fixtures["unknown_nonlinear_enclosure_straddles"] = {
        "expected_verdict": "UNKNOWN_ENCLOSURE_AMBIGUOUS",
        "description": "Failed Conjecture FC-2: large finite radius rho=1 on tanh makes nonlinear remainder R_k/rho exceed linear dark gain -> returns UNKNOWN.",
        "certificate": _pack_intrinsic_cert(
            c1_th, c2_th, M1_cov, M2_cov, W1_th, W2_th, G3, G3_inv, vgs,
            mode="nonlinear_enclosure",
            metric_source="task_covariance",
            gramian_tol="1/100000",
            nonlinear_bounds={
                "nominal_input": ["1/4", "-1/4", "1/8"],
                "ellipsoid_radius": "1",
                "domain_tube_radius": "4",
                "eps_quant": "1/1000",
                "eps_q_quant": "1/1000",
                "obs_threshold": "1/5",
                "decision_margin": "2",
                "eig_tol": "1/100000",
            },
        ),
    }

    # 14. UNKNOWN: Propagated nonlinear + quantization readout error crosses decision margin
    fixtures["unknown_margin_crossing_quantized"] = {
        "expected_verdict": "UNKNOWN_MARGIN_UNRESOLVED",
        "description": "Coarse quantization error eps_quant=1/16 propagates across 3 visits to exceed tight decision margin 1/16 -> returns UNKNOWN.",
        "certificate": _pack_intrinsic_cert(
            c1_nl, c2_nl, M1_in, M2_in, W1_nl, W2_nl, G3, G3_inv, vgs,
            mode="nonlinear_enclosure",
            metric_source="input_anchored",
            gramian_tol="1/100000",
            nonlinear_bounds={
                "nominal_input": ["1/4", "-1/4", "1/8"],
                "ellipsoid_radius": "1/100",
                "domain_tube_radius": "2",
                "eps_quant": "1/16",
                "eps_q_quant": "1/32",
                "obs_threshold": "1/20",
                "decision_margin": "1/16",
                "eig_tol": "1/100000",
            },
        ),
    }

    return fixtures


def write_fixtures(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fixtures = build_all_fixtures()
    manifest: dict[str, Any] = {"fixture_count": len(fixtures), "fixtures": {}}
    for name, item in sorted(fixtures.items()):
        path = out_dir / f"{name}.json"
        payload = {
            "name": name,
            "expected_verdict": item["expected_verdict"],
            "description": item["description"],
            "certificate": item["certificate"],
        }
        raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        path.write_text(raw, encoding="utf-8", newline="\n")
        res = verify_intrinsic_certificate(item["certificate"])
        manifest["fixtures"][name] = {
            "file": f"{name}.json",
            "expected_verdict": item["expected_verdict"],
            "actual_verdict": res["verdict"],
            "matched": res["verdict"] == item["expected_verdict"],
            "commitment_all_ok": res["commitment_integrity"].get("all_ok", False),
            "bytes": len(raw.encode("utf-8")),
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return manifest


if __name__ == "__main__":
    summary = write_fixtures(Path(__file__).resolve().parent / "fixtures")
    print(json.dumps(summary, indent=2, sort_keys=True))
