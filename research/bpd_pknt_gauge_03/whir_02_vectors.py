"""Mandatory GAUGE-WHIR-02 statement-contract test vectors (15 negative/unknown + 2 positive).

Verifies every mandatory vector listed in `gauge_whir_02_statement_spec.json` against
the fail-closed reference checker `verify_gauge_whir_02_statement` in `learned_observer.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from learned_observer import canonical_blake3, verify_gauge_whir_02_statement

HERE = Path(__file__).resolve().parent


def _base_valid_bundle() -> dict[str, Any]:
    G = [[1.0, 2.0], [0.0, 1.0]]
    G_inv = [[1.0, -2.0], [0.0, 1.0]]
    # Rank-1 supported covariance Sigma1 = [[1, 0], [0, 0]] (supported rank 1 < d=2!)
    Sigma1 = [[1.0, 0.0], [0.0, 0.0]]
    G_np = np.array(G)
    Ginv_np = np.array(G_inv)
    S1_np = np.array(Sigma1)
    S2_np = G_np @ S1_np @ G_np.T
    O1_np = np.array([[2.0, 0.5]])
    O2_np = O1_np @ Ginv_np

    wit = {
        "has_calibration_metric_tensor": True,
        "G": G,
        "G_inv": G_inv,
        "visit_gauges": [G, G],
        "Sigma1": Sigma1,
        "Sigma2": S2_np.tolist(),
        "O1": O1_np.tolist(),
        "O2": O2_np.tolist(),
    }
    stmt = {
        "schema_version": "gauge-whir-02/statement-contract/v1",
        "extends_contract": "gauge-whir-01/statement-contract/v1",
        "zero_knowledge": False,
        "fixture_id": "pos_supported_subspace_rank1_shear",
        "mode": "exact_supported_subspace",
        "circuit_family": "recurrent_tanh_rnn_v1",
        "witness_digest_blake3": canonical_blake3(wit),
        "calibration_provenance": {
            "calibration_split_blake3": "1923ab77ad0b887aeb1e94fb11396b58551c973dfe7a3b6547f1dc3b7d6348a8",
            "eval_split_blake3": "88dde8899ca7f942036c27e08cf1e088b952d2359d6029dc254bc6b66fbcac96",
            "calibration_n_independent_roots": 128,
            "readout_blind_attested": True,
            "metric_source_enum": "TASK_COVARIANCE_CONTRAVARIANT",
        },
        "uncertainty_envelope": {
            "cal_ci_radius": 0.25,
            "nonlinear_rem_over_rho": 0.1,
            "unsupported_leakage": 0.01,
            "leakage_tol": 0.15,
            "obs_threshold": 0.5,
            "decision_margin": 1.0,
            "readout_err_total": 0.2,
        },
    }
    return {"statement": stmt, "witness": wit}


def _rehash(b: dict[str, Any]) -> dict[str, Any]:
    b["statement"]["witness_digest_blake3"] = canonical_blake3(b["witness"])
    return b


def build_all_vectors() -> list[tuple[str, dict[str, Any], str]]:
    vectors: list[tuple[str, dict[str, Any], str]] = []

    # 2 valid positives
    b_pos1 = _base_valid_bundle()
    vectors.append(("pos_supported_subspace_rank1_shear", b_pos1, "ACCEPT_GAUGE_WHIR_02_INTRINSIC"))

    b_pos2 = _base_valid_bundle()
    b_pos2["statement"]["fixture_id"] = "pos_covariant_blend_full_rank"
    b_pos2["statement"]["mode"] = "covariant_regularized"
    b_pos2["statement"]["calibration_provenance"]["metric_source_enum"] = "COVARIANT_BLEND_SIGMA_CTRL"
    G = np.array(b_pos2["witness"]["G"])
    S1_full = np.array([[1.2, 0.2], [0.2, 0.8]])
    b_pos2["witness"]["Sigma1"] = S1_full.tolist()
    b_pos2["witness"]["Sigma2"] = (G @ S1_full @ G.T).tolist()
    _rehash(b_pos2)
    vectors.append(("pos_covariant_blend_full_rank", b_pos2, "ACCEPT_GAUGE_WHIR_02_INTRINSIC"))

    # 15 mandatory negative / unknown vectors matching gauge_whir_02_statement_spec.json
    # 1. neg_circular_metric_from_gramian
    b = _base_valid_bundle()
    b["statement"]["calibration_provenance"]["metric_source_enum"] = "CIRCULAR_READOUT_OR_GRAMIAN_DERIVED"
    vectors.append(("neg_circular_metric_from_gramian", b, "REJECT_CIRCULAR_METRIC"))

    # 2. neg_ad_hoc_euclidean_ridge
    b = _base_valid_bundle()
    b["statement"]["calibration_provenance"]["metric_source_enum"] = "AD_HOC_EUCLIDEAN_RIDGE"
    vectors.append(("neg_ad_hoc_euclidean_ridge", b, "REJECT_AD_HOC_EUCLIDEAN_RIDGE"))

    # 3. neg_fc5_moore_penrose_pseudoinverse
    b = _base_valid_bundle()
    b["statement"]["calibration_provenance"]["metric_source_enum"] = "MOORE_PENROSE_PSEUDOINVERSE"
    vectors.append(("neg_fc5_moore_penrose_pseudoinverse", b, "REJECT_MOORE_PENROSE_PSEUDOINVERSE"))

    # 4. neg_readout_leaked_calibration_split
    b = _base_valid_bundle()
    b["statement"]["calibration_provenance"]["eval_split_blake3"] = b["statement"]["calibration_provenance"]["calibration_split_blake3"]
    vectors.append(("neg_readout_leaked_calibration_split", b, "REJECT_READOUT_LEAKED_CALIBRATION"))

    # 5. neg_inconsistent_metric_transport
    b = _base_valid_bundle()
    b["witness"]["Sigma2"] = [[1.0, 0.0], [0.0, 0.25]]  # wrong transport (added Euclidean ridge!)
    _rehash(b)
    vectors.append(("neg_inconsistent_metric_transport", b, "REJECT_INCONSISTENT_METRIC_TRANSPORT"))

    # 6. neg_degenerate_metric_unbounded
    b = _base_valid_bundle()
    b["witness"]["M1"] = [[1.0, 0.0], [0.0, 0.0]]  # ker(M1) = e2, O1 = [2, 0.5] acts on e2!
    _rehash(b)
    vectors.append(("neg_degenerate_metric_unbounded", b, "REJECT_DEGENERATE_METRIC_UNBOUNDED"))

    # 7. neg_inconsistent_visit_gauge
    b = _base_valid_bundle()
    b["witness"]["visit_gauges"] = [[[1.0, 2.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]]
    _rehash(b)
    vectors.append(("neg_inconsistent_visit_gauge", b, "REJECT_DIAGONAL_CONSISTENCY"))

    # 8. neg_tampered_commitment
    b = _base_valid_bundle()
    b["statement"]["witness_digest_blake3"] = "0" * 64
    vectors.append(("neg_tampered_commitment", b, "REJECT_COMMITMENT_MISMATCH"))

    # 9. neg_incomplete_evidence
    b = _base_valid_bundle()
    del b["witness"]["Sigma2"]
    _rehash(b)
    vectors.append(("neg_incomplete_evidence", b, "REJECT_INCOMPLETE_EVIDENCE"))

    # 10. neg_indefinite_metric_factor
    b = _base_valid_bundle()
    G = np.array(b["witness"]["G"])
    S_indef = np.array([[1.0, 0.0], [0.0, -0.5]])
    b["witness"]["Sigma1"] = S_indef.tolist()
    b["witness"]["Sigma2"] = (G @ S_indef @ G.T).tolist()
    _rehash(b)
    vectors.append(("neg_indefinite_metric_factor", b, "REJECT_INDEFINITE_METRIC"))

    # 11. unknown_singular_pencil_nonidentifiable
    b = _base_valid_bundle()
    Ginv = np.array(b["witness"]["G_inv"])
    O1 = np.array([[2.0, 0.0]])  # ker(M1)=e2 is inside ker(W1)!
    b["witness"]["O1"] = O1.tolist()
    b["witness"]["O2"] = (O1 @ Ginv).tolist()
    b["witness"]["M1"] = [[1.0, 0.0], [0.0, 0.0]]
    _rehash(b)
    vectors.append(("unknown_singular_pencil_nonidentifiable", b, "UNKNOWN_NON_IDENTIFIABLE_SUBSPACE"))

    # 12. unknown_shifted_horizon_unsupported_subspace
    b = _base_valid_bundle()
    b["statement"]["uncertainty_envelope"]["unsupported_leakage"] = 0.42
    vectors.append(("unknown_shifted_horizon_unsupported_subspace", b, "UNKNOWN_UNSUPPORTED_SUBSPACE"))

    # 13. unknown_calibration_or_enclosure_ambiguous
    b = _base_valid_bundle()
    b["statement"]["uncertainty_envelope"]["nonlinear_rem_over_rho"] = 1.8
    vectors.append(("unknown_calibration_or_enclosure_ambiguous", b, "UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS"))

    # 14. unknown_margin_unresolved
    b = _base_valid_bundle()
    b["statement"]["uncertainty_envelope"]["decision_margin"] = 0.15
    b["statement"]["uncertainty_envelope"]["readout_err_total"] = 0.25
    vectors.append(("unknown_margin_unresolved", b, "UNKNOWN_MARGIN_UNRESOLVED"))

    # 15. unknown_missing_calibration_metric_tensor
    b = _base_valid_bundle()
    b["witness"] = {"has_calibration_metric_tensor": False}
    vectors.append(("unknown_missing_calibration_metric_tensor", b, "UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR"))

    return vectors


def run_vectors() -> dict[str, Any]:
    spec = json.loads((HERE / "gauge_whir_02_statement_spec.json").read_text(encoding="utf-8"))
    mandatory_ids = {v["id"] for v in spec["mandatory_negative_and_unknown_vectors"]}

    vecs = build_all_vectors()
    results = {}
    all_matched = True
    for vid, bundle, expected in vecs:
        out = verify_gauge_whir_02_statement(bundle)
        matched = out["verdict"] == expected
        all_matched = all_matched and matched
        results[vid] = {
            "expected": expected,
            "actual": out["verdict"],
            "matched": matched,
        }

    covered = mandatory_ids.issubset(set(results.keys()))
    summary = {
        "schema": "bpd-pknt-gauge-03-whir02-vectors/v1",
        "total_vectors": len(vecs),
        "all_matched": all_matched,
        "all_15_mandatory_covered": covered,
        "vectors": results,
    }
    return summary


if __name__ == "__main__":
    s = run_vectors()
    (HERE / "whir_02_vectors_results.json").write_text(
        json.dumps(s, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({k: v for k, v in s.items() if k != "vectors"}, indent=2, sort_keys=True))
    assert s["all_matched"] and s["all_15_mandatory_covered"]
