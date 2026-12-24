"""Mandatory GAUGE-WHIR-03 measurement-contract verification vectors (2 positive + 16 negative/unknown)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import blake3
import numpy as np
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent

ALLOWED_SOURCES = {
    "READOUT_BLIND_CONTRAVARIANT_PROJECTION",
    "READOUT_BLIND_SCHUR_CROSS_LOOP",
    "READOUT_BLIND_TRAJECTORY_SUPPORTED_LDLT",
}


def canonical_blake3(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return blake3.blake3(b"BPD-GAUGE-04/GAUGE-WHIR-03/V1:" + payload).hexdigest()


def verify_gauge_whir_03_contract(bundle: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed CPU reference checker for gauge-whir-03/measurement-contract/v1."""
    if not isinstance(bundle, dict) or "statement" not in bundle or "witness" not in bundle:
        return {"verdict": "REJECT_INCOMPLETE_EVIDENCE"}
    st = bundle["statement"]
    w = bundle["witness"]

    if st.get("schema_version") != "gauge-whir-03/measurement-contract/v1":
        return {"verdict": "REJECT_INCOMPLETE_EVIDENCE"}
    if st.get("zero_knowledge") is not False:
        return {"verdict": "REJECT_ZERO_KNOWLEDGE_MISCLAIMED"}

    if st.get("statement_witness_blake3") != canonical_blake3(w):
        return {"verdict": "REJECT_COMMITMENT_MISMATCH"}

    prov = st.get("provenance", {})
    if prov.get("steering_or_weight_edits_applied", True) is not False:
        return {"verdict": "REJECT_STEERING_OR_WEIGHT_EDIT"}
    if prov.get("native_schedule_preserved", False) is not True:
        return {"verdict": "REJECT_NON_NATIVE_SCHEDULE"}
    if prov.get("calibration_split_blake3") == prov.get("eval_split_blake3"):
        return {"verdict": "REJECT_SPLIT_LEAKAGE"}
    if prov.get("readout_blind_calibration_attested", False) is not True:
        return {"verdict": "REJECT_READOUT_LEAKED_CALIBRATION"}

    src = prov.get("metric_source_enum")
    if src == "AD_HOC_EUCLIDEAN_RIDGE":
        return {"verdict": "REJECT_AD_HOC_EUCLIDEAN_RIDGE"}
    if src == "MOORE_PENROSE_PSEUDOINVERSE":
        return {"verdict": "REJECT_MOORE_PENROSE_PSEUDOINVERSE"}
    if src == "EUCLIDEAN_EIGENVALUE_SUPPORT_CUTOFF":
        return {"verdict": "REJECT_EUCLIDEAN_SUPPORT_CUTOFF"}
    if src == "CIRCULAR_LABEL_OR_EVAL_DERIVED_METRIC":
        return {"verdict": "REJECT_CIRCULAR_METRIC"}
    if src not in ALLOWED_SOURCES:
        return {"verdict": "REJECT_INCOMPLETE_EVIDENCE"}

    # Check exact Schur cross-loop identity V_00 * V_11 - V_01^2 == schur_dark_tilde >= 0
    v00, v01, v11 = float(w["v00"]), float(w["v01"]), float(w["v11"])
    s_tilde = float(w["schur_dark_tilde"])
    if v00 <= 0.0 or abs(s_tilde - (v00 * v11 - v01 * v01)) > 1e-8 or s_tilde < -1e-9:
        return {"verdict": "REJECT_SCHUR_IDENTITY_VIOLATED"}

    # Check projected trajectory supported covariance is strictly SPD
    S_z = np.asarray(w["Sigma_Z_supp"], dtype=np.float64)
    S_z = 0.5 * (S_z + S_z.T)
    if float(np.min(eigh(S_z, eigvals_only=True))) <= 0.0:
        return {"verdict": "REJECT_INDEFINITE_TRAJECTORY_COV"}

    # Tri-state fail-closed UNKNOWN checks
    unc = st.get("uncertainty_gate", {})
    if float(unc["rho"]) >= float(unc["rho_star_ceiling"]):
        return {"verdict": "UNKNOWN_ENCLOSURE_EXCEEDS_RADIUS_CEILING"}
    if not bool(unc["cross_loop_sign_agree"]):
        return {"verdict": "UNKNOWN_CROSS_LOOP_DISAGREEMENT"}
    if float(unc["traj_maha"]) > float(unc["traj_maha_cal_envelope"]):
        return {"verdict": "UNKNOWN_TRAJECTORY_OUT_OF_SUPPORT"}
    if float(unc["margin_intr"]) - float(unc["cal_ci_margin"]) - float(unc["nl_rem_margin"]) <= 0.0:
        return {"verdict": "UNKNOWN_CALIBRATION_CI_STRADDLES_MARGIN"}

    return {"verdict": "ACCEPT_GAUGE_WHIR_03_CONTRACT"}


def _base_valid() -> dict[str, Any]:
    w = {
        "v00": 4.0,
        "v01": 2.0,
        "v11": 5.0,
        "schur_dark_tilde": 16.0,
        "Sigma_Z_supp": [[2.0, 0.4], [0.4, 1.5]],
    }
    st = {
        "schema_version": "gauge-whir-03/measurement-contract/v1",
        "zero_knowledge": False,
        "statement_witness_blake3": canonical_blake3(w),
        "provenance": {
            "checkpoint_id": "nanbeige-4.2-3b-npu",
            "native_schedule_preserved": True,
            "steering_or_weight_edits_applied": False,
            "calibration_split_blake3": "9cc7648d436830bca4846c12563c249b853def2341742986fa40c7a4c9cae422",
            "eval_split_blake3": "11e2d1431bfe1136abc473b4cbce54962cbbd806e4041523cf2b1cc0e6ce99b3",
            "readout_blind_calibration_attested": True,
            "metric_source_enum": "READOUT_BLIND_SCHUR_CROSS_LOOP",
        },
        "uncertainty_gate": {
            "rho": 0.001,
            "rho_star_ceiling": 0.02,
            "cross_loop_sign_agree": True,
            "traj_maha": 2.1,
            "traj_maha_cal_envelope": 4.5,
            "margin_intr": 1.8,
            "cal_ci_margin": 0.3,
            "nl_rem_margin": 0.2,
        },
    }
    return {"statement": st, "witness": w}


def _rehash(b: dict[str, Any]) -> dict[str, Any]:
    b["statement"]["statement_witness_blake3"] = canonical_blake3(b["witness"])
    return b


def run_all_whir03_vectors() -> dict[str, Any]:
    spec = json.loads((HERE / "gauge_whir_03_measurement_contract.json").read_text(encoding="utf-8"))
    mandatory = {v["id"] for v in spec["mandatory_negative_and_unknown_vectors"]}

    cases: list[tuple[str, dict[str, Any], str]] = []
    # 2 positives
    cases.append(("pos_schur_cross_loop_valid", _base_valid(), "ACCEPT_GAUGE_WHIR_03_CONTRACT"))
    b2 = _base_valid()
    b2["statement"]["provenance"]["metric_source_enum"] = "READOUT_BLIND_TRAJECTORY_SUPPORTED_LDLT"
    cases.append(("pos_trajectory_ldlt_valid", b2, "ACCEPT_GAUGE_WHIR_03_CONTRACT"))

    # 16 mandatory negative/unknown vectors
    b = _base_valid(); b["statement"]["provenance"]["steering_or_weight_edits_applied"] = True
    cases.append(("neg_steering_or_weight_edit_detected", b, "REJECT_STEERING_OR_WEIGHT_EDIT"))

    b = _base_valid(); b["statement"]["provenance"]["native_schedule_preserved"] = False
    cases.append(("neg_non_native_loop_schedule", b, "REJECT_NON_NATIVE_SCHEDULE"))

    b = _base_valid(); b["statement"]["provenance"]["eval_split_blake3"] = b["statement"]["provenance"]["calibration_split_blake3"]
    cases.append(("neg_cal_eval_split_leakage", b, "REJECT_SPLIT_LEAKAGE"))

    b = _base_valid(); b["statement"]["provenance"]["readout_blind_calibration_attested"] = False
    cases.append(("neg_readout_label_leaked_calibration", b, "REJECT_READOUT_LEAKED_CALIBRATION"))

    b = _base_valid(); b["statement"]["provenance"]["metric_source_enum"] = "AD_HOC_EUCLIDEAN_RIDGE"
    cases.append(("neg_ad_hoc_euclidean_ridge", b, "REJECT_AD_HOC_EUCLIDEAN_RIDGE"))

    b = _base_valid(); b["statement"]["provenance"]["metric_source_enum"] = "MOORE_PENROSE_PSEUDOINVERSE"
    cases.append(("neg_fc5_moore_penrose_pseudoinverse", b, "REJECT_MOORE_PENROSE_PSEUDOINVERSE"))

    b = _base_valid(); b["statement"]["provenance"]["metric_source_enum"] = "EUCLIDEAN_EIGENVALUE_SUPPORT_CUTOFF"
    cases.append(("neg_fc7_euclidean_support_cutoff", b, "REJECT_EUCLIDEAN_SUPPORT_CUTOFF"))

    b = _base_valid(); b["statement"]["provenance"]["metric_source_enum"] = "CIRCULAR_LABEL_OR_EVAL_DERIVED_METRIC"
    cases.append(("neg_circular_metric_provenance", b, "REJECT_CIRCULAR_METRIC"))

    b = _base_valid(); b["statement"]["statement_witness_blake3"] = "0" * 64
    cases.append(("neg_tampered_statement_blake3", b, "REJECT_COMMITMENT_MISMATCH"))

    b = _base_valid(); b["witness"]["schur_dark_tilde"] = 99.0; _rehash(b)
    cases.append(("neg_schur_identity_violated", b, "REJECT_SCHUR_IDENTITY_VIOLATED"))

    b = _base_valid(); b["witness"]["Sigma_Z_supp"] = [[1.0, 0.0], [0.0, -0.2]]; _rehash(b)
    cases.append(("neg_indefinite_trajectory_cov", b, "REJECT_INDEFINITE_TRAJECTORY_COV"))

    b = _base_valid(); b["statement"]["zero_knowledge"] = True
    cases.append(("neg_zero_knowledge_misclaimed", b, "REJECT_ZERO_KNOWLEDGE_MISCLAIMED"))

    b = _base_valid(); b["statement"]["uncertainty_gate"]["rho"] = 0.05
    cases.append(("unknown_enclosure_exceeds_radius_ceiling", b, "UNKNOWN_ENCLOSURE_EXCEEDS_RADIUS_CEILING"))

    b = _base_valid(); b["statement"]["uncertainty_gate"]["cross_loop_sign_agree"] = False
    cases.append(("unknown_cross_loop_disagreement", b, "UNKNOWN_CROSS_LOOP_DISAGREEMENT"))

    b = _base_valid(); b["statement"]["uncertainty_gate"]["traj_maha"] = 6.2
    cases.append(("unknown_trajectory_out_of_calibration_support", b, "UNKNOWN_TRAJECTORY_OUT_OF_SUPPORT"))

    b = _base_valid(); b["statement"]["uncertainty_gate"]["margin_intr"] = 0.4
    cases.append(("unknown_calibration_ci_straddles_margin", b, "UNKNOWN_CALIBRATION_CI_STRADDLES_MARGIN"))

    res = {}
    all_ok = True
    for cid, bundle, exp in cases:
        got = verify_gauge_whir_03_contract(bundle)["verdict"]
        ok = (got == exp)
        all_ok = all_ok and ok
        res[cid] = {"expected": exp, "actual": got, "matched": ok}

    out = {
        "schema": "bpd-gauge-04-whir03-vectors/v1",
        "total_vectors": len(cases),
        "all_matched": all_ok,
        "all_16_mandatory_covered": mandatory.issubset(set(res.keys())),
        "vectors": res,
    }
    return out


if __name__ == "__main__":
    out = run_all_whir03_vectors()
    (HERE / "whir_03_vectors_results.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in out.items() if k != "vectors"}, indent=2, sort_keys=True))
    assert out["all_matched"] and out["all_16_mandatory_covered"]
