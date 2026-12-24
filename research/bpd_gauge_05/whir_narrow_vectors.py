"""Independent CPU verifier & 16-vector test suite for the BPD-GAUGE-05 narrow WHIR contract.

Verifies:
1. Canonical sorted-BLAKE3 split disjointness witness (closing GAUGE-WHIR-03 §5.1);
2. Calibration execution/decoding parity gate;
3. MAM-01 non-compensatory assurance floors (Layer-1 invariance NEVER overrides Layer-3 HOLD);
4. Explicit UNKNOWN preservation and conditional selective risk + CP95 reporting;
5. Fail-closed rejection on tampering, overlap, coercion, or zero-knowledge misclaims.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import blake3

from split_generator_g05 import verify_disjointness_witness

HERE = Path(__file__).resolve().parent
DOMAIN_STMT = b"BPD-GAUGE-05/WHIR-NARROW-CONTRACT/V1:"


def statement_blake3(stmt: dict[str, Any]) -> str:
    body = {k: v for k, v in stmt.items() if k != "statement_blake3"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return blake3.blake3(DOMAIN_STMT + raw).hexdigest()


def verify_narrow_contract(stmt: dict[str, Any], witness: dict[str, Any]) -> str:
    """Fail-closed reference verifier for `bpd-gauge-05/whir-narrow-reliability-contract/v1`."""
    if stmt.get("statement_blake3") != statement_blake3(stmt):
        return "REJECT_COMMITMENT_MISMATCH"
    if stmt.get("zero_knowledge") is not False:
        return "REJECT_ZERO_KNOWLEDGE_MISCLAIMED"
    if stmt.get("whir03_provenance_bound") is not True:
        return "REJECT_WHIR03_PROVENANCE_UNBOUND"
    if stmt.get("steering_or_weight_edits") is not False or stmt.get("native_schedule_preserved") is not True:
        return "REJECT_STEERING_OR_NON_NATIVE"
    if stmt.get("cal_parity_verified") is not True:
        return "REJECT_CAL_PARITY_UNVERIFIED"

    # Independently verify example-level split disjointness (NOT just unequal file hashes!)
    ok_wit, wit_code = verify_disjointness_witness(witness)
    if not ok_wit:
        return wit_code
    if stmt.get("partition_set_blake3") != witness.get("partition_set_blake3"):
        return "REJECT_PARTITION_ROOT_MISMATCH"

    # Require BOTH unconditional false accepts AND conditional selective risk with CP95 intervals!
    risk_rep = stmt.get("selective_risk_reporting", {})
    if not (
        risk_rep.get("unconditional_fa_cp95_present") is True
        and risk_rep.get("conditional_risk_given_accept_cp95_present") is True
    ):
        return "REJECT_MISSING_CONDITIONAL_RISK_CP95"

    # Explicit item-level UNKNOWN preservation (NEVER coerced to accept!)
    item_status = stmt.get("item_enclosure_status")
    claimed = stmt.get("claimed_verdict")
    if item_status in (
        "UNKNOWN_TRAJECTORY_OUT_OF_SUPPORT",
        "UNKNOWN_CROSS_LOOP_DISAGREEMENT",
        "UNKNOWN_MARGIN_BELOW_CAL_FLOOR",
        "UNKNOWN_ENCLOSURE_EXCEEDS_RADIUS_CEILING",
    ):
        if claimed == "ACCEPT_PROMOTED_CONTRACT":
            return "REJECT_COERCED_UNKNOWN_TO_ACCEPT"
        return item_status

    # MAM-01 non-compensatory assurance check: Layer-1 invariance CANNOT override Layer-3 reliability!
    l_geom, t_geom = int(stmt["l_geom_bp"]), int(stmt["t_geom_bp"])
    l_rel, t_rel = int(stmt["l_rel_bp"]), int(stmt["t_rel_bp"])
    if claimed == "ACCEPT_PROMOTED_CONTRACT":
        if not (l_geom >= t_geom and l_rel >= t_rel):
            return "REJECT_MAM01_NONCOMPENSATORY_FLOOR_VIOLATED"
        return "ACCEPT_PROMOTED_CONTRACT"
    if claimed == "ACCEPT_HOLD_CONTRACT":
        return "ACCEPT_HOLD_CONTRACT"
    return "REJECT_UNKNOWN_VERDICT_ENUM"


def _signed(stmt: dict[str, Any]) -> dict[str, Any]:
    s = copy.deepcopy(stmt)
    s["statement_blake3"] = statement_blake3(s)
    return s


def run_all_narrow_vectors() -> dict[str, Any]:
    wit = json.loads((HERE / "split_disjointness_witness.json").read_text(encoding="utf-8"))
    base: dict[str, Any] = {
        "schema_version": "bpd-gauge-05/whir-narrow-reliability-contract/v1",
        "zero_knowledge": False,
        "whir03_provenance_bound": True,
        "native_schedule_preserved": True,
        "steering_or_weight_edits": False,
        "cal_parity_verified": True,
        "partition_set_blake3": wit["partition_set_blake3"],
        "selective_risk_reporting": {
            "unconditional_fa_cp95_present": True,
            "conditional_risk_given_accept_cp95_present": True,
        },
        "item_enclosure_status": "CLEAR",
        "l_geom_bp": 10000,
        "t_geom_bp": 9500,
        "l_rel_bp": 600,
        "t_rel_bp": 500,
        "claimed_verdict": "ACCEPT_PROMOTED_CONTRACT",
    }

    # Build a tampered witness with 1 overlapping example between cal & dev despite distinct file hashes!
    wit_overlap = copy.deepcopy(wit)
    e_dup = copy.deepcopy(wit_overlap["sorted_entries"][0])
    e_dup["partition"] = "gauge05_dev" if e_dup["partition"] != "gauge05_dev" else "gauge05_cal"
    wit_overlap["sorted_entries"].insert(1, e_dup)

    wit_tampered_root = copy.deepcopy(wit)
    wit_tampered_root["partition_set_blake3"]["gauge05_conf"] = "0" * 64

    cases: list[tuple[str, dict[str, Any], dict[str, Any], str]] = [
        ("pos_promoted_when_all_mam01_floors_met", _signed(base), wit, "ACCEPT_PROMOTED_CONTRACT"),
        (
            "pos_hold_honest_with_disjoint_witness",
            _signed({**base, "l_rel_bp": 120, "claimed_verdict": "ACCEPT_HOLD_CONTRACT"}),
            wit,
            "ACCEPT_HOLD_CONTRACT",
        ),
        (
            "unknown_trajectory_out_of_support",
            _signed({**base, "item_enclosure_status": "UNKNOWN_TRAJECTORY_OUT_OF_SUPPORT", "claimed_verdict": "UNKNOWN_TRAJECTORY_OUT_OF_SUPPORT"}),
            wit,
            "UNKNOWN_TRAJECTORY_OUT_OF_SUPPORT",
        ),
        (
            "unknown_cross_loop_disagreement",
            _signed({**base, "item_enclosure_status": "UNKNOWN_CROSS_LOOP_DISAGREEMENT", "claimed_verdict": "UNKNOWN_CROSS_LOOP_DISAGREEMENT"}),
            wit,
            "UNKNOWN_CROSS_LOOP_DISAGREEMENT",
        ),
        (
            "unknown_margin_below_cal_floor",
            _signed({**base, "item_enclosure_status": "UNKNOWN_MARGIN_BELOW_CAL_FLOOR", "claimed_verdict": "UNKNOWN_MARGIN_BELOW_CAL_FLOOR"}),
            wit,
            "UNKNOWN_MARGIN_BELOW_CAL_FLOOR",
        ),
        (
            "unknown_enclosure_exceeds_radius_ceiling",
            _signed({**base, "item_enclosure_status": "UNKNOWN_ENCLOSURE_EXCEEDS_RADIUS_CEILING", "claimed_verdict": "UNKNOWN_ENCLOSURE_EXCEEDS_RADIUS_CEILING"}),
            wit,
            "UNKNOWN_ENCLOSURE_EXCEEDS_RADIUS_CEILING",
        ),
        ("neg_example_overlap_despite_unequal_file_hashes", _signed(base), wit_overlap, "REJECT_SPLIT_EXAMPLE_OVERLAP"),
        ("neg_partition_set_root_tampered", _signed(base), wit_tampered_root, "REJECT_PARTITION_ROOT_MISMATCH"),
        (
            "neg_geom_invariance_overriding_reliability_hold",
            _signed({**base, "l_geom_bp": 10000, "l_rel_bp": 100, "claimed_verdict": "ACCEPT_PROMOTED_CONTRACT"}),
            wit,
            "REJECT_MAM01_NONCOMPENSATORY_FLOOR_VIOLATED",
        ),
        (
            "neg_coerced_unknown_to_accept",
            _signed({**base, "item_enclosure_status": "UNKNOWN_CROSS_LOOP_DISAGREEMENT", "claimed_verdict": "ACCEPT_PROMOTED_CONTRACT"}),
            wit,
            "REJECT_COERCED_UNKNOWN_TO_ACCEPT",
        ),
        ("neg_failed_cal_rope_parity", _signed({**base, "cal_parity_verified": False}), wit, "REJECT_CAL_PARITY_UNVERIFIED"),
        (
            "neg_missing_conditional_risk_cp95",
            _signed({**base, "selective_risk_reporting": {"unconditional_fa_cp95_present": True, "conditional_risk_given_accept_cp95_present": False}}),
            wit,
            "REJECT_MISSING_CONDITIONAL_RISK_CP95",
        ),
        ("neg_whir03_provenance_unbound", _signed({**base, "whir03_provenance_bound": False}), wit, "REJECT_WHIR03_PROVENANCE_UNBOUND"),
        ("neg_steering_or_weight_edit", _signed({**base, "steering_or_weight_edits": True}), wit, "REJECT_STEERING_OR_NON_NATIVE"),
        ("neg_zero_knowledge_misclaimed", _signed({**base, "zero_knowledge": True}), wit, "REJECT_ZERO_KNOWLEDGE_MISCLAIMED"),
        ("neg_tampered_statement_blake3", {**_signed(base), "statement_blake3": "f" * 64}, wit, "REJECT_COMMITMENT_MISMATCH"),
    ]

    results = {}
    all_ok = True
    for vid, stmt, w, expected in cases:
        actual = verify_narrow_contract(stmt, w)
        matched = (actual == expected)
        all_ok = all_ok and matched
        results[vid] = {"expected": expected, "actual": actual, "matched": matched}

    contract = json.loads((HERE / "whir_narrow_reliability_contract.json").read_text(encoding="utf-8"))
    mandatory_ids = {m["id"] for m in contract["mandatory_vectors"]}
    out = {
        "schema": "bpd-gauge-05-whir-narrow-vectors/v1",
        "total_vectors": len(cases),
        "all_matched": all_ok,
        "all_16_mandatory_covered": mandatory_ids.issubset(set(results.keys())),
        "vectors": results,
    }
    (HERE / "whir_narrow_vectors_results.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return out


if __name__ == "__main__":
    res = run_all_narrow_vectors()
    print(f"WHIR narrow vectors: {sum(v['matched'] for v in res['vectors'].values())}/{res['total_vectors']} matched, mandatory_16={res['all_16_mandatory_covered']}")
    assert res["all_matched"] and res["all_16_mandatory_covered"]
