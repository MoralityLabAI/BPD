"""Complete exact evaluation of LVMI02 models across all registered arms & controls.

Evaluates:
- Clean no-write baseline across all 16 Visit-2 recipients x 6 dev ops
- Visit-1 same-visit opposite-state positive control (2-step reversible + reset suffixes)
- Visit-2 cross-visit Raw shift (aligned to recipient oracle state)
- Visit-2 cross-visit Transported shift (both exact integer M_int and float-rounded M_float,
  with explicit float-to-integer mismatch audit, plus query-only 8D secondary diagnostic)
- 4 rank- and exact-displacement-matched derangement shuffled-map shams
- 2 exact-displacement-matched random integer writes (raw-matched & transport-matched)
- Minimal causally upstream state bundle (V2-donor + 8 component ablations + same-state donor)
- Cross-visit V1-donor upstream bundle diagnostic (+ same-state donor)
- Before-vs-after Visit-2 transition commutation audit
- Observational linear probe control (segregated as non-causal)
- Separate 2-visit in-distribution evaluation for the 2-visit extrapolation diagnostic
"""
from __future__ import annotations

import math
import random
from typing import Any

from model import (
    argmax4,
    clean_2visit_logits,
    persistent_state_radius_sq,
    resume_from_v1_to_v2_logits,
    resume_from_v1_to_v3_logits,
    resume_from_v2_to_logits,
    sha256_json,
    strict_margin,
    validate_model,
    visit1_state,
    visit2_state,
)
from task import (
    DEV_OPS,
    DEV_RESET_OPS,
    DEV_REVERSIBLE_OPS,
    V1_ALT_4,
    V1_CANONICAL_4,
    V1_POS_CTRL_RESET_2STEP,
    V1_POS_CTRL_REVERSIBLE_2STEP,
    V1_PREFIXES,
    V2_RECIPIENTS,
    apply_op,
    apply_seq,
    v1_state_of,
    v2_donor_index_for_state,
    v2_state_of,
)
from transport import (
    RANDOM_WRITE_SEED,
    add_persistent_delta,
    apply_upstream_bundle,
    flatten_persistent,
    l2_sq,
    matched_random_write_delta24,
    raw_shift_delta24,
    transport_float_delta24,
    transport_int_delta24,
    visit1_narrow_delta,
)

BUNDLE_ABLATIONS: dict[str, tuple[str, ...]] = {
    "full_bundle": ("query_subspace", "query_complement", "token_0", "token_1"),
    "only_query_subspace": ("query_subspace",),
    "only_query_complement": ("query_complement",),
    "only_token_0": ("token_0",),
    "only_token_1": ("token_1",),
    "bundle_minus_query_subspace": ("query_complement", "token_0", "token_1"),
    "bundle_minus_query_complement": ("query_subspace", "token_0", "token_1"),
    "bundle_minus_token_0": ("query_subspace", "query_complement", "token_1"),
    "bundle_minus_token_1": ("query_subspace", "query_complement", "token_0"),
}


def _score_arm_over_pairs(
    model: dict[str, Any],
    v2_states: list[list[list[int]]],
    clean_preds: dict[tuple[int, str], int],
    clean_eligible: list[bool],
    pairs: list[tuple[int, int]],
    delta_fn,
    *,
    is_same_state: bool = False,
    record_case_details: bool = False,
) -> dict[str, Any]:
    """Evaluate one Visit-2 intervention arm across pairs and all 6 dev ops."""
    rev_sim = 0
    rev_sim_eligible = 0
    rst_sim = 0
    rst_sim_eligible = 0
    eligible_pairs = 0

    exact_recovery_sim = 0
    clean_to_wrong_rst = 0
    clean_to_wrong_rst_denom = 0
    clean_to_wrong_same_state_rev = 0
    clean_to_wrong_same_state_denom = 0

    per_op_correct = {op: 0 for op in DEV_OPS}
    per_op_recovery = {op: 0 for op in DEV_OPS}
    per_op_corruption = {op: 0 for op in DEV_OPS}

    doses_sq: list[int] = []
    radii_sq: list[int] = []
    rel_doses: list[float] = []
    zero_dose_count = 0
    cases: list[dict[str, Any]] = []

    for pair_idx, (r_idx, s_star) in enumerate(pairs):
        base_state = v2_states[r_idx]
        s2 = v2_state_of(V2_RECIPIENTS[r_idx])
        patched, delta24 = delta_fn(pair_idx, r_idx, s2, s_star, base_state)
        d_sq = l2_sq(delta24)
        rad_sq = persistent_state_radius_sq(base_state)
        doses_sq.append(d_sq)
        radii_sq.append(rad_sq)
        rel_doses.append(math.sqrt(d_sq) / math.sqrt(rad_sq) if rad_sq > 0 else 0.0)
        if d_sq == 0:
            zero_dose_count += 1

        rev_ok = True
        rst_ok = True
        clean_already_rev_target = True
        op_records = {}

        for op in DEV_OPS:
            logits = resume_from_v2_to_logits(model, patched, op)
            pred = argmax4(logits)
            target = apply_op(s_star, op)
            ok = pred == target
            c_pred = clean_preds[(r_idx, op)]
            clean_target = apply_op(s2, op)

            if ok:
                per_op_correct[op] += 1
            if c_pred != target and ok:
                per_op_recovery[op] += 1
            if c_pred == target and not ok:
                per_op_corruption[op] += 1

            if op in DEV_REVERSIBLE_OPS:
                if not ok:
                    rev_ok = False
                if c_pred != target:
                    clean_already_rev_target = False
                if is_same_state and c_pred == clean_target:
                    clean_to_wrong_same_state_denom += 1
                    if not ok:
                        clean_to_wrong_same_state_rev += 1
            else:
                if not ok:
                    rst_ok = False
                if c_pred == clean_target:
                    clean_to_wrong_rst_denom += 1
                    if not ok:
                        clean_to_wrong_rst += 1

            if record_case_details:
                op_records[op] = {
                    "target": target,
                    "pred": pred,
                    "correct": ok,
                    "logits": logits,
                    "strict_margin": strict_margin(logits, target),
                }

        if rev_ok:
            rev_sim += 1
            if not clean_already_rev_target:
                exact_recovery_sim += 1
        if rst_ok:
            rst_sim += 1
        if clean_eligible[r_idx]:
            eligible_pairs += 1
            if rev_ok:
                rev_sim_eligible += 1
            if rst_ok:
                rst_sim_eligible += 1

        if record_case_details:
            cases.append({
                "pair_index": pair_idx,
                "recipient_index": r_idx,
                "base_state": s2,
                "target_state": s_star,
                "delta_l2_sq": d_sq,
                "base_radius_sq": rad_sq,
                "rev_simultaneous_correct": rev_ok,
                "rst_simultaneous_correct": rst_ok,
                "ops": op_records,
            })

    n = len(pairs)
    result = {
        "n_pairs": n,
        "n_eligible_pairs": eligible_pairs,
        "rev_sim_correct": rev_sim,
        "rev_sim_rate": rev_sim / n if n else 0.0,
        "rev_sim_eligible_correct": rev_sim_eligible,
        "rev_sim_eligible_rate": rev_sim_eligible / eligible_pairs if eligible_pairs else None,
        "rst_sim_correct": rst_sim,
        "rst_sim_rate": rst_sim / n if n else 0.0,
        "rst_sim_eligible_rate": rst_sim_eligible / eligible_pairs if eligible_pairs else None,
        "exact_recovery_sim_count": exact_recovery_sim,
        "exact_recovery_sim_rate": exact_recovery_sim / n if n else 0.0,
        "reset_clean_to_wrong_count": clean_to_wrong_rst,
        "reset_clean_to_wrong_denom": clean_to_wrong_rst_denom,
        "reset_clean_to_wrong_rate": clean_to_wrong_rst / clean_to_wrong_rst_denom if clean_to_wrong_rst_denom else 0.0,
        "same_state_rev_clean_to_wrong_count": clean_to_wrong_same_state_rev,
        "same_state_rev_clean_to_wrong_denom": clean_to_wrong_same_state_denom,
        "same_state_rev_clean_to_wrong_rate": (
            clean_to_wrong_same_state_rev / clean_to_wrong_same_state_denom
            if clean_to_wrong_same_state_denom
            else 0.0
        ),
        "per_op_accuracy": {op: per_op_correct[op] / n if n else 0.0 for op in DEV_OPS},
        "per_op_recovery": {op: per_op_recovery[op] / n if n else 0.0 for op in DEV_OPS},
        "per_op_corruption": {op: per_op_corruption[op] / n if n else 0.0 for op in DEV_OPS},
        "zero_dose_count": zero_dose_count,
        "nonzero_delivery_rate": (n - zero_dose_count) / n if n else 0.0,
        "mean_delta_l2": sum(math.sqrt(x) for x in doses_sq) / n if n else 0.0,
        "mean_delta_l2_sq": sum(doses_sq) / n if n else 0.0,
        "max_delta_l2_sq": max(doses_sq, default=0),
        "mean_base_radius": sum(math.sqrt(x) for x in radii_sq) / n if n else 0.0,
        "mean_relative_dose": sum(rel_doses) / n if n else 0.0,
    }
    if record_case_details:
        result["cases"] = cases
    return result


def _eval_v1_positive_control(model: dict[str, Any], v1_states: list[list[list[int]]]) -> dict[str, Any]:
    """Same-visit opposite-state positive control at boundary v=1 across 2-step suffixes."""
    rev_sim = 0
    rst_sim = 0
    total = 0
    zero_dose = 0
    doses_sq = []
    radii_sq = []
    per_suffix = {f"{a}->{b}": 0 for (a, b) in V1_POS_CTRL_REVERSIBLE_2STEP + V1_POS_CTRL_RESET_2STEP}

    for r_idx in range(4):
        s1 = v1_state_of(V1_CANONICAL_4[r_idx])
        base = v1_states[r_idx]
        rad_sq = persistent_state_radius_sq(base)
        for s_star in range(4):
            if s_star == s1:
                continue
            total += 1
            d2 = visit1_narrow_delta(v1_states, s1, s_star)
            d24 = raw_shift_delta24(d2)
            d_sq = l2_sq(d24)
            doses_sq.append(d_sq)
            radii_sq.append(rad_sq)
            if d_sq == 0:
                zero_dose += 1
            patched = add_persistent_delta(base, d24)
            rev_ok = True
            for op2, op3 in V1_POS_CTRL_REVERSIBLE_2STEP:
                lg = resume_from_v1_to_v3_logits(model, patched, op2, op3)
                ok = argmax4(lg) == apply_seq(s_star, (op2, op3))
                if ok:
                    per_suffix[f"{op2}->{op3}"] += 1
                else:
                    rev_ok = False
            rst_ok = True
            for op2, op3 in V1_POS_CTRL_RESET_2STEP:
                lg = resume_from_v1_to_v3_logits(model, patched, op2, op3)
                ok = argmax4(lg) == apply_seq(s_star, (op2, op3))
                if ok:
                    per_suffix[f"{op2}->{op3}"] += 1
                else:
                    rst_ok = False
            if rev_ok:
                rev_sim += 1
            if rst_ok:
                rst_sim += 1
    return {
        "n_pairs": total,
        "rev_sim_correct": rev_sim,
        "rev_sim_rate": rev_sim / total,
        "rst_sim_correct": rst_sim,
        "rst_sim_rate": rst_sim / total,
        "per_suffix_accuracy": {k: v / total for k, v in per_suffix.items()},
        "zero_dose_count": zero_dose,
        "mean_delta_l2": sum(math.sqrt(x) for x in doses_sq) / total,
        "mean_base_radius": sum(math.sqrt(x) for x in radii_sq) / total,
    }


def _eval_commutation_audit(
    model: dict[str, Any],
    v1_states: list[list[list[int]]],
    v2_states: list[list[list[int]]],
    m_int: list[list[int]],
    sham0_m_int: list[list[int]],
) -> dict[str, Any]:
    """Audit whether editing BEFORE transition op2 (at v1) matches transported edit AFTER op2 (at v2)."""
    scale = model["scale"]
    arms = ("transported_int", "raw_shift", "sham_0")
    stats = {
        a: {
            "total": 0, "pred_agree": 0, "both_oracle_correct": 0,
            "before_only_correct": 0, "after_only_correct": 0,
            "logit_l1_sum": 0.0, "rev_sim_agree": 0, "rev_sim_both_correct": 0, "n_pairs": 0,
        }
        for a in arms
    }
    # Each V2_RECIPIENTS[r_idx] is literally (V1_CANONICAL_4[s1], op2)
    for r_idx, (s0, nu, op1, op2) in enumerate(V2_RECIPIENTS):
        s1 = apply_op(s0, op1)
        s2 = apply_op(s1, op2)
        base_v1 = v1_states[s1]
        base_v2 = v2_states[r_idx]
        for s1_star in range(4):
            if s1_star == s1:
                continue
            s2_star = apply_op(s1_star, op2)
            # Path A: edit at Visit 1 (s1 -> s1_star), then apply op2 (Visit 2) and op3 (Visit 3)
            d2_before = visit1_narrow_delta(v1_states, s1, s1_star)
            patched_v1 = add_persistent_delta(base_v1, raw_shift_delta24(d2_before))

            # Path B variants: run op2 cleanly, then edit at Visit 2 for (s2 -> s2_star)
            d2_after = visit1_narrow_delta(v1_states, s2, s2_star)
            patched_v2_by_arm = {
                "transported_int": add_persistent_delta(base_v2, transport_int_delta24(d2_after, m_int, scale)),
                "raw_shift": add_persistent_delta(base_v2, raw_shift_delta24(d2_after)),
                "sham_0": add_persistent_delta(base_v2, transport_int_delta24(d2_after, sham0_m_int, scale)),
            }

            before_logits = {op3: resume_from_v1_to_v3_logits(model, patched_v1, op2, op3) for op3 in DEV_OPS}
            for arm_name in arms:
                st = stats[arm_name]
                st["n_pairs"] += 1
                pv2 = patched_v2_by_arm[arm_name]
                rev_agree_all = True
                rev_both_ok_all = True
                for op3 in DEV_OPS:
                    lg_a = before_logits[op3]
                    lg_b = resume_from_v2_to_logits(model, pv2, op3)
                    pa, pb = argmax4(lg_a), argmax4(lg_b)
                    target = apply_op(s2_star, op3)
                    st["total"] += 1
                    if pa == pb:
                        st["pred_agree"] += 1
                    if pa == target and pb == target:
                        st["both_oracle_correct"] += 1
                    elif pa == target and pb != target:
                        st["before_only_correct"] += 1
                    elif pb == target and pa != target:
                        st["after_only_correct"] += 1
                    st["logit_l1_sum"] += sum(abs(x - y) for x, y in zip(lg_a, lg_b)) / (4.0 * scale)
                    if op3 in DEV_REVERSIBLE_OPS:
                        if pa != pb:
                            rev_agree_all = False
                        if not (pa == target and pb == target):
                            rev_both_ok_all = False
                if rev_agree_all:
                    st["rev_sim_agree"] += 1
                if rev_both_ok_all:
                    st["rev_sim_both_correct"] += 1

    out = {}
    for arm_name, st in stats.items():
        out[arm_name] = {
            "n_pairs": st["n_pairs"],
            "n_op_checks": st["total"],
            "pred_agreement_rate": st["pred_agree"] / st["total"],
            "both_oracle_correct_rate": st["both_oracle_correct"] / st["total"],
            "before_only_correct_rate": st["before_only_correct"] / st["total"],
            "after_only_correct_rate": st["after_only_correct"] / st["total"],
            "rev_sim_agreement_rate": st["rev_sim_agree"] / st["n_pairs"],
            "rev_sim_both_oracle_correct_rate": st["rev_sim_both_correct"] / st["n_pairs"],
            "mean_scaled_logit_l1_gap": st["logit_l1_sum"] / st["total"],
        }
    return out


def _eval_observational_linear_probe(model: dict[str, Any]) -> dict[str, Any]:
    """Observational-only ridge probe decoding s1 at Visit 1 and s2 at Visit 2 (LOO CV)."""
    import numpy as np

    def loo_acc(feats: list[list[int]], labels: list[int]) -> float:
        X = np.asarray(feats, dtype=np.float64)
        # Standardize / add bias
        X = np.hstack([X / float(model["scale"]), np.ones((len(feats), 1), dtype=np.float64)])
        Y = np.zeros((len(labels), 4), dtype=np.float64)
        for i, y in enumerate(labels):
            Y[i, y] = 1.0
        ok = 0
        for i in range(len(labels)):
            mask = np.ones(len(labels), dtype=bool)
            mask[i] = False
            Xi, Yi = X[mask], Y[mask]
            W = np.linalg.solve(Xi.T @ Xi + 0.1 * np.eye(Xi.shape[1]), Xi.T @ Yi)
            pred = int(np.argmax(X[i] @ W))
            if pred == labels[i]:
                ok += 1
        return ok / len(labels)

    v1_all = [visit1_state(model, p) for p in V1_PREFIXES]
    v1_labels = [v1_state_of(p) for p in V1_PREFIXES]
    v2_all = [visit2_state(model, p) for p in V2_RECIPIENTS]
    v2_labels = [v2_state_of(p) for p in V2_RECIPIENTS]
    return {
        "evidence_class": "observational_only_not_causal",
        "v1_query_subspace_2d_loo_acc": loo_acc([s[3][:2] for s in v1_all], v1_labels),
        "v1_query_full_8d_loo_acc": loo_acc([s[3] for s in v1_all], v1_labels),
        "v2_query_subspace_2d_loo_acc": loo_acc([s[3][:2] for s in v2_all], v2_labels),
        "v2_query_full_8d_loo_acc": loo_acc([s[3] for s in v2_all], v2_labels),
        "v2_upstream_bundle_24d_loo_acc": loo_acc([flatten_persistent(s) for s in v2_all], v2_labels),
    }


def evaluate_2visit_in_distribution(model: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a 2-visit checkpoint at 2 inference visits (in-distribution diagnostic)."""
    validate_model(model)
    v1_all = [visit1_state(model, p) for p in V1_PREFIXES]
    clean_ok = 0
    clean_rev_sim = 0
    clean_rst_sim = 0
    clean_total = 0
    for idx, p1 in enumerate(V1_PREFIXES):
        s1 = v1_state_of(p1)
        r_ok = True
        rs_ok = True
        for op2 in DEV_OPS:
            lg = clean_2visit_logits(model, p1, op2)
            ok = argmax4(lg) == apply_op(s1, op2)
            clean_total += 1
            if ok:
                clean_ok += 1
            if op2 in DEV_REVERSIBLE_OPS and not ok:
                r_ok = False
            if op2 in DEV_RESET_OPS and not ok:
                rs_ok = False
        if r_ok:
            clean_rev_sim += 1
        if rs_ok:
            clean_rst_sim += 1

    # Visit-1 same-visit opposite-state positive control at 2 inference visits
    v1_canon = v1_all[:4]
    pos_rev = 0
    pos_rst = 0
    pos_total = 0
    for r_idx in range(4):
        s1 = v1_state_of(V1_CANONICAL_4[r_idx])
        for s_star in range(4):
            if s_star == s1:
                continue
            pos_total += 1
            d2 = visit1_narrow_delta(v1_canon, s1, s_star)
            patched = add_persistent_delta(v1_canon[r_idx], raw_shift_delta24(d2))
            if all(argmax4(resume_from_v1_to_v2_logits(model, patched, op)) == apply_op(s_star, op) for op in DEV_REVERSIBLE_OPS):
                pos_rev += 1
            if all(argmax4(resume_from_v1_to_v2_logits(model, patched, op)) == apply_op(s_star, op) for op in DEV_RESET_OPS):
                pos_rst += 1

    return {
        "inference_visits": 2,
        "clean_overall_acc": clean_ok / clean_total,
        "clean_rev_sim_rate": clean_rev_sim / len(V1_PREFIXES),
        "clean_rst_sim_rate": clean_rst_sim / len(V1_PREFIXES),
        "v1_positive_control_rev_sim_rate": pos_rev / pos_total,
        "v1_positive_control_rst_sim_rate": pos_rst / pos_total,
    }


def evaluate_model_full(
    model: dict[str, Any],
    transport_bundle: dict[str, Any],
    query_only_bundle: dict[str, Any] | None = None,
    *,
    seed_for_random_write: int = RANDOM_WRITE_SEED,
    include_case_details: bool = False,
) -> dict[str, Any]:
    """Run the complete LVMI02 3-visit evaluation suite on one exported integer model."""
    validate_model(model)
    scale = model["scale"]
    v1_canon = [visit1_state(model, p) for p in V1_CANONICAL_4]
    v1_alt = [visit1_state(model, p) for p in V1_ALT_4]
    v2_states = [visit2_state(model, p) for p in V2_RECIPIENTS]

    # 1. Clean no-write baseline on 16 Visit-2 recipients x 6 dev ops
    clean_preds: dict[tuple[int, str], int] = {}
    clean_eligible: list[bool] = []
    clean_per_op = {op: 0 for op in DEV_OPS}
    clean_rev_sim = 0
    clean_rst_sim = 0
    clean_all_ok = 0
    clean_cases = []
    for r_idx, p2 in enumerate(V2_RECIPIENTS):
        s2 = v2_state_of(p2)
        r_ok = True
        rs_ok = True
        op_map = {}
        for op in DEV_OPS:
            lg = resume_from_v2_to_logits(model, v2_states[r_idx], op)
            pred = argmax4(lg)
            target = apply_op(s2, op)
            ok = pred == target
            clean_preds[(r_idx, op)] = pred
            if ok:
                clean_per_op[op] += 1
                clean_all_ok += 1
            if op in DEV_REVERSIBLE_OPS and not ok:
                r_ok = False
            if op in DEV_RESET_OPS and not ok:
                rs_ok = False
            if include_case_details:
                op_map[op] = {"target": target, "pred": pred, "correct": ok, "logits": lg, "strict_margin": strict_margin(lg, target)}
        if r_ok:
            clean_rev_sim += 1
        if rs_ok:
            clean_rst_sim += 1
        clean_eligible.append(r_ok and rs_ok)
        if include_case_details:
            clean_cases.append({"recipient_index": r_idx, "prefix2": list(p2), "s2": s2, "eligible": r_ok and rs_ok, "ops": op_map})

    opp_pairs = [(r_idx, s_star) for r_idx, p2 in enumerate(V2_RECIPIENTS) for s_star in range(4) if s_star != v2_state_of(p2)]
    same_pairs = [(r_idx, v2_state_of(p2)) for r_idx, p2 in enumerate(V2_RECIPIENTS)]

    m_int = transport_bundle["m_int"]
    m_float = transport_bundle["m_float"]
    sham_m_ints = transport_bundle["sham_m_ints"]

    # 2. Raw shift
    raw_deltas: list[list[int]] = []
    def raw_fn(pair_idx, r_idx, s2, s_star, base):
        d2 = visit1_narrow_delta(v1_canon, s2, s_star)
        d24 = raw_shift_delta24(d2)
        raw_deltas.append(d24)
        return add_persistent_delta(base, d24), d24

    raw_res = _score_arm_over_pairs(model, v2_states, clean_preds, clean_eligible, opp_pairs, raw_fn, record_case_details=include_case_details)

    # 3. Transported shift (exact integer M_int) + float-to-int mismatch audit
    trans_int_deltas: list[list[int]] = []
    def trans_int_fn(pair_idx, r_idx, s2, s_star, base):
        d2 = visit1_narrow_delta(v1_canon, s2, s_star)
        d24 = transport_int_delta24(d2, m_int, scale)
        trans_int_deltas.append(d24)
        return add_persistent_delta(base, d24), d24

    trans_int_res = _score_arm_over_pairs(model, v2_states, clean_preds, clean_eligible, opp_pairs, trans_int_fn, record_case_details=include_case_details)

    trans_float_deltas: list[list[int]] = []
    def trans_float_fn(pair_idx, r_idx, s2, s_star, base):
        d2 = visit1_narrow_delta(v1_canon, s2, s_star)
        d24 = transport_float_delta24(d2, m_float)
        trans_float_deltas.append(d24)
        return add_persistent_delta(base, d24), d24

    trans_float_res = _score_arm_over_pairs(model, v2_states, clean_preds, clean_eligible, opp_pairs, trans_float_fn)

    # Float vs integer transport bridge mismatch audit
    coord_mismatches = 0
    max_coord_abs_diff = 0
    pred_mismatches = 0
    total_op_checks = len(opp_pairs) * len(DEV_OPS)
    for idx, (r_idx, s_star) in enumerate(opp_pairs):
        d_i = trans_int_deltas[idx]
        d_f = trans_float_deltas[idx]
        for a, b in zip(d_i, d_f):
            if a != b:
                coord_mismatches += 1
                max_coord_abs_diff = max(max_coord_abs_diff, abs(a - b))
        st_i = add_persistent_delta(v2_states[r_idx], d_i)
        st_f = add_persistent_delta(v2_states[r_idx], d_f)
        for op in DEV_OPS:
            if argmax4(resume_from_v2_to_logits(model, st_i, op)) != argmax4(resume_from_v2_to_logits(model, st_f, op)):
                pred_mismatches += 1
    transport_bridge_audit = {
        "coord_mismatches": coord_mismatches,
        "total_coords": len(opp_pairs) * 24,
        "max_coord_abs_diff_integer": max_coord_abs_diff,
        "pred_mismatches": pred_mismatches,
        "total_op_checks": total_op_checks,
        "rev_sim_int_minus_float": trans_int_res["rev_sim_rate"] - trans_float_res["rev_sim_rate"],
    }

    # Same-state donor for transported shift (using V1_ALT_4 vs V1_CANONICAL_4 at same oracle state!)
    def trans_same_fn(pair_idx, r_idx, s2, s_star, base):
        d2 = [v1_alt[s2][3][0] - v1_canon[s2][3][0], v1_alt[s2][3][1] - v1_canon[s2][3][1]]
        d24 = transport_int_delta24(d2, m_int, scale)
        return add_persistent_delta(base, d24), d24

    trans_same_res = _score_arm_over_pairs(model, v2_states, clean_preds, clean_eligible, same_pairs, trans_same_fn, is_same_state=True)

    # Secondary query-only 8D transported shift diagnostic
    query_only_res = None
    if query_only_bundle is not None:
        mq_int = query_only_bundle["m_int"]
        def q_fn(pair_idx, r_idx, s2, s_star, base):
            d2 = visit1_narrow_delta(v1_canon, s2, s_star)
            d24 = transport_int_delta24(d2, mq_int, scale)
            return add_persistent_delta(base, d24), d24
        query_only_res = _score_arm_over_pairs(model, v2_states, clean_preds, clean_eligible, opp_pairs, q_fn)

    # 4. 4 exact rank- and displacement-matched shuffled-map shams
    sham_results = []
    all_sham_doses_exact = True
    for k, sm_int in enumerate(sham_m_ints):
        def make_sham_fn(mat):
            def fn(pair_idx, r_idx, s2, s_star, base):
                d2 = visit1_narrow_delta(v1_canon, s2, s_star)
                d24 = transport_int_delta24(d2, mat, scale)
                if l2_sq(d24) != l2_sq(trans_int_deltas[pair_idx]):
                    raise AssertionError("shuffled-map sham L2^2 displacement mismatch")
                return add_persistent_delta(base, d24), d24
            return fn
        s_res = _score_arm_over_pairs(model, v2_states, clean_preds, clean_eligible, opp_pairs, make_sham_fn(sm_int))
        s_res["sham_index"] = k
        sham_results.append(s_res)

    # 5. Exact displacement-matched random writes (raw-matched & transport-matched)
    rng_raw = random.Random(seed_for_random_write + 1)
    def rand_raw_fn(pair_idx, r_idx, s2, s_star, base):
        d24 = matched_random_write_delta24(l2_sq(raw_deltas[pair_idx]), rng_raw)
        return add_persistent_delta(base, d24), d24
    rand_raw_res = _score_arm_over_pairs(model, v2_states, clean_preds, clean_eligible, opp_pairs, rand_raw_fn)

    rng_trans = random.Random(seed_for_random_write + 2)
    def rand_trans_fn(pair_idx, r_idx, s2, s_star, base):
        d24 = matched_random_write_delta24(l2_sq(trans_int_deltas[pair_idx]), rng_trans)
        return add_persistent_delta(base, d24), d24
    rand_trans_res = _score_arm_over_pairs(model, v2_states, clean_preds, clean_eligible, opp_pairs, rand_trans_fn)

    # 6. Upstream bundle (Visit-2 donor) + 8 component ablations + same-state Visit-2 donor
    bundle_ablations = {}
    for abl_name, comp_mask in BUNDLE_ABLATIONS.items():
        def make_v2_bundle_fn(cm):
            def fn(pair_idx, r_idx, s2, s_star, base):
                d_idx = v2_donor_index_for_state(s_star, r_idx)
                return apply_upstream_bundle(base, v2_states[d_idx], cm)
            return fn
        bundle_ablations[abl_name] = _score_arm_over_pairs(
            model, v2_states, clean_preds, clean_eligible, opp_pairs, make_v2_bundle_fn(comp_mask)
        )

    def v2_bundle_same_fn(pair_idx, r_idx, s2, s_star, base):
        d_idx = v2_donor_index_for_state(s2, r_idx)
        return apply_upstream_bundle(base, v2_states[d_idx], BUNDLE_ABLATIONS["full_bundle"])
    bundle_v2_same = _score_arm_over_pairs(model, v2_states, clean_preds, clean_eligible, same_pairs, v2_bundle_same_fn, is_same_state=True)

    # 7. Cross-visit upstream bundle (Visit-1 donor transplanted into Visit 2) + same-state V1 donor
    def v1_bundle_opp_fn(pair_idx, r_idx, s2, s_star, base):
        return apply_upstream_bundle(base, v1_canon[s_star], BUNDLE_ABLATIONS["full_bundle"])
    bundle_v1_opp = _score_arm_over_pairs(model, v2_states, clean_preds, clean_eligible, opp_pairs, v1_bundle_opp_fn)

    def v1_bundle_same_fn(pair_idx, r_idx, s2, s_star, base):
        return apply_upstream_bundle(base, v1_alt[s2], BUNDLE_ABLATIONS["full_bundle"])
    bundle_v1_same = _score_arm_over_pairs(model, v2_states, clean_preds, clean_eligible, same_pairs, v1_bundle_same_fn, is_same_state=True)

    # 8. Visit-1 same-visit positive control, commutation audit, observational linear probe
    v1_pos = _eval_v1_positive_control(model, v1_canon)
    commutation = _eval_commutation_audit(model, v1_canon, v2_states, m_int, sham_m_ints[0])
    probe = _eval_observational_linear_probe(model)

    out = {
        "schema": "LVMI02/exact-evaluation/v1",
        "model_sha256": sha256_json(model),
        "transport_map_sha256": transport_bundle["map_sha256"],
        "architecture": model["architecture"],
        "depth": model["depth"],
        "clean_baseline": {
            "n_recipients": len(V2_RECIPIENTS),
            "n_eligible_recipients": sum(clean_eligible),
            "eligible_fraction": sum(clean_eligible) / len(V2_RECIPIENTS),
            "overall_acc": clean_all_ok / (len(V2_RECIPIENTS) * len(DEV_OPS)),
            "rev_sim_rate": clean_rev_sim / len(V2_RECIPIENTS),
            "rst_sim_rate": clean_rst_sim / len(V2_RECIPIENTS),
            "per_op_accuracy": {op: clean_per_op[op] / len(V2_RECIPIENTS) for op in DEV_OPS},
            **({"cases": clean_cases} if include_case_details else {}),
        },
        "same_visit_v1_positive_control": v1_pos,
        "arms": {
            "raw_shift": raw_res,
            "transported_shift_int": trans_int_res,
            "transported_shift_float": trans_float_res,
            "transported_shift_same_state": trans_same_res,
            "transported_query_only_8d": query_only_res,
            "shuffled_map_shams": sham_results,
            "all_sham_doses_exactly_matched": all_sham_doses_exact,
            "random_write_raw_matched": rand_raw_res,
            "random_write_transport_matched": rand_trans_res,
            "upstream_bundle_v2_donor": bundle_ablations["full_bundle"],
            "upstream_bundle_v2_same_state": bundle_v2_same,
            "upstream_bundle_v2_ablations": bundle_ablations,
            "upstream_bundle_v1_donor": bundle_v1_opp,
            "upstream_bundle_v1_same_state": bundle_v1_same,
        },
        "dose_separation_note": "Upstream bundle physical L2 displacement is reported separately and is NOT dose-matched to narrow or rank-2 writes.",
        "transport_bridge_audit": transport_bridge_audit,
        "commutation_audit": commutation,
        "observational_linear_probe": probe,
    }
    return out
